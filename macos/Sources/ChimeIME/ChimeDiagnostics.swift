import AppKit
import Carbon
import CChimeFFI
import Foundation
import InputMethodKit

/// Pure client compatibility policy for web browsers (Chromium/Chrome, Safari, Arc, Edge, Brave,
/// Firefox, Vivaldi, Opera, Orion, etc.) whose multi-process Browser <-> Renderer architecture
/// stalls or deadlocks on out-of-band `setMarkedText` floods, oversized synchronous
/// `attributedSubstring` IPC, or Accessibility `kAXValueAttribute` DOM-tree serialization.
public enum ChimeBrowserClientPolicy {
    private static let exactBrowserBundleIds: Set<String> = [
        "com.google.chrome",
        "com.google.chrome.canary",
        "com.google.chrome.beta",
        "com.google.chrome.dev",
        "org.chromium.chromium",
        "com.apple.safari",
        "com.apple.safaritechnologypreview",
        "company.thebrowser.browser",
        "company.thebrowser.dia",
        "com.microsoft.edgemac",
        "com.microsoft.edgemac.beta",
        "com.microsoft.edgemac.dev",
        "com.microsoft.edgemac.canary",
        "com.brave.browser",
        "com.brave.browser.beta",
        "com.brave.browser.nightly",
        "org.mozilla.firefox",
        "org.mozilla.firefoxdeveloperedition",
        "org.mozilla.nightly",
        "app.zen-browser.zen",
        "com.vivaldi.vivaldi",
        "com.operasoftware.opera",
        "com.operasoftware.operagx",
        "com.kagi.kagimacos",
        "com.sigmaos.sigmaos.macos",
        "ai.perplexity.comet",
        "com.openai.atlas",
    ]

    private static let browserBundlePrefixes: [String] = [
        "com.google.chrome.",
        "com.microsoft.edgemac.",
        "com.brave.browser.",
        "com.operasoftware.opera",
        "com.vivaldi.vivaldi.",
        "org.mozilla.firefox",
    ]

    /// Returns `true` when `bundleId` identifies a web browser client.
    public static func isBrowserBundle(_ bundleId: String) -> Bool {
        let lower = bundleId.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !lower.isEmpty else { return false }
        if exactBrowserBundleIds.contains(lower) {
            return true
        }
        return browserBundlePrefixes.contains { lower.hasPrefix($0) }
    }

    /// Whether voice dictation should stream out-of-band `setMarkedText` inline into the host
    /// client while recording. Browsers render live previews exclusively inside Chime's floating
    /// HUD (`VoiceInputPanel`) and commit cleanly via `insertText` on completion, eliminating
    /// bidirectional IMK XPC deadlocks and webpage `compositionupdate` reflow storms.
    public static func shouldUseInlineVoicePreview(
        livePreviewEnabled: Bool,
        clientBundleId: String
    ) -> Bool {
        livePreviewEnabled && !isBrowserBundle(clientBundleId)
    }

    /// Whether `LiveContextExtractor` may inspect `kAXFocusedUIElementAttribute` and
    /// `kAXValueAttribute` on `bundleId`. Browsers are restricted to lightweight native window
    /// titles (`kAXTitleAttribute`) so Chime never flips Chromium into full-page
    /// `AXMode::kWebContents` or stalls the browser main thread serializing huge DOM trees.
    public static func shouldReadAxFocusedElementValue(for bundleId: String) -> Bool {
        !isBrowserBundle(bundleId)
    }

    /// Maximum selection span (in UTF-16 code units) safe to fetch synchronously via IMK
    /// `attributedSubstring(from:)` when starting voice dictation.
    public static func maxVoiceSelectionReadUtf16(for bundleId: String) -> Int {
        isBrowserBundle(bundleId) ? 1_000 : 4_000
    }
}

/// Pure range planner for querying surrounding document text from an `IMKTextInput` client
/// without probing past a self-consistent reported document length (e.g., at document end in
/// Apple Notes TextKit 2 or legacy editors like Doit that throw `NSRangeException` on
/// out-of-bounds reads). Some clients under-report `length()` relative to `selectedRange`; that
/// contradictory length is treated as unknown so the legacy caret-relative left read is
/// preserved (GitHub #123).
public struct ChimeSurroundingRange: Equatable, Sendable {
    public let leftRange: NSRange?
    public let rightRange: NSRange?
    public let clearLeftContext: Bool

    public static func compute(
        selection: NSRange,
        documentLength: Int?,
        leftLimit: Int = 96,
        rightLimit: Int = 16
    ) -> ChimeSurroundingRange? {
        guard selection.location != NSNotFound else {
            return nil
        }
        let safeSelLen = (selection.length == NSNotFound || selection.length < 0) ? 0 : selection.length
        // Some IMK clients (Electron/Chromium and chat apps such as WeChat) return `length() == 0`
        // while reporting a valid non-zero `selectedRange.location`. A reported length that
        // contradicts the caret position cannot be trusted; treat it as unknown so we do not clamp
        // the caret to 0 and erase the surrounding left context (GitHub #123).
        let reportedDocLen = documentLength ?? NSNotFound
        let hasKnownDocLen = reportedDocLen != NSNotFound && reportedDocLen >= 0
            && selection.location <= reportedDocLen
        let docLen = hasKnownDocLen ? reportedDocLen : Int.max

        let clampedLoc = min(max(selection.location, 0), docLen)
        let leftRange: NSRange?
        let clearLeftContext: Bool
        if clampedLoc == 0 {
            leftRange = nil
            clearLeftContext = true
        } else {
            let takeLen = min(clampedLoc, max(leftLimit, 0))
            leftRange = takeLen > 0 ? NSRange(location: clampedLoc - takeLen, length: takeLen) : nil
            clearLeftContext = false
        }

        // Only query right context when the client reports a valid finite document length and
        // characters actually exist after the selection; NEVER probe past EOF.
        let rightRange: NSRange?
        if hasKnownDocLen {
            let selEnd = min(clampedLoc.saturatingAdd(safeSelLen), docLen)
            if selEnd < docLen {
                let takeRight = min(docLen - selEnd, max(rightLimit, 0))
                rightRange = takeRight > 0 ? NSRange(location: selEnd, length: takeRight) : nil
            } else {
                rightRange = nil
            }
        } else {
            rightRange = nil
        }

        return ChimeSurroundingRange(
            leftRange: leftRange,
            rightRange: rightRange,
            clearLeftContext: clearLeftContext
        )
    }
}

/// Tracks whether the active `IMKTextInput` client reports real document offsets so Chime can
/// avoid clearing its own rolling `left_context` when stub clients (e.g., Electron/VS Code,
/// terminals, or chat apps) perpetually report `{0, 0}` / `length == 0` (GitHub #123).
public struct ChimeSurroundingSyncState: Equatable, Sendable {
    public private(set) var clientReportsOffsets = false
    public private(set) var hasLocalContextSinceReset = false

    public init() {}

    public mutating func noteLocalEmission() {
        hasLocalContextSinceReset = true
    }

    public mutating func noteContextInvalidated() {
        hasLocalContextSinceReset = false
    }

    public mutating func resolve(
        selection: NSRange,
        documentLength: Int?,
        readSubstring: (NSRange) -> String?
    ) -> (left: String, right: String)? {
        guard let plan = ChimeSurroundingRange.compute(selection: selection, documentLength: documentLength) else {
            return nil
        }
        let hasConsistentPositiveDocLen = documentLength.map {
            $0 != NSNotFound && $0 > 0 && selection.location <= $0
        } ?? false
        if hasConsistentPositiveDocLen {
            clientReportsOffsets = true
        }
        let rightText = plan.rightRange.flatMap(readSubstring) ?? ""
        if plan.clearLeftContext {
            // Stub clients keep returning `{0, 0}` with length 0/unknown even after text is
            // committed. Preserve the engine's rolling `left_context` in that case.
            if !clientReportsOffsets && hasLocalContextSinceReset {
                return nil
            }
            hasLocalContextSinceReset = false
            return ("", rightText)
        }
        if let leftRange = plan.leftRange,
           let leftText = readSubstring(leftRange),
           !leftText.isEmpty
        {
            clientReportsOffsets = true
            return (leftText, rightText)
        }
        return nil
    }
}

private extension Int {
    func saturatingAdd(_ other: Int) -> Int {
        let (result, overflow) = self.addingReportingOverflow(other)
        return overflow ? Int.max : result
    }
}

/// Zero-privacy-leakage in-memory diagnostics ring buffer & feedback URL builder.
///
/// Never stores keystrokes, typed text, clipboard contents, or window titles — only sanitized
/// metadata (app bundle ID, OS/Chime version, IMK API name, and Objective-C exception name).
public final class ChimeDiagnostics: @unchecked Sendable {
    public static let shared = ChimeDiagnostics()
    public static let issuesNewBaseURL = "https://github.com/tyrchen/chime/issues/new"

    private let lock = NSLock()
    private var recentEvents: [String] = []
    private var lastClientBundleId: String = ""
    private let maxEvents = 20

    private init() {}

    public func noteActiveClient(bundleId: String) {
        guard !bundleId.isEmpty else { return }
        lock.lock()
        lastClientBundleId = bundleId
        lock.unlock()
    }

    public func recordIMKException(api: String, bundleId: String, error: NSError?) {
        let name = (error?.userInfo["NSExceptionName"] as? String)
            ?? error?.localizedDescription
            ?? "NSException"
        let bundle = bundleId.isEmpty ? "unknown" : bundleId
        let entry = "\(isoTimestamp()) [\(bundle)] \(api): \(name)"
        NSLog("Chime IMK guard caught exception: %@", entry)
        lock.lock()
        recentEvents.append(entry)
        if recentEvents.count > maxEvents {
            recentEvents.removeFirst(recentEvents.count - maxEvents)
        }
        lock.unlock()
    }

    public func recordSlowIMKCall(api: String, bundleId: String, elapsedMs: Int) {
        let bundle = bundleId.isEmpty ? "unknown" : bundleId
        let entry = "\(isoTimestamp()) [\(bundle)] slow_imk:\(api) (\(elapsedMs)ms)"
        NSLog("Chime slow IMK IPC detected: %@", entry)
        lock.lock()
        recentEvents.append(entry)
        if recentEvents.count > maxEvents {
            recentEvents.removeFirst(recentEvents.count - maxEvents)
        }
        lock.unlock()
    }

    public func recentEventLines() -> [String] {
        lock.lock()
        let snapshot = recentEvents
        lock.unlock()
        return snapshot
    }

    public func currentClientBundleId() -> String {
        lock.lock()
        let bid = lastClientBundleId
        lock.unlock()
        return bid
    }

    /// Builds a sanitized, plain-text environment & compatibility diagnostic summary suitable for
    /// pasting into GitHub Issues or direct support messages.
    @MainActor
    public func buildDiagnosticSummary() -> String {
        let info = Bundle.main.infoDictionary ?? [:]
        let shortVer = (info["CFBundleShortVersionString"] as? String) ?? "unknown"
        let buildVer = (info["CFBundleVersion"] as? String) ?? "0"
        let osVer = ProcessInfo.processInfo.operatingSystemVersionString
        #if arch(arm64)
        let arch = "arm64 (Apple Silicon)"
        #else
        let arch = "x86_64"
        #endif
        let frontBundle = NSWorkspace.shared.frontmostApplication?.bundleIdentifier ?? ""
        let lastBundle = currentClientBundleId()
        let activeApp = !lastBundle.isEmpty ? lastBundle : (frontBundle.isEmpty ? "unknown" : frontBundle)
        let cfg = ChimeEngineBridge.shared.currentConfig
        let isEng = ChimeEngineBridge.shared.isInlineEnglish(controllerKey: nil)
        let secureActive = IsSecureEventInputEnabled()
        let events = recentEventLines()

        var lines: [String] = [
            "Chime: v\(shortVer) (Build \(buildVer))",
            "macOS: \(osVer) · \(arch)",
            "Active App: \(activeApp)",
            "Mode: \(isEng ? "Inline English (En)" : "Chinese (中)") · Scheme: \(cfg.scheme) · Pangu: \(cfg.pangu_spacing)",
            "SecureEventInput: \(secureActive)",
            "IMK Guards Caught: \(events.count)",
        ]
        if !events.isEmpty {
            lines.append("Recent IMK Events:")
            for ev in events.suffix(8) {
                lines.append("  - \(ev)")
            }
        }
        return lines.joined(separator: "\n")
    }

    /// Builds a pre-filled GitHub Issues URL with sanitized environment info (zero user text).
    public static func buildFeedbackURL(diagnosticSummary: String) -> URL? {
        var comps = URLComponents(string: issuesNewBaseURL)
        let body = """
        ### 问题描述
        （请简述遇到的问题、涉及的软件名称以及复现步骤）

        ### 环境诊断信息（由 Chime 自动生成，不含任何输入内容）
        ```text
        \(diagnosticSummary)
        ```
        """
        comps?.queryItems = [
            URLQueryItem(name: "title", value: "[反馈] "),
            URLQueryItem(name: "body", value: body),
        ]
        return comps?.url
    }

    @MainActor
    public func openFeedbackPage() {
        let summary = buildDiagnosticSummary()
        let url = Self.buildFeedbackURL(diagnosticSummary: summary)
            ?? URL(string: Self.issuesNewBaseURL)
        if let url {
            NSWorkspace.shared.open(url)
        }
    }

    @MainActor
    public func copyDiagnosticsToPasteboard() -> String {
        let summary = buildDiagnosticSummary()
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(summary, forType: .string)
        return summary
    }

    private func isoTimestamp() -> String {
        let fmt = ISO8601DateFormatter()
        fmt.formatOptions = [.withTime, .withColonSeparatorInTime]
        return fmt.string(from: Date())
    }
}

/// Objective-C `@try/@catch` wrappers around every `IMKTextInput` XPC call so a strict or legacy
/// host app (e.g., Apple Notes TextKit 2 or Doit) raising `NSRangeException` / XPC exceptions
/// can never abort `IMKInputController.handle(_:client:)` or break Chinese input.
enum ChimeSafeIMK {
    private static let slowCallThresholdSecs: CFAbsoluteTime = 0.10

    private static func recordIfSlow(api: String, startedAt: CFAbsoluteTime, client: IMKTextInput) {
        let elapsed = CFAbsoluteTimeGetCurrent() - startedAt
        if elapsed >= slowCallThresholdSecs {
            ChimeDiagnostics.shared.recordSlowIMKCall(
                api: api,
                bundleId: ChimeDiagnostics.shared.currentClientBundleId(),
                elapsedMs: Int((elapsed * 1000.0).rounded())
            )
            _ = client
        }
    }

    private static func bundleId(of client: IMKTextInput) -> String {
        var result = ""
        var err: NSError?
        _ = chime_objc_try({
            result = client.bundleIdentifier() ?? ""
        }, &err)
        return result
    }

    static func safeBundleIdentifier(of client: IMKTextInput) -> String {
        bundleId(of: client)
    }

    static func safeWindowLevel(of client: IMKTextInput) -> Int32 {
        var level: Int32 = 0
        var err: NSError?
        if !chime_objc_try({
            level = Int32(client.windowLevel())
        }, &err) {
            ChimeDiagnostics.shared.recordIMKException(
                api: "windowLevel",
                bundleId: bundleId(of: client),
                error: err
            )
            return 0
        }
        return level
    }

    static func safeSelectedRange(of client: IMKTextInput) -> NSRange {
        let t0 = CFAbsoluteTimeGetCurrent()
        var range = NSRange(location: NSNotFound, length: 0)
        var err: NSError?
        if !chime_objc_try({
            range = client.selectedRange()
        }, &err) {
            ChimeDiagnostics.shared.recordIMKException(
                api: "selectedRange",
                bundleId: bundleId(of: client),
                error: err
            )
            return NSRange(location: NSNotFound, length: 0)
        }
        recordIfSlow(api: "selectedRange", startedAt: t0, client: client)
        return range
    }

    static func safeMarkedRange(of client: IMKTextInput) -> NSRange {
        let t0 = CFAbsoluteTimeGetCurrent()
        var range = NSRange(location: NSNotFound, length: 0)
        var err: NSError?
        if !chime_objc_try({
            range = client.markedRange()
        }, &err) {
            ChimeDiagnostics.shared.recordIMKException(
                api: "markedRange",
                bundleId: bundleId(of: client),
                error: err
            )
            return NSRange(location: NSNotFound, length: 0)
        }
        recordIfSlow(api: "markedRange", startedAt: t0, client: client)
        return range
    }

    static func safeDocumentLength(of client: IMKTextInput) -> Int? {
        let t0 = CFAbsoluteTimeGetCurrent()
        var length = NSNotFound
        var err: NSError?
        if !chime_objc_try({
            length = client.length()
        }, &err) {
            ChimeDiagnostics.shared.recordIMKException(
                api: "length",
                bundleId: bundleId(of: client),
                error: err
            )
            return nil
        }
        recordIfSlow(api: "length", startedAt: t0, client: client)
        return (length == NSNotFound || length < 0) ? nil : length
    }

    static func safeAttributedSubstring(of client: IMKTextInput, range: NSRange) -> String? {
        guard range.location != NSNotFound, range.length > 0 else { return nil }
        let t0 = CFAbsoluteTimeGetCurrent()
        var text: String?
        var err: NSError?
        if !chime_objc_try({
            text = client.attributedSubstring(from: range)?.string
        }, &err) {
            ChimeDiagnostics.shared.recordIMKException(
                api: "attributedSubstring",
                bundleId: bundleId(of: client),
                error: err
            )
            return nil
        }
        recordIfSlow(api: "attributedSubstring", startedAt: t0, client: client)
        return text
    }

    static func safeLineRect(of client: IMKTextInput, characterIndex: Int) -> NSRect? {
        guard characterIndex >= 0, characterIndex != NSNotFound else { return nil }
        let t0 = CFAbsoluteTimeGetCurrent()
        var rect = NSRect.zero
        var err: NSError?
        if !chime_objc_try({
            _ = client.attributes(forCharacterIndex: characterIndex, lineHeightRectangle: &rect)
        }, &err) {
            ChimeDiagnostics.shared.recordIMKException(
                api: "attributesForCharacterIndex",
                bundleId: bundleId(of: client),
                error: err
            )
            return nil
        }
        recordIfSlow(api: "attributesForCharacterIndex", startedAt: t0, client: client)
        return rect
    }

    static func safeOverrideKeyboard(of client: IMKTextInput, layoutId: String) {
        var err: NSError?
        if !chime_objc_try({
            client.overrideKeyboard(withKeyboardNamed: layoutId)
        }, &err) {
            ChimeDiagnostics.shared.recordIMKException(
                api: "overrideKeyboard",
                bundleId: bundleId(of: client),
                error: err
            )
        }
    }

    static func safeInsertText(
        _ text: String,
        replacementRange: NSRange,
        into client: IMKTextInput
    ) {
        let t0 = CFAbsoluteTimeGetCurrent()
        var err: NSError?
        if !chime_objc_try({
            client.insertText(text, replacementRange: replacementRange)
        }, &err) {
            ChimeDiagnostics.shared.recordIMKException(
                api: "insertText",
                bundleId: bundleId(of: client),
                error: err
            )
            return
        }
        recordIfSlow(api: "insertText", startedAt: t0, client: client)
    }

    static func safeSetMarkedText(
        _ string: Any,
        selectionRange: NSRange,
        replacementRange: NSRange,
        into client: IMKTextInput
    ) {
        let t0 = CFAbsoluteTimeGetCurrent()
        var err: NSError?
        if !chime_objc_try({
            client.setMarkedText(
                string,
                selectionRange: selectionRange,
                replacementRange: replacementRange
            )
        }, &err) {
            ChimeDiagnostics.shared.recordIMKException(
                api: "setMarkedText",
                bundleId: bundleId(of: client),
                error: err
            )
            return
        }
        recordIfSlow(api: "setMarkedText", startedAt: t0, client: client)
    }

    /// Reads surrounding left/right context from `client` strictly within `[0, client.length()]`
    /// and fully isolated against ObjC exceptions.
    static func safeReadSurroundingContext(of client: IMKTextInput) -> (left: String, right: String)? {
        var fresh = ChimeSurroundingSyncState()
        return safeReadSurroundingContext(of: client, syncState: &fresh)
    }

    /// Reads surrounding left/right context while preserving rolling `left_context` for stub
    /// `IMKTextInput` clients that perpetually report `{0, 0}` / length `0`.
    static func safeReadSurroundingContext(
        of client: IMKTextInput,
        syncState: inout ChimeSurroundingSyncState
    ) -> (left: String, right: String)? {
        let sel = safeSelectedRange(of: client)
        let docLen = safeDocumentLength(of: client)
        return syncState.resolve(selection: sel, documentLength: docLen) { range in
            safeAttributedSubstring(of: client, range: range)
        }
    }
}
