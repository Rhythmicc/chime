import AppKit
import ApplicationServices
import Carbon
import CChimeFFI
import CoreGraphics
import Foundation
import InputMethodKit
import os

/// C-ABI wake trampoline called from the background Metal GPU worker thread as soon as an
/// asynchronous Route-A, rerank, or ghost result is pushed (`clade:RFC-64` M4.2).
private func chimeAsyncWakeTrampoline(_: UnsafeMutableRawPointer?) {
    DispatchQueue.main.async {
        MainActor.assumeIsolated {
            ChimeEngineBridge.shared.handleAsyncWakeFromWorker()
        }
    }
}

/// MainActor-isolated coordinator owning the persistent Rust `ChimeEngineHandle` and lightweight
/// per-controller metadata keyed by `ObjectIdentifier`.
@MainActor
public final class ChimeEngineBridge {
    public static let shared = ChimeEngineBridge()

    private var handle: OpaquePointer?
    /// Dedicated serial background queue for off-main SQLite voice persistence & heavy legacy
    /// polish so `@MainActor` (`IMKServer`) never blocks host apps waiting on IMK XPC replies.
    private static let voicePersistenceQueue = DispatchQueue(
        label: "app.tyrchen.chime.voice.persistence",
        qos: .utility
    )
    private let decoder = JSONDecoder()
    private let encoder = JSONEncoder()
    private let signposter = OSSignposter(subsystem: "app.tyrchen.chime", category: "IME")
    private var memoryPressureSource: DispatchSourceMemoryPressure?
    private var slotStore = ChimeControllerSlotStore()
    private var pollTasks: [ObjectIdentifier: Task<Void, Never>] = [:]
    public var activeControllerKey: ObjectIdentifier? {
        get { slotStore.activeControllerKey }
        set { slotStore.activeControllerKey = newValue }
    }

    // Engine-wide modifier tap & English mode state (shared across windows like Sogou / Doubao)
    private var cachedConfig: ChimeConfigDTO = .default
    private var inlineEnglishModeGlobal: Bool = false
    private var inputSourcePolicy = ChimeInputSourceActivationPolicy(initiallySelected: true)
    private var modifierToggleState = ChimeModifierToggleState()
    private var capsLockToggleState = ChimeCapsLockToggleState()
    private var capsLockClearSweepTask: Task<Void, Never>?
    private var appliedZeroCapsLockDelay: Bool = false
    private var savedCapsLockDelayMs: Int = 75
    private var cachedBadgeImages: [String: NSImage] = [:]
    private var globalEventMonitor: Any?
    private var localEventMonitor: Any?
    private var enStatusItem: NSStatusItem?

    private init() {
        let appSupport = FileManager.default
            .urls(for: .applicationSupportDirectory, in: .userDomainMask)
            .first?
            .appendingPathComponent("Chime", isDirectory: true)
            .path ?? ""
        let bundleRes = Bundle.main.resourcePath ?? ""

        self.handle = appSupport.withCString { supCStr in
            bundleRes.withCString { resCStr in
                chime_engine_new_with_dirs(supCStr, resCStr)
            }
        }
        if let handle = self.handle {
            chime_register_async_wake_callback(handle, nil, chimeAsyncWakeTrampoline)
            let source = DispatchSource.makeMemoryPressureSource(
                eventMask: [.warning, .critical],
                queue: .main
            )
            source.setEventHandler { [weak self] in
                guard let self, let h = self.handle else { return }
                chime_engine_memory_warning(h)
            }
            source.resume()
            self.memoryPressureSource = source
        }
        if let cfg = self.getConfig() {
            self.cachedConfig = cfg
            ChimeNetworkProxy.setProxyURL(cfg.network_proxy)
            CandidatePanel.shared.applyTheme(id: cfg.candidate_theme)
            StatusToastPanel.shared.applyTheme(id: cfg.candidate_theme)
            VoiceInputPanel.shared.applyTheme(id: cfg.candidate_theme)
            RewritePreviewPanel.shared.applyTheme(id: cfg.candidate_theme)
            CandidatePanel.shared.applyAppearance(cfg)
            StatusToastPanel.shared.applyAppearance(cfg)
            VoiceInputPanel.shared.applyAppearance(cfg)
            RewritePreviewPanel.shared.applyAppearance(cfg)
        }

        CandidatePanel.shared.onSelectCandidate = { [weak self] pageRelIdx in
            guard let self, let key = self.activeControllerKey else { return }
            let resp = self.selectCandidateFromPanel(controllerKey: key, index: pageRelIdx)
            self.applyResponseToStoredClient(controllerKey: key, resp: resp)
        }

        CandidatePanel.shared.onToggleGrid = { [weak self] in
            guard let self, let key = self.activeControllerKey else { return }
            let resp = self.toggleGrid(controllerKey: key)
            self.applyResponseToStoredClient(controllerKey: key, resp: resp)
        }

        CandidatePanel.shared.onTogglePunctuation = { [weak self] in
            guard let self, let key = self.activeControllerKey else { return }
            let resp = self.togglePunctuation(controllerKey: key)
            self.applyResponseToStoredClient(controllerKey: key, resp: resp)
            if resp.show_status_toast {
                let caret = self.liveCaretOrMouseRect(for: key)
                StatusToastPanel.shared.show(
                    badge: resp.chinese_punctuation ? "中。" : "英.",
                    caretRect: caret
                )
            }
        }

        CandidatePanel.shared.onToggleEnglish = { [weak self] in
            guard let self else { return }
            let resp = self.toggleEnglish(controllerKey: self.activeControllerKey)
            if let key = self.activeControllerKey {
                self.applyResponseToStoredClient(controllerKey: key, resp: resp)
            }
            self.presentModeChangeFeedback(resp: resp, controllerKey: self.activeControllerKey)
        }

        capsLockToggleState.syncExternalCapsLockState(
            capsOn: ChimeHardwareCapsLock.getLockState() ?? false
        )
        if cachedConfig.english_toggle_key == "caps_lock" {
            syncCapsLockDelayOverride(enabled: true)
        }
        NotificationCenter.default.addObserver(
            forName: NSApplication.willTerminateNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            MainActor.assumeIsolated {
                guard let self, self.appliedZeroCapsLockDelay else { return }
                let restoreMs = self.savedCapsLockDelayMs
                self.appliedZeroCapsLockDelay = false
                ChimeHardwareCapsLock.setDelayOverrideMs(restoreMs, synchronous: true)
            }
        }
        installGlobalModifierMonitor()
    }

    private func syncCapsLockDelayOverride(enabled: Bool) {
        if enabled && !appliedZeroCapsLockDelay {
            appliedZeroCapsLockDelay = true
            ChimeHardwareCapsLock.enableZeroDelayOverride { [weak self] prevMs in
                Task { @MainActor [weak self] in
                    self?.savedCapsLockDelayMs = prevMs
                }
            }
        } else if !enabled && appliedZeroCapsLockDelay {
            appliedZeroCapsLockDelay = false
            ChimeHardwareCapsLock.setDelayOverrideMs(savedCapsLockDelayMs)
        }
    }

    private func installGlobalModifierMonitor() {
        // `.flagsChanged` and mouse clicks require ZERO Accessibility permission on macOS and catch
        // bare modifier taps reliably even in apps/terminals that do not forward idle `flagsChanged`
        // over `IMKInputSession` IPC. Install both global and local monitors so toggles also work
        // while Chime's own Settings window is frontmost.
        globalEventMonitor = NSEvent.addGlobalMonitorForEvents(matching: [.flagsChanged, .leftMouseDown, .rightMouseDown]) { [weak self] event in
            let type = event.type
            let input = ChimeKeyInput(event)
            Task { @MainActor [weak self] in
                self?.handleMonitoredEvent(
                    type: type,
                    input: input,
                    source: "global",
                    isCandidatePanelClick: false
                )
            }
        }

        localEventMonitor = NSEvent.addLocalMonitorForEvents(matching: [.flagsChanged, .leftMouseDown, .rightMouseDown]) { [weak self] event in
            let type = event.type
            let input = ChimeKeyInput(event)
            let isCandidatePanelClick = (type == .leftMouseDown || type == .rightMouseDown)
                && MainActor.assumeIsolated { event.window === CandidatePanel.shared }
            Task { @MainActor [weak self] in
                self?.handleMonitoredEvent(
                    type: type,
                    input: input,
                    source: "local",
                    isCandidatePanelClick: isCandidatePanelClick
                )
            }
            return event
        }

        DistributedNotificationCenter.default().addObserver(
            forName: NSNotification.Name(kTISNotifySelectedKeyboardInputSourceChanged as String),
            object: nil,
            queue: .main
        ) { [weak self] _ in
            MainActor.assumeIsolated {
                self?.handleTISInputSourceChanged()
            }
        }
    }

    private func handleMonitoredEvent(
        type: NSEvent.EventType,
        input: ChimeKeyInput?,
        source: String,
        isCandidatePanelClick: Bool
    ) {
        if type == .leftMouseDown || type == .rightMouseDown {
            ChimeVoiceController.shared.noteMouseDown()
            modifierToggleState.noteNonModifierActivity()
            if !isCandidatePanelClick, let key = activeControllerKey, Self.isChimeSelectedInTIS() {
                if inlineEnglishModeGlobal {
                    reset(controllerKey: key)
                }
                if slotStore.consumeMouseClickInvalidation(for: key) {
                    syncSurroundingContext(controllerKey: key, leftContext: "")
                }
            }
            return
        }
        guard let input else { return }
        guard Self.isChimeSelectedInTIS() else {
            if input.keyCode == 0x39 {
                capsLockToggleState.syncExternalCapsLockState(capsOn: input.flags.contains(.capsLock))
            }
            syncMenuBarEnBadge()
            return
        }
        ChimeVoiceController.shared.handleFlagsChanged(keyCode: input.keyCode, flags: input.flags)
        if let resp = pollModifierToggle(
            controllerKey: activeControllerKey,
            keyCode: input.keyCode,
            flags: input.flags,
            eventTimestamp: input.timestamp,
            source: source
        ) {
            if let key = activeControllerKey {
                applyResponseToStoredClient(controllerKey: key, resp: resp)
            }
            presentModeChangeFeedback(resp: resp, controllerKey: activeControllerKey)
        }
    }

    private func handleTISInputSourceChanged() {
        let nowSelected = Self.isChimeSelectedInTIS()
        if inputSourcePolicy.shouldResetToChinese(
            isChimeNowSelected: nowSelected,
            resetEnabled: cachedConfig.reset_to_chinese_on_activate,
            isInlineEnglish: inlineEnglishModeGlobal
        ) {
            ensureChineseMode(controllerKey: activeControllerKey)
        }
        syncMenuBarEnBadge()
    }

    private func ensureChineseMode(controllerKey: ObjectIdentifier?) {
        guard inlineEnglishModeGlobal, let handle else { return }
        let sid = slotStore.sessionId(for: controllerKey)
        let resp = decodeAndFree(chime_toggle_english(handle, sid))
        inlineEnglishModeGlobal = resp.inline_english_mode
    }

    public nonisolated static func currentTISInputSourceID() -> String? {
        guard let src = TISCopyCurrentKeyboardInputSource()?.takeRetainedValue(),
              let ptr = TISGetInputSourceProperty(src, kTISPropertyInputSourceID)
        else {
            return nil
        }
        return Unmanaged<CFString>.fromOpaque(ptr).takeUnretainedValue() as String
    }

    public nonisolated static func isChimeSelectedInTIS() -> Bool {
        guard let srcId = currentTISInputSourceID() else {
            return false
        }
        return srcId.hasPrefix("app.tyrchen.inputmethod.Chime")
    }

    public nonisolated static func toggleKeyMenuSymbol(_ rule: String) -> String {
        switch rule {
        case "both_shift", "left_shift", "right_shift":
            "⇧"
        case "both_control", "left_control", "right_control":
            "⌃"
        case "caps_lock":
            "⇪"
        case "none":
            ""
        default:
            "⇧"
        }
    }

    public nonisolated static func toggleKeyDisplayName(_ rule: String) -> String {
        switch rule {
        case "both_shift", "left_shift", "right_shift":
            "Shift"
        case "both_control", "left_control", "right_control":
            "Control"
        case "caps_lock":
            "Caps Lock"
        case "none":
            "快捷键"
        default:
            "Shift"
        }
    }

    /// Returns the user's current ASCII-capable keyboard layout identifier (e.g.,
    /// `com.apple.keylayout.ABC` / `com.apple.keylayout.US` / Dvorak), falling back to ABC.
    /// Overriding the IMK client's underlying keyboard layout ensures non-native shortcut systems
    /// (such as Qt/Telegram's `Cmd+W`) always resolve ASCII key equivalents cleanly under Chime.
    public nonisolated static func preferredAsciiKeyboardLayoutID() -> String {
        if let src = TISCopyCurrentASCIICapableKeyboardLayoutInputSource()?.takeRetainedValue(),
           let ptr = TISGetInputSourceProperty(src, kTISPropertyInputSourceID)
        {
            let layoutId = Unmanaged<CFString>.fromOpaque(ptr).takeUnretainedValue() as String
            if !layoutId.isEmpty {
                return layoutId
            }
        }
        return "com.apple.keylayout.ABC"
    }

    public nonisolated static func overrideAsciiKeyboardLayout(for client: Any?) {
        guard let textClient = client as? IMKTextInput else { return }
        ChimeSafeIMK.safeOverrideKeyboard(of: textClient, layoutId: preferredAsciiKeyboardLayoutID())
    }

    private func cachedBadgeImage(glyph: String) -> NSImage {
        let label = ChimeMenuIconRenderer.resolvedCustomGlyph(glyph)
        if let existing = cachedBadgeImages[label] {
            return existing
        }
        let img = ChimeMenuIconRenderer.makeBadgeImage(glyph: label)
        if cachedBadgeImages.count >= 16 {
            cachedBadgeImages.removeAll(keepingCapacity: true)
        }
        cachedBadgeImages[label] = img
        return img
    }

    public func syncMenuBarEnBadge() {
        let shouldShow = cachedConfig.show_menu_bar_en_badge
            && inlineEnglishModeGlobal
            && Self.isChimeSelectedInTIS()

        if shouldShow {
            let tooltip = "Chime 当前处于英文输入模式（按 \(Self.toggleKeyDisplayName(cachedConfig.english_toggle_key)) 或点击切回中文）"
            let item: NSStatusItem
            if let existing = enStatusItem {
                item = existing
            } else {
                let created = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
                enStatusItem = created
                item = created
            }
            if let btn = item.button {
                switch cachedConfig.menu_bar_en_icon {
                case "en_text":
                    item.length = NSStatusItem.variableLength
                    btn.image = nil
                    btn.imagePosition = .noImage
                    btn.title = "En"
                    btn.font = NSFont.monospacedSystemFont(ofSize: 12, weight: .semibold)
                case "boxed_a":
                    item.length = NSStatusItem.squareLength
                    btn.title = ""
                    btn.image = cachedBadgeImage(glyph: "A")
                    btn.imagePosition = .imageOnly
                case "custom":
                    item.length = NSStatusItem.squareLength
                    btn.title = ""
                    btn.image = cachedBadgeImage(glyph: cachedConfig.menu_bar_en_custom_text)
                    btn.imagePosition = .imageOnly
                default:
                    item.length = NSStatusItem.squareLength
                    btn.title = ""
                    btn.image = cachedBadgeImage(glyph: "英")
                    btn.imagePosition = .imageOnly
                }
                btn.toolTip = tooltip
                btn.target = self
                btn.action = #selector(handleEnStatusBadgeClick(_:))
            }
        } else if let item = enStatusItem {
            NSStatusBar.system.removeStatusItem(item)
            enStatusItem = nil
        }
    }

    @objc private func handleEnStatusBadgeClick(_ sender: Any?) {
        let resp = toggleEnglish(controllerKey: activeControllerKey)
        if let key = activeControllerKey {
            applyResponseToStoredClient(controllerKey: key, resp: resp)
        }
        presentModeChangeFeedback(resp: resp, controllerKey: activeControllerKey)
    }

    public func presentModeChangeFeedback(
        resp: ChimeResponse,
        controllerKey: ObjectIdentifier?,
        preferredRect: NSRect? = nil
    ) {
        syncMenuBarEnBadge()
        guard resp.show_status_toast else { return }
        let rect = preferredRect
            ?? CandidatePanel.shared.activeAnchorCaret
            ?? liveCaretOrMouseRect(for: controllerKey)
        StatusToastPanel.shared.show(
            badge: resp.inline_english_mode ? "英" : "中",
            caretRect: rect
        )
    }

    /// Result of a single consolidated IMK caret probe (`length`, `markedRange`, `selectedRange`,
    /// and validated screen-space line rect) so callers never repeat synchronous XPC round-trips.
    public struct CaretProbeResult: Sendable {
        public let rect: NSRect?
        public let selection: NSRange
        public let marked: NSRange
        public let documentLength: Int?
    }

    /// Queries a validated screen-space caret rectangle and range metadata from an `IMKTextInput`
    /// client in a single pass, preferring the start of the active marked preedit and rejecting
    /// degenerate `(0, 0)` or out-of-bounds heights.
    public nonisolated static func queryValidatedCaretProbe(from client: IMKTextInput) -> CaretProbeResult {
        let docLen = ChimeSafeIMK.safeDocumentLength(of: client)
        var indices: [Int] = []
        let marked = ChimeSafeIMK.safeMarkedRange(of: client)
        if marked.location != NSNotFound && marked.length > 0 {
            let clamped = docLen.map { min(marked.location, $0) } ?? marked.location
            indices.append(clamped)
        }
        let sel = ChimeSafeIMK.safeSelectedRange(of: client)
        if sel.location != NSNotFound {
            let clamped = docLen.map { min(sel.location, $0) } ?? sel.location
            if !indices.contains(clamped) {
                indices.append(clamped)
            }
        }
        if !indices.contains(0) {
            indices.append(0)
        }

        var validatedRect: NSRect?
        for idx in indices {
            guard let lineRect = ChimeSafeIMK.safeLineRect(of: client, characterIndex: idx) else {
                continue
            }
            let ok = MainActor.assumeIsolated {
                Self.isPlausibleCaretRect(lineRect)
            }
            if ok {
                validatedRect = lineRect
                break
            }
        }
        return CaretProbeResult(
            rect: validatedRect,
            selection: sel,
            marked: marked,
            documentLength: docLen
        )
    }

    /// Queries a validated screen-space caret rectangle from an `IMKTextInput` client, preferring
    /// the start of the active marked preedit (so multi-line wrapping & Electron editors stay rock
    /// solid) and rejecting degenerate `(0, 0)` or out-of-bounds heights.
    public nonisolated static func queryValidatedCaretRect(from client: IMKTextInput) -> NSRect? {
        queryValidatedCaretProbe(from: client).rect
    }

    private static func isPlausibleCaretRect(_ rect: NSRect) -> Bool {
        guard rect.origin.x.isFinite && rect.origin.y.isFinite
            && rect.size.width.isFinite && rect.size.height.isFinite
        else {
            return false
        }
        if rect.origin.x == 0 && rect.origin.y == 0 {
            return false
        }
        if rect.size.height < 4.0 || rect.size.height > 120.0 {
            return false
        }
        return NSScreen.screens.contains(where: { screen in
            screen.frame.insetBy(dx: -40, dy: -40).contains(rect.origin)
        })
    }

    public func liveCaretOrMouseRect(for controllerKey: ObjectIdentifier?) -> NSRect {
        if let activeAnchor = CandidatePanel.shared.activeAnchorCaret {
            return activeAnchor
        }
        if let key = controllerKey ?? activeControllerKey, let slot = slotStore[key] {
            if let client = slot.lastClientObject as? IMKTextInput,
               let live = Self.queryValidatedCaretRect(from: client)
            {
                return live
            }
            if slot.hasObservedCaret && Self.isPlausibleCaretRect(slot.lastCaretRect) {
                return slot.lastCaretRect
            }
        }
        let mouse = NSEvent.mouseLocation
        return NSRect(x: mouse.x, y: mouse.y - 18, width: 1, height: 18)
    }

    public func isInlineEnglish(controllerKey: ObjectIdentifier?) -> Bool {
        inlineEnglishModeGlobal
    }

    /// Last config synchronized with the Rust engine.
    public var currentConfig: ChimeConfigDTO {
        cachedConfig
    }

    /// Snapshot of live client focus/caret signals used to verify that an editable text target
    /// (input box, textarea, editor, or terminal) is actually focused before starting voice dictation.
    public struct EditableVoiceTargetSnapshot: Sendable, Equatable {
        public let clientBundleId: String
        public let frontmostBundleId: String
        public let ownBundleId: String
        public let windowLevel: Int32
        public let normalWindowLevel: Int32
        public let hasLiveCaret: Bool
        public let hasValidRange: Bool
        public let ownFirstResponderEditable: Bool
        public let axBlockedRole: String?

        public init(
            clientBundleId: String,
            frontmostBundleId: String,
            ownBundleId: String,
            windowLevel: Int32,
            normalWindowLevel: Int32,
            hasLiveCaret: Bool,
            hasValidRange: Bool,
            ownFirstResponderEditable: Bool,
            axBlockedRole: String? = nil
        ) {
            self.clientBundleId = clientBundleId
            self.frontmostBundleId = frontmostBundleId
            self.ownBundleId = ownBundleId
            self.windowLevel = windowLevel
            self.normalWindowLevel = normalWindowLevel
            self.hasLiveCaret = hasLiveCaret
            self.hasValidRange = hasValidRange
            self.ownFirstResponderEditable = ownFirstResponderEditable
            self.axBlockedRole = axBlockedRole
        }
    }

    public enum EditableVoiceTargetDecision: Sendable, Equatable {
        case allow
        case block(reason: String)
    }

    private nonisolated static let knownTerminalBundles: Set<String> = [
        "com.apple.Terminal",
        "com.googlecode.iterm2",
        "com.mitchellh.ghostty",
        "dev.warp.Warp-Stable",
        "dev.warp.Warp-Preview",
        "net.kovidgoyal.kitty",
        "org.alacritty",
        "com.github.wez.wezterm",
        "co.zeit.hyper",
        "org.tabby",
        "com.raphaelamorim.rio",
    ]

    public nonisolated static func isKnownTerminalBundle(_ bundleId: String) -> Bool {
        knownTerminalBundles.contains(bundleId)
    }

    /// Pure decision policy determining whether hold-to-talk voice dictation should activate.
    public nonisolated static func evaluateEditableVoiceTarget(
        _ snap: EditableVoiceTargetSnapshot
    ) -> EditableVoiceTargetDecision {
        if !snap.clientBundleId.isEmpty,
           !snap.frontmostBundleId.isEmpty,
           snap.clientBundleId != snap.frontmostBundleId,
           snap.windowLevel <= snap.normalWindowLevel
        {
            return .block(reason: "background_client:\(snap.clientBundleId)!=front:\(snap.frontmostBundleId)")
        }
        if !snap.ownBundleId.isEmpty,
           snap.clientBundleId == snap.ownBundleId,
           !snap.ownFirstResponderEditable
        {
            return .block(reason: "own_non_editable_window")
        }
        if let role = snap.axBlockedRole {
            return .block(reason: "ax_non_editable:\(role)")
        }
        if !snap.hasLiveCaret && !isKnownTerminalBundle(snap.clientBundleId) {
            return .block(reason: "no_live_caret")
        }
        if !snap.hasValidRange && !isKnownTerminalBundle(snap.clientBundleId) {
            return .block(reason: "no_valid_selection")
        }
        return .allow
    }

    /// Returns `true` when `controllerKey` is still the currently active IMK controller slot.
    public func isControllerActive(_ controllerKey: ObjectIdentifier) -> Bool {
        activeControllerKey == controllerKey && slotStore[controllerKey] != nil
    }

    /// Currently focused text client targeted by hold-to-talk voice dictation.
    public func activeTextClient() -> (key: ObjectIdentifier, client: IMKTextInput)? {
        guard let key = activeControllerKey,
              let client = slotStore[key]?.lastClientObject as? IMKTextInput
        else {
            return nil
        }
        return (key, client)
    }

    /// Validated voice target metadata returned by `editableVoiceClient()`.
    public struct EditableVoiceTarget {
        public let key: ObjectIdentifier
        public let client: IMKTextInput
        public let caret: NSRect
        public let bundleId: String
        public let selection: NSRange
        public let documentLength: Int?
    }

    /// Validates that the currently active IMK text client represents a live editable input field
    /// (not a stale background app, non-editable webpage body, Finder view, or settings toggle).
    ///
    /// Crucially performs ZERO synchronous Accessibility (`AXUIElement`) IPC on `@MainActor`:
    /// querying AX back into Chromium/AppKit while IMK is active triggers cross-subsystem IPC
    /// deadlocks and flips Chrome into full-page Blink AX tree mode.
    public func editableVoiceClient() -> (
        target: EditableVoiceTarget?,
        blockReason: String?
    ) {
        guard let active = activeTextClient() else {
            return (nil, "no_active_client")
        }
        let client = active.client
        let clientBundle = ChimeSafeIMK.safeBundleIdentifier(of: client)
        let frontBundle = NSWorkspace.shared.frontmostApplication?.bundleIdentifier ?? ""
        let ownBundle = Bundle.main.bundleIdentifier ?? ""
        let winLevel = ChimeSafeIMK.safeWindowLevel(of: client)
        let normalLevel = CGWindowLevelForKey(.normalWindow)
        let ownEditable: Bool = if let tv = NSApp.keyWindow?.firstResponder as? NSTextView {
            tv.isEditable
        } else {
            false
        }
        let probe = Self.queryValidatedCaretProbe(from: client)
        let hasValidRange = (probe.selection.location != NSNotFound) || (probe.marked.location != NSNotFound)

        let decision = Self.evaluateEditableVoiceTarget(
            EditableVoiceTargetSnapshot(
                clientBundleId: clientBundle,
                frontmostBundleId: frontBundle,
                ownBundleId: ownBundle,
                windowLevel: winLevel,
                normalWindowLevel: normalLevel,
                hasLiveCaret: probe.rect != nil,
                hasValidRange: hasValidRange,
                ownFirstResponderEditable: ownEditable,
                axBlockedRole: nil
            )
        )
        switch decision {
        case .allow:
            if let caret = probe.rect {
                return (
                    EditableVoiceTarget(
                        key: active.key,
                        client: client,
                        caret: caret,
                        bundleId: clientBundle,
                        selection: probe.selection,
                        documentLength: probe.documentLength
                    ),
                    nil
                )
            }
            if Self.isKnownTerminalBundle(clientBundle) {
                let mouse = NSEvent.mouseLocation
                let fallbackCaret = NSRect(x: mouse.x, y: mouse.y - 18, width: 1, height: 18)
                return (
                    EditableVoiceTarget(
                        key: active.key,
                        client: client,
                        caret: fallbackCaret,
                        bundleId: clientBundle,
                        selection: probe.selection,
                        documentLength: probe.documentLength
                    ),
                    nil
                )
            }
            return (nil, "no_live_caret")
        case .block(let reason):
            return (nil, reason)
        }
    }

    /// Discards any in-progress Pinyin preedit before voice dictation takes over marked text.
    public func discardCompositionForVoice(controllerKey: ObjectIdentifier) {
        pollTasks.removeValue(forKey: controllerKey)?.cancel()
        reset(controllerKey: controllerKey)
        if hadMarkedPreedit(for: controllerKey),
           let client = slotStore[controllerKey]?.lastClientObject as? IMKTextInput
        {
            ChimeSafeIMK.safeSetMarkedText(
                "",
                selectionRange: NSRange(location: 0, length: 0),
                replacementRange: NSRange(location: NSNotFound, length: 0),
                into: client
            )
        }
        setHadMarkedPreedit(for: controllerKey, value: false)
    }

    /// Ingests sanitized, RAM-only live screen/window/clipboard text into the shared cross-modal
    /// entity bus feeding both Keyboard (Stage-1 + Route A) and Voice (`PhoneticRAG` + Pass 1).
    @discardableResult
    public func ingestLiveContextText(_ text: String) -> Int {
        guard let handle, !text.isEmpty else { return 0 }
        return text.withCString { cStr in
            Int(chime_ingest_live_context_text(handle, cStr))
        }
    }

    /// Samples frontmost app/window title (strictly async off-main) & newly updated non-concealed
    /// clipboard text into the shared live entity bus (strictly bypassed in secure password fields).
    public func refreshLiveContext(secureInput: Bool = false, force: Bool = false) {
        LiveContextExtractor.shared.sampleAndIngest(secureInput: secureInput, force: force) { [weak self] text in
            self?.ingestLiveContextText(text)
        }
    }

    /// Schedules a coalesced, non-blocking live context sample after IMK `activateServer` so tab
    /// switching in terminals/IDEs never performs re-entrant AX IPC on the main thread.
    public func scheduleLiveContextAfterActivation(secureInput: Bool = false) {
        LiveContextExtractor.shared.scheduleAfterActivation(secureInput: secureInput) { [weak self] text in
            self?.ingestLiveContextText(text)
        }
    }

    /// Binds the resident `BI-12L` Metal actor to `voiceHandle` so `--voice-worker` can run
    /// `< 60 ms` surprisal gating & phonetically-constrained homophone rescue with `0 MB` extra
    /// unified memory (`clade:RFC-99` P0).
    @discardableResult
    public func attachVoiceLmRescuer(to voiceHandle: OpaquePointer?) -> Bool {
        guard let handle, let voiceHandle else { return false }
        return chime_voice_attach_engine(voiceHandle, handle)
    }

    /// Read-only personal entity + focused document surrounding context + recent rolling context
    /// bias prompt for offline `Qwen3-ASR-0.6B`.
    public func voiceBiasPrompt(controllerKey: ObjectIdentifier?, surroundingText: String = "") -> String {
        guard let handle else { return "" }
        refreshLiveContext(secureInput: false, force: true)
        let sid = controllerKey.flatMap { slotStore[$0]?.sessionId } ?? 0
        let ptr: UnsafeMutablePointer<CChar>? = surroundingText.withCString { ctxC in
            chime_voice_bias_prompt(handle, sid, ctxC)
        }
        guard let ptr else { return "" }
        defer { chime_string_free(ptr) }
        return String(cString: ptr)
    }

    /// Applies user custom fillers and optional `BI-12L` contextual polishing to a finalized voice
    /// transcript before committing to the client app. When `nativeWritten` is true, legacy
    /// hardcoded filler-pruning heuristics are bypassed.
    public func polishVoiceTranscript(
        controllerKey: ObjectIdentifier?,
        transcript: String,
        nativeWritten: Bool = false
    ) -> String {
        guard let handle, !transcript.isEmpty else { return transcript }
        let sid = slotStore.sessionId(for: controllerKey)
        let ptr: UnsafeMutablePointer<CChar>? = transcript.withCString { cStr in
            chime_voice_polish_transcript(handle, sid, cStr, nativeWritten)
        }
        guard let ptr else { return transcript }
        defer { chime_string_free(ptr) }
        return String(cString: ptr)
    }

    /// Applies user custom fillers and optional `BI-12L` contextual polishing to a finalized voice
    /// transcript off `@MainActor` so legacy synchronous LM scoring never stalls `IMKServer`.
    public func polishVoiceTranscriptAsync(
        controllerKey: ObjectIdentifier?,
        transcript: String,
        nativeWritten: Bool = false,
        completion: @escaping @MainActor (String) -> Void
    ) {
        guard let handle, !transcript.isEmpty else {
            completion(transcript)
            return
        }
        let sid = slotStore.sessionId(for: controllerKey)
        let rawAddr = UInt(bitPattern: handle)
        Self.voicePersistenceQueue.async {
            let result: String = if let ptr = OpaquePointer(bitPattern: rawAddr),
                                    let outPtr = transcript.withCString({ cStr in
                                        chime_voice_polish_transcript(ptr, sid, cStr, nativeWritten)
                                    })
            {
                {
                    defer { chime_string_free(outPtr) }
                    return String(cString: outPtr)
                }()
            } else {
                transcript
            }
            DispatchQueue.main.async {
                completion(result)
            }
        }
    }

    /// Records a finalized voice commit into session rolling context & passive keyboard-retype
    /// correction tracking asynchronously off `@MainActor` (preserving strict FIFO order on
    /// `voicePersistenceQueue`).
    public func recordVoiceCommit(controllerKey: ObjectIdentifier?, committed: String) {
        guard let handle, !committed.isEmpty else { return }
        let targetKey = controllerKey ?? activeControllerKey
        let sid = slotStore.sessionId(for: targetKey)
        if let targetKey {
            noteLocalEmission(controllerKey: targetKey)
        }
        let rawAddr = UInt(bitPattern: handle)
        Self.voicePersistenceQueue.async {
            guard let ptr = OpaquePointer(bitPattern: rawAddr) else { return }
            committed.withCString { cStr in
                chime_voice_record_commit(ptr, sid, cStr)
            }
        }
    }

    /// Records an explicit voice repair (`[REPLACE]` or Selection-as-Replace) asynchronously off
    /// `@MainActor` so SQLite writes never stall `IMKServer`.
    public func recordVoiceCorrection(
        controllerKey: ObjectIdentifier?,
        oldText: String,
        newText: String
    ) {
        guard let handle, !oldText.isEmpty else { return }
        let sid = slotStore.sessionId(for: controllerKey)
        let rawAddr = UInt(bitPattern: handle)
        Self.voicePersistenceQueue.async {
            guard let ptr = OpaquePointer(bitPattern: rawAddr) else { return }
            oldText.withCString { oldC in
                newText.withCString { newC in
                    chime_voice_record_correction(ptr, sid, oldC, newC)
                }
            }
        }
    }

    /// Persists a structured flight-recorder voice debug event (`voice_debug_log` +
    /// `input_timeline`) into local SQLite (`user_store.db`) asynchronously off `@MainActor`.
    public func recordVoiceDebugEvent(
        controllerKey: ObjectIdentifier?,
        payloadJSON: String
    ) {
        guard let handle, !payloadJSON.isEmpty else { return }
        let sid = slotStore.sessionId(for: controllerKey)
        let rawAddr = UInt(bitPattern: handle)
        Self.voicePersistenceQueue.async {
            guard let ptr = OpaquePointer(bitPattern: rawAddr) else { return }
            payloadJSON.withCString { cStr in
                chime_voice_record_debug_event(ptr, sid, cStr)
            }
        }
    }

    /// Runs local daily proper-noun consolidation (100% offline, < 30 ms; no-op unless >= 24h
    /// elapsed or `force == true`, `clade:RFC-119`).
    @discardableResult
    public func consolidatePersonalEntities(force: Bool = false) -> UInt32 {
        guard let handle else { return 0 }
        return chime_engine_consolidate_entities(handle, force)
    }

    /// Runs the `RFC-121` Nightly Personalization Flywheel (implicit edit mining, personal
    /// confusion graph, keyboard reranker head, pure-Metal BI-12L Micro-LoRA, and 60-case canary
    /// shadow dual-gate) and returns the structured report.
    @discardableResult
    public func runNightlyEvolution(
        force: Bool = false,
        enableLora: Bool = true
    ) -> ChimeDailyEvolutionReportDTO? {
        guard let handle,
              let ptr = chime_engine_run_nightly_evolution_json(handle, force, enableLora)
        else { return nil }
        defer { chime_string_free(ptr) }
        let raw = String(cString: ptr)
        guard let data = raw.data(using: .utf8) else { return nil }
        return try? JSONDecoder().decode(ChimeDailyEvolutionReportDTO.self, from: data)
    }

    /// Fetches recent daily evolution reports and all persisted personal confusion mappings for
    /// the Settings transparency panel (`clade:RFC-121` §5.3).
    public func fetchEvolutionStatus(reportLimit: UInt32 = 7) -> ChimeEvolutionStatusDTO {
        guard let handle,
              let ptr = chime_engine_evolution_status_json(handle, reportLimit)
        else {
            return ChimeEvolutionStatusDTO(reports: [], confusions: [])
        }
        defer { chime_string_free(ptr) }
        let raw = String(cString: ptr)
        guard let data = raw.data(using: .utf8),
              let decoded = try? JSONDecoder().decode(ChimeEvolutionStatusDTO.self, from: data)
        else {
            return ChimeEvolutionStatusDTO(reports: [], confusions: [])
        }
        return decoded
    }

    @discardableResult
    public func upsertPersonalConfusion(
        slip: String,
        canonical: String,
        confirmCount: UInt32 = 2
    ) -> Bool {
        guard let handle else { return false }
        return slip.withCString { sPtr in
            canonical.withCString { cPtr in
                chime_engine_upsert_personal_confusion(handle, sPtr, cPtr, confirmCount)
            }
        }
    }

    @discardableResult
    public func setPersonalConfusionEnabled(slip: String, enabled: Bool) -> Bool {
        guard let handle else { return false }
        return slip.withCString { sPtr in
            chime_engine_set_personal_confusion_enabled(handle, sPtr, enabled)
        }
    }

    @discardableResult
    public func deletePersonalConfusion(slip: String) -> Bool {
        guard let handle else { return false }
        return slip.withCString { sPtr in
            chime_engine_delete_personal_confusion(handle, sPtr)
        }
    }

    @discardableResult
    public func rollbackPersonalization() -> Bool {
        guard let handle else { return false }
        return chime_engine_rollback_personalization(handle)
    }

    public func resetPersonalization() {
        guard let handle else { return }
        chime_engine_reset_personalization(handle)
    }

    public func caretRect(for controllerKey: ObjectIdentifier) -> NSRect {
        liveCaretOrMouseRect(for: controllerKey)
    }

    public func hadMarkedPreedit(for controllerKey: ObjectIdentifier) -> Bool {
        slotStore[controllerKey]?.hadMarkedPreedit ?? false
    }

    public func setHadMarkedPreedit(for controllerKey: ObjectIdentifier, value: Bool) {
        slotStore.updateSlot(controllerKey) { $0.hadMarkedPreedit = value }
    }

    public func ensureSlot(controllerKey: ObjectIdentifier, client: AnyObject?) {
        if slotStore.ensureExistingSlot(controllerKey: controllerKey, client: client) {
            return
        }
        let bundleId = (client as? IMKTextInput).map(ChimeSafeIMK.safeBundleIdentifier(of:)) ?? ""
        ChimeDiagnostics.shared.noteActiveClient(bundleId: bundleId)
        activate(controllerKey: controllerKey, appBundleId: bundleId, client: client)
    }

    public func activate(controllerKey: ObjectIdentifier, appBundleId: String, client: AnyObject?) {
        handleTISInputSourceChanged()
        let mouse = NSEvent.mouseLocation
        let defaultRect = NSRect(x: mouse.x, y: mouse.y - 18, width: 1, height: 18)
        slotStore.activate(
            controllerKey: controllerKey,
            client: client,
            defaultCaretRect: defaultRect
        ) { [handle] in
            guard let handle else { return nil }
            return appBundleId.withCString { cStr in
                chime_session_create(handle, cStr)
            }
        }
    }

    public func deactivate(controllerKey: ObjectIdentifier) {
        ChimeVoiceController.shared.controllerDeactivated(controllerKey)
        pollTasks.removeValue(forKey: controllerKey)?.cancel()
        let removedSessionId = slotStore.deactivate(controllerKey: controllerKey)
        CandidatePanel.shared.hide()
        StatusToastPanel.shared.hide()
        syncMenuBarEnBadge()
        guard let sid = removedSessionId, let handle else {
            return
        }
        chime_session_destroy(handle, sid)
    }

    public func reset(controllerKey: ObjectIdentifier) {
        CandidatePanel.shared.hide()
        guard let slot = slotStore[controllerKey], let handle, slot.sessionId != 0 else { return }
        chime_reset_session(handle, slot.sessionId)
    }

    public func noteKeyActivityDuringShift() {
        modifierToggleState.noteNonModifierActivity()
    }

    public func isMidInlineEnglishWord(controllerKey: ObjectIdentifier) -> Bool {
        slotStore[controllerKey]?.inInlineEnglishWord ?? false
    }

    public func setInInlineEnglishWord(controllerKey: ObjectIdentifier, value: Bool) {
        slotStore.updateSlot(controllerKey) { $0.inInlineEnglishWord = value }
    }

    public func surroundingSyncState(for controllerKey: ObjectIdentifier) -> ChimeSurroundingSyncState {
        slotStore[controllerKey]?.surroundingSync ?? ChimeSurroundingSyncState()
    }

    public func setSurroundingSyncState(
        _ state: ChimeSurroundingSyncState,
        for controllerKey: ObjectIdentifier
    ) {
        slotStore.updateSlot(controllerKey) { $0.surroundingSync = state }
    }

    public func noteLocalEmission(controllerKey: ObjectIdentifier) {
        slotStore.updateSlot(controllerKey) { $0.noteLocalEmission() }
    }

    public func noteSurroundingContextInvalidated(controllerKey: ObjectIdentifier) {
        slotStore.updateSlot(controllerKey) { $0.noteSurroundingContextInvalidated() }
    }

    /// Tears down any active composition before passing a `Command` shortcut straight to the host.
    /// Returns `true` only if the caller must also clear marked text on the `IMKTextInput` client;
    /// when idle, performs ZERO IMK client IPC so non-native shortcut dispatchers (e.g. Qt/Telegram
    /// `Cmd+W`) receive the event untouched.
    public func clearActiveCompositionForShortcut(controllerKey: ObjectIdentifier) -> Bool {
        setInInlineEnglishWord(controllerKey: controllerKey, value: false)
        // Pure in-process Rust call (zero IMK IPC): clear stale `left_context` so Cmd+A/V/X/Z
        // never leaks a prior Chinese character into Pangu auto-spacing on the next English key.
        noteSurroundingContextInvalidated(controllerKey: controllerKey)
        syncSurroundingContext(controllerKey: controllerKey, leftContext: "")
        let hadMarked = hadMarkedPreedit(for: controllerKey)
        let panelVisible = CandidatePanel.shared.isVisible
        guard hadMarked || panelVisible else { return false }
        reset(controllerKey: controllerKey)
        if hadMarked {
            setHadMarkedPreedit(for: controllerKey, value: false)
        }
        return hadMarked
    }

    @discardableResult
    public func commitComposition(controllerKey: ObjectIdentifier) -> ChimeResponse? {
        setInInlineEnglishWord(controllerKey: controllerKey, value: false)
        guard let slot = slotStore[controllerKey], let handle, slot.sessionId != 0 else { return nil }
        let rawPtr = chime_commit_composition(handle, slot.sessionId)
        let resp = decodeAndFree(rawPtr)
        if !resp.committed_text.isEmpty {
            noteLocalEmission(controllerKey: controllerKey)
        }
        if resp.candidates.isEmpty && resp.ghost_text.isEmpty {
            CandidatePanel.shared.hide()
        } else {
            CandidatePanel.shared.update(response: resp, caretRect: slot.lastCaretRect)
        }
        return resp
    }

    public func syncSurroundingContext(
        controllerKey: ObjectIdentifier,
        leftContext: String,
        rightContext: String = ""
    ) {
        guard let slot = slotStore[controllerKey], let handle, slot.sessionId != 0 else { return }
        leftContext.withCString { leftPtr in
            rightContext.withCString { rightPtr in
                chime_sync_context_ex(handle, slot.sessionId, leftPtr, rightPtr)
            }
        }
        refreshLiveContext(secureInput: false, force: false)
    }

    public func registerClient(controllerKey: ObjectIdentifier, client: AnyObject) {
        slotStore.updateSlot(controllerKey) { $0.lastClientObject = client }
    }

    /// Detects clean modifier taps (`both_shift`, `left_shift`, `right_shift`, `both_control`,
    /// `left_control`, `right_control`, `caps_lock`) across `IMKInputController` and the
    /// global/local `.flagsChanged` monitors, deduplicating dual-delivered events and handling
    /// Carbon IPC events where `keyCode == 0` via NX device modifier flags!
    public func pollModifierToggle(
        controllerKey: ObjectIdentifier?,
        keyCode: UInt16,
        flags: NSEvent.ModifierFlags,
        eventTimestamp: TimeInterval = 0,
        source: String = "unknown"
    ) -> ChimeResponse? {
        guard handle != nil else { return nil }
        if ChimeVoiceController.shared.isActive
            || (cachedConfig.voice.enabled
                && cachedConfig.english_toggle_key == cachedConfig.voice.hotkey)
        {
            modifierToggleState.noteNonModifierActivity()
            return nil
        }
        let now = ProcessInfo.processInfo.systemUptime
        if cachedConfig.english_toggle_key == "caps_lock" {
            // Avoid unnecessary IOKit HID queries on unrelated modifier keys (`Shift`, `Cmd`, etc.).
            guard keyCode == 0x39 else { return nil }
            let hwLock = ChimeHardwareCapsLock.getLockState()
            let action = capsLockToggleState.processFlagsChanged(
                keyCode: keyCode,
                flags: flags,
                eventTimestamp: eventTimestamp,
                now: now,
                hardwareLockState: hwLock
            )
            #if DEBUG
            capsLockLog.debug("caps_lock src=\(source, privacy: .private) capsOn=\(flags.contains(.capsLock), privacy: .private) hwLock=\(String(describing: hwLock), privacy: .private) action=\(String(describing: action), privacy: .private)")
            #endif
            switch action {
            case .none:
                return nil
            case .toggleLanguageAndClearHardwareLock:
                ChimeHardwareCapsLock.setLockState(false)
                capsLockClearSweepTask?.cancel()
                capsLockClearSweepTask = Task { @MainActor [weak self] in
                    for delayMs in [55, 100] {
                        try? await Task.sleep(for: .milliseconds(delayMs))
                        guard !Task.isCancelled, let self else { return }
                        guard self.cachedConfig.english_toggle_key == "caps_lock",
                              !self.capsLockToggleState.isRealCapsLockLatched
                        else {
                            return
                        }
                        if ChimeHardwareCapsLock.getLockState() == true {
                            ChimeHardwareCapsLock.setLockState(false)
                        }
                    }
                }
                return performToggleEnglish(controllerKey: controllerKey)
            case .engagedRealCapsLockDirectly:
                capsLockClearSweepTask?.cancel()
                capsLockClearSweepTask = nil
                if cachedConfig.show_status_toast {
                    let rect = CandidatePanel.shared.activeAnchorCaret
                        ?? liveCaretOrMouseRect(for: controllerKey)
                    StatusToastPanel.shared.show(badge: "⇪ 大写", caretRect: rect)
                }
                return nil
            case .disengagedRealCapsLock:
                capsLockClearSweepTask?.cancel()
                capsLockClearSweepTask = nil
                if cachedConfig.show_status_toast {
                    let rect = CandidatePanel.shared.activeAnchorCaret
                        ?? liveCaretOrMouseRect(for: controllerKey)
                    StatusToastPanel.shared.show(badge: "⇪ 小写", caretRect: rect)
                }
                return nil
            }
        }
        guard modifierToggleState.processFlagsChanged(
            toggleRule: cachedConfig.english_toggle_key,
            keyCode: keyCode,
            flags: flags,
            now: now
        ) else {
            return nil
        }
        return performToggleEnglish(controllerKey: controllerKey)
    }

    private func performToggleEnglish(controllerKey: ObjectIdentifier?) -> ChimeResponse {
        guard let handle else { return .unhandled }
        let targetKey = controllerKey ?? activeControllerKey
        let sid = slotStore.sessionId(for: targetKey)
        let resp = decodeAndFree(chime_toggle_english(handle, sid))
        inlineEnglishModeGlobal = resp.inline_english_mode
        if let targetKey, !resp.committed_text.isEmpty {
            noteLocalEmission(controllerKey: targetKey)
        }
        return resp
    }

    public func toggleEnglish(controllerKey: ObjectIdentifier?) -> ChimeResponse {
        let resp = performToggleEnglish(controllerKey: controllerKey)
        syncMenuBarEnBadge()
        return resp
    }

    public func togglePunctuation(controllerKey: ObjectIdentifier?) -> ChimeResponse {
        guard let handle else { return .unhandled }
        let sid = slotStore.sessionId(for: controllerKey)
        let rawPtr = chime_toggle_punctuation(handle, sid)
        return decodeAndFree(rawPtr)
    }

    public func togglePanguSpacing(controllerKey: ObjectIdentifier?) -> ChimeResponse {
        guard let handle else { return .unhandled }
        let sid = slotStore.sessionId(for: controllerKey)
        let rawPtr = chime_toggle_pangu_spacing(handle, sid)
        return decodeAndFree(rawPtr)
    }

    @discardableResult
    public func toggleEnglishAutoCorrect() -> Bool {
        var cfg = getConfig() ?? .default
        cfg.english_auto_correct.toggle()
        _ = setConfig(cfg)
        return cfg.english_auto_correct
    }

    public func toggleGrid(controllerKey: ObjectIdentifier) -> ChimeResponse {
        guard let slot = slotStore[controllerKey], let handle, slot.sessionId != 0 else {
            return .unhandled
        }
        let rawPtr = chime_toggle_grid(handle, slot.sessionId)
        return decodeAndFree(rawPtr)
    }

    public func processKey(
        controllerKey: ObjectIdentifier,
        asciiChar: UInt8,
        keyCode: UInt16,
        shift: Bool,
        hasCommandOrCtrl: Bool,
        secureInput: Bool
    ) -> ChimeResponse {
        activeControllerKey = controllerKey
        modifierToggleState.noteNonModifierActivity()
        guard let slot = slotStore[controllerKey], let handle, slot.sessionId != 0 else {
            return .unhandled
        }

        let spState = signposter.beginInterval("processKey")
        let rawPtr = chime_process_key(
            handle,
            slot.sessionId,
            asciiChar,
            keyCode,
            shift,
            hasCommandOrCtrl,
            secureInput
        )
        let resp = decodeAndFree(rawPtr)
        signposter.endInterval("processKey", spState)
        inlineEnglishModeGlobal = resp.inline_english_mode
        syncMenuBarEnBadge()
        if !resp.candidates.isEmpty || (!resp.committed_text.isEmpty && resp.ghost_text.isEmpty) {
            scheduleAsyncRerankPoll(controllerKey: controllerKey, sessionId: slot.sessionId)
        }
        return resp
    }

    public func selectCandidateFromPanel(controllerKey: ObjectIdentifier, index: Int) -> ChimeResponse {
        pollTasks[controllerKey]?.cancel()
        pollTasks[controllerKey] = nil
        guard let slot = slotStore[controllerKey], let handle, slot.sessionId != 0 else {
            return .unhandled
        }
        let rawPtr = chime_select_candidate(handle, slot.sessionId, index)
        let resp = decodeAndFree(rawPtr)
        if !resp.committed_text.isEmpty {
            noteLocalEmission(controllerKey: controllerKey)
        }
        if !resp.committed_text.isEmpty && resp.ghost_text.isEmpty {
            scheduleAsyncRerankPoll(controllerKey: controllerKey, sessionId: slot.sessionId)
        }
        return resp
    }

    public func updateCandidatePanel(
        controllerKey: ObjectIdentifier,
        response: ChimeResponse,
        observedCaretRect: NSRect?
    ) {
        let spState = signposter.beginInterval("updateCandidatePanel")
        defer { signposter.endInterval("updateCandidatePanel", spState) }
        var caret = NSRect(x: 480, y: 360, width: 1, height: 18)
        if let observedCaretRect {
            slotStore.updateSlot(controllerKey) { $0.recordObservedCaret(observedCaretRect) }
        }
        if let slot = slotStore[controllerKey] {
            caret = slot.lastCaretRect
        }
        CandidatePanel.shared.update(response: response, caretRect: caret)
    }

    public func recordObservedCaretRect(controllerKey: ObjectIdentifier, rect: NSRect?) {
        guard let rect else { return }
        slotStore.updateSlot(controllerKey) { $0.recordObservedCaret(rect) }
    }

    /// Share the marked-text lifecycle between keyboard and candidate-panel selection.
    func nextMarkUpdate(controllerKey: ObjectIdentifier, resp: ChimeResponse) -> ClientMarkUpdate {
        let update = ClientMarkUpdate(previouslyMarked: hadMarkedPreedit(for: controllerKey),
                                      committed: resp.committed_text, preedit: resp.preedit_text)
        setHadMarkedPreedit(for: controllerKey, value: !resp.preedit_text.isEmpty)
        return update
    }

    public func applyResponseToStoredClient(controllerKey: ObjectIdentifier, resp: ChimeResponse) {
        guard let slot = slotStore[controllerKey], let client = slot.lastClientObject as? IMKTextInput else {
            return
        }
        if !resp.committed_text.isEmpty {
            ChimeSafeIMK.safeInsertText(
                resp.committed_text,
                replacementRange: NSRange(location: NSNotFound, length: 0),
                into: client
            )
        }
        nextMarkUpdate(controllerKey: controllerKey, resp: resp).apply(to: client)
        if resp.candidates.isEmpty && resp.ghost_text.isEmpty {
            CandidatePanel.shared.hide()
        } else {
            CandidatePanel.shared.update(response: resp, caretRect: slot.lastCaretRect)
        }
    }

    public func getConfig() -> ChimeConfigDTO? {
        guard let handle else { return nil }
        let rawPtr = chime_get_config_json(handle)
        return decodeGenericAndFree(rawPtr, as: ChimeConfigDTO.self)
    }

    @discardableResult
    public func setConfig(_ config: ChimeConfigDTO) -> Bool {
        guard let handle,
              let data = try? encoder.encode(config),
              let jsonStr = String(data: data, encoding: .utf8)
        else {
            return false
        }
        let ok = jsonStr.withCString { cStr in
            chime_set_config_json(handle, cStr)
        }
        if ok {
            cachedConfig = config
            let usesCapsLock = (config.english_toggle_key == "caps_lock")
            syncCapsLockDelayOverride(enabled: usesCapsLock)
            if !usesCapsLock {
                capsLockClearSweepTask?.cancel()
                capsLockClearSweepTask = nil
                capsLockToggleState.reset(
                    initialCapsLockOn: ChimeHardwareCapsLock.getLockState() ?? false
                )
            }
            ChimeNetworkProxy.setProxyURL(config.network_proxy)
            CandidatePanel.shared.applyTheme(id: config.candidate_theme)
            StatusToastPanel.shared.applyTheme(id: config.candidate_theme)
            VoiceInputPanel.shared.applyTheme(id: config.candidate_theme)
            RewritePreviewPanel.shared.applyTheme(id: config.candidate_theme)
            let idleSecs = config.voice.effectiveIdleTimeoutSecs
            ChimeVoiceController.shared.syncIdleTimeout(idleSecs)
            RewriteManager.shared.syncIdleTimeout(idleSecs)
            CandidatePanel.shared.applyAppearance(config)
            StatusToastPanel.shared.applyAppearance(config)
            VoiceInputPanel.shared.applyAppearance(config)
            RewritePreviewPanel.shared.applyAppearance(config)
            syncMenuBarEnBadge()
        }
        return ok
    }

    public func getStatus() -> ChimeStatusDTO? {
        guard let handle else { return nil }
        let rawPtr = chime_get_status_json(handle)
        return decodeGenericAndFree(rawPtr, as: ChimeStatusDTO.self)
    }

    public func importAsset(url: URL) -> Int64 {
        guard let handle else { return -1 }
        let scoped = url.startAccessingSecurityScopedResource()
        defer {
            if scoped {
                url.stopAccessingSecurityScopedResource()
            }
        }
        return url.path.withCString { cStr in
            chime_import_asset(handle, cStr)
        }
    }

    @discardableResult
    public func removePack(id: String) -> Bool {
        guard let handle else { return false }
        return id.withCString { cStr in
            chime_remove_pack(handle, cStr)
        }
    }

    public func reloadAssets() {
        guard let handle else { return }
        chime_reload_assets(handle)
        if let cfg = getConfig() {
            cachedConfig = cfg
            syncCapsLockDelayOverride(enabled: cfg.english_toggle_key == "caps_lock")
            ChimeNetworkProxy.setProxyURL(cfg.network_proxy)
            CandidatePanel.shared.applyTheme(id: cfg.candidate_theme)
            StatusToastPanel.shared.applyTheme(id: cfg.candidate_theme)
            VoiceInputPanel.shared.applyTheme(id: cfg.candidate_theme)
            RewritePreviewPanel.shared.applyTheme(id: cfg.candidate_theme)
            let idleSecs = cfg.voice.effectiveIdleTimeoutSecs
            ChimeVoiceController.shared.syncIdleTimeout(idleSecs)
            RewriteManager.shared.syncIdleTimeout(idleSecs)
            CandidatePanel.shared.applyAppearance(cfg)
            StatusToastPanel.shared.applyAppearance(cfg)
            VoiceInputPanel.shared.applyAppearance(cfg)
            RewritePreviewPanel.shared.applyAppearance(cfg)
            syncMenuBarEnBadge()
        }
    }

    public func clearUserHabits() {
        guard let handle else { return }
        chime_clear_user_habits(handle)
    }

    public struct UserSyncImportReport: Decodable, Sendable {
        public let habits_merged: Int
        public let bigrams_merged: Int
        public let app_affinity_merged: Int
        public let negative_feedback_merged: Int
        public let total_habits: Int
    }

    public func exportUserSyncData() -> Data? {
        guard let handle, let rawPtr = chime_export_user_sync_json(handle) else { return nil }
        defer { chime_string_free(rawPtr) }
        return String(cString: rawPtr).data(using: .utf8)
    }

    public func importUserSyncData(_ data: Data) -> UserSyncImportReport? {
        guard let handle, let jsonStr = String(data: data, encoding: .utf8) else { return nil }
        let rawPtr: UnsafeMutablePointer<CChar>? = jsonStr.withCString { ptr in
            chime_import_user_sync_json(handle, ptr)
        }
        guard let rawPtr else { return nil }
        defer { chime_string_free(rawPtr) }
        guard let respData = String(cString: rawPtr).data(using: .utf8) else { return nil }
        return try? JSONDecoder().decode(UserSyncImportReport.self, from: respData)
    }

    /// Immediately drains ready async results when woken by the GPU worker push callback
    /// (`clade:RFC-64` M4.2), eliminating fixed polling jitter on the common path.
    func handleAsyncWakeFromWorker() {
        guard let handle, let key = activeControllerKey, let slot = slotStore[key], slot.sessionId != 0 else {
            return
        }
        if let rawPtr = chime_poll_async_rerank(handle, slot.sessionId) {
            let updated = decodeAndFree(rawPtr)
            if !updated.candidates.isEmpty || !updated.ghost_text.isEmpty {
                let spState = signposter.beginInterval("asyncPanelUpdate")
                CandidatePanel.shared.update(
                    response: updated,
                    caretRect: slot.lastCaretRect,
                    preservePosition: true
                )
                signposter.endInterval("asyncPanelUpdate", spState)
            }
            if !chime_has_pending_async_work(handle, slot.sessionId) {
                pollTasks[key]?.cancel()
                pollTasks[key] = nil
            }
        }
    }

    private func scheduleAsyncRerankPoll(controllerKey: ObjectIdentifier, sessionId: UInt64) {
        pollTasks[controllerKey]?.cancel()
        pollTasks[controllerKey] = Task { @MainActor [weak self] in
            // Low-frequency fallback safety net behind the GPU worker push-wake callback
            // (`clade:RFC-64` M4.2): catches any rare coalesced wake across Phase-1 & Phase-2.
            for delayMs in [60, 140, 220] {
                try? await Task.sleep(for: .milliseconds(delayMs))
                if Task.isCancelled { return }
                guard let self, let handle = self.handle, let slot = self.slotStore[controllerKey], slot.sessionId == sessionId else {
                    return
                }
                if let rawPtr = chime_poll_async_rerank(handle, sessionId) {
                    let updated = self.decodeAndFree(rawPtr)
                    if !updated.candidates.isEmpty || !updated.ghost_text.isEmpty {
                        CandidatePanel.shared.update(
                            response: updated,
                            caretRect: slot.lastCaretRect,
                            preservePosition: true
                        )
                    }
                    if !chime_has_pending_async_work(handle, sessionId) {
                        return
                    }
                }
            }
        }
    }

    private func decodeAndFree(_ rawPtr: UnsafeMutablePointer<CChar>?) -> ChimeResponse {
        decodeGenericAndFree(rawPtr, as: ChimeResponse.self) ?? .unhandled
    }

    private func decodeGenericAndFree<T: Decodable>(_ rawPtr: UnsafeMutablePointer<CChar>?, as type: T.Type) -> T? {
        guard let rawPtr else { return nil }
        defer { chime_string_free(rawPtr) }
        let jsonStr = String(cString: rawPtr)
        guard let data = jsonStr.data(using: .utf8) else { return nil }
        return try? decoder.decode(type, from: data)
    }
}
