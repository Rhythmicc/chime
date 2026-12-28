import AppKit
import AVFoundation
import Carbon
import CChimeFFI
import Foundation
import InputMethodKit
import os

internal let voiceLog = Logger(subsystem: "app.tyrchen.inputmethod.Chime", category: "voice")

/// Hold-to-talk 100% offline MLX voice dictation controller.
///
/// Architecture (`clade:DES-358`):
/// - Disabled by default (`voice.enabled == false`).
/// - Runs `Qwen3-ASR-0.6B` in an isolated `Chime --voice-worker` subprocess (warm for 120s, then
///   exits to return 100% of Metal unified memory).
/// - Streams live previews inline + HUD while holding the hotkey; commits once via plain
///   `insertText(..., replacementRange: NSNotFound)` on release (zero backward replacement, zero
///   `CGEventTap` / Accessibility requirement).
@MainActor
public final class ChimeVoiceController {
    public static let shared = ChimeVoiceController()
    nonisolated static let sampleRate: Double = 16_000

    private enum Phase {
        case idle
        case arming
        case recording
        case finishing
    }

    private static let fnHoldThreshold: Duration = .milliseconds(80)
    private static let modifierHoldThreshold: Duration = .milliseconds(160)
    private static let escKeyCode: UInt16 = 0x35

    private let handle: OpaquePointer?
    private let capture = VoiceAudioCapture()
    private let decoder = JSONDecoder()

    private var phase: Phase = .idle
    private var hotkeyDown = false
    /// Prevents re-arming during the same physical key hold after a chord, cancel, or completed utterance.
    private var holdDisarmed = false
    private var activeSpec: VoiceHotkeySpec?
    /// Captures a rapid back-to-back hotkey press that arrives while the prior utterance is still
    /// in `.finishing`, so the user never has to release and press `Fn` a second time.
    private var pendingReArmSpec: VoiceHotkeySpec?
    private var finishStartedAt: CFAbsoluteTime?
    /// Counts consecutive 33 ms poll ticks where `CGEventSource` reports the hotkey up so a single
    /// macOS `Fn` flag flicker never prematurely cuts off mid-sentence recording.
    private var missedHoldPollCount = 0
    private var currentStopReason = "fn_up"
    private var armTask: Task<Void, Never>?
    private var pollTask: Task<Void, Never>?
    private struct RecentVoiceCommit {
        let controllerKey: ObjectIdentifier
        let text: String
        let utf16Length: Int
        let endLocation: Int
        let committedAt: Date
    }

    /// Weakly binds an active voice dictation session to a live `IMKTextInput` client so a
    /// deactivated or destroyed XPC proxy is never retained or written to.
    private final class VoiceTargetBinding {
        let controllerKey: ObjectIdentifier
        weak var clientObject: AnyObject?
        let bundleId: String
        var caret: NSRect
        let initialSelection: NSRange
        let initialDocumentLength: Int?
        var deactivatedWhileHeld: Bool = false

        init(
            controllerKey: ObjectIdentifier,
            clientObject: AnyObject?,
            bundleId: String,
            caret: NSRect,
            initialSelection: NSRange,
            initialDocumentLength: Int?
        ) {
            self.controllerKey = controllerKey
            self.clientObject = clientObject
            self.bundleId = bundleId
            self.caret = caret
            self.initialSelection = initialSelection
            self.initialDocumentLength = initialDocumentLength
        }

        var liveClient: IMKTextInput? {
            guard !deactivatedWhileHeld else { return nil }
            return clientObject as? IMKTextInput
        }
    }

    private var armedTarget: VoiceTargetBinding?
    private var target: VoiceTargetBinding?
    /// Monotonic token invalidating any in-flight off-main post-processing if a new dictation
    /// starts, cancels, or loses focus before delivery completes.
    private var finalizeGeneration: UInt64 = 0
    /// Strictly `@MainActor`-owned delivery context awaiting an off-main polish or intent check.
    private var pendingDelivery: PendingDeliveryContext?
    private static let postProcessQueue = DispatchQueue(
        label: "app.tyrchen.chime.voice.postprocess",
        qos: .userInitiated
    )
    /// Active clipboard-fallback dictation session (no focused text input; copies result to pasteboard, #23).
    private var activeClipboardMode = false
    /// Active session initiated via local DistributedNotification / CLI IPC (`--voice-start`, #36).
    private var activeIpcDriven = false
    /// Active hands-free recording latched via `.hybrid` short tap or `.toggle` mode (`GitHub #87`).
    private var activeHandsFree = false
    /// Monotonic timestamp when the current clean hotkey press began (for `.hybrid` tap vs hold).
    private var pressStartedAt: CFAbsoluteTime?
    /// True if any non-hotkey keyDown, chord modifier, or mouse click occurred during the current press.
    private var hadActivityDuringPress = false
    private var ipcObservers: [NSObjectProtocol] = []
    private var hasMarkedText = false
    private var lastText = ""
    private var lastReplacePrev = false
    private var activeNativeWritten = false
    private var activeSelectedText: String?
    private var activeSelectedRange: NSRange?
    private var activeCaretRect: NSRect = .zero
    private var activeExplicitRewrite = false
    private var activePrevCommit: RecentVoiceCommit?
    private var lastVoiceCommit: RecentVoiceCommit?

    private struct ActiveRewriteSession {
        let controllerKey: ObjectIdentifier
        weak var clientObject: AnyObject?
        let originalRange: NSRange
        let originalText: String
        let anchorCaret: NSRect
        var rawSpokenText: String
        var latestInstruction: String
        var latestOutput: String
        var history: [RewriteFollowUpTurn]

        var client: IMKTextInput? {
            clientObject as? IMKTextInput
        }
    }
    private var activeRewriteSession: ActiveRewriteSession?
    private var rewriteFollowUpArmed = false
    private static let tabKeyCode: UInt16 = 48
    /// Rolling finalized segments already committed during the current long dictation session.
    private var sessionCommittedText = ""
    /// RAM-only copy of the most recent completed dictation transcript (never persisted to disk)
    /// so users can recover text in 1 click if a third-party app ever ignores `insertText`.
    public private(set) var lastCompletedTranscript = ""

    public static let ipcStartNotification = Notification.Name("app.tyrchen.inputmethod.Chime.voice.start")
    public static let ipcStopNotification = Notification.Name("app.tyrchen.inputmethod.Chime.voice.stop")
    public static let ipcCancelNotification = Notification.Name("app.tyrchen.inputmethod.Chime.voice.cancel")

    private init() {
        handle = chime_voice_new()
        registerLocalVoiceIpc()
    }

    /// Registers official local IPC triggers (`--voice-start` / `--voice-stop` / `--voice-cancel`)
    /// so mouse side-button tools (Karabiner / Logi / Keychron / BetterTouchTool) can drive Chime
    /// voice dictation directly with zero modifier-key conflict (GitHub #36).
    private func registerLocalVoiceIpc() {
        let dnc = DistributedNotificationCenter.default()
        ipcObservers.append(
            dnc.addObserver(forName: Self.ipcStartNotification, object: nil, queue: .main) { [weak self] _ in
                Task { @MainActor in
                    self?.handleIpcStart()
                }
            }
        )
        ipcObservers.append(
            dnc.addObserver(forName: Self.ipcStopNotification, object: nil, queue: .main) { [weak self] _ in
                Task { @MainActor in
                    self?.handleIpcStop()
                }
            }
        )
        ipcObservers.append(
            dnc.addObserver(forName: Self.ipcCancelNotification, object: nil, queue: .main) { [weak self] _ in
                Task { @MainActor in
                    self?.handleIpcCancel()
                }
            }
        )
    }

    public func handleIpcStart() {
        let voice = ChimeEngineBridge.shared.currentConfig.voice
        guard voice.enabled, !IsSecureEventInputEnabled() else { return }
        guard phase == .idle || phase == .arming else { return }
        cancelArming()
        activeIpcDriven = true
        let spec = VoiceHotkeySpec.spec(for: voice.hotkey)
        startRecording(spec, ipcDriven: true)
    }

    public func handleIpcStop() {
        switch phase {
        case .recording:
            finishRecording(reason: "ipc_stop")
        case .arming:
            cancelArming()
        case .idle, .finishing:
            break
        }
    }

    public func handleIpcCancel() {
        if phase != .idle {
            cancelSession()
        }
    }

    /// Classifies `(selectedText, utterance)` via the shared Rust router (safe to call off
    /// `@MainActor` so the optional `rewrite-worker.sock` RPC never blocks `IMKServer`).
    private nonisolated static func classifySelectionIntent(
        selectedText: String,
        utterance: String,
        explicit: Bool
    ) -> Bool {
        selectedText.withCString { selC in
            utterance.withCString { uttC in
                chime_classify_selection_intent(selC, uttC, explicit) == 1
            }
        }
    }

    /// Streams an offline rewrite inside `RewritePreviewPanel` without mutating the host document
    /// until the user explicitly confirms (`Enter`), guaranteeing atomic 1-step `Cmd+Z` Undo.
    private func launchRewritePreview(session: ActiveRewriteSession) {
        if RewriteManager.shouldEvictVoiceWorkerBeforeRewrite(), let handle {
            chime_voice_shutdown_worker(handle)
        }

        let panel = RewritePreviewPanel.shared
        panel.onAcceptReplace = { [weak self] finalText in
            self?.commitRewriteAtomically(finalText: finalText)
        }
        panel.onFollowUpVoice = { [weak self] in
            guard let self else { return }
            self.rewriteFollowUpArmed = true
            let hotkey = VoiceHotkeySpec.spec(for: ChimeEngineBridge.shared.currentConfig.voice.hotkey).label
            StatusToastPanel.shared.show(badge: "按住 \(hotkey) 说出微调指令", caretRect: session.anchorCaret)
        }
        panel.onInsertRawSpeech = { [weak self] in
            self?.fallbackInsertRawSpokenText()
        }
        panel.onCopy = { [weak self] finalText in
            NSPasteboard.general.clearContents()
            NSPasteboard.general.setString(finalText, forType: .string)
            self?.activeRewriteSession = nil
            self?.rewriteFollowUpArmed = false
            RewritePreviewPanel.shared.dismiss()
            StatusToastPanel.shared.show(badge: "已复制改写结果", caretRect: session.anchorCaret)
        }
        panel.onCancel = { [weak self] in
            RewriteManager.shared.cancelActiveRewrite()
            self?.activeRewriteSession = nil
            self?.rewriteFollowUpArmed = false
            RewritePreviewPanel.shared.dismiss()
        }

        panel.present(
            anchor: session.anchorCaret,
            instruction: session.latestInstruction,
            statusText: "正在本地流式改写…"
        )

        let manager = RewriteManager.shared
        manager.onDelta = { [weak self] _, accumulated, tokens, tokPerSec in
            self?.activeRewriteSession?.latestOutput = accumulated
            RewritePreviewPanel.shared.updateStreaming(
                text: accumulated,
                tokensGenerated: tokens,
                tokensPerSecond: tokPerSec
            )
        }
        manager.onDone = { [weak self] _, stats in
            self?.activeRewriteSession?.latestOutput = stats.finalText
            RewritePreviewPanel.shared.markCompleted(
                finalText: stats.finalText,
                tokensGenerated: stats.tokensGenerated,
                ttftMs: stats.ttftMs,
                totalMs: stats.totalMs
            )
        }
        manager.onError = { _, message in
            RewritePreviewPanel.shared.showError(message)
        }

        _ = manager.startRewrite(
            selectedText: session.originalText,
            instruction: session.latestInstruction,
            followUpHistory: session.history
        )
    }

    private func commitRewriteAtomically(finalText: String) {
        guard let session = activeRewriteSession else {
            RewritePreviewPanel.shared.dismiss()
            return
        }
        activeRewriteSession = nil
        rewriteFollowUpArmed = false
        RewritePreviewPanel.shared.dismiss()

        guard let client = session.client,
              ChimeEngineBridge.shared.isControllerActive(session.controllerKey)
        else {
            NSPasteboard.general.clearContents()
            NSPasteboard.general.setString(finalText, forType: .string)
            StatusToastPanel.shared.show(badge: "输入框已失焦，改写结果已复制到剪贴板", caretRect: session.anchorCaret)
            return
        }

        let currentSel = ChimeSafeIMK.safeSelectedRange(of: client)
        let currentSelectedText = (currentSel.location != NSNotFound && currentSel.length > 0)
            ? ChimeSafeIMK.safeAttributedSubstring(of: client, range: currentSel)?
                .trimmingCharacters(in: .whitespacesAndNewlines)
            : nil

        // Three-tuple WYSIWYG safety verification: refuse to overwrite if selection moved or changed!
        if currentSel == session.originalRange && currentSelectedText == session.originalText {
            ChimeSafeIMK.safeInsertText(finalText, replacementRange: session.originalRange, into: client)
            ChimeEngineBridge.shared.recordVoiceCommit(controllerKey: session.controllerKey, committed: finalText)
        } else {
            NSPasteboard.general.clearContents()
            NSPasteboard.general.setString(finalText, forType: .string)
            StatusToastPanel.shared.show(badge: "选区已变化，改写结果已复制到剪贴板", caretRect: session.anchorCaret)
        }
    }

    private func fallbackInsertRawSpokenText() {
        guard let session = activeRewriteSession else {
            RewritePreviewPanel.shared.dismiss()
            return
        }
        RewriteManager.shared.cancelActiveRewrite()
        activeRewriteSession = nil
        rewriteFollowUpArmed = false
        RewritePreviewPanel.shared.dismiss()
        if let client = session.client,
           ChimeEngineBridge.shared.isControllerActive(session.controllerKey)
        {
            insertTextSafely(session.rawSpokenText, into: client)
        } else {
            NSPasteboard.general.clearContents()
            NSPasteboard.general.setString(session.rawSpokenText, forType: .string)
            StatusToastPanel.shared.show(badge: "输入框已失焦，语音内容已复制到剪贴板", caretRect: session.anchorCaret)
        }
        if session.originalText.utf16.count <= 80 {
            ChimeEngineBridge.shared.recordVoiceCorrection(
                controllerKey: session.controllerKey,
                oldText: session.originalText,
                newText: session.rawSpokenText
            )
        }
    }

    public static func hotkeyLabel(_ hotkey: String) -> String {
        VoiceHotkeySpec.spec(for: hotkey).label
    }

    public var isActive: Bool {
        phase != .idle
    }

    /// Synchronizes the idle auto-exit timeout (`0` = resident; `> 0` = seconds before unload)
    /// into `--voice-worker`.
    public func syncIdleTimeout(_ secs: UInt64) {
        if let handle {
            chime_voice_set_idle_timeout(handle, secs)
        }
    }

    /// Terminates the warm `--voice-worker` subprocess immediately (e.g. when user disables voice
    /// or cleans up local model files).
    public func shutdownWorker() {
        cancelSession()
        if let handle {
            chime_voice_shutdown_worker(handle)
        }
    }

    /// Immediately releases both `--voice-worker` and `--rewrite-worker` unified memory on demand.
    public func releaseLoadedModelsNow() {
        shutdownWorker()
        RewriteManager.shared.shutdownWorker()
    }

    // MARK: - Event intake

    public func handleFlagsChanged(keyCode: UInt16, flags: NSEvent.ModifierFlags) {
        let voice = ChimeEngineBridge.shared.currentConfig.voice
        guard voice.enabled else {
            cancelArming()
            hotkeyDown = false
            holdDisarmed = false
            return
        }
        let spec = VoiceHotkeySpec.spec(for: voice.hotkey)
        let hardwareRaw: UInt = if (flags.rawValue & VoiceHotkeySpec.allDeviceMasks) == 0 && flags.contains(spec.flag) {
            UInt(CGEventSource.flagsState(.combinedSessionState).rawValue)
        } else {
            0
        }
        let down = spec.isDown(
            keyCode: keyCode,
            flags: flags,
            hardwareRawFlags: hardwareRaw,
            previousDown: hotkeyDown
        )
        let otherHeld = spec.hasOtherChordModifiers(flags)
        let triggerMode = VoiceTriggerMode.resolve(voice.trigger_mode)
        let now = CFAbsoluteTimeGetCurrent()

        if !down {
            holdDisarmed = false
        }

        let phaseKind: VoiceTriggerPolicy.PhaseKind = switch phase {
        case .idle: .idle
        case .arming: .arming
        case .recording: .recording
        case .finishing: .finishing
        }
        let pressDuration = pressStartedAt.map { now - $0 }
        let decision = VoiceTriggerPolicy.evaluateFlagsChange(
            mode: triggerMode,
            phase: phaseKind,
            down: down,
            otherHeld: otherHeld,
            holdDisarmed: holdDisarmed,
            activeHandsFree: activeHandsFree,
            pressDurationSecs: pressDuration,
            hadActivityDuringPress: hadActivityDuringPress
        )
        hotkeyDown = down

        switch decision {
        case .none:
            break
        case .beginArming:
            pressStartedAt = now
            hadActivityDuringPress = false
            beginArming(spec)
        case .disarmChord:
            holdDisarmed = true
            hadActivityDuringPress = true
            if phase == .arming {
                cancelArming()
            }
        case .cancelArming:
            cancelArming()
        case .startHandsFreeImmediately:
            armTask?.cancel()
            armTask = nil
            pressStartedAt = nil
            startRecording(spec, ipcDriven: false, handsFree: true)
        case .latchHandsFree:
            activeHandsFree = true
            missedHoldPollCount = 0
            pressStartedAt = nil
            voiceLog.info("voice dictation latched into hands-free mode (\(spec.label, privacy: .public))")
            VoiceInputPanel.shared.update(
                text: joinSegment(sessionCommittedText, lastText),
                level: 0,
                elapsedMs: 0,
                hotkeyLabel: activeHudLabel(spec: spec),
                errorMessage: nil,
                listening: true,
                loadingModel: false
            )
        case .finishHold:
            pressStartedAt = nil
            finishRecording(reason: "fn_up")
        case .finishHandsFree:
            holdDisarmed = true
            pressStartedAt = nil
            finishRecording(reason: "toggle_stop")
        case .queueReArm:
            pendingReArmSpec = spec
        case .clearPendingReArm:
            pendingReArmSpec = nil
        }
    }

    /// Returns `true` when the keyDown event is consumed by active dictation.
    public func interceptKeyDown(keyCode: UInt16, flags: NSEvent.ModifierFlags) -> Bool {
        switch phase {
        case .idle:
            return false
        case .arming:
            holdDisarmed = true
            hadActivityDuringPress = true
            cancelArming()
            return false
        case .recording:
            if keyCode == Self.escKeyCode {
                holdDisarmed = true
                // Defer teardown off the synchronous `IMKInputController.handle(_:client:)` stack
                // so clearing marked text never re-enters a waiting Chromium/AppKit client.
                DispatchQueue.main.async { [weak self] in
                    self?.cancelSession()
                }
            } else if keyCode == Self.tabKeyCode,
                      activeSelectedText != nil,
                      RewriteManager.shared.installedPackDirectory() != nil
            {
                activeExplicitRewrite.toggle()
                StatusToastPanel.shared.show(
                    badge: activeExplicitRewrite ? "已切换至选区改写模式" : "已切回语音直接输入",
                    caretRect: activeCaretRect
                )
            }
            return true
        case .finishing:
            if keyCode == Self.escKeyCode {
                holdDisarmed = true
                DispatchQueue.main.async { [weak self] in
                    self?.cancelSession()
                }
                return true
            }
            guard !IsSecureEventInputEnabled(), ChimeEngineBridge.shared.currentConfig.voice.enabled else {
                DispatchQueue.main.async { [weak self] in
                    self?.cancelSession()
                }
                return false
            }
            let latest = handle.flatMap { snapshot($0) }
            if let chunks = latest?.commit_chunks, !chunks.isEmpty {
                commitRollingChunks(chunks)
            }
            if latest?.state == "done" {
                let isReplace = latest?.replace_prev ?? false
                let isNoop = latest?.noop ?? false
                let tail = (isReplace || isNoop || !(latest?.text.isEmpty ?? true)) ? (latest?.text ?? "") : lastText
                endSession(
                    commit: tail,
                    replacePrev: isReplace,
                    noop: isNoop,
                    error: latest?.error,
                    limitReached: latest?.limit_reached ?? false,
                    debugTrace: latest?.debug
                )
                return false
            }
            // Protect in-flight final decoding (especially short <2s utterances with no live preview
            // yet) from being silently destroyed by an accidental keypress during the first 1.8s;
            // `Esc` above still cancels immediately.
            let finishingElapsed = finishStartedAt.map { CFAbsoluteTimeGetCurrent() - $0 } ?? 0
            if lastText.isEmpty && finishingElapsed < 1.8 {
                return true
            }
            endSession(
                commit: lastText,
                error: latest?.error,
                limitReached: latest?.limit_reached ?? false,
                debugTrace: latest?.debug
            )
            return false
        }
    }

    public func noteMouseDown() {
        if phase == .arming {
            holdDisarmed = true
            hadActivityDuringPress = true
        }
        cancelArming()
    }

    /// Re-binds an active recording session after a transient Chromium/Electron focus bounce
    /// where `deactivateServer` paused client writes while the physical hotkey stayed held.
    public func controllerActivated(
        _ key: ObjectIdentifier,
        clientObject: AnyObject?,
        bundleId: String
    ) {
        guard phase == .recording || phase == .finishing,
              let existing = target,
              existing.deactivatedWhileHeld,
              let clientObject
        else {
            return
        }
        target = VoiceTargetBinding(
            controllerKey: key,
            clientObject: clientObject,
            bundleId: bundleId.isEmpty ? existing.bundleId : bundleId,
            caret: existing.caret,
            initialSelection: NSRange(location: NSNotFound, length: 0),
            initialDocumentLength: nil
        )
        hasMarkedText = false
        voiceLog.info("re-bound active voice target after transient focus reactivation")
    }

    public func controllerDeactivated(_ key: ObjectIdentifier) {
        cancelArming()
        guard let target, target.controllerKey == key, phase != .idle else { return }

        // Transient focus/popover redraws in Chromium/Electron/WebViews can fire
        // `deactivateServer` while the user is STILL physically holding `Fn`. Pause ALL client
        // XPC writes immediately (never write to a deactivated client!), while keeping recording
        // alive in the floating HUD so a transient re-activation can re-bind cleanly.
        if phase == .recording, !activeHandsFree, !activeIpcDriven, let spec = activeSpec {
            let cgRaw = UInt(CGEventSource.flagsState(.combinedSessionState).rawValue)
            let held = NSEvent.ModifierFlags(rawValue: cgRaw)
            if spec.isDown(keyCode: 0, flags: held, hardwareRawFlags: cgRaw, previousDown: true) {
                target.deactivatedWhileHeld = true
                hasMarkedText = false
                voiceLog.info("pausing client writes on transient controllerDeactivated while hotkey still held")
                return
            }
        }

        // CRITICAL: NEVER invoke `client.insertText` / `setMarkedText` / `selectedRange`
        // synchronously inside `IMKInputController.deactivateServer(_:)` — Chromium's
        // `RenderWidgetHostViewCocoa` is mid-deactivation and re-entrant IMK XPC deadlocks the
        // browser main thread. Rescue any recognized text strictly in-process to clipboard + HUD.
        let latest = handle.flatMap { snapshot($0) }
        var rescuedUncommitted = ""
        if let chunks = latest?.commit_chunks {
            for chunk in chunks where !chunk.isEmpty {
                rescuedUncommitted = joinSegment(rescuedUncommitted, chunk)
            }
        }
        let tail = !(latest?.text.isEmpty ?? true) ? (latest?.text ?? "") : lastText
        if !tail.isEmpty {
            rescuedUncommitted = joinSegment(rescuedUncommitted, tail)
        }
        if let handle {
            chime_voice_cancel(handle)
        }
        abortSessionForFocusLoss(
            rescuedUncommitted: rescuedUncommitted,
            debugTrace: latest?.debug
        )
    }

    /// Tears down an active session on genuine focus loss with ZERO IMK XPC back into the
    /// deactivating host app, rescuing any uncommitted transcript to the pasteboard so nothing is
    /// silently lost.
    private func abortSessionForFocusLoss(
        rescuedUncommitted: String,
        debugTrace: VoiceDebugTraceDTO?
    ) {
        finalizeGeneration &+= 1
        pendingDelivery = nil
        postRollStopTask?.cancel()
        postRollStopTask = nil
        pollTask?.cancel()
        pollTask = nil
        capture.stop()
        if let handle {
            chime_voice_end(handle)
        }
        let targetKey = target?.controllerKey
        let priorCommitted = sessionCommittedText
        let prevCommit = activePrevCommit
        let caretBefore = activeCaretRect
        let nativeWritten = activeNativeWritten

        pendingReArmSpec = nil
        finishStartedAt = nil
        missedHoldPollCount = 0
        currentStopReason = "fn_up"
        target = nil
        activeClipboardMode = false
        activeIpcDriven = false
        activeHandsFree = false
        pressStartedAt = nil
        hadActivityDuringPress = false
        activeSpec = nil
        activePrevCommit = nil
        activeSelectedText = nil
        activeSelectedRange = nil
        activeExplicitRewrite = false
        activeNativeWritten = false
        hasMarkedText = false
        lastText = ""
        lastReplacePrev = false
        sessionCommittedText = ""
        phase = .idle

        let trimmedRescue = rescuedUncommitted.trimmingCharacters(in: .whitespacesAndNewlines)
        let voiceCfg = ChimeEngineBridge.shared.currentConfig.voice
        let cleanedRescue: String = if !trimmedRescue.isEmpty && voiceCfg.output_style != "raw" && nativeWritten {
            ChimeEngineBridge.shared.polishVoiceTranscript(
                controllerKey: targetKey,
                transcript: trimmedRescue,
                nativeWritten: true
            )
        } else {
            trimmedRescue
        }
        let full = joinSegment(priorCommitted, cleanedRescue)
        emitFlightRecorderLog(
            controllerKey: targetKey,
            stopReason: "focus_lost",
            prevCommit: prevCommit?.text ?? "",
            finalText: full,
            debugTrace: debugTrace
        )
        if !full.isEmpty {
            lastCompletedTranscript = full
        }
        if !cleanedRescue.isEmpty {
            let pb = NSPasteboard.general
            pb.clearContents()
            pb.setString(cleanedRescue, forType: .string)
            VoiceInputPanel.shared.flash(
                message: "焦点切换，已识别内容已复制到剪贴板（\(cleanedRescue.count) 字）",
                anchor: caretBefore,
                isError: false
            )
        } else {
            VoiceInputPanel.shared.dismiss()
        }
    }

    // MARK: - Session lifecycle

    private func beginArming(_ spec: VoiceHotkeySpec) {
        // Guard against RunLoop re-entrancy: dual-delivered `.flagsChanged` events from IMK and
        // the global monitor can arrive 1-2 ms apart while `editableVoiceClient()` pumps the
        // RunLoop during synchronous IMK Mach IPC. Setting `phase = .arming` BEFORE any IPC
        // prevents double `AVAudioEngine` spin-up/teardown and generation races in `promoteOrStart`.
        guard phase == .idle else { return }
        let voiceCfg = ChimeEngineBridge.shared.currentConfig.voice
        guard !IsSecureEventInputEnabled() else {
            voiceLog.notice("arm blocked: secure event input active")
            return
        }
        if !voiceCfg.allow_clipboard_fallback && !ChimeEngineBridge.isChimeSelectedInTIS() {
            voiceLog.notice("arm skipped: Chime not selected in TIS")
            return
        }

        phase = .arming

        // Start microphone pre-roll IMMEDIATELY at t=0 ms (BEFORE cross-process IMK/AX focus
        // probing!) so slow Electron/Codex caret checks never delay capture or clip the first
        // syllable (GitHub #36).
        if AVCaptureDevice.authorizationStatus(for: .audio) == .authorized {
            if !VoiceModelManager.shared.installed {
                VoiceModelManager.shared.refresh()
            }
            if VoiceModelManager.shared.installed {
                capture.startPreRoll()
            }
        }

        let check = ChimeEngineBridge.shared.editableVoiceClient()
        // If `Fn` was released or focus left while IMK IPC pumped the RunLoop, `cancelArming()`
        // already reset `phase` back to `.idle` — do not arm a stale timer!
        guard phase == .arming else { return }
        if let active = check.target {
            armedTarget = VoiceTargetBinding(
                controllerKey: active.key,
                clientObject: active.client as AnyObject,
                bundleId: active.bundleId,
                caret: active.caret,
                initialSelection: active.selection,
                initialDocumentLength: active.documentLength
            )
        } else if voiceCfg.allow_clipboard_fallback || check.blockReason == "no_live_caret" {
            // Defer final target verification until threshold expiry: gives newly clicked
            // Electron/WebView editors 80–160 ms to publish a live caret without losing audio
            // (#36), or falls back cleanly to clipboard dictation when enabled (#23).
            armedTarget = nil
        } else {
            capture.stop()
            phase = .idle
            voiceLog.notice("arm skipped: non-editable target (\(check.blockReason ?? "unknown", privacy: .public))")
            return
        }

        voiceLog.notice("arming hold-to-talk for \(spec.label, privacy: .public)")

        let threshold = spec.flag == .function ? Self.fnHoldThreshold : Self.modifierHoldThreshold
        armTask = Task { @MainActor [weak self] in
            try? await Task.sleep(for: threshold)
            guard let self, !Task.isCancelled, self.phase == .arming else { return }
            self.armTask = nil
            var cgRaw = UInt(CGEventSource.flagsState(.combinedSessionState).rawValue)
            var held = NSEvent.ModifierFlags(rawValue: cgRaw)
            var stillDown = spec.isDown(
                keyCode: 0,
                flags: held,
                hardwareRawFlags: cgRaw,
                previousDown: true
            )
            // macOS `Fn`/Globe modifier flags can briefly flicker off for 1 frame right after press;
            // re-check once 25 ms later when no key-up `.flagsChanged` arrived before aborting.
            if !stillDown && self.hotkeyDown && spec.flag == .function {
                try? await Task.sleep(for: .milliseconds(25))
                guard !Task.isCancelled, self.phase == .arming else { return }
                cgRaw = UInt(CGEventSource.flagsState(.combinedSessionState).rawValue)
                held = NSEvent.ModifierFlags(rawValue: cgRaw)
                stillDown = spec.isDown(
                    keyCode: 0,
                    flags: held,
                    hardwareRawFlags: cgRaw,
                    previousDown: true
                )
            }
            let clean = !spec.hasOtherChordModifiers(held)
            guard stillDown, clean, NSEvent.pressedMouseButtons == 0 else {
                voiceLog.notice("arm aborted at threshold: cgRaw=\(cgRaw, privacy: .public) stillDown=\(stillDown, privacy: .public) clean=\(clean, privacy: .public)")
                self.capture.stop()
                self.phase = .idle
                if !stillDown {
                    self.hotkeyDown = false
                    self.holdDisarmed = false
                }
                return
            }
            let mode = VoiceTriggerMode.resolve(ChimeEngineBridge.shared.currentConfig.voice.trigger_mode)
            self.startRecording(spec, ipcDriven: false, handsFree: mode == .toggle)
        }
    }

    private func cancelArming() {
        armTask?.cancel()
        armTask = nil
        armedTarget = nil
        pressStartedAt = nil
        if phase == .arming {
            capture.stop()
            phase = .idle
        }
    }

    private func activeHudLabel(spec: VoiceHotkeySpec?) -> String {
        if activeClipboardMode {
            return activeHandsFree ? "免提 · 剪贴板" : "剪贴板模式"
        }
        if activeIpcDriven {
            return "本机触发"
        }
        let keyName = spec?.label ?? "右 ⌥"
        return activeHandsFree ? "免提 · 再按 \(keyName) 结束" : keyName
    }

    private func startRecording(_ spec: VoiceHotkeySpec, ipcDriven: Bool = false, handsFree: Bool = false) {
        finalizeGeneration &+= 1
        pendingDelivery = nil
        let config = ChimeEngineBridge.shared.currentConfig.voice
        let active: VoiceTargetBinding?
        if let cached = armedTarget, cached.liveClient != nil {
            active = cached
            armedTarget = nil
        } else {
            armedTarget = nil
            let check = ChimeEngineBridge.shared.editableVoiceClient()
            if let fresh = check.target {
                active = VoiceTargetBinding(
                    controllerKey: fresh.key,
                    clientObject: fresh.client as AnyObject,
                    bundleId: fresh.bundleId,
                    caret: fresh.caret,
                    initialSelection: fresh.selection,
                    initialDocumentLength: fresh.documentLength
                )
            } else if config.allow_clipboard_fallback {
                active = nil
            } else {
                voiceLog.notice("startRecording skipped: \(check.blockReason ?? "guard_failed", privacy: .public)")
                capture.stop()
                activeIpcDriven = false
                phase = .idle
                return
            }
        }
        guard !IsSecureEventInputEnabled(),
              config.enabled,
              let handle
        else {
            capture.stop()
            activeIpcDriven = false
            phase = .idle
            return
        }
        holdDisarmed = (!ipcDriven && hotkeyDown)

        let isClipboard = (active == nil)
        let mouse = NSEvent.mouseLocation
        let caret = active?.caret ?? NSRect(x: mouse.x, y: mouse.y - 18, width: 1, height: 18)
        if !VoiceModelManager.shared.installed {
            VoiceModelManager.shared.refresh()
        }
        guard VoiceModelManager.shared.installed else {
            capture.stop()
            activeIpcDriven = false
            phase = .idle
            VoiceInputPanel.shared.flash(
                message: "请先在「偏好设置 → 语音输入」下载离线语音模型",
                anchor: caret,
                isError: true
            )
            return
        }

        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized:
            break
        case .notDetermined:
            capture.stop()
            activeIpcDriven = false
            phase = .idle
            VoiceInputPanel.shared.flash(
                message: "首次语音输入需要麦克风权限，授权后再次按住 \(spec.label) 说话",
                anchor: caret,
                isError: false
            )
            Task { _ = await AVCaptureDevice.requestAccess(for: .audio) }
            return
        default:
            capture.stop()
            activeIpcDriven = false
            phase = .idle
            VoiceInputPanel.shared.flash(
                message: "麦克风权限已关闭：请在「系统设置 › 隐私与安全性 › 麦克风」中允许 Chime",
                anchor: caret,
                isError: true
            )
            return
        }

        guard let exePath = Bundle.main.executableURL?.path else {
            capture.stop()
            activeIpcDriven = false
            phase = .idle
            return
        }
        let modelDir = VoiceModelManager.shared.pack.packDirectory.path

        // Single-shot pre-speech context inspection at hotkey down (zero per-keystroke cost):
        // 1. Read up to ~200 UTF-16 chars around the caret for pre-speech document context immunity.
        // 2. Capture active selection up to 4,000 UTF-16 chars via zero-TCC IMK `selectedRange()`
        //    for both Selection-as-Replace (<= 80 chars) and offline Voice Rewrite (`DES-370 §2.2`).
        // 3. Verify whether the immediately preceding voice commit (<= 25s) is still intact right
        //    before the caret to enable pure-voice `[REPLACE]` in-place repair.
        let surroundingText: String
        let selectedText: String?
        let eligiblePrev: RecentVoiceCommit?
        if let active, let activeClient = active.liveClient {
            let selRange = (active.initialSelection.location != NSNotFound)
                ? active.initialSelection
                : ChimeSafeIMK.safeSelectedRange(of: activeClient)
            surroundingText = Self.readSurroundingContext(
                client: activeClient,
                selection: selRange,
                documentLength: active.initialDocumentLength,
                bundleId: active.bundleId
            )
            let maxSelUtf16 = ChimeBrowserClientPolicy.maxVoiceSelectionReadUtf16(for: active.bundleId)
            selectedText = if selRange.location != NSNotFound && selRange.length > 0 && selRange.length <= maxSelUtf16 {
                ChimeSafeIMK.safeAttributedSubstring(of: activeClient, range: selRange)?
                    .trimmingCharacters(in: .whitespacesAndNewlines)
            } else {
                nil
            }
            activeSelectedRange = (selRange.location != NSNotFound && selRange.length > 0) ? selRange : nil
            eligiblePrev = if selectedText?.isEmpty != false,
                let recent = lastVoiceCommit,
                recent.controllerKey == active.controllerKey,
                Date().timeIntervalSince(recent.committedAt) <= 25.0,
                recent.utf16Length > 0,
                recent.utf16Length <= 160,
                Self.verifyPreviousCommitIntact(client: activeClient, selection: selRange, recent: recent)
            {
                recent
            } else {
                nil
            }
        } else {
            surroundingText = ""
            selectedText = nil
            activeSelectedRange = nil
            eligiblePrev = nil
        }
        activeCaretRect = caret
        activeExplicitRewrite = !isClipboard && (rewriteFollowUpArmed || NSEvent.modifierFlags.contains(.shift))
        let prevCommitStr = eligiblePrev?.text ?? ""

        let biasPrompt = config.context_biasing
            ? ChimeEngineBridge.shared.voiceBiasPrompt(
                controllerKey: active?.controllerKey,
                surroundingText: surroundingText
            )
            : ""

        let idleSecs = config.effectiveIdleTimeoutSecs
        chime_voice_set_idle_timeout(handle, idleSecs)
        ChimeEngineBridge.shared.attachVoiceLmRescuer(to: handle)
        RewriteManager.shared.syncIdleTimeout(idleSecs)

        let errPtr: UnsafeMutablePointer<CChar>? = exePath.withCString { exeC in
            modelDir.withCString { dirC in
                biasPrompt.withCString { promptC in
                    prevCommitStr.withCString { prevC in
                        config.output_style.withCString { styleC in
                            chime_voice_start(
                                handle,
                                exeC,
                                dirC,
                                promptC,
                                prevC,
                                config.live_preview,
                                config.max_record_secs,
                                styleC
                            )
                        }
                    }
                }
            }
        }
        if let errPtr {
            let msg = String(cString: errPtr)
            chime_string_free(errPtr)
            voiceLog.error("chime_voice_start failed: \(msg, privacy: .public)")
            capture.stop()
            activeIpcDriven = false
            phase = .idle
            VoiceInputPanel.shared.flash(message: "语音启动失败：\(msg)", anchor: caret, isError: true)
            return
        }

        if let active {
            ChimeEngineBridge.shared.discardCompositionForVoice(controllerKey: active.controllerKey)
            target = active
        } else {
            target = nil
        }
        CandidatePanel.shared.hide()
        StatusToastPanel.shared.hide()

        activeClipboardMode = isClipboard
        activeIpcDriven = ipcDriven
        activeHandsFree = handsFree && !ipcDriven
        activeSpec = spec
        activeSelectedText = (selectedText?.isEmpty == false) ? selectedText : nil
        // Pre-warm the shared `--rewrite-worker` Unix socket while the user is speaking so both
        // Pass-2 voice self-repair/ITN and 1-token Selection Intent (`COMMAND` vs `INSERT`) run
        // with zero cold-start latency and without duplicating `Qwen3-1.7B` in `--voice-worker`.
        RewriteManager.shared.warmWorkerIfAvailable()
        activePrevCommit = eligiblePrev
        activeNativeWritten = false
        hasMarkedText = false
        lastText = ""
        lastReplacePrev = false
        sessionCommittedText = ""
        phase = .recording
        voiceLog.info("voice dictation recording started (clipboard=\(isClipboard, privacy: .public), ipc=\(ipcDriven, privacy: .public))")
        // Present the HUD immediately at ~80 ms while CoreAudio promotes on `audioQueue`.
        let hudLabel = activeHudLabel(spec: spec)
        let initialLoadingModel = snapshot(handle)?.loading_model ?? false
        VoiceInputPanel.shared.present(
            anchor: caret,
            hotkeyLabel: hudLabel,
            loadingModel: initialLoadingModel
        )
        startPolling()

        capture.promoteOrStart(handle: handle) { [weak self] errMsg in
            Task { @MainActor in
                guard let self, self.phase == .recording else { return }
                voiceLog.error("AVAudioEngine start failed: \(errMsg, privacy: .public)")
                if let h = self.handle {
                    chime_voice_cancel(h)
                }
                self.endSession(commit: nil, replacePrev: false, noop: false, error: "无法打开麦克风：\(errMsg)", limitReached: false)
            }
        }
    }

    private static func readSurroundingContext(
        client: IMKTextInput,
        selection: NSRange,
        documentLength: Int?,
        bundleId: String
    ) -> String {
        let isBrowser = ChimeBrowserClientPolicy.isBrowserBundle(bundleId)
        guard let plan = ChimeSurroundingRange.compute(
            selection: selection,
            documentLength: documentLength,
            leftLimit: isBrowser ? 120 : 200,
            rightLimit: isBrowser ? 0 : 60
        ) else {
            return ""
        }
        var combined = ""
        if let leftRange = plan.leftRange,
           let left = ChimeSafeIMK.safeAttributedSubstring(of: client, range: leftRange)
        {
            combined.append(left)
        }
        if let rightRange = plan.rightRange,
           let right = ChimeSafeIMK.safeAttributedSubstring(of: client, range: rightRange)
        {
            if !combined.isEmpty && !right.isEmpty {
                combined.append(" ")
            }
            combined.append(right)
        }
        return combined
    }

    private static func verifyPreviousCommitIntact(
        client: IMKTextInput,
        selection: NSRange,
        recent: RecentVoiceCommit
    ) -> Bool {
        guard selection.location != NSNotFound,
              selection.length == 0,
              selection.location >= recent.utf16Length
        else {
            return false
        }
        if recent.endLocation != NSNotFound && selection.location != recent.endLocation {
            return false
        }
        let checkRange = NSRange(location: selection.location - recent.utf16Length, length: recent.utf16Length)
        guard let preceding = ChimeSafeIMK.safeAttributedSubstring(of: client, range: checkRange) else {
            return false
        }
        return preceding == recent.text
    }

    private var postRollStopTask: Task<Void, Never>?

    private func finishRecording(reason: String = "fn_up") {
        guard phase == .recording else { return }
        currentStopReason = reason
        missedHoldPollCount = 0
        finishStartedAt = CFAbsoluteTimeGetCurrent()
        phase = .finishing
        // Keep microphone capture open for a 180 ms real post-roll window on key-up so trailing
        // syllables released right as Fn lifts are captured cleanly (`RFC-64` M3.4).
        postRollStopTask?.cancel()
        postRollStopTask = Task { @MainActor [weak self] in
            if reason == "fn_up" {
                try? await Task.sleep(for: .milliseconds(180))
            }
            guard let self, !Task.isCancelled, self.phase == .finishing else { return }
            self.capture.stop()
            if let handle = self.handle {
                chime_voice_stop(handle)
            }
            // Immediately wake the polling loop at 4 ms cadence instead of sleeping out the
            // remainder of the 33 ms `.recording` interval.
            self.startPolling()
        }
    }

    private func cancelSession() {
        postRollStopTask?.cancel()
        postRollStopTask = nil
        cancelArming()
        capture.stop()
        if let handle {
            chime_voice_cancel(handle)
        }
        currentStopReason = "esc_cancel"
        endSession(commit: nil, error: nil, limitReached: false)
    }

    /// Splits oversized transcripts into `<= 120`-character chunks (preferring punctuation bounds)
    /// so no macOS IMK / Electron / Chromium / WebView client ever drops an oversized XPC `insertText`.
    public nonisolated static func chunkTextForIMK(_ text: String, maxChars: Int = 120) -> [String] {
        let limit = max(1, maxChars)
        guard text.count > limit else {
            return text.isEmpty ? [] : [text]
        }
        let chars = Array(text)
        var chunks: [String] = []
        var start = 0
        let breaks: Set<Character> = ["。", "！", "？", "；", "，", ".", "!", "?", ";", ",", "\n", " "]
        while start < chars.count {
            let hardEnd = min(start + limit, chars.count)
            if hardEnd == chars.count {
                chunks.append(String(chars[start..<hardEnd]))
                break
            }
            var split = hardEnd
            let minSearch = start + limit / 2
            var idx = hardEnd - 1
            while idx >= minSearch {
                if breaks.contains(chars[idx]) {
                    split = idx + 1
                    break
                }
                idx -= 1
            }
            chunks.append(String(chars[start..<split]))
            start = split
        }
        return chunks
    }

    private func joinSegment(_ existing: String, _ segment: String) -> String {
        guard !segment.isEmpty else { return existing }
        guard !existing.isEmpty else { return segment }
        let needsSpace = existing.last.map { $0.isASCII && ($0.isLetter || $0.isNumber) } == true
            && segment.first.map { $0.isASCII && ($0.isLetter || $0.isNumber) } == true
        return needsSpace ? "\(existing) \(segment)" : "\(existing)\(segment)"
    }

    private func insertTextSafely(_ text: String, into client: IMKTextInput) {
        let pieces = Self.chunkTextForIMK(text)
        for piece in pieces where !piece.isEmpty {
            ChimeSafeIMK.safeInsertText(
                piece,
                replacementRange: NSRange(location: NSNotFound, length: 0),
                into: client
            )
            hasMarkedText = false
        }
    }

    private func commitRollingChunks(_ chunks: [String]) {
        guard target != nil || activeClipboardMode else { return }
        let voiceCfg = ChimeEngineBridge.shared.currentConfig.voice
        for rawChunk in chunks where !rawChunk.isEmpty {
            let polished: String = if voiceCfg.output_style != "raw" && activeNativeWritten {
                ChimeEngineBridge.shared.polishVoiceTranscript(
                    controllerKey: target?.controllerKey,
                    transcript: rawChunk,
                    nativeWritten: true
                )
            } else {
                rawChunk
            }
            guard !polished.isEmpty else { continue }
            if let target,
               let client = target.liveClient,
               ChimeEngineBridge.shared.isControllerActive(target.controllerKey)
            {
                let needsLeadingSpace = !sessionCommittedText.isEmpty
                    && sessionCommittedText.last.map { $0.isASCII && ($0.isLetter || $0.isNumber) } == true
                    && polished.first.map { $0.isASCII && ($0.isLetter || $0.isNumber) } == true
                let toInsert = needsLeadingSpace ? " \(polished)" : polished
                insertTextSafely(toInsert, into: client)
            }
            sessionCommittedText = joinSegment(sessionCommittedText, polished)
            lastCompletedTranscript = sessionCommittedText
        }
        activePrevCommit = nil
        lastText = ""
        lastReplacePrev = false
    }

    /// Computes the minimal UTF-16 suffix edit `(dropUtf16, insertSuffix)` to transform `oldText`
    /// into `newText` without touching their shared prefix (zero flicker on untouched earlier
    /// sentences during multi-sentence `[REWRITE]`).
    public nonisolated static func minimalSuffixEdit(
        from oldText: String,
        to newText: String
    ) -> (dropUtf16: Int, insertSuffix: String) {
        let oldU16 = Array(oldText.utf16)
        let newU16 = Array(newText.utf16)
        let minLen = min(oldU16.count, newU16.count)
        var common = 0
        while common < minLen && oldU16[common] == newU16[common] {
            common += 1
        }
        // Avoid splitting a UTF-16 surrogate pair in half.
        if common > 0 && common < oldU16.count && (oldU16[common - 1] & 0xFC00) == 0xD800 {
            common -= 1
        }
        let dropUtf16 = oldU16.count - common
        let insertSuffix = String(decoding: newU16[common...], as: UTF16.self)
        return (dropUtf16, insertSuffix)
    }

    private func emitFlightRecorderLog(
        controllerKey: ObjectIdentifier?,
        stopReason: String,
        prevCommit: String,
        finalText: String,
        debugTrace: VoiceDebugTraceDTO?
    ) {
        let payload: [String: Any] = [
            "stop_reason": stopReason,
            "audio_ms": debugTrace?.audio_ms ?? 0,
            "pass1_ms": debugTrace?.pass1_ms ?? 0,
            "pass2_ms": debugTrace?.pass2_ms ?? 0,
            "pass1_draft": debugTrace?.pass1_draft ?? "",
            "rag_terms": (debugTrace?.rag_terms ?? []).joined(separator: ", "),
            "prev_commit": prevCommit,
            "pass2_raw": debugTrace?.pass2_raw ?? "",
            "final_text": finalText,
            "noop_guarded": debugTrace?.noop_guarded ?? false,
            "wav_path": debugTrace?.wav_path ?? "",
            "model_version": debugTrace?.model_version ?? "",
            "stage_trace": debugTrace?.stage_trace ?? "",
        ]
        if let data = try? JSONSerialization.data(withJSONObject: payload),
           let json = String(data: data, encoding: .utf8)
        {
            ChimeEngineBridge.shared.recordVoiceDebugEvent(
                controllerKey: controllerKey,
                payloadJSON: json
            )
        }
    }

    private struct PendingDeliveryContext {
        let generation: UInt64
        let targetBinding: VoiceTargetBinding?
        let priorCommitted: String
        let prevCommit: RecentVoiceCommit?
        let selectedBefore: String?
        let selectedRangeBefore: NSRange?
        let caretBefore: NSRect
        let explicitRewrite: Bool
        let wasClipboardMode: Bool
        let pendingSpec: VoiceHotkeySpec?
        let stopReason: String
        let replacePrev: Bool
        let hadTextInput: Bool
        let error: String?
        let limitReached: Bool
        let debugTrace: VoiceDebugTraceDTO?
        let hadMarkedOnEntry: Bool
        let followUpArmed: Bool
    }

    private func endSession(
        commit text: String?,
        replacePrev: Bool = false,
        noop: Bool = false,
        error: String?,
        limitReached: Bool,
        debugTrace: VoiceDebugTraceDTO? = nil
    ) {
        finalizeGeneration &+= 1
        pendingDelivery = nil
        let capturedGen = finalizeGeneration
        postRollStopTask?.cancel()
        postRollStopTask = nil
        pollTask?.cancel()
        pollTask = nil
        capture.stop()
        if let handle {
            chime_voice_end(handle)
        }
        let targetBinding = target
        let targetKey = targetBinding?.controllerKey
        let priorCommitted = sessionCommittedText
        let prevCommit = activePrevCommit
        let selectedBefore = activeSelectedText
        let selectedRangeBefore = activeSelectedRange
        let caretBefore = activeCaretRect
        let explicitRewrite = activeExplicitRewrite
        let nativeWritten = activeNativeWritten
        let wasClipboardMode = activeClipboardMode
        let pendingSpec = pendingReArmSpec
        let finishStart = finishStartedAt
        let stopReason = limitReached ? "limit_reached" : (error != nil ? "audio_error" : (noop ? "noop" : currentStopReason))
        let hadMarkedOnEntry = hasMarkedText
        let followUpArmed = rewriteFollowUpArmed

        pendingReArmSpec = nil
        finishStartedAt = nil
        missedHoldPollCount = 0
        currentStopReason = "fn_up"
        target = nil
        activeClipboardMode = false
        activeIpcDriven = false
        activeHandsFree = false
        pressStartedAt = nil
        hadActivityDuringPress = false
        activeSpec = nil
        activePrevCommit = nil
        activeSelectedText = nil
        activeSelectedRange = nil
        activeExplicitRewrite = false
        activeNativeWritten = false
        rewriteFollowUpArmed = false
        hasMarkedText = false
        lastText = ""
        lastReplacePrev = false
        sessionCommittedText = ""
        phase = .idle

        // Never let a missed macOS `.flagsChanged` key-up leave `holdDisarmed = true` and silently
        // swallow the next `Fn` press once the physical hotkey is already released.
        let activeHotkeySpec = VoiceHotkeySpec.spec(for: ChimeEngineBridge.shared.currentConfig.voice.hotkey)
        let postCgRaw = UInt(CGEventSource.flagsState(.combinedSessionState).rawValue)
        let postHeld = NSEvent.ModifierFlags(rawValue: postCgRaw)
        if !activeHotkeySpec.isDown(keyCode: 0, flags: postHeld, hardwareRawFlags: postCgRaw, previousDown: false) {
            hotkeyDown = false
            holdDisarmed = false
        }
        if let finishStart {
            let ms = Int(((CFAbsoluteTimeGetCurrent() - finishStart) * 1000.0).rounded())
            voiceLog.info("voice dictation finalized in \(ms, privacy: .public) ms (reason=\(stopReason, privacy: .public))")
        }

        // `[NOOP]`: user explicitly aborted the current draft (`算了没事` / `不用写了`).
        // Clear any temporary marked preview without inserting anything and keep `lastVoiceCommit`
        // completely intact!
        if noop && priorCommitted.isEmpty {
            emitFlightRecorderLog(
                controllerKey: targetKey,
                stopReason: "noop",
                prevCommit: prevCommit?.text ?? "",
                finalText: "",
                debugTrace: debugTrace
            )
            if let client = targetBinding?.liveClient,
               let targetKey,
               ChimeEngineBridge.shared.isControllerActive(targetKey),
               hadMarkedOnEntry
            {
                ChimeSafeIMK.safeSetMarkedText(
                    "",
                    selectionRange: NSRange(location: 0, length: 0),
                    replacementRange: NSRange(location: NSNotFound, length: 0),
                    into: client
                )
            }
            VoiceInputPanel.shared.dismiss()
            if let pendingSpec {
                resumePendingReArm(pendingSpec)
            }
            return
        }

        let ctx = PendingDeliveryContext(
            generation: capturedGen,
            targetBinding: targetBinding,
            priorCommitted: priorCommitted,
            prevCommit: prevCommit,
            selectedBefore: selectedBefore,
            selectedRangeBefore: selectedRangeBefore,
            caretBefore: caretBefore,
            explicitRewrite: explicitRewrite,
            wasClipboardMode: wasClipboardMode,
            pendingSpec: pendingSpec,
            stopReason: stopReason,
            replacePrev: replacePrev,
            hadTextInput: text != nil,
            error: error,
            limitReached: limitReached,
            debugTrace: debugTrace,
            hadMarkedOnEntry: hadMarkedOnEntry,
            followUpArmed: followUpArmed
        )

        let rawCommitted = text ?? ""
        let voiceCfg = ChimeEngineBridge.shared.currentConfig.voice
        let hasRewritePack = RewriteManager.shared.installedPackDirectory() != nil
        let needsOffMainPolish = !rawCommitted.isEmpty && voiceCfg.output_style != "raw" && !nativeWritten
        let needsOffMainRewriteIntent = priorCommitted.isEmpty
            && !rawCommitted.isEmpty
            && hasRewritePack
            && !followUpArmed
            && !explicitRewrite
            && selectedBefore?.isEmpty == false
            && selectedRangeBefore != nil
            && targetBinding?.liveClient != nil

        // Keep `@MainActor` 100% non-blocking: offload legacy `BI-12L` synchronous polish and
        // optional `rewrite-worker.sock` intent RPC (up to 1.2 s timeout) to a background queue,
        // while keeping the common Wave 3+/5+ fast path synchronous (< 0.1 ms, zero hop latency).
        // `pendingDelivery` stays strictly on `@MainActor` so non-Sendable client bindings never
        // cross actor boundaries.
        if needsOffMainPolish {
            pendingDelivery = ctx
            ChimeEngineBridge.shared.polishVoiceTranscriptAsync(
                controllerKey: targetKey,
                transcript: rawCommitted,
                nativeWritten: false
            ) { [weak self] polished in
                guard let self, self.finalizeGeneration == capturedGen else { return }
                if needsOffMainRewriteIntent, let selText = selectedBefore, !polished.isEmpty {
                    Self.postProcessQueue.async { [weak self] in
                        let isRewrite = Self.classifySelectionIntent(
                            selectedText: selText,
                            utterance: polished,
                            explicit: false
                        )
                        DispatchQueue.main.async {
                            guard let self,
                                  self.finalizeGeneration == capturedGen,
                                  let pending = self.pendingDelivery
                            else {
                                return
                            }
                            self.pendingDelivery = nil
                            self.deliverFinalizedUtterance(
                                committed: polished,
                                classifiedAsRewrite: isRewrite,
                                ctx: pending
                            )
                        }
                    }
                } else if let pending = self.pendingDelivery {
                    self.pendingDelivery = nil
                    self.deliverFinalizedUtterance(
                        committed: polished,
                        classifiedAsRewrite: explicitRewrite,
                        ctx: pending
                    )
                }
            }
            return
        }

        let committed: String = if !rawCommitted.isEmpty && voiceCfg.output_style != "raw" {
            ChimeEngineBridge.shared.polishVoiceTranscript(
                controllerKey: targetKey,
                transcript: rawCommitted,
                nativeWritten: true
            )
        } else {
            rawCommitted
        }

        if needsOffMainRewriteIntent, let selText = selectedBefore, !committed.isEmpty {
            pendingDelivery = ctx
            Self.postProcessQueue.async { [weak self] in
                let isRewrite = Self.classifySelectionIntent(
                    selectedText: selText,
                    utterance: committed,
                    explicit: false
                )
                DispatchQueue.main.async {
                    guard let self,
                          self.finalizeGeneration == capturedGen,
                          let pending = self.pendingDelivery
                    else {
                        return
                    }
                    self.pendingDelivery = nil
                    self.deliverFinalizedUtterance(
                        committed: committed,
                        classifiedAsRewrite: isRewrite,
                        ctx: pending
                    )
                }
            }
            return
        }

        deliverFinalizedUtterance(
            committed: committed,
            classifiedAsRewrite: explicitRewrite,
            ctx: ctx
        )
    }

    private func deliverFinalizedUtterance(
        committed: String,
        classifiedAsRewrite: Bool,
        ctx: PendingDeliveryContext
    ) {
        let targetKey = ctx.targetBinding?.controllerKey
        let targetBundleId = ctx.targetBinding?.bundleId ?? ""
        let liveClient: IMKTextInput? = if let binding = ctx.targetBinding,
                                           let client = binding.liveClient,
                                           ChimeEngineBridge.shared.isControllerActive(binding.controllerKey)
        {
            client
        } else {
            nil
        }

        let loggedFinal = joinSegment(ctx.priorCommitted, committed)
        emitFlightRecorderLog(
            controllerKey: targetKey,
            stopReason: ctx.stopReason,
            prevCommit: ctx.prevCommit?.text ?? "",
            finalText: loggedFinal,
            debugTrace: ctx.debugTrace
        )

        let isInPlaceReplace = ctx.replacePrev && ctx.prevCommit != nil && ctx.priorCommitted.isEmpty
        var deletedPrevious = false

        // Offline Selected-Text Voice Rewrite (`DES-370 §2.2–2.3`):
        // Route into the non-activating floating `RewritePreviewPanel` when a Rewrite Pack is
        // installed and either (a) this is a follow-up refinement on an open preview, or (b) text
        // is selected and the intent router classifies `committed` as a rewrite command.
        if ctx.priorCommitted.isEmpty,
           !committed.isEmpty,
           RewriteManager.shared.installedPackDirectory() != nil,
           let client = liveClient,
           let targetKey
        {
            if ctx.followUpArmed, var followUp = activeRewriteSession {
                if !followUp.latestOutput.isEmpty {
                    followUp.history.append(
                        RewriteFollowUpTurn(instruction: followUp.latestInstruction, response: followUp.latestOutput)
                    )
                }
                followUp.latestInstruction = committed
                followUp.latestOutput = ""
                followUp.rawSpokenText = committed
                activeRewriteSession = followUp
                VoiceInputPanel.shared.dismiss()
                if ctx.hadMarkedOnEntry {
                    ChimeSafeIMK.safeSetMarkedText(
                        "",
                        selectionRange: NSRange(location: 0, length: 0),
                        replacementRange: NSRange(location: NSNotFound, length: 0),
                        into: client
                    )
                }
                launchRewritePreview(session: followUp)
                return
            }

            if let selText = ctx.selectedBefore,
               !selText.isEmpty,
               let selRange = ctx.selectedRangeBefore,
               classifiedAsRewrite
            {
                let session = ActiveRewriteSession(
                    controllerKey: targetKey,
                    clientObject: client as AnyObject,
                    originalRange: selRange,
                    originalText: selText,
                    anchorCaret: ctx.caretBefore,
                    rawSpokenText: committed,
                    latestInstruction: committed,
                    latestOutput: "",
                    history: []
                )
                activeRewriteSession = session
                VoiceInputPanel.shared.dismiss()
                if ctx.hadMarkedOnEntry {
                    ChimeSafeIMK.safeSetMarkedText(
                        "",
                        selectionRange: NSRange(location: 0, length: 0),
                        replacementRange: NSRange(location: NSNotFound, length: 0),
                        into: client
                    )
                }
                launchRewritePreview(session: session)
                return
            }
        }

        let isBrowserClient = ChimeBrowserClientPolicy.isBrowserBundle(targetBundleId)
        if let client = liveClient {
            if isInPlaceReplace, let prev = ctx.prevCommit {
                if ctx.hadMarkedOnEntry {
                    ChimeSafeIMK.safeSetMarkedText(
                        "",
                        selectionRange: NSRange(location: 0, length: 0),
                        replacementRange: NSRange(location: NSNotFound, length: 0),
                        into: client
                    )
                }
                let curSel = ChimeSafeIMK.safeSelectedRange(of: client)
                if curSel.location != NSNotFound && curSel.location >= prev.utf16Length {
                    let (dropUtf16, insertSuffix) = Self.minimalSuffixEdit(from: prev.text, to: committed)
                    if dropUtf16 > 0 || !insertSuffix.isEmpty {
                        let replaceRange = NSRange(
                            location: curSel.location - dropUtf16,
                            length: dropUtf16
                        )
                        ChimeSafeIMK.safeInsertText(insertSuffix, replacementRange: replaceRange, into: client)
                    }
                    ChimeEngineBridge.shared.recordVoiceCorrection(
                        controllerKey: targetKey,
                        oldText: prev.text,
                        newText: committed
                    )
                    if committed.isEmpty {
                        lastVoiceCommit = nil
                        deletedPrevious = true
                    } else {
                        lastCompletedTranscript = committed
                        let afterLoc = isBrowserClient ? NSNotFound : ChimeSafeIMK.safeSelectedRange(of: client).location
                        if let targetKey {
                            lastVoiceCommit = RecentVoiceCommit(
                                controllerKey: targetKey,
                                text: committed,
                                utf16Length: committed.utf16.count,
                                endLocation: afterLoc,
                                committedAt: Date()
                            )
                        }
                    }
                } else if !committed.isEmpty {
                    // Fallback: caret moved unexpectedly; append safely without deleting.
                    insertTextSafely(committed, into: client)
                    ChimeEngineBridge.shared.recordVoiceCommit(controllerKey: targetKey, committed: committed)
                }
            } else if !committed.isEmpty {
                let needsLeadingSpace = !ctx.priorCommitted.isEmpty
                    && ctx.priorCommitted.last.map { $0.isASCII && ($0.isLetter || $0.isNumber) } == true
                    && committed.first.map { $0.isASCII && ($0.isLetter || $0.isNumber) } == true
                let toInsert = needsLeadingSpace ? " \(committed)" : committed
                insertTextSafely(toInsert, into: client)

                if let oldSel = ctx.selectedBefore, oldSel.utf16.count <= 80 {
                    ChimeEngineBridge.shared.recordVoiceCorrection(
                        controllerKey: targetKey,
                        oldText: oldSel,
                        newText: committed
                    )
                } else {
                    let full = joinSegment(ctx.priorCommitted, committed)
                    ChimeEngineBridge.shared.recordVoiceCommit(controllerKey: targetKey, committed: full)
                }

                // Scope `lastVoiceCommit` strictly to the current utterance (only concatenating
                // onto `prev` when `prev` was an incomplete mid-sentence fragment without terminal
                // punctuation, e.g. a quick pause continuation). Skip post-insert `selectedRange()`
                // on browser clients so Chromium never stalls on a synchronous Browser<->Renderer
                // IPC right after DOM mutation; `verifyPreviousCommitIntact` still verifies exact
                // preceding text on the next utterance.
                if ctx.priorCommitted.isEmpty, let targetKey {
                    let afterLoc = isBrowserClient ? NSNotFound : ChimeSafeIMK.safeSelectedRange(of: client).location
                    let prevEndsSentence: Bool = {
                        guard let lastCh = ctx.prevCommit?.text.trimmingCharacters(in: .whitespacesAndNewlines).last else {
                            return true
                        }
                        return "。？！.?!".contains(lastCh)
                    }()
                    let rollingText: String = if let prev = ctx.prevCommit,
                        ctx.selectedBefore == nil,
                        !prevEndsSentence,
                        prev.utf16Length + committed.utf16.count <= 120
                    {
                        prev.text + committed
                    } else {
                        committed
                    }
                    if rollingText.utf16.count <= 160 {
                        lastVoiceCommit = RecentVoiceCommit(
                            controllerKey: targetKey,
                            text: rollingText,
                            utf16Length: rollingText.utf16.count,
                            endLocation: afterLoc,
                            committedAt: Date()
                        )
                    } else {
                        lastVoiceCommit = nil
                    }
                } else {
                    lastVoiceCommit = nil
                }
            } else if ctx.hadMarkedOnEntry {
                ChimeSafeIMK.safeSetMarkedText(
                    "",
                    selectionRange: NSRange(location: 0, length: 0),
                    replacementRange: NSRange(location: NSNotFound, length: 0),
                    into: client
                )
            }
        }

        let fullTranscript = isInPlaceReplace ? committed : joinSegment(ctx.priorCommitted, committed)
        var copiedToClipboard = false
        var rescuedDeactivatedToClipboard = false
        if liveClient == nil && !fullTranscript.isEmpty {
            let pb = NSPasteboard.general
            pb.clearContents()
            pb.setString(fullTranscript, forType: .string)
            ChimeEngineBridge.shared.recordVoiceCommit(controllerKey: nil, committed: fullTranscript)
            if ctx.wasClipboardMode {
                copiedToClipboard = true
            } else if ctx.targetBinding != nil {
                rescuedDeactivatedToClipboard = true
            }
        }
        if !fullTranscript.isEmpty {
            lastCompletedTranscript = fullTranscript
        }

        if let error = ctx.error {
            let suffix = fullTranscript.isEmpty ? "" : "（已识别内容已自动保留）"
            VoiceInputPanel.shared.flash(message: "语音识别出错：\(error)\(suffix)", anchor: nil, isError: true)
        } else if rescuedDeactivatedToClipboard {
            VoiceInputPanel.shared.flash(
                message: "输入框已失焦，语音内容已复制到剪贴板（\(fullTranscript.count) 字）",
                anchor: ctx.caretBefore,
                isError: false
            )
        } else if copiedToClipboard {
            VoiceInputPanel.shared.flash(
                message: "已复制到剪贴板（\(fullTranscript.count) 字）",
                anchor: ctx.caretBefore,
                isError: false
            )
        } else if ctx.limitReached {
            VoiceInputPanel.shared.flash(
                message: fullTranscript.isEmpty ? "已达单次录音上限" : "已达单次录音上限，全部内容已自动上屏",
                anchor: nil,
                isError: false
            )
        } else if deletedPrevious {
            VoiceInputPanel.shared.flash(message: "已撤回上一句", anchor: nil, isError: false)
        } else if ctx.hadTextInput && fullTranscript.isEmpty && !isInPlaceReplace {
            VoiceInputPanel.shared.flash(message: "未检测到清晰语音", anchor: nil, isError: false)
        } else {
            VoiceInputPanel.shared.dismiss()
        }
        // Always honor a queued back-to-back `Fn` press even when the previous utterance flashed
        // a brief status banner (e.g. "未检测到清晰语音").
        if let pendingSpec = ctx.pendingSpec {
            resumePendingReArm(pendingSpec)
        }
    }

    private func resumePendingReArm(_ spec: VoiceHotkeySpec) {
        let cgRaw = UInt(CGEventSource.flagsState(.combinedSessionState).rawValue)
        let held = NSEvent.ModifierFlags(rawValue: cgRaw)
        let stillDown = spec.isDown(keyCode: 0, flags: held, hardwareRawFlags: cgRaw, previousDown: true)
        if stillDown && !spec.hasOtherChordModifiers(held) && NSEvent.pressedMouseButtons == 0 {
            holdDisarmed = false
            beginArming(spec)
        }
    }

    private func startPolling() {
        pollTask?.cancel()
        pollTask = Task { @MainActor [weak self] in
            while !Task.isCancelled {
                let intervalMs = self?.phase == .finishing ? 4 : 33
                try? await Task.sleep(for: .milliseconds(intervalMs))
                guard let self, !Task.isCancelled else { return }
                if !self.tick() {
                    return
                }
            }
        }
    }

    private func tick() -> Bool {
        guard !IsSecureEventInputEnabled(), ChimeEngineBridge.shared.currentConfig.voice.enabled else {
            cancelSession()
            return false
        }
        guard let handle, let snap = snapshot(handle) else {
            endSession(commit: lastText.isEmpty ? nil : lastText, error: nil, limitReached: false)
            return false
        }
        // Immediately commit any finalized rolling 12–16 s segments so long dictations never
        // accumulate fragile giant `markedText` buffers and can never lose completed paragraphs.
        if let chunks = snap.commit_chunks, !chunks.isEmpty {
            commitRollingChunks(chunks)
        }
        // Safety net if key-up event was missed by client app — require 3 consecutive missed
        // 33 ms polls (~100 ms) so a single macOS `Fn`/Globe modifier flag flicker never cuts off
        // recording mid-sentence while the user is still holding `Fn`.
        if phase == .recording, !activeIpcDriven, !activeHandsFree, let spec = activeSpec {
            let cgRaw = UInt(CGEventSource.flagsState(.combinedSessionState).rawValue)
            let held = NSEvent.ModifierFlags(rawValue: cgRaw)
            if spec.isDown(keyCode: 0, flags: held, hardwareRawFlags: cgRaw, previousDown: true) {
                missedHoldPollCount = 0
            } else {
                missedHoldPollCount += 1
                if missedHoldPollCount >= 3 {
                    hotkeyDown = false
                    holdDisarmed = false
                    finishRecording(reason: "poll_fn_up")
                }
            }
        }
        if phase == .recording && snap.state == "finishing" {
            capture.stop()
            phase = .finishing
        }

        if let nativeW = snap.native_written {
            activeNativeWritten = nativeW
        }
        let isReplace = snap.replace_prev ?? false
        let isNoop = snap.noop ?? false

        switch snap.state {
        case "done":
            let finalTail = (isReplace || isNoop || !snap.text.isEmpty) ? snap.text : lastText
            endSession(
                commit: finalTail,
                replacePrev: isReplace,
                noop: isNoop,
                error: snap.error,
                limitReached: snap.limit_reached,
                debugTrace: snap.debug
            )
            return false
        case "cancelled":
            endSession(commit: nil, replacePrev: false, noop: false, error: nil, limitReached: false)
            return false
        default:
            break
        }

        if snap.text != lastText || isReplace != lastReplacePrev {
            lastText = snap.text
            lastReplacePrev = isReplace
            if isReplace {
                // Never insert replacement text as trailing inline markedText after `prev`;
                // display a clean in-place revision preview in the floating HUD instead.
                if hasMarkedText,
                   let target,
                   let client = target.liveClient,
                   ChimeEngineBridge.shared.isControllerActive(target.controllerKey)
                {
                    ChimeSafeIMK.safeSetMarkedText(
                        "",
                        selectionRange: NSRange(location: 0, length: 0),
                        replacementRange: NSRange(location: NSNotFound, length: 0),
                        into: client
                    )
                    hasMarkedText = false
                }
            } else {
                showInlinePreview(snap.text)
            }
        }

        let hudText: String = if isReplace {
            snap.text.isEmpty ? "修正上一句：（撤回）" : "修正上一句：\(snap.text)"
        } else {
            joinSegment(sessionCommittedText, snap.text)
        }
        let hudLabel = activeHudLabel(spec: activeSpec)
        VoiceInputPanel.shared.update(
            text: hudText,
            level: snap.level,
            elapsedMs: snap.elapsed_ms,
            hotkeyLabel: hudLabel,
            errorMessage: snap.error.map { "⚠︎ \($0)" },
            listening: phase == .recording,
            loadingModel: snap.loading_model ?? false
        )
        return true
    }

    private func showInlinePreview(_ text: String) {
        guard let target,
              ChimeBrowserClientPolicy.shouldUseInlineVoicePreview(
                  livePreviewEnabled: ChimeEngineBridge.shared.currentConfig.voice.live_preview,
                  clientBundleId: target.bundleId
              ),
              let client = target.liveClient,
              ChimeEngineBridge.shared.isControllerActive(target.controllerKey)
        else {
            return
        }
        let payload = ClientMarkUpdate.buildMarkedPayload(for: text)
        ChimeSafeIMK.safeSetMarkedText(
            payload,
            selectionRange: NSRange(location: text.utf16.count, length: 0),
            replacementRange: NSRange(location: NSNotFound, length: 0),
            into: client
        )
        hasMarkedText = !text.isEmpty
    }

    private func snapshot(_ handle: OpaquePointer) -> VoiceSnapshotDTO? {
        guard let ptr = chime_voice_snapshot(handle) else { return nil }
        defer { chime_string_free(ptr) }
        return try? decoder.decode(VoiceSnapshotDTO.self, from: Data(String(cString: ptr).utf8))
    }
}
