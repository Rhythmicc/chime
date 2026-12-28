import AppKit
import Carbon
import InputMethodKit

/// Zero-property `IMKInputController` shell preventing `IMKServer` proxy dictionary memory bloat
/// and avoiding non-Sendable `self` captures across Swift 6 `@MainActor` isolation boundaries.
@objc(ChimeInputController)
public final class ChimeInputController: IMKInputController {
    override public init!(server: IMKServer!, delegate: Any!, client inputClient: Any!) {
        super.init(server: server, delegate: delegate, client: inputClient)
    }

    override public func activateServer(_ sender: Any!) {
        super.activateServer(sender)
        let resolvedClient = (sender as? IMKTextInput) ?? self.client()
        ChimeEngineBridge.overrideAsciiKeyboardLayout(for: resolvedClient)
        let key = ObjectIdentifier(self)
        let clientObj = (resolvedClient as AnyObject?) ?? (sender as AnyObject?)
        let bundleId = resolvedClient.map(ChimeSafeIMK.safeBundleIdentifier(of:)) ?? ""
        ChimeDiagnostics.shared.noteActiveClient(bundleId: bundleId)
        nonisolated(unsafe) let unsafeClient = clientObj
        MainActor.assumeIsolated {
            ChimeEngineBridge.shared.activate(
                controllerKey: key,
                appBundleId: bundleId,
                client: unsafeClient
            )
            ChimeVoiceController.shared.controllerActivated(
                key,
                clientObject: unsafeClient,
                bundleId: bundleId
            )
            ChimeEngineBridge.shared.scheduleLiveContextAfterActivation(
                secureInput: IsSecureEventInputEnabled()
            )
        }
    }

    override public func deactivateServer(_ sender: Any!) {
        let key = ObjectIdentifier(self)
        MainActor.assumeIsolated {
            ChimeEngineBridge.shared.deactivate(controllerKey: key)
        }
        super.deactivateServer(sender)
    }

    override public func recognizedEvents(_ sender: Any!) -> Int {
        let mask: NSEvent.EventTypeMask = [.keyDown, .flagsChanged]
        return Int(mask.rawValue)
    }

    override public func menu() -> NSMenu! {
        let key = ObjectIdentifier(self)
        let (cfg, isEng, pendingUpdate): (ChimeConfigDTO, Bool, ChimeReleaseManifest?) = MainActor.assumeIsolated {
            (
                ChimeEngineBridge.shared.getConfig() ?? .default,
                ChimeEngineBridge.shared.isInlineEnglish(controllerKey: key),
                ChimeUpdateManager.shared.availableAppUpdate
            )
        }

        let menu = NSMenu(title: "Chime")

        let keyGlyph = ChimeEngineBridge.toggleKeyMenuSymbol(cfg.english_toggle_key)
        let keySuffix = keyGlyph.isEmpty ? "" : "   \(keyGlyph)"
        let modeTitle = isEng
            ? "切换至中文输入模式 (中)\(keySuffix)"
            : "切换至英文输入模式 (英)\(keySuffix)"
        let modeItem = NSMenuItem(
            title: modeTitle,
            action: #selector(toggleEnglishMode(_:)),
            keyEquivalent: ""
        )
        modeItem.target = self
        menu.addItem(modeItem)

        let punctTitle = cfg.chinese_punctuation
            ? "切换至英文半角标点 (.,)   ⌃."
            : "切换至中文全角标点 (。，)   ⌃."
        let punctItem = NSMenuItem(
            title: punctTitle,
            action: #selector(togglePunctuationMode(_:)),
            keyEquivalent: ""
        )
        punctItem.target = self
        menu.addItem(punctItem)

        let panguItem = NSMenuItem(
            title: "中英文与数字前后自动插入空格",
            action: #selector(togglePanguSpacingMode(_:)),
            keyEquivalent: ""
        )
        panguItem.state = cfg.pangu_spacing ? .on : .off
        panguItem.target = self
        menu.addItem(panguItem)

        let autoCorrectItem = NSMenuItem(
            title: "英文拼写自动纠错（退格键 ⌫ 一键撤回）",
            action: #selector(toggleEnglishAutoCorrectMode(_:)),
            keyEquivalent: ""
        )
        autoCorrectItem.state = cfg.english_auto_correct ? .on : .off
        autoCorrectItem.target = self
        menu.addItem(autoCorrectItem)

        let lastVoice = MainActor.assumeIsolated { ChimeVoiceController.shared.lastCompletedTranscript }
        if !lastVoice.isEmpty {
            let copyVoiceItem = NSMenuItem(
                title: "复制上次语音转写（\(lastVoice.count) 字）",
                action: #selector(copyLastVoiceTranscript(_:)),
                keyEquivalent: ""
            )
            copyVoiceItem.target = self
            menu.addItem(copyVoiceItem)
        }

        menu.addItem(NSMenuItem.separator())

        // InputMethodKit exposes this menu in other apps; ⌘, belongs to the host.
        let prefsItem = NSMenuItem(
            title: "偏好设置…",
            action: #selector(openPreferences(_:)),
            keyEquivalent: ""
        )
        prefsItem.target = self
        menu.addItem(prefsItem)

        let updateTitle = if let upd = pendingUpdate {
            "发现新版本 v\(upd.version) — 立即升级…"
        } else {
            "检查更新…"
        }
        let updateItem = NSMenuItem(
            title: updateTitle,
            action: #selector(checkForUpdates(_:)),
            keyEquivalent: ""
        )
        updateItem.target = self
        menu.addItem(updateItem)

        let importItem = NSMenuItem(
            title: "导入词库或个人模型包 (.scel / .dict.yaml / .imepack)…",
            action: #selector(importDictionaryOrPack(_:)),
            keyEquivalent: ""
        )
        importItem.target = self
        menu.addItem(importItem)

        // Never bind a Command key equivalent on the IMK menu; ⌘R belongs to host apps.
        let reloadItem = NSMenuItem(
            title: "热重载配置与模型",
            action: #selector(reloadEngineAssets(_:)),
            keyEquivalent: ""
        )
        reloadItem.target = self
        menu.addItem(reloadItem)

        menu.addItem(NSMenuItem.separator())

        let feedbackItem = NSMenuItem(
            title: "反馈问题 (GitHub)…",
            action: #selector(openFeedbackIssue(_:)),
            keyEquivalent: ""
        )
        feedbackItem.target = self
        menu.addItem(feedbackItem)

        let diagItem = NSMenuItem(
            title: "复制诊断信息（用于排查兼容问题）",
            action: #selector(copyDiagnosticInfo(_:)),
            keyEquivalent: ""
        )
        diagItem.target = self
        menu.addItem(diagItem)

        return menu
    }

    @objc public func toggleEnglishMode(_ sender: Any?) {
        let key = ObjectIdentifier(self)
        MainActor.assumeIsolated {
            let resp = ChimeEngineBridge.shared.toggleEnglish(controllerKey: key)
            ChimeEngineBridge.shared.applyResponseToStoredClient(controllerKey: key, resp: resp)
            ChimeEngineBridge.shared.presentModeChangeFeedback(resp: resp, controllerKey: key)
        }
    }

    @objc public func togglePunctuationMode(_ sender: Any?) {
        let key = ObjectIdentifier(self)
        MainActor.assumeIsolated {
            let resp = ChimeEngineBridge.shared.togglePunctuation(controllerKey: key)
            ChimeEngineBridge.shared.applyResponseToStoredClient(controllerKey: key, resp: resp)
            if resp.show_status_toast {
                let caret = ChimeEngineBridge.shared.caretRect(for: key)
                StatusToastPanel.shared.show(badge: resp.chinese_punctuation ? "中。" : "英.", caretRect: caret)
            }
        }
    }

    @objc public func togglePanguSpacingMode(_ sender: Any?) {
        let key = ObjectIdentifier(self)
        MainActor.assumeIsolated {
            let resp = ChimeEngineBridge.shared.togglePanguSpacing(controllerKey: key)
            ChimeEngineBridge.shared.applyResponseToStoredClient(controllerKey: key, resp: resp)
        }
    }

    @objc public func copyLastVoiceTranscript(_ sender: Any?) {
        MainActor.assumeIsolated {
            let text = ChimeVoiceController.shared.lastCompletedTranscript
            guard !text.isEmpty else { return }
            NSPasteboard.general.clearContents()
            NSPasteboard.general.setString(text, forType: .string)
        }
    }

    @objc public func toggleEnglishAutoCorrectMode(_ sender: Any?) {
        let key = ObjectIdentifier(self)
        MainActor.assumeIsolated {
            let enabled = ChimeEngineBridge.shared.toggleEnglishAutoCorrect()
            let caret = ChimeEngineBridge.shared.caretRect(for: key)
            StatusToastPanel.shared.show(
                badge: enabled ? "英文纠错: 开" : "英文纠错: 关",
                caretRect: caret
            )
        }
    }

    @objc public func openPreferences(_ sender: Any?) {
        MainActor.assumeIsolated {
            ChimeSettingsWindowController.shared.showWindow()
        }
    }

    @objc public func checkForUpdates(_ sender: Any?) {
        MainActor.assumeIsolated {
            if ChimeUpdateManager.shared.availableAppUpdate != nil {
                ChimeSettingsWindowController.shared.showWindow()
                ChimeUpdateManager.shared.installAvailableAppUpdate()
            } else {
                ChimeUpdateManager.shared.checkForUpdatesInteractive(openSettingsWindow: true)
            }
        }
    }

    @objc public func importDictionaryOrPack(_ sender: Any?) {
        MainActor.assumeIsolated {
            _ = ChimeSettingsWindowController.shared.presentImportOpenPanel()
        }
    }

    @objc public func reloadEngineAssets(_ sender: Any?) {
        MainActor.assumeIsolated {
            ChimeEngineBridge.shared.reloadAssets()
        }
    }

    @objc public func openFeedbackIssue(_ sender: Any?) {
        MainActor.assumeIsolated {
            ChimeDiagnostics.shared.openFeedbackPage()
        }
    }

    @objc public func copyDiagnosticInfo(_ sender: Any?) {
        let key = ObjectIdentifier(self)
        MainActor.assumeIsolated {
            _ = ChimeDiagnostics.shared.copyDiagnosticsToPasteboard()
            let caret = ChimeEngineBridge.shared.caretRect(for: key)
            StatusToastPanel.shared.show(badge: "已复制诊断信息", caretRect: caret)
        }
    }

    override public func handle(_ event: NSEvent!, client sender: Any!) -> Bool {
        guard let event,
              let input = ChimeKeyInput(event),
              let client = (sender as? IMKTextInput) ?? self.client()
        else {
            return false
        }
        let key = ObjectIdentifier(self)
        nonisolated(unsafe) let unsafeClientObj = client as AnyObject
        let type = input.type
        let keyCode = input.keyCode
        let flags = input.flags
        let shiftDown = flags.contains(.shift)
        let hasCmdOrCtrl = !flags.isDisjoint(with: [.command, .control, .option])
        let secure = IsSecureEventInputEnabled()

        // Hold-to-talk offline voice dictation observes modifier changes and owns keyboard events
        // while actively recording/finishing, while keeping idle Command shortcuts zero-IPC.
        // Crucially, `.flagsChanged` dispatches asynchronously off the synchronous `IMKInputSession`
        // `handle(_:client:)` stack so `editableVoiceClient()` / `startRecording()` never perform
        // re-entrant cross-process IPC back into a Chromium/AppKit client while its main thread is
        // blocked awaiting `handleEvent:`!
        let voiceConsumed: Bool = MainActor.assumeIsolated {
            if type == .flagsChanged {
                ChimeEngineBridge.shared.ensureSlot(controllerKey: key, client: unsafeClientObj)
                DispatchQueue.main.async {
                    ChimeVoiceController.shared.handleFlagsChanged(keyCode: keyCode, flags: flags)
                }
                return false
            }
            if ChimeVoiceController.shared.isActive {
                return ChimeVoiceController.shared.interceptKeyDown(keyCode: keyCode, flags: flags)
            }
            if type == .keyDown && RewritePreviewPanel.shared.isVisible {
                return RewritePreviewPanel.shared.handleKeyDown(
                    keyCode: keyCode,
                    chars: input.charactersIgnoringModifiers
                )
            }
            return false
        }
        if voiceConsumed {
            return true
        }

        // Fast-path Command shortcuts (`Cmd+W`, `Cmd+Q`, etc.) straight back to the host app
        // with zero client IPC when idle so Qt/Telegram and Electron never lose shortcuts.
        if input.isCommandShortcut {
            let needsClearMarked: Bool = MainActor.assumeIsolated {
                ChimeEngineBridge.shared.noteKeyActivityDuringShift()
                return ChimeEngineBridge.shared.clearActiveCompositionForShortcut(controllerKey: key)
            }
            if needsClearMarked {
                ChimeSafeIMK.safeSetMarkedText(
                    "",
                    selectionRange: NSRange(location: 0, length: 0),
                    replacementRange: NSRange(location: NSNotFound, length: 0),
                    into: client
                )
            }
            return false
        }

        let isAsciiAlnum = (input.ascii >= 0x30 && input.ascii <= 0x39)
            || (input.ascii >= 0x41 && input.ascii <= 0x5A)
            || (input.ascii >= 0x61 && input.ascii <= 0x7A)
        let shouldQueryLeftContext: Bool = if secure || !input.shouldReadSurroundingContext {
            false
        } else {
            MainActor.assumeIsolated {
                ChimeEngineBridge.shared.ensureSlot(controllerKey: key, client: unsafeClientObj)
                // Read surrounding document text at the start of a fresh Chinese composition OR on
                // the first alphanumeric keystroke of a new inline-English token (0 XPC mid-word!)
                // so Pangu spacing strictly sees the true character before the cursor (never stale
                // CJK after clicking/navigating into English text or after an existing space).
                if ChimeEngineBridge.shared.hadMarkedPreedit(for: key) {
                    return false
                }
                if ChimeEngineBridge.shared.isInlineEnglish(controllerKey: key) {
                    return isAsciiAlnum
                        && !ChimeEngineBridge.shared.isMidInlineEnglishWord(controllerKey: key)
                }
                return true
            }
        }

        let observedSurrounding: (left: String, right: String)?
        if shouldQueryLeftContext {
            var syncState = MainActor.assumeIsolated {
                ChimeEngineBridge.shared.surroundingSyncState(for: key)
            }
            observedSurrounding = ChimeSafeIMK.safeReadSurroundingContext(
                of: client,
                syncState: &syncState
            )
            let updatedSyncState = syncState
            MainActor.assumeIsolated {
                ChimeEngineBridge.shared.setSurroundingSyncState(updatedSyncState, for: key)
            }
        } else {
            observedSurrounding = nil
        }

        var isModeToggleToast = false
        var isPunctToggleToast = false

        let response: ChimeResponse? = MainActor.assumeIsolated {
            ChimeEngineBridge.shared.ensureSlot(controllerKey: key, client: unsafeClientObj)
            if let observedSurrounding {
                ChimeEngineBridge.shared.syncSurroundingContext(
                    controllerKey: key,
                    leftContext: observedSurrounding.left,
                    rightContext: observedSurrounding.right
                )
            }

            if type == .flagsChanged {
                let toggled = ChimeEngineBridge.shared.pollModifierToggle(
                    controllerKey: key,
                    keyCode: keyCode,
                    flags: flags,
                    eventTimestamp: input.timestamp,
                    source: "imk"
                )
                if toggled != nil {
                    isModeToggleToast = true
                    ChimeEngineBridge.shared.setInInlineEnglishWord(controllerKey: key, value: false)
                }
                return toggled
            }
            guard type == .keyDown else {
                return nil
            }
            if ChimeEngineBridge.shared.isInlineEnglish(controllerKey: key) {
                ChimeEngineBridge.shared.setInInlineEnglishWord(
                    controllerKey: key,
                    value: isAsciiAlnum
                )
            } else {
                ChimeEngineBridge.shared.setInInlineEnglishWord(controllerKey: key, value: false)
            }
            if input.isControlPeriod {
                isPunctToggleToast = true
                return ChimeEngineBridge.shared.togglePunctuation(controllerKey: key)
            }
            return ChimeEngineBridge.shared.processKey(
                controllerKey: key,
                asciiChar: input.ascii,
                keyCode: keyCode,
                shift: shiftDown,
                hasCommandOrCtrl: hasCmdOrCtrl,
                secureInput: secure
            )
        }

        guard let resp = response else {
            return false
        }
        if type == .keyDown {
            let isNavigationKey = (0x7B...0x7E).contains(keyCode)
                || keyCode == 0x73 || keyCode == 0x77
                || keyCode == 0x74 || keyCode == 0x79
            let isUnhandledReturnOrTab = (keyCode == 0x24 || keyCode == 0x4C || keyCode == 0x30)
                && !resp.handled
                && resp.committed_text.isEmpty
                && resp.preedit_text.isEmpty
            MainActor.assumeIsolated {
                if (isNavigationKey && resp.preedit_text.isEmpty) || hasCmdOrCtrl || isUnhandledReturnOrTab {
                    ChimeEngineBridge.shared.noteSurroundingContextInvalidated(controllerKey: key)
                    if isUnhandledReturnOrTab {
                        ChimeEngineBridge.shared.syncSurroundingContext(controllerKey: key, leftContext: "")
                    }
                } else if !resp.committed_text.isEmpty {
                    ChimeEngineBridge.shared.noteLocalEmission(controllerKey: key)
                } else if !hasCmdOrCtrl && input.ascii >= 0x20 && input.ascii <= 0x7E && resp.preedit_text.isEmpty {
                    ChimeEngineBridge.shared.noteLocalEmission(controllerKey: key)
                }
            }
        }
        // In English mode (or unhandled shortcuts), never clobber the client's text state with an
        // unnecessary `setMarkedText("")` when there was no active preedit!
        if !resp.handled && resp.committed_text.isEmpty && resp.preedit_text.isEmpty {
            MainActor.assumeIsolated {
                CandidatePanel.shared.hide()
            }
            return false
        }

        // In non-standard views that do not expose `selectedRange()`, never attempt backward
        // inline replacement (let the native keystroke pass through cleanly instead of doubling).
        if resp.replace_prev_chars > 0 {
            let curSel = ChimeSafeIMK.safeSelectedRange(of: client)
            if curSel.location == NSNotFound || curSel.location < resp.replace_prev_chars {
                MainActor.assumeIsolated {
                    ChimeEngineBridge.shared.reset(controllerKey: key)
                }
                return false
            }
        }

        let needsToastAnchor = isModeToggleToast
            || (resp.show_status_toast && (!resp.toast_override.isEmpty || isPunctToggleToast))
        let validRect = applyClientOutput(
            controllerKey: key,
            resp: resp,
            client: client,
            needsToastAnchor: needsToastAnchor
        )

        if isModeToggleToast {
            MainActor.assumeIsolated {
                ChimeEngineBridge.shared.presentModeChangeFeedback(
                    resp: resp,
                    controllerKey: key,
                    preferredRect: validRect
                )
            }
        } else if resp.show_status_toast && !resp.toast_override.isEmpty {
            MainActor.assumeIsolated {
                let rect = validRect ?? ChimeEngineBridge.shared.caretRect(for: key)
                StatusToastPanel.shared.show(
                    badge: resp.toast_override,
                    caretRect: rect
                )
            }
        } else if resp.show_status_toast && isPunctToggleToast {
            MainActor.assumeIsolated {
                let rect = validRect ?? ChimeEngineBridge.shared.caretRect(for: key)
                StatusToastPanel.shared.show(
                    badge: resp.chinese_punctuation ? "中。" : "英.",
                    caretRect: rect
                )
            }
        }
        return resp.handled
    }

    override public func commitComposition(_ sender: Any!) {
        let key = ObjectIdentifier(self)
        let resolvedClient = (sender as? IMKTextInput) ?? self.client()
        let resp: ChimeResponse? = MainActor.assumeIsolated {
            ChimeEngineBridge.shared.commitComposition(controllerKey: key)
        }
        guard let resp, let client = resolvedClient else { return }
        if !resp.committed_text.isEmpty {
            ChimeSafeIMK.safeInsertText(
                resp.committed_text,
                replacementRange: NSRange(location: NSNotFound, length: 0),
                into: client
            )
        }
        let update = MainActor.assumeIsolated {
            ChimeEngineBridge.shared.nextMarkUpdate(controllerKey: key, resp: resp)
        }
        update.apply(to: client, controller: self)
    }

    @discardableResult
    private func applyClientOutput(
        controllerKey: ObjectIdentifier,
        resp: ChimeResponse,
        client: IMKTextInput,
        needsToastAnchor: Bool = false
    ) -> NSRect? {
        if !resp.committed_text.isEmpty {
            if resp.replace_prev_chars > 0 {
                let sel = ChimeSafeIMK.safeSelectedRange(of: client)
                if sel.location != NSNotFound && sel.location >= resp.replace_prev_chars {
                    let repRange = NSRange(
                        location: sel.location - resp.replace_prev_chars,
                        length: resp.replace_prev_chars
                    )
                    ChimeSafeIMK.safeInsertText(
                        resp.committed_text,
                        replacementRange: repRange,
                        into: client
                    )
                } else {
                    ChimeSafeIMK.safeInsertText(
                        resp.committed_text,
                        replacementRange: NSRange(location: NSNotFound, length: 0),
                        into: client
                    )
                }
            } else {
                ChimeSafeIMK.safeInsertText(
                    resp.committed_text,
                    replacementRange: NSRange(location: NSNotFound, length: 0),
                    into: client
                )
            }
        }

        let update = MainActor.assumeIsolated {
            ChimeEngineBridge.shared.nextMarkUpdate(controllerKey: controllerKey, resp: resp)
        }
        update.apply(to: client, controller: self)

        // Reuse the locked candidate-panel caret anchor mid-composition instead of making 3
        // synchronous cross-process IMK caret XPC round-trips on every single letter, while still
        // re-sampling the first few keystrokes (`preedit <= 4`) so Canvas web editors like Google
        // Docs that asynchronously move their hidden composition iframe onto the document caret
        // snap immediately out of the viewport top-left corner (GitHub #45).
        let willShowPanel = !resp.preedit_text.isEmpty || !resp.ghost_text.isEmpty
        let needsCaretQuery: Bool = MainActor.assumeIsolated {
            if needsToastAnchor {
                return true
            }
            if !willShowPanel {
                return false
            }
            return CandidatePanel.shared.activeAnchorCaret == nil
                || resp.preedit_text.count <= 4
                || !resp.committed_text.isEmpty
        }
        let rect = needsCaretQuery ? ChimeEngineBridge.queryValidatedCaretRect(from: client) : nil

        MainActor.assumeIsolated {
            let bridge = ChimeEngineBridge.shared
            if !willShowPanel {
                bridge.recordObservedCaretRect(controllerKey: controllerKey, rect: rect)
                CandidatePanel.shared.hide()
            } else {
                bridge.updateCandidatePanel(controllerKey: controllerKey, response: resp, observedCaretRect: rect)
            }
        }
        return rect
    }
}
