import AppKit
import Carbon
import InputMethodKit
import XCTest
@testable import ChimeIME

final class ClientInputTests: XCTestCase {
    func testClickToFocusIsNotAKey() throws {
        for type: NSEvent.EventType in [.leftMouseDown, .rightMouseDown] {
            let click = try XCTUnwrap(NSEvent.mouseEvent(with: type, location: .zero, modifierFlags: [],
                timestamp: 0, windowNumber: 0, context: nil, eventNumber: 1, clickCount: 1, pressure: 1))
            XCTAssertNil(ChimeKeyInput(click))
        }
    }

    func testModifiersDoNotReadCharactersButKeyDownStillDoes() throws {
        let ctrl = try XCTUnwrap(NSEvent.keyEvent(with: .flagsChanged, location: .zero, modifierFlags: .control,
            timestamp: 0, windowNumber: 0, context: nil, characters: "", charactersIgnoringModifiers: "", isARepeat: false, keyCode: 59))
        let modifier = try XCTUnwrap(ChimeKeyInput(ctrl))
        XCTAssertEqual(modifier.keyCode, 59)
        XCTAssertEqual(modifier.ascii, 0)
        XCTAssertNil(modifier.charactersIgnoringModifiers)
        XCTAssertFalse(modifier.isControlPeriod)
        let n = try XCTUnwrap(NSEvent.keyEvent(with: .keyDown, location: .zero, modifierFlags: [],
            timestamp: 0, windowNumber: 0, context: nil, characters: "n", charactersIgnoringModifiers: "n", isARepeat: false, keyCode: 45))
        XCTAssertEqual(ChimeKeyInput(n)?.ascii, 110)
        XCTAssertEqual(ChimeKeyInput(n)?.charactersIgnoringModifiers, "n")
    }

    func testShiftedBracketsPreserveActualASCIIForCornerQuotes() throws {
        let cases: [(String, UInt16, Bool, UInt8)] = [
            ("[", 0x21, false, 0x5B),
            ("]", 0x1E, false, 0x5D),
            ("{", 0x21, true, 0x7B),
            ("}", 0x1E, true, 0x7D),
        ]
        for (character, keyCode, shifted, ascii) in cases {
            let event = try XCTUnwrap(NSEvent.keyEvent(
                with: .keyDown,
                location: .zero,
                modifierFlags: shifted ? .shift : [],
                timestamp: 0,
                windowNumber: 0,
                context: nil,
                characters: character,
                charactersIgnoringModifiers: character,
                isARepeat: false,
                keyCode: keyCode
            ))
            let input = try XCTUnwrap(ChimeKeyInput(event))
            XCTAssertEqual(input.ascii, ascii)
            XCTAssertEqual(input.keyCode, keyCode)
            XCTAssertEqual(input.flags.contains(.shift), shifted)
            XCTAssertFalse(input.isControlPeriod)
            XCTAssertFalse(input.isCommandShortcut)
            XCTAssertTrue(input.shouldReadSurroundingContext)
        }
    }

    func testCommittingIsNotCancellingTheComposition() {
        XCTAssertEqual(ClientMarkUpdate(previouslyMarked: false, committed: "", preedit: "ni"), .set("ni"))
        XCTAssertEqual(ClientMarkUpdate(previouslyMarked: true, committed: "你", preedit: ""), .none)
        XCTAssertEqual(ClientMarkUpdate(previouslyMarked: true, committed: "你", preedit: "hao"), .set("hao"))
        XCTAssertEqual(ClientMarkUpdate(previouslyMarked: true, committed: "", preedit: ""), .clear)
        XCTAssertEqual(ClientMarkUpdate(previouslyMarked: false, committed: "", preedit: ""), .none)
    }

    func testTier2ConfigAndStatusDecodingBackwardsCompatible() throws {
        let legacyConfig = try JSONDecoder().decode(ChimeConfigDTO.self, from: Data("{}".utf8))
        XCTAssertFalse(legacyConfig.tier2_enabled)
        XCTAssertEqual(legacyConfig.tier2_model_dir, "")
        XCTAssertEqual(legacyConfig.tier2_margin_threshold, 2.2, accuracy: 1e-6)
        XCTAssertEqual(legacyConfig.tier2_alpha, 0.45, accuracy: 1e-6)
        XCTAssertTrue(legacyConfig.neural_ghost_tab)
        XCTAssertTrue(legacyConfig.smart_punct_ghost)

        let tier2JSON = """
        {"tier2_enabled":true,"tier2_model_dir":"/tmp/qwen3-4b","tier2_margin_threshold":4.5,"tier2_alpha":0.75}
        """
        let decoded = try JSONDecoder().decode(ChimeConfigDTO.self, from: Data(tier2JSON.utf8))
        XCTAssertTrue(decoded.tier2_enabled)
        XCTAssertEqual(decoded.tier2_model_dir, "/tmp/qwen3-4b")
        XCTAssertEqual(decoded.tier2_margin_threshold, 4.5, accuracy: 1e-6)
        XCTAssertEqual(decoded.tier2_alpha, 0.75, accuracy: 1e-6)

        let statusJSON = """
        {"scheme":"full","pinyin_keys":10,"word_entries":20,"learned_habits":3,"neural_loaded":true,"tier2_loaded":true,"tier2_model_dir":"/tmp/qwen3-4b"}
        """
        let status = try JSONDecoder().decode(ChimeStatusDTO.self, from: Data(statusJSON.utf8))
        XCTAssertEqual(status.tier2_loaded, true)
        XCTAssertEqual(status.tier2_model_dir, "/tmp/qwen3-4b")

        let legacyStatusJSON = """
        {"scheme":"full","pinyin_keys":10,"word_entries":20,"learned_habits":3,"neural_loaded":true}
        """
        let legacyStatus = try JSONDecoder().decode(ChimeStatusDTO.self, from: Data(legacyStatusJSON.utf8))
        XCTAssertNil(legacyStatus.tier2_loaded)
    }

    func testReleaseManifestDecoupledPackVersionBackwardsCompatible() throws {
        let legacyJSON = """
        {"version":"0.17.1","pkg_sha256":"a","zip_sha256":"b","classics_sha256":"c","tech_sha256":"d"}
        """
        let legacy = try JSONDecoder().decode(ChimeReleaseManifest.self, from: Data(legacyJSON.utf8))
        XCTAssertEqual(legacy.effectivePacksVersion, "0.17.1")
        XCTAssertEqual(legacy.effectivePacksReleaseTag, "v0.17.1")

        let decoupledJSON = """
        {"version":"0.17.2","packs_version":"0.17.1","packs_release_tag":"v0.17.1","pkg_sha256":"a","zip_sha256":"b","classics_sha256":"c","tech_sha256":"d"}
        """
        let decoupled = try JSONDecoder().decode(ChimeReleaseManifest.self, from: Data(decoupledJSON.utf8))
        XCTAssertEqual(decoupled.effectivePacksVersion, "0.17.1")
        XCTAssertEqual(decoupled.effectivePacksReleaseTag, "v0.17.1")
        XCTAssertEqual(decoupled.effectiveBaseModelVersion, "0.17.1")
        XCTAssertEqual(decoupled.effectiveVoiceModelVersion, "0.19.0")
        XCTAssertFalse(ChimeUpdateManager.isVersionNewer(decoupled.effectivePacksVersion, than: "0.17.1"))

        let fourChannelJSON = """
        {
          "version":"0.19.2",
          "app_zip_url":"https://example.com/Chime-app-v0.19.2-macos-arm64.zip",
          "app_zip_sha256":"lite123",
          "app_zip_bytes":23000000,
          "base_model_version":"0.18.0",
          "base_model_url":"https://example.com/chime-base-model-v0.18.0.zip",
          "base_model_sha256":"base456",
          "base_model_bytes":135000000,
          "packs_version":"0.17.1",
          "packs_release_tag":"v0.17.1",
          "voice_model_version":"0.20.0",
          "voice_pack_url":"https://example.com/voice.zip",
          "voice_pack_sha256":"voice789",
          "voice_pack_bytes":420000000,
          "pkg_sha256":"a",
          "zip_sha256":"b",
          "classics_sha256":"c",
          "tech_sha256":"d"
        }
        """
        let fourCh = try JSONDecoder().decode(ChimeReleaseManifest.self, from: Data(fourChannelJSON.utf8))
        XCTAssertEqual(fourCh.app_zip_sha256, "lite123")
        XCTAssertEqual(fourCh.effectiveBaseModelVersion, "0.18.0")
        XCTAssertEqual(fourCh.effectiveVoiceModelVersion, "0.20.0")
        XCTAssertTrue(ChimeUpdateManager.isVersionNewer(fourCh.effectiveBaseModelVersion, than: "0.17.1"))
        XCTAssertTrue(ChimeUpdateManager.isVersionNewer(fourCh.effectiveVoiceModelVersion, than: "0.19.0"))
    }

    func testUpgradeSelfHealSkipsImkKillWhenHealthy() {
        // Healthy existing upgrade must never trigger destructive imklaunchagent kill.
        XCTAssertFalse(ChimeInputSourceRegistrar.shouldRunDestructiveSelfHeal(
            previousBuild: "30",
            currentBuild: "31",
            isExistingInstall: true,
            isHealthy: true
        ))
        // Broken/blank legacy existing upgrade still self-heals once.
        XCTAssertTrue(ChimeInputSourceRegistrar.shouldRunDestructiveSelfHeal(
            previousBuild: nil,
            currentBuild: "31",
            isExistingInstall: true,
            isHealthy: false
        ))
        // Same build never re-runs.
        XCTAssertFalse(ChimeInputSourceRegistrar.shouldRunDestructiveSelfHeal(
            previousBuild: "31",
            currentBuild: "31",
            isExistingInstall: true,
            isHealthy: false
        ))
        // Fresh first-time install never runs destructive self-heal.
        XCTAssertFalse(ChimeInputSourceRegistrar.shouldRunDestructiveSelfHeal(
            previousBuild: nil,
            currentBuild: "31",
            isExistingInstall: false,
            isHealthy: false
        ))
    }

    func testCommandShortcutsBypassSurroundingContextAndMarkAsCommand() throws {
        let cmdW = try XCTUnwrap(NSEvent.keyEvent(
            with: .keyDown,
            location: .zero,
            modifierFlags: .command,
            timestamp: 0,
            windowNumber: 0,
            context: nil,
            characters: "w",
            charactersIgnoringModifiers: "w",
            isARepeat: false,
            keyCode: 13
        ))
        let cmdInput = try XCTUnwrap(ChimeKeyInput(cmdW))
        XCTAssertTrue(cmdInput.isCommandShortcut)
        XCTAssertFalse(cmdInput.shouldReadSurroundingContext)

        let ctrlPeriod = try XCTUnwrap(NSEvent.keyEvent(
            with: .keyDown,
            location: .zero,
            modifierFlags: .control,
            timestamp: 0,
            windowNumber: 0,
            context: nil,
            characters: ".",
            charactersIgnoringModifiers: ".",
            isARepeat: false,
            keyCode: 0x2F
        ))
        let ctrlInput = try XCTUnwrap(ChimeKeyInput(ctrlPeriod))
        XCTAssertFalse(ctrlInput.isCommandShortcut)
        XCTAssertTrue(ctrlInput.isControlPeriod)
        XCTAssertFalse(ctrlInput.shouldReadSurroundingContext)

        let plainW = try XCTUnwrap(NSEvent.keyEvent(
            with: .keyDown,
            location: .zero,
            modifierFlags: [],
            timestamp: 0,
            windowNumber: 0,
            context: nil,
            characters: "w",
            charactersIgnoringModifiers: "w",
            isARepeat: false,
            keyCode: 13
        ))
        let plainInput = try XCTUnwrap(ChimeKeyInput(plainW))
        XCTAssertFalse(plainInput.isCommandShortcut)
        XCTAssertTrue(plainInput.shouldReadSurroundingContext)
    }

    func testPreferredAsciiKeyboardLayoutIsNonEmpty() {
        let layoutId = ChimeEngineBridge.preferredAsciiKeyboardLayoutID()
        XCTAssertFalse(layoutId.isEmpty)
        XCTAssertTrue(layoutId.contains("keylayout") || layoutId == "com.apple.keylayout.ABC")
    }

    func testVoiceConfigDefaultsOffAndBackwardsCompatible() throws {
        let legacy = try JSONDecoder().decode(ChimeConfigDTO.self, from: Data("{}".utf8))
        XCTAssertFalse(legacy.voice.enabled)
        XCTAssertTrue(legacy.voice.live_preview)
        XCTAssertTrue(legacy.voice.context_biasing)
        XCTAssertEqual(legacy.voice.hotkey, "right_option")
        XCTAssertEqual(legacy.voice.max_record_secs, 600)
        XCTAssertFalse(legacy.voice.auto_unload_idle)
        XCTAssertEqual(legacy.voice.idle_unload_minutes, 5)
        XCTAssertEqual(legacy.voice.effectiveIdleTimeoutSecs, 0)

        let longText = String(repeating: "这是一段超过三分钟的长语音测试句子，用于验证安全分片上屏绝不丢字。", count: 25)
        let chunks = ChimeVoiceController.chunkTextForIMK(longText, maxChars: 120)
        XCTAssertGreaterThan(chunks.count, 5)
        XCTAssertTrue(chunks.allSatisfy { $0.count <= 120 && !$0.isEmpty })
        XCTAssertEqual(chunks.joined(), longText)

        let customJSON = """
        {"voice":{"enabled":true,"hotkey":"fn","live_preview":false,"context_biasing":false,"max_record_secs":90,"auto_unload_idle":true,"idle_unload_minutes":15}}
        """
        let custom = try JSONDecoder().decode(ChimeConfigDTO.self, from: Data(customJSON.utf8))
        XCTAssertTrue(custom.voice.enabled)
        XCTAssertEqual(custom.voice.hotkey, "fn")
        XCTAssertFalse(custom.voice.live_preview)
        XCTAssertFalse(custom.voice.context_biasing)
        XCTAssertEqual(custom.voice.max_record_secs, 90)
        XCTAssertTrue(custom.voice.auto_unload_idle)
        XCTAssertEqual(custom.voice.idle_unload_minutes, 15)
        XCTAssertEqual(custom.voice.effectiveIdleTimeoutSecs, 900)
    }

    func testVoiceModelPackInstallAndFullCleanup() throws {
        let fm = FileManager.default
        let tmp = fm.temporaryDirectory.appendingPathComponent("chime-voice-pack-test-\(UUID().uuidString)", isDirectory: true)
        let src = tmp.appendingPathComponent("source", isDirectory: true)
        let root = tmp.appendingPathComponent("voice-models", isDirectory: true)
        defer { try? fm.removeItem(at: tmp) }

        try fm.createDirectory(at: src, withIntermediateDirectories: true)
        let pack = VoiceModelPack(rootDirectory: root)
        XCTAssertFalse(pack.isInstalled)
        XCTAssertEqual(pack.totalDiskUsageBytes, 0)

        for name in VoiceModelPack.requiredFiles {
            try Data("dummy-\(name)".utf8).write(to: src.appendingPathComponent(name))
        }
        try pack.installFromLocalDirectory(src)
        XCTAssertTrue(pack.isInstalled)
        XCTAssertGreaterThan(pack.totalDiskUsageBytes, 0)

        try pack.removeAll()
        XCTAssertFalse(pack.isInstalled)
        XCTAssertEqual(pack.totalDiskUsageBytes, 0)
    }

    func testVoiceHotkeySpecDistinguishesLeftRightAnyOptionAndStrippedImkFlags() {
        let rightOpt = VoiceHotkeySpec.spec(for: "right_option")
        let leftOpt = VoiceHotkeySpec.spec(for: "left_option")
        let anyOpt = VoiceHotkeySpec.spec(for: "any_option")

        let rightFlags = NSEvent.ModifierFlags(rawValue: NSEvent.ModifierFlags.option.rawValue | 0x40)
        let leftFlags = NSEvent.ModifierFlags(rawValue: NSEvent.ModifierFlags.option.rawValue | 0x20)
        let strippedFlags = NSEvent.ModifierFlags.option

        XCTAssertTrue(rightOpt.isDown(keyCode: 0x3D, flags: rightFlags))
        XCTAssertFalse(rightOpt.isDown(keyCode: 0x3A, flags: leftFlags))
        XCTAssertTrue(leftOpt.isDown(keyCode: 0x3A, flags: leftFlags))
        XCTAssertFalse(leftOpt.isDown(keyCode: 0x3D, flags: rightFlags))
        XCTAssertTrue(anyOpt.isDown(keyCode: 0x3A, flags: leftFlags))
        XCTAssertTrue(anyOpt.isDown(keyCode: 0x3D, flags: rightFlags))

        // When IMK IPC strips low NX device bits and sends keyCode 0, hardware flags resolve side.
        XCTAssertTrue(rightOpt.isDown(keyCode: 0, flags: strippedFlags, hardwareRawFlags: rightFlags.rawValue))
        XCTAssertFalse(rightOpt.isDown(keyCode: 0, flags: strippedFlags, hardwareRawFlags: leftFlags.rawValue))
        XCTAssertTrue(anyOpt.isDown(keyCode: 0, flags: strippedFlags, hardwareRawFlags: 0))

        // Chord combinations must not trigger hold-to-talk.
        XCTAssertTrue(rightOpt.hasOtherChordModifiers([.option, .command]))
        XCTAssertFalse(rightOpt.hasOtherChordModifiers([.option]))
    }

    func testVoiceAudioResamplerHandlesStandardAndDegenerateRates() {
        let src48k = (0..<480).map { Float($0) / 480.0 }
        let out16k = VoiceAudioResampler.resampleMono(src48k, sourceRate: 48_000, targetRate: 16_000)
        XCTAssertEqual(out16k.count, 160)
        XCTAssertEqual(VoiceAudioResampler.resampleMono(src48k, sourceRate: 16_000, targetRate: 16_000).count, 480)
        XCTAssertTrue(VoiceAudioResampler.resampleMono(src48k, sourceRate: 0).isEmpty)
        XCTAssertTrue(VoiceAudioResampler.resampleMono(src48k, sourceRate: .nan).isEmpty)
        XCTAssertTrue(VoiceAudioResampler.resampleMono([], sourceRate: 48_000).isEmpty)
    }

    func testEditableVoiceTargetPolicyBlocksNonEditableAndAllowsInputsTerminalsAndOverlays() {
        let own = "app.tyrchen.inputmethod.Chime"

        // 1. Focused input/textarea in Chrome/Electron -> allow
        XCTAssertEqual(
            ChimeEngineBridge.evaluateEditableVoiceTarget(.init(
                clientBundleId: "com.google.Chrome",
                frontmostBundleId: "com.google.Chrome",
                ownBundleId: own,
                windowLevel: 0,
                normalWindowLevel: 0,
                hasLiveCaret: true,
                hasValidRange: true,
                ownFirstResponderEditable: false
            )),
            .allow
        )

        // 2. Non-editable webpage body (no live caret) -> block
        XCTAssertEqual(
            ChimeEngineBridge.evaluateEditableVoiceTarget(.init(
                clientBundleId: "com.google.Chrome",
                frontmostBundleId: "com.google.Chrome",
                ownBundleId: own,
                windowLevel: 0,
                normalWindowLevel: 0,
                hasLiveCaret: false,
                hasValidRange: false,
                ownFirstResponderEditable: false
            )),
            .block(reason: "no_live_caret")
        )

        // 3. Blurred input in browser where selection is NSNotFound -> block even if caret cached
        XCTAssertEqual(
            ChimeEngineBridge.evaluateEditableVoiceTarget(.init(
                clientBundleId: "com.google.Chrome",
                frontmostBundleId: "com.google.Chrome",
                ownBundleId: own,
                windowLevel: 0,
                normalWindowLevel: 0,
                hasLiveCaret: true,
                hasValidRange: false,
                ownFirstResponderEditable: false
            )),
            .block(reason: "no_valid_selection")
        )

        // 4. Terminal emulator with live cursor rect and NSNotFound selection -> allow
        XCTAssertEqual(
            ChimeEngineBridge.evaluateEditableVoiceTarget(.init(
                clientBundleId: "com.mitchellh.ghostty",
                frontmostBundleId: "com.mitchellh.ghostty",
                ownBundleId: own,
                windowLevel: 0,
                normalWindowLevel: 0,
                hasLiveCaret: true,
                hasValidRange: false,
                ownFirstResponderEditable: false
            )),
            .allow
        )

        // 4b. Frontmost terminal emulator with transient missing caret rect (e.g. tab/split redraw) -> allow
        XCTAssertEqual(
            ChimeEngineBridge.evaluateEditableVoiceTarget(.init(
                clientBundleId: "com.mitchellh.ghostty",
                frontmostBundleId: "com.mitchellh.ghostty",
                ownBundleId: own,
                windowLevel: 0,
                normalWindowLevel: 0,
                hasLiveCaret: false,
                hasValidRange: false,
                ownFirstResponderEditable: false
            )),
            .allow
        )

        // 5. Stale background client when user switched to Finder -> block
        XCTAssertEqual(
            ChimeEngineBridge.evaluateEditableVoiceTarget(.init(
                clientBundleId: "com.google.Chrome",
                frontmostBundleId: "com.apple.finder",
                ownBundleId: own,
                windowLevel: 0,
                normalWindowLevel: 0,
                hasLiveCaret: true,
                hasValidRange: true,
                ownFirstResponderEditable: false
            )),
            .block(reason: "background_client:com.google.Chrome!=front:com.apple.finder")
        )

        // 6. Floating Spotlight overlay (windowLevel > normal) -> allow
        XCTAssertEqual(
            ChimeEngineBridge.evaluateEditableVoiceTarget(.init(
                clientBundleId: "com.apple.Spotlight",
                frontmostBundleId: "com.apple.finder",
                ownBundleId: own,
                windowLevel: 23,
                normalWindowLevel: 0,
                hasLiveCaret: true,
                hasValidRange: true,
                ownFirstResponderEditable: false
            )),
            .allow
        )

        // 7. Chime Preferences window: block non-editable controls, allow text fields
        XCTAssertEqual(
            ChimeEngineBridge.evaluateEditableVoiceTarget(.init(
                clientBundleId: own,
                frontmostBundleId: own,
                ownBundleId: own,
                windowLevel: 0,
                normalWindowLevel: 0,
                hasLiveCaret: true,
                hasValidRange: true,
                ownFirstResponderEditable: false
            )),
            .block(reason: "own_non_editable_window")
        )
        XCTAssertEqual(
            ChimeEngineBridge.evaluateEditableVoiceTarget(.init(
                clientBundleId: own,
                frontmostBundleId: own,
                ownBundleId: own,
                windowLevel: 0,
                normalWindowLevel: 0,
                hasLiveCaret: true,
                hasValidRange: true,
                ownFirstResponderEditable: true
            )),
            .allow
        )

        // 8. Optional zero-prompt AX non-editable role -> block
        XCTAssertEqual(
            ChimeEngineBridge.evaluateEditableVoiceTarget(.init(
                clientBundleId: "com.apple.Notes",
                frontmostBundleId: "com.apple.Notes",
                ownBundleId: own,
                windowLevel: 0,
                normalWindowLevel: 0,
                hasLiveCaret: true,
                hasValidRange: true,
                ownFirstResponderEditable: false,
                axBlockedRole: "AXButton"
            )),
            .block(reason: "ax_non_editable:AXButton")
        )
    }

    func testMinimalSuffixEditPreservesSharedPrefixAndHandlesDelete() {
        // 1. Multi-sentence `[REWRITE]` touching only sentence 2 leaves sentence 1 untouched!
        let e1 = ChimeVoiceController.minimalSuffixEdit(
            from: "先看架构。明天下午三点测发版。",
            to: "先看架构。明天下午四点测发版。"
        )
        XCTAssertEqual(e1.dropUtf16, "三点测发版。".utf16.count)
        XCTAssertEqual(e1.insertSuffix, "四点测发版。")

        // 2. Partial rollback dropping only the last sentence
        let e2 = ChimeVoiceController.minimalSuffixEdit(
            from: "先看架构。明天去公园。",
            to: "先看架构。"
        )
        XCTAssertEqual(e2.dropUtf16, "明天去公园。".utf16.count)
        XCTAssertEqual(e2.insertSuffix, "")

        // 3. Full delete (`[REWRITE]` empty)
        let e3 = ChimeVoiceController.minimalSuffixEdit(from: "机作字体。", to: "")
        XCTAssertEqual(e3.dropUtf16, "机作字体。".utf16.count)
        XCTAssertEqual(e3.insertSuffix, "")

        // 4. Pure append / no-op identical text
        let e4 = ChimeVoiceController.minimalSuffixEdit(from: "基座字体。", to: "基座字体。")
        XCTAssertEqual(e4.dropUtf16, 0)
        XCTAssertEqual(e4.insertSuffix, "")
    }

    func testSurroundingRangeClampsStrictDocumentBoundsNeverProbesPastEOF() {
        // 1. Empty Apple Notes document `{0, 0}`, `length = 0`: MUST NOT probe `{0, 16}` past EOF!
        let emptyDoc = ChimeSurroundingRange.compute(
            selection: NSRange(location: 0, length: 0),
            documentLength: 0
        )
        XCTAssertEqual(
            emptyDoc,
            ChimeSurroundingRange(leftRange: nil, rightRange: nil, clearLeftContext: true)
        )

        // 2. Cursor at end of document `{10, 0}`, `length = 10`: reads only in-bounds left `{0, 10}`, nil right!
        let atEOF = ChimeSurroundingRange.compute(
            selection: NSRange(location: 10, length: 0),
            documentLength: 10
        )
        XCTAssertEqual(
            atEOF,
            ChimeSurroundingRange(
                leftRange: NSRange(location: 0, length: 10),
                rightRange: nil,
                clearLeftContext: false
            )
        )

        // 3. Cursor mid-document `{120, 2}`, `length = 128`: clamps left to 96 and right to remaining 6!
        let midDoc = ChimeSurroundingRange.compute(
            selection: NSRange(location: 120, length: 2),
            documentLength: 128
        )
        XCTAssertEqual(
            midDoc,
            ChimeSurroundingRange(
                leftRange: NSRange(location: 24, length: 96),
                rightRange: NSRange(location: 122, length: 6),
                clearLeftContext: false
            )
        )

        // 4. Client with unknown `length()` (`nil` / `NSNotFound`): never guesses right range past EOF.
        let unknownLen = ChimeSurroundingRange.compute(
            selection: NSRange(location: 12, length: 0),
            documentLength: nil
        )
        XCTAssertEqual(
            unknownLen,
            ChimeSurroundingRange(
                leftRange: NSRange(location: 0, length: 12),
                rightRange: nil,
                clearLeftContext: false
            )
        )

        // 5. Invalid selection `{NSNotFound, 0}` returns nil safely.
        XCTAssertNil(
            ChimeSurroundingRange.compute(
                selection: NSRange(location: NSNotFound, length: 0),
                documentLength: 50
            )
        )

        // 6. Malformed `selection.length == NSNotFound` never overflows `NSMaxRange`.
        let malformedLen = ChimeSurroundingRange.compute(
            selection: NSRange(location: 5, length: NSNotFound),
            documentLength: 20
        )
        XCTAssertEqual(
            malformedLen,
            ChimeSurroundingRange(
                leftRange: NSRange(location: 0, length: 5),
                rightRange: NSRange(location: 5, length: 15),
                clearLeftContext: false
            )
        )

        // 7. Clients that under-report `length()` as 0 (or a value smaller than the caret) while
        //    returning a valid non-zero `selectedRange.location` must still read the left context.
        //    Treating the contradictory length as known clamps the caret to 0 and drops left text
        //    (Electron/Chromium, WeChat, DSH; GitHub #123).
        for reportedDocLen in [0, 4] {
            let underReported = ChimeSurroundingRange.compute(
                selection: NSRange(location: 12, length: 0),
                documentLength: reportedDocLen
            )
            XCTAssertEqual(
                underReported,
                ChimeSurroundingRange(
                    leftRange: NSRange(location: 0, length: 12),
                    rightRange: nil,
                    clearLeftContext: false
                )
            )
        }
    }

    func testSurroundingSyncStatePreservesRollingContextForStubClientsAndClearsForRealClients() {
        // 1. Real client (Chrome / Notes): empty doc clears, positive offset marks capable, clearing again works.
        var realClient = ChimeSurroundingSyncState()
        let initialEmpty = realClient.resolve(
            selection: NSRange(location: 0, length: 0),
            documentLength: 0
        ) { _ in nil }
        XCTAssertEqual(initialEmpty?.left, "")
        XCTAssertEqual(initialEmpty?.right, "")

        realClient.noteLocalEmission()
        let realRead = realClient.resolve(
            selection: NSRange(location: 2, length: 0),
            documentLength: 2
        ) { range in
            XCTAssertEqual(range, NSRange(location: 0, length: 2))
            return "你好"
        }
        XCTAssertTrue(realClient.clientReportsOffsets)
        XCTAssertEqual(realRead?.left, "你好")
        XCTAssertEqual(realRead?.right, "")

        let clearedReal = realClient.resolve(
            selection: NSRange(location: 0, length: 0),
            documentLength: 0
        ) { _ in nil }
        XCTAssertEqual(clearedReal?.left, "")
        XCTAssertEqual(clearedReal?.right, "")

        // 2. Non-empty document at start (`{0, 0}`, `length = 50`) clears left context and marks client capable.
        var nonEmptyStart = ChimeSurroundingSyncState()
        nonEmptyStart.noteLocalEmission()
        let startRead = nonEmptyStart.resolve(
            selection: NSRange(location: 0, length: 0),
            documentLength: 50
        ) { range in
            XCTAssertEqual(range, NSRange(location: 0, length: 16))
            return "world"
        }
        XCTAssertTrue(nonEmptyStart.clientReportsOffsets)
        XCTAssertEqual(startRead?.left, "")
        XCTAssertEqual(startRead?.right, "world")

        // 3. Stub client (Electron/VS Code, Antigravity, Kitty, WeChat): keeps reporting `{0, 0}` with length 0 or nil.
        for stubDocLen: Int? in [0, nil] {
            var stubClient = ChimeSurroundingSyncState()
            stubClient.noteLocalEmission()
            let result = stubClient.resolve(
                selection: NSRange(location: 0, length: 0),
                documentLength: stubDocLen
            ) { _ in nil }
            XCTAssertFalse(stubClient.clientReportsOffsets)
            XCTAssertNil(result)
        }

        // 4. Stub client returning empty string for a positive left range must not clear rolling context.
        var emptySubstringStub = ChimeSurroundingSyncState()
        emptySubstringStub.noteLocalEmission()
        let emptySubResult = emptySubstringStub.resolve(
            selection: NSRange(location: 5, length: 0),
            documentLength: nil
        ) { _ in "" }
        XCTAssertFalse(emptySubstringStub.clientReportsOffsets)
        XCTAssertNil(emptySubResult)

        // 5. After explicit invalidation (shortcut / click / arrow), `{0, 0}` clears again.
        var invalidatedStub = ChimeSurroundingSyncState()
        invalidatedStub.noteLocalEmission()
        invalidatedStub.noteContextInvalidated()
        let afterInvalidate = invalidatedStub.resolve(
            selection: NSRange(location: 0, length: 0),
            documentLength: 0
        ) { _ in nil }
        XCTAssertEqual(afterInvalidate?.left, "")
        XCTAssertEqual(afterInvalidate?.right, "")

        // 6. Contradictory under-reported length (`selection > documentLength`, #129): only mark
        //    capable if substring read actually returns non-empty text; empty/nil keeps rolling ctx.
        var underReportedStub = ChimeSurroundingSyncState()
        underReportedStub.noteLocalEmission()
        let emptyUnderReported = underReportedStub.resolve(
            selection: NSRange(location: 12, length: 0),
            documentLength: 4
        ) { _ in "" }
        XCTAssertFalse(underReportedStub.clientReportsOffsets)
        XCTAssertNil(emptyUnderReported)

        var underReportedReal = ChimeSurroundingSyncState()
        underReportedReal.noteLocalEmission()
        let realUnderReported = underReportedReal.resolve(
            selection: NSRange(location: 12, length: 0),
            documentLength: 4
        ) { range in
            XCTAssertEqual(range, NSRange(location: 0, length: 12))
            return "hello"
        }
        XCTAssertTrue(underReportedReal.clientReportsOffsets)
        XCTAssertEqual(realUnderReported?.left, "hello")
        XCTAssertEqual(realUnderReported?.right, "")
    }

    func testKeyInputAsciiFallbackHandlesEmptyOrNonAsciiCharactersFromSandboxedClients() {
        // Plain ASCII characters pass directly.
        XCTAssertEqual(
            ChimeKeyInput.resolveAsciiByte(
                characters: "n",
                charactersIgnoringModifiers: "n",
                keyCode: 0x2D,
                flags: []
            ),
            UInt8(ascii: "n")
        )

        // Empty or non-ASCII `characters` falls back to `charactersIgnoringModifiers` (respecting Shift).
        XCTAssertEqual(
            ChimeKeyInput.resolveAsciiByte(
                characters: "",
                charactersIgnoringModifiers: "a",
                keyCode: 0x00,
                flags: [.shift]
            ),
            UInt8(ascii: "A")
        )

        // Both empty/non-ASCII falls back to US-QWERTY virtual keyCode (`0x2D` -> `'n'`).
        XCTAssertEqual(
            ChimeKeyInput.resolveAsciiByte(
                characters: "π",
                charactersIgnoringModifiers: "π",
                keyCode: 0x2D,
                flags: []
            ),
            UInt8(ascii: "n")
        )

        // Option/Command modified dead-key events never fabricate plain ASCII letters.
        XCTAssertEqual(
            ChimeKeyInput.resolveAsciiByte(
                characters: "π",
                charactersIgnoringModifiers: "p",
                keyCode: 0x23,
                flags: [.option]
            ),
            0
        )
    }

    func testMarkedTextPayloadBuildsAttributedStringForPreeditAndEmptyStringForClear() {
        let empty = ClientMarkUpdate.buildMarkedPayload(for: "")
        XCTAssertEqual(empty as? String, "")

        let marked = ClientMarkUpdate.buildMarkedPayload(for: "nihao")
        let attr = marked as? NSAttributedString
        XCTAssertNotNil(attr)
        XCTAssertEqual(attr?.string, "nihao")
        XCTAssertEqual(
            attr?.attribute(.underlineStyle, at: 0, effectiveRange: nil) as? Int,
            NSUnderlineStyle.single.rawValue
        )
        XCTAssertEqual(
            attr?.attribute(.markedClauseSegment, at: 0, effectiveRange: nil) as? Int,
            0
        )
    }

    func testFeedbackURLIncludesSanitizedDiagnosticsAndTargetRepo() {
        let url = ChimeDiagnostics.buildFeedbackURL(diagnosticSummary: "Chime: v0.41.1\nActive App: com.apple.Notes")
        XCTAssertNotNil(url)
        XCTAssertTrue(url?.absoluteString.hasPrefix("https://github.com/tyrchen/chime/issues/new?") == true)
        let comps = url.flatMap { URLComponents(url: $0, resolvingAgainstBaseURL: false) }
        let body = comps?.queryItems?.first(where: { $0.name == "body" })?.value ?? ""
        XCTAssertTrue(body.contains("com.apple.Notes"))
    }

    func testModifierToggleSupportsControlKeysAndRejectsChords() {
        let leftCtrlFlags = NSEvent.ModifierFlags(rawValue: NSEvent.ModifierFlags.control.rawValue | 0x0001)
        let rightCtrlFlags = NSEvent.ModifierFlags(rawValue: NSEvent.ModifierFlags.control.rawValue | 0x2000)

        // 1. `both_control`: clean Left Control tap toggles.
        var state = ChimeModifierToggleState()
        XCTAssertFalse(state.processFlagsChanged(toggleRule: "both_control", keyCode: 0x3B, flags: leftCtrlFlags, now: 10.0))
        XCTAssertTrue(state.processFlagsChanged(toggleRule: "both_control", keyCode: 0x3B, flags: [], now: 10.12))

        // 2. `left_control`: ignores Right Control, accepts Left Control.
        XCTAssertFalse(state.processFlagsChanged(toggleRule: "left_control", keyCode: 0x3E, flags: rightCtrlFlags, now: 11.0))
        XCTAssertFalse(state.processFlagsChanged(toggleRule: "left_control", keyCode: 0x3E, flags: [], now: 11.10))
        XCTAssertFalse(state.processFlagsChanged(toggleRule: "left_control", keyCode: 0x3B, flags: leftCtrlFlags, now: 12.0))
        XCTAssertTrue(state.processFlagsChanged(toggleRule: "left_control", keyCode: 0x3B, flags: [], now: 12.10))

        // 3. `right_control`: accepts Right Control, ignores Left Control.
        XCTAssertFalse(state.processFlagsChanged(toggleRule: "right_control", keyCode: 0x3B, flags: leftCtrlFlags, now: 13.0))
        XCTAssertFalse(state.processFlagsChanged(toggleRule: "right_control", keyCode: 0x3B, flags: [], now: 13.10))
        XCTAssertFalse(state.processFlagsChanged(toggleRule: "right_control", keyCode: 0x3E, flags: rightCtrlFlags, now: 14.0))
        XCTAssertTrue(state.processFlagsChanged(toggleRule: "right_control", keyCode: 0x3E, flags: [], now: 14.10))

        // 4. `Ctrl + C` / key activity during Control hold must NOT trigger toggle.
        XCTAssertFalse(state.processFlagsChanged(toggleRule: "both_control", keyCode: 0x3B, flags: leftCtrlFlags, now: 15.0))
        state.noteNonModifierActivity()
        XCTAssertFalse(state.processFlagsChanged(toggleRule: "both_control", keyCode: 0x3B, flags: [], now: 15.10))

        // 5. `Ctrl + Shift` modifier chord must NOT trigger toggle.
        XCTAssertFalse(state.processFlagsChanged(toggleRule: "both_control", keyCode: 0x3B, flags: leftCtrlFlags, now: 16.0))
        XCTAssertFalse(state.processFlagsChanged(toggleRule: "both_control", keyCode: 0x38, flags: [.control, .shift], now: 16.05))
        XCTAssertFalse(state.processFlagsChanged(toggleRule: "both_control", keyCode: 0x3B, flags: [], now: 16.12))

        // 6. Long Control hold (>= 0.35 s) must NOT trigger toggle.
        XCTAssertFalse(state.processFlagsChanged(toggleRule: "both_control", keyCode: 0x3B, flags: leftCtrlFlags, now: 17.0))
        XCTAssertFalse(state.processFlagsChanged(toggleRule: "both_control", keyCode: 0x3B, flags: [], now: 17.50))
    }

    func testCapsLockSingleTapCooldownTimestampDedupAndShiftRealCapsLock() {
        var state = ChimeCapsLockToggleState()

        // 1. Clean bare Caps Lock tap toggles language and clears hardware lock.
        XCTAssertEqual(
            state.processFlagsChanged(
                keyCode: 0x39,
                flags: [.capsLock],
                eventTimestamp: 100.000,
                now: 10.000,
                hardwareLockState: true
            ),
            .toggleLanguageAndClearHardwareLock
        )

        // 2. Slow IMK duplicate arriving 75ms later with the SAME hardware eventTimestamp must be
        // deduplicated cleanly (never misclassified as a second press).
        XCTAssertEqual(
            state.processFlagsChanged(
                keyCode: 0x39,
                flags: [.capsLock],
                eventTimestamp: 100.000,
                now: 10.075,
                hardwareLockState: true
            ),
            .none
        )

        // 3. Synthetic `capsOn == false` echoes from `setLockState(false)` and sweep are ignored.
        XCTAssertEqual(
            state.processFlagsChanged(
                keyCode: 0x39,
                flags: [],
                eventTimestamp: 100.005,
                now: 10.005,
                hardwareLockState: false
            ),
            .none
        )
        XCTAssertEqual(
            state.processFlagsChanged(
                keyCode: 0x39,
                flags: [],
                eventTimestamp: 100.060,
                now: 10.060,
                hardwareLockState: false
            ),
            .none
        )

        // 4. Trailing physical key-up event within 200ms cooldown does NOT re-trigger.
        XCTAssertEqual(
            state.processFlagsChanged(
                keyCode: 0x39,
                flags: [.capsLock],
                eventTimestamp: 100.090,
                now: 10.090,
                hardwareLockState: true
            ),
            .none
        )

        // 5. Delayed stale key-up event at 300ms when hardware lock is ALREADY false does NOT trigger.
        XCTAssertEqual(
            state.processFlagsChanged(
                keyCode: 0x39,
                flags: [.capsLock],
                eventTimestamp: 100.300,
                now: 10.300,
                hardwareLockState: false
            ),
            .none
        )

        // 6. Next deliberate bare tap after cooldown with live hardwareLockState == true toggles cleanly.
        XCTAssertEqual(
            state.processFlagsChanged(
                keyCode: 0x39,
                flags: [.capsLock],
                eventTimestamp: 100.350,
                now: 10.350,
                hardwareLockState: true
            ),
            .toggleLanguageAndClearHardwareLock
        )

        // 7. `Shift + Caps Lock` explicitly engages real Caps Lock; bare Caps Lock exits it cleanly.
        XCTAssertEqual(
            state.processFlagsChanged(
                keyCode: 0x39,
                flags: [.shift, .capsLock],
                eventTimestamp: 101.000,
                now: 11.000,
                hardwareLockState: true
            ),
            .engagedRealCapsLockDirectly
        )
        XCTAssertTrue(state.isRealCapsLockLatched)
        XCTAssertEqual(
            state.processFlagsChanged(
                keyCode: 0x39,
                flags: [],
                eventTimestamp: 102.000,
                now: 12.000,
                hardwareLockState: false
            ),
            .disengagedRealCapsLock
        )
        XCTAssertFalse(state.isRealCapsLockLatched)

        // 8. Command/Control/Option + Caps Lock chords are ignored.
        XCTAssertEqual(
            state.processFlagsChanged(
                keyCode: 0x39,
                flags: [.command, .capsLock],
                eventTimestamp: 103.000,
                now: 13.000,
                hardwareLockState: true
            ),
            .none
        )

        // 9. External Caps Lock sync preserves latch state across IME switches.
        state.syncExternalCapsLockState(capsOn: true)
        XCTAssertEqual(
            state.processFlagsChanged(
                keyCode: 0x39,
                flags: [],
                eventTimestamp: 104.000,
                now: 14.000,
                hardwareLockState: false
            ),
            .disengagedRealCapsLock
        )
    }

    func testMenuIconRendererAndToggleKeyMetadata() {
        let enBadge = ChimeMenuIconRenderer.makeBadgeImage(glyph: "英")
        XCTAssertEqual(enBadge.size, NSSize(width: 16, height: 16))
        XCTAssertTrue(enBadge.isTemplate)

        let aBadge = ChimeMenuIconRenderer.makeBadgeImage(glyph: "A")
        XCTAssertEqual(aBadge.size, NSSize(width: 16, height: 16))
        XCTAssertTrue(aBadge.isTemplate)

        let twoCharBadge = ChimeMenuIconRenderer.makeBadgeImage(glyph: "En")
        XCTAssertEqual(twoCharBadge.size, NSSize(width: 16, height: 16))
        XCTAssertTrue(twoCharBadge.isTemplate)

        XCTAssertEqual(ChimeMenuIconRenderer.resolvedCustomGlyph("  EnX "), "En")
        XCTAssertEqual(ChimeMenuIconRenderer.resolvedCustomGlyph("   "), "英")
        XCTAssertEqual(ChimeMenuIconRenderer.resolvedCustomGlyph("A"), "A")
        // Control chars, zero-width chars, and BiDi overrides are strictly stripped.
        XCTAssertEqual(ChimeMenuIconRenderer.resolvedCustomGlyph("\u{202E}\u{200B}A\n\0B\u{FEFF}C"), "AB")
        XCTAssertEqual(ChimeMenuIconRenderer.resolvedCustomGlyph("\u{202E}\u{200B}\n\t"), "英")
        // Wide 2-CJK glyph renders safely without crashing or overflowing.
        let wideCjk = ChimeMenuIconRenderer.makeBadgeImage(glyph: "中文")
        XCTAssertEqual(wideCjk.size, NSSize(width: 16, height: 16))
        XCTAssertTrue(wideCjk.isTemplate)
        // `hidutil` delay parser accepts valid bounds and rejects invalid/out-of-range outputs.
        XCTAssertEqual(ChimeHardwareCapsLock.parseDelayOverrideMs("75\n"), 75)
        XCTAssertEqual(ChimeHardwareCapsLock.parseDelayOverrideMs("0"), 0)
        XCTAssertNil(ChimeHardwareCapsLock.parseDelayOverrideMs("(null)"))
        XCTAssertNil(ChimeHardwareCapsLock.parseDelayOverrideMs("9999"))

        XCTAssertEqual(ChimeEngineBridge.toggleKeyMenuSymbol("both_control"), "⌃")
        XCTAssertEqual(ChimeEngineBridge.toggleKeyMenuSymbol("caps_lock"), "⇪")
        XCTAssertEqual(ChimeEngineBridge.toggleKeyDisplayName("caps_lock"), "Caps Lock")
        XCTAssertEqual(ChimeEngineBridge.toggleKeyMenuSymbol("none"), "")
    }

    func testVoiceAudioResamplerHandlesBluetoothHfpNarrowbandAndWidebandRates() {
        // 8 kHz Bluetooth HFP SCO narrowband -> 16 kHz upsample
        let src8k = (0..<160).map { sin(Float($0) * 0.2) }
        let outFrom8k = VoiceAudioResampler.resampleMono(src8k, sourceRate: 8_000, targetRate: 16_000)
        XCTAssertEqual(outFrom8k.count, 320)

        // 24 kHz Bluetooth mSBC / wideband -> 16 kHz downsample
        let src24k = (0..<240).map { sin(Float($0) * 0.1) }
        let outFrom24k = VoiceAudioResampler.resampleMono(src24k, sourceRate: 24_000, targetRate: 16_000)
        XCTAssertEqual(outFrom24k.count, 160)
    }

    func testCandidateAppearanceConcentricCornerGeometryAndClamping() {
        // 1. Exact concentric rule for default 15 pt / 7 pt padding / 11 pt radius.
        let cell15 = CandidateAppearance.cellHeight(fontSize: 15)
        let style15 = CandidateAppearance.cornerStyle(
            panelRadius: 11,
            paddingV: 7,
            cellHeight: cell15,
            continuous: true
        )
        XCTAssertEqual(style15.panelRadius, 11, accuracy: 0.001)
        XCTAssertEqual(style15.cellRadius, 4, accuracy: 0.001)
        XCTAssertLessThanOrEqual(style15.badgeRadius, style15.cellRadius)
        XCTAssertTrue(style15.continuous)

        // 2. Sibling font sizes (13 pt compact through 48 pt large display) never exceed half-height.
        for fontSize in [CGFloat(13), 15, 28, 48] {
            let h = CandidateAppearance.cellHeight(fontSize: fontSize)
            for padV in [CGFloat(0), 7, 16] {
                let s = CandidateAppearance.cornerStyle(
                    panelRadius: 24,
                    paddingV: padV,
                    cellHeight: h,
                    continuous: true
                )
                XCTAssertLessThanOrEqual(s.panelRadius, floor((h + padV * 2) / 2))
                XCTAssertLessThanOrEqual(s.cellRadius, floor(h / 2))
                XCTAssertLessThanOrEqual(s.badgeRadius, floor(CandidateAppearance.badgeHeight / 2))
                XCTAssertGreaterThanOrEqual(s.cellRadius, 0)
                XCTAssertGreaterThanOrEqual(s.badgeRadius, 0)
            }
        }

        // 3. Boundary counter-examples: negative/oversized radii and zero height clamp cleanly.
        XCTAssertEqual(CandidateAppearance.clampedRadius(-8, height: 40), 0)
        XCTAssertEqual(CandidateAppearance.clampedRadius(999, height: 40), 20)
        XCTAssertEqual(CandidateAppearance.clampedRadius(12, height: 0), 0)
        XCTAssertEqual(CandidateAppearance.clampedRadius(12, height: 1), 0)

        // 4. Cross-layer config mapping & invalid material fallback.
        var dto = ChimeConfigDTO.default
        dto.candidate_material = "glass"
        dto.candidate_panel_radius = 16
        dto.candidate_padding_v = 10
        dto.candidate_padding_h = 14
        let glass = CandidateAppearance.make(from: dto)
        XCTAssertEqual(glass.material, .glass)
        XCTAssertEqual(glass.panelRadius, 16)
        XCTAssertEqual(glass.paddingV, 10)
        XCTAssertEqual(glass.paddingH, 14)

        dto.candidate_material = "unknown_material"
        XCTAssertEqual(CandidateAppearance.make(from: dto).material, .vibrancy)
    }

    @MainActor
    func testPanelBackdropUpdatesAppearanceAndWindowSizeSafely() {
        let backdrop = PanelBackdrop(appearance: .default)
        let content = NSSize(width: 320, height: 48)
        let vibSize = backdrop.windowSize(forContentSize: content)
        XCTAssertEqual(vibSize, content)

        var glassApp = PanelAppearance.default
        glassApp.material = .glass
        glassApp.panelRadius = 18
        glassApp.paddingV = 10
        glassApp.paddingH = 14
        backdrop.update(glassApp)
        let glassSize = backdrop.windowSize(forContentSize: content)
        XCTAssertGreaterThanOrEqual(glassSize.width, content.width)
        XCTAssertGreaterThanOrEqual(glassSize.height, content.height)
    }

    func testVoiceTriggerPolicySupportsHoldHybridAndToggleModesWithChordGuards() throws {
        // 1. Exact repro (#87): `.hybrid` short tap (< arm threshold OR < 0.32s after arm)
        //    enters/latches hands-free recording; second clean press stops immediately.
        XCTAssertEqual(
            VoiceTriggerPolicy.evaluateFlagsChange(
                mode: .hybrid,
                phase: .arming,
                down: false,
                otherHeld: false,
                holdDisarmed: false,
                activeHandsFree: false,
                pressDurationSecs: 0.11,
                hadActivityDuringPress: false
            ),
            .startHandsFreeImmediately
        )
        XCTAssertEqual(
            VoiceTriggerPolicy.evaluateFlagsChange(
                mode: .hybrid,
                phase: .recording,
                down: false,
                otherHeld: false,
                holdDisarmed: false,
                activeHandsFree: false,
                pressDurationSecs: 0.24,
                hadActivityDuringPress: false
            ),
            .latchHandsFree
        )
        XCTAssertEqual(
            VoiceTriggerPolicy.evaluateFlagsChange(
                mode: .hybrid,
                phase: .recording,
                down: true,
                otherHeld: false,
                holdDisarmed: false,
                activeHandsFree: true,
                pressDurationSecs: nil,
                hadActivityDuringPress: false
            ),
            .finishHandsFree
        )

        // 2. Sibling behavior: `.hybrid` long hold (>= 0.32s) finishes on key-up (hold-to-talk),
        //    and `.toggle` always latches hands-free on release regardless of hold duration.
        XCTAssertEqual(
            VoiceTriggerPolicy.evaluateFlagsChange(
                mode: .hybrid,
                phase: .recording,
                down: false,
                otherHeld: false,
                holdDisarmed: false,
                activeHandsFree: false,
                pressDurationSecs: 0.85,
                hadActivityDuringPress: false
            ),
            .finishHold
        )
        XCTAssertEqual(
            VoiceTriggerPolicy.evaluateFlagsChange(
                mode: .toggle,
                phase: .recording,
                down: false,
                otherHeld: false,
                holdDisarmed: false,
                activeHandsFree: false,
                pressDurationSecs: 1.20,
                hadActivityDuringPress: false
            ),
            .latchHandsFree
        )

        // 3. Boundary counter-examples: `.hold` never latches hands-free; chords and key/mouse
        //    activity during arming abort instead of triggering hands-free.
        XCTAssertEqual(
            VoiceTriggerPolicy.evaluateFlagsChange(
                mode: .hold,
                phase: .arming,
                down: false,
                otherHeld: false,
                holdDisarmed: false,
                activeHandsFree: false,
                pressDurationSecs: 0.09,
                hadActivityDuringPress: false
            ),
            .cancelArming
        )
        XCTAssertEqual(
            VoiceTriggerPolicy.evaluateFlagsChange(
                mode: .hybrid,
                phase: .arming,
                down: false,
                otherHeld: false,
                holdDisarmed: false,
                activeHandsFree: false,
                pressDurationSecs: 0.12,
                hadActivityDuringPress: true
            ),
            .cancelArming
        )
        XCTAssertEqual(
            VoiceTriggerPolicy.evaluateFlagsChange(
                mode: .hybrid,
                phase: .arming,
                down: true,
                otherHeld: true,
                holdDisarmed: false,
                activeHandsFree: false,
                pressDurationSecs: 0.05,
                hadActivityDuringPress: false
            ),
            .disarmChord
        )

        // 4. Cross-layer DTO decoding: legacy JSON omits `trigger_mode` and `normalize_variants`
        //    and falls back safely to `"hold"` and `true`.
        let legacy = try JSONDecoder().decode(ChimeConfigDTO.self, from: Data("{}".utf8))
        XCTAssertEqual(legacy.voice.trigger_mode, "hold")
        XCTAssertTrue(legacy.normalize_variants)
        XCTAssertEqual(VoiceTriggerMode.resolve("hybrid"), .hybrid)
        XCTAssertEqual(VoiceTriggerMode.resolve("toggle"), .toggle)
        XCTAssertEqual(VoiceTriggerMode.resolve("unknown"), .hold)
    }

    func testIssue111RegistrationDeduplicationStagingAndActiveSourceRestore() throws {
        let chimeId = ChimeInputSourceRegistrar.bundleId
        let abcEntry: [String: Any] = [
            "InputSourceKind": "Keyboard Layout",
            "KeyboardLayout Name": "ABC"
        ]
        let scimEntry: [String: Any] = [
            "Bundle ID": "com.apple.inputmethod.SCIM",
            "InputSourceKind": "Keyboard Input Method"
        ]
        let chimeLegacyEntry: [String: Any] = [
            "Bundle ID": chimeId,
            "Input Mode": ChimeInputSourceRegistrar.canonicalModeId,
            "InputSourceKind": "Input Mode"
        ]
        let canonicalWithChime: [String: Any] = [
            "AppleEnabledThirdPartyInputSources": [
                ["Bundle ID": chimeId, "Input Mode": ChimeInputSourceRegistrar.canonicalModeId, "InputSourceKind": "Input Mode"],
                ["Bundle ID": chimeId, "InputSourceKind": "Keyboard Input Method"]
            ]
        ]

        // 1. Exact repro (#111): macOS 15 canonical ledger owns Chime AND legacy HIToolbox ledger
        //    also holds a duplicate Chime entry -> strip Chime from legacy while keeping ABC/SCIM.
        let sanitized = ChimeInputSourceRegistrar.sanitizeLegacyHIToolboxEnabledSources(
            canonicalPlist: canonicalWithChime,
            legacyEnabledSources: [abcEntry, scimEntry, chimeLegacyEntry]
        )
        XCTAssertEqual(sanitized?.count, 2)
        XCTAssertFalse(sanitized?.contains(where: { ($0["Bundle ID"] as? String) == chimeId }) ?? true)
        XCTAssertTrue(sanitized?.contains(where: { ($0["Bundle ID"] as? String) == "com.apple.inputmethod.SCIM" }) ?? false)

        // 2. Sibling policies: skip redundant TISRegisterInputSource on healthy boots, restore
        //    active source within TTL after intentional restart, and stage updates outside Input Methods/.
        XCTAssertFalse(ChimeInputSourceRegistrar.shouldReregisterOnDaemonLaunch(
            isAlreadyRegisteredAndEnabled: true,
            isHealthy: true
        ))
        XCTAssertTrue(ChimeInputSourceRegistrar.shouldReregisterOnDaemonLaunch(
            isAlreadyRegisteredAndEnabled: true,
            isHealthy: false
        ))
        XCTAssertFalse(ChimeInputSourceRegistrar.shouldReregisterOnDaemonLaunch(
            isAlreadyRegisteredAndEnabled: false,
            isHealthy: false
        ))

        XCTAssertTrue(ChimeInputSourceRegistrar.shouldRestoreActiveSource(
            requestedUntilEpoch: 1030,
            now: 1005,
            isModeEnabled: true,
            isAlreadySelected: false
        ))
        XCTAssertFalse(ChimeInputSourceRegistrar.shouldRestoreActiveSource(
            requestedUntilEpoch: 999,
            now: 1005,
            isModeEnabled: true,
            isAlreadySelected: false
        ))
        XCTAssertFalse(ChimeInputSourceRegistrar.shouldRestoreActiveSource(
            requestedUntilEpoch: 1030,
            now: 1005,
            isModeEnabled: true,
            isAlreadySelected: true
        ))
        let stagingDir = ChimeUpdateManager.updateStagingDirectory()
        XCTAssertFalse(stagingDir.path.contains("/Input Methods/"))
        XCTAssertTrue(stagingDir.path.contains("/Application Support/Chime/"))

        // Bundled neural semver precedence: strictly newer bundle refreshes stale user neural,
        // while equal/newer user copies and unversioned custom drop-ins stay untouched.
        XCTAssertTrue(ChimeUpdateManager.shouldUpgradeBundledNeural(installedVersion: "0.30.0", bundledVersion: "0.46.0"))
        XCTAssertFalse(ChimeUpdateManager.shouldUpgradeBundledNeural(installedVersion: "0.46.0", bundledVersion: "0.46.0"))
        XCTAssertFalse(ChimeUpdateManager.shouldUpgradeBundledNeural(installedVersion: "0.47.0", bundledVersion: "0.46.0"))
        XCTAssertFalse(ChimeUpdateManager.shouldUpgradeBundledNeural(installedVersion: nil, bundledVersion: "0.46.0"))
        XCTAssertFalse(ChimeUpdateManager.shouldUpgradeBundledNeural(installedVersion: "0.30.0", bundledVersion: nil))

        // 3. Boundary counter-example (macOS 14): when canonical plist is absent or does NOT list
        //    Chime, legacy HIToolbox ledger MUST stay completely untouched.
        XCTAssertNil(ChimeInputSourceRegistrar.sanitizeLegacyHIToolboxEnabledSources(
            canonicalPlist: nil,
            legacyEnabledSources: [abcEntry, chimeLegacyEntry]
        ))
        XCTAssertNil(ChimeInputSourceRegistrar.sanitizeLegacyHIToolboxEnabledSources(
            canonicalPlist: ["AppleEnabledThirdPartyInputSources": []],
            legacyEnabledSources: [abcEntry, chimeLegacyEntry]
        ))
        XCTAssertNil(ChimeInputSourceRegistrar.sanitizeLegacyHIToolboxEnabledSources(
            canonicalPlist: canonicalWithChime,
            legacyEnabledSources: [abcEntry, scimEntry]
        ))

        // 4. Cross-layer binary plist round-trip on disk (idempotent second pass).
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("chime-issue111-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let canonicalData = try PropertyListSerialization.data(fromPropertyList: canonicalWithChime, format: .binary, options: 0)
        try canonicalData.write(to: tmp.appendingPathComponent("com.apple.inputsources.plist"))
        let legacyPlist: [String: Any] = ["AppleEnabledInputSources": [abcEntry, chimeLegacyEntry, scimEntry]]
        let legacyData = try PropertyListSerialization.data(fromPropertyList: legacyPlist, format: .binary, options: 0)
        let legacyURL = tmp.appendingPathComponent("com.apple.HIToolbox.plist")
        try legacyData.write(to: legacyURL)

        XCTAssertTrue(ChimeInputSourceRegistrar.deduplicateLegacyHIToolboxLedgerIfCanonicalExists(preferencesDir: tmp))
        XCTAssertFalse(ChimeInputSourceRegistrar.deduplicateLegacyHIToolboxLedgerIfCanonicalExists(preferencesDir: tmp))

        let reloadedData = try Data(contentsOf: legacyURL)
        let reloaded = try XCTUnwrap(
            PropertyListSerialization.propertyList(from: reloadedData, options: [], format: nil) as? [String: Any]
        )
        let remaining = try XCTUnwrap(reloaded["AppleEnabledInputSources"] as? [[String: Any]])
        XCTAssertEqual(remaining.count, 2)
        XCTAssertFalse(remaining.contains(where: { ($0["Bundle ID"] as? String) == chimeId }))
    }

    func testModifierToggleRejectsCmdShiftChordTailReleaseAndRecoversCleanly() {
        let leftShiftFlags = NSEvent.ModifierFlags(rawValue: NSEvent.ModifierFlags.shift.rawValue | 0x0002)
        let leftCtrlFlags = NSEvent.ModifierFlags(rawValue: NSEvent.ModifierFlags.control.rawValue | 0x0001)
        let cmdShiftFlags: NSEvent.ModifierFlags = [.command, .shift]
        let cmdCtrlFlags: NSEvent.ModifierFlags = [.command, .control]

        // 1. Exact reproduction (`Cmd+Shift+S` Save As): Command lifts slightly before Shift.
        //    The chord-tail event (`keyCode=0x37`, `flags=[.shift]`) MUST NOT arm a fresh Shift tap
        //    and releasing Shift afterwards MUST NOT silently flip Chime into English mode.
        var state = ChimeModifierToggleState()
        XCTAssertFalse(state.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x37, flags: [.command], now: 100.00))
        XCTAssertFalse(state.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x38, flags: cmdShiftFlags, now: 100.03))
        state.noteNonModifierActivity() // `S` keyDown while Save As shortcut fires
        XCTAssertFalse(state.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x37, flags: leftShiftFlags, now: 100.12))
        XCTAssertFalse(state.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x38, flags: [], now: 100.18))

        // 2. Sibling 1: Shift pressed first, then Command (`Shift+Cmd+S` without keyDown delivered
        //    to IME because host app intercepted the menu shortcut), Command lifts before Shift.
        XCTAssertFalse(state.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x38, flags: leftShiftFlags, now: 101.00))
        XCTAssertFalse(state.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x37, flags: cmdShiftFlags, now: 101.04))
        XCTAssertFalse(state.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x37, flags: leftShiftFlags, now: 101.10))
        XCTAssertFalse(state.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x38, flags: [], now: 101.15))

        // 3. Sibling 2: `both_control` with `Cmd+Ctrl+F` (fullscreen) releasing Command before Control.
        XCTAssertFalse(state.processFlagsChanged(toggleRule: "both_control", keyCode: 0x37, flags: [.command], now: 102.00))
        XCTAssertFalse(state.processFlagsChanged(toggleRule: "both_control", keyCode: 0x3B, flags: cmdCtrlFlags, now: 102.04))
        XCTAssertFalse(state.processFlagsChanged(toggleRule: "both_control", keyCode: 0x37, flags: leftCtrlFlags, now: 102.11))
        XCTAssertFalse(state.processFlagsChanged(toggleRule: "both_control", keyCode: 0x3B, flags: [], now: 102.16))

        // 4. Boundary & recovery: clean Shift tap right after `Cmd+Shift+S` or `Cmd+S` MUST still toggle.
        XCTAssertFalse(state.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x38, flags: leftShiftFlags, now: 103.00))
        XCTAssertTrue(state.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x38, flags: [], now: 103.10))

        // `Cmd+S` (unrelated non-target modifier) followed immediately by clean Shift tap.
        XCTAssertFalse(state.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x37, flags: [.command], now: 104.00))
        state.noteNonModifierActivity()
        XCTAssertFalse(state.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x37, flags: [], now: 104.08))
        XCTAssertFalse(state.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x38, flags: leftShiftFlags, now: 104.20))
        XCTAssertTrue(state.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x38, flags: [], now: 104.28))
    }

    func testIssue117InputSourceSwitchResetsToChineseOnlyWhenReturningFromOtherIME() {
        // 1. Exact repro (#117): user left Chime in inline English, switched to ABC, then switched
        //    back to Chime with `reset_to_chinese_on_activate == true` -> resets to Chinese!
        var policy = ChimeInputSourceActivationPolicy(initiallySelected: true)
        XCTAssertFalse(policy.shouldResetToChinese(isChimeNowSelected: false, resetEnabled: true, isInlineEnglish: true))
        XCTAssertTrue(policy.shouldResetToChinese(isChimeNowSelected: true, resetEnabled: true, isInlineEnglish: true))

        // 2. Sibling: window/app focus change while staying on Chime does NOT override English mode.
        XCTAssertFalse(policy.shouldResetToChinese(isChimeNowSelected: true, resetEnabled: true, isInlineEnglish: true))

        // 3. Boundary counter-examples: disabled option or already Chinese never triggers a toggle.
        XCTAssertFalse(policy.shouldResetToChinese(isChimeNowSelected: false, resetEnabled: false, isInlineEnglish: true))
        XCTAssertFalse(policy.shouldResetToChinese(isChimeNowSelected: true, resetEnabled: false, isInlineEnglish: true))
        XCTAssertFalse(policy.shouldResetToChinese(isChimeNowSelected: false, resetEnabled: true, isInlineEnglish: false))
        XCTAssertFalse(policy.shouldResetToChinese(isChimeNowSelected: true, resetEnabled: true, isInlineEnglish: false))
    }

    func testControllerSlotStoreFullLifecycleClosure() {
        final class FakeController {}
        final class FakeClient {}

        let ctrlA = FakeController()
        let ctrlB = FakeController()
        let keyA = ObjectIdentifier(ctrlA)
        let keyB = ObjectIdentifier(ctrlB)
        let client1 = FakeClient()
        let client2 = FakeClient()

        var store = ChimeControllerSlotStore()
        var allocatedSessions: [UInt64] = []
        let nextSession: () -> UInt64? = {
            let id = UInt64(allocatedSessions.count + 1)
            allocatedSessions.append(id)
            return id
        }

        // 1. Fresh activation allocates one session and sets activeControllerKey.
        XCTAssertFalse(store.ensureExistingSlot(controllerKey: keyA, client: client1))
        store.activate(
            controllerKey: keyA,
            client: client1,
            defaultCaretRect: NSRect(x: 10, y: 20, width: 1, height: 18),
            createSessionId: nextSession
        )
        XCTAssertEqual(allocatedSessions, [1])
        XCTAssertEqual(store.activeControllerKey, keyA)
        XCTAssertEqual(store.sessionId(for: keyA), 1)
        XCTAssertEqual(store.sessionId(), 1)

        // 2. Idle mouse click before any local emission performs zero FFI invalidation.
        XCTAssertFalse(store.consumeMouseClickInvalidation(for: keyA))

        // 3. After local emission, first mouse click invalidates once; repeated idle click does not.
        store.updateSlot(keyA) { slot in
            slot.noteLocalEmission()
            slot.inInlineEnglishWord = true
        }
        XCTAssertTrue(store.consumeMouseClickInvalidation(for: keyA))
        XCTAssertFalse(store.consumeMouseClickInvalidation(for: keyA))

        // 4. Same client object in ensureExistingSlot preserves transient state.
        store.updateSlot(keyA) { $0.noteLocalEmission() }
        XCTAssertTrue(store.ensureExistingSlot(controllerKey: keyA, client: client1))
        XCTAssertEqual(store[keyA]?.inInlineEnglishWord, true)
        XCTAssertEqual(store[keyA]?.surroundingSync.hasLocalContextSinceReset, true)

        // 5. Switching to a different client object on the same controller resets transient state.
        XCTAssertTrue(store.ensureExistingSlot(controllerKey: keyA, client: client2))
        XCTAssertEqual(store[keyA]?.inInlineEnglishWord, false)
        XCTAssertEqual(store[keyA]?.surroundingSync.hasLocalContextSinceReset, false)

        // 6. Reactivating an existing controller resets transient state WITHOUT leaking a new session.
        store.updateSlot(keyA) { slot in
            slot.noteLocalEmission()
            slot.inInlineEnglishWord = true
        }
        store.activate(
            controllerKey: keyA,
            client: client2,
            defaultCaretRect: .zero,
            createSessionId: nextSession
        )
        XCTAssertEqual(allocatedSessions, [1])
        XCTAssertEqual(store[keyA]?.inInlineEnglishWord, false)
        XCTAssertEqual(store[keyA]?.surroundingSync.hasLocalContextSinceReset, false)

        // 7. Sibling controller B activates independently; deactivating A leaves B intact and returns A's sessionId.
        store.activate(
            controllerKey: keyB,
            client: client1,
            defaultCaretRect: .zero,
            createSessionId: nextSession
        )
        XCTAssertEqual(store.activeControllerKey, keyB)
        XCTAssertEqual(store.deactivate(controllerKey: keyA), 1)
        XCTAssertEqual(store.activeControllerKey, keyB)
        XCTAssertNil(store[keyA])
        // Deactivating B clears activeControllerKey and returns sessionId 2; double-deactivate is nil.
        XCTAssertEqual(store.deactivate(controllerKey: keyB), 2)
        XCTAssertNil(store.activeControllerKey)
        XCTAssertNil(store.deactivate(controllerKey: keyB))
        XCTAssertEqual(store.count, 0)
    }

    func testBrowserClientPolicyProtectsChromeAndSiblingBrowsersWithoutRegressingNativeApps() {
        // 1. Exact repro: Chrome variants & Chromium.
        for chromeId in [
            "com.google.Chrome",
            "  com.google.Chrome  ",
            "COM.GOOGLE.CHROME.CANARY",
            "com.google.Chrome.beta",
            "org.chromium.Chromium",
        ] {
            XCTAssertTrue(ChimeBrowserClientPolicy.isBrowserBundle(chromeId), "expected browser: \(chromeId)")
            XCTAssertFalse(
                ChimeBrowserClientPolicy.shouldUseInlineVoicePreview(livePreviewEnabled: true, clientBundleId: chromeId),
                "browser must use HUD-only voice preview: \(chromeId)"
            )
            XCTAssertFalse(
                ChimeBrowserClientPolicy.shouldReadAxFocusedElementValue(for: chromeId),
                "browser must never read kAXValueAttribute: \(chromeId)"
            )
            XCTAssertEqual(ChimeBrowserClientPolicy.maxVoiceSelectionReadUtf16(for: chromeId), 1_000)
        }

        // 2. Sibling browsers across Chromium, WebKit, and Gecko families.
        for sibling in [
            "com.apple.Safari",
            "com.apple.SafariTechnologyPreview",
            "company.thebrowser.Browser",
            "company.thebrowser.dia",
            "com.microsoft.edgemac",
            "com.microsoft.edgemac.Beta",
            "com.brave.Browser",
            "com.brave.Browser.nightly",
            "org.mozilla.firefox",
            "app.zen-browser.zen",
            "com.vivaldi.Vivaldi",
            "com.operasoftware.Opera",
            "com.kagi.kagimacOS",
            "ai.perplexity.comet",
        ] {
            XCTAssertTrue(ChimeBrowserClientPolicy.isBrowserBundle(sibling), "expected sibling browser: \(sibling)")
            XCTAssertFalse(ChimeBrowserClientPolicy.shouldUseInlineVoicePreview(livePreviewEnabled: true, clientBundleId: sibling))
            XCTAssertFalse(ChimeBrowserClientPolicy.shouldReadAxFocusedElementValue(for: sibling))
        }

        // 3. Boundary counter-examples: native apps, terminals, and empty bundle IDs retain full capabilities.
        for nativeId in [
            "",
            "com.apple.Notes",
            "com.apple.TextEdit",
            "com.apple.Terminal",
            "com.mitchellh.ghostty",
            "com.tencent.xinWeChat",
        ] {
            XCTAssertFalse(ChimeBrowserClientPolicy.isBrowserBundle(nativeId), "must not classify native app as browser: \(nativeId)")
            XCTAssertTrue(ChimeBrowserClientPolicy.shouldUseInlineVoicePreview(livePreviewEnabled: true, clientBundleId: nativeId))
            XCTAssertFalse(ChimeBrowserClientPolicy.shouldUseInlineVoicePreview(livePreviewEnabled: false, clientBundleId: nativeId))
            XCTAssertTrue(ChimeBrowserClientPolicy.shouldReadAxFocusedElementValue(for: nativeId))
            XCTAssertEqual(ChimeBrowserClientPolicy.maxVoiceSelectionReadUtf16(for: nativeId), 4_000)
        }
    }

    @MainActor
    func testConsolidatedCaretProbeQueriesEachRangeOnceAndRecordsSlowIMKDiagnostics() {
        final class CountingClient: NSObject, IMKTextInput {
            var lengthCalls = 0
            var selectedRangeCalls = 0
            var markedRangeCalls = 0
            var lineRectCalls = 0

            func insertText(_ string: Any?, replacementRange: NSRange) {}
            func setMarkedText(_ string: Any?, selectionRange: NSRange, replacementRange: NSRange) {}
            func selectedRange() -> NSRange {
                selectedRangeCalls += 1
                return NSRange(location: 5, length: 0)
            }
            func markedRange() -> NSRange {
                markedRangeCalls += 1
                return NSRange(location: NSNotFound, length: 0)
            }
            func attributedSubstring(from range: NSRange) -> NSAttributedString? { nil }
            func length() -> Int {
                lengthCalls += 1
                return 10
            }
            func characterIndex(
                for point: NSPoint,
                tracking mappingMode: IMKLocationToOffsetMappingMode,
                inMarkedRange: UnsafeMutablePointer<ObjCBool>?
            ) -> Int { 0 }
            func attributes(
                forCharacterIndex index: Int,
                lineHeightRectangle lineRect: UnsafeMutablePointer<NSRect>?
            ) -> [AnyHashable: Any]? {
                lineRectCalls += 1
                lineRect?.pointee = NSRect(x: 200, y: 200, width: 1, height: 18)
                return [:]
            }
            func validAttributesForMarkedText() -> [Any]? { [] }
            func overrideKeyboard(withKeyboardNamed keyboardUniqueName: String?) {}
            func selectMode(_ modeIdentifier: String?) {}
            func supportsUnicode() -> Bool { true }
            func bundleIdentifier() -> String? { "com.google.Chrome" }
            func windowLevel() -> CGWindowLevel { 0 }
            func supportsProperty(_ property: TSMDocumentPropertyTag) -> Bool { false }
            func uniqueClientIdentifierString() -> String? { "CountingChrome" }
            func string(from range: NSRange, actualRange: NSRangePointer?) -> String? { nil }
            func firstRect(forCharacterRange range: NSRange, actualRange: NSRangePointer?) -> NSRect { .zero }
        }

        let client = CountingClient()
        let probe = ChimeEngineBridge.queryValidatedCaretProbe(from: client)
        XCTAssertEqual(client.lengthCalls, 1)
        XCTAssertEqual(client.markedRangeCalls, 1)
        XCTAssertEqual(client.selectedRangeCalls, 1)
        XCTAssertEqual(probe.selection, NSRange(location: 5, length: 0))
        XCTAssertEqual(probe.documentLength, 10)
        XCTAssertEqual(ChimeSafeIMK.safeWindowLevel(of: client), 0)

        ChimeDiagnostics.shared.recordSlowIMKCall(api: "setMarkedText", bundleId: "com.google.Chrome", elapsedMs: 245)
        XCTAssertTrue(
            ChimeDiagnostics.shared.recentEventLines().contains {
                $0.contains("[com.google.Chrome] slow_imk:setMarkedText (245ms)")
            }
        )
    }

    @MainActor
    func testAppleNativeLiquidGlassCapsulePresetAndSlideAnimationPolicy() {
        // 1. Apple Native chrome tokens vs non-Apple themes.
        let apple = CandidateThemePalette.resolve("apple_native")
        XCTAssertTrue(apple.usesAppleNativeChrome)
        XCTAssertEqual(apple.indexSeparator, " ")
        XCTAssertEqual(apple.selectedWordWeight, .medium)
        XCTAssertEqual(apple.indexFontScale, 0.65, accuracy: 0.001)
        XCTAssertGreaterThan(apple.indexBaselineLift(fontSize: 16), 0)
        XCTAssertEqual(apple.selectedPrimaryText, .white)
        XCTAssertEqual(apple.compactItemSpacing, 2.0, accuracy: 0.001)

        let rice = CandidateThemePalette.resolve("rice_paper")
        XCTAssertFalse(rice.usesAppleNativeChrome)
        XCTAssertEqual(rice.indexSeparator, ". ")
        XCTAssertEqual(rice.selectedWordWeight, .semibold)
        XCTAssertEqual(rice.indexBaselineLift(fontSize: 16), 0)

        // 2. Compact full-capsule height & preset preserve user's font_size, page_size, and layout.
        XCTAssertEqual(CandidateAppearance.cellHeight(fontSize: 15, compactAppleCapsule: true), 24.0, accuracy: 0.001)
        XCTAssertEqual(CandidateAppearance.cellHeight(fontSize: 16, compactAppleCapsule: true), 26.0, accuracy: 0.001)
        XCTAssertEqual(CandidateAppearance.cellHeight(fontSize: 20, compactAppleCapsule: true), 32.0, accuracy: 0.001)

        var cfg16 = ChimeConfigDTO.default
        cfg16.candidate_font_size = 16
        cfg16.page_size = 8
        cfg16.candidate_layout = "horizontal"
        CandidateAppearance.applyAppleNativePreset(to: &cfg16, glassSupported: true)
        XCTAssertEqual(cfg16.candidate_theme, "apple_native")
        XCTAssertEqual(cfg16.candidate_material, "glass")
        XCTAssertEqual(cfg16.candidate_padding_v, 3.0, accuracy: 0.001)
        XCTAssertEqual(cfg16.candidate_padding_h, 3.0, accuracy: 0.001)
        XCTAssertEqual(cfg16.candidate_panel_radius, 16.0, accuracy: 0.001)
        XCTAssertEqual(cfg16.candidate_font_size, 16)
        XCTAssertEqual(cfg16.page_size, 8)
        XCTAssertEqual(cfg16.candidate_layout, "horizontal")

        var cfg15 = ChimeConfigDTO.default
        cfg15.candidate_font_size = 15
        CandidateAppearance.applyAppleNativePreset(to: &cfg15, glassSupported: false)
        XCTAssertEqual(cfg15.candidate_material, "vibrancy")
        XCTAssertEqual(cfg15.candidate_panel_radius, 15.0, accuracy: 0.001)
        XCTAssertEqual(cfg15.candidate_font_size, 15)

        // 3. Sliding selection pill animation policy: animates only on same-page highlight changes.
        let base = CandidatePanel.RenderedSnapshot(
            candidateKeys: ["啊\u{001F}Exact", "阿\u{001F}Exact", "锕\u{001F}Exact"],
            highlightedIndex: 0,
            pageIndex: 0,
            totalPages: 2,
            gridExpanded: false,
            ghostText: "",
            inlineEnglishMode: false,
            chinesePunctuation: true,
            candidateLayout: "horizontal",
            candidateFontSize: 16,
            theme: .appleNative
        )
        let movedRight = CandidatePanel.RenderedSnapshot(
            candidateKeys: base.candidateKeys,
            highlightedIndex: 1,
            pageIndex: 0,
            totalPages: 2,
            gridExpanded: false,
            ghostText: "",
            inlineEnglishMode: false,
            chinesePunctuation: true,
            candidateLayout: "horizontal",
            candidateFontSize: 16,
            theme: .appleNative
        )
        let nextPage = CandidatePanel.RenderedSnapshot(
            candidateKeys: base.candidateKeys,
            highlightedIndex: 0,
            pageIndex: 1,
            totalPages: 2,
            gridExpanded: false,
            ghostText: "",
            inlineEnglishMode: false,
            chinesePunctuation: true,
            candidateLayout: "horizontal",
            candidateFontSize: 16,
            theme: .appleNative
        )
        let newCandidates = CandidatePanel.RenderedSnapshot(
            candidateKeys: ["清风\u{001F}Exact", "轻风\u{001F}Exact"],
            highlightedIndex: 1,
            pageIndex: 0,
            totalPages: 1,
            gridExpanded: false,
            ghostText: "",
            inlineEnglishMode: false,
            chinesePunctuation: true,
            candidateLayout: "horizontal",
            candidateFontSize: 16,
            theme: .appleNative
        )
        let expandedGrid = CandidatePanel.RenderedSnapshot(
            candidateKeys: base.candidateKeys,
            highlightedIndex: 1,
            pageIndex: 0,
            totalPages: 2,
            gridExpanded: true,
            ghostText: "",
            inlineEnglishMode: false,
            chinesePunctuation: true,
            candidateLayout: "horizontal",
            candidateFontSize: 16,
            theme: .appleNative
        )

        XCTAssertTrue(CandidatePanel.shouldAnimateSelectionSlide(
            previous: base, current: movedRight, wasVisible: true, reduceMotion: false
        ))
        XCTAssertFalse(CandidatePanel.shouldAnimateSelectionSlide(
            previous: base, current: movedRight, wasVisible: false, reduceMotion: false
        ))
        XCTAssertFalse(CandidatePanel.shouldAnimateSelectionSlide(
            previous: base, current: movedRight, wasVisible: true, reduceMotion: true
        ))
        XCTAssertFalse(CandidatePanel.shouldAnimateSelectionSlide(
            previous: base, current: nextPage, wasVisible: true, reduceMotion: false
        ))
        XCTAssertFalse(CandidatePanel.shouldAnimateSelectionSlide(
            previous: base, current: newCandidates, wasVisible: true, reduceMotion: false
        ))
        XCTAssertFalse(CandidatePanel.shouldAnimateSelectionSlide(
            previous: base, current: expandedGrid, wasVisible: true, reduceMotion: false
        ))
        XCTAssertFalse(CandidatePanel.shouldAnimateSelectionSlide(
            previous: base, current: base, wasVisible: true, reduceMotion: false
        ))

        // 4. In-place highlight update avoids view teardown only on exact same visible structure.
        XCTAssertTrue(CandidatePanel.canUpdateHighlightInPlace(
            previous: base, current: movedRight, wasVisible: true, cellCount: 3
        ))
        XCTAssertFalse(CandidatePanel.canUpdateHighlightInPlace(
            previous: base, current: movedRight, wasVisible: false, cellCount: 3
        ))
        XCTAssertFalse(CandidatePanel.canUpdateHighlightInPlace(
            previous: base, current: movedRight, wasVisible: true, cellCount: 1
        ))
        XCTAssertFalse(CandidatePanel.canUpdateHighlightInPlace(
            previous: base, current: nextPage, wasVisible: true, cellCount: 3
        ))
        XCTAssertFalse(CandidatePanel.canUpdateHighlightInPlace(
            previous: base, current: newCandidates, wasVisible: true, cellCount: 3
        ))
        XCTAssertFalse(CandidatePanel.canUpdateHighlightInPlace(
            previous: base, current: expandedGrid, wasVisible: true, cellCount: 3
        ))
        XCTAssertFalse(CandidatePanel.canUpdateHighlightInPlace(
            previous: base, current: base, wasVisible: true, cellCount: 3
        ))
    }

    @MainActor
    func testFloatingHUDsAdoptLiquidGlassAndVibrancySafely() {
        var glassCfg = ChimeConfigDTO.default
        glassCfg.candidate_theme = "apple_native"
        glassCfg.candidate_material = "glass"

        var vibrancyCfg = ChimeConfigDTO.default
        vibrancyCfg.candidate_theme = "mist_blue"
        vibrancyCfg.candidate_material = "vibrancy"

        VoiceInputPanel.shared.applyAppearance(glassCfg)
        VoiceInputPanel.shared.applyAppearance(vibrancyCfg)
        VoiceInputPanel.shared.applyTheme(id: "rice_paper")

        RewritePreviewPanel.shared.applyAppearance(glassCfg)
        RewritePreviewPanel.shared.applyAppearance(vibrancyCfg)
        RewritePreviewPanel.shared.applyTheme(id: "celadon")

        // Verify all 5 settings tabs expose non-empty symbols and captions.
        XCTAssertEqual(SettingsTab.allCases.count, 5)
        for tab in SettingsTab.allCases {
            XCTAssertFalse(tab.symbolName.isEmpty)
            XCTAssertFalse(tab.shortCaption.isEmpty)
        }
    }
}
