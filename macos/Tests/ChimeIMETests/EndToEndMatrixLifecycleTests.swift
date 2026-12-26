import AppKit
import CChimeFFI
import Foundation
import QuartzCore
import XCTest
@testable import ChimeIME

/// Batch 3D Part 2 D16 orthogonal matrix E2E suite (`clade:VP-55`, `E2E-1985`..`E2E-2048`,
/// `REG-081`..`REG-144`, 64 tests).
final class EndToEndMatrixLifecycleTests: XCTestCase {
    private func makeTempDir(_ label: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("chime-matrix-\(label)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func applyMinimalSuffixEdit(
        to oldText: String,
        dropUtf16: Int,
        insertSuffix: String
    ) -> String {
        let oldU16 = Array(oldText.utf16)
        let keepCount = max(0, oldU16.count - dropUtf16)
        let prefix = String(decoding: oldU16[..<keepCount], as: UTF16.self)
        return prefix + insertSuffix
    }

    // =========================================================================
    // Axis E: Combinatorial / Pairwise Feature-Flag & Mode Interaction Matrix
    // (E2E-1985 / REG-081 .. E2E-2000 / REG-096)
    // =========================================================================

    // E2E-1985 / REG-081
    func testModifierToggleAllSevenRulesPairwiseKeyAndSideMatrix() {
        let lShift = NSEvent.ModifierFlags(rawValue: NSEvent.ModifierFlags.shift.rawValue | 0x02)
        let rShift = NSEvent.ModifierFlags(rawValue: NSEvent.ModifierFlags.shift.rawValue | 0x04)
        let lCtrl = NSEvent.ModifierFlags(rawValue: NSEvent.ModifierFlags.control.rawValue | 0x01)
        let rCtrl = NSEvent.ModifierFlags(rawValue: NSEvent.ModifierFlags.control.rawValue | 0x2000)

        let keys: [(name: String, code: UInt16, downFlags: NSEvent.ModifierFlags)] = [
            ("lShift", 0x38, lShift),
            ("rShift", 0x3C, rShift),
            ("lCtrl", 0x3B, lCtrl),
            ("rCtrl", 0x3E, rCtrl),
        ]

        let expected: [String: Set<String>] = [
            "both_shift": ["lShift", "rShift"],
            "left_shift": ["lShift"],
            "right_shift": ["rShift"],
            "both_control": ["lCtrl", "rCtrl"],
            "left_control": ["lCtrl"],
            "right_control": ["rCtrl"],
            "none": [],
        ]

        for (rule, allowedSet) in expected {
            for key in keys {
                var state = ChimeModifierToggleState()
                let down = state.processFlagsChanged(toggleRule: rule, keyCode: key.code, flags: key.downFlags, now: 1.0)
                XCTAssertFalse(down, "down event must never toggle for rule=\(rule), key=\(key.name)")
                let up = state.processFlagsChanged(toggleRule: rule, keyCode: key.code, flags: [], now: 1.08)
                XCTAssertEqual(
                    up,
                    allowedSet.contains(key.name),
                    "mismatch for rule=\(rule), key=\(key.name)"
                )
            }
        }
    }

    // E2E-1986 / REG-082
    func testModifierToggleChordTaintingAcrossCmdOptCtrlShiftCombos() {
        let lShift = NSEvent.ModifierFlags(rawValue: NSEvent.ModifierFlags.shift.rawValue | 0x02)
        let lCtrl = NSEvent.ModifierFlags(rawValue: NSEvent.ModifierFlags.control.rawValue | 0x01)

        // Shift rules tainted by Cmd / Opt / Ctrl
        for other: NSEvent.ModifierFlags in [.command, .option, .control] {
            var st = ChimeModifierToggleState()
            XCTAssertFalse(st.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x38, flags: lShift, now: 1.0))
            XCTAssertFalse(st.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x37, flags: lShift.union(other), now: 1.06))
            // Other modifier releases first, leaving Shift still held
            XCTAssertFalse(st.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x37, flags: lShift, now: 1.12))
            // Shift finally releases -> must NOT toggle!
            XCTAssertFalse(st.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x38, flags: [], now: 1.18))
            // Next clean Shift tap recovers and toggles cleanly
            XCTAssertFalse(st.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x38, flags: lShift, now: 2.0))
            XCTAssertTrue(st.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x38, flags: [], now: 2.08))
        }

        // Control rules tainted by Cmd / Opt / Shift
        for other: NSEvent.ModifierFlags in [.command, .option, .shift] {
            var st = ChimeModifierToggleState()
            XCTAssertFalse(st.processFlagsChanged(toggleRule: "both_control", keyCode: 0x3B, flags: lCtrl, now: 1.0))
            XCTAssertFalse(st.processFlagsChanged(toggleRule: "both_control", keyCode: 0x37, flags: lCtrl.union(other), now: 1.06))
            XCTAssertFalse(st.processFlagsChanged(toggleRule: "both_control", keyCode: 0x37, flags: lCtrl, now: 1.12))
            XCTAssertFalse(st.processFlagsChanged(toggleRule: "both_control", keyCode: 0x3B, flags: [], now: 1.18))
            XCTAssertFalse(st.processFlagsChanged(toggleRule: "both_control", keyCode: 0x3B, flags: lCtrl, now: 2.0))
            XCTAssertTrue(st.processFlagsChanged(toggleRule: "both_control", keyCode: 0x3B, flags: [], now: 2.08))
        }
    }

    // E2E-1987 / REG-083
    func testModifierToggleHoldDurationBoundaryAndCooldownMatrix() {
        let lShift = NSEvent.ModifierFlags(rawValue: NSEvent.ModifierFlags.shift.rawValue | 0x02)

        // Just under 0.35s threshold (0.34s) -> toggles
        var fast = ChimeModifierToggleState()
        XCTAssertFalse(fast.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x38, flags: lShift, now: 10.0))
        XCTAssertTrue(fast.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x38, flags: [], now: 10.34))

        // At/above 0.35s threshold (0.36s) -> does not toggle
        var slow = ChimeModifierToggleState()
        XCTAssertFalse(slow.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x38, flags: lShift, now: 10.0))
        XCTAssertFalse(slow.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x38, flags: [], now: 10.36))

        // Cooldown: second tap finishing within 0.15s of previous toggle is suppressed; after 0.15s succeeds
        var cd = ChimeModifierToggleState()
        XCTAssertFalse(cd.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x38, flags: lShift, now: 1.0))
        XCTAssertTrue(cd.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x38, flags: [], now: 1.07))
        // Second tap ends at 1.19 (delta = 0.12 < 0.15) -> suppressed
        XCTAssertFalse(cd.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x38, flags: lShift, now: 1.13))
        XCTAssertFalse(cd.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x38, flags: [], now: 1.19))
        // Third tap ends at 1.50 (delta = 0.43 >= 0.15) -> toggles
        XCTAssertFalse(cd.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x38, flags: lShift, now: 1.42))
        XCTAssertTrue(cd.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x38, flags: [], now: 1.50))
    }

    // E2E-1988 / REG-084
    func testModifierToggleCapsLockRuleAndNonTargetKeyRejection() {
        var mod = ChimeModifierToggleState()
        // Non-Caps keyCode ignored under caps_lock rule
        XCTAssertFalse(mod.processFlagsChanged(toggleRule: "caps_lock", keyCode: 0x38, flags: [.capsLock], now: 1.0))
        // Chorded Caps Lock suppressed
        XCTAssertFalse(mod.processFlagsChanged(toggleRule: "caps_lock", keyCode: 0x39, flags: [.capsLock, .shift], now: 1.2))
        XCTAssertFalse(mod.processFlagsChanged(toggleRule: "caps_lock", keyCode: 0x39, flags: [.capsLock, .command], now: 1.4))
        // Clean Caps Lock toggles
        XCTAssertTrue(mod.processFlagsChanged(toggleRule: "caps_lock", keyCode: 0x39, flags: [.capsLock], now: 2.0))
        // Duplicate within 55ms IPC dedup suppressed
        XCTAssertFalse(mod.processFlagsChanged(toggleRule: "caps_lock", keyCode: 0x39, flags: [.capsLock], now: 2.02))
        // Next clean toggle after cooldown succeeds
        XCTAssertTrue(mod.processFlagsChanged(toggleRule: "caps_lock", keyCode: 0x39, flags: [], now: 2.30))
    }

    // E2E-1989 / REG-085
    func testCapsLockFullActionMatrixTapShiftChordTimestampAndHardware() {
        var caps = ChimeCapsLockToggleState()

        // 1. Bare tap with hardwareLockState == true -> toggleLanguageAndClearHardwareLock
        XCTAssertEqual(
            caps.processFlagsChanged(keyCode: 0x39, flags: [.capsLock], eventTimestamp: 100.0, now: 1.0, hardwareLockState: true),
            .toggleLanguageAndClearHardwareLock
        )
        // 2. Duplicate delivery within 5ms event timestamp -> none
        XCTAssertEqual(
            caps.processFlagsChanged(keyCode: 0x39, flags: [.capsLock], eventTimestamp: 100.002, now: 1.5, hardwareLockState: true),
            .none
        )
        // 3. Bare tap with hardwareLockState == false (stale key-up) -> none
        XCTAssertEqual(
            caps.processFlagsChanged(keyCode: 0x39, flags: [.capsLock], eventTimestamp: 102.0, now: 3.0, hardwareLockState: false),
            .none
        )
        // 4. Cmd/Ctrl/Opt chords -> none
        for chord: NSEvent.ModifierFlags in [[.capsLock, .command], [.capsLock, .control], [.capsLock, .option]] {
            XCTAssertEqual(
                caps.processFlagsChanged(keyCode: 0x39, flags: chord, eventTimestamp: 105.0, now: 5.0, hardwareLockState: true),
                .none
            )
        }
        // 5. Shift + CapsLock engages real Caps Lock
        XCTAssertEqual(
            caps.processFlagsChanged(keyCode: 0x39, flags: [.capsLock, .shift], eventTimestamp: 110.0, now: 10.0, hardwareLockState: true),
            .engagedRealCapsLockDirectly
        )
        XCTAssertTrue(caps.isRealCapsLockLatched)
        // 6. Bare CapsLock off disengages latched real Caps Lock
        XCTAssertEqual(
            caps.processFlagsChanged(keyCode: 0x39, flags: [], eventTimestamp: 111.0, now: 11.0, hardwareLockState: false),
            .disengagedRealCapsLock
        )
        XCTAssertFalse(caps.isRealCapsLockLatched)
    }

    // E2E-1990 / REG-086
    func testVoiceTriggerPolicyFullModePhaseMatrix() {
        // Idle transitions
        for mode in [VoiceTriggerMode.hold, .hybrid, .toggle] {
            XCTAssertEqual(
                VoiceTriggerPolicy.evaluateFlagsChange(
                    mode: mode, phase: .idle, down: true, otherHeld: false,
                    holdDisarmed: false, activeHandsFree: false, pressDurationSecs: nil, hadActivityDuringPress: false
                ),
                .beginArming
            )
            XCTAssertEqual(
                VoiceTriggerPolicy.evaluateFlagsChange(
                    mode: mode, phase: .idle, down: true, otherHeld: true,
                    holdDisarmed: false, activeHandsFree: false, pressDurationSecs: nil, hadActivityDuringPress: false
                ),
                .disarmChord
            )
            XCTAssertEqual(
                VoiceTriggerPolicy.evaluateFlagsChange(
                    mode: mode, phase: .idle, down: true, otherHeld: false,
                    holdDisarmed: true, activeHandsFree: false, pressDurationSecs: nil, hadActivityDuringPress: false
                ),
                .none
            )
        }

        // Arming release transitions differ by mode
        XCTAssertEqual(
            VoiceTriggerPolicy.evaluateFlagsChange(
                mode: .hold, phase: .arming, down: false, otherHeld: false,
                holdDisarmed: false, activeHandsFree: false, pressDurationSecs: 0.1, hadActivityDuringPress: false
            ),
            .cancelArming
        )
        XCTAssertEqual(
            VoiceTriggerPolicy.evaluateFlagsChange(
                mode: .hybrid, phase: .arming, down: false, otherHeld: false,
                holdDisarmed: false, activeHandsFree: false, pressDurationSecs: 0.1, hadActivityDuringPress: false
            ),
            .startHandsFreeImmediately
        )
        XCTAssertEqual(
            VoiceTriggerPolicy.evaluateFlagsChange(
                mode: .toggle, phase: .arming, down: false, otherHeld: false,
                holdDisarmed: false, activeHandsFree: false, pressDurationSecs: 0.1, hadActivityDuringPress: false
            ),
            .startHandsFreeImmediately
        )

        // Recording release transitions: hybrid short tap latches, long hold finishes; toggle always latches
        XCTAssertEqual(
            VoiceTriggerPolicy.evaluateFlagsChange(
                mode: .hybrid, phase: .recording, down: false, otherHeld: false,
                holdDisarmed: false, activeHandsFree: false, pressDurationSecs: 0.20, hadActivityDuringPress: false
            ),
            .latchHandsFree
        )
        XCTAssertEqual(
            VoiceTriggerPolicy.evaluateFlagsChange(
                mode: .hybrid, phase: .recording, down: false, otherHeld: false,
                holdDisarmed: false, activeHandsFree: false, pressDurationSecs: 0.40, hadActivityDuringPress: false
            ),
            .finishHold
        )
        XCTAssertEqual(
            VoiceTriggerPolicy.evaluateFlagsChange(
                mode: .toggle, phase: .recording, down: false, otherHeld: false,
                holdDisarmed: false, activeHandsFree: false, pressDurationSecs: 1.50, hadActivityDuringPress: false
            ),
            .latchHandsFree
        )

        // Finishing phase re-arm queueing
        XCTAssertEqual(
            VoiceTriggerPolicy.evaluateFlagsChange(
                mode: .hold, phase: .finishing, down: true, otherHeld: false,
                holdDisarmed: false, activeHandsFree: false, pressDurationSecs: nil, hadActivityDuringPress: false
            ),
            .queueReArm
        )
        XCTAssertEqual(
            VoiceTriggerPolicy.evaluateFlagsChange(
                mode: .hold, phase: .finishing, down: false, otherHeld: false,
                holdDisarmed: false, activeHandsFree: false, pressDurationSecs: nil, hadActivityDuringPress: false
            ),
            .clearPendingReArm
        )
    }

    // E2E-1991 / REG-087
    func testVoiceTriggerModeResolutionAliasesAndHotkeySpecMatrix() {
        XCTAssertEqual(VoiceTriggerMode.resolve("hybrid"), .hybrid)
        XCTAssertEqual(VoiceTriggerMode.resolve(" TAP_OR_HOLD "), .hybrid)
        XCTAssertEqual(VoiceTriggerMode.resolve("typeless"), .hybrid)
        XCTAssertEqual(VoiceTriggerMode.resolve("toggle"), .toggle)
        XCTAssertEqual(VoiceTriggerMode.resolve("tap"), .toggle)
        XCTAssertEqual(VoiceTriggerMode.resolve("hold"), .hold)
        XCTAssertEqual(VoiceTriggerMode.resolve("unknown"), .hold)

        let hotkeys: [(String, UInt16, NSEvent.ModifierFlags, UInt)] = [
            ("right_option", 0x3D, .option, 0x40),
            ("left_option", 0x3A, .option, 0x20),
            ("any_option", 0x3A, .option, 0x20),
            ("right_command", 0x36, .command, 0x10),
            ("right_control", 0x3E, .control, 0x2000),
            ("fn", 0x3F, .function, 0),
        ]
        for (name, kc, flag, devMask) in hotkeys {
            let spec = VoiceHotkeySpec.spec(for: name)
            XCTAssertFalse(spec.label.isEmpty)
            // Direct event with device bits
            let withDev = NSEvent.ModifierFlags(rawValue: flag.rawValue | devMask)
            XCTAssertTrue(spec.isDown(keyCode: kc, flags: withDev), "\(name) should be down with device bits")
            // Stripped IMK device bits recovered via hardwareRawFlags fallback
            XCTAssertTrue(spec.isDown(keyCode: 0, flags: flag, hardwareRawFlags: devMask), "\(name) hardware fallback failed")
            // Chord modifier detection
            XCTAssertFalse(spec.hasOtherChordModifiers(flag))
            let other: NSEvent.ModifierFlags = (flag == .shift) ? .command : .shift
            XCTAssertTrue(spec.hasOtherChordModifiers(flag.union(other)))
        }
    }

    // E2E-1992 / REG-088
    func testCandidateThemePaletteAllSevenThemesLightAndDarkColors() {
        XCTAssertEqual(CandidateThemePalette.allCases.count, 7)
        XCTAssertEqual(CandidateThemePalette.resolve("nonexistent_theme"), .system)

        let aqua = NSAppearance(named: .aqua)
        let dark = NSAppearance(named: .darkAqua)

        for theme in CandidateThemePalette.allCases {
            XCTAssertEqual(CandidateThemePalette.resolve(theme.rawValue), theme)
            XCTAssertFalse(theme.displayName.isEmpty)
            XCTAssertFalse(theme.subtitle.isEmpty)
            for app in [aqua, dark] {
                app?.performAsCurrentDrawingAppearance {
                    _ = theme.panelTint.usingColorSpace(.sRGB)
                    _ = theme.borderColor.usingColorSpace(.sRGB)
                    _ = theme.accentColor.usingColorSpace(.sRGB)
                    _ = theme.selectedBackground.usingColorSpace(.sRGB)
                    _ = theme.selectedHoverBackground.usingColorSpace(.sRGB)
                }
            }
        }
    }

    // E2E-1993 / REG-089
    func testCandidateAppearanceMaterialRadiiPaddingAndFontSizeMatrix() {
        for mat in CandidateMaterialKind.allCases {
            XCTAssertFalse(mat.label.isEmpty)
            var cfg = ChimeConfigDTO.default
            cfg.candidate_material = mat.rawValue
            cfg.candidate_panel_radius = 14
            cfg.candidate_padding_v = 8
            cfg.candidate_padding_h = 12
            let app = CandidateAppearance.make(from: cfg)
            XCTAssertEqual(app.material, mat)
            XCTAssertEqual(app.panelRadius, 14)
            XCTAssertEqual(app.paddingV, 8)
            XCTAssertEqual(app.paddingH, 12)
        }

        for fontSize: CGFloat in [12, 15, 20, 32, 48] {
            let cellH = CandidateAppearance.cellHeight(fontSize: fontSize)
            XCTAssertGreaterThan(cellH, fontSize)
            for padV: CGFloat in [0, 4, 7, 12] {
                for r: CGFloat in [0, 6, 11, 18, 30] {
                    for continuous in [true, false] {
                        let st = CandidateAppearance.cornerStyle(
                            panelRadius: r,
                            paddingV: padV,
                            cellHeight: cellH,
                            continuous: continuous
                        )
                        XCTAssertEqual(st.continuous, continuous)
                        XCTAssertGreaterThanOrEqual(st.panelRadius, st.cellRadius)
                        XCTAssertGreaterThanOrEqual(st.cellRadius, st.badgeRadius)
                        XCTAssertGreaterThanOrEqual(st.badgeRadius, 0)
                    }
                }
            }
        }
    }

    // E2E-1994 / REG-090
    func testNetworkProxyAllSchemesBareHostPortsAndApplyConfiguration() {
        defer { ChimeNetworkProxy.setProxyURL("") }

        let httpCases: [(String, String, Int)] = [
            ("http://127.0.0.1:7890", "127.0.0.1", 7890),
            ("https://proxy.example.com:8443", "proxy.example.com", 8443),
            ("127.0.0.1:1", "127.0.0.1", 1),
            ("localhost:65535", "localhost", 65535),
        ]
        for (raw, expectedHost, expectedPort) in httpCases {
            let dict = ChimeNetworkProxy.proxyDictionary(from: raw)
            XCTAssertNotNil(dict, "expected valid HTTP proxy for \(raw)")
            XCTAssertEqual(dict?[kCFNetworkProxiesHTTPProxy as String] as? String, expectedHost)
            XCTAssertEqual(dict?[kCFNetworkProxiesHTTPPort as String] as? Int, expectedPort)
            XCTAssertEqual(dict?[kCFNetworkProxiesHTTPSProxy as String] as? String, expectedHost)
            XCTAssertEqual(dict?[kCFNetworkProxiesHTTPSPort as String] as? Int, expectedPort)
        }

        for raw in ["socks://127.0.0.1:1080", "socks5://127.0.0.1:1080", "socks5h://127.0.0.1:1081"] {
            let dict = ChimeNetworkProxy.proxyDictionary(from: raw)
            XCTAssertNotNil(dict, "expected valid SOCKS proxy for \(raw)")
            XCTAssertEqual(dict?[kCFNetworkProxiesSOCKSEnable as String] as? Bool, true)
        }

        ChimeNetworkProxy.setProxyURL("  http://127.0.0.1:9999  ")
        XCTAssertEqual(ChimeNetworkProxy.currentProxyURL(), "http://127.0.0.1:9999")
        let cfg = URLSessionConfiguration.ephemeral
        ChimeNetworkProxy.apply(to: cfg)
        XCTAssertEqual(cfg.connectionProxyDictionary?[kCFNetworkProxiesHTTPPort as String] as? Int, 9999)
    }

    // E2E-1995 / REG-091
    func testEditableVoiceTargetPolicyRolesTerminalsOverlaysAndBackground() {
        // Foreground editable app -> allow
        let okSnap = ChimeEngineBridge.EditableVoiceTargetSnapshot(
            clientBundleId: "com.apple.Notes",
            frontmostBundleId: "com.apple.Notes",
            ownBundleId: "app.tyrchen.inputmethod.Chime",
            windowLevel: 0,
            normalWindowLevel: 0,
            hasLiveCaret: true,
            hasValidRange: true,
            ownFirstResponderEditable: false
        )
        XCTAssertEqual(ChimeEngineBridge.evaluateEditableVoiceTarget(okSnap), .allow)

        // Background client at normal window level -> block
        let bgSnap = ChimeEngineBridge.EditableVoiceTargetSnapshot(
            clientBundleId: "com.apple.Notes",
            frontmostBundleId: "com.apple.Safari",
            ownBundleId: "app.tyrchen.inputmethod.Chime",
            windowLevel: 0,
            normalWindowLevel: 0,
            hasLiveCaret: true,
            hasValidRange: true,
            ownFirstResponderEditable: false
        )
        if case .block(let reason) = ChimeEngineBridge.evaluateEditableVoiceTarget(bgSnap) {
            XCTAssertTrue(reason.contains("background_client"))
        } else {
            XCTFail("expected background client block")
        }

        // Floating Spotlight/Raycast overlay (windowLevel > normalWindowLevel) -> allow
        let overlaySnap = ChimeEngineBridge.EditableVoiceTargetSnapshot(
            clientBundleId: "com.raycast.macos",
            frontmostBundleId: "com.apple.Safari",
            ownBundleId: "app.tyrchen.inputmethod.Chime",
            windowLevel: 25,
            normalWindowLevel: 0,
            hasLiveCaret: true,
            hasValidRange: true,
            ownFirstResponderEditable: false
        )
        XCTAssertEqual(ChimeEngineBridge.evaluateEditableVoiceTarget(overlaySnap), .allow)

        // Own non-editable settings window -> block
        let ownNonEditable = ChimeEngineBridge.EditableVoiceTargetSnapshot(
            clientBundleId: "app.tyrchen.inputmethod.Chime",
            frontmostBundleId: "app.tyrchen.inputmethod.Chime",
            ownBundleId: "app.tyrchen.inputmethod.Chime",
            windowLevel: 0,
            normalWindowLevel: 0,
            hasLiveCaret: true,
            hasValidRange: true,
            ownFirstResponderEditable: false
        )
        XCTAssertEqual(ChimeEngineBridge.evaluateEditableVoiceTarget(ownNonEditable), .block(reason: "own_non_editable_window"))

        // AX non-editable role -> block
        let axBtn = ChimeEngineBridge.EditableVoiceTargetSnapshot(
            clientBundleId: "com.apple.Notes",
            frontmostBundleId: "com.apple.Notes",
            ownBundleId: "app.tyrchen.inputmethod.Chime",
            windowLevel: 0,
            normalWindowLevel: 0,
            hasLiveCaret: true,
            hasValidRange: true,
            ownFirstResponderEditable: false,
            axBlockedRole: "AXButton"
        )
        XCTAssertEqual(ChimeEngineBridge.evaluateEditableVoiceTarget(axBtn), .block(reason: "ax_non_editable:AXButton"))

        // Known terminals allow even without live caret or valid selection range
        for term in ["com.mitchellh.ghostty", "com.apple.Terminal", "com.googlecode.iterm2", "net.kovidgoyal.kitty"] {
            XCTAssertTrue(ChimeEngineBridge.isKnownTerminalBundle(term))
            let termSnap = ChimeEngineBridge.EditableVoiceTargetSnapshot(
                clientBundleId: term,
                frontmostBundleId: term,
                ownBundleId: "app.tyrchen.inputmethod.Chime",
                windowLevel: 0,
                normalWindowLevel: 0,
                hasLiveCaret: false,
                hasValidRange: false,
                ownFirstResponderEditable: false
            )
            XCTAssertEqual(ChimeEngineBridge.evaluateEditableVoiceTarget(termSnap), .allow)
        }
    }

    // E2E-1996 / REG-092
    func testClientKeyInputQwertyFallbackAll26LettersWithShiftAndCaps() {
        let map: [(UInt16, Character)] = [
            (0x00, "a"), (0x0B, "b"), (0x08, "c"), (0x02, "d"), (0x0E, "e"),
            (0x03, "f"), (0x05, "g"), (0x04, "h"), (0x22, "i"), (0x26, "j"),
            (0x28, "k"), (0x25, "l"), (0x2E, "m"), (0x2D, "n"), (0x1F, "o"),
            (0x23, "p"), (0x0C, "q"), (0x0F, "r"), (0x01, "s"), (0x11, "t"),
            (0x20, "u"), (0x09, "v"), (0x0D, "w"), (0x07, "x"), (0x10, "y"),
            (0x06, "z"),
        ]
        for (kc, ch) in map {
            let lower = ch.asciiValue!
            let upper = lower - 32
            XCTAssertEqual(
                ChimeKeyInput.resolveAsciiByte(characters: "", charactersIgnoringModifiers: nil, keyCode: kc, flags: []),
                lower
            )
            XCTAssertEqual(
                ChimeKeyInput.resolveAsciiByte(characters: "中", charactersIgnoringModifiers: nil, keyCode: kc, flags: [.shift]),
                upper
            )
            XCTAssertEqual(
                ChimeKeyInput.resolveAsciiByte(characters: nil, charactersIgnoringModifiers: nil, keyCode: kc, flags: [.capsLock]),
                upper
            )
            XCTAssertEqual(
                ChimeKeyInput.resolveAsciiByte(characters: "", charactersIgnoringModifiers: nil, keyCode: kc, flags: [.command]),
                0
            )
        }
    }

    // E2E-1997 / REG-093
    func testClientMarkUpdateAllStateTransitionsAndAttributedPayload() {
        // Exhaustive 8-case transition table
        XCTAssertEqual(ClientMarkUpdate(previouslyMarked: false, committed: "", preedit: ""), .none)
        XCTAssertEqual(ClientMarkUpdate(previouslyMarked: false, committed: "", preedit: "ni"), .set("ni"))
        XCTAssertEqual(ClientMarkUpdate(previouslyMarked: false, committed: "你", preedit: ""), .none)
        XCTAssertEqual(ClientMarkUpdate(previouslyMarked: false, committed: "你", preedit: "hao"), .set("hao"))
        XCTAssertEqual(ClientMarkUpdate(previouslyMarked: true, committed: "", preedit: ""), .clear)
        XCTAssertEqual(ClientMarkUpdate(previouslyMarked: true, committed: "", preedit: "ni"), .set("ni"))
        XCTAssertEqual(ClientMarkUpdate(previouslyMarked: true, committed: "你", preedit: ""), .none)
        XCTAssertEqual(ClientMarkUpdate(previouslyMarked: true, committed: "你", preedit: "hao"), .set("hao"))

        // Empty payload returns empty String
        XCTAssertEqual(ClientMarkUpdate.buildMarkedPayload(for: "") as? String, "")

        // Default attributed payload includes underline & markedClauseSegment
        let attr = ClientMarkUpdate.buildMarkedPayload(for: "nihao") as? NSAttributedString
        XCTAssertEqual(attr?.string, "nihao")
        let attrs = attr?.attributes(at: 0, effectiveRange: nil)
        XCTAssertNotNil(attrs?[.underlineStyle])
        XCTAssertEqual(attrs?[.markedClauseSegment] as? Int, 0)

        // Custom style attributes preserved
        let custom = ClientMarkUpdate.buildMarkedPayload(
            for: "test",
            styleAttributes: [NSAttributedString.Key.markedClauseSegment: 2]
        ) as? NSAttributedString
        XCTAssertEqual(custom?.attributes(at: 0, effectiveRange: nil)[.markedClauseSegment] as? Int, 2)
    }

    // E2E-1998 / REG-094
    func testMenuIconRendererAllFourBadgeStylesAndCustomGlyphTrim() {
        // Mirrors all 4 menu_bar_en_icon styles: boxed_ying, boxed_a, en_text, custom
        let styles: [(raw: String, expected: String)] = [
            ("英", "英"),
            ("A", "A"),
            ("En", "En"),
            ("  拼 音 符  ", "拼音"),
        ]
        for (raw, expected) in styles {
            let resolved = ChimeMenuIconRenderer.resolvedCustomGlyph(raw)
            XCTAssertEqual(resolved, expected)
            let img = ChimeMenuIconRenderer.makeBadgeImage(glyph: resolved)
            XCTAssertTrue(img.isTemplate)
            XCTAssertEqual(img.size.width, 16)
            XCTAssertEqual(img.size.height, 16)
            XCTAssertNotNil(img.tiffRepresentation)
        }
    }

    // E2E-1999 / REG-095
    func testVoiceConfigEffectiveIdleTimeoutAndChunkTextBoundaryMatrix() {
        var cfg = ChimeVoiceConfigDTO.default
        cfg.auto_unload_idle = false
        cfg.idle_unload_minutes = 15
        XCTAssertEqual(cfg.effectiveIdleTimeoutSecs, 0)

        cfg.auto_unload_idle = true
        for (mins, expectedSecs): (UInt64, UInt64) in [(0, 60), (1, 60), (5, 300), (1440, 86_400), (9999, 86_400)] {
            cfg.idle_unload_minutes = mins
            XCTAssertEqual(cfg.effectiveIdleTimeoutSecs, expectedSecs)
        }

        let prose = "第一句测试语音分片。第二句包含逗号，以及英文 Rust and Swift! 第三句结束。"
        for maxChars in [10, 20, 120] {
            let chunks = ChimeVoiceController.chunkTextForIMK(prose, maxChars: maxChars)
            XCTAssertEqual(chunks.joined(), prose)
            XCTAssertTrue(chunks.allSatisfy { !$0.isEmpty && $0.count <= maxChars })
        }
    }

    // E2E-2000 / REG-096
    func testHardwareCapsLockDelayOverrideParserAllValidAndInvalidOutputs() {
        XCTAssertEqual(ChimeHardwareCapsLock.parseDelayOverrideMs("0"), 0)
        XCTAssertEqual(ChimeHardwareCapsLock.parseDelayOverrideMs("75\n"), 75)
        XCTAssertEqual(ChimeHardwareCapsLock.parseDelayOverrideMs("header\n  200  \n"), 200)
        XCTAssertNil(ChimeHardwareCapsLock.parseDelayOverrideMs(nil))
        XCTAssertNil(ChimeHardwareCapsLock.parseDelayOverrideMs(""))
        XCTAssertNil(ChimeHardwareCapsLock.parseDelayOverrideMs("-1"))
        XCTAssertNil(ChimeHardwareCapsLock.parseDelayOverrideMs("201"))
        XCTAssertNil(ChimeHardwareCapsLock.parseDelayOverrideMs("not-a-number"))
    }

    // =========================================================================
    // Axis F: Full Multi-Step Lifecycle, Pipeline & Recovery Closure
    // (E2E-2001 / REG-097 .. E2E-2016 / REG-112)
    // =========================================================================

    // E2E-2001 / REG-097
    func testSlotStoreMultiControllerActivateSwitchClientSwapAndTeardown() {
        final class FakeCtrl {}
        final class FakeCli {}
        let ctrlA = FakeCtrl()
        let ctrlB = FakeCtrl()
        let cli1 = FakeCli()
        let cli2 = FakeCli()
        let keyA = ObjectIdentifier(ctrlA)
        let keyB = ObjectIdentifier(ctrlB)

        var store = ChimeControllerSlotStore()
        store.activate(controllerKey: keyA, client: cli1, defaultCaretRect: NSRect(x: 10, y: 20, width: 1, height: 18)) { 101 }
        store.updateSlot(keyA) { slot in
            slot.inInlineEnglishWord = true
            slot.noteLocalEmission()
            slot.recordObservedCaret(NSRect(x: 100, y: 200, width: 1, height: 20))
        }
        XCTAssertTrue(store[keyA]?.inInlineEnglishWord ?? false)
        XCTAssertTrue(store[keyA]?.surroundingSync.hasLocalContextSinceReset ?? false)

        // Swapping IMKTextInput client object on same controller must reset transient state!
        XCTAssertTrue(store.ensureExistingSlot(controllerKey: keyA, client: cli2))
        XCTAssertFalse(store[keyA]?.inInlineEnglishWord ?? true)
        XCTAssertFalse(store[keyA]?.surroundingSync.hasLocalContextSinceReset ?? true)
        XCTAssertEqual(store.sessionId(for: keyA), 101)

        // Activate controller B and verify mouse-click invalidation gating
        store.activate(controllerKey: keyB, client: cli2, defaultCaretRect: .zero) { 202 }
        XCTAssertEqual(store.activeControllerKey, keyB)
        XCTAssertFalse(store.consumeMouseClickInvalidation(for: keyB))
        store.updateSlot(keyB) { $0.noteLocalEmission() }
        XCTAssertTrue(store.consumeMouseClickInvalidation(for: keyB))
        XCTAssertFalse(store.consumeMouseClickInvalidation(for: keyB))

        XCTAssertEqual(store.deactivate(controllerKey: keyA), 101)
        XCTAssertEqual(store.activeControllerKey, keyB)
        XCTAssertEqual(store.deactivate(controllerKey: keyB), 202)
        XCTAssertNil(store.activeControllerKey)
        XCTAssertEqual(store.count, 0)
    }

    // E2E-2002 / REG-098
    func testSlotStoreReactivationAndNilSessionAllocatorSafety() {
        final class FakeCtrl {}
        let ctrl = FakeCtrl()
        let key = ObjectIdentifier(ctrl)
        var store = ChimeControllerSlotStore()

        // Nil allocator must not insert a broken slot
        store.activate(controllerKey: key, client: nil, defaultCaretRect: .zero) { nil }
        XCTAssertEqual(store.count, 0)
        XCTAssertEqual(store.sessionId(for: key), 0)

        // Real allocation then reactivation resets transient state without leaking session
        var created = 0
        store.activate(controllerKey: key, client: nil, defaultCaretRect: .zero) {
            created += 1
            return 777
        }
        store.updateSlot(key) {
            $0.inInlineEnglishWord = true
            $0.noteLocalEmission()
        }
        store.activate(controllerKey: key, client: nil, defaultCaretRect: .zero) {
            created += 1
            return 888
        }
        XCTAssertEqual(created, 1)
        XCTAssertEqual(store.sessionId(for: key), 777)
        XCTAssertFalse(store[key]?.inInlineEnglishWord ?? true)
        XCTAssertEqual(store.deactivate(controllerKey: key), 777)
    }

    // E2E-2003 / REG-099
    func testInputSourceActivationPolicyMultiSwitchTisVsWindowFocusSequence() {
        var policy = ChimeInputSourceActivationPolicy(initiallySelected: true)
        // Normal window focus switch while Chime stayed selected -> keep inline English
        XCTAssertFalse(policy.shouldResetToChinese(isChimeNowSelected: true, resetEnabled: true, isInlineEnglish: true))
        // Switch away to ABC
        XCTAssertFalse(policy.shouldResetToChinese(isChimeNowSelected: false, resetEnabled: true, isInlineEnglish: true))
        // Switch back to Chime -> resets to Chinese!
        XCTAssertTrue(policy.shouldResetToChinese(isChimeNowSelected: true, resetEnabled: true, isInlineEnglish: true))
        // Subsequent focus change inside Chime -> false
        XCTAssertFalse(policy.shouldResetToChinese(isChimeNowSelected: true, resetEnabled: true, isInlineEnglish: true))
        // Switch to Japanese and back while already in Chinese -> false
        XCTAssertFalse(policy.shouldResetToChinese(isChimeNowSelected: false, resetEnabled: true, isInlineEnglish: false))
        XCTAssertFalse(policy.shouldResetToChinese(isChimeNowSelected: true, resetEnabled: true, isInlineEnglish: false))
        // Switch to ABC and back with resetEnabled == false -> false
        XCTAssertFalse(policy.shouldResetToChinese(isChimeNowSelected: false, resetEnabled: false, isInlineEnglish: true))
        XCTAssertFalse(policy.shouldResetToChinese(isChimeNowSelected: true, resetEnabled: false, isInlineEnglish: true))
    }

    // E2E-2004 / REG-100
    func testSurroundingSyncStateRealClientStubClientInterleavedLifecycle() {
        var sync = ChimeSurroundingSyncState()
        sync.noteLocalEmission()
        // Stub client reports {0,0}, len=0 after local emission -> preserves rolling context (nil)
        XCTAssertNil(sync.resolve(selection: NSRange(location: 0, length: 0), documentLength: 0) { _ in "" })
        XCTAssertFalse(sync.clientReportsOffsets)

        // Invalidate local context -> stub client now resolves to empty context cleanly
        sync.noteContextInvalidated()
        let emptySync = sync.resolve(selection: NSRange(location: 0, length: 0), documentLength: 0) { _ in "" }
        XCTAssertEqual(emptySync?.left, "")
        XCTAssertEqual(emptySync?.right, "")

        // Real client reports consistent positive doc length -> marks clientReportsOffsets = true
        let realSync = sync.resolve(selection: NSRange(location: 3, length: 0), documentLength: 6) { r in
            r.location == 0 ? "你好啊" : "世界呢"
        }
        XCTAssertTrue(sync.clientReportsOffsets)
        XCTAssertEqual(realSync?.left, "你好啊")
        XCTAssertEqual(realSync?.right, "世界呢")

        // Real client moves back to caret 0 even after local emission -> clears left context cleanly
        sync.noteLocalEmission()
        let startSync = sync.resolve(selection: NSRange(location: 0, length: 0), documentLength: 6) { _ in "你好啊世界呢" }
        XCTAssertEqual(startSync?.left, "")
        XCTAssertEqual(startSync?.right, "你好啊世界呢")
    }

    // E2E-2005 / REG-101
    func testVoiceModelPackInstallVersionTierSwitchAdapterToggleAndCleanup() throws {
        let fm = FileManager.default
        let tmp = try makeTempDir("e2e-2005")
        defer { try? fm.removeItem(at: tmp) }
        let stdSrc = tmp.appendingPathComponent("std_src", isDirectory: true)
        let proSrc = tmp.appendingPathComponent("pro_src", isDirectory: true)
        let root = tmp.appendingPathComponent("voice-models", isDirectory: true)
        try fm.createDirectory(at: stdSrc, withIntermediateDirectories: true)
        try fm.createDirectory(at: proSrc, withIntermediateDirectories: true)

        let stdCfg = #"{"text":{"hidden_size":1024,"vocab_size":151936},"quantization":{"audio_bits":4,"embed_bits":8,"decoder_bits":4,"group_size":64}}"#
        let proCfg = #"{"text":{"hidden_size":2048,"vocab_size":151936},"quantization":{"audio_bits":8,"embed_bits":4,"decoder_bits":4,"group_size":64}}"#

        for (dir, cfg) in [(stdSrc, stdCfg), (proSrc, proCfg)] {
            for name in VoiceModelPack.requiredFiles {
                let data = name == "voice_config.json" ? Data(cfg.utf8) : Data("payload-\(name)".utf8)
                try data.write(to: dir.appendingPathComponent(name))
            }
        }

        let pack = VoiceModelPack(rootDirectory: root)
        try pack.installFromLocalDirectory(stdSrc)
        pack.writeInstalledVersion("0.29.0", tier: .standard)
        XCTAssertTrue(pack.isInstalled)
        XCTAssertEqual(pack.installedVersion, "0.29.0")
        XCTAssertEqual(pack.installedTier, .standard)
        XCTAssertEqual(pack.installedDecoderBits, 4)
        XCTAssertEqual(pack.installedQuantParity, "a4e8d4-g64")
        XCTAssertGreaterThan(pack.totalDiskUsageBytes, 0)

        // Personal adapter enable/disable/remove lifecycle
        try fm.createDirectory(at: pack.adaptersDirectory, withIntermediateDirectories: true)
        try Data(repeating: 0xAB, count: 64).write(to: pack.personalAdapterEnabledURL)
        XCTAssertEqual(pack.activeExternalAdapterCount, 1)
        XCTAssertTrue(pack.personalAdapterState.installed && pack.personalAdapterState.enabled)

        try pack.togglePersonalAdapter()
        XCTAssertEqual(pack.activeExternalAdapterCount, 0)
        XCTAssertTrue(pack.personalAdapterState.installed && !pack.personalAdapterState.enabled)

        try pack.togglePersonalAdapter()
        XCTAssertEqual(pack.activeExternalAdapterCount, 1)
        try pack.removePersonalAdapter()
        XCTAssertFalse(pack.personalAdapterState.installed)

        // Switch to Pro tier
        try pack.installFromLocalDirectory(proSrc)
        pack.writeInstalledVersion("0.30.0", tier: .pro)
        XCTAssertEqual(pack.installedTier, .pro)
        XCTAssertEqual(pack.installedQuantParity, "a8e4d4-g64")

        try pack.removeAll()
        XCTAssertFalse(pack.isInstalled)
        XCTAssertEqual(pack.totalDiskUsageBytes, 0)
    }

    // E2E-2006 / REG-102
    func testVoiceModelPackEditTaggerInstallVersionAndCleanupLifecycle() throws {
        let fm = FileManager.default
        let tmp = try makeTempDir("e2e-2006")
        defer { try? fm.removeItem(at: tmp) }
        let pack = VoiceModelPack(rootDirectory: tmp.appendingPathComponent("root", isDirectory: true))
        XCTAssertFalse(pack.isEditTaggerInstalled)
        XCTAssertNil(pack.editTaggerInstalledVersion)

        try fm.createDirectory(at: pack.editTaggerDirectory, withIntermediateDirectories: true)
        for name in VoiceModelPack.editTaggerRequiredFiles {
            try Data("et-\(name)".utf8).write(to: pack.editTaggerDirectory.appendingPathComponent(name))
        }
        XCTAssertTrue(pack.isEditTaggerInstalled)
        XCTAssertEqual(pack.editTaggerInstalledVersion, "0.25.0")

        pack.writeEditTaggerVersion("0.31.2")
        XCTAssertEqual(pack.editTaggerInstalledVersion, "0.31.2")

        try pack.removeAll()
        XCTAssertFalse(pack.isEditTaggerInstalled)
    }

    // E2E-2007 / REG-103
    func testInputSourceRegistrarMacOS15StagingDedupDiskRoundtripAndRestore() throws {
        let tmp = try makeTempDir("e2e-2007")
        defer { try? FileManager.default.removeItem(at: tmp) }

        let canonicalPlist: [String: Any] = [
            "AppleEnabledThirdPartyInputSources": [
                [
                    "Bundle ID": ChimeInputSourceRegistrar.bundleId,
                    "Input Mode": ChimeInputSourceRegistrar.canonicalModeId,
                    "InputSourceKind": "Input Mode",
                ]
            ]
        ]
        let legacyPlist: [String: Any] = [
            "AppleEnabledInputSources": [
                ["InputSourceKind": "Keyboard Layout", "KeyboardLayout Name": "ABC"],
                ["Bundle ID": "com.thirdparty.ime", "InputSourceKind": "Input Mode"],
                [
                    "Bundle ID": ChimeInputSourceRegistrar.bundleId,
                    "Input Mode": ChimeInputSourceRegistrar.canonicalModeId,
                    "InputSourceKind": "Input Mode",
                ],
            ]
        ]
        try PropertyListSerialization.data(fromPropertyList: canonicalPlist, format: .binary, options: 0)
            .write(to: tmp.appendingPathComponent("com.apple.inputsources.plist"))
        try PropertyListSerialization.data(fromPropertyList: legacyPlist, format: .binary, options: 0)
            .write(to: tmp.appendingPathComponent("com.apple.HIToolbox.plist"))

        // First dedup removes duplicate Chime entry on disk; second call is idempotent false
        XCTAssertTrue(ChimeInputSourceRegistrar.deduplicateLegacyHIToolboxLedgerIfCanonicalExists(preferencesDir: tmp))
        XCTAssertFalse(ChimeInputSourceRegistrar.deduplicateLegacyHIToolboxLedgerIfCanonicalExists(preferencesDir: tmp))

        let updatedData = try Data(contentsOf: tmp.appendingPathComponent("com.apple.HIToolbox.plist"))
        let updatedPlist = try XCTUnwrap(
            PropertyListSerialization.propertyList(from: updatedData, options: [], format: nil) as? [String: Any]
        )
        let remaining = try XCTUnwrap(updatedPlist["AppleEnabledInputSources"] as? [[String: Any]])
        XCTAssertEqual(remaining.count, 2)

        // Policy helper transitions
        XCTAssertTrue(ChimeInputSourceRegistrar.shouldRestoreActiveSource(
            requestedUntilEpoch: 200, now: 190, isModeEnabled: true, isAlreadySelected: false
        ))
        XCTAssertFalse(ChimeInputSourceRegistrar.shouldRestoreActiveSource(
            requestedUntilEpoch: 180, now: 190, isModeEnabled: true, isAlreadySelected: false
        ))
        XCTAssertFalse(ChimeInputSourceRegistrar.shouldReregisterOnDaemonLaunch(
            isAlreadyRegisteredAndEnabled: true, isHealthy: true
        ))
        XCTAssertTrue(ChimeInputSourceRegistrar.shouldReregisterOnDaemonLaunch(
            isAlreadyRegisteredAndEnabled: true, isHealthy: false
        ))
    }

    // E2E-2008 / REG-104
    func testBridgeMultiTurnComposeSelectCommitAndSessionResetLifecycle() throws {
        let dir = try makeTempDir("e2e-2008")
        defer { try? FileManager.default.removeItem(at: dir) }
        let eng = try XCTUnwrap(dir.path.withCString { chime_engine_new_with_dirs($0, nil) })
        defer { chime_engine_free(eng) }
        let sid = "com.apple.Notes".withCString { chime_session_create(eng, $0) }
        defer { chime_session_destroy(eng, sid) }

        var last: ChimeResponse?
        for b in "nihao".utf8 {
            let p = try XCTUnwrap(chime_process_key(eng, sid, b, 0, false, false, false))
            defer { chime_string_free(p) }
            last = try JSONDecoder().decode(ChimeResponse.self, from: Data(String(cString: p).utf8))
        }
        XCTAssertTrue(last?.candidates.contains(where: { $0.text == "你好" }) ?? false)

        let selPtr = try XCTUnwrap(chime_select_candidate(eng, sid, 0))
        defer { chime_string_free(selPtr) }
        let selResp = try JSONDecoder().decode(ChimeResponse.self, from: Data(String(cString: selPtr).utf8))
        XCTAssertFalse(selResp.committed_text.isEmpty)
        XCTAssertTrue(selResp.preedit_text.isEmpty)

        // Compose then reset clears session cleanly
        for b in "shijie".utf8 {
            if let p = chime_process_key(eng, sid, b, 0, false, false, false) { chime_string_free(p) }
        }
        chime_reset_session(eng, sid)
        XCTAssertEqual(chime_engine_valid_next_pinyin_keys(eng, sid), 0)

        // Compose then force commit composition
        for b in "zhongguo".utf8 {
            if let p = chime_process_key(eng, sid, b, 0, false, false, false) { chime_string_free(p) }
        }
        let commitPtr = try XCTUnwrap(chime_commit_composition(eng, sid))
        defer { chime_string_free(commitPtr) }
        XCTAssertFalse(String(cString: commitPtr).isEmpty)
    }

    // E2E-2009 / REG-105
    func testBridgeTwoConcurrentSessionsIsolatedCompositionAndModes() throws {
        let dir = try makeTempDir("e2e-2009")
        defer { try? FileManager.default.removeItem(at: dir) }
        let eng = try XCTUnwrap(dir.path.withCString { chime_engine_new_with_dirs($0, nil) })
        defer { chime_engine_free(eng) }

        let sid1 = "com.apple.Notes".withCString { chime_session_create(eng, $0) }
        let sid2 = "com.mitchellh.ghostty".withCString { chime_session_create(eng, $0) }
        defer {
            chime_session_destroy(eng, sid1)
            chime_session_destroy(eng, sid2)
        }
        XCTAssertNotEqual(sid1, sid2)

        for b in "ni".utf8 {
            if let p = chime_process_key(eng, sid1, b, 0, false, false, false) { chime_string_free(p) }
        }
        // Session 2 composes and commits independently while session 1 keeps its preedit intact
        for b in "shijie".utf8 {
            if let p = chime_process_key(eng, sid2, b, 0, false, false, false) { chime_string_free(p) }
        }
        let s2Commit = try XCTUnwrap(chime_select_candidate(eng, sid2, 0))
        defer { chime_string_free(s2Commit) }
        let s2Resp = try JSONDecoder().decode(ChimeResponse.self, from: Data(String(cString: s2Commit).utf8))
        XCTAssertFalse(s2Resp.committed_text.isEmpty)
        XCTAssertTrue(s2Resp.preedit_text.isEmpty)

        // Session 1 still completes Chinese composition unaffected by session 2's commit
        var r1: ChimeResponse?
        for b in "hao".utf8 {
            let p = try XCTUnwrap(chime_process_key(eng, sid1, b, 0, false, false, false))
            defer { chime_string_free(p) }
            r1 = try JSONDecoder().decode(ChimeResponse.self, from: Data(String(cString: p).utf8))
        }
        XCTAssertFalse(r1?.inline_english_mode ?? true)
        XCTAssertTrue(r1?.candidates.contains(where: { $0.text == "你好" }) ?? false)

        // Toggling English is intentionally engine-global across sessions
        let enPtr = try XCTUnwrap(chime_toggle_english(eng, sid2))
        defer { chime_string_free(enPtr) }
        let enResp = try JSONDecoder().decode(ChimeResponse.self, from: Data(String(cString: enPtr).utf8))
        XCTAssertTrue(enResp.inline_english_mode)
    }

    // E2E-2010 / REG-106
    func testBridgeCandidatesSliceEditPreeditAndDemoteGlobalLifecycle() throws {
        let dir = try makeTempDir("e2e-2010")
        defer { try? FileManager.default.removeItem(at: dir) }
        let eng = try XCTUnwrap(dir.path.withCString { chime_engine_new_with_dirs($0, nil) })
        defer { chime_engine_free(eng) }
        let sid = "com.apple.Notes".withCString { chime_session_create(eng, $0) }
        defer { chime_session_destroy(eng, sid) }

        for b in "shi".utf8 {
            if let p = chime_process_key(eng, sid, b, 0, false, false, false) { chime_string_free(p) }
        }

        struct SliceDTO: Decodable {
            let offset: Int
            let total_candidates: Int
            let candidates: [ChimeCandidate]
        }
        let slicePtr = try XCTUnwrap(chime_candidates_slice(eng, sid, 0, 5))
        defer { chime_string_free(slicePtr) }
        let sliceResp = try JSONDecoder().decode(SliceDTO.self, from: Data(String(cString: slicePtr).utf8))
        XCTAssertEqual(sliceResp.offset, 0)
        XCTAssertGreaterThan(sliceResp.total_candidates, 0)
        XCTAssertFalse(sliceResp.candidates.isEmpty)

        let demotePtr = try XCTUnwrap(chime_demote_candidate_global(eng, sid, 0))
        defer { chime_string_free(demotePtr) }
        let _ = try JSONDecoder().decode(ChimeResponse.self, from: Data(String(cString: demotePtr).utf8))

        let editPtr = try XCTUnwrap("shijie".withCString { chime_edit_preedit_raw(eng, sid, $0) })
        defer { chime_string_free(editPtr) }
        let editResp = try JSONDecoder().decode(ChimeResponse.self, from: Data(String(cString: editPtr).utf8))
        XCTAssertTrue(editResp.candidates.contains(where: { $0.text == "世界" }))
    }

    // E2E-2011 / REG-107
    func testBridgeSyncContextExLiveContextAndVoiceBiasPromptLifecycle() throws {
        let dir = try makeTempDir("e2e-2011")
        defer { try? FileManager.default.removeItem(at: dir) }
        let eng = try XCTUnwrap(dir.path.withCString { chime_engine_new_with_dirs($0, nil) })
        defer { chime_engine_free(eng) }
        let sid = "com.apple.Notes".withCString { chime_session_create(eng, $0) }
        defer { chime_session_destroy(eng, sid) }

        "今天学习".withCString { left in
            "技术框架".withCString { right in
                chime_sync_context_ex(eng, sid, left, right)
            }
        }
        let ingested = "Kubernetes Metal Qwen3 端侧推理".withCString {
            chime_ingest_live_context_text(eng, $0)
        }
        XCTAssertGreaterThan(ingested, 0)

        let promptPtr = try XCTUnwrap("当前上下文".withCString { chime_voice_bias_prompt(eng, sid, $0) })
        defer { chime_string_free(promptPtr) }
        XCTAssertFalse(String(cString: promptPtr).isEmpty)

        chime_clear_live_context(eng)
    }

    // E2E-2012 / REG-108
    func testBridgeUserSyncExportImportAndClearHabitsLifecycle() throws {
        let dirA = try makeTempDir("e2e-2012-a")
        let dirB = try makeTempDir("e2e-2012-b")
        defer {
            try? FileManager.default.removeItem(at: dirA)
            try? FileManager.default.removeItem(at: dirB)
        }

        let engA = try XCTUnwrap(dirA.path.withCString { chime_engine_new_with_dirs($0, nil) })
        defer { chime_engine_free(engA) }
        let sidA = "com.apple.Notes".withCString { chime_session_create(engA, $0) }
        defer { chime_session_destroy(engA, sidA) }
        for b in "nihao".utf8 {
            if let p = chime_process_key(engA, sidA, b, 0, false, false, false) { chime_string_free(p) }
        }
        if let p = chime_select_candidate(engA, sidA, 0) { chime_string_free(p) }

        let exportPtr = try XCTUnwrap(chime_export_user_sync_json(engA))
        defer { chime_string_free(exportPtr) }
        let syncJson = String(cString: exportPtr)
        XCTAssertFalse(syncJson.isEmpty)

        let engB = try XCTUnwrap(dirB.path.withCString { chime_engine_new_with_dirs($0, nil) })
        defer { chime_engine_free(engB) }
        let importPtr = try XCTUnwrap(syncJson.withCString { chime_import_user_sync_json(engB, $0) })
        defer { chime_string_free(importPtr) }
        XCTAssertFalse(String(cString: importPtr).isEmpty)

        chime_clear_user_habits(engB)
        XCTAssertTrue(chime_reload_user_habits(engB))
    }

    // E2E-2013 / REG-109
    func testBridgeConfusionToggleRollbackResetAndStatusJsonLifecycle() throws {
        let dir = try makeTempDir("e2e-2013")
        defer { try? FileManager.default.removeItem(at: dir) }
        let eng = try XCTUnwrap(dir.path.withCString { chime_engine_new_with_dirs($0, nil) })
        defer { chime_engine_free(eng) }

        XCTAssertTrue("受精体".withCString { s in
            "瘦金体".withCString { c in
                chime_engine_upsert_personal_confusion(eng, s, c, 2)
            }
        })
        XCTAssertTrue("受精体".withCString { chime_engine_set_personal_confusion_enabled(eng, $0, false) })
        XCTAssertTrue("受精体".withCString { chime_engine_set_personal_confusion_enabled(eng, $0, true) })

        let stPtr = try XCTUnwrap(chime_engine_evolution_status_json(eng, 5))
        defer { chime_string_free(stPtr) }
        let stDto = try JSONDecoder().decode(ChimeEvolutionStatusDTO.self, from: Data(String(cString: stPtr).utf8))
        XCTAssertEqual(stDto.confusions.count, 1)
        XCTAssertEqual(stDto.confusions.first?.canonical, "瘦金体")
        XCTAssertEqual(stDto.confusions.first?.enabled, true)

        _ = chime_engine_consolidate_entities(eng, true)
        _ = chime_engine_rollback_personalization(eng)
        chime_engine_reset_personalization(eng)

        let afterPtr = try XCTUnwrap(chime_engine_evolution_status_json(eng, 5))
        defer { chime_string_free(afterPtr) }
        let afterDto = try JSONDecoder().decode(ChimeEvolutionStatusDTO.self, from: Data(String(cString: afterPtr).utf8))
        XCTAssertTrue(afterDto.confusions.isEmpty)
    }

    // E2E-2014 / REG-110
    func testBridgeTogglePunctuationPanguGridAndRuntimeCountersLifecycle() throws {
        let dir = try makeTempDir("e2e-2014")
        defer { try? FileManager.default.removeItem(at: dir) }
        let eng = try XCTUnwrap(dir.path.withCString { chime_engine_new_with_dirs($0, nil) })
        defer { chime_engine_free(eng) }
        let sid = "com.apple.Notes".withCString { chime_session_create(eng, $0) }
        defer { chime_session_destroy(eng, sid) }

        let p1 = try XCTUnwrap(chime_toggle_punctuation(eng, sid))
        defer { chime_string_free(p1) }
        let r1 = try JSONDecoder().decode(ChimeResponse.self, from: Data(String(cString: p1).utf8))
        XCTAssertFalse(r1.chinese_punctuation)

        let p2 = try XCTUnwrap(chime_toggle_punctuation(eng, sid))
        defer { chime_string_free(p2) }
        let r2 = try JSONDecoder().decode(ChimeResponse.self, from: Data(String(cString: p2).utf8))
        XCTAssertTrue(r2.chinese_punctuation)

        let pg = try XCTUnwrap(chime_toggle_pangu_spacing(eng, sid))
        chime_string_free(pg)

        for b in "ni".utf8 {
            if let p = chime_process_key(eng, sid, b, 0, false, false, false) { chime_string_free(p) }
        }
        let gPtr = try XCTUnwrap(chime_toggle_grid(eng, sid))
        defer { chime_string_free(gPtr) }
        let gResp = try JSONDecoder().decode(ChimeResponse.self, from: Data(String(cString: gPtr).utf8))
        XCTAssertTrue(gResp.grid_expanded)

        let statusPtr = try XCTUnwrap(chime_get_status_json(eng))
        defer { chime_string_free(statusPtr) }
        let status = try JSONDecoder().decode(ChimeStatusDTO.self, from: Data(String(cString: statusPtr).utf8))
        XCTAssertGreaterThan(status.word_entries, 0)

        let countersPtr = try XCTUnwrap(chime_runtime_counters_json(eng))
        defer { chime_string_free(countersPtr) }
        let obj = try JSONSerialization.jsonObject(with: Data(String(cString: countersPtr).utf8)) as? [String: Any]
        XCTAssertNotNil(obj)
    }

    // E2E-2015 / REG-111
    func testBridgeVoiceRecordCommitCorrectionDebugAndPolishLifecycle() throws {
        let dir = try makeTempDir("e2e-2015")
        defer { try? FileManager.default.removeItem(at: dir) }
        let eng = try XCTUnwrap(dir.path.withCString { chime_engine_new_with_dirs($0, nil) })
        defer { chime_engine_free(eng) }
        let sid = "com.apple.Notes".withCString { chime_session_create(eng, $0) }
        defer { chime_session_destroy(eng, sid) }

        "今天测试离线语音功能。".withCString { chime_voice_record_commit(eng, sid, $0) }
        "受精体".withCString { oldS in
            "瘦金体".withCString { newS in
                chime_voice_record_correction(eng, sid, oldS, newS)
            }
        }
        #"{"stop_reason":"test","audio_ms":1200,"pass1_ms":45,"pass2_ms":20,"final_text":"测试"}"#.withCString {
            chime_voice_record_debug_event(eng, sid, $0)
        }

        let polPtr = try XCTUnwrap("嗯，我们用Rust写输入法。".withCString {
            chime_voice_polish_transcript(eng, sid, $0, false)
        })
        defer { chime_string_free(polPtr) }
        let pol = String(cString: polPtr)
        XCTAssertTrue(pol.contains("Rust"))
    }

    // E2E-2016 / REG-112
    @MainActor
    func testPanelBackdropVibrancyUpdateTintAndContentHostLifecycle() {
        let backdrop = PanelBackdrop(appearance: .default)
        let host1 = NSView(frame: NSRect(x: 0, y: 0, width: 200, height: 36))
        backdrop.install(contentHost: host1)
        XCTAssertEqual(backdrop.contentInsets.top, 7)
        XCTAssertEqual(backdrop.contentInsets.left, 10)

        let winSize = backdrop.windowSize(forContentSize: NSSize(width: 240.3, height: 40.2))
        XCTAssertGreaterThanOrEqual(winSize.width, 241)
        XCTAssertGreaterThanOrEqual(winSize.height, 41)

        backdrop.applyChromeColors(tint: CandidateThemePalette.celadon.panelTint, border: CandidateThemePalette.celadon.borderColor)
        var updated = PanelAppearance.default
        updated.panelRadius = 14
        updated.paddingV = 9
        updated.paddingH = 14
        backdrop.update(updated)
        XCTAssertEqual(backdrop.contentInsets.top, 9)
        XCTAssertEqual(backdrop.contentInsets.left, 14)

        let host2 = NSView(frame: NSRect(x: 0, y: 0, width: 220, height: 42))
        backdrop.install(contentHost: host2)
        XCTAssertNil(host1.superview)
        XCTAssertNotNil(host2.superview)
    }

    // =========================================================================
    // Axis G: Differential, Algebraic & Metamorphic Oracle Verification
    // (E2E-2017 / REG-113 .. E2E-2032 / REG-128)
    // =========================================================================

    // E2E-2017 / REG-113
    func testMinimalSuffixEditRoundtripReconstructionOracle32Cases() {
        let pairs: [(String, String)] = [
            ("", ""),
            ("", "hello"),
            ("hello", ""),
            ("hello", "hello"),
            ("hello", "hello world"),
            ("hello world", "hello"),
            ("abc", "abd"),
            ("abc", "xyz"),
            ("a", "b"),
            ("你好", "你好世界"),
            ("你好世界", "你好"),
            ("你好世界", "你好中国"),
            ("今天天气不错。", "今天天气不错，我们去散步吧。"),
            ("今天天气不错，我们去散步。", "今天天气不错，我们去跑步吧。"),
            ("Rust和Swift", "Rust 和 Swift 协作"),
            ("prefix_123", "prefix_456"),
            ("😀", "😁"),
            ("前缀😀后缀", "前缀😁后缀"),
            ("😀😁😂", "😀😁🤣"),
            ("👨‍👩‍👧‍👦", "👨‍👩‍👧‍👦🎉"),
            ("你好👨‍👩‍👧‍👦世界", "你好👨‍👩‍👧‍👦中国"),
            ("line1\nline2", "line1\nline3"),
            ("   ", "  "),
            ("1234567890", "1234567899"),
            ("A", "AA"),
            ("AA", "A"),
            ("测试受精体", "测试瘦金体"),
            ("We use CUDA.", "We use Metal."),
            ("第一句。第二句。", "第一句。修改后的第二句。"),
            ("𠀀𠀁", "𠀀𠀂"),
            ("𠀀", "a"),
            ("a", "𠀀"),
        ]
        XCTAssertEqual(pairs.count, 32)
        for (old, new) in pairs {
            let (drop, insert) = ChimeVoiceController.minimalSuffixEdit(from: old, to: new)
            let reconstructed = applyMinimalSuffixEdit(to: old, dropUtf16: drop, insertSuffix: insert)
            XCTAssertEqual(
                reconstructed,
                new,
                "roundtrip failed for old=\(old.debugDescription) new=\(new.debugDescription) (drop=\(drop), insert=\(insert.debugDescription))"
            )
            XCTAssertGreaterThanOrEqual(drop, 0)
            XCTAssertLessThanOrEqual(drop, old.utf16.count)
        }
    }

    // E2E-2018 / REG-114
    func testMinimalSuffixEditMinimalityAndIdentityInvariants() {
        for s in ["", "ascii", "中文测试句子。", "mixed Rust 🦀 测试"] {
            let id = ChimeVoiceController.minimalSuffixEdit(from: s, to: s)
            XCTAssertEqual(id.dropUtf16, 0)
            XCTAssertEqual(id.insertSuffix, "")

            let tail = "追加内容！"
            let app = ChimeVoiceController.minimalSuffixEdit(from: s, to: s + tail)
            XCTAssertEqual(app.dropUtf16, 0)
            XCTAssertEqual(app.insertSuffix, tail)
        }
    }

    // E2E-2019 / REG-115
    func testVoiceResamplerSampleCountRatioOracleAcrossNineRates() {
        let rates: [Double] = [8_000, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000, 96_000, 192_000]
        for rate in rates {
            // 50ms of audio at each sample rate
            let n = Int(rate * 0.05)
            let samples = (0..<n).map { Float(sin(Double($0) * 0.05)) }
            let out = VoiceAudioResampler.resampleMono(samples, sourceRate: rate, targetRate: 16_000)
            let expected = abs(rate - 16_000) < 1.0
                ? n
                : Int((Double(n) / (rate / 16_000.0)).rounded(.down))
            XCTAssertEqual(out.count, expected, "count mismatch at rate=\(rate)")
            XCTAssertTrue(out.allSatisfy(\.isFinite))
        }
    }

    // E2E-2020 / REG-116
    func testVoiceResamplerLinearScalingAndSuperpositionHomogeneity() {
        let n = 480
        let x = (0..<n).map { Float(sin(Double($0) * 0.07)) }
        let y = (0..<n).map { Float(cos(Double($0) * 0.11)) * 0.5 }
        let sum = zip(x, y).map(+)

        // Test both decimation (48k -> 16k, boxcar) and interpolation (8k -> 16k, linear)
        for srcRate: Double in [48_000, 8_000] {
            let rx = VoiceAudioResampler.resampleMono(x, sourceRate: srcRate, targetRate: 16_000)
            let ry = VoiceAudioResampler.resampleMono(y, sourceRate: srcRate, targetRate: 16_000)
            let rsum = VoiceAudioResampler.resampleMono(sum, sourceRate: srcRate, targetRate: 16_000)
            XCTAssertEqual(rx.count, rsum.count)
            for i in 0..<rsum.count {
                XCTAssertEqual(rsum[i], rx[i] + ry[i], accuracy: 1e-4)
            }

            for k: Float in [0.25, 2.5, -3.0] {
                let scaled = x.map { $0 * k }
                let rscaled = VoiceAudioResampler.resampleMono(scaled, sourceRate: srcRate, targetRate: 16_000)
                for i in 0..<rx.count {
                    XCTAssertEqual(rscaled[i], rx[i] * k, accuracy: 1e-4)
                }
            }
        }
    }

    // E2E-2021 / REG-117
    func testVoiceResamplerDCPreservationAcrossAllRates() {
        let dcValue: Float = -0.37
        for rate: Double in [8_000, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000, 96_000, 192_000] {
            let n = Int(rate * 0.02)
            let input = [Float](repeating: dcValue, count: n)
            let out = VoiceAudioResampler.resampleMono(input, sourceRate: rate, targetRate: 16_000)
            XCTAssertFalse(out.isEmpty)
            for sample in out {
                XCTAssertEqual(sample, dcValue, accuracy: 1e-4, "DC drift at rate=\(rate)")
            }
        }
    }

    // E2E-2022 / REG-118
    func testCandidateAppearanceConcentricOrderingAndFormulaOracle() {
        for fontSize: CGFloat in [12, 15, 18, 28, 48] {
            let h = CandidateAppearance.cellHeight(fontSize: fontSize)
            for padV: CGFloat in [0, 3, 7, 14] {
                for r: CGFloat in [0, 4, 11, 22, 60] {
                    let st = CandidateAppearance.cornerStyle(
                        panelRadius: r,
                        paddingV: padV,
                        cellHeight: h,
                        continuous: true
                    )
                    XCTAssertGreaterThanOrEqual(st.panelRadius, st.cellRadius)
                    XCTAssertGreaterThanOrEqual(st.cellRadius, st.badgeRadius)
                    XCTAssertGreaterThanOrEqual(st.badgeRadius, 0)
                    XCTAssertLessThanOrEqual(st.panelRadius, floor((h + padV * 2) / 2))
                    XCTAssertLessThanOrEqual(st.cellRadius, floor(h / 2))
                    XCTAssertLessThanOrEqual(st.badgeRadius, floor(CandidateAppearance.badgeHeight / 2))
                }
            }
        }
    }

    // E2E-2023 / REG-119
    func testCandidateAppearanceCornerStyleApplyLayerContract() {
        let continuousStyle = CornerStyle(panelRadius: 12, cellRadius: 7, badgeRadius: 5, continuous: true)
        let circularStyle = CornerStyle(panelRadius: 12, cellRadius: 7, badgeRadius: 5, continuous: false)
        let layer = CALayer()

        continuousStyle.applyCell(to: layer)
        XCTAssertEqual(layer.cornerRadius, 7)
        XCTAssertEqual(layer.cornerCurve, .continuous)

        circularStyle.applyBadge(to: layer)
        XCTAssertEqual(layer.cornerRadius, 5)
        XCTAssertEqual(layer.cornerCurve, .circular)

        // Nil layer must be a safe no-op
        continuousStyle.applyCell(to: nil)
        circularStyle.applyBadge(to: nil)
    }

    // E2E-2024 / REG-120
    func testMenuIconRendererCustomGlyphIdempotencyAndMaxLengthOracle() {
        let inputs = [
            "", " ", "\t\n", "A", "EN", "ENGLISH", "中", "中文", "中文字",
            "  A B C  ", "\u{202E}EN", "英\u{200B}文", "1234", "a\u{FEFF}b",
        ]
        for raw in inputs {
            let once = ChimeMenuIconRenderer.resolvedCustomGlyph(raw)
            let twice = ChimeMenuIconRenderer.resolvedCustomGlyph(once)
            XCTAssertEqual(once, twice, "not idempotent for \(raw.debugDescription)")
            XCTAssertFalse(once.isEmpty)
            XCTAssertLessThanOrEqual(once.count, 2)
        }
    }

    // E2E-2025 / REG-121
    func testSurroundingRangeDocumentBoundAndStaleLengthContractOracle() {
        // Consistent document lengths: strict bounds invariant
        for docLen in [0, 1, 10, 50, 200] {
            for loc in [0, min(5, docLen), docLen] {
                for selLen in [0, 3] {
                    let r = ChimeSurroundingRange.compute(
                        selection: NSRange(location: loc, length: selLen),
                        documentLength: docLen,
                        leftLimit: 32,
                        rightLimit: 12
                    )
                    XCTAssertNotNil(r)
                    if loc == 0 {
                        XCTAssertNil(r?.leftRange)
                        XCTAssertEqual(r?.clearLeftContext, true)
                    } else if let lr = r?.leftRange {
                        XCTAssertEqual(NSMaxRange(lr), loc)
                        XCTAssertLessThanOrEqual(lr.length, 32)
                    }
                    if let rr = r?.rightRange {
                        XCTAssertEqual(rr.location, min(loc + selLen, docLen))
                        XCTAssertLessThanOrEqual(NSMaxRange(rr), docLen)
                        XCTAssertLessThanOrEqual(rr.length, 12)
                    }
                }
            }
        }

        // #123 stale documentLength (< selection.location): treat length as unknown, bounded left, nil right
        let stale = ChimeSurroundingRange.compute(
            selection: NSRange(location: 120, length: 0),
            documentLength: 0,
            leftLimit: 64,
            rightLimit: 16
        )
        XCTAssertEqual(stale?.leftRange, NSRange(location: 56, length: 64))
        XCTAssertNil(stale?.rightRange)
        XCTAssertEqual(stale?.clearLeftContext, false)
    }

    // E2E-2026 / REG-122
    func testBridgeDTOsChimeConfigAndFuzzyCodableRoundtripInvariance() throws {
        var cfg = ChimeConfigDTO.default
        cfg.scheme = "xiaohe"
        cfg.fuzzy = ChimeFuzzyDTO(
            z_zh: true, c_ch: true, s_sh: true, n_l: true, f_h: false, r_l: true,
            an_ang: true, en_eng: false, in_ing: true, ian_iang: true, uan_uang: false,
            ue_ve: false, fuzzy_penalty: 0.33
        )
        cfg.pangu_spacing = false
        cfg.chinese_punctuation = false
        cfg.english_toggle_key = "left_control"
        cfg.reset_to_chinese_on_activate = true
        cfg.candidate_font_size = 22
        cfg.candidate_theme = "celadon"
        cfg.candidate_material = "glass"
        cfg.candidate_panel_radius = 16.5
        cfg.network_proxy = "socks5://127.0.0.1:1080"
        cfg.voice = ChimeVoiceConfigDTO(
            enabled: true,
            hotkey: "fn",
            trigger_mode: "hybrid",
            live_preview: false,
            context_biasing: false,
            max_record_secs: 300,
            output_style: "raw",
            custom_fillers: "那个,就是",
            debug_mode: true,
            allow_clipboard_fallback: true,
            auto_unload_idle: true,
            idle_unload_minutes: 10
        )

        let data = try JSONEncoder().encode(cfg)
        let decoded = try JSONDecoder().decode(ChimeConfigDTO.self, from: data)
        XCTAssertEqual(decoded, cfg)
    }

    // E2E-2027 / REG-123
    func testBridgeDTOsEvolutionReportAndConfusionCodableRoundtrip() throws {
        let conf = ChimePersonalConfusionDTO(
            slip_norm: "受精体",
            slip_raw: "受精体",
            canonical: "瘦金体",
            context_tags: "notes",
            confirm_count: 3,
            confidence: 0.95,
            source: "manual",
            last_seen_secs: 1_750_000_000,
            enabled: true
        )
        let rep = ChimeDailyEvolutionReportDTO(
            day_key: "2026-12-26",
            created_secs: 1_750_000_123,
            mined_edits: 12,
            new_entities: 3,
            confusion_added: 1,
            confusion_confirmed: 2,
            llm_reviewed: true,
            llm_discovered_phrases: ["瘦金体"],
            reranker_trained: true,
            reranker_pairs: 24,
            lora_trained: false,
            lora_steps: 0,
            lora_loss_before: 1.5,
            lora_loss_after: 1.5,
            canary_passed: true,
            canary_score: "60/60",
            personal_gain: 0.04,
            promoted: true,
            rejection_reason: nil,
            highlights: ["promoted"]
        )
        let status = ChimeEvolutionStatusDTO(reports: [rep], confusions: [conf])
        let data = try JSONEncoder().encode(status)
        let decoded = try JSONDecoder().decode(ChimeEvolutionStatusDTO.self, from: data)
        XCTAssertEqual(decoded, status)
        XCTAssertEqual(decoded.confusions.first?.id, "受精体")
        XCTAssertEqual(decoded.reports.first?.id, 1_750_000_123)
    }

    // E2E-2028 / REG-124
    func testVoiceChunkTextForIMKLosslessConcatenationAndBoundOracle() {
        let cases = [
            "",
            "短句",
            String(repeating: "a", count: 120),
            String(repeating: "b", count: 121),
            String(repeating: "没有标点的长连续文本内容", count: 25),
            String(repeating: "Hello world, this is a test sentence! ", count: 12),
            String(repeating: "第一段。\n第二段？第三段！", count: 15),
            String(repeating: "🦀🔥🚀中文", count: 40),
        ]
        for text in cases {
            for limit in [16, 60, 120] {
                let chunks = ChimeVoiceController.chunkTextForIMK(text, maxChars: limit)
                if text.isEmpty {
                    XCTAssertTrue(chunks.isEmpty)
                } else {
                    XCTAssertEqual(chunks.joined(), text)
                    XCTAssertTrue(chunks.allSatisfy { !$0.isEmpty && $0.count <= limit })
                }
            }
        }
    }

    // E2E-2029 / REG-125
    func testDiagnosticsFeedbackURLContainsSummaryAndValidEncoding() throws {
        let summary = "Chime: v0.29.4\nActive App: com.apple.Notes\nIMK Guards Caught: 0"
        let url = try XCTUnwrap(ChimeDiagnostics.buildFeedbackURL(diagnosticSummary: summary))
        XCTAssertEqual(url.scheme, "https")
        XCTAssertEqual(url.host, "github.com")
        let comps = try XCTUnwrap(URLComponents(url: url, resolvingAgainstBaseURL: false))
        let title = comps.queryItems?.first(where: { $0.name == "title" })?.value
        let body = comps.queryItems?.first(where: { $0.name == "body" })?.value
        XCTAssertTrue(title?.hasPrefix("[反馈]") ?? false)
        XCTAssertTrue(body?.contains(summary) ?? false)
    }

    // E2E-2030 / REG-126
    func testVoiceModelPackFormatByteCountMonotonicAndUnitsOracle() throws {
        XCTAssertEqual(VoiceModelPack.formatByteCount(0), "0 MB")
        XCTAssertTrue(VoiceModelPack.formatByteCount(500_000_000).hasSuffix("MB"))
        XCTAssertTrue(VoiceModelPack.formatByteCount(1_250_000_000).hasSuffix("GB"))

        let tmp = try makeTempDir("e2e-2030")
        defer { try? FileManager.default.removeItem(at: tmp) }
        try Data(repeating: 1, count: 1024).write(to: tmp.appendingPathComponent("a.bin"))
        try Data(repeating: 2, count: 2048).write(to: tmp.appendingPathComponent("b.bin"))
        XCTAssertEqual(VoiceModelPack.directorySizeBytes(tmp), 3072)
    }

    // E2E-2031 / REG-127
    func testVoiceModelPackSha256HexKnownVectorAndDeterminism() throws {
        let tmp = try makeTempDir("e2e-2031")
        defer { try? FileManager.default.removeItem(at: tmp) }

        let emptyURL = tmp.appendingPathComponent("empty.bin")
        try Data().write(to: emptyURL)
        XCTAssertEqual(
            try VoiceModelPack.sha256Hex(of: emptyURL),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        )

        let abcURL = tmp.appendingPathComponent("abc.bin")
        try Data("abc".utf8).write(to: abcURL)
        let h1 = try VoiceModelPack.sha256Hex(of: abcURL)
        let h2 = try VoiceModelPack.sha256Hex(of: abcURL)
        XCTAssertEqual(h1, h2)
        XCTAssertEqual(h1, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
    }

    // E2E-2032 / REG-128
    func testBridgeConfigJsonRoundtripPreservesAllModifiedFields() throws {
        let dir = try makeTempDir("e2e-2032")
        defer { try? FileManager.default.removeItem(at: dir) }
        let eng = try XCTUnwrap(dir.path.withCString { chime_engine_new_with_dirs($0, nil) })
        defer { chime_engine_free(eng) }

        let get1 = try XCTUnwrap(chime_get_config_json(eng))
        var cfg = try JSONDecoder().decode(ChimeConfigDTO.self, from: Data(String(cString: get1).utf8))
        chime_string_free(get1)

        cfg.scheme = "ziranma"
        cfg.page_size = 7
        cfg.candidate_font_size = 20
        cfg.fuzzy.z_zh = true
        cfg.voice.trigger_mode = "hybrid"

        let encoded = try XCTUnwrap(String(data: JSONEncoder().encode(cfg), encoding: .utf8))
        XCTAssertTrue(encoded.withCString { chime_set_config_json(eng, $0) })

        let get2 = try XCTUnwrap(chime_get_config_json(eng))
        defer { chime_string_free(get2) }
        let reloaded = try JSONDecoder().decode(ChimeConfigDTO.self, from: Data(String(cString: get2).utf8))
        XCTAssertEqual(reloaded.scheme, "ziranma")
        XCTAssertEqual(reloaded.page_size, 7)
        XCTAssertEqual(reloaded.candidate_font_size, 20)
        XCTAssertEqual(reloaded.fuzzy.z_zh, true)
        XCTAssertEqual(reloaded.voice.trigger_mode, "hybrid")
    }

    // =========================================================================
    // Axis H: Fault Injection, Corrupt Inputs, Hostile Boundaries & Concurrency
    // (E2E-2033 / REG-129 .. E2E-2048 / REG-144)
    // =========================================================================

    // E2E-2033 / REG-129
    func testVoiceResamplerHostileRatesAndNonFiniteSamplesSafe() {
        let badRates: [Double] = [-48_000, -1, 0, .nan, .infinity, -.infinity]
        for r in badRates {
            XCTAssertTrue(VoiceAudioResampler.resampleMono([0.1, 0.2, 0.3], sourceRate: r, targetRate: 16_000).isEmpty)
            XCTAssertTrue(VoiceAudioResampler.resampleMono([0.1, 0.2, 0.3], sourceRate: 48_000, targetRate: r).isEmpty)
        }
        // Single sample decimated by 3 -> 0 output samples cleanly
        XCTAssertTrue(VoiceAudioResampler.resampleMono([0.5], sourceRate: 48_000, targetRate: 16_000).isEmpty)
        // Non-finite input samples do not crash
        let hostileSamples: [Float] = [.nan, .infinity, -.infinity, 0.0, 1.0, -1.0]
        let out = VoiceAudioResampler.resampleMono(hostileSamples, sourceRate: 48_000, targetRate: 16_000)
        XCTAssertEqual(out.count, 2)
    }

    // E2E-2034 / REG-130
    func testCandidateAppearanceNonFiniteAndExtremeRadiiAndFontSizes() {
        let vals: [CGFloat] = [.nan, .infinity, -.infinity, -1e9, -1, 0, 1e9]
        for r in vals {
            for pad in vals {
                for h in vals {
                    let st = CandidateAppearance.cornerStyle(
                        panelRadius: r,
                        paddingV: pad,
                        cellHeight: h,
                        continuous: true
                    )
                    XCTAssertTrue(st.panelRadius.isFinite, "non-finite panelRadius for r=\(r), pad=\(pad), h=\(h)")
                    XCTAssertTrue(st.cellRadius.isFinite, "non-finite cellRadius for r=\(r), pad=\(pad), h=\(h)")
                    XCTAssertTrue(st.badgeRadius.isFinite, "non-finite badgeRadius for r=\(r), pad=\(pad), h=\(h)")
                    XCTAssertGreaterThanOrEqual(st.panelRadius, 0)
                    XCTAssertGreaterThanOrEqual(st.cellRadius, 0)
                    XCTAssertGreaterThanOrEqual(st.badgeRadius, 0)
                }
            }
        }
    }

    // E2E-2035 / REG-131
    func testNetworkProxyMalformedBadSchemeBadPortAndWhitespaceURLs() {
        let hostile = [
            "",
            "   \n\t  ",
            "ftp://127.0.0.1:21",
            "file:///etc/passwd",
            "javascript:alert(1)",
            "socks4://127.0.0.1:1080",
            "http://:8080",
            "http://127.0.0.1",
            "http://127.0.0.1:0",
            "http://127.0.0.1:65536",
            "http://127.0.0.1:-1",
            "http://bad host:8080",
            "://",
            "http://",
            "not a url at all",
        ]
        for raw in hostile {
            XCTAssertNil(ChimeNetworkProxy.proxyDictionary(from: raw), "must reject hostile proxy: \(raw)")
            let cfg = URLSessionConfiguration.ephemeral
            ChimeNetworkProxy.apply(to: cfg, overrideRaw: raw)
            XCTAssertNil(cfg.connectionProxyDictionary)
        }
    }

    // E2E-2036 / REG-132
    func testVoiceModelPackCorruptJsonZeroByteFilesAndMissingDirs() throws {
        let fm = FileManager.default
        let tmp = try makeTempDir("e2e-2036")
        defer { try? fm.removeItem(at: tmp) }

        // Missing directory
        let missing = tmp.appendingPathComponent("does-not-exist", isDirectory: true)
        XCTAssertFalse(VoiceModelPack.isValidPackDirectory(missing))
        XCTAssertEqual(VoiceModelPack.directorySizeBytes(missing), 0)

        // Zero-byte required file rejected
        let zeroDir = tmp.appendingPathComponent("zero", isDirectory: true)
        try fm.createDirectory(at: zeroDir, withIntermediateDirectories: true)
        for name in VoiceModelPack.requiredFiles {
            let data = name == "model.safetensors" ? Data() : Data("ok".utf8)
            try data.write(to: zeroDir.appendingPathComponent(name))
        }
        XCTAssertFalse(VoiceModelPack.isValidPackDirectory(zeroDir))

        // Corrupt JSON inside valid-sized pack directory falls back cleanly
        let root = tmp.appendingPathComponent("corrupt-root", isDirectory: true)
        let pack = VoiceModelPack(rootDirectory: root)
        try fm.createDirectory(at: pack.packDirectory, withIntermediateDirectories: true)
        for name in VoiceModelPack.requiredFiles {
            try Data("{corrupt json!!!".utf8).write(to: pack.packDirectory.appendingPathComponent(name))
        }
        try Data("{corrupt version".utf8).write(to: pack.packDirectory.appendingPathComponent("version.json"))
        XCTAssertTrue(pack.isInstalled)
        XCTAssertEqual(pack.installedVersion, "0.19.0")
        XCTAssertEqual(pack.installedTier, .standard)
        XCTAssertNil(pack.installedDecoderBits)
        XCTAssertNil(pack.installedQuantParity)
    }

    // E2E-2037 / REG-133
    func testMenuIconRendererHostileBidiControlZeroWidthAndZwjTorture() {
        let hostile = [
            "\u{202A}\u{202B}\u{202C}\u{202D}\u{202E}",
            "\u{2060}\u{2066}\u{2067}\u{2068}\u{2069}\u{FEFF}",
            "\u{200B}\u{200C}\u{200D}\u{200E}\u{200F}",
            "\0\u{0001}\u{0007}\u{001F}\u{007F}",
            "\r\n\t   ",
            "👨‍👩‍👧‍👦🔥",
            String(repeating: "A", count: 1000),
            "\u{202E}A\0B\u{FEFF}C",
        ]
        for raw in hostile {
            let g = ChimeMenuIconRenderer.resolvedCustomGlyph(raw)
            XCTAssertFalse(g.isEmpty)
            XCTAssertLessThanOrEqual(g.count, 2)
            for scalar in g.unicodeScalars {
                XCTAssertFalse(CharacterSet.controlCharacters.contains(scalar))
                XCTAssertFalse((0x202A...0x202E).contains(scalar.value))
                XCTAssertFalse((0x2060...0x2069).contains(scalar.value))
                XCTAssertNotEqual(scalar.value, 0xFEFF)
            }
            let img = ChimeMenuIconRenderer.makeBadgeImage(glyph: g)
            XCTAssertTrue(img.isTemplate)
            XCTAssertEqual(img.size, NSSize(width: 16, height: 16))
        }
    }

    // E2E-2038 / REG-134
    func testSurroundingRangeHostileOverflowNegativeAndNSNotFoundBounds() {
        XCTAssertNil(ChimeSurroundingRange.compute(selection: NSRange(location: NSNotFound, length: 0), documentLength: 100))
        XCTAssertNil(ChimeSurroundingRange.compute(selection: NSRange(location: NSNotFound, length: NSNotFound), documentLength: nil))

        // Overflowing selection.location + selection.length guarded by saturatingAdd
        let huge = ChimeSurroundingRange.compute(
            selection: NSRange(location: Int.max - 2, length: Int.max),
            documentLength: Int.max
        )
        XCTAssertNotNil(huge)
        XCTAssertNil(huge?.rightRange)
        XCTAssertEqual(huge?.leftRange?.length, 96)

        // Negative documentLength treated as unknown; negative limits yield nil ranges without crashing
        let neg = ChimeSurroundingRange.compute(
            selection: NSRange(location: 10, length: NSNotFound),
            documentLength: -5,
            leftLimit: -10,
            rightLimit: -10
        )
        XCTAssertNotNil(neg)
        XCTAssertNil(neg?.leftRange)
        XCTAssertNil(neg?.rightRange)
    }

    // E2E-2039 / REG-135
    func testModifierToggle200EventAlternatingChordFuzzTorture() {
        var mod = ChimeModifierToggleState()
        let lShift = NSEvent.ModifierFlags(rawValue: NSEvent.ModifierFlags.shift.rawValue | 0x02)
        let rShift = NSEvent.ModifierFlags(rawValue: NSEvent.ModifierFlags.shift.rawValue | 0x04)
        var toggles = 0
        var expectedToggles = 0

        for step in 0..<200 {
            let t = Double(step + 1) * 1.0
            switch step % 5 {
            case 0:
                // Clean left Shift tap -> MUST toggle
                XCTAssertFalse(mod.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x38, flags: lShift, now: t))
                if mod.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x38, flags: [], now: t + 0.08) {
                    toggles += 1
                }
                expectedToggles += 1
            case 1:
                // Cmd+Shift chord -> MUST NOT toggle
                XCTAssertFalse(mod.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x38, flags: lShift, now: t))
                XCTAssertFalse(mod.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x37, flags: lShift.union(.command), now: t + 0.06))
                XCTAssertFalse(mod.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x38, flags: [], now: t + 0.12))
            case 2:
                // Shift + typing activity -> MUST NOT toggle
                XCTAssertFalse(mod.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x3C, flags: rShift, now: t))
                mod.noteNonModifierActivity()
                XCTAssertFalse(mod.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x3C, flags: [], now: t + 0.08))
            case 3:
                // Long hold (0.6s) -> MUST NOT toggle
                XCTAssertFalse(mod.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x3C, flags: rShift, now: t))
                XCTAssertFalse(mod.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x3C, flags: [], now: t + 0.60))
            default:
                // Clean right Shift tap -> MUST toggle
                XCTAssertFalse(mod.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x3C, flags: rShift, now: t))
                if mod.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x3C, flags: [], now: t + 0.09) {
                    toggles += 1
                }
                expectedToggles += 1
            }
        }
        XCTAssertEqual(toggles, expectedToggles)
    }

    // E2E-2040 / REG-136
    func testCapsLock200EventFuzzWithBouncesDuplicatesChordsAndShiftCaps() {
        var caps = ChimeCapsLockToggleState()
        var toggles = 0
        for step in 0..<200 {
            let t = Double(step + 1) * 1.0
            switch step % 5 {
            case 0:
                let a = caps.processFlagsChanged(keyCode: 0x39, flags: [.capsLock], eventTimestamp: t, now: t, hardwareLockState: true)
                if a == .toggleLanguageAndClearHardwareLock { toggles += 1 }
                // Duplicate timestamp delivery suppressed
                XCTAssertEqual(
                    caps.processFlagsChanged(keyCode: 0x39, flags: [.capsLock], eventTimestamp: t + 0.001, now: t + 0.001, hardwareLockState: true),
                    .none
                )
            case 1:
                // Cooldown bounce (0.05s later) suppressed if previous toggled
                XCTAssertEqual(
                    caps.processFlagsChanged(keyCode: 0x39, flags: [.capsLock], eventTimestamp: t, now: t, hardwareLockState: false),
                    .none
                )
            case 2:
                // Cmd+Caps chord ignored
                XCTAssertEqual(
                    caps.processFlagsChanged(keyCode: 0x39, flags: [.capsLock, .command], eventTimestamp: t, now: t, hardwareLockState: true),
                    .none
                )
            case 3:
                // Shift+Caps engages real Caps Lock
                XCTAssertEqual(
                    caps.processFlagsChanged(keyCode: 0x39, flags: [.capsLock, .shift], eventTimestamp: t, now: t, hardwareLockState: true),
                    .engagedRealCapsLockDirectly
                )
                XCTAssertTrue(caps.isRealCapsLockLatched)
            default:
                // Bare release disengages real Caps Lock
                XCTAssertEqual(
                    caps.processFlagsChanged(keyCode: 0x39, flags: [], eventTimestamp: t, now: t, hardwareLockState: false),
                    .disengagedRealCapsLock
                )
                XCTAssertFalse(caps.isRealCapsLockLatched)
            }
        }
        XCTAssertEqual(toggles, 40)
    }

    // E2E-2041 / REG-137
    func testVoiceTriggerPolicy200StepFuzzAcrossAllModesAndPhases() {
        let modes: [VoiceTriggerMode] = [.hold, .hybrid, .toggle]
        let phases: [VoiceTriggerPolicy.PhaseKind] = [.idle, .arming, .recording, .finishing]

        for i in 0..<200 {
            let mode = modes[i % modes.count]
            let phase = phases[(i / 3) % phases.count]
            let down = (i % 2) == 0
            let otherHeld = (i % 7) == 0
            let disarmed = (i % 11) == 0
            let handsFree = (i % 5) == 0
            let activity = (i % 13) == 0
            let dur: Double? = (i % 4 == 0) ? 0.15 : 0.85

            let d = VoiceTriggerPolicy.evaluateFlagsChange(
                mode: mode,
                phase: phase,
                down: down,
                otherHeld: otherHeld,
                holdDisarmed: disarmed,
                activeHandsFree: handsFree,
                pressDurationSecs: dur,
                hadActivityDuringPress: activity
            )
            if otherHeld {
                XCTAssertNotEqual(d, .beginArming)
                XCTAssertNotEqual(d, .finishHandsFree)
                XCTAssertNotEqual(d, .queueReArm)
            }
            if disarmed {
                XCTAssertNotEqual(d, .beginArming)
                XCTAssertNotEqual(d, .finishHandsFree)
            }
            if activity {
                XCTAssertNotEqual(d, .startHandsFreeImmediately)
                if mode == .hybrid {
                    XCTAssertNotEqual(d, .latchHandsFree)
                }
            }
        }
    }

    // E2E-2042 / REG-138
    func testInputSourceRegistrarHostileAndCorruptPlistFilesNoCrash() throws {
        let tmp = try makeTempDir("e2e-2042")
        defer { try? FileManager.default.removeItem(at: tmp) }

        try Data("NOT A PLIST".utf8).write(to: tmp.appendingPathComponent("com.apple.inputsources.plist"))
        try Data("ALSO NOT A PLIST".utf8).write(to: tmp.appendingPathComponent("com.apple.HIToolbox.plist"))
        XCTAssertFalse(ChimeInputSourceRegistrar.deduplicateLegacyHIToolboxLedgerIfCanonicalExists(preferencesDir: tmp))

        // Wrong types in dictionary
        XCTAssertNil(ChimeInputSourceRegistrar.sanitizeLegacyHIToolboxEnabledSources(
            canonicalPlist: ["AppleEnabledThirdPartyInputSources": "wrong-type"],
            legacyEnabledSources: [["Bundle ID": ChimeInputSourceRegistrar.bundleId]]
        ))
        XCTAssertNil(ChimeInputSourceRegistrar.sanitizeLegacyHIToolboxEnabledSources(
            canonicalPlist: nil,
            legacyEnabledSources: nil
        ))
    }

    // E2E-2043 / REG-139
    func testDiagnosticsRingBufferOverflowCapAt20EventsAndThreadSafety() {
        let diag = ChimeDiagnostics.shared
        DispatchQueue.concurrentPerform(iterations: 50) { i in
            diag.noteActiveClient(bundleId: i % 2 == 0 ? "com.test.app.\(i)" : "")
            let err = i % 3 == 0 ? nil : NSError(domain: "Test", code: i, userInfo: ["NSExceptionName": "NSRangeException"])
            diag.recordIMKException(api: "testApi_\(i)", bundleId: i % 4 == 0 ? "" : "com.test.app", error: err)
        }
        let lines = diag.recentEventLines()
        XCTAssertLessThanOrEqual(lines.count, 20)
        XCTAssertFalse(lines.isEmpty)
    }

    // E2E-2044 / REG-140
    func testBridgeNullHandlesInvalidSessionsAndMalformedJsonSafety() throws {
        // Null engine safety
        XCTAssertNil(chime_commit_composition(nil, 1))
        XCTAssertNil(chime_toggle_english(nil, 1))
        XCTAssertNil(chime_toggle_punctuation(nil, 1))
        XCTAssertNil(chime_toggle_pangu_spacing(nil, 1))
        XCTAssertNil(chime_toggle_grid(nil, 1))
        XCTAssertNil(chime_select_candidate(nil, 1, 0))
        XCTAssertNil(chime_select_candidate_global(nil, 1, 0))
        XCTAssertNil(chime_candidates_slice(nil, 1, 0, 5))
        XCTAssertNil(chime_demote_candidate_global(nil, 1, 0))
        XCTAssertNil(chime_edit_preedit_raw(nil, 1, nil))
        XCTAssertNil(chime_poll_async_rerank(nil, 1))
        XCTAssertNil(chime_get_status_json(nil))
        XCTAssertNil(chime_runtime_counters_json(nil))
        XCTAssertFalse(chime_has_pending_async_work(nil, 1))
        XCTAssertFalse(chime_remove_pack(nil, nil))
        XCTAssertEqual(chime_ingest_live_context_text(nil, nil), 0)
        chime_reset_session(nil, 1)
        chime_engine_memory_warning(nil)

        // Valid engine with hostile/malformed inputs
        let dir = try makeTempDir("e2e-2044")
        defer { try? FileManager.default.removeItem(at: dir) }
        let eng = try XCTUnwrap(dir.path.withCString { chime_engine_new_with_dirs($0, nil) })
        defer { chime_engine_free(eng) }

        XCTAssertFalse("{not valid json".withCString { chime_set_config_json(eng, $0) })
        XCTAssertLessThanOrEqual("/nonexistent/path/bad.scel".withCString { chime_import_asset(eng, $0) }, 0)
        if let badSync = "{not sync json".withCString({ chime_import_user_sync_json(eng, $0) }) {
            let s = String(cString: badSync)
            chime_string_free(badSync)
            XCTAssertTrue(s.lowercased().contains("error") || s.contains("false") || !s.isEmpty)
        }
        // Invalid session ID 999_999 must not crash
        if let p = chime_process_key(eng, 999_999, 97, 0, false, false, false) {
            chime_string_free(p)
        }
    }

    // E2E-2045 / REG-141
    func testBridgeVoiceNullHandleAndInvalidStylePolishSafety() {
        chime_voice_free(nil)
        XCTAssertFalse(chime_voice_attach_engine(nil, nil))
        XCTAssertNil(chime_voice_snapshot(nil))
        chime_voice_push_pcm(nil, nil, 0)
        chime_voice_stop(nil)
        chime_voice_cancel(nil)
        chime_voice_end(nil)

        if let p = chime_voice_polish_text(nil, nil, true) {
            chime_string_free(p)
        }
        if let p = "".withCString({ raw in
            "nonexistent_style".withCString { style in
                chime_voice_polish_text(raw, style, true)
            }
        }) {
            XCTAssertEqual(String(cString: p), "")
            chime_string_free(p)
        }
        let code = chime_classify_selection_intent(nil, nil, false)
        XCTAssertGreaterThanOrEqual(code, 0)
    }

    // E2E-2046 / REG-142
    func testBridgeRescoreGuidedWithNullCallbackAndZeroGenSafety() throws {
        XCTAssertNil(chime_session_rescore_guided(nil, 1, 0, nil, nil))

        let dir = try makeTempDir("e2e-2046")
        defer { try? FileManager.default.removeItem(at: dir) }
        let eng = try XCTUnwrap(dir.path.withCString { chime_engine_new_with_dirs($0, nil) })
        defer { chime_engine_free(eng) }
        let sid = "com.apple.Notes".withCString { chime_session_create(eng, $0) }
        defer { chime_session_destroy(eng, sid) }

        if let p = chime_session_rescore_guided(eng, sid, 0, nil, nil) {
            chime_string_free(p)
        }
        if let p = chime_session_rescore_guided(eng, 999_999, 42, nil, nil) {
            chime_string_free(p)
        }
    }

    // E2E-2047 / REG-143
    func testClientKeyInputHostileKeyCodesControlBytesAndMultiScalarCharacters() {
        for kc: UInt16 in [0xFF, 0xFFFF, 0x33, 0x7F] {
            let b = ChimeKeyInput.resolveAsciiByte(characters: nil, charactersIgnoringModifiers: nil, keyCode: kc, flags: [])
            XCTAssertEqual(b, 0)
        }
        // Emoji / CJK characters fall back cleanly to keyCode
        XCTAssertEqual(
            ChimeKeyInput.resolveAsciiByte(characters: "🦀🔥", charactersIgnoringModifiers: "中", keyCode: 0x00, flags: []),
            UInt8(ascii: "a")
        )
        // Control byte in characters is still valid ASCII
        XCTAssertEqual(
            ChimeKeyInput.resolveAsciiByte(characters: "\r", charactersIgnoringModifiers: "\r", keyCode: 0x24, flags: []),
            0x0D
        )
        // Shortcut modifiers suppress fallback even with valid charactersIgnoringModifiers
        XCTAssertEqual(
            ChimeKeyInput.resolveAsciiByte(characters: "中", charactersIgnoringModifiers: "a", keyCode: 0x00, flags: [.option]),
            0
        )
    }

    // E2E-2048 / REG-144
    func testNetworkProxyConcurrentReadsAndWritesThreadSafety() {
        defer { ChimeNetworkProxy.setProxyURL("") }
        let urls = [
            "",
            "http://127.0.0.1:7890",
            "socks5://127.0.0.1:1080",
            "https://proxy.local:8443",
            "invalid://bad",
        ]
        DispatchQueue.concurrentPerform(iterations: 200) { i in
            let candidate = urls[i % urls.count]
            if i % 2 == 0 {
                ChimeNetworkProxy.setProxyURL(candidate)
            } else {
                let current = ChimeNetworkProxy.currentProxyURL()
                _ = ChimeNetworkProxy.proxyDictionary(from: current)
            }
        }
        ChimeNetworkProxy.setProxyURL("")
        XCTAssertEqual(ChimeNetworkProxy.currentProxyURL(), "")
    }

    // E2E-2049 / REG-145
    func testBridgeBoundArchaicPolyphoneGuardAndCompoundPreservation() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("chime-e2e-2049-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let repoDist = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
            .appendingPathComponent("dist")
        let hasCoreDict = FileManager.default.fileExists(
            atPath: repoDist.appendingPathComponent("core.imedict").path
        )
        let engine = try XCTUnwrap(
            dir.path.withCString { dataCStr in
                if hasCoreDict {
                    return repoDist.path.withCString { resCStr in
                        chime_engine_new_with_dirs(dataCStr, resCStr)
                    }
                }
                return chime_engine_new_with_dirs(dataCStr, nil)
            }
        )
        defer { chime_engine_free(engine) }

        let sid = "com.apple.TextEdit".withCString { chime_session_create(engine, $0) }
        XCTAssertGreaterThan(sid, 0)
        defer { chime_session_destroy(engine, sid) }

        func typeAndReadCandidates(_ keys: String) throws -> [String] {
            chime_reset_session(engine, sid)
            var last: ChimeResponse?
            for scalar in keys.utf8 {
                let ptr = try XCTUnwrap(chime_process_key(engine, sid, scalar, 0, false, false, false))
                defer { chime_string_free(ptr) }
                last = try JSONDecoder().decode(ChimeResponse.self, from: Data(String(cString: ptr).utf8))
            }
            return try XCTUnwrap(last).candidates.map(\.text)
        }

        let wojiyong = try typeAndReadCandidates("wojiyong")
        XCTAssertFalse(wojiyong.isEmpty)
        XCTAssertNotEqual(wojiyong.first, "我给用", "bound archaic reading 给/ji must never hijack wojiyong")
        XCTAssertFalse(wojiyong.prefix(5).contains("我给用"))

        let wokuailai = try typeAndReadCandidates("wokuailai")
        XCTAssertFalse(wokuailai.isEmpty)
        XCTAssertNotEqual(wokuailai.first, "我会来", "bound archaic reading 会/kuai must never hijack wokuailai")

        if hasCoreDict {
            XCTAssertEqual(wojiyong.first, "我急用")
            let kuaiji = try typeAndReadCandidates("kuaiji")
            XCTAssertEqual(kuaiji.first, "会计", "legitimate multi-char compound 会计 must stay #1")
            let zijizizu = try typeAndReadCandidates("zijizizu")
            XCTAssertEqual(zijizizu.first, "自给自足", "legitimate idiom 自给自足 must stay #1")
        }
    }

    // E2E-2050 / REG-146
    func testBridgeCandidatePagingKeepsFullSpanAlternativesBeforeRareSingleTail() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("chime-e2e-2050-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let repoDist = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
            .appendingPathComponent("dist")
        let hasCoreDict = FileManager.default.fileExists(
            atPath: repoDist.appendingPathComponent("core.imedict").path
        )
        let engine = try XCTUnwrap(
            dir.path.withCString { dataCStr in
                if hasCoreDict {
                    return repoDist.path.withCString { resCStr in
                        chime_engine_new_with_dirs(dataCStr, resCStr)
                    }
                }
                return chime_engine_new_with_dirs(dataCStr, nil)
            }
        )
        defer { chime_engine_free(engine) }

        let sid = "com.apple.TextEdit".withCString { chime_session_create(engine, $0) }
        XCTAssertGreaterThan(sid, 0)
        defer { chime_session_destroy(engine, sid) }

        var last: ChimeResponse?
        for scalar in "jiyong".utf8 {
            let ptr = try XCTUnwrap(chime_process_key(engine, sid, scalar, 0, false, false, false))
            defer { chime_string_free(ptr) }
            last = try JSONDecoder().decode(ChimeResponse.self, from: Data(String(cString: ptr).utf8))
        }
        let candidates = try XCTUnwrap(last).candidates
        XCTAssertFalse(candidates.isEmpty)

        // Ensure full-span 2-char alternatives are interleaved within the first two pages
        // (slots 0..<18), never buried behind a 40+ single-character tail.
        let fullSpanIndices = candidates.enumerated()
            .filter { $0.element.text.count == 2 }
            .map(\.offset)
        if fullSpanIndices.count >= 2 {
            XCTAssertLessThan(
                fullSpanIndices[1],
                18,
                "second full-span candidate must appear within pages 1-2, got index \(fullSpanIndices[1])"
            )
        }
        // Single-char items preceding the second full-span candidate must stay bounded (<= 6).
        if fullSpanIndices.count >= 2 {
            let singlesBeforeSecondFull = candidates.prefix(fullSpanIndices[1])
                .filter { $0.text.count == 1 }
                .count
            XCTAssertLessThanOrEqual(
                singlesBeforeSecondFull,
                6,
                "at most 6 common single chars may precede interleaved full-span alternatives"
            )
        }
    }
}
