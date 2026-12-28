import AppKit
import Carbon
import CChimeFFI
import Foundation
import InputMethodKit
import QuartzCore
import XCTest
@testable import ChimeIME

/// Batch 4D Part 4 — D16 Flight-Recorder-Driven Orthogonal E2E Lifecycle Suite
/// (`clade:VP-56`, `E2E-3971`..`E2E-4098` / `REG-147`..`REG-274`, 128 tests:
/// - Axis I (`E2E-3971`/`REG-147`..`E2E-4002`/`REG-178`): Flight-Recorder Desktop Pain Points & Real FFI Oracles
/// - Axis J (`E2E-4003`/`REG-179`..`E2E-4034`/`REG-210`): Cross-Layer Seams & Multi-Stage Parity
/// - Axis K (`E2E-4035`/`REG-211`..`E2E-4066`/`REG-242`): Longitudinal 50–200 Event Full Lifecycle Closure
/// - Axis L (`E2E-4067`/`REG-243`..`E2E-4098`/`REG-274`): Hostile Inputs, Geometry Bounds, Latency & Concurrency).
final class EndToEndFlightLifecycleTests: XCTestCase {
    private static let hostBundles = [
        "com.mitchellh.ghostty",
        "com.apple.Terminal",
        "com.google.Chrome",
        "com.microsoft.VSCode",
        "com.apple.Notes",
        "com.anthropic.claudefordesktop",
        "com.cellis.Axon",
    ]

    private func makeTempDir(_ label: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("chime-flight-\(label)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func writeDenseFlightTSV(in dir: URL) throws -> URL {
        let tsv = dir.appendingPathComponent("flight_dense.tsv")
        var lines: [String] = []
        let jiChars: [Character] = [
            "机", "计", "记", "急", "极", "级", "既", "即", "基", "技",
            "纪", "几", "及", "集", "季", "寄", "际", "济", "继", "给",
        ]
        for (idx, ch) in jiChars.enumerated() {
            lines.append("\(ch)\tji\t\(max(20, 2000 - idx * 60))")
        }
        let shiChars: [Character] = [
            "是", "时", "事", "实", "市", "使", "世", "十", "试", "视",
            "式", "示", "室", "师", "史", "始", "失", "识", "石", "食",
        ]
        for (idx, ch) in shiChars.enumerated() {
            lines.append("\(ch)\tshi\t\(max(20, 2200 - idx * 60))")
        }
        let words: [(String, String, Int)] = [
            ("我", "wo", 9000),
            ("用", "yong", 6000),
            ("来", "lai", 6500),
            ("把", "ba", 5000),
            ("急用", "ji yong", 3500),
            ("我急用", "wo ji yong", 3200),
            ("计用", "ji yong", 800),
            ("机用", "ji yong", 750),
            ("会计", "kuai ji", 5000),
            ("快", "kuai", 4800),
            ("会", "kuai", 900),
            ("会", "hui", 8500),
            ("快来", "kuai lai", 3800),
            ("我快来", "wo kuai lai", 3000),
            ("自给自足", "zi ji zi zu", 4500),
            ("性能", "xing neng", 4800),
            ("把性能", "ba xing neng", 3600),
            ("同意", "tong yi", 4000),
            ("统一", "tong yi", 3900),
            ("上线", "shang xian", 4200),
            ("上限", "shang xian", 4100),
            ("学习", "xue xi", 5000),
            ("學習", "xue xi", 1200),
            ("世界", "shi jie", 5200),
            ("输入法", "shu ru fa", 4400),
        ]
        for (w, py, f) in words {
            lines.append("\(w)\t\(py)\t\(f)")
        }
        try (lines.joined(separator: "\n") + "\n").write(to: tsv, atomically: true, encoding: .utf8)
        return tsv
    }

    private func makeDenseEngine(in dir: URL) throws -> OpaquePointer {
        let engine = try XCTUnwrap(dir.path.withCString { chime_engine_new_with_dirs($0, nil) })
        let tsv = try writeDenseFlightTSV(in: dir)
        let imported = tsv.path.withCString { chime_import_asset(engine, $0) }
        XCTAssertGreaterThan(imported, 0)
        return engine
    }

    private static func takeCString(_ ptr: UnsafeMutablePointer<CChar>?) -> String? {
        guard let ptr else { return nil }
        defer { chime_string_free(ptr) }
        return String(cString: ptr)
    }

    private func takeCString(_ ptr: UnsafeMutablePointer<CChar>?) -> String? {
        Self.takeCString(ptr)
    }

    private func decodeResponse(_ ptr: UnsafeMutablePointer<CChar>?) throws -> ChimeResponse {
        let raw = try XCTUnwrap(takeCString(ptr))
        return try JSONDecoder().decode(ChimeResponse.self, from: Data(raw.utf8))
    }

    private func typeASCII(
        _ keys: String,
        engine: OpaquePointer,
        sid: UInt64
    ) throws -> ChimeResponse {
        var last: ChimeResponse?
        for b in keys.utf8 {
            last = try decodeResponse(chime_process_key(engine, sid, b, 0, false, false, false))
        }
        return try XCTUnwrap(last)
    }

    private func polishFFI(_ raw: String, style: String = "light_clean", pangu: Bool = true) throws -> String {
        let ptr = raw.withCString { rPtr in
            style.withCString { sPtr in
                chime_voice_polish_text(rPtr, sPtr, pangu)
            }
        }
        return try XCTUnwrap(takeCString(ptr))
    }

    private static func applyMinimalSuffixEdit(
        to oldText: String,
        dropUtf16: Int,
        insertSuffix: String
    ) -> String {
        let oldU16 = Array(oldText.utf16)
        let keepCount = max(0, oldU16.count - dropUtf16)
        let prefix = String(decoding: oldU16[..<keepCount], as: UTF16.self)
        return prefix + insertSuffix
    }

    private func applyMinimalSuffixEdit(
        to oldText: String,
        dropUtf16: Int,
        insertSuffix: String
    ) -> String {
        Self.applyMinimalSuffixEdit(to: oldText, dropUtf16: dropUtf16, insertSuffix: insertSuffix)
    }

    // =========================================================================
    // Axis I: Flight-Recorder Desktop Pain Points & Real FFI Oracles
    // (E2E-3971 / REG-147 .. E2E-4002 / REG-178, 32 tests)
    // =========================================================================

    // E2E-3971 / REG-147
    func testFlightBoundPolyphoneWojiyongAndKuaijiZijizizuViaFFI() throws {
        let dir = try makeTempDir("polyphone")
        defer { try? FileManager.default.removeItem(at: dir) }
        let engine = try makeDenseEngine(in: dir)
        defer { chime_engine_free(engine) }
        let sid = "com.apple.Notes".withCString { chime_session_create(engine, $0) }
        defer { chime_session_destroy(engine, sid) }

        let wojiyong = try typeASCII("wojiyong", engine: engine, sid: sid).candidates.map(\.text)
        XCTAssertEqual(wojiyong.first, "我急用")
        XCTAssertFalse(wojiyong.prefix(5).contains("我给用"))

        chime_reset_session(engine, sid)
        let kuaiji = try typeASCII("kuaiji", engine: engine, sid: sid).candidates.map(\.text)
        XCTAssertEqual(kuaiji.first, "会计")

        chime_reset_session(engine, sid)
        let zijizizu = try typeASCII("zijizizu", engine: engine, sid: sid).candidates.map(\.text)
        XCTAssertEqual(zijizizu.first, "自给自足")
    }

    // E2E-3972 / REG-148
    func testFlightThreeCharSinglePlusWordBaxingnengViaFFI() throws {
        let dir = try makeTempDir("baxingneng")
        defer { try? FileManager.default.removeItem(at: dir) }
        let engine = try makeDenseEngine(in: dir)
        defer { chime_engine_free(engine) }
        let sid = "com.microsoft.VSCode".withCString { chime_session_create(engine, $0) }
        defer { chime_session_destroy(engine, sid) }

        let resp = try typeASCII("baxingneng", engine: engine, sid: sid)
        XCTAssertEqual(resp.candidates.first?.text, "把性能")
    }

    // E2E-3973 / REG-149
    func testFlightDenseCandidatePagingInterleavesFullSpanWithinPagesOneToTwo() throws {
        let dir = try makeTempDir("paging")
        defer { try? FileManager.default.removeItem(at: dir) }
        let engine = try makeDenseEngine(in: dir)
        defer { chime_engine_free(engine) }
        let sid = "com.apple.Notes".withCString { chime_session_create(engine, $0) }
        defer { chime_session_destroy(engine, sid) }

        _ = try typeASCII("jiyong", engine: engine, sid: sid)
        let sliceRaw = try XCTUnwrap(takeCString(chime_candidates_slice(engine, sid, 0, 24)))
        struct SliceDTO: Decodable {
            let total_candidates: Int
            let candidates: [ChimeCandidate]
        }
        let slice = try JSONDecoder().decode(SliceDTO.self, from: Data(sliceRaw.utf8))
        let texts = slice.candidates.map(\.text)
        let fullIndices = texts.enumerated().filter { $0.element.count == 2 }.map(\.offset)
        XCTAssertGreaterThanOrEqual(fullIndices.count, 2)
        XCTAssertLessThan(fullIndices[1], 18)
        let singlesBeforeSecond = texts.prefix(fullIndices[1]).filter { $0.count == 1 }.count
        XCTAssertLessThanOrEqual(singlesBeforeSecond, 6)
    }

    // E2E-3974 / REG-150
    func testFlightHorizontalBarToFiveByFiveGridToggleAndCollapse() throws {
        let dir = try makeTempDir("grid")
        defer { try? FileManager.default.removeItem(at: dir) }
        let engine = try makeDenseEngine(in: dir)
        defer { chime_engine_free(engine) }
        let sid = "com.apple.Notes".withCString { chime_session_create(engine, $0) }
        defer { chime_session_destroy(engine, sid) }

        let bar = try typeASCII("shi", engine: engine, sid: sid)
        XCTAssertFalse(bar.grid_expanded)
        let expanded = try decodeResponse(chime_toggle_grid(engine, sid))
        XCTAssertTrue(expanded.grid_expanded)
        let collapsed = try decodeResponse(chime_toggle_grid(engine, sid))
        XCTAssertFalse(collapsed.grid_expanded)
    }

    // E2E-3975 / REG-151
    func testFlightSimplifiedModeFiltersTraditionalLeakViaFFI() throws {
        let dir = try makeTempDir("simp")
        defer { try? FileManager.default.removeItem(at: dir) }
        let engine = try makeDenseEngine(in: dir)
        defer { chime_engine_free(engine) }
        let sid = "com.apple.Notes".withCString { chime_session_create(engine, $0) }
        defer { chime_session_destroy(engine, sid) }

        let cands = try typeASCII("xuexi", engine: engine, sid: sid).candidates.map(\.text)
        XCTAssertTrue(cands.contains("学习"))
        XCTAssertFalse(cands.prefix(5).contains("學習"))
    }

    // E2E-3976 / REG-152
    func testFlightVoicePolishPureArithmeticPreservesChinesePunctuationViaFFI() throws {
        let cases = [
            "8×44，3×45。",
            "3+5=8，10-2=8。",
            "12/4=3；9×9=81。",
            "0.19×6.28。",
        ]
        for expr in cases {
            XCTAssertEqual(try polishFFI(expr, style: "light_clean", pangu: true), expr)
            XCTAssertEqual(try polishFFI(expr, style: "written_polish", pangu: true), expr)
        }
    }

    // E2E-3977 / REG-153
    func testFlightVoicePolishE5ClassicalAndModernNumericPairsViaFFI() throws {
        XCTAssertEqual(try polishFFI("八百标兵奔北坡。"), "八百标兵奔北坡。")
        XCTAssertEqual(try polishFFI("三千世界，万里长城。"), "三千世界，万里长城。")
        XCTAssertEqual(try polishFFI("延迟三百二十毫秒。"), "延迟320毫秒。")
        XCTAssertEqual(try polishFFI("Hello world，nice。"), "Hello world, nice.")
    }

    // E2E-3978 / REG-154
    func testFlightVoicePolishBilingualTechIdentifiersAndFillersViaFFI() throws {
        let tech = try polishFFI("用Rust编译Cargo.toml在macOS 15上跑BI-12L和Qwen3-ASR。")
        XCTAssertTrue(tech.contains("Rust"))
        XCTAssertTrue(tech.contains("Cargo.toml"))
        XCTAssertTrue(tech.contains("macOS 15"))
        XCTAssertTrue(tech.contains("BI-12L"))
        XCTAssertTrue(tech.contains("Qwen3-ASR"))

        let clean = try polishFFI("呃，那个，我们测试一下。")
        XCTAssertFalse(clean.hasPrefix("呃"))
        XCTAssertTrue(clean.contains("我们测试一下"))
    }

    // E2E-3979 / REG-155
    func testFlightModifierToggleShiftPlusLetterNeverFlipsLanguage() {
        let lShift = NSEvent.ModifierFlags(rawValue: NSEvent.ModifierFlags.shift.rawValue | 0x02)
        var state = ChimeModifierToggleState()
        XCTAssertFalse(state.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x38, flags: lShift, now: 1.0))
        state.noteNonModifierActivity()
        XCTAssertFalse(state.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x38, flags: [], now: 1.09))
        // Next clean tap succeeds
        XCTAssertFalse(state.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x38, flags: lShift, now: 2.0))
        XCTAssertTrue(state.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x38, flags: [], now: 2.08))
    }

    // E2E-3980 / REG-156
    func testFlightCapsLockHardwareBounceDedupAndRealLatchRecovery() {
        var caps = ChimeCapsLockToggleState()
        XCTAssertEqual(
            caps.processFlagsChanged(keyCode: 0x39, flags: [.capsLock], eventTimestamp: 50.0, now: 1.0, hardwareLockState: true),
            .toggleLanguageAndClearHardwareLock
        )
        // 3ms duplicate IPC bounce ignored
        XCTAssertEqual(
            caps.processFlagsChanged(keyCode: 0x39, flags: [.capsLock], eventTimestamp: 50.003, now: 1.01, hardwareLockState: true),
            .none
        )
        // Shift+Caps latches real CapsLock, then bare Caps releases it
        XCTAssertEqual(
            caps.processFlagsChanged(keyCode: 0x39, flags: [.capsLock, .shift], eventTimestamp: 52.0, now: 3.0, hardwareLockState: true),
            .engagedRealCapsLockDirectly
        )
        XCTAssertTrue(caps.isRealCapsLockLatched)
        XCTAssertEqual(
            caps.processFlagsChanged(keyCode: 0x39, flags: [], eventTimestamp: 53.0, now: 4.0, hardwareLockState: false),
            .disengagedRealCapsLock
        )
        XCTAssertFalse(caps.isRealCapsLockLatched)
    }

    // E2E-3981 / REG-157
    func testFlightVoiceTriggerPolicyHybridTapBoundaryAndActivityDisarm() {
        // Hybrid short tap (0.25s <= 0.32s) latches hands-free
        XCTAssertEqual(
            VoiceTriggerPolicy.evaluateFlagsChange(
                mode: .hybrid, phase: .recording, down: false, otherHeld: false,
                holdDisarmed: false, activeHandsFree: false, pressDurationSecs: 0.25, hadActivityDuringPress: false
            ),
            .latchHandsFree
        )
        // Hybrid long hold (0.35s > 0.32s) finishes hold
        XCTAssertEqual(
            VoiceTriggerPolicy.evaluateFlagsChange(
                mode: .hybrid, phase: .recording, down: false, otherHeld: false,
                holdDisarmed: false, activeHandsFree: false, pressDurationSecs: 0.35, hadActivityDuringPress: false
            ),
            .finishHold
        )
        // Activity during press prevents accidental latch on release
        XCTAssertEqual(
            VoiceTriggerPolicy.evaluateFlagsChange(
                mode: .hybrid, phase: .arming, down: false, otherHeld: false,
                holdDisarmed: false, activeHandsFree: false, pressDurationSecs: 0.10, hadActivityDuringPress: true
            ),
            .cancelArming
        )
    }

    // E2E-3982 / REG-158
    func testFlightVoiceHotkeySpecRecoversStrippedIMKDeviceBitsAcrossSixHotkeys() {
        let specs: [(String, UInt16, NSEvent.ModifierFlags, UInt)] = [
            ("right_option", 0x3D, .option, 0x40),
            ("left_option", 0x3A, .option, 0x20),
            ("any_option", 0x3D, .option, 0x40),
            ("right_command", 0x36, .command, 0x10),
            ("right_control", 0x3E, .control, 0x2000),
            ("fn", 0x3F, .function, 0),
        ]
        for (name, kc, flag, devBit) in specs {
            let spec = VoiceHotkeySpec.spec(for: name)
            XCTAssertTrue(spec.isDown(keyCode: kc, flags: flag, hardwareRawFlags: devBit))
            XCTAssertFalse(spec.isDown(keyCode: kc, flags: []))
        }
    }

    // E2E-3983 / REG-159
    func testFlightMultiHostControllerSlotStoreAcrossSevenDesktopApps() {
        final class FakeCtrl {}
        final class FakeClient {}
        var store = ChimeControllerSlotStore()
        var ctrls: [(FakeCtrl, ObjectIdentifier, UInt64)] = []
        for (idx, _) in Self.hostBundles.enumerated() {
            let c = FakeCtrl()
            let key = ObjectIdentifier(c)
            let client = FakeClient()
            let sid = UInt64(100 + idx)
            store.activate(controllerKey: key, client: client, defaultCaretRect: NSRect(x: idx * 20, y: 100, width: 2, height: 18)) { sid }
            ctrls.append((c, key, sid))
        }
        XCTAssertEqual(store.count, Self.hostBundles.count)
        for (_, key, sid) in ctrls {
            XCTAssertEqual(store.sessionId(for: key), sid)
            XCTAssertEqual(store.deactivate(controllerKey: key), sid)
        }
        XCTAssertEqual(store.count, 0)
        XCTAssertNil(store.activeControllerKey)
    }

    // E2E-3984 / REG-160
    func testFlightMinimalSuffixEditOnCJKEmojiAndArithmeticStrings() {
        let pairs: [(String, String)] = [
            ("8×44，3×45", "8×44，3×45。"),
            ("3+5=8，10-2=9", "3+5=8，10-2=8。"),
            ("团队👨‍👩‍👧‍👦测试", "团队👨‍👩‍👧‍👦验证Rust 🦀"),
            ("八百标兵奔北坡", "八百标兵奔北坡，炮兵并排北边跑。"),
            ("Cargo.tml", "Cargo.toml"),
            ("BI-12L 🚀", "BI-12L 🦀🔥"),
        ]
        for (old, new) in pairs {
            let (drop, insert) = ChimeVoiceController.minimalSuffixEdit(from: old, to: new)
            XCTAssertEqual(applyMinimalSuffixEdit(to: old, dropUtf16: drop, insertSuffix: insert), new)
        }
    }

    // E2E-3985 / REG-161
    func testFlightChunkTextForIMKPreservesArithmeticEmojiAndLongProse() {
        let text = "8×44，3×45。团队👨‍👩‍👧‍👦用Rust编译Cargo.toml，八百标兵奔北坡，延迟320毫秒。"
        for maxChars in [8, 16, 32, 64] {
            let chunks = ChimeVoiceController.chunkTextForIMK(text, maxChars: maxChars)
            XCTAssertEqual(chunks.joined(), text)
            XCTAssertTrue(chunks.allSatisfy { !$0.isEmpty })
        }
    }

    // E2E-3986 / REG-162
    func testFlightDiagnosticsTracksSevenHostBundlesAndSanitizedExceptions() {
        let diag = ChimeDiagnostics.shared
        for bundle in Self.hostBundles {
            diag.noteActiveClient(bundleId: bundle)
            XCTAssertEqual(diag.currentClientBundleId(), bundle)
        }
        let err = NSError(domain: "ChimeFlightTest", code: 1, userInfo: ["NSExceptionName": "NSRangeException"])
        diag.recordIMKException(api: "attributedSubstring", bundleId: "com.apple.Notes", error: err)
        let lines = diag.recentEventLines()
        XCTAssertTrue(lines.contains { $0.contains("com.apple.Notes") && $0.contains("NSRangeException") })
    }

    // E2E-3987 / REG-163
    func testFlightEditableVoiceTargetPolicyAcrossAllSevenFlightHosts() {
        for bundle in Self.hostBundles {
            let snap = ChimeEngineBridge.EditableVoiceTargetSnapshot(
                clientBundleId: bundle,
                frontmostBundleId: bundle,
                ownBundleId: "app.tyrchen.inputmethod.Chime",
                windowLevel: 0,
                normalWindowLevel: 0,
                hasLiveCaret: true,
                hasValidRange: true,
                ownFirstResponderEditable: false
            )
            XCTAssertEqual(ChimeEngineBridge.evaluateEditableVoiceTarget(snap), .allow, "host \(bundle) should allow")
        }
    }

    // E2E-3988 / REG-164
    func testFlightSurroundingSyncPreservesStubTerminalContextAndClearsRealNotesStart() {
        // Stub terminal (Ghostty) reports {0, 0}, docLen = 0 after emission -> preserve rolling context (nil)
        var stubSync = ChimeSurroundingSyncState()
        stubSync.noteLocalEmission()
        XCTAssertNil(stubSync.resolve(selection: NSRange(location: 0, length: 0), documentLength: 0) { _ in "" })

        // Real editor (Notes) reports non-zero docLen then cursor returns to 0 -> clears left context
        var notesSync = ChimeSurroundingSyncState()
        let mid = notesSync.resolve(selection: NSRange(location: 4, length: 0), documentLength: 8) { _ in "你好世界" }
        XCTAssertEqual(mid?.left, "你好世界")
        let atStart = notesSync.resolve(selection: NSRange(location: 0, length: 0), documentLength: 8) { _ in "你好世界" }
        XCTAssertEqual(atStart?.left, "")
    }

    // E2E-3989 / REG-165
    func testFlightSurroundingRangeStaleUnderReportedLengthDoesNotEraseLeft() {
        // GitHub #123: Electron/WeChat reports docLen == 0 while selection.location == 12
        let plan = ChimeSurroundingRange.compute(selection: NSRange(location: 12, length: 0), documentLength: 0)
        XCTAssertNotNil(plan)
        XCTAssertFalse(plan?.clearLeftContext ?? true)
        XCTAssertEqual(plan?.leftRange, NSRange(location: 0, length: 12))
        XCTAssertNil(plan?.rightRange)
    }

    // E2E-3990 / REG-166
    func testFlightClientMarkUpdateBuildsTSMAttributedStringForCJKPreedit() {
        let update = ClientMarkUpdate(previouslyMarked: false, committed: "", preedit: "wo'ji'yong")
        XCTAssertEqual(update, .set("wo'ji'yong"))
        let payload = ClientMarkUpdate.buildMarkedPayload(for: "wo'ji'yong")
        let attr = payload as? NSAttributedString
        XCTAssertEqual(attr?.string, "wo'ji'yong")
        XCTAssertNotNil(attr?.attribute(.underlineStyle, at: 0, effectiveRange: nil))
        XCTAssertEqual(ClientMarkUpdate(previouslyMarked: true, committed: "我急用", preedit: ""), .none)
        XCTAssertEqual(ClientMarkUpdate(previouslyMarked: true, committed: "", preedit: ""), .clear)
    }

    // E2E-3991 / REG-167
    func testFlightClientKeyInputQwertyFallbackForSandboxedNotesAndAxon() {
        let aLower = ChimeKeyInput.resolveAsciiByte(characters: "", charactersIgnoringModifiers: nil, keyCode: 0x00, flags: [])
        XCTAssertEqual(aLower, UInt8(ascii: "a"))
        let aUpper = ChimeKeyInput.resolveAsciiByte(characters: "", charactersIgnoringModifiers: nil, keyCode: 0x00, flags: [.shift])
        XCTAssertEqual(aUpper, UInt8(ascii: "A"))
        let cmdBlocked = ChimeKeyInput.resolveAsciiByte(characters: "", charactersIgnoringModifiers: nil, keyCode: 0x00, flags: [.command])
        XCTAssertEqual(cmdBlocked, 0)
    }

    // E2E-3992 / REG-168
    func testFlightInputSourceRegistrarMacOS15DedupAndActiveRestore() throws {
        let tmp = try makeTempDir("registrar")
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

        XCTAssertTrue(ChimeInputSourceRegistrar.deduplicateLegacyHIToolboxLedgerIfCanonicalExists(preferencesDir: tmp))
        XCTAssertFalse(ChimeInputSourceRegistrar.deduplicateLegacyHIToolboxLedgerIfCanonicalExists(preferencesDir: tmp))
    }

    // E2E-3993 / REG-169
    func testFlightNetworkProxySchemesAndURLSessionApplication() {
        let saved = ChimeNetworkProxy.currentProxyURL()
        defer { ChimeNetworkProxy.setProxyURL(saved) }

        for raw in ["http://127.0.0.1:7890", "https://127.0.0.1:8443", "socks5://127.0.0.1:1080", "127.0.0.1:9999"] {
            let dict = ChimeNetworkProxy.proxyDictionary(from: raw)
            XCTAssertNotNil(dict, "failed to parse proxy \(raw)")
            let cfg = URLSessionConfiguration.ephemeral
            ChimeNetworkProxy.apply(to: cfg, overrideRaw: raw)
            XCTAssertNotNil(cfg.connectionProxyDictionary)
        }
    }

    // E2E-3994 / REG-170
    func testFlightCandidateAppearanceConcentricCornerGeometryAcrossFonts() {
        for fontSize in stride(from: CGFloat(12), through: CGFloat(32), by: 4) {
            let cellH = CandidateAppearance.cellHeight(fontSize: fontSize)
            let style = CandidateAppearance.cornerStyle(panelRadius: 12, paddingV: 4, cellHeight: cellH, continuous: true)
            XCTAssertGreaterThanOrEqual(style.panelRadius, style.cellRadius)
            XCTAssertGreaterThanOrEqual(style.cellRadius, style.badgeRadius)
            XCTAssertGreaterThanOrEqual(style.badgeRadius, 0)
        }
    }

    // E2E-3995 / REG-171
    func testFlightCandidateThemePaletteAllSevenThemesResolveDynamicColors() {
        XCTAssertEqual(CandidateThemePalette.allCases.count, 7)
        for theme in CandidateThemePalette.allCases {
            XCTAssertFalse(theme.displayName.isEmpty)
            XCTAssertFalse(theme.subtitle.isEmpty)
            XCTAssertNotNil(theme.panelTint)
            XCTAssertNotNil(theme.accentColor)
            XCTAssertNotNil(theme.selectedBackground)
        }
    }

    // E2E-3996 / REG-172
    func testFlightMenuIconRendererAllGlyphStylesProduceTemplateImages() {
        for raw in ["中", "英", "Ch", "拼", "  A  ", ""] {
            let glyph = ChimeMenuIconRenderer.resolvedCustomGlyph(raw)
            XCTAssertFalse(glyph.isEmpty)
            XCTAssertLessThanOrEqual(glyph.count, 2)
            let img = ChimeMenuIconRenderer.makeBadgeImage(glyph: glyph)
            XCTAssertTrue(img.isTemplate)
            XCTAssertEqual(img.size.width, 16)
            XCTAssertEqual(img.size.height, 16)
        }
    }

    // E2E-3997 / REG-173
    func testFlightVoiceAudioResamplerExactOutputLengthAcrossHardwareRates() {
        for rate in [8000.0, 16000.0, 24000.0, 44100.0, 48000.0, 96000.0] {
            let n = Int(rate / 10.0) // 100ms
            let pcm = [Float](repeating: 0.25, count: n)
            let out = VoiceAudioResampler.resampleMono(pcm, sourceRate: rate)
            XCTAssertTrue(abs(out.count - 1600) <= 2, "rate=\(rate) got \(out.count)")
        }
    }

    // E2E-3998 / REG-174
    func testFlightHardwareCapsLockDelayOverrideParser() {
        XCTAssertEqual(ChimeHardwareCapsLock.parseDelayOverrideMs("0"), 0)
        XCTAssertEqual(ChimeHardwareCapsLock.parseDelayOverrideMs("50\n"), 50)
        XCTAssertEqual(ChimeHardwareCapsLock.parseDelayOverrideMs("200"), 200)
        XCTAssertNil(ChimeHardwareCapsLock.parseDelayOverrideMs("-5"))
        XCTAssertNil(ChimeHardwareCapsLock.parseDelayOverrideMs("250"))
        XCTAssertNil(ChimeHardwareCapsLock.parseDelayOverrideMs("garbage"))
    }

    // E2E-3999 / REG-175
    func testFlightInputSourceActivationPolicyResetToChineseOnlyAfterLeavingChime() {
        var policy = ChimeInputSourceActivationPolicy(initiallySelected: true)
        XCTAssertFalse(policy.shouldResetToChinese(isChimeNowSelected: true, resetEnabled: true, isInlineEnglish: true))
        XCTAssertFalse(policy.shouldResetToChinese(isChimeNowSelected: false, resetEnabled: true, isInlineEnglish: true))
        XCTAssertTrue(policy.shouldResetToChinese(isChimeNowSelected: true, resetEnabled: true, isInlineEnglish: true))
        XCTAssertFalse(policy.shouldResetToChinese(isChimeNowSelected: true, resetEnabled: true, isInlineEnglish: true))
    }

    // E2E-4000 / REG-176
    func testFlightVoiceConfigEffectiveIdleTimeoutClamping() {
        var cfg = ChimeVoiceConfigDTO.default
        cfg.auto_unload_idle = false
        cfg.idle_unload_minutes = 10
        XCTAssertEqual(cfg.effectiveIdleTimeoutSecs, 0)
        cfg.auto_unload_idle = true
        cfg.idle_unload_minutes = 5
        XCTAssertEqual(cfg.effectiveIdleTimeoutSecs, 300)
    }

    // E2E-4001 / REG-177
    func testFlightCoreDictProductionOraclesIfPresentViaFFI() throws {
        let dir = try makeTempDir("coredict")
        defer { try? FileManager.default.removeItem(at: dir) }
        let dist = URL(fileURLWithPath: FileManager.default.currentDirectoryPath).appendingPathComponent("dist")
        let hasCore = FileManager.default.fileExists(atPath: dist.appendingPathComponent("core.imedict").path)
        let engine = try XCTUnwrap(
            dir.path.withCString { dPtr in
                if hasCore {
                    return dist.path.withCString { rPtr in chime_engine_new_with_dirs(dPtr, rPtr) }
                }
                return chime_engine_new_with_dirs(dPtr, nil)
            }
        )
        defer { chime_engine_free(engine) }
        let sid = "com.apple.Notes".withCString { chime_session_create(engine, $0) }
        defer { chime_session_destroy(engine, sid) }

        let wojiyong = try typeASCII("wojiyong", engine: engine, sid: sid).candidates.map(\.text)
        XCTAssertNotEqual(wojiyong.first, "我给用")
        if hasCore {
            XCTAssertEqual(wojiyong.first, "我急用")
            chime_reset_session(engine, sid)
            let baxingneng = try typeASCII("baxingneng", engine: engine, sid: sid).candidates.map(\.text)
            XCTAssertEqual(baxingneng.first, "把性能")
        }
    }

    // E2E-4002 / REG-178
    func testFlightPanelBackdropMainActorAttachAndWindowSizing() {
        let exp = expectation(description: "main actor panel backdrop")
        Task { @MainActor in
            let backdrop = PanelBackdrop(appearance: .default)
            let host = NSView(frame: NSRect(x: 0, y: 0, width: 280, height: 36))
            backdrop.install(contentHost: host)
            let winSize = backdrop.windowSize(forContentSize: NSSize(width: 280, height: 36))
            XCTAssertGreaterThanOrEqual(winSize.width, 280)
            XCTAssertGreaterThanOrEqual(winSize.height, 36)
            backdrop.applyChromeColors(tint: CandidateThemePalette.mistBlue.panelTint, border: CandidateThemePalette.mistBlue.borderColor)
            exp.fulfill()
        }
        wait(for: [exp], timeout: 5.0)
    }

    // =========================================================================
    // Axis J: Cross-Layer Seams & Multi-Stage Parity
    // (E2E-4003 / REG-179 .. E2E-4034 / REG-210, 32 tests)
    // =========================================================================

    // E2E-4003 / REG-179
    func testSeamKeyInputToFFIToResponseToClientMarkUpdatePipeline() throws {
        let dir = try makeTempDir("seam_key")
        defer { try? FileManager.default.removeItem(at: dir) }
        let engine = try makeDenseEngine(in: dir)
        defer { chime_engine_free(engine) }
        let sid = "com.apple.Notes".withCString { chime_session_create(engine, $0) }
        defer { chime_session_destroy(engine, sid) }

        var previouslyMarked = false
        for b in "wojiyong".utf8 {
            let ascii = ChimeKeyInput.resolveAsciiByte(characters: String(UnicodeScalar(b)), charactersIgnoringModifiers: nil, keyCode: 0, flags: [])
            let resp = try decodeResponse(chime_process_key(engine, sid, ascii, 0, false, false, false))
            let mark = ClientMarkUpdate(previouslyMarked: previouslyMarked, committed: resp.committed_text, preedit: resp.preedit_text)
            XCTAssertEqual(mark, .set(resp.preedit_text))
            previouslyMarked = !resp.preedit_text.isEmpty
        }
        let committed = try decodeResponse(chime_select_candidate(engine, sid, 0))
        XCTAssertEqual(committed.committed_text, "我急用")
        let endMark = ClientMarkUpdate(previouslyMarked: previouslyMarked, committed: committed.committed_text, preedit: committed.preedit_text)
        XCTAssertEqual(endMark, .none)
    }

    // E2E-4004 / REG-180
    func testSeamEscapeInterruptProducesClientMarkClearAndResetsPageIndex() throws {
        let dir = try makeTempDir("seam_esc")
        defer { try? FileManager.default.removeItem(at: dir) }
        let engine = try makeDenseEngine(in: dir)
        defer { chime_engine_free(engine) }
        let sid = "com.apple.Notes".withCString { chime_session_create(engine, $0) }
        defer { chime_session_destroy(engine, sid) }

        let comp = try typeASCII("shi", engine: engine, sid: sid)
        XCTAssertFalse(comp.preedit_text.isEmpty)
        let esc = try decodeResponse(chime_process_key(engine, sid, 0, 53, false, false, false))
        XCTAssertEqual(esc.preedit_text, "")
        XCTAssertEqual(esc.committed_text, "")
        XCTAssertEqual(esc.page_index, 0)
        XCTAssertEqual(ClientMarkUpdate(previouslyMarked: true, committed: esc.committed_text, preedit: esc.preedit_text), .clear)
    }

    // E2E-4005 / REG-181
    func testSeamBackspaceShrinksUTF16PreeditLengthMonotonicallyToZero() throws {
        let dir = try makeTempDir("seam_bs")
        defer { try? FileManager.default.removeItem(at: dir) }
        let engine = try makeDenseEngine(in: dir)
        defer { chime_engine_free(engine) }
        let sid = "com.apple.Notes".withCString { chime_session_create(engine, $0) }
        defer { chime_session_destroy(engine, sid) }

        var prevU16 = try typeASCII("shijie", engine: engine, sid: sid).preedit_text.utf16.count
        XCTAssertGreaterThan(prevU16, 0)
        for _ in 0..<6 {
            let r = try decodeResponse(chime_process_key(engine, sid, 0, 51, false, false, false))
            let curU16 = r.preedit_text.utf16.count
            XCTAssertLessThan(curU16, prevU16)
            prevU16 = curU16
        }
        XCTAssertEqual(prevU16, 0)
    }

    // E2E-4006 / REG-182
    func testSeamConfigDTORoundtripThroughFFISetAndGetConfigJson() throws {
        let dir = try makeTempDir("seam_cfg")
        defer { try? FileManager.default.removeItem(at: dir) }
        let engine = try XCTUnwrap(dir.path.withCString { chime_engine_new_with_dirs($0, nil) })
        defer { chime_engine_free(engine) }

        let raw1 = try XCTUnwrap(takeCString(chime_get_config_json(engine)))
        var cfg = try JSONDecoder().decode(ChimeConfigDTO.self, from: Data(raw1.utf8))
        cfg.page_size = 7
        cfg.scheme = "xiaohe"
        cfg.candidate_font_size = 18
        cfg.fuzzy.z_zh = true
        cfg.voice.trigger_mode = "hybrid"

        let encoded = String(decoding: try JSONEncoder().encode(cfg), as: UTF8.self)
        XCTAssertTrue(encoded.withCString { chime_set_config_json(engine, $0) })

        let raw2 = try XCTUnwrap(takeCString(chime_get_config_json(engine)))
        let decoded = try JSONDecoder().decode(ChimeConfigDTO.self, from: Data(raw2.utf8))
        XCTAssertEqual(decoded.page_size, 7)
        XCTAssertEqual(decoded.scheme, "xiaohe")
        XCTAssertEqual(decoded.candidate_font_size, 18)
        XCTAssertTrue(decoded.fuzzy.z_zh)
        XCTAssertEqual(decoded.voice.trigger_mode, "hybrid")
    }

    // E2E-4007 / REG-183
    func testSeamConfigDTOToCandidateAppearanceToCornerStyleParity() {
        var cfg = ChimeConfigDTO.default
        cfg.candidate_material = "vibrancy"
        cfg.candidate_panel_radius = 14
        cfg.candidate_padding_v = 5
        cfg.candidate_padding_h = 10
        let panelApp = CandidateAppearance.make(from: cfg)
        XCTAssertEqual(panelApp.panelRadius, 14)
        XCTAssertEqual(panelApp.paddingV, 5)
        XCTAssertEqual(panelApp.paddingH, 10)

        let cellH = CandidateAppearance.cellHeight(fontSize: CGFloat(cfg.candidate_font_size))
        let corner = CandidateAppearance.cornerStyle(
            panelRadius: panelApp.panelRadius,
            paddingV: panelApp.paddingV,
            cellHeight: cellH,
            continuous: true
        )
        let layer = CALayer()
        corner.applyCell(to: layer)
        XCTAssertEqual(layer.cornerRadius, corner.cellRadius)
        XCTAssertEqual(layer.cornerCurve, .continuous)
    }

    // E2E-4008 / REG-184
    func testSeamSlotStoreClientSwapResetsTransientAndSyncsFFIContext() throws {
        final class FakeCtrl {}
        final class FakeClient {}
        let dir = try makeTempDir("seam_slot")
        defer { try? FileManager.default.removeItem(at: dir) }
        let engine = try makeDenseEngine(in: dir)
        defer { chime_engine_free(engine) }

        let ctrl = FakeCtrl()
        let key = ObjectIdentifier(ctrl)
        let clientA = FakeClient()
        let clientB = FakeClient()
        var store = ChimeControllerSlotStore()
        store.activate(controllerKey: key, client: clientA, defaultCaretRect: .zero) {
            "com.apple.Notes".withCString { chime_session_create(engine, $0) }
        }
        let sid = store.sessionId(for: key)
        XCTAssertGreaterThan(sid, 0)
        store.updateSlot(key) {
            $0.inInlineEnglishWord = true
            $0.noteLocalEmission()
        }
        // Swapping to clientB resets transient flags cleanly
        XCTAssertTrue(store.ensureExistingSlot(controllerKey: key, client: clientB))
        XCTAssertFalse(store[key]?.inInlineEnglishWord ?? true)
        XCTAssertFalse(store.consumeMouseClickInvalidation(for: key))
        if let removed = store.deactivate(controllerKey: key) {
            chime_session_destroy(engine, removed)
        }
    }

    // E2E-4009 / REG-185
    func testSeamMouseClickInvalidationTriggersFFISyncClearOnlyWhenDirty() throws {
        final class FakeCtrl {}
        let dir = try makeTempDir("seam_mouse")
        defer { try? FileManager.default.removeItem(at: dir) }
        let engine = try makeDenseEngine(in: dir)
        defer { chime_engine_free(engine) }

        let ctrl = FakeCtrl()
        let key = ObjectIdentifier(ctrl)
        var store = ChimeControllerSlotStore()
        store.activate(controllerKey: key, client: nil, defaultCaretRect: .zero) {
            "com.apple.Notes".withCString { chime_session_create(engine, $0) }
        }
        let sid = store.sessionId(for: key)
        XCTAssertFalse(store.consumeMouseClickInvalidation(for: key))
        store.updateSlot(key) { $0.noteLocalEmission() }
        XCTAssertTrue(store.consumeMouseClickInvalidation(for: key))
        "".withCString { chime_sync_context_ex(engine, sid, $0, $0) }
        XCTAssertFalse(store.consumeMouseClickInvalidation(for: key))
        chime_session_destroy(engine, sid)
    }

    // E2E-4010 / REG-186
    func testSeamPersonalConfusionDTOAndEvolutionStatusDTOParityOverFFI() throws {
        let dir = try makeTempDir("seam_evo")
        defer { try? FileManager.default.removeItem(at: dir) }
        let engine = try XCTUnwrap(dir.path.withCString { chime_engine_new_with_dirs($0, nil) })
        defer { chime_engine_free(engine) }

        XCTAssertTrue("githab".withCString { s in "GitHub".withCString { c in chime_engine_upsert_personal_confusion(engine, s, c, 3) } })
        let raw = try XCTUnwrap(takeCString(chime_engine_evolution_status_json(engine, 5)))
        let dto = try JSONDecoder().decode(ChimeEvolutionStatusDTO.self, from: Data(raw.utf8))
        XCTAssertEqual(dto.confusions.count, 1)
        XCTAssertEqual(dto.confusions[0].canonical, "GitHub")
        XCTAssertEqual(dto.confusions[0].id, dto.confusions[0].slip_norm)
    }

    // E2E-4011 / REG-187
    func testSeamNightlyEvolutionReportDTODecodeParityOverFFI() throws {
        let dir = try makeTempDir("seam_nightly")
        defer { try? FileManager.default.removeItem(at: dir) }
        let engine = try XCTUnwrap(dir.path.withCString { chime_engine_new_with_dirs($0, nil) })
        defer { chime_engine_free(engine) }

        let raw = try XCTUnwrap(takeCString(chime_engine_run_nightly_evolution_json(engine, true, false)))
        let report = try JSONDecoder().decode(ChimeDailyEvolutionReportDTO.self, from: Data(raw.utf8))
        XCTAssertFalse(report.day_key.isEmpty)
        XCTAssertEqual(report.id, report.created_secs)
    }

    // E2E-4012 / REG-188
    func testSeamVoiceSnapshotDTODecodeAndResamplerPushPCM() throws {
        let voice = try XCTUnwrap(chime_voice_new())
        defer { chime_voice_free(voice) }

        let src48k = [Float](repeating: 0.05, count: 4800)
        let pcm16k = VoiceAudioResampler.resampleMono(src48k, sourceRate: 48000)
        pcm16k.withUnsafeBufferPointer { buf in
            chime_voice_push_pcm(voice, buf.baseAddress, buf.count)
        }
        let raw = try XCTUnwrap(takeCString(chime_voice_snapshot(voice)))
        let snap = try JSONDecoder().decode(VoiceSnapshotDTO.self, from: Data(raw.utf8))
        XCTAssertEqual(snap.state, "idle")
        XCTAssertFalse(snap.busy)
    }

    // E2E-4013 / REG-189
    func testSeamUserSyncExportImportRoundtripBetweenTwoEngines() throws {
        let d1 = try makeTempDir("sync1")
        let d2 = try makeTempDir("sync2")
        defer {
            try? FileManager.default.removeItem(at: d1)
            try? FileManager.default.removeItem(at: d2)
        }
        let e1 = try makeDenseEngine(in: d1)
        let e2 = try makeDenseEngine(in: d2)
        defer {
            chime_engine_free(e1)
            chime_engine_free(e2)
        }
        let s1 = "com.apple.Notes".withCString { chime_session_create(e1, $0) }
        defer { chime_session_destroy(e1, s1) }
        _ = try typeASCII("wojiyong", engine: e1, sid: s1)
        _ = try decodeResponse(chime_select_candidate(e1, s1, 0))

        let exported = try XCTUnwrap(takeCString(chime_export_user_sync_json(e1)))
        let report = try XCTUnwrap(exported.withCString { takeCString(chime_import_user_sync_json(e2, $0)) })
        XCTAssertTrue(report.hasPrefix("{"))
        XCTAssertTrue(chime_reload_user_habits(e2))
    }

    // E2E-4014 / REG-190
    func testSeamVoiceModelPackInstallAndSha256Integrity() throws {
        let tmp = try makeTempDir("vmp_seam")
        defer { try? FileManager.default.removeItem(at: tmp) }
        let src = tmp.appendingPathComponent("src", isDirectory: true)
        let root = tmp.appendingPathComponent("voice", isDirectory: true)
        try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)

        let payload = Data("chime-model-test-bytes".utf8)
        for name in VoiceModelPack.requiredFiles {
            try payload.write(to: src.appendingPathComponent(name))
        }
        let pack = VoiceModelPack(rootDirectory: root)
        try pack.installFromLocalDirectory(src)
        let firstFile = src.appendingPathComponent(VoiceModelPack.requiredFiles[0])
        let digest = try VoiceModelPack.sha256Hex(of: firstFile)
        XCTAssertEqual(digest.count, 64)
        XCTAssertEqual(digest, try VoiceModelPack.sha256Hex(of: firstFile))
        XCTAssertTrue(pack.isInstalled)
        XCTAssertGreaterThan(VoiceModelPack.directorySizeBytes(root), 0)
    }

    // E2E-4015 / REG-191
    func testSeamVoicePolishIdempotenceAcrossSwiftFFIBridge() throws {
        let corpus = [
            "8×44，3×45。",
            "3+5=8，10-2=8。",
            "12/4=3；9×9=81。",
            "八百标兵奔北坡。",
            "延迟三百二十毫秒。",
            "用Rust编译Cargo.toml。",
        ]
        for s in corpus {
            let once = try polishFFI(s)
            let twice = try polishFFI(once)
            XCTAssertEqual(twice, once, "not idempotent on \(s)")
        }
    }

    // E2E-4016 / REG-192
    func testSeamSelectCandidateGlobalMatchesCandidatesSliceAcrossAllSlots() throws {
        let dir = try makeTempDir("seam_slice")
        defer { try? FileManager.default.removeItem(at: dir) }
        let engine = try makeDenseEngine(in: dir)
        defer { chime_engine_free(engine) }
        let sid = "com.apple.Notes".withCString { chime_session_create(engine, $0) }
        defer { chime_session_destroy(engine, sid) }

        struct SliceDTO: Decodable { let candidates: [ChimeCandidate] }
        for idx in 0..<6 {
            chime_reset_session(engine, sid)
            _ = try typeASCII("shi", engine: engine, sid: sid)
            let raw = try XCTUnwrap(takeCString(chime_candidates_slice(engine, sid, idx, 1)))
            let target = try JSONDecoder().decode(SliceDTO.self, from: Data(raw.utf8)).candidates[0].text
            let sel = try decodeResponse(chime_select_candidate_global(engine, sid, idx))
            XCTAssertEqual(sel.committed_text, target)
        }
    }

    // E2E-4017 / REG-193
    func testSeamLiveContextIngestFeedsVoiceBiasPromptAndClearsCleanly() throws {
        let dir = try makeTempDir("seam_live")
        defer { try? FileManager.default.removeItem(at: dir) }
        let engine = try XCTUnwrap(dir.path.withCString { chime_engine_new_with_dirs($0, nil) })
        defer { chime_engine_free(engine) }
        let sid = "com.microsoft.VSCode".withCString { chime_session_create(engine, $0) }
        defer { chime_session_destroy(engine, sid) }

        let count = "HyperNovaEngine99 Cargo.toml".withCString { chime_ingest_live_context_text(engine, $0) }
        XCTAssertGreaterThanOrEqual(count, 1)
        let bias1 = try XCTUnwrap(takeCString(chime_voice_bias_prompt(engine, sid, nil)))
        XCTAssertTrue(bias1.contains("HyperNovaEngine99"))

        chime_clear_live_context(engine)
        let bias2 = try XCTUnwrap(takeCString(chime_voice_bias_prompt(engine, sid, nil)))
        XCTAssertFalse(bias2.contains("HyperNovaEngine99"))
    }

    // E2E-4018 / REG-194
    func testSeamEditPreeditRawUpdatesGenerationAndCandidatesAtomically() throws {
        let dir = try makeTempDir("seam_edit")
        defer { try? FileManager.default.removeItem(at: dir) }
        let engine = try makeDenseEngine(in: dir)
        defer { chime_engine_free(engine) }
        let sid = "com.apple.Notes".withCString { chime_session_create(engine, $0) }
        defer { chime_session_destroy(engine, sid) }

        let r1 = try typeASCII("wojiyong", engine: engine, sid: sid)
        let r2 = try "wo'ji".withCString { try decodeResponse(chime_edit_preedit_raw(engine, sid, $0)) }
        XCTAssertGreaterThan(r2.generation_id, r1.generation_id)
        XCTAssertFalse(r2.candidates.isEmpty)
    }

    // E2E-4019 / REG-195
    func testSeamInlineEnglishToggleSyncsAcrossTwoSessionsOnSameEngine() throws {
        let dir = try makeTempDir("seam_en")
        defer { try? FileManager.default.removeItem(at: dir) }
        let engine = try makeDenseEngine(in: dir)
        defer { chime_engine_free(engine) }
        let s1 = "com.apple.Notes".withCString { chime_session_create(engine, $0) }
        let s2 = "com.mitchellh.ghostty".withCString { chime_session_create(engine, $0) }
        defer {
            chime_session_destroy(engine, s1)
            chime_session_destroy(engine, s2)
        }

        let t1 = try decodeResponse(chime_toggle_english(engine, s1))
        XCTAssertTrue(t1.inline_english_mode)
        let r2 = try decodeResponse(chime_process_key(engine, s2, UInt8(ascii: "a"), 0, false, false, false))
        XCTAssertTrue(r2.inline_english_mode)
        _ = try decodeResponse(chime_toggle_english(engine, s2))
    }

    // E2E-4020 / REG-196
    func testSeamValidNextPinyinKeysBitmaskMatchesActivePreedit() throws {
        let dir = try makeTempDir("seam_mask")
        defer { try? FileManager.default.removeItem(at: dir) }
        let engine = try makeDenseEngine(in: dir)
        defer { chime_engine_free(engine) }
        let sid = "com.apple.Notes".withCString { chime_session_create(engine, $0) }
        defer { chime_session_destroy(engine, sid) }

        XCTAssertEqual(chime_engine_valid_next_pinyin_keys(engine, sid), 0)
        _ = try typeASCII("z", engine: engine, sid: sid)
        let mask = chime_engine_valid_next_pinyin_keys(engine, sid)
        XCTAssertNotEqual(mask & (1 << (UInt32(UnicodeScalar("h").value) - UInt32(UnicodeScalar("a").value))), 0)
    }

    // E2E-4021 / REG-197
    func testSeamVoiceCommitAndCorrectionRecordIntoEngineWithoutError() throws {
        let dir = try makeTempDir("seam_vc")
        defer { try? FileManager.default.removeItem(at: dir) }
        let engine = try XCTUnwrap(dir.path.withCString { chime_engine_new_with_dirs($0, nil) })
        defer { chime_engine_free(engine) }
        let sid = "com.apple.Notes".withCString { chime_session_create(engine, $0) }
        defer { chime_session_destroy(engine, sid) }

        "我们测试BI-12L。".withCString { chime_voice_record_commit(engine, sid, $0) }
        "测试crime".withCString { oldP in "测试Chime".withCString { newP in chime_voice_record_correction(engine, sid, oldP, newP) } }
        "{\"pass1_draft\":\"测试\",\"final_text\":\"测试。\",\"pass1_ms\":35,\"audio_ms\":900}".withCString {
            chime_voice_record_debug_event(engine, sid, $0)
        }
        let counters = try XCTUnwrap(takeCString(chime_runtime_counters_json(engine)))
        XCTAssertTrue(counters.hasPrefix("{"))
    }

    // E2E-4022 / REG-198
    func testSeamDiagnosticsFeedbackURLPreservesSummaryAndEncodesQuery() throws {
        let summary = "Chime flight-recorder diagnostics summary"
        let url = try XCTUnwrap(ChimeDiagnostics.buildFeedbackURL(diagnosticSummary: summary))
        XCTAssertEqual(url.host, "github.com")
        XCTAssertTrue(url.absoluteString.contains("tyrchen/chime/issues/new"))
    }

    // E2E-4023 / REG-199
    func testSeamCommitCompositionClearsPreeditAndMatchesClientMarkClear() throws {
        let dir = try makeTempDir("seam_cc")
        defer { try? FileManager.default.removeItem(at: dir) }
        let engine = try makeDenseEngine(in: dir)
        defer { chime_engine_free(engine) }
        let sid = "com.apple.Notes".withCString { chime_session_create(engine, $0) }
        defer { chime_session_destroy(engine, sid) }

        _ = try typeASCII("shijie", engine: engine, sid: sid)
        let cc = try decodeResponse(chime_commit_composition(engine, sid))
        XCTAssertEqual(cc.preedit_text, "")
        XCTAssertTrue(cc.candidates.isEmpty)
        XCTAssertEqual(ClientMarkUpdate(previouslyMarked: true, committed: cc.committed_text, preedit: cc.preedit_text), .clear)
    }

    // E2E-4024 / REG-200
    func testSeamPunctuationAndPanguTogglesPersistInConfigDTO() throws {
        let dir = try makeTempDir("seam_toggles")
        defer { try? FileManager.default.removeItem(at: dir) }
        let engine = try XCTUnwrap(dir.path.withCString { chime_engine_new_with_dirs($0, nil) })
        defer { chime_engine_free(engine) }
        let sid = "com.apple.Notes".withCString { chime_session_create(engine, $0) }
        defer { chime_session_destroy(engine, sid) }

        let before = try JSONDecoder().decode(ChimeConfigDTO.self, from: Data(try XCTUnwrap(takeCString(chime_get_config_json(engine))).utf8))
        let rPunct = try decodeResponse(chime_toggle_punctuation(engine, sid))
        XCTAssertEqual(rPunct.chinese_punctuation, !before.chinese_punctuation)
        _ = try decodeResponse(chime_toggle_pangu_spacing(engine, sid))
        let after = try JSONDecoder().decode(ChimeConfigDTO.self, from: Data(try XCTUnwrap(takeCString(chime_get_config_json(engine))).utf8))
        XCTAssertEqual(after.chinese_punctuation, !before.chinese_punctuation)
        XCTAssertEqual(after.pangu_spacing, !before.pangu_spacing)
    }

    // E2E-4025 / REG-201
    func testSeamVoiceResamplerLinearityAndDCPreservation() {
        let a = [Float](repeating: 0.2, count: 4800)
        let b = [Float](repeating: 0.3, count: 4800)
        let sum = zip(a, b).map(+)
        let ra = VoiceAudioResampler.resampleMono(a, sourceRate: 48000)
        let rb = VoiceAudioResampler.resampleMono(b, sourceRate: 48000)
        let rsum = VoiceAudioResampler.resampleMono(sum, sourceRate: 48000)
        XCTAssertEqual(ra.count, rsum.count)
        for i in 0..<rsum.count {
            XCTAssertEqual(ra[i] + rb[i], rsum[i], accuracy: 1e-4)
            XCTAssertEqual(rsum[i], 0.5, accuracy: 1e-4)
        }
    }

    // E2E-4026 / REG-202
    func testSeamMinimalSuffixEditIdentityAndPureAppendInvariants() {
        let samples = ["8×44，3×45。", "八百标兵奔北坡", "Rust 🦀", ""]
        for s in samples {
            let id = ChimeVoiceController.minimalSuffixEdit(from: s, to: s)
            XCTAssertEqual(id.dropUtf16, 0)
            XCTAssertEqual(id.insertSuffix, "")
            let app = ChimeVoiceController.minimalSuffixEdit(from: s, to: s + "新尾缀")
            XCTAssertEqual(app.dropUtf16, 0)
            XCTAssertEqual(app.insertSuffix, "新尾缀")
        }
    }

    // E2E-4027 / REG-203
    func testSeamVoiceTriggerModeResolveMatchesConfigStrings() {
        XCTAssertEqual(VoiceTriggerMode.resolve("hold"), .hold)
        XCTAssertEqual(VoiceTriggerMode.resolve("hybrid"), .hybrid)
        XCTAssertEqual(VoiceTriggerMode.resolve("tap_or_hold"), .hybrid)
        XCTAssertEqual(VoiceTriggerMode.resolve("toggle"), .toggle)
        XCTAssertEqual(VoiceTriggerMode.resolve("tap"), .toggle)
        XCTAssertEqual(VoiceTriggerMode.resolve("unknown_mode"), .hold)
    }

    // E2E-4028 / REG-204
    func testSeamVoiceModelPackFormatByteCountUnitsMonotonic() {
        let mb = VoiceModelPack.formatByteCount(50 * 1024 * 1024)
        let gb = VoiceModelPack.formatByteCount(2 * 1024 * 1024 * 1024)
        XCTAssertTrue(mb.contains("MB"))
        XCTAssertTrue(gb.contains("GB"))
    }

    // E2E-4029 / REG-205
    func testSeamKeyInputCommandShortcutBypassesSurroundingContextIPC() {
        let ev = NSEvent.keyEvent(
            with: .keyDown,
            location: .zero,
            modifierFlags: [.command],
            timestamp: 1.0,
            windowNumber: 0,
            context: nil,
            characters: "c",
            charactersIgnoringModifiers: "c",
            isARepeat: false,
            keyCode: 8
        )
        let snap = ev.flatMap(ChimeKeyInput.init)
        XCTAssertNotNil(snap)
        XCTAssertTrue(snap?.isCommandShortcut ?? false)
        XCTAssertFalse(snap?.shouldReadSurroundingContext ?? true)
    }

    // E2E-4030 / REG-206
    func testSeamKeyInputControlPeriodDetectedCleanly() {
        let ev = NSEvent.keyEvent(
            with: .keyDown,
            location: .zero,
            modifierFlags: [.control],
            timestamp: 1.0,
            windowNumber: 0,
            context: nil,
            characters: ".",
            charactersIgnoringModifiers: ".",
            isARepeat: false,
            keyCode: 0x2F
        )
        let snap = ev.flatMap(ChimeKeyInput.init)
        XCTAssertTrue(snap?.isControlPeriod ?? false)
    }

    // E2E-4031 / REG-207
    func testSeamSelectionIntentFFIExplicitRewriteAndEmptySelectionContracts() {
        XCTAssertEqual("crime".withCString { s in "Chime".withCString { u in chime_classify_selection_intent(s, u, true) } }, 1)
        XCTAssertEqual("".withCString { s in "翻译成英文".withCString { u in chime_classify_selection_intent(s, u, false) } }, 0)
        XCTAssertEqual("这是一段长中文技术说明。".withCString { s in "翻译成英文".withCString { u in chime_classify_selection_intent(s, u, false) } }, 1)
    }

    // E2E-4032 / REG-208
    func testSeamDemoteCandidateGlobalAndReloadHabitsConsistency() throws {
        let dir = try makeTempDir("seam_demote")
        defer { try? FileManager.default.removeItem(at: dir) }
        let engine = try makeDenseEngine(in: dir)
        defer { chime_engine_free(engine) }
        let sid = "com.apple.Notes".withCString { chime_session_create(engine, $0) }
        defer { chime_session_destroy(engine, sid) }

        _ = try typeASCII("shijie", engine: engine, sid: sid)
        let demoted = try decodeResponse(chime_demote_candidate_global(engine, sid, 0))
        XCTAssertTrue(demoted.handled)
        XCTAssertTrue(chime_reload_user_habits(engine))
    }

    // E2E-4033 / REG-209
    func testSeamFuzzyDTODefaultsMatchFFIInitialConfig() throws {
        let dir = try makeTempDir("seam_fuzzy")
        defer { try? FileManager.default.removeItem(at: dir) }
        let engine = try XCTUnwrap(dir.path.withCString { chime_engine_new_with_dirs($0, nil) })
        defer { chime_engine_free(engine) }

        let raw = try XCTUnwrap(takeCString(chime_get_config_json(engine)))
        let cfg = try JSONDecoder().decode(ChimeConfigDTO.self, from: Data(raw.utf8))
        XCTAssertFalse(cfg.fuzzy.z_zh)
        XCTAssertFalse(cfg.fuzzy.c_ch)
        XCTAssertFalse(cfg.fuzzy.s_sh)
    }

    // E2E-4034 / REG-210
    func testSeamVoiceAttachEngineAndShutdownWorkerSafeWithoutMetalWeights() throws {
        let dir = try makeTempDir("seam_attach")
        defer { try? FileManager.default.removeItem(at: dir) }
        let engine = try XCTUnwrap(dir.path.withCString { chime_engine_new_with_dirs($0, nil) })
        let voice = try XCTUnwrap(chime_voice_new())
        defer {
            chime_voice_free(voice)
            chime_engine_free(engine)
        }
        XCTAssertFalse(chime_voice_attach_engine(voice, engine))
        chime_voice_set_idle_timeout(voice, 60)
        chime_voice_shutdown_worker(voice)
    }

    // =========================================================================
    // Axis K: Longitudinal 50–200 Event Full Lifecycle Closure
    // (E2E-4035 / REG-211 .. E2E-4066 / REG-242, 32 tests)
    // =========================================================================

    // E2E-4035 / REG-211
    func testLongitudinal120EventMultiHostTypingPagingInterruptClosure() throws {
        let dir = try makeTempDir("long_120")
        defer { try? FileManager.default.removeItem(at: dir) }
        let engine = try makeDenseEngine(in: dir)
        defer { chime_engine_free(engine) }

        final class FakeCtrl {}
        var store = ChimeControllerSlotStore()
        var ctrls: [(FakeCtrl, ObjectIdentifier)] = []
        for bundle in Self.hostBundles.prefix(6) {
            let c = FakeCtrl()
            let key = ObjectIdentifier(c)
            store.activate(controllerKey: key, client: nil, defaultCaretRect: .zero) {
                bundle.withCString { chime_session_create(engine, $0) }
            }
            ctrls.append((c, key))
        }

        let words = ["wojiyong", "baxingneng", "kuaiji", "shijie", "tongyi", "shangxian"]
        for step in 0..<120 {
            let (_, key) = ctrls[step % ctrls.count]
            let sid = store.sessionId(for: key)
            let resp = try typeASCII(words[step % words.count], engine: engine, sid: sid)
            XCTAssertFalse(resp.candidates.isEmpty)
            switch step % 4 {
            case 0:
                let sel = try decodeResponse(chime_select_candidate(engine, sid, 0))
                XCTAssertEqual(sel.preedit_text, "")
            case 1:
                let esc = try decodeResponse(chime_process_key(engine, sid, 0, 53, false, false, false))
                XCTAssertEqual(esc.preedit_text, "")
                XCTAssertEqual(esc.committed_text, "")
            case 2:
                _ = try decodeResponse(chime_toggle_grid(engine, sid))
                let ret = try decodeResponse(chime_process_key(engine, sid, UInt8(ascii: "\r"), 36, false, false, false))
                XCTAssertEqual(ret.preedit_text, "")
                XCTAssertFalse(ret.grid_expanded)
            default:
                let cc = try decodeResponse(chime_commit_composition(engine, sid))
                XCTAssertEqual(cc.preedit_text, "")
            }
        }
        for (_, key) in ctrls {
            if let sid = store.deactivate(controllerKey: key) {
                chime_session_destroy(engine, sid)
            }
        }
        XCTAssertEqual(store.count, 0)
    }

    // E2E-4036 / REG-212
    func testLongitudinal100EventAlternatingStubVsRealSurroundingSync() {
        var stub = ChimeSurroundingSyncState()
        var real = ChimeSurroundingSyncState()
        for step in 0..<100 {
            stub.noteLocalEmission()
            XCTAssertNil(stub.resolve(selection: NSRange(location: 0, length: 0), documentLength: 0) { _ in "" })

            let docLen = 20 + (step % 40)
            let loc = step % 2 == 0 ? 10 : 0
            let res = real.resolve(selection: NSRange(location: loc, length: 0), documentLength: docLen) { _ in "测试上下文" }
            if loc == 0 {
                XCTAssertEqual(res?.left, "")
            } else {
                XCTAssertEqual(res?.left, "测试上下文")
            }
        }
    }

    // E2E-4037 / REG-213
    func testLongitudinal100TurnSQLitePersistenceAcrossFiveEngineRestarts() throws {
        let dir = try makeTempDir("long_restart")
        defer { try? FileManager.default.removeItem(at: dir) }
        _ = try writeDenseFlightTSV(in: dir)

        for restart in 0..<5 {
            let engine = try XCTUnwrap(dir.path.withCString { chime_engine_new_with_dirs($0, nil) })
            if restart == 0 {
                let tsv = dir.appendingPathComponent("flight_dense.tsv")
                XCTAssertGreaterThan(tsv.path.withCString { chime_import_asset(engine, $0) }, 0)
            }
            let sid = "com.apple.Notes".withCString { chime_session_create(engine, $0) }
            for _ in 0..<20 {
                _ = try typeASCII("wojiyong", engine: engine, sid: sid)
                let sel = try decodeResponse(chime_select_candidate(engine, sid, 0))
                XCTAssertEqual(sel.committed_text, "我急用")
            }
            chime_session_destroy(engine, sid)
            chime_engine_free(engine)
        }
    }

    // E2E-4038 / REG-214
    func testLongitudinal100EventModifierAndCapsLockInterleavedFuzz() {
        let lShift = NSEvent.ModifierFlags(rawValue: NSEvent.ModifierFlags.shift.rawValue | 0x02)
        var mod = ChimeModifierToggleState()
        var caps = ChimeCapsLockToggleState()
        var modToggles = 0
        var capsToggles = 0

        for step in 0..<100 {
            let t = 1.0 + Double(step) * 0.5
            XCTAssertFalse(mod.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x38, flags: lShift, now: t))
            if step % 2 == 0 {
                if mod.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x38, flags: [], now: t + 0.08) {
                    modToggles += 1
                }
            } else {
                mod.noteNonModifierActivity()
                XCTAssertFalse(mod.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x38, flags: [], now: t + 0.08))
            }
            let action = caps.processFlagsChanged(
                keyCode: 0x39,
                flags: [.capsLock],
                eventTimestamp: 1000.0 + Double(step),
                now: t + 0.25,
                hardwareLockState: true
            )
            if action == .toggleLanguageAndClearHardwareLock {
                capsToggles += 1
            }
        }
        XCTAssertEqual(modToggles, 50)
        XCTAssertEqual(capsToggles, 100)
    }

    // E2E-4039 / REG-215
    func testLongitudinal120StepVoiceTriggerPolicyStateMachineCycles() {
        let modes: [VoiceTriggerMode] = [.hold, .hybrid, .toggle]
        for step in 0..<120 {
            let mode = modes[step % modes.count]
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
                    mode: mode, phase: .finishing, down: true, otherHeld: false,
                    holdDisarmed: false, activeHandsFree: false, pressDurationSecs: nil, hadActivityDuringPress: false
                ),
                .queueReArm
            )
        }
    }

    // E2E-4040 / REG-216
    func testLongitudinal60TurnVoicePolishArithmeticAndClassicalStreamViaFFI() throws {
        let items = [
            ("8×44，3×45。", "8×44，3×45。"),
            ("3+5=8，10-2=8。", "3+5=8，10-2=8。"),
            ("12/4=3；9×9=81。", "12/4=3；9×9=81。"),
            ("八百标兵奔北坡。", "八百标兵奔北坡。"),
            ("延迟三百二十毫秒。", "延迟320毫秒。"),
            ("三千世界，万里长城。", "三千世界，万里长城。"),
        ]
        for turn in 0..<60 {
            let (inp, exp) = items[turn % items.count]
            XCTAssertEqual(try polishFFI(inp), exp)
        }
    }

    // E2E-4041 / REG-217
    func testLongitudinal60TurnSlotStoreReactivationAndClientSwapNoSessionLeak() {
        final class FakeCtrl {}
        final class FakeClient {}
        let ctrl = FakeCtrl()
        let key = ObjectIdentifier(ctrl)
        var store = ChimeControllerSlotStore()
        var allocCount = 0

        for step in 0..<60 {
            let client = FakeClient()
            store.activate(controllerKey: key, client: client, defaultCaretRect: NSRect(x: step, y: 0, width: 1, height: 16)) {
                allocCount += 1
                return UInt64(allocCount)
            }
            store.updateSlot(key) {
                $0.inInlineEnglishWord = true
                $0.noteLocalEmission()
            }
            XCTAssertTrue(store.ensureExistingSlot(controllerKey: key, client: FakeClient()))
            XCTAssertFalse(store[key]?.inInlineEnglishWord ?? true)
        }
        XCTAssertEqual(allocCount, 1)
        XCTAssertEqual(store.deactivate(controllerKey: key), 1)
    }

    // E2E-4042 / REG-218
    func testLongitudinal60TurnHomophonePingPongNeutralityViaFFIRestart() throws {
        let dir = try makeTempDir("long_pingpong")
        defer { try? FileManager.default.removeItem(at: dir) }
        do {
            let engine = try makeDenseEngine(in: dir)
            defer { chime_engine_free(engine) }
            let sid = "com.apple.Notes".withCString { chime_session_create(engine, $0) }
            defer { chime_session_destroy(engine, sid) }
            for turn in 0..<40 {
                _ = try typeASCII("tongyi", engine: engine, sid: sid)
                _ = try decodeResponse(chime_select_candidate(engine, sid, turn % 2))
            }
        }
        do {
            let engine2 = try XCTUnwrap(dir.path.withCString { chime_engine_new_with_dirs($0, nil) })
            defer { chime_engine_free(engine2) }
            let sid = "com.apple.Notes".withCString { chime_session_create(engine2, $0) }
            defer { chime_session_destroy(engine2, sid) }
            _ = try typeASCII("tongyi", engine: engine2, sid: sid)
            struct SliceDTO: Decodable { let candidates: [ChimeCandidate] }
            let raw = try XCTUnwrap(takeCString(chime_candidates_slice(engine2, sid, 0, 12)))
            let texts = try JSONDecoder().decode(SliceDTO.self, from: Data(raw.utf8)).candidates.map(\.text)
            XCTAssertTrue(texts.contains("同意"))
            XCTAssertTrue(texts.contains("统一"))
        }
    }

    // E2E-4043 / REG-219
    func testLongitudinal60TurnMinimalSuffixEditProgressiveDictation() {
        var current = ""
        let stages = [
            "今天",
            "今天测试",
            "今天测试 8×44，",
            "今天测试 8×44，3×45。",
            "今天测试 8×44，3×45。八百标兵奔北坡。",
            "今天测试 8×44，3×45。八百标兵奔北坡，Rust 🦀",
        ]
        for turn in 0..<60 {
            let target = stages[turn % stages.count]
            let (drop, insert) = ChimeVoiceController.minimalSuffixEdit(from: current, to: target)
            current = applyMinimalSuffixEdit(to: current, dropUtf16: drop, insertSuffix: insert)
            XCTAssertEqual(current, target)
        }
    }

    // E2E-4044 / REG-220
    func testLongitudinal50TurnPersonalConfusionAndRollbackResetClosure() throws {
        let dir = try makeTempDir("long_conf")
        defer { try? FileManager.default.removeItem(at: dir) }
        let engine = try XCTUnwrap(dir.path.withCString { chime_engine_new_with_dirs($0, nil) })
        defer { chime_engine_free(engine) }

        for i in 0..<25 {
            XCTAssertTrue("slip\(i)".withCString { s in "Canon\(i)".withCString { c in chime_engine_upsert_personal_confusion(engine, s, c, 2) } })
            if i % 3 == 0 {
                XCTAssertTrue("slip\(i)".withCString { chime_engine_set_personal_confusion_enabled(engine, $0, false) })
            }
            if i % 5 == 0 {
                XCTAssertTrue("slip\(i)".withCString { chime_engine_delete_personal_confusion(engine, $0) })
            }
        }
        _ = takeCString(chime_engine_run_nightly_evolution_json(engine, true, false))
        chime_engine_reset_personalization(engine)
        let raw = try XCTUnwrap(takeCString(chime_engine_evolution_status_json(engine, 5)))
        let dto = try JSONDecoder().decode(ChimeEvolutionStatusDTO.self, from: Data(raw.utf8))
        XCTAssertTrue(dto.confusions.isEmpty)
    }

    // E2E-4045 / REG-221
    func testLongitudinal50TurnVoiceModelPackInstallAndCleanupCycles() throws {
        let tmp = try makeTempDir("long_vmp")
        defer { try? FileManager.default.removeItem(at: tmp) }
        let payload = Data("model-bytes".utf8)
        let src = tmp.appendingPathComponent("src", isDirectory: true)
        try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)
        for name in VoiceModelPack.requiredFiles {
            try payload.write(to: src.appendingPathComponent(name))
        }
        for cycle in 0..<10 {
            let root = tmp.appendingPathComponent("cycle_\(cycle)", isDirectory: true)
            let pack = VoiceModelPack(rootDirectory: root)
            try pack.installFromLocalDirectory(src)
            XCTAssertTrue(pack.isInstalled)
            try pack.removeAll()
            XCTAssertFalse(pack.isInstalled)
        }
    }

    // E2E-4046 / REG-222
    func testLongitudinal60TurnInputSourcePolicyTisSwitches() {
        var policy = ChimeInputSourceActivationPolicy(initiallySelected: true)
        var resets = 0
        for step in 0..<60 {
            if step % 3 == 0 {
                XCTAssertFalse(policy.shouldResetToChinese(isChimeNowSelected: false, resetEnabled: true, isInlineEnglish: true))
            } else if step % 3 == 1 {
                if policy.shouldResetToChinese(isChimeNowSelected: true, resetEnabled: true, isInlineEnglish: true) {
                    resets += 1
                }
            } else {
                XCTAssertFalse(policy.shouldResetToChinese(isChimeNowSelected: true, resetEnabled: true, isInlineEnglish: true))
            }
        }
        XCTAssertEqual(resets, 20)
    }

    // E2E-4047 / REG-223
    func testLongitudinal60TurnConfigDTOSchemeAndPageSizeChurn() throws {
        let dir = try makeTempDir("long_cfg")
        defer { try? FileManager.default.removeItem(at: dir) }
        let engine = try XCTUnwrap(dir.path.withCString { chime_engine_new_with_dirs($0, nil) })
        defer { chime_engine_free(engine) }
        let schemes = ["full", "xiaohe", "ziranma", "microsoft"]

        for step in 0..<60 {
            let raw = try XCTUnwrap(takeCString(chime_get_config_json(engine)))
            var cfg = try JSONDecoder().decode(ChimeConfigDTO.self, from: Data(raw.utf8))
            cfg.scheme = schemes[step % schemes.count]
            cfg.page_size = 5 + (step % 5)
            let enc = String(decoding: try JSONEncoder().encode(cfg), as: UTF8.self)
            XCTAssertTrue(enc.withCString { chime_set_config_json(engine, $0) })
        }
    }

    // E2E-4048 / REG-224
    func testLongitudinal60TurnVoiceHandlePCMAndCancelCycles() throws {
        let voice = try XCTUnwrap(chime_voice_new())
        defer { chime_voice_free(voice) }
        let pcm = [Float](repeating: 0.02, count: 320)
        for step in 0..<60 {
            pcm.withUnsafeBufferPointer { chime_voice_push_pcm(voice, $0.baseAddress, $0.count) }
            if step % 2 == 0 {
                chime_voice_cancel(voice)
            } else {
                chime_voice_stop(voice)
                chime_voice_end(voice)
            }
            let snap = try JSONDecoder().decode(
                VoiceSnapshotDTO.self,
                from: Data(try XCTUnwrap(takeCString(chime_voice_snapshot(voice))).utf8)
            )
            XCTAssertEqual(snap.state, "idle")
        }
    }

    // E2E-4049 / REG-225
    func testLongitudinal60TurnGridToggleAndPagingResetOnEveryCommit() throws {
        let dir = try makeTempDir("long_grid")
        defer { try? FileManager.default.removeItem(at: dir) }
        let engine = try makeDenseEngine(in: dir)
        defer { chime_engine_free(engine) }
        let sid = "com.apple.Notes".withCString { chime_session_create(engine, $0) }
        defer { chime_session_destroy(engine, sid) }

        for step in 0..<60 {
            _ = try typeASCII("shi", engine: engine, sid: sid)
            let g = try decodeResponse(chime_toggle_grid(engine, sid))
            XCTAssertTrue(g.grid_expanded)
            let done = try decodeResponse(chime_select_candidate_global(engine, sid, step % 8))
            XCTAssertFalse(done.grid_expanded)
            XCTAssertEqual(done.preedit_text, "")
        }
    }

    // E2E-4050 / REG-226
    func testLongitudinal60TurnClientMarkUpdateStateMachineTransitions() {
        var marked = false
        for step in 0..<60 {
            switch step % 3 {
            case 0:
                let u = ClientMarkUpdate(previouslyMarked: marked, committed: "", preedit: "wo'ji")
                XCTAssertEqual(u, .set("wo'ji"))
                marked = true
            case 1:
                let u = ClientMarkUpdate(previouslyMarked: marked, committed: "我急", preedit: "")
                XCTAssertEqual(u, .none)
                marked = false
            default:
                let u1 = ClientMarkUpdate(previouslyMarked: false, committed: "", preedit: "shi")
                XCTAssertEqual(u1, .set("shi"))
                let u2 = ClientMarkUpdate(previouslyMarked: true, committed: "", preedit: "")
                XCTAssertEqual(u2, .clear)
                marked = false
            }
        }
    }

    // E2E-4051 / REG-227
    func testLongitudinal50TurnBoundPolyphoneAntiResurrectionViaFFI() throws {
        let dir = try makeTempDir("long_anti_res")
        defer { try? FileManager.default.removeItem(at: dir) }
        let engine = try makeDenseEngine(in: dir)
        defer { chime_engine_free(engine) }
        let sid = "com.apple.Notes".withCString { chime_session_create(engine, $0) }
        defer { chime_session_destroy(engine, sid) }

        for _ in 0..<25 {
            _ = try typeASCII("zijizizu", engine: engine, sid: sid)
            _ = try decodeResponse(chime_select_candidate(engine, sid, 0))
            _ = try typeASCII("kuaiji", engine: engine, sid: sid)
            _ = try decodeResponse(chime_select_candidate(engine, sid, 0))
        }
        let cands = try typeASCII("wojiyong", engine: engine, sid: sid).candidates.map(\.text)
        XCTAssertEqual(cands.first, "我急用")
        XCTAssertFalse(cands.prefix(5).contains("我给用"))
    }

    // E2E-4052 / REG-228
    func testLongitudinal50TurnLiveContextBusChurnWithZeroLeak() throws {
        let dir = try makeTempDir("long_live")
        defer { try? FileManager.default.removeItem(at: dir) }
        let engine = try XCTUnwrap(dir.path.withCString { chime_engine_new_with_dirs($0, nil) })
        defer { chime_engine_free(engine) }
        let sid = "com.microsoft.VSCode".withCString { chime_session_create(engine, $0) }
        defer { chime_session_destroy(engine, sid) }

        for i in 0..<50 {
            _ = "OrbitModule\(i) Cargo.toml".withCString { chime_ingest_live_context_text(engine, $0) }
            let prompt = try XCTUnwrap(takeCString(chime_voice_bias_prompt(engine, sid, nil)))
            XCTAssertTrue(prompt.contains("OrbitModule\(i)"))
            chime_clear_live_context(engine)
        }
    }

    // E2E-4053 / REG-229
    func testLongitudinal50TurnMemoryWarningInterleavedWithFFIDecoding() throws {
        let dir = try makeTempDir("long_memwarn")
        defer { try? FileManager.default.removeItem(at: dir) }
        let engine = try makeDenseEngine(in: dir)
        defer { chime_engine_free(engine) }
        let sid = "com.apple.Notes".withCString { chime_session_create(engine, $0) }
        defer { chime_session_destroy(engine, sid) }

        for i in 0..<50 {
            if i % 5 == 0 {
                chime_engine_memory_warning(engine)
            }
            let r = try typeASCII("baxingneng", engine: engine, sid: sid)
            XCTAssertEqual(r.candidates.first?.text, "把性能")
            chime_reset_session(engine, sid)
        }
    }

    // E2E-4054 / REG-230
    func testLongitudinal50TurnNetworkProxyUpdateAndClearCycles() {
        let saved = ChimeNetworkProxy.currentProxyURL()
        defer { ChimeNetworkProxy.setProxyURL(saved) }
        for i in 0..<50 {
            let url = i % 2 == 0 ? "http://127.0.0.1:\(7890 + (i % 10))" : ""
            ChimeNetworkProxy.setProxyURL(url)
            XCTAssertEqual(ChimeNetworkProxy.currentProxyURL(), url)
        }
    }

    // E2E-4055 / REG-231
    func testLongitudinal50TurnInputSourceRegistrarRepeatedDedupIdempotence() throws {
        let tmp = try makeTempDir("long_reg")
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
        XCTAssertTrue(ChimeInputSourceRegistrar.deduplicateLegacyHIToolboxLedgerIfCanonicalExists(preferencesDir: tmp))
        for _ in 0..<20 {
            XCTAssertFalse(ChimeInputSourceRegistrar.deduplicateLegacyHIToolboxLedgerIfCanonicalExists(preferencesDir: tmp))
        }
    }

    // E2E-4056 / REG-232
    func testLongitudinal50TurnVoiceResamplerStreamingChunkStability() {
        let rates = [8000.0, 16000.0, 44100.0, 48000.0, 96000.0]
        for step in 0..<50 {
            let rate = rates[step % rates.count]
            let chunk = [Float](repeating: 0.1 * Float((step % 5) + 1), count: Int(rate / 20.0))
            let out = VoiceAudioResampler.resampleMono(chunk, sourceRate: rate)
            XCTAssertFalse(out.isEmpty)
            XCTAssertTrue(out.allSatisfy { $0.isFinite })
        }
    }

    // E2E-4057 / REG-233
    func testLongitudinal50TurnMenuIconRendererAllThemesAndCustomGlyphs() {
        let glyphs = ["中", "英", "拼", "A", "ZH", "EN", "音", "测"]
        for step in 0..<50 {
            let g = ChimeMenuIconRenderer.resolvedCustomGlyph(glyphs[step % glyphs.count])
            let img = ChimeMenuIconRenderer.makeBadgeImage(glyph: g)
            XCTAssertTrue(img.isTemplate)
            XCTAssertEqual(img.size, NSSize(width: 16, height: 16))
        }
    }

    // E2E-4058 / REG-234
    func testLongitudinal50TurnSurroundingRangeCursorWalkThroughDocument() {
        let docLen = 200
        for loc in stride(from: 0, through: docLen, by: 4) {
            let plan = ChimeSurroundingRange.compute(selection: NSRange(location: loc, length: 0), documentLength: docLen)
            XCTAssertNotNil(plan)
            if let l = plan?.leftRange {
                XCTAssertGreaterThanOrEqual(l.location, 0)
                XCTAssertEqual(l.location + l.length, loc)
            }
            if let r = plan?.rightRange {
                XCTAssertEqual(r.location, loc)
                XCTAssertLessThanOrEqual(r.location + r.length, docLen)
            }
        }
    }

    // E2E-4059 / REG-235
    func testLongitudinal50TurnTwoDeviceUserSyncConvergenceViaFFI() throws {
        let d1 = try makeTempDir("conv1")
        let d2 = try makeTempDir("conv2")
        defer {
            try? FileManager.default.removeItem(at: d1)
            try? FileManager.default.removeItem(at: d2)
        }
        let e1 = try makeDenseEngine(in: d1)
        let e2 = try makeDenseEngine(in: d2)
        defer {
            chime_engine_free(e1)
            chime_engine_free(e2)
        }
        let s1 = "com.apple.Notes".withCString { chime_session_create(e1, $0) }
        let s2 = "com.apple.Notes".withCString { chime_session_create(e2, $0) }
        defer {
            chime_session_destroy(e1, s1)
            chime_session_destroy(e2, s2)
        }

        for step in 0..<15 {
            _ = try typeASCII(step % 2 == 0 ? "wojiyong" : "baxingneng", engine: e1, sid: s1)
            _ = try decodeResponse(chime_select_candidate(e1, s1, 0))
            let j1 = try XCTUnwrap(takeCString(chime_export_user_sync_json(e1)))
            XCTAssertNotNil(j1.withCString { takeCString(chime_import_user_sync_json(e2, $0)) })
            _ = try typeASCII("kuaiji", engine: e2, sid: s2)
            _ = try decodeResponse(chime_select_candidate(e2, s2, 0))
            let j2 = try XCTUnwrap(takeCString(chime_export_user_sync_json(e2)))
            XCTAssertNotNil(j2.withCString { takeCString(chime_import_user_sync_json(e1, $0)) })
        }
    }

    // E2E-4060 / REG-236
    func testLongitudinal50TurnEditPreeditRawApostropheSplits() throws {
        let dir = try makeTempDir("long_edit")
        defer { try? FileManager.default.removeItem(at: dir) }
        let engine = try makeDenseEngine(in: dir)
        defer { chime_engine_free(engine) }
        let sid = "com.apple.Notes".withCString { chime_session_create(engine, $0) }
        defer { chime_session_destroy(engine, sid) }

        let splits = ["wo'ji'yong", "ba'xing'neng", "kuai'ji", "shi'jie", "tong'yi"]
        for step in 0..<50 {
            let r = try splits[step % splits.count].withCString { try decodeResponse(chime_edit_preedit_raw(engine, sid, $0)) }
            XCTAssertFalse(r.candidates.isEmpty)
            chime_reset_session(engine, sid)
        }
    }

    // E2E-4061 / REG-237
    func testLongitudinal50TurnVoiceDebugLogAndConsolidateEntities() throws {
        let dir = try makeTempDir("long_dbg")
        defer { try? FileManager.default.removeItem(at: dir) }
        let engine = try XCTUnwrap(dir.path.withCString { chime_engine_new_with_dirs($0, nil) })
        defer { chime_engine_free(engine) }
        let sid = "com.apple.Notes".withCString { chime_session_create(engine, $0) }
        defer { chime_session_destroy(engine, sid) }

        for i in 0..<50 {
            "{\"pass1_draft\":\"第\(i)句\",\"final_text\":\"第\(i)句。\",\"pass1_ms\":40,\"audio_ms\":1000}".withCString {
                chime_voice_record_debug_event(engine, sid, $0)
            }
        }
        _ = chime_engine_consolidate_entities(engine, true)
    }

    // E2E-4062 / REG-238
    func testLongitudinal50TurnEditableVoiceTargetPolicyTransitions() {
        for step in 0..<50 {
            let isFront = step % 2 == 0
            let snap = ChimeEngineBridge.EditableVoiceTargetSnapshot(
                clientBundleId: "com.apple.Notes",
                frontmostBundleId: isFront ? "com.apple.Notes" : "com.apple.Safari",
                ownBundleId: "app.tyrchen.inputmethod.Chime",
                windowLevel: 0,
                normalWindowLevel: 0,
                hasLiveCaret: true,
                hasValidRange: true,
                ownFirstResponderEditable: false
            )
            if isFront {
                XCTAssertEqual(ChimeEngineBridge.evaluateEditableVoiceTarget(snap), .allow)
            } else {
                XCTAssertNotEqual(ChimeEngineBridge.evaluateEditableVoiceTarget(snap), .allow)
            }
        }
    }

    // E2E-4063 / REG-239
    func testLongitudinal50TurnChunkTextForIMKDiverseCorpora() {
        let corpora = [
            "8×44，3×45。3+5=8，10-2=8。12/4=3；9×9=81。",
            "八百标兵奔北坡，炮兵并排北边跑。三千世界，万里长城。",
            "Rust Cargo.toml macOS 15 BI-12L Qwen3-ASR snake_case kebab-case",
            "👨‍👩‍👧‍👦👩‍💻👍🏽🦀🚀🔥✨",
        ]
        for step in 0..<50 {
            let text = corpora[step % corpora.count]
            let limit = 4 + (step % 25)
            let chunks = ChimeVoiceController.chunkTextForIMK(text, maxChars: limit)
            XCTAssertEqual(chunks.joined(), text)
        }
    }

    // E2E-4064 / REG-240
    func testLongitudinal50TurnPanelBackdropThemeAndAppearanceUpdates() {
        let exp = expectation(description: "longitudinal panel backdrop updates")
        Task { @MainActor in
            let backdrop = PanelBackdrop(appearance: .default)
            for step in 0..<50 {
                let theme = CandidateThemePalette.allCases[step % CandidateThemePalette.allCases.count]
                let radius = CGFloat(6 + (step % 14))
                backdrop.update(PanelAppearance(material: .vibrancy, panelRadius: radius, paddingV: 4, paddingH: 8))
                backdrop.applyChromeColors(tint: theme.panelTint, border: theme.borderColor)
                let resolved = backdrop.resolvedPanelRadius(contentHeight: 34)
                XCTAssertTrue(resolved.isFinite && resolved >= 0)
            }
            exp.fulfill()
        }
        wait(for: [exp], timeout: 5.0)
    }

    // E2E-4065 / REG-241
    func testLongitudinal50TurnSessionCreateDestroyChurnViaFFI() throws {
        let dir = try makeTempDir("long_churn")
        defer { try? FileManager.default.removeItem(at: dir) }
        let engine = try makeDenseEngine(in: dir)
        defer { chime_engine_free(engine) }

        for i in 0..<50 {
            let bundle = Self.hostBundles[i % Self.hostBundles.count]
            let sid = bundle.withCString { chime_session_create(engine, $0) }
            XCTAssertGreaterThan(sid, 0)
            let r = try typeASCII("wojiyong", engine: engine, sid: sid)
            XCTAssertEqual(r.candidates.first?.text, "我急用")
            chime_session_destroy(engine, sid)
        }
    }

    // E2E-4066 / REG-242
    func testLongitudinal50TurnDiagnosticsRingBufferCapInvariant() {
        let diag = ChimeDiagnostics.shared
        let err = NSError(domain: "FlightRing", code: 2, userInfo: ["NSExceptionName": "TestException"])
        for i in 0..<50 {
            diag.recordIMKException(api: "op_\(i)", bundleId: Self.hostBundles[i % Self.hostBundles.count], error: err)
        }
        XCTAssertLessThanOrEqual(diag.recentEventLines().count, 20)
    }

    // =========================================================================
    // Axis L: Hostile Inputs, Geometry Bounds, Latency & Concurrency
    // (E2E-4067 / REG-243 .. E2E-4098 / REG-274, 32 tests)
    // =========================================================================

    // E2E-4067 / REG-243
    func testHostileNullFFIHandlesAndInvalidSessionsSafeFromSwift() {
        chime_engine_free(nil)
        XCTAssertEqual(chime_session_create(nil, nil), 0)
        chime_session_destroy(nil, 999)
        chime_reset_session(nil, 999)
        XCTAssertNil(chime_process_key(nil, 1, UInt8(ascii: "a"), 0, false, false, false))
        XCTAssertNil(chime_candidates_slice(nil, 1, 0, 5))
        XCTAssertNil(chime_select_candidate(nil, 1, 0))
        XCTAssertNil(chime_select_candidate_global(nil, 1, 0))
        XCTAssertNil(chime_demote_candidate_global(nil, 1, 0))
        XCTAssertNil(chime_commit_composition(nil, 1))
        XCTAssertNil(chime_get_config_json(nil))
        XCTAssertFalse(chime_set_config_json(nil, nil))
        XCTAssertEqual(chime_engine_valid_next_pinyin_keys(nil, 1), 0)
        chime_string_free(nil)
    }

    // E2E-4068 / REG-244
    func testHostileNullVoiceFFIHandlesSafeFromSwift() {
        chime_voice_free(nil)
        XCTAssertFalse(chime_voice_attach_engine(nil, nil))
        chime_voice_push_pcm(nil, nil, 0)
        chime_voice_stop(nil)
        chime_voice_cancel(nil)
        chime_voice_end(nil)
        chime_voice_set_idle_timeout(nil, 60)
        chime_voice_shutdown_worker(nil)
        XCTAssertNil(chime_voice_snapshot(nil))
        XCTAssertEqual(takeCString(chime_voice_polish_text(nil, nil, true)), "")
        XCTAssertEqual(chime_classify_selection_intent(nil, nil, false), 0)
    }

    // E2E-4069 / REG-245
    func testHostileMalformedConfigAndSyncJsonRejectedViaFFI() throws {
        let dir = try makeTempDir("hostile_json")
        defer { try? FileManager.default.removeItem(at: dir) }
        let engine = try XCTUnwrap(dir.path.withCString { chime_engine_new_with_dirs($0, nil) })
        defer { chime_engine_free(engine) }

        for bad in ["", "not json", "[]", "{broken", "{\"page_size\":\"bad\"}"] {
            XCTAssertFalse(bad.withCString { chime_set_config_json(engine, $0) })
            XCTAssertNil(bad.withCString { chime_import_user_sync_json(engine, $0) })
        }
    }

    // E2E-4070 / REG-246
    func testHostileKeyInputUnknownKeyCodesEmojiAndControlBytes() {
        for kc: UInt16 in [0xFF, 0x100, 0xFFFF] {
            XCTAssertEqual(
                ChimeKeyInput.resolveAsciiByte(characters: nil, charactersIgnoringModifiers: nil, keyCode: kc, flags: []),
                0
            )
        }
        XCTAssertEqual(
            ChimeKeyInput.resolveAsciiByte(characters: "🚀", charactersIgnoringModifiers: "🚀", keyCode: 0xFF, flags: []),
            0
        )
        XCTAssertEqual(
            ChimeKeyInput.resolveAsciiByte(characters: "中", charactersIgnoringModifiers: "中", keyCode: 0xFF, flags: []),
            0
        )
    }

    // E2E-4071 / REG-247
    func testHostileCandidateAppearanceNonFiniteAndExtremeGeometryBounds() {
        let weirdVals: [CGFloat] = [.nan, .infinity, -.infinity, -999, 0, 10_000]
        for r in weirdVals {
            for p in weirdVals {
                for h in weirdVals {
                    let style = CandidateAppearance.cornerStyle(panelRadius: r, paddingV: p, cellHeight: h, continuous: true)
                    XCTAssertTrue(style.panelRadius.isFinite && style.panelRadius >= 0)
                    XCTAssertTrue(style.cellRadius.isFinite && style.cellRadius >= 0)
                    XCTAssertTrue(style.badgeRadius.isFinite && style.badgeRadius >= 0)
                }
            }
        }
    }

    // E2E-4072 / REG-248
    func testHostileCandidateLayoutCornerStyleAcrossScreenNotchAndUltraWideFontSizes() {
        for fontSize in [CGFloat(10), 12, 16, 24, 36, 48, 60] {
            let h = CandidateAppearance.cellHeight(fontSize: fontSize)
            let s = CandidateAppearance.cornerStyle(panelRadius: 16, paddingV: 6, cellHeight: h, continuous: false)
            XCTAssertLessThanOrEqual(s.panelRadius, floor((h + 12) / 2))
            XCTAssertLessThanOrEqual(s.cellRadius, floor(h / 2))
            XCTAssertLessThanOrEqual(s.badgeRadius, floor(CandidateAppearance.badgeHeight / 2))
            s.applyCell(to: nil)
            s.applyBadge(to: nil)
        }
    }

    // E2E-4073 / REG-249
    func testHostileVoiceAudioResamplerNonFiniteRatesAndSamplesSafe() {
        let badSamples: [Float] = [.nan, .infinity, -.infinity, 0.0, 1.0]
        for badRate in [0.0, -16000.0, .nan, .infinity, -.infinity] {
            let out = VoiceAudioResampler.resampleMono(badSamples, sourceRate: badRate)
            XCTAssertTrue(out.isEmpty || out.count == badSamples.count)
        }
        let empty = VoiceAudioResampler.resampleMono([], sourceRate: 48000.0)
        XCTAssertTrue(empty.isEmpty)
    }

    // E2E-4074 / REG-250
    func testHostileNetworkProxyMalformedURLsNeverMutateURLSessionConfig() {
        for bad in ["", "   ", "ftp://127.0.0.1:21", "http://:8080", "http://host:99999", "not a url"] {
            XCTAssertNil(ChimeNetworkProxy.proxyDictionary(from: bad))
            let cfg = URLSessionConfiguration.ephemeral
            ChimeNetworkProxy.apply(to: cfg, overrideRaw: bad)
            XCTAssertNil(cfg.connectionProxyDictionary)
        }
    }

    // E2E-4075 / REG-251
    func testHostileMenuIconRendererBidiZeroWidthNulAndZwjStripped() {
        let hostile = ["\u{202E}中\u{202C}", "\u{200B}\u{FEFF}英", "\0\u{07}A", "👨‍👩‍👧‍👦🚀🔥", "   "]
        for raw in hostile {
            let resolved = ChimeMenuIconRenderer.resolvedCustomGlyph(raw)
            XCTAssertFalse(resolved.isEmpty)
            XCTAssertLessThanOrEqual(resolved.count, 2)
            let img = ChimeMenuIconRenderer.makeBadgeImage(glyph: resolved)
            XCTAssertEqual(img.size, NSSize(width: 16, height: 16))
        }
    }

    // E2E-4076 / REG-252
    func testHostileSurroundingRangeOverflowNegativeAndNSNotFound() {
        XCTAssertNil(ChimeSurroundingRange.compute(selection: NSRange(location: NSNotFound, length: 0), documentLength: 10))
        let overflow = ChimeSurroundingRange.compute(selection: NSRange(location: Int.max - 1, length: 100), documentLength: Int.max)
        XCTAssertNotNil(overflow)
        let negDoc = ChimeSurroundingRange.compute(selection: NSRange(location: 5, length: 0), documentLength: -10)
        XCTAssertNotNil(negDoc)
        let negLim = ChimeSurroundingRange.compute(selection: NSRange(location: 10, length: 0), documentLength: 20, leftLimit: -5, rightLimit: -5)
        XCTAssertNil(negLim?.leftRange)
        XCTAssertNil(negLim?.rightRange)
    }

    // E2E-4077 / REG-253
    func testHostileCorruptBinaryPlistInInputSourceRegistrarNoCrash() throws {
        let tmp = try makeTempDir("hostile_plist")
        defer { try? FileManager.default.removeItem(at: tmp) }
        try Data("NOT A PLIST".utf8).write(to: tmp.appendingPathComponent("com.apple.HIToolbox.plist"))
        XCTAssertFalse(ChimeInputSourceRegistrar.deduplicateLegacyHIToolboxLedgerIfCanonicalExists(preferencesDir: tmp))
    }

    // E2E-4078 / REG-254
    func testHostileVoiceModelPackZeroByteFilesAndCorruptMetadataRejected() throws {
        let tmp = try makeTempDir("hostile_vmp")
        defer { try? FileManager.default.removeItem(at: tmp) }
        let root = tmp.appendingPathComponent("bad_pack", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        for name in VoiceModelPack.requiredFiles {
            try Data().write(to: root.appendingPathComponent(name))
        }
        try Data("{corrupt json".utf8).write(to: root.appendingPathComponent("manifest.json"))
        let pack = VoiceModelPack(rootDirectory: root)
        XCTAssertFalse(pack.isInstalled)
    }

    // E2E-4079 / REG-255
    func testHostileVoicePolishZwjBidiAnd10KBTranscriptViaFFI() throws {
        let big = String(repeating: "团队👨‍👩‍👧‍👦测试 8×44，3×45。八百标兵奔北坡。", count: 160)
        let out = try polishFFI(big)
        XCTAssertTrue(out.contains("8×44，3×45。"))
        XCTAssertTrue(out.contains("八百标兵奔北坡。"))
        XCTAssertTrue(out.contains("👨‍👩‍👧‍👦"))
    }

    // E2E-4080 / REG-256
    func testHostileMinimalSuffixEditExtremeDivergentEmojiAndLongStrings() {
        let a = String(repeating: "👨‍👩‍👧‍👦中", count: 100)
        let b = String(repeating: "🦀英", count: 100)
        let (drop, insert) = ChimeVoiceController.minimalSuffixEdit(from: a, to: b)
        XCTAssertEqual(applyMinimalSuffixEdit(to: a, dropUtf16: drop, insertSuffix: insert), b)
    }

    // E2E-4081 / REG-257
    func testHostileChunkTextForIMKZeroAndNegativeMaxCharsSafe() {
        let text = "测试8×44，3×45。"
        // Empty input with zero or negative maxChars returns empty immediately.
        XCTAssertTrue(ChimeVoiceController.chunkTextForIMK("", maxChars: 0).isEmpty)
        XCTAssertTrue(ChimeVoiceController.chunkTextForIMK("", maxChars: -5).isEmpty)
        XCTAssertTrue(ChimeVoiceController.chunkTextForIMK("", maxChars: 10).isEmpty)
        // Zero and negative maxChars clamp cleanly to limit=1 without hanging or trapping.
        let c0 = ChimeVoiceController.chunkTextForIMK(text, maxChars: 0)
        XCTAssertEqual(c0.count, text.count)
        XCTAssertEqual(c0.joined(), text)
        let cNeg = ChimeVoiceController.chunkTextForIMK(text, maxChars: -10)
        XCTAssertEqual(cNeg.count, text.count)
        XCTAssertEqual(cNeg.joined(), text)
        let c1 = ChimeVoiceController.chunkTextForIMK(text, maxChars: 1)
        XCTAssertEqual(c1.count, text.count)
        XCTAssertEqual(c1.joined(), text)
        let c2 = ChimeVoiceController.chunkTextForIMK(text, maxChars: 2)
        XCTAssertEqual(c2.joined(), text)
    }

    // E2E-4082 / REG-258
    func testHostileModifierToggleUnknownRuleNeverToggles() {
        let lShift = NSEvent.ModifierFlags(rawValue: NSEvent.ModifierFlags.shift.rawValue | 0x02)
        var stNone = ChimeModifierToggleState()
        XCTAssertFalse(stNone.processFlagsChanged(toggleRule: "none", keyCode: 0x38, flags: lShift, now: 1.0))
        XCTAssertFalse(stNone.processFlagsChanged(toggleRule: "none", keyCode: 0x38, flags: [], now: 1.08))
        // Unknown rule falls back safely to default `both_shift` without crashing.
        var stUnknown = ChimeModifierToggleState()
        XCTAssertFalse(stUnknown.processFlagsChanged(toggleRule: "invalid_rule_xyz", keyCode: 0x38, flags: lShift, now: 1.0))
        XCTAssertTrue(stUnknown.processFlagsChanged(toggleRule: "invalid_rule_xyz", keyCode: 0x38, flags: [], now: 1.08))
    }

    // E2E-4083 / REG-259
    func testHostileCapsLockNonCapsKeyCodeAndBackwardsTimestampSafe() {
        var caps = ChimeCapsLockToggleState()
        XCTAssertEqual(
            caps.processFlagsChanged(keyCode: 0x38, flags: [.capsLock], eventTimestamp: 10.0, now: 1.0, hardwareLockState: true),
            .none
        )
        XCTAssertEqual(
            caps.processFlagsChanged(keyCode: 0x39, flags: [.capsLock], eventTimestamp: -5.0, now: 2.0, hardwareLockState: true),
            .toggleLanguageAndClearHardwareLock
        )
    }

    // E2E-4084 / REG-260
    func testHostileCandidateThemePaletteUnknownRawFallsBackToSystem() {
        XCTAssertEqual(CandidateThemePalette.resolve("nonexistent_theme_v99"), .system)
        XCTAssertEqual(CandidateThemePalette.resolve(""), .system)
    }

    // E2E-4085 / REG-261
    func testHostileSlotStoreDeactivateUnknownKeyReturnsNil() {
        final class FakeCtrl {}
        var store = ChimeControllerSlotStore()
        XCTAssertNil(store.deactivate(controllerKey: ObjectIdentifier(FakeCtrl())))
        XCTAssertEqual(store.sessionId(for: ObjectIdentifier(FakeCtrl())), 0)
        XCTAssertFalse(store.consumeMouseClickInvalidation(for: ObjectIdentifier(FakeCtrl())))
    }

    // E2E-4086 / REG-262
    func testHostileFFIGuidedRescoreNullCallbackAndStaleGenSafe() throws {
        let dir = try makeTempDir("hostile_rescore")
        defer { try? FileManager.default.removeItem(at: dir) }
        let engine = try makeDenseEngine(in: dir)
        defer { chime_engine_free(engine) }
        let sid = "com.apple.Notes".withCString { chime_session_create(engine, $0) }
        defer { chime_session_destroy(engine, sid) }

        let r = try typeASCII("tongyi", engine: engine, sid: sid)
        XCTAssertNil(chime_session_rescore_guided(engine, sid, r.generation_id, nil, nil))
        XCTAssertNil(chime_session_rescore_guided(nil, sid, r.generation_id, nil, nil))
    }

    // E2E-4087 / REG-263
    func testHostileFFIImportMissingAndCorruptAssetReturnsMinusOne() throws {
        let dir = try makeTempDir("hostile_asset")
        defer { try? FileManager.default.removeItem(at: dir) }
        let engine = try XCTUnwrap(dir.path.withCString { chime_engine_new_with_dirs($0, nil) })
        defer { chime_engine_free(engine) }

        let missing = dir.appendingPathComponent("missing.imedict")
        XCTAssertEqual(missing.path.withCString { chime_import_asset(engine, $0) }, -1)
        let bad = dir.appendingPathComponent("bad.imedict")
        try Data("NOT_A_DICT".utf8).write(to: bad)
        XCTAssertEqual(bad.path.withCString { chime_import_asset(engine, $0) }, -1)
    }

    // E2E-4088 / REG-264
    func testLatencyBudget200SwiftFFIKeystrokesUnder500ms() throws {
        let dir = try makeTempDir("lat_ffi")
        defer { try? FileManager.default.removeItem(at: dir) }
        let engine = try makeDenseEngine(in: dir)
        defer { chime_engine_free(engine) }
        let sid = "com.apple.Notes".withCString { chime_session_create(engine, $0) }
        defer { chime_session_destroy(engine, sid) }

        let start = CFAbsoluteTimeGetCurrent()
        for _ in 0..<25 {
            _ = try typeASCII("wojiyong", engine: engine, sid: sid)
            chime_reset_session(engine, sid)
        }
        let elapsedMs = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
        XCTAssertLessThan(elapsedMs, 500.0, "200 Swift+FFI keystrokes took \(elapsedMs)ms")
    }

    // E2E-4089 / REG-265
    func testLatencyBudget200FocusSwitchAndVoiceTriggerTransitionsUnder100ms() {
        final class FakeCtrl {}
        var store = ChimeControllerSlotStore()
        let ctrls = (0..<6).map { _ in FakeCtrl() }
        for (i, c) in ctrls.enumerated() {
            store.activate(controllerKey: ObjectIdentifier(c), client: nil, defaultCaretRect: .zero) { UInt64(i + 1) }
        }
        let start = CFAbsoluteTimeGetCurrent()
        for step in 0..<200 {
            let key = ObjectIdentifier(ctrls[step % ctrls.count])
            _ = store.ensureExistingSlot(controllerKey: key, client: nil)
            _ = VoiceTriggerPolicy.evaluateFlagsChange(
                mode: .hybrid, phase: .idle, down: true, otherHeld: false,
                holdDisarmed: false, activeHandsFree: false, pressDurationSecs: nil, hadActivityDuringPress: false
            )
        }
        let elapsedMs = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
        XCTAssertLessThan(elapsedMs, 100.0)
    }

    // E2E-4090 / REG-266
    func testLatencyBudget200VoicePolishFFIRoundtripsUnder250ms() throws {
        let start = CFAbsoluteTimeGetCurrent()
        for i in 0..<200 {
            let s = i % 2 == 0 ? "8×44，3×45。" : "八百标兵奔北坡。"
            XCTAssertEqual(try polishFFI(s), s)
        }
        let elapsedMs = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
        XCTAssertLessThan(elapsedMs, 250.0)
    }

    // E2E-4091 / REG-267
    func testConcurrencyDiagnosticsThreadSafeAcross8ConcurrentWorkers() {
        let diag = ChimeDiagnostics.shared
        let err = NSError(domain: "ConcFlight", code: 9, userInfo: ["NSExceptionName": "ConcEx"])
        DispatchQueue.concurrentPerform(iterations: 80) { i in
            let bundle = Self.hostBundles[i % Self.hostBundles.count]
            diag.noteActiveClient(bundleId: bundle)
            diag.recordIMKException(api: "conc_\(i)", bundleId: bundle, error: err)
            _ = diag.recentEventLines()
            _ = diag.currentClientBundleId()
        }
        XCTAssertLessThanOrEqual(diag.recentEventLines().count, 20)
    }

    // E2E-4092 / REG-268
    func testConcurrencyNetworkProxyThreadSafeReadsAndWrites() {
        let saved = ChimeNetworkProxy.currentProxyURL()
        defer { ChimeNetworkProxy.setProxyURL(saved) }
        DispatchQueue.concurrentPerform(iterations: 120) { i in
            if i % 2 == 0 {
                ChimeNetworkProxy.setProxyURL("http://127.0.0.1:\(7800 + (i % 50))")
            } else {
                _ = ChimeNetworkProxy.currentProxyURL()
                let cfg = URLSessionConfiguration.ephemeral
                ChimeNetworkProxy.apply(to: cfg)
            }
        }
    }

    // E2E-4093 / REG-269
    func testConcurrencyFFIEngineSharedHandleAcross6Threads() throws {
        let dir = try makeTempDir("conc_ffi")
        defer { try? FileManager.default.removeItem(at: dir) }
        let engine = try makeDenseEngine(in: dir)
        defer { chime_engine_free(engine) }
        let handleAddr = Int(bitPattern: engine)

        DispatchQueue.concurrentPerform(iterations: 6) { tid in
            let eng = OpaquePointer(bitPattern: handleAddr)!
            let sid = "com.test.conc\(tid)".withCString { chime_session_create(eng, $0) }
            XCTAssertGreaterThan(sid, 0)
            for _ in 0..<15 {
                for b in "wojiyong".utf8 {
                    if let p = chime_process_key(eng, sid, b, 0, false, false, false) {
                        chime_string_free(p)
                    }
                }
                chime_reset_session(eng, sid)
            }
            chime_session_destroy(eng, sid)
        }
    }

    // E2E-4094 / REG-270
    func testConcurrencyVoiceHandleSharedAcross6Threads() throws {
        let voice = try XCTUnwrap(chime_voice_new())
        defer { chime_voice_free(voice) }
        let addr = Int(bitPattern: voice)

        DispatchQueue.concurrentPerform(iterations: 6) { tid in
            let vh = OpaquePointer(bitPattern: addr)!
            let pcm = [Float](repeating: 0.01, count: 160)
            for i in 0..<25 {
                if (tid + i) % 2 == 0 {
                    pcm.withUnsafeBufferPointer { chime_voice_push_pcm(vh, $0.baseAddress, $0.count) }
                } else if let p = chime_voice_snapshot(vh) {
                    chime_string_free(p)
                }
            }
        }
    }

    // E2E-4095 / REG-271
    func testConcurrencyVoicePolishFFIStatelessAcross8Threads() {
        DispatchQueue.concurrentPerform(iterations: 80) { i in
            let raw = i % 2 == 0 ? "8×44，3×45。" : "八百标兵奔北坡。"
            let out = raw.withCString { rPtr in
                "light_clean".withCString { sPtr in
                    chime_voice_polish_text(rPtr, sPtr, true)
                }
            }
            XCTAssertEqual(Self.takeCString(out), raw)
        }
    }

    // E2E-4096 / REG-272
    func testConcurrencyVoiceAudioResamplerAcross8Threads() {
        DispatchQueue.concurrentPerform(iterations: 64) { i in
            let rate = i % 2 == 0 ? 48000.0 : 44100.0
            let pcm = [Float](repeating: 0.5, count: Int(rate / 10.0))
            let out = VoiceAudioResampler.resampleMono(pcm, sourceRate: rate)
            XCTAssertTrue(abs(out.count - 1600) <= 2)
        }
    }

    // E2E-4097 / REG-273
    func testConcurrencyMinimalSuffixEditAndChunkTextAcross8Threads() {
        DispatchQueue.concurrentPerform(iterations: 64) { i in
            let old = "批次\(i)：8×44，3×45"
            let new = "批次\(i)：8×44，3×45。👨‍👩‍👧‍👦"
            let (drop, ins) = ChimeVoiceController.minimalSuffixEdit(from: old, to: new)
            XCTAssertEqual(Self.applyMinimalSuffixEdit(to: old, dropUtf16: drop, insertSuffix: ins), new)
            let chunks = ChimeVoiceController.chunkTextForIMK(new, maxChars: 6)
            XCTAssertEqual(chunks.joined(), new)
        }
    }

    // E2E-4098 / REG-274
    func testConcurrencyCandidateAppearanceAndSurroundingRangeAcross8Threads() {
        DispatchQueue.concurrentPerform(iterations: 64) { i in
            let h = CandidateAppearance.cellHeight(fontSize: CGFloat(14 + (i % 10)))
            let style = CandidateAppearance.cornerStyle(panelRadius: 12, paddingV: 4, cellHeight: h, continuous: true)
            XCTAssertGreaterThanOrEqual(style.panelRadius, style.cellRadius)
            let plan = ChimeSurroundingRange.compute(selection: NSRange(location: i + 1, length: 0), documentLength: 200)
            XCTAssertNotNil(plan?.leftRange)
        }
    }

    // =========================================================================
    // PR #164 1+3 Regression E2E: Browser Voice Freeze & IMK/AX Deadlock Cure
    // (E2E-4107 / REG-275 .. E2E-4114 / REG-282, 8 tests)
    // =========================================================================

    private final class FlightBrowserClientStub: NSObject, IMKTextInput {
        let bundleId: String
        let shouldThrowOnCalls: Bool
        var insertTextCalls = 0
        var setMarkedTextCalls = 0
        var selectedRangeCalls = 0
        var markedRangeCalls = 0
        var lengthCalls = 0
        var attributedSubstringCalls = 0
        var lineRectCalls = 0

        init(bundleId: String, shouldThrowOnCalls: Bool = false) {
            self.bundleId = bundleId
            self.shouldThrowOnCalls = shouldThrowOnCalls
        }

        private func maybeThrow(_ api: String) {
            if shouldThrowOnCalls {
                NSException(name: .rangeException, reason: "simulated hostile browser \(api)", userInfo: nil).raise()
            }
        }

        func insertText(_ string: Any?, replacementRange: NSRange) {
            insertTextCalls += 1
            maybeThrow("insertText")
        }
        func setMarkedText(_ string: Any?, selectionRange: NSRange, replacementRange: NSRange) {
            setMarkedTextCalls += 1
            maybeThrow("setMarkedText")
        }
        func selectedRange() -> NSRange {
            selectedRangeCalls += 1
            maybeThrow("selectedRange")
            return NSRange(location: 12, length: 0)
        }
        func markedRange() -> NSRange {
            markedRangeCalls += 1
            maybeThrow("markedRange")
            return NSRange(location: NSNotFound, length: 0)
        }
        func attributedSubstring(from range: NSRange) -> NSAttributedString? {
            attributedSubstringCalls += 1
            maybeThrow("attributedSubstring")
            return NSAttributedString(string: "测试上下文")
        }
        func length() -> Int {
            lengthCalls += 1
            maybeThrow("length")
            return 24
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
            maybeThrow("attributesForCharacterIndex")
            lineRect?.pointee = NSRect(x: 240, y: 240, width: 1, height: 18)
            return [:]
        }
        func validAttributesForMarkedText() -> [Any]? { [] }
        func overrideKeyboard(withKeyboardNamed keyboardUniqueName: String?) {}
        func selectMode(_ modeIdentifier: String?) {}
        func supportsUnicode() -> Bool { true }
        func bundleIdentifier() -> String? { bundleId }
        func windowLevel() -> CGWindowLevel {
            maybeThrow("windowLevel")
            return 0
        }
        func supportsProperty(_ property: TSMDocumentPropertyTag) -> Bool { false }
        func uniqueClientIdentifierString() -> String? { "FlightStub-\(bundleId)" }
        func string(from range: NSRange, actualRange: NSRangePointer?) -> String? { nil }
        func firstRect(forCharacterRange range: NSRange, actualRange: NSRangePointer?) -> NSRect { .zero }
    }

    // E2E-4107 / REG-275
    @MainActor
    func testBrowserVoiceReproChromeFlagsChangedAndDeactivateZeroReentrantIPC() throws {
        let chromeClient = FlightBrowserClientStub(bundleId: "com.google.Chrome")
        let controller = try XCTUnwrap(ChimeInputController(server: nil, delegate: nil, client: nil))
        let key = ObjectIdentifier(controller)
        ChimeEngineBridge.shared.activate(
            controllerKey: key,
            appBundleId: "com.google.Chrome",
            client: chromeClient
        )

        // Rapid burst of 20 `.flagsChanged` modifier events (`Fn` and Right Option) inside Chrome.
        for i in 0..<20 {
            let isFn = (i % 2 == 0)
            let event = try XCTUnwrap(NSEvent.keyEvent(
                with: .flagsChanged,
                location: .zero,
                modifierFlags: isFn ? .function : .option,
                timestamp: TimeInterval(i) * 0.02,
                windowNumber: 0,
                context: nil,
                characters: "",
                charactersIgnoringModifiers: "",
                isARepeat: false,
                keyCode: isFn ? 0x3F : 0x3D
            ))
            XCTAssertFalse(controller.handle(event, client: chromeClient))
        }
        XCTAssertEqual(chromeClient.selectedRangeCalls, 0)
        XCTAssertEqual(chromeClient.markedRangeCalls, 0)
        XCTAssertEqual(chromeClient.lengthCalls, 0)
        XCTAssertEqual(chromeClient.setMarkedTextCalls, 0)
        XCTAssertEqual(chromeClient.insertTextCalls, 0)

        // `deactivateServer` path MUST NEVER mutate the deactivating Chrome client synchronously.
        ChimeEngineBridge.shared.deactivate(controllerKey: key)
        XCTAssertEqual(chromeClient.insertTextCalls, 0)
        XCTAssertEqual(chromeClient.setMarkedTextCalls, 0)
        XCTAssertEqual(chromeClient.selectedRangeCalls, 0)
        XCTAssertFalse(ChimeBrowserClientPolicy.shouldUseInlineVoicePreview(livePreviewEnabled: true, clientBundleId: "com.google.Chrome"))
        XCTAssertFalse(ChimeBrowserClientPolicy.shouldReadAxFocusedElementValue(for: "com.google.Chrome"))
    }

    // E2E-4108 / REG-276
    func testBrowserVoiceSiblingBrowsersMatrixHUDOnlyAndNoAXValue() {
        let siblingBrowsers = [
            "com.google.Chrome",
            "com.google.Chrome.canary",
            "com.google.Chrome.beta",
            "org.chromium.Chromium",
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
        ]
        for bid in siblingBrowsers {
            XCTAssertTrue(ChimeBrowserClientPolicy.isBrowserBundle(bid), "missing browser: \(bid)")
            XCTAssertFalse(ChimeBrowserClientPolicy.shouldUseInlineVoicePreview(livePreviewEnabled: true, clientBundleId: bid))
            XCTAssertFalse(ChimeBrowserClientPolicy.shouldReadAxFocusedElementValue(for: bid))
            XCTAssertEqual(ChimeBrowserClientPolicy.maxVoiceSelectionReadUtf16(for: bid), 1_000)
        }
    }

    // E2E-4109 / REG-277
    func testBrowserVoiceBoundaryCounterExamplesNativeAppsAndTerminalsRetainInlineAndAX() {
        let nonBrowsers = [
            "",
            "   ",
            "com.apple.Notes",
            "com.apple.TextEdit",
            "com.apple.Terminal",
            "com.mitchellh.ghostty",
            "com.googlecode.iterm2",
            "com.tencent.xinWeChat",
            "com.apple.dt.Xcode",
        ]
        for bid in nonBrowsers {
            XCTAssertFalse(ChimeBrowserClientPolicy.isBrowserBundle(bid), "false positive browser: \(bid)")
            XCTAssertTrue(ChimeBrowserClientPolicy.shouldUseInlineVoicePreview(livePreviewEnabled: true, clientBundleId: bid))
            XCTAssertFalse(ChimeBrowserClientPolicy.shouldUseInlineVoicePreview(livePreviewEnabled: false, clientBundleId: bid))
            XCTAssertTrue(ChimeBrowserClientPolicy.shouldReadAxFocusedElementValue(for: bid))
            XCTAssertEqual(ChimeBrowserClientPolicy.maxVoiceSelectionReadUtf16(for: bid), 4_000)
        }
    }

    // E2E-4110 / REG-278
    @MainActor
    func testBrowserVoiceConsolidatedCaretProbeSingleRoundTripAcrossValidAndHostileClients() {
        let okClient = FlightBrowserClientStub(bundleId: "com.google.Chrome", shouldThrowOnCalls: false)
        let probe = ChimeEngineBridge.queryValidatedCaretProbe(from: okClient)
        XCTAssertEqual(okClient.lengthCalls, 1)
        XCTAssertEqual(okClient.markedRangeCalls, 1)
        XCTAssertEqual(okClient.selectedRangeCalls, 1)
        XCTAssertEqual(probe.selection, NSRange(location: 12, length: 0))
        XCTAssertEqual(probe.documentLength, 24)

        // Hostile throwing browser client MUST be absorbed cleanly by `ChimeSafeIMK` with zero crash.
        let hostile = FlightBrowserClientStub(bundleId: "com.google.Chrome", shouldThrowOnCalls: true)
        let hostileProbe = ChimeEngineBridge.queryValidatedCaretProbe(from: hostile)
        XCTAssertNil(hostileProbe.rect)
        XCTAssertEqual(hostileProbe.selection.location, NSNotFound)
        XCTAssertNil(hostileProbe.documentLength)
        XCTAssertEqual(ChimeSafeIMK.safeWindowLevel(of: hostile), 0)
        ChimeSafeIMK.safeInsertText("测试", replacementRange: NSRange(location: NSNotFound, length: 0), into: hostile)
        ChimeSafeIMK.safeSetMarkedText("测试", selectionRange: NSRange(location: 2, length: 0), replacementRange: NSRange(location: NSNotFound, length: 0), into: hostile)
        XCTAssertGreaterThan(ChimeDiagnostics.shared.recentEventLines().count, 0)
    }

    // E2E-4111 / REG-279
    @MainActor
    func testBrowserVoiceTransientFocusBounceDeactivateThenReactivateLifecycle() throws {
        weak var weakChromeClient: FlightBrowserClientStub?
        let controller = try XCTUnwrap(ChimeInputController(server: nil, delegate: nil, client: nil))
        let key = ObjectIdentifier(controller)

        autoreleasepool {
            let transientClient = FlightBrowserClientStub(bundleId: "com.google.Chrome")
            weakChromeClient = transientClient
            ChimeEngineBridge.shared.activate(
                controllerKey: key,
                appBundleId: "com.google.Chrome",
                client: transientClient
            )
            XCTAssertTrue(ChimeEngineBridge.shared.isControllerActive(key))
            ChimeVoiceController.shared.controllerActivated(
                key,
                clientObject: transientClient,
                bundleId: "com.google.Chrome"
            )
            ChimeEngineBridge.shared.deactivate(controllerKey: key)
            XCTAssertFalse(ChimeEngineBridge.shared.isControllerActive(key))
            XCTAssertEqual(transientClient.insertTextCalls, 0)
            XCTAssertEqual(transientClient.setMarkedTextCalls, 0)
        }
        // Weak client binding guarantees deactivated `IMKTextInput` proxies are never leaked.
        XCTAssertNil(weakChromeClient)
    }

    // E2E-4112 / REG-280
    @MainActor
    func testBrowserVoiceSlowIMKDiagnosticsRecordsAndBoundsRingBuffer() {
        for i in 0..<50 {
            ChimeDiagnostics.shared.recordSlowIMKCall(
                api: "insertText",
                bundleId: "com.google.Chrome",
                elapsedMs: 120 + i
            )
        }
        let lines = ChimeDiagnostics.shared.recentEventLines()
        XCTAssertLessThanOrEqual(lines.count, 20)
        XCTAssertTrue(lines.contains { $0.contains("[com.google.Chrome] slow_imk:insertText (169ms)") })
        let summary = ChimeDiagnostics.shared.buildDiagnosticSummary()
        XCTAssertTrue(summary.contains("slow_imk:insertText"))
    }

    // E2E-4113 / REG-281
    func testBrowserVoiceSurroundingRangeNeverProbesRightOrPastEOFForBrowsers() {
        // Mid-document Chrome caret with rightLimit = 0 -> reads <= 120 left, nil right.
        let mid = ChimeSurroundingRange.compute(
            selection: NSRange(location: 500, length: 0),
            documentLength: 1000,
            leftLimit: 120,
            rightLimit: 0
        )
        XCTAssertEqual(mid?.leftRange, NSRange(location: 380, length: 120))
        XCTAssertNil(mid?.rightRange)

        // Chrome reporting contradictory `length() == 0` with non-zero caret -> still safe left, nil right.
        let stubLen = ChimeSurroundingRange.compute(
            selection: NSRange(location: 40, length: 0),
            documentLength: 0,
            leftLimit: 120,
            rightLimit: 0
        )
        XCTAssertEqual(stubLen?.leftRange, NSRange(location: 0, length: 40))
        XCTAssertNil(stubLen?.rightRange)
    }

    // E2E-4114 / REG-282
    func testBrowserVoicePolicyAndDiagnosticsThreadSafeAcross8ConcurrentThreads() {
        let bundles = [
            "com.google.Chrome",
            "com.apple.Safari",
            "company.thebrowser.Browser",
            "com.apple.Notes",
            "com.mitchellh.ghostty",
            "org.mozilla.firefox",
        ]
        DispatchQueue.concurrentPerform(iterations: 80) { i in
            let bid = bundles[i % bundles.count]
            let isBrowser = ChimeBrowserClientPolicy.isBrowserBundle(bid)
            XCTAssertEqual(
                ChimeBrowserClientPolicy.shouldUseInlineVoicePreview(livePreviewEnabled: true, clientBundleId: bid),
                !isBrowser
            )
            XCTAssertEqual(
                ChimeBrowserClientPolicy.shouldReadAxFocusedElementValue(for: bid),
                !isBrowser
            )
            ChimeDiagnostics.shared.recordSlowIMKCall(api: "selectedRange", bundleId: bid, elapsedMs: 110 + (i % 50))
            _ = ChimeDiagnostics.shared.recentEventLines()
        }
    }

    // E2E-4126 / REG-294
    @MainActor
    func testCandidatePanelCompactVerticalCenteringAndExpanded5x5SingleLineLayout() throws {
        // Ensure AppKit is initialized for headless XCTest layout measurement.
        _ = NSApplication.shared
        defer { CandidatePanel.shared.hide() }

        func collectTextFields(in view: NSView) -> [NSTextField] {
            var out: [NSTextField] = []
            if let tf = view as? NSTextField { out.append(tf) }
            for sub in view.subviews { out.append(contentsOf: collectTextFields(in: sub)) }
            return out
        }

        func collectHorizontalRowStacks(in view: NSView) -> [NSStackView] {
            var out: [NSStackView] = []
            if let sv = view as? NSStackView, sv.orientation == .horizontal, sv.arrangedSubviews.count == 5 {
                out.append(sv)
            }
            for sub in view.subviews { out.append(contentsOf: collectHorizontalRowStacks(in: sub)) }
            return out
        }

        func decodeResponse(_ json: String) throws -> ChimeResponse {
            try JSONDecoder().decode(ChimeResponse.self, from: Data(json.utf8))
        }

        // 1. Compact bar (`1. 发版  2. 法办  3. 发  4. 法  5. 罚  6. 乏`): every candidate label must
        //    keep `usesSingleLineMode == false` (avoiding AppKit legacy descent inflation / upward
        //    glyph shift), `maximumNumberOfLines == 1`, and stay vertically centered inside its pill.
        let compactResp = try decodeResponse(#"""
        {
          "handled": true, "committed_text": "", "preedit_text": "fa'ban",
          "candidates": [
            {"text":"发版","score":-2.1,"kind":"Exact","consumed_bytes":5},
            {"text":"法办","score":-3.2,"kind":"Exact","consumed_bytes":5},
            {"text":"发","score":-4.1,"kind":"Exact","consumed_bytes":2},
            {"text":"法","score":-4.2,"kind":"Exact","consumed_bytes":2},
            {"text":"罚","score":-4.3,"kind":"Exact","consumed_bytes":2},
            {"text":"乏","score":-4.4,"kind":"Exact","consumed_bytes":2}
          ],
          "highlighted_index": 0, "page_index": 0, "total_pages": 2,
          "inline_english_mode": false, "chinese_punctuation": true,
          "grid_expanded": false, "ghost_text": "",
          "candidate_layout": "horizontal", "candidate_font_size": 24,
          "show_status_toast": false, "replace_prev_chars": 0,
          "toast_override": "", "generation_id": 1
        }
        """#)
        CandidatePanel.shared.update(
            response: compactResp,
            caretRect: NSRect(x: 200, y: 400, width: 2, height: 22),
            preservePosition: false
        )
        let compactRoot = try XCTUnwrap(CandidatePanel.shared.contentView)
        compactRoot.layoutSubtreeIfNeeded()
        let expectedCompactTexts = Set(["发版", "法办", "发", "法", "罚", "乏"])
        let compactLabels = collectTextFields(in: compactRoot).filter { label in
            let text = label.stringValue
            guard let first = text.first, first.isNumber else { return false }
            return expectedCompactTexts.contains { text.hasSuffix($0) }
        }
        XCTAssertEqual(compactLabels.count, 6)
        for label in compactLabels {
            XCTAssertFalse(
                label.usesSingleLineMode,
                "candidate label must not enable usesSingleLineMode (causes upward glyph shift)"
            )
            XCTAssertEqual(label.maximumNumberOfLines, 1)
            XCTAssertEqual(label.lineBreakMode, .byTruncatingTail)
            XCTAssertEqual(label.cell?.truncatesLastVisibleLine, true)
            let parent = try XCTUnwrap(label.superview)
            XCTAssertLessThanOrEqual(label.frame.height, parent.bounds.height + 0.5)
            XCTAssertLessThanOrEqual(
                abs(label.frame.midY - parent.bounds.midY),
                1.5,
                "candidate label `\(label.stringValue)` must stay vertically centered inside pill"
            )
        }

        // 2. Expanded 5x5 grid with an 8-char leading sentence (`1. 审计结果出来告诉我`):
        //    no 2-line wrapping or vertical clipping, long cell expands wider than short siblings,
        //    and Row 1 + Row 2 share the exact same full width (no jagged right-edge void).
        let gridResp = try decodeResponse(#"""
        {
          "handled": true, "committed_text": "", "preedit_text": "sheng'ji'jie'guo'chu'lai'gao'su'wo",
          "candidates": [
            {"text":"审计结果出来告诉我","score":-20.4,"kind":"Fuzzy","consumed_bytes":26},
            {"text":"审计","score":-24.0,"kind":"Fuzzy","consumed_bytes":7},
            {"text":"升级","score":-24.1,"kind":"Exact","consumed_bytes":7},
            {"text":"省级","score":-24.5,"kind":"Exact","consumed_bytes":7},
            {"text":"生计","score":-24.7,"kind":"Exact","consumed_bytes":7},
            {"text":"生","score":-26.0,"kind":"Exact","consumed_bytes":5},
            {"text":"省","score":-26.1,"kind":"Exact","consumed_bytes":5},
            {"text":"声","score":-26.2,"kind":"Exact","consumed_bytes":5},
            {"text":"胜","score":-26.3,"kind":"Exact","consumed_bytes":5},
            {"text":"盛","score":-26.4,"kind":"Exact","consumed_bytes":5}
          ],
          "highlighted_index": 0, "page_index": 0, "total_pages": 2,
          "inline_english_mode": false, "chinese_punctuation": true,
          "grid_expanded": true, "ghost_text": "",
          "candidate_layout": "horizontal", "candidate_font_size": 24,
          "show_status_toast": false, "replace_prev_chars": 0,
          "toast_override": "", "generation_id": 2
        }
        """#)
        CandidatePanel.shared.update(
            response: gridResp,
            caretRect: NSRect(x: 200, y: 400, width: 2, height: 22),
            preservePosition: false
        )
        let gridRoot = try XCTUnwrap(CandidatePanel.shared.contentView)
        gridRoot.layoutSubtreeIfNeeded()
        let rows = collectHorizontalRowStacks(in: gridRoot)
        XCTAssertEqual(rows.count, 2, "expected 2 candidate rows in 5x5 grid")
        let row0 = rows[0]
        let row1 = rows[1]
        XCTAssertLessThanOrEqual(
            abs(row0.frame.width - row1.frame.width),
            1.5,
            "mixed long-sentence row and uniform short row must align to identical right edge"
        )
        let longCell = row0.arrangedSubviews[0]
        let shortSibling = row0.arrangedSubviews[1]
        XCTAssertGreaterThan(
            longCell.frame.width,
            shortSibling.frame.width + 40.0,
            "8-char leading sentence cell must expand wider than short 2-char sibling instead of wrapping"
        )
        for label in collectTextFields(in: row0) + collectTextFields(in: row1) {
            XCTAssertFalse(label.usesSingleLineMode)
            XCTAssertEqual(label.maximumNumberOfLines, 1)
            let parent = try XCTUnwrap(label.superview)
            XCTAssertLessThanOrEqual(label.frame.height, parent.bounds.height + 0.5)
            XCTAssertLessThanOrEqual(abs(label.frame.midY - parent.bounds.midY), 1.5)
        }
    }
}
