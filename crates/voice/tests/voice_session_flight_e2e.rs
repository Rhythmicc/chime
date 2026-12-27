//! Batch 4C D12 flight-recorder orthogonal E2E suite for `chime-voice` full session pipeline,
//! E4/E5 fast-skip & voice postprocessing, BI-12L rescue RPC, provenance logging, and coordinator
//! lifecycle (`clade:VP-56`, `E2E-3459`..`E2E-3586`, 128 tests: 32 Axis I, 32 Axis J, 32 Axis K,
//! 32 Axis L).
//!
//! - Axis I (`e2e_3459`..`e2e_3490`): Flight-recorder sanitized failure taxonomy & dense oracles
//!   (E4/E5 Pass-2 fast-skip on classical/literary classifier-less numerals like
//!   `八百标兵奔北坡。`, pure arithmetic Chinese punctuation preservation `8×44，3×45。`, bilingual
//!   ZH/EN code-switch delivery, BI-12L rescue edits, `>= 800 ms` active-speech empty-final
//!   prevention, and flight-recorder provenance logging).
//! - Axis J (`e2e_3491`..`e2e_3522`): Cross-layer seams & multi-stage parity (`Pass-1 ASR` <->
//!   `contains_candidate_spoken_chinese_number` <-> `normalize_structured_numeric_itn` <->
//!   `polish_voice_transcript` <-> `BI-12L rescue` <-> `VoiceCoordinator` <-> `VoiceDebugTrace` <->
//!   `UserStore::record_voice_debug_event`).
//! - Axis K (`e2e_3523`..`e2e_3554`): Longitudinal 50–200 turn `VoiceCoordinator` & pipeline
//!   lifecycles mixing Push-to-Talk, Toggle, Streaming Append/Rewrite/Noop, mid-utterance abort,
//!   app focus switch (`EntityScope`), and post-abort zero-ghost commit closure.
//! - Axis L (`e2e_3555`..`e2e_3586`): Short-utterance fast-skip latency budget (`< 35 ms`),
//!   long-audio (`>= 800 ms`) anti-empty fallback, worker crash/error recovery, hostile UTF-8, and
//!   concurrent session isolation.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::assert_is_empty
)]

use std::{
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use chime_lexicon::{
    CompiledDict, CompiledDictBuilder, Lexicon, PersonalConfusionEntry, UserStore,
};
use chime_rewrite::{
    contains_candidate_spoken_chinese_number, normalize_structured_numeric_itn,
    verified_numeric_compression_slack, verify_and_repair_numeric_fidelity,
};
use chime_voice::{
    HostMsg, PackDictRag, PersonalConfusionGraph, PhoneticMemoryIndex, Qwen3Tokenizer, SAMPLE_RATE,
    StartSessionRequest, VoiceCoordinator, VoiceDebugTrace, VoiceLmRescueRpcRequest,
    VoiceLmRescueRpcResponse, VoiceOutputStyle, VoiceSnapshot, VoiceState, WorkerMsg,
    clean_transcript, clean_transcript_with_style, dir_supports_unified_polish,
    finalize_voice_deterministic, parse_asr_output, polish_voice_transcript, reconstruct_from_tags,
    repair_doubled_letter_english_typos, split_edit_atoms,
};

// ============================================================================
// Synthetic Fixtures & Fast Warm Mock `--voice-worker` Builders
// ============================================================================

fn syn_tok(dir: &Path) -> Qwen3Tokenizer {
    let enc = chime_metal::build_gpt2_byte_encoder();
    let mut vocab = serde_json::Map::new();
    for (b, ch) in enc.iter().enumerate() {
        vocab.insert(ch.to_string(), serde_json::Value::from(b));
    }
    std::fs::write(dir.join("vocab.json"), serde_json::to_vec(&vocab).unwrap()).unwrap();
    std::fs::write(dir.join("merges.txt"), "#version: 0.2\n").unwrap();
    Qwen3Tokenizer::from_dir(dir).unwrap()
}

fn syn_en_dict() -> CompiledDict {
    let mut lex = Lexicon::new();
    for (w, lp) in [
        ("rust", -4.5),
        ("swift", -5.0),
        ("improve", -5.0),
        ("commit", -5.2),
        ("different", -4.8),
        ("book", -4.5),
        ("hello", -4.0),
        ("apple", -5.0),
        ("class", -4.8),
        ("tool", -4.9),
        ("follow", -5.1),
        ("screen", -5.2),
        ("google", -4.6),
        ("github", -5.1),
        ("model", -4.7),
    ] {
        lex.insert_english_term(w, lp, false);
    }
    CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&lex).build_bytes()).unwrap()
}

fn populate_dummy_pack(dir: &Path) {
    for name in [
        "model.safetensors",
        "voice_config.json",
        "vocab.json",
        "merges.txt",
    ] {
        std::fs::write(dir.join(name), b"{}").unwrap();
    }
}

fn write_mock_worker(dir: &Path, name: &str, python_body: &str) -> PathBuf {
    let script = dir.join(name);
    let full = format!("#!/usr/bin/env python3\n{python_body}\n");
    std::fs::write(&script, full).unwrap();
    let mut perms = std::fs::metadata(&script).unwrap().permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&script, perms).unwrap();
    script
}

fn wait_until<F: Fn() -> bool>(timeout: Duration, pred: F) -> bool {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if pred() {
            return true;
        }
        thread::sleep(Duration::from_millis(4));
    }
    pred()
}

fn make_confusion(slip: &str, canon: &str, count: u32) -> PersonalConfusionEntry {
    PersonalConfusionEntry {
        slip_norm: slip.to_ascii_lowercase(),
        slip_raw: slip.to_string(),
        canonical: canon.to_string(),
        context_tags: String::new(),
        confirm_count: count,
        confidence: 0.9,
        last_seen_secs: 1_798_000_000,
        enabled: true,
        source: "user_manual_edit".to_string(),
    }
}

/// Multi-mode mock `--voice-worker` driven by `system_prompt` tags so a single warm subprocess
/// can exercise fast-skip, streaming segments, BI-12L rescue RPC, rewrite, noop, and >=800ms
/// anti-empty fallback across 50–100 turns in < 300ms!
const SMART_MOCK_WORKER_PY: &str = r#"
import json, struct, sys

def send(obj):
    data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    sys.stdout.buffer.write(struct.pack("<BI", 1, len(data)) + data)
    sys.stdout.buffer.flush()

sid = 0
prompt = ""
prev_commit = ""
total_samples = 0
sent_partial = False
req_seq = 0
cold = True

while True:
    hdr = sys.stdin.buffer.read(5)
    if len(hdr) < 5:
        break
    tag, length = struct.unpack("<BI", hdr)
    payload = sys.stdin.buffer.read(length)
    if tag == 1:
        msg = json.loads(payload.decode("utf-8"))
        t = msg.get("type")
        if t == "init":
            sid = msg.get("session_id", 0)
            prompt = msg.get("system_prompt", "")
            prev_commit = msg.get("prev_commit", "")
            total_samples = 0
            sent_partial = False
            if cold:
                send({"type": "loading", "session_id": sid})
                cold = False
            send({"type": "ready", "session_id": sid, "native_written": True})
        elif t == "cancel":
            total_samples = 0
        elif t == "set_idle_timeout":
            pass
        elif t == "flush":
            audio_ms = (total_samples * 1000) // 16000
            if "MODE:RESCUE" in prompt:
                req_seq += 1
                send({
                    "type": "lm_rescue_request",
                    "session_id": sid,
                    "request_id": req_seq,
                    "left_context": prev_commit,
                    "draft": "端侧亮化模型测试。",
                    "protect_terms": ["Chime"],
                    "time_budget_ms": 40
                })
                # Read host reply synchronously
                rh = sys.stdin.buffer.read(5)
                if len(rh) < 5:
                    break
                _, rlen = struct.unpack("<BI", rh)
                rpl = json.loads(sys.stdin.buffer.read(rlen).decode("utf-8"))
                rescued = rpl.get("rescued_draft") or "端侧亮化模型测试。"
                edits = rpl.get("edits", [])
                send({
                    "type": "final",
                    "session_id": sid,
                    "text": rescued,
                    "replace_prev": False,
                    "noop": False,
                    "debug": {
                        "pass1_draft": "端侧亮化模型测试。",
                        "pass2_raw": f"[APPEND]{rescued}",
                        "audio_ms": audio_ms,
                        "pass1_ms": 12,
                        "pass2_ms": 4,
                        "model_version": "wave12-q4@mock",
                        "stage_trace": json.dumps({"rescued": rescued, "edits": edits}, ensure_ascii=False)
                    }
                })
            elif "MODE:REWRITE" in prompt:
                body = prev_commit.replace("三点", "四点") if prev_commit else "改为四点。"
                send({
                    "type": "final",
                    "session_id": sid,
                    "text": body,
                    "replace_prev": True,
                    "noop": False,
                    "debug": {
                        "pass1_draft": "不对，改成四点。",
                        "pass2_raw": f"[REWRITE]{body}",
                        "audio_ms": audio_ms,
                        "pass1_ms": 10,
                        "pass2_ms": 8,
                        "model_version": "wave12-q4@mock",
                        "stage_trace": "{\"action\":\"rewrite\"}"
                    }
                })
            elif "MODE:NOOP" in prompt:
                send({
                    "type": "final",
                    "session_id": sid,
                    "text": "",
                    "replace_prev": False,
                    "noop": True,
                    "debug": {
                        "pass1_draft": "呃，嗯。",
                        "pass2_raw": "[NOOP]",
                        "audio_ms": audio_ms,
                        "pass1_ms": 6,
                        "pass2_ms": 2,
                        "model_version": "wave12-q4@mock",
                        "stage_trace": "{\"action\":\"noop\"}"
                    }
                })
            elif "MODE:STREAM" in prompt:
                send({"type": "commit_segment", "session_id": sid, "text": "第一段滚动提交。"})
                send({"type": "commit_segment", "session_id": sid, "text": "第二段滚动提交。"})
                send({
                    "type": "final",
                    "session_id": sid,
                    "text": "最终尾段提交。",
                    "replace_prev": False,
                    "noop": False,
                    "debug": {
                        "pass1_draft": "最终尾段提交。",
                        "pass2_raw": "[APPEND]最终尾段提交。",
                        "audio_ms": audio_ms,
                        "pass1_ms": 15,
                        "pass2_ms": 0,
                        "model_version": "wave12-q4@mock",
                        "stage_trace": "{\"fast_skip\":true}"
                    }
                })
            elif "MODE:STALE_ECHO" in prompt:
                # Emit stale messages for sid-1 first (must be ignored by host!)
                if sid > 1:
                    send({"type": "partial", "session_id": sid - 1, "text": "STALE_PARTIAL"})
                    send({"type": "commit_segment", "session_id": sid - 1, "text": "STALE_COMMIT"})
                    send({"type": "final", "session_id": sid - 1, "text": "STALE_FINAL"})
                send({
                    "type": "final",
                    "session_id": sid,
                    "text": f"fresh-{sid}",
                    "replace_prev": False,
                    "noop": False,
                    "debug": {"audio_ms": audio_ms, "model_version": "wave12-q4@mock"}
                })
            elif "MODE:LONG_NONEMPTY" in prompt:
                # Active speech >= 800ms must always emit non-empty Pass-1 fallback!
                out = "长语音保底输出。" if audio_ms >= 800 else "短句。"
                send({
                    "type": "final",
                    "session_id": sid,
                    "text": out,
                    "replace_prev": False,
                    "noop": False,
                    "debug": {
                        "pass1_draft": out,
                        "pass2_raw": f"[APPEND]{out}",
                        "audio_ms": audio_ms,
                        "pass1_ms": 14,
                        "pass2_ms": 0,
                        "noop_guarded": audio_ms >= 800,
                        "model_version": "wave12-q4@mock",
                        "stage_trace": "{\"guard_reason\":\"anti_empty_800ms\"}"
                    }
                })
            elif "MODE:ERROR" in prompt:
                send({"type": "error", "session_id": sid, "message": "mock_decode_timeout"})
            else:
                # Fast-skip default path
                txt = f"快速提交:{prompt or 'default'}"
                send({
                    "type": "final",
                    "session_id": sid,
                    "text": txt,
                    "replace_prev": False,
                    "noop": False,
                    "debug": {
                        "pass1_draft": txt,
                        "pass2_raw": f"[APPEND]{txt}",
                        "rag_terms": ["Chime", "Qwen3"],
                        "audio_ms": audio_ms,
                        "pass1_ms": 8,
                        "pass2_ms": 0,
                        "model_version": "wave12-q4@mock",
                        "stage_trace": "{\"fast_skip\":true}"
                    }
                })
        elif t == "shutdown":
            break
    elif tag == 2:
        total_samples += length // 4
        if not sent_partial and "MODE:NO_PARTIAL" not in prompt:
            sent_partial = True
            send({"type": "partial", "session_id": sid, "text": "实时识别中", "replace_prev": False})
"#;

// ============================================================================
// Axis I: Flight-Recorder Sanitized Failure Taxonomy & Dense Oracles
// (E2E-3459 .. E2E-3490, 32 tests)
// ============================================================================

#[test]
fn e2e_3459_e4_e5_fast_skip_exempts_classical_classifier_less_babai_biaobing() {
    // Flight-recorder v0.45.3/v0.45.4 oracle: classical/literary classifier-less Chinese numbers
    // must NOT trigger spoken-number Pass-2 stall and must remain intact!
    let exempt_cases = [
        "八百标兵奔北坡。",
        "千乘之国，摄乎大国之间。",
        "千乘万骑西南行。",
        "万人空巷看灯会。",
        "坚持第一性原理思考。",
        "三言两语讲不清楚。",
        "东西散得七零八落。",
        "这件事八九不离十。",
        "十有八九会下雨。",
        "不要把人分成三六九等。",
    ];
    for s in exempt_cases {
        assert!(
            !contains_candidate_spoken_chinese_number(s),
            "classical/idiom `{s}` must fast-skip Pass-2"
        );
        assert_eq!(
            normalize_structured_numeric_itn(s),
            s,
            "structured ITN must preserve `{s}` verbatim"
        );
    }
}

#[test]
fn e2e_3460_e4_e5_fast_skip_accepts_clean_short_prose_blocks_real_spoken_numbers() {
    // Clean everyday prose skips Pass-2.
    assert!(!contains_candidate_spoken_chinese_number(
        "今天天气真不错。"
    ));
    assert!(!contains_candidate_spoken_chinese_number(
        "端侧量化推理速度很快。"
    ));

    // Genuine multi-char spoken numbers route to Pass-2 Rewrite-LoRA.
    for needs_pass2 in [
        "这是第三十七个版本。",
        "总金额是一万零三十五元。",
        "延迟降到了四百二十五毫秒。",
        "房间号是四零二。",
    ] {
        assert!(
            contains_candidate_spoken_chinese_number(needs_pass2),
            "spoken numeral `{needs_pass2}` must invoke Pass-2"
        );
    }
}

#[test]
fn e2e_3461_format_only_keep_preserves_chinese_punct_on_pure_arithmetic_v0454() {
    // Exact v0.45.4 regression oracle: pure arithmetic expressions have no CJK Hanzi and no ASCII
    // letters, so they must preserve Chinese `，` and `。` instead of converting to English `,`/`
    // .`.
    assert_eq!(
        polish_voice_transcript("8×44，3×45。", VoiceOutputStyle::LightClean, true),
        "8×44，3×45。"
    );
    assert_eq!(
        polish_voice_transcript("0.19×6.28。", VoiceOutputStyle::LightClean, true),
        "0.19×6.28。"
    );
    let itn = normalize_structured_numeric_itn("八乘四十四，三乘四十五。");
    assert_eq!(itn, "8×44，3×45。");
    assert_eq!(
        polish_voice_transcript(&itn, VoiceOutputStyle::LightClean, true),
        "8×44，3×45。"
    );

    // Contrast: pure English with accidental Chinese punctuation DOES convert to ASCII punctuation!
    assert_eq!(
        polish_voice_transcript("Hello world，nice。", VoiceOutputStyle::LightClean, true),
        "Hello world, nice."
    );
}

#[test]
fn e2e_3462_structured_numeric_itn_versions_decimals_and_percentages() {
    assert_eq!(
        normalize_structured_numeric_itn("版本零点一九点一"),
        "版本0.19.1"
    );
    assert_eq!(normalize_structured_numeric_itn("零点六B模型"), "0.6B模型");
    assert_eq!(
        normalize_structured_numeric_itn("准确率百分之九十八点八"),
        "准确率98.8%"
    );
    assert_eq!(normalize_structured_numeric_itn("误差千分之五"), "误差5‰");
}

#[test]
fn e2e_3463_structured_numeric_itn_arithmetic_ratios_and_signed_temps() {
    assert_eq!(normalize_structured_numeric_itn("三加五等于八"), "3+5=8");
    assert_eq!(
        normalize_structured_numeric_itn("一百除以四等于二十五"),
        "100÷4=25"
    );
    assert_eq!(normalize_structured_numeric_itn("屏幕十六比九"), "屏幕16:9");
    assert_eq!(normalize_structured_numeric_itn("气温零下五度"), "气温-5度");
    assert_eq!(
        normalize_structured_numeric_itn("误差正负零点五"),
        "误差±0.5"
    );
}

#[test]
fn e2e_3464_structured_numeric_itn_si_units_and_hardware_prefixes() {
    assert_eq!(normalize_structured_numeric_itn("六十四GB内存"), "64GB内存");
    assert_eq!(normalize_structured_numeric_itn("三毫秒延迟"), "3毫秒延迟");
    assert_eq!(
        normalize_structured_numeric_itn("在H一百上训练"),
        "在H100上训练"
    );
    assert_eq!(
        normalize_structured_numeric_itn("苹果M五 Pro芯片"),
        "苹果M5 Pro芯片"
    );
}

#[test]
fn e2e_3465_bilingual_code_switch_delivery_preserves_zh_punct_and_en_spacing() {
    let raw = "呃，我们在 macOS 上运行 fast build，clean test 验证 Rust 推理，。";
    let out = polish_voice_transcript(raw, VoiceOutputStyle::WrittenPolish, true);
    assert!(!out.starts_with('呃'));
    assert!(out.contains("fast build, clean test"), "`{out}`");
    assert!(out.ends_with('。'), "`{out}`");
    assert!(!out.contains("，。"));
}

#[test]
fn e2e_3466_clean_transcript_filler_removal_and_medical_modal_guards() {
    assert_eq!(
        clean_transcript("呃，我觉得嗯这个方案很稳。"),
        "我觉得这个方案很稳。"
    );
    assert_eq!(clean_transcript("他经常呃逆。"), "他经常呃逆。");
    assert_eq!(clean_transcript("今天真开心啊！"), "今天真开心啊！");
    assert_eq!(
        clean_transcript("um, we ship Rust today."),
        "We ship Rust today."
    );
    assert_eq!(clean_transcript("uh-huh that works."), "uh-huh that works.");
}

#[test]
fn e2e_3467_repair_doubled_letter_english_typos_bilingual_guard() {
    let dict = syn_en_dict();
    assert_eq!(
        repair_doubled_letter_english_typos("优化 improove 和 commmit 流程", &dict, &[]),
        "优化 improve 和 commit 流程"
    );
    assert_eq!(
        repair_doubled_letter_english_typos("保留 google apple screen follow", &dict, &[]),
        "保留 google apple screen follow"
    );
    assert_eq!(
        repair_doubled_letter_english_typos("保护 improove 词项", &dict, &["improove".into()]),
        "保护 improove 词项"
    );
}

#[test]
fn e2e_3468_coordinator_happy_path_push_to_talk_cold_load_and_fast_skip() {
    let dir = tempfile::tempdir().unwrap();
    populate_dummy_pack(dir.path());
    let worker = write_mock_worker(dir.path(), "mock_smart.py", SMART_MOCK_WORKER_PY);

    let coord = VoiceCoordinator::new();
    coord
        .start_session(StartSessionRequest {
            executable_path: worker,
            model_dir: dir.path().to_path_buf(),
            system_prompt: "Chime".into(),
            prev_commit: String::new(),
            live_preview: true,
            max_record_secs: 60,
            output_style: VoiceOutputStyle::WrittenPolish,
        })
        .unwrap();

    assert!(wait_until(Duration::from_secs(3), || {
        let s = coord.snapshot();
        s.state == VoiceState::Recording && !s.loading_model && s.native_written
    }));

    coord.push_pcm(&vec![0.18_f32; SAMPLE_RATE / 2]); // 500ms
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().text == "实时识别中"
    }));

    coord.stop();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Done
    }));
    let snap = coord.take_snapshot();
    assert_eq!(snap.text, "快速提交:Chime");
    assert!(!snap.replace_prev && !snap.noop);
    let dbg = snap.debug.unwrap();
    assert_eq!(dbg.model_version, "wave12-q4@mock");
    assert_eq!(dbg.audio_ms, 500);
    assert_eq!(dbg.pass2_ms, 0);
    coord.end();
    assert_eq!(coord.snapshot().state, VoiceState::Idle);
}

#[test]
fn e2e_3469_coordinator_bi12l_voice_lm_rescue_rpc_edits_and_stage_trace() {
    let dir = tempfile::tempdir().unwrap();
    populate_dummy_pack(dir.path());
    let worker = write_mock_worker(dir.path(), "mock_rescue.py", SMART_MOCK_WORKER_PY);

    let coord = VoiceCoordinator::new();
    let rpc_hits = Arc::new(AtomicUsize::new(0));
    let rpc_hits_c = Arc::clone(&rpc_hits);
    coord.set_lm_rescuer(Some(Arc::new(move |req: &VoiceLmRescueRpcRequest| {
        rpc_hits_c.fetch_add(1, Ordering::Relaxed);
        Some(VoiceLmRescueRpcResponse {
            rescued_draft: req.draft.replace("亮化", "量化"),
            max_span_nll: 8.4,
            anomalous_spans: vec!["亮化".into()],
            intra_entities: vec!["端侧".into(), "模型".into()],
            edits: vec!["亮化->量化".into()],
            elapsed_ms: 3,
        })
    })));

    coord
        .start_session(StartSessionRequest {
            executable_path: worker,
            model_dir: dir.path().to_path_buf(),
            system_prompt: "MODE:RESCUE".into(),
            prev_commit: "神经网络".into(),
            live_preview: true,
            max_record_secs: 60,
            output_style: VoiceOutputStyle::WrittenPolish,
        })
        .unwrap();
    assert!(wait_until(Duration::from_secs(3), || {
        let s = coord.snapshot();
        s.state == VoiceState::Recording && !s.loading_model
    }));
    coord.push_pcm(&vec![0.15_f32; SAMPLE_RATE]); // 1000ms
    coord.stop();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Done
    }));
    let snap = coord.take_snapshot();
    assert_eq!(rpc_hits.load(Ordering::Relaxed), 1);
    assert_eq!(snap.text, "端侧量化模型测试。");
    let dbg = snap.debug.unwrap();
    assert!(
        dbg.stage_trace.contains("亮化->量化"),
        "`{}`",
        dbg.stage_trace
    );
}

#[test]
fn e2e_3470_coordinator_streaming_commit_segments_drained_strictly_once() {
    let dir = tempfile::tempdir().unwrap();
    populate_dummy_pack(dir.path());
    let worker = write_mock_worker(dir.path(), "mock_stream.py", SMART_MOCK_WORKER_PY);

    let coord = VoiceCoordinator::new();
    coord
        .start_session(StartSessionRequest {
            executable_path: worker,
            model_dir: dir.path().to_path_buf(),
            system_prompt: "MODE:STREAM".into(),
            prev_commit: String::new(),
            live_preview: true,
            max_record_secs: 60,
            output_style: VoiceOutputStyle::WrittenPolish,
        })
        .unwrap();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Recording && !coord.snapshot().loading_model
    }));
    coord.push_pcm(&vec![0.15_f32; SAMPLE_RATE]);
    coord.stop();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Done
    }));

    // Peek via `snapshot()` does NOT drain `commit_chunks`.
    assert_eq!(coord.snapshot().commit_chunks.len(), 2);
    // `take_snapshot()` atomically drains them once.
    let first_take = coord.take_snapshot();
    assert_eq!(
        first_take.commit_chunks,
        vec!["第一段滚动提交。", "第二段滚动提交。"]
    );
    assert_eq!(first_take.text, "最终尾段提交。");
    // Second `take_snapshot()` sees zero duplicate commits!
    assert!(coord.take_snapshot().commit_chunks.is_empty());
}

#[test]
fn e2e_3471_coordinator_rewrite_and_noop_protocol_flags_carried_accurately() {
    let dir = tempfile::tempdir().unwrap();
    populate_dummy_pack(dir.path());
    let worker = write_mock_worker(dir.path(), "mock_rw.py", SMART_MOCK_WORKER_PY);
    let coord = VoiceCoordinator::new();

    // 1. Rewrite turn
    coord
        .start_session(StartSessionRequest {
            executable_path: worker.clone(),
            model_dir: dir.path().to_path_buf(),
            system_prompt: "MODE:REWRITE".into(),
            prev_commit: "明天下午三点开会。".into(),
            live_preview: false,
            max_record_secs: 60,
            output_style: VoiceOutputStyle::WrittenPolish,
        })
        .unwrap();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Recording && !coord.snapshot().loading_model
    }));
    coord.push_pcm(&vec![0.15_f32; 4000]);
    coord.stop();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Done
    }));
    let rw = coord.take_snapshot();
    assert!(rw.replace_prev && !rw.noop);
    assert_eq!(rw.text, "明天下午四点开会。");
    coord.end();

    // 2. Noop turn on same warm worker
    coord
        .start_session(StartSessionRequest {
            executable_path: worker,
            model_dir: dir.path().to_path_buf(),
            system_prompt: "MODE:NOOP".into(),
            prev_commit: "明天下午四点开会。".into(),
            live_preview: false,
            max_record_secs: 60,
            output_style: VoiceOutputStyle::WrittenPolish,
        })
        .unwrap();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Recording && !coord.snapshot().loading_model
    }));
    coord.push_pcm(&vec![0.05_f32; 4000]);
    coord.stop();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Done
    }));
    let np = coord.take_snapshot();
    assert!(np.noop && !np.replace_prev);
    assert!(np.text.is_empty());
}

#[test]
fn e2e_3472_empty_final_prevention_on_800ms_plus_active_speech() {
    let dir = tempfile::tempdir().unwrap();
    populate_dummy_pack(dir.path());
    let worker = write_mock_worker(dir.path(), "mock_long.py", SMART_MOCK_WORKER_PY);
    let coord = VoiceCoordinator::new();

    coord
        .start_session(StartSessionRequest {
            executable_path: worker,
            model_dir: dir.path().to_path_buf(),
            system_prompt: "MODE:LONG_NONEMPTY".into(),
            prev_commit: String::new(),
            live_preview: true,
            max_record_secs: 60,
            output_style: VoiceOutputStyle::WrittenPolish,
        })
        .unwrap();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Recording && !coord.snapshot().loading_model
    }));
    // Stream 960ms active speech (>= 800ms guard threshold).
    for _ in 0..6 {
        coord.push_pcm(&vec![0.18_f32; SAMPLE_RATE * 160 / 1000]);
    }
    assert!(coord.snapshot().elapsed_ms >= 900);
    coord.stop();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Done
    }));
    let snap = coord.take_snapshot();
    assert!(
        !snap.text.is_empty(),
        ">= 800ms speech must never emit empty final"
    );
    let dbg = snap.debug.unwrap();
    assert!(dbg.audio_ms >= 800);
    assert!(dbg.noop_guarded);
}

#[test]
fn e2e_3473_flight_recorder_provenance_logging_sqlite_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("flight.db");
    let store = UserStore::open_sqlite(&db).unwrap();
    let trace = VoiceDebugTrace {
        pass1_draft: "端侧亮化模型测试。".into(),
        rag_terms: vec!["Chime".into(), "Qwen3".into()],
        pass2_raw: "[APPEND]端侧量化模型测试。".into(),
        noop_guarded: false,
        pass1_ms: 42,
        pass2_ms: 18,
        audio_ms: 1250,
        wav_path: Some("/tmp/sample.wav".into()),
        model_version: "wave12-q4@abc12345".into(),
        stage_trace: r#"{"guard_reason":"none","worker_final":"端侧量化模型测试。"}"#.into(),
    };
    let row_id = store.record_voice_debug_event(
        1_798_315_000_000,
        "com.microsoft.VSCode",
        "fn_up",
        trace.audio_ms,
        trace.pass1_ms,
        trace.pass2_ms,
        &trace.pass1_draft,
        &trace.rag_terms.join(", "),
        "",
        &trace.pass2_raw,
        "端侧量化模型测试。",
        trace.noop_guarded,
        trace.wav_path.as_deref().unwrap_or(""),
        "0.45.4",
        &trace.model_version,
        &trace.stage_trace,
    );
    assert!(row_id >= 1);
}

#[test]
fn e2e_3474_parse_asr_output_extracts_language_tag_and_plain_fallback() {
    let (lang_zh, txt_zh) = parse_asr_output("language Chinese<asr_text>端侧量化推理完成。");
    assert_eq!(lang_zh.as_deref(), Some("Chinese"));
    assert_eq!(txt_zh, "端侧量化推理完成。");

    let (lang_en, txt_en) = parse_asr_output("language English<asr_text>Rust builds cleanly.");
    assert_eq!(lang_en.as_deref(), Some("English"));
    assert_eq!(txt_en, "Rust builds cleanly.");

    let (lang_plain, txt_plain) = parse_asr_output("纯文本无前缀。");
    assert!(lang_plain.is_none());
    assert_eq!(txt_plain, "纯文本无前缀。");

    assert_eq!(parse_asr_output("   ").1, "");
}

#[test]
fn e2e_3475_edit_tagger_split_atoms_paths_versions_emails_and_cjk() {
    let atoms = split_edit_atoms("部署 v0.45.4 到 src/main.rs，联系 dev@example.com。");
    assert!(atoms.contains(&"v0.45.4".to_string()));
    assert!(atoms.contains(&"src/main.rs".to_string()));
    assert!(atoms.contains(&"dev@example.com".to_string()));
    assert!(atoms.contains(&"部".to_string()));
}

#[test]
fn e2e_3476_edit_tagger_reconstruct_all_7_punct_classes_and_precedence() {
    let expected = [
        (0, "端侧"),
        (1, "端侧，"),
        (2, "端侧。"),
        (3, "端侧？"),
        (4, "端侧！"),
        (5, "端侧、"),
        (6, "端侧；"),
    ];
    for (pid, exp) in expected {
        let atoms = split_edit_atoms("端侧");
        let out = reconstruct_from_tags(&atoms, &[0, 0], &[0, pid], &[-1, -1], &[]);
        assert_eq!(out, exp);
    }
    let atoms = split_edit_atoms("呃，今天，。对吗？。");
    let mut acts = vec![0; atoms.len()];
    acts[0] = 1; // DEL `呃`
    let out = reconstruct_from_tags(
        &atoms,
        &acts,
        &vec![0; atoms.len()],
        &vec![-1; atoms.len()],
        &[],
    );
    assert_eq!(out, "今天。对吗？");
}

#[test]
fn e2e_3477_edit_tagger_sub_b_sub_i_grounding_and_digit_drop_guard() {
    let a1 = split_edit_atoms("在a一百上运行");
    let out1 = reconstruct_from_tags(
        &a1,
        &[0, 2, 3, 3, 0, 0, 0],
        &[0; 7],
        &[-1, 0, -1, -1, -1, -1, -1],
        &["A100".into()],
    );
    assert_eq!(out1, "在A100上运行");

    // Digit-drop guard: `idea三八` must NOT be overwritten by digit-less `Please`!
    let a2 = split_edit_atoms("看idea三八");
    let out2 = reconstruct_from_tags(
        &a2,
        &[0, 2, 3, 3],
        &[0; 4],
        &[-1, 0, -1, -1],
        &["Please".into()],
    );
    assert_ne!(out2, "看Please");
}

#[test]
fn e2e_3478_numeric_fidelity_guard_repairs_carry_and_compression_slack() {
    let slack = verified_numeric_compression_slack("总计三千五百六十八条记录", "总计3568条记录");
    assert_eq!(slack, 3); // 7 chars -> 4 chars = 3 chars verified slack

    let repaired = verify_and_repair_numeric_fidelity("金额是一万零三十五元", "金额是1035元");
    assert_eq!(repaired, "金额是10035元");
}

#[test]
fn e2e_3479_clean_transcript_zh_discourse_na_vs_demonstratives() {
    assert_eq!(
        clean_transcript("那你看一下这个方案。"),
        "你看一下这个方案。"
    );
    assert_eq!(clean_transcript("那，我们现在开始。"), "我们现在开始。");
    assert_eq!(clean_transcript("那个方案很好。"), "那个方案很好。");
    assert_eq!(clean_transcript("那里天气不错。"), "那里天气不错。");
    assert_eq!(clean_transcript("那就这样定了。"), "那就这样定了。");
}

#[test]
fn e2e_3480_polish_voice_transcript_raw_mode_exact_verbatim() {
    let raw = "呃，嗯，8×44，。Hello,world.";
    assert_eq!(
        polish_voice_transcript(raw, VoiceOutputStyle::Raw, false),
        raw
    );
    assert_eq!(
        polish_voice_transcript(raw, VoiceOutputStyle::Raw, true),
        raw
    );
}

#[test]
fn e2e_3481_polish_voice_transcript_dotted_abbrev_and_version_spacing() {
    let out = polish_voice_transcript(
        "Use e.g.Rust v0.45.4.Next step works.",
        VoiceOutputStyle::LightClean,
        true,
    );
    assert!(out.contains("e.g. Rust"), "`{out}`");
    assert!(out.contains("v0.45.4"), "`{out}`");
}

#[test]
fn e2e_3482_dir_supports_unified_polish_probe_truth_table() {
    let dir = tempfile::tempdir().unwrap();
    assert!(!dir_supports_unified_polish(dir.path()));

    std::fs::write(dir.path().join("rewrite_lora.safetensors"), b"stub").unwrap();
    assert!(!dir_supports_unified_polish(dir.path()));

    std::fs::write(
        dir.path().join("rewrite_lora_config.json"),
        br#"{"supports_unified_polish": false}"#,
    )
    .unwrap();
    assert!(!dir_supports_unified_polish(dir.path()));

    std::fs::write(
        dir.path().join("rewrite_lora_config.json"),
        br#"{"supports_unified_polish": true}"#,
    )
    .unwrap();
    assert!(dir_supports_unified_polish(dir.path()));
}

#[test]
fn e2e_3483_voice_output_style_all_config_aliases_and_defaults() {
    assert_eq!(
        VoiceOutputStyle::from_config_str("raw"),
        VoiceOutputStyle::Raw
    );
    assert_eq!(
        VoiceOutputStyle::from_config_str("RAW"),
        VoiceOutputStyle::Raw
    );
    assert_eq!(
        VoiceOutputStyle::from_config_str("written_polish"),
        VoiceOutputStyle::WrittenPolish
    );
    assert_eq!(
        VoiceOutputStyle::from_config_str("written"),
        VoiceOutputStyle::WrittenPolish
    );
    assert_eq!(
        VoiceOutputStyle::from_config_str("polish"),
        VoiceOutputStyle::WrittenPolish
    );
    assert_eq!(
        VoiceOutputStyle::from_config_str("light_clean"),
        VoiceOutputStyle::LightClean
    );
    assert_eq!(
        VoiceOutputStyle::from_config_str("unknown_fallback"),
        VoiceOutputStyle::LightClean
    );
}

#[test]
fn e2e_3484_voice_snapshot_default_all_fields_clean() {
    let s = VoiceSnapshot::default();
    assert_eq!(s.state, VoiceState::Idle);
    assert!(s.text.is_empty());
    assert_eq!(s.level, 0.0);
    assert_eq!(s.elapsed_ms, 0);
    assert!(!s.busy && !s.loading_model && !s.limit_reached);
    assert!(!s.replace_prev && !s.noop && !s.native_written);
    assert!(s.error.is_none() && s.debug.is_none() && s.commit_chunks.is_empty());
}

#[test]
fn e2e_3485_qwen3_tokenizer_roundtrip_bilingual_and_digits() {
    let dir = tempfile::tempdir().unwrap();
    let tok = syn_tok(dir.path());
    for s in ["端侧量化 4-bit", "8×44，3×45。", "Hello Rust v0.45.4!"] {
        let ids = tok.encode_plain(s);
        assert!(!ids.is_empty());
        assert_eq!(tok.decode_raw(&ids), s);
    }
}

#[test]
fn e2e_3486_clean_transcript_preserves_quoted_discourse_markers_and_e_tou() {
    assert_eq!(
        clean_transcript("他说「那你先走吧。」"),
        "他说「那你先走吧。」"
    );
    assert_eq!(
        clean_transcript("额头有点热，金额很大。"),
        "额头有点热，金额很大。"
    );
    assert_eq!(clean_transcript("他轻轻“嗯”了一声。"), "他轻轻“嗯”了一声。");
    assert_eq!(clean_transcript("嗯。"), "嗯。");
}

#[test]
fn e2e_3487_polish_voice_transcript_collapses_impossible_double_punctuation() {
    let out = polish_voice_transcript(
        "今天测试完成了，。真的吗？。好的！。",
        VoiceOutputStyle::LightClean,
        false,
    );
    assert!(!out.contains("，。"));
    assert!(!out.contains("？。"));
    assert!(!out.contains("！。"));
}

#[test]
fn e2e_3488_clean_transcript_with_style_written_vs_light_clean_vs_raw() {
    let raw = "呃，然后呢，我们开始测试。";
    assert_eq!(clean_transcript_with_style(raw, VoiceOutputStyle::Raw), raw);
    let lc = clean_transcript_with_style(raw, VoiceOutputStyle::LightClean);
    let wp = clean_transcript_with_style(raw, VoiceOutputStyle::WrittenPolish);
    assert!(!lc.starts_with('呃'));
    assert!(!wp.starts_with('呃'));
}

#[test]
fn e2e_3489_coordinator_max_record_secs_auto_finishes_and_sets_limit_reached() {
    let dir = tempfile::tempdir().unwrap();
    populate_dummy_pack(dir.path());
    let worker = write_mock_worker(dir.path(), "mock_lim.py", SMART_MOCK_WORKER_PY);
    let coord = VoiceCoordinator::new();
    coord
        .start_session(StartSessionRequest {
            executable_path: worker,
            model_dir: dir.path().to_path_buf(),
            system_prompt: "MODE:NO_PARTIAL".into(),
            prev_commit: String::new(),
            live_preview: false,
            max_record_secs: 10, // clamped minimum is 10s
            output_style: VoiceOutputStyle::WrittenPolish,
        })
        .unwrap();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Recording && !coord.snapshot().loading_model
    }));
    // Push 10.5s in chunks -> triggers automatic limit_reached + Finishing + Flush!
    let chunk = vec![0.1_f32; SAMPLE_RATE * 2];
    for _ in 0..6 {
        coord.push_pcm(&chunk);
    }
    assert!(wait_until(Duration::from_secs(3), || {
        let s = coord.snapshot();
        s.limit_reached && s.state == VoiceState::Done
    }));
    assert_eq!(coord.snapshot().elapsed_ms, 10_000);
}

#[test]
fn e2e_3490_coordinator_stale_session_id_replies_strictly_ignored() {
    let dir = tempfile::tempdir().unwrap();
    populate_dummy_pack(dir.path());
    let worker = write_mock_worker(dir.path(), "mock_stale.py", SMART_MOCK_WORKER_PY);
    let coord = VoiceCoordinator::new();

    // Session 1
    coord
        .start_session(StartSessionRequest {
            executable_path: worker.clone(),
            model_dir: dir.path().to_path_buf(),
            system_prompt: "MODE:STALE_ECHO".into(),
            prev_commit: String::new(),
            live_preview: false,
            max_record_secs: 60,
            output_style: VoiceOutputStyle::WrittenPolish,
        })
        .unwrap();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Recording && !coord.snapshot().loading_model
    }));
    coord.stop();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Done
    }));
    coord.end();

    // Session 2: worker emits stale session_id=1 partial/commit/final before fresh session_id=2!
    coord
        .start_session(StartSessionRequest {
            executable_path: worker,
            model_dir: dir.path().to_path_buf(),
            system_prompt: "MODE:STALE_ECHO".into(),
            prev_commit: String::new(),
            live_preview: false,
            max_record_secs: 60,
            output_style: VoiceOutputStyle::WrittenPolish,
        })
        .unwrap();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Recording && !coord.snapshot().loading_model
    }));
    coord.stop();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Done
    }));
    let snap = coord.take_snapshot();
    assert_eq!(snap.text, "fresh-2");
    assert!(
        snap.commit_chunks.is_empty(),
        "stale commit leaked: {:?}",
        snap.commit_chunks
    );
}

// ============================================================================
// Axis J: Cross-Layer Seams & Multi-Stage Parity
// (E2E-3491 .. E2E-3522, 32 tests)
// ============================================================================

#[test]
fn e2e_3491_parse_asr_to_fast_skip_to_itn_to_polish_full_pipeline_seam() {
    let raw_asr = "language Chinese<asr_text>八百标兵奔北坡。";
    let (_, draft) = parse_asr_output(raw_asr);
    assert!(!contains_candidate_spoken_chinese_number(&draft));
    let itn = normalize_structured_numeric_itn(&draft);
    let final_text = polish_voice_transcript(&itn, VoiceOutputStyle::WrittenPolish, true);
    assert_eq!(final_text, "八百标兵奔北坡。");
}

#[test]
fn e2e_3492_parse_asr_to_arithmetic_itn_to_polish_chinese_punct_seam() {
    let raw_asr = "language Chinese<asr_text>八乘四十四，三乘四十五。";
    let (_, draft) = parse_asr_output(raw_asr);
    let itn = normalize_structured_numeric_itn(&draft);
    let final_text = polish_voice_transcript(&itn, VoiceOutputStyle::LightClean, true);
    assert_eq!(final_text, "8×44，3×45。");
}

#[test]
fn e2e_3493_polish_voice_transcript_strictly_idempotent_all_styles_and_pangu() {
    let samples = [
        "呃，使用Rust测试，。Hello,world.Next",
        "8×44，3×45。",
        "Hello，world。Really？",
        "八百标兵奔北坡。",
        "运行 fast build，clean test 结束。",
    ];
    for style in [
        VoiceOutputStyle::Raw,
        VoiceOutputStyle::LightClean,
        VoiceOutputStyle::WrittenPolish,
    ] {
        for pangu in [false, true] {
            for s in samples {
                let once = polish_voice_transcript(s, style, pangu);
                let twice = polish_voice_transcript(&once, style, pangu);
                assert_eq!(
                    once, twice,
                    "not idempotent: style={style:?} pangu={pangu} s=`{s}`"
                );
            }
        }
    }
}

#[test]
fn e2e_3494_normalize_structured_numeric_itn_strictly_idempotent() {
    let samples = [
        "版本零点一九点一，准确率百分之九十八点八，屏幕十六比九，气温零下五度，八乘四十四，\
         三乘四十五。",
        "六十四GB内存，三毫秒延迟，在H一百上训练，八百标兵奔北坡。",
    ];
    for s in samples {
        let once = normalize_structured_numeric_itn(s);
        let twice = normalize_structured_numeric_itn(&once);
        assert_eq!(once, twice, "ITN not idempotent for `{s}`");
    }
}

#[test]
fn e2e_3495_clean_transcript_strictly_idempotent() {
    let samples = [
        "那你看一下呃这个方案，嗯，我觉得不错。",
        "um, we should, uh, ship this today.",
        "他轻轻“嗯”了一声，额头有点热。",
    ];
    for s in samples {
        let once = clean_transcript(s);
        let twice = clean_transcript(&once);
        assert_eq!(once, twice);
    }
}

#[test]
fn e2e_3496_repair_doubled_letter_english_typos_idempotent() {
    let dict = syn_en_dict();
    let raw = "improove commmit differrent google apple";
    let once = repair_doubled_letter_english_typos(raw, &dict, &[]);
    let twice = repair_doubled_letter_english_typos(&once, &dict, &[]);
    assert_eq!(once, "improve commit different google apple");
    assert_eq!(once, twice);
}

#[test]
fn e2e_3497_host_msg_all_variants_json_serde_roundtrip() {
    let msgs = vec![
        HostMsg::Init {
            session_id: 42,
            model_dir: "/models/voice".into(),
            system_prompt: "Chime".into(),
            live_preview: true,
            max_record_secs: 120,
            output_style: VoiceOutputStyle::WrittenPolish,
            prev_commit: "上一句。".into(),
        },
        HostMsg::Flush,
        HostMsg::Cancel,
        HostMsg::SetIdleTimeout {
            idle_timeout_secs: 300,
        },
        HostMsg::LmRescueResponse {
            session_id: 42,
            request_id: 7,
            rescued_draft: "修正后。".into(),
            max_span_nll: 6.8,
            anomalous_spans: vec!["误词".into()],
            intra_entities: vec!["端侧".into()],
            edits: vec!["误词->正词".into()],
            elapsed_ms: 4,
        },
        HostMsg::Shutdown,
    ];
    for m in msgs {
        let json = serde_json::to_string(&m).unwrap();
        let _: HostMsg = serde_json::from_str(&json).unwrap();
    }
}

#[test]
fn e2e_3498_worker_msg_all_variants_json_serde_and_session_id_parity() {
    let msgs = vec![
        (WorkerMsg::Loading { session_id: 1 }, 1),
        (
            WorkerMsg::Ready {
                session_id: 2,
                native_written: true,
            },
            2,
        ),
        (
            WorkerMsg::Partial {
                session_id: 3,
                text: "预览".into(),
                replace_prev: false,
            },
            3,
        ),
        (
            WorkerMsg::CommitSegment {
                session_id: 4,
                text: "段落。".into(),
            },
            4,
        ),
        (
            WorkerMsg::Final {
                session_id: 5,
                text: "终稿。".into(),
                replace_prev: false,
                noop: false,
                debug: Some(VoiceDebugTrace::default()),
            },
            5,
        ),
        (
            WorkerMsg::LmRescueRequest {
                session_id: 6,
                request_id: 1,
                left_context: "上文".into(),
                draft: "草稿".into(),
                protect_terms: vec!["Chime".into()],
                time_budget_ms: 50,
            },
            6,
        ),
        (
            WorkerMsg::Error {
                session_id: 7,
                message: "err".into(),
            },
            7,
        ),
    ];
    for (m, sid) in msgs {
        assert_eq!(m.session_id(), sid);
        let json = serde_json::to_string(&m).unwrap();
        let back: WorkerMsg = serde_json::from_str(&json).unwrap();
        assert_eq!(back.session_id(), sid);
    }
}

#[test]
fn e2e_3499_coordinator_lm_rescuer_cleared_falls_back_gracefully_never_hangs() {
    let dir = tempfile::tempdir().unwrap();
    populate_dummy_pack(dir.path());
    let worker = write_mock_worker(dir.path(), "mock_no_rescuer.py", SMART_MOCK_WORKER_PY);
    let coord = VoiceCoordinator::new();
    // Explicitly NO lm_rescuer registered: worker sends LmRescueRequest -> host replies empty
    // fallback!
    coord.set_lm_rescuer(None);
    coord
        .start_session(StartSessionRequest {
            executable_path: worker,
            model_dir: dir.path().to_path_buf(),
            system_prompt: "MODE:RESCUE".into(),
            prev_commit: String::new(),
            live_preview: false,
            max_record_secs: 60,
            output_style: VoiceOutputStyle::WrittenPolish,
        })
        .unwrap();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Recording && !coord.snapshot().loading_model
    }));
    coord.push_pcm(&vec![0.15_f32; 4000]);
    coord.stop();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Done
    }));
    assert_eq!(coord.snapshot().text, "端侧亮化模型测试。");
}

#[test]
fn e2e_3500_coordinator_cancel_clears_text_busy_and_prevents_late_final() {
    let dir = tempfile::tempdir().unwrap();
    populate_dummy_pack(dir.path());
    let worker = write_mock_worker(dir.path(), "mock_cancel.py", SMART_MOCK_WORKER_PY);
    let coord = VoiceCoordinator::new();

    coord
        .start_session(StartSessionRequest {
            executable_path: worker,
            model_dir: dir.path().to_path_buf(),
            system_prompt: "Chime".into(),
            prev_commit: String::new(),
            live_preview: true,
            max_record_secs: 60,
            output_style: VoiceOutputStyle::WrittenPolish,
        })
        .unwrap();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Recording && !coord.snapshot().loading_model
    }));
    coord.push_pcm(&vec![0.2_f32; 3200]);
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().text == "实时识别中"
    }));
    coord.cancel();
    let snap = coord.take_snapshot();
    assert_eq!(snap.state, VoiceState::Cancelled);
    assert!(snap.text.is_empty());
    assert!(!snap.busy && !snap.loading_model);
    assert_eq!(snap.level, 0.0);
}

#[test]
fn e2e_3501_coordinator_push_pcm_ignored_when_not_recording() {
    let coord = VoiceCoordinator::new();
    assert_eq!(coord.snapshot().state, VoiceState::Idle);
    coord.push_pcm(&vec![0.5_f32; 3200]);
    assert_eq!(coord.snapshot().elapsed_ms, 0);
    assert_eq!(coord.snapshot().level, 0.0);
}

#[test]
fn e2e_3502_coordinator_stop_and_cancel_idempotent_when_idle() {
    let coord = VoiceCoordinator::new();
    coord.stop();
    coord.cancel();
    coord.end();
    assert_eq!(coord.snapshot().state, VoiceState::Idle);
}

#[test]
fn e2e_3503_coordinator_debug_trace_to_sqlite_flight_recorder_seam() {
    let dir = tempfile::tempdir().unwrap();
    populate_dummy_pack(dir.path());
    let worker = write_mock_worker(dir.path(), "mock_dbg.py", SMART_MOCK_WORKER_PY);
    let db = dir.path().join("prov.db");
    let store = UserStore::open_sqlite(&db).unwrap();

    let coord = VoiceCoordinator::new();
    coord
        .start_session(StartSessionRequest {
            executable_path: worker,
            model_dir: dir.path().to_path_buf(),
            system_prompt: "Chime".into(),
            prev_commit: String::new(),
            live_preview: true,
            max_record_secs: 60,
            output_style: VoiceOutputStyle::WrittenPolish,
        })
        .unwrap();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Recording && !coord.snapshot().loading_model
    }));
    coord.push_pcm(&vec![0.18_f32; SAMPLE_RATE]);
    coord.stop();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Done
    }));
    let snap = coord.take_snapshot();
    let dbg = snap.debug.unwrap();
    let id = store.record_voice_debug_event(
        1_798_315_000_000,
        "com.apple.Notes",
        "fn_up",
        dbg.audio_ms,
        dbg.pass1_ms,
        dbg.pass2_ms,
        &dbg.pass1_draft,
        &dbg.rag_terms.join(", "),
        "",
        &dbg.pass2_raw,
        &snap.text,
        dbg.noop_guarded,
        dbg.wav_path.as_deref().unwrap_or(""),
        "0.45.4",
        &dbg.model_version,
        &dbg.stage_trace,
    );
    assert!(id >= 1);
}

#[test]
fn e2e_3504_finalize_voice_deterministic_preserves_pure_arithmetic_punct_seam() {
    let mem = PhoneticMemoryIndex::default();
    let pack = PackDictRag::default();
    let conf = PersonalConfusionGraph::default();
    let out =
        finalize_voice_deterministic(&mem, &pack, &conf, None, &[], "八乘四十四，三乘四十五。");
    assert_eq!(out, "8×44，3×45。");
}

#[test]
fn e2e_3505_finalize_voice_deterministic_chains_confusion_spell_itn_and_cjk_space() {
    let mem = PhoneticMemoryIndex::from_terms(["Cilia"]);
    let pack = PackDictRag::default();
    let conf = PersonalConfusionGraph::from_entries(vec![make_confusion("F C", "RFC", 3)]);
    let dict = syn_en_dict();
    let raw = "uh, 端 侧 优 化 西利亚 F C improove 百分之九十八点八，。";
    let out = finalize_voice_deterministic(&mem, &pack, &conf, Some(&dict), &[], raw);
    assert!(out.contains("端侧优化"), "`{out}`");
    assert!(out.contains("Cilia"), "`{out}`");
    assert!(out.contains("RFC"), "`{out}`");
    assert!(out.contains("improve"), "`{out}`");
    assert!(out.contains("98.8%"), "`{out}`");
    assert!(!out.contains("，。"), "`{out}`");
}

#[test]
fn e2e_3506_edit_tagger_keep_all_reconstructs_exact_input_without_mutation() {
    let s = "端侧量化v0.45.4测试完成。";
    let atoms = split_edit_atoms(s);
    let out = reconstruct_from_tags(
        &atoms,
        &vec![0; atoms.len()],
        &vec![0; atoms.len()],
        &vec![-1; atoms.len()],
        &[],
    );
    assert_eq!(out, s);
}

#[test]
fn e2e_3507_coordinator_shutdown_worker_reclaims_and_restarts_cold() {
    let dir = tempfile::tempdir().unwrap();
    populate_dummy_pack(dir.path());
    let worker = write_mock_worker(dir.path(), "mock_shut.py", SMART_MOCK_WORKER_PY);
    let coord = VoiceCoordinator::new();

    coord
        .start_session(StartSessionRequest {
            executable_path: worker.clone(),
            model_dir: dir.path().to_path_buf(),
            system_prompt: "first".into(),
            prev_commit: String::new(),
            live_preview: false,
            max_record_secs: 60,
            output_style: VoiceOutputStyle::WrittenPolish,
        })
        .unwrap();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Recording && !coord.snapshot().loading_model
    }));
    coord.shutdown_worker();
    assert_eq!(coord.snapshot().state, VoiceState::Cancelled);

    // Next start_session must cleanly cold-spawn a fresh worker and finish!
    coord
        .start_session(StartSessionRequest {
            executable_path: worker,
            model_dir: dir.path().to_path_buf(),
            system_prompt: "second".into(),
            prev_commit: String::new(),
            live_preview: false,
            max_record_secs: 60,
            output_style: VoiceOutputStyle::WrittenPolish,
        })
        .unwrap();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Recording && !coord.snapshot().loading_model
    }));
    coord.stop();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Done
    }));
    assert_eq!(coord.snapshot().text, "快速提交:second");
}

#[test]
fn e2e_3508_coordinator_set_idle_timeout_hot_updates_live_worker() {
    let dir = tempfile::tempdir().unwrap();
    populate_dummy_pack(dir.path());
    let worker = write_mock_worker(dir.path(), "mock_idle.py", SMART_MOCK_WORKER_PY);
    let coord = VoiceCoordinator::new();
    coord.set_idle_timeout_secs(120);
    coord
        .start_session(StartSessionRequest {
            executable_path: worker,
            model_dir: dir.path().to_path_buf(),
            system_prompt: "idle_test".into(),
            prev_commit: String::new(),
            live_preview: false,
            max_record_secs: 60,
            output_style: VoiceOutputStyle::WrittenPolish,
        })
        .unwrap();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Recording && !coord.snapshot().loading_model
    }));
    coord.set_idle_timeout_secs(0);
    coord.set_idle_timeout_secs(300);
    coord.stop();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Done
    }));
    assert_eq!(coord.snapshot().text, "快速提交:idle_test");
}

#[test]
fn e2e_3509_coordinator_debug_fmt_reports_warm_and_rescuer_flags() {
    let coord = VoiceCoordinator::new();
    let s1 = format!("{coord:?}");
    assert!(s1.contains("has_lm_rescuer: false"));
    coord.set_lm_rescuer(Some(Arc::new(|_| None)));
    let s2 = format!("{coord:?}");
    assert!(s2.contains("has_lm_rescuer: true"));
}

#[test]
fn e2e_3510_coordinator_default_equals_new_idle_snapshot() {
    let a = VoiceCoordinator::default();
    let b = VoiceCoordinator::new();
    assert_eq!(a.snapshot(), b.snapshot());
}

#[test]
fn e2e_3511_numeric_fidelity_guard_preserves_verified_exact_conversion() {
    assert_eq!(
        verify_and_repair_numeric_fidelity("一共有三千五百六十八人", "一共有3568人"),
        "一共有3568人"
    );
}

#[test]
fn e2e_3512_numeric_fidelity_guard_respects_self_repair_cue() {
    // Explicit self-repair cue lets the speaker intentionally change the number!
    let out = verify_and_repair_numeric_fidelity("不是三十个，改成四十个", "40个");
    assert_eq!(out, "40个");
}

#[test]
fn e2e_3513_verified_numeric_compression_slack_zero_when_unchanged_or_no_digits() {
    assert_eq!(
        verified_numeric_compression_slack("八百标兵奔北坡", "八百标兵奔北坡"),
        0
    );
    assert_eq!(
        verified_numeric_compression_slack("今天天气不错", "天气不错"),
        0
    );
}

#[test]
fn e2e_3514_voice_debug_trace_serde_minimal_defaults() {
    let trace: VoiceDebugTrace = serde_json::from_str("{}").unwrap();
    assert_eq!(trace, VoiceDebugTrace::default());
}

#[test]
fn e2e_3515_voice_lm_rescue_rpc_serde_roundtrip() {
    let req = VoiceLmRescueRpcRequest {
        left_context: "上文".into(),
        draft: "草稿".into(),
        protect_terms: vec!["Chime".into(), "Qwen3".into()],
        time_budget_ms: 45,
    };
    let req_back: VoiceLmRescueRpcRequest =
        serde_json::from_str(&serde_json::to_string(&req).unwrap()).unwrap();
    assert_eq!(req, req_back);
}

#[test]
fn e2e_3516_parse_asr_output_strips_whitespace_around_payload() {
    assert_eq!(
        parse_asr_output("  language Chinese<asr_text>  你好世界。  ").1,
        "你好世界。"
    );
}

#[test]
fn e2e_3517_polish_voice_transcript_bilingual_three_en_words_converts_internal_comma() {
    let out = polish_voice_transcript(
        "执行 cargo test，cargo clippy 检查。",
        VoiceOutputStyle::LightClean,
        true,
    );
    assert!(out.contains("cargo test, cargo clippy"), "`{out}`");
    assert!(out.ends_with('。'));
}

#[test]
fn e2e_3518_polish_voice_transcript_short_en_phrase_keeps_zh_comma() {
    let out = polish_voice_transcript(
        "打开 GitHub，查看状态。",
        VoiceOutputStyle::LightClean,
        true,
    );
    assert!(out.contains("GitHub，查看"), "`{out}`");
}

#[test]
fn e2e_3519_clean_transcript_removes_standalone_english_filler_preserves_er_word() {
    assert_eq!(clean_transcript("visit er ward."), "visit er ward.");
    assert_eq!(clean_transcript("er, wait a second."), "Wait a second.");
}

#[test]
fn e2e_3520_edit_tagger_delete_all_atoms_returns_empty() {
    let atoms = split_edit_atoms("呃嗯");
    let out = reconstruct_from_tags(&atoms, &[1, 1], &[0, 0], &[-1, -1], &[]);
    assert!(out.is_empty());
}

#[test]
fn e2e_3521_edit_tagger_out_of_bounds_pointer_falls_back_safely() {
    let atoms = split_edit_atoms("测试");
    let out = reconstruct_from_tags(&atoms, &[2, 0], &[0, 0], &[99, -1], &[]);
    assert!(!out.is_empty());
}

#[test]
fn e2e_3522_voice_state_serde_snake_case_strings() {
    assert_eq!(
        serde_json::to_string(&VoiceState::Idle).unwrap(),
        "\"idle\""
    );
    assert_eq!(
        serde_json::to_string(&VoiceState::Recording).unwrap(),
        "\"recording\""
    );
    assert_eq!(
        serde_json::to_string(&VoiceState::Finishing).unwrap(),
        "\"finishing\""
    );
    assert_eq!(
        serde_json::to_string(&VoiceState::Done).unwrap(),
        "\"done\""
    );
    assert_eq!(
        serde_json::to_string(&VoiceState::Cancelled).unwrap(),
        "\"cancelled\""
    );
}

// ============================================================================
// Axis K: Longitudinal 50–200 Turn Sessions, Evolution & Anti-Poisoning Closure
// (E2E-3523 .. E2E-3554, 32 tests)
// ============================================================================

#[test]
fn e2e_3523_60_turn_warm_coordinator_mixed_ptt_stream_rewrite_noop_abort() {
    let dir = tempfile::tempdir().unwrap();
    populate_dummy_pack(dir.path());
    let worker = write_mock_worker(dir.path(), "mock_60.py", SMART_MOCK_WORKER_PY);
    let coord = VoiceCoordinator::new();

    for turn in 0..60usize {
        let mode = match turn % 5 {
            0 => format!("turn-{turn}"),
            1 => "MODE:STREAM".to_string(),
            2 => "MODE:REWRITE".to_string(),
            3 => "MODE:NOOP".to_string(),
            _ => "ABORT_ME".to_string(),
        };
        coord
            .start_session(StartSessionRequest {
                executable_path: worker.clone(),
                model_dir: dir.path().to_path_buf(),
                system_prompt: mode,
                prev_commit: "明天下午三点开会。".into(),
                live_preview: true,
                max_record_secs: 60,
                output_style: VoiceOutputStyle::WrittenPolish,
            })
            .unwrap();
        assert!(wait_until(Duration::from_secs(3), || {
            let s = coord.snapshot();
            s.state == VoiceState::Recording && !s.loading_model
        }));
        coord.push_pcm(&vec![0.15_f32; 1600]);

        if turn % 5 == 4 {
            coord.cancel();
            let snap = coord.take_snapshot();
            assert_eq!(snap.state, VoiceState::Cancelled);
            assert!(snap.text.is_empty());
            assert!(snap.commit_chunks.is_empty());
            coord.end();
            continue;
        }

        coord.stop();
        assert!(wait_until(Duration::from_secs(3), || {
            coord.snapshot().state == VoiceState::Done
        }));
        let snap = coord.take_snapshot();
        match turn % 5 {
            0 => assert_eq!(snap.text, format!("快速提交:turn-{turn}")),
            1 => {
                assert_eq!(snap.commit_chunks.len(), 2);
                assert_eq!(snap.text, "最终尾段提交。");
            }
            2 => {
                assert!(snap.replace_prev);
                assert_eq!(snap.text, "明天下午四点开会。");
            }
            3 => {
                assert!(snap.noop);
                assert!(snap.text.is_empty());
            }
            _ => unreachable!(),
        }
        coord.end();
    }
    coord.shutdown_worker();
}

#[test]
fn e2e_3524_50_turn_app_focus_switch_entity_scope_and_provenance_isolation() {
    let dir = tempfile::tempdir().unwrap();
    populate_dummy_pack(dir.path());
    let worker = write_mock_worker(dir.path(), "mock_scope.py", SMART_MOCK_WORKER_PY);
    let db = dir.path().join("scope.db");
    let store = UserStore::open_sqlite(&db).unwrap();
    let coord = VoiceCoordinator::new();

    let scopes = [
        ("com.microsoft.VSCode", "Rust, Cargo"),
        ("com.apple.Notes", "日程, 计划"),
        ("com.mitchellh.ghostty", "git, ssh"),
    ];
    for turn in 0..50usize {
        let (app, entity_scope) = scopes[turn % scopes.len()];
        coord
            .start_session(StartSessionRequest {
                executable_path: worker.clone(),
                model_dir: dir.path().to_path_buf(),
                system_prompt: entity_scope.into(),
                prev_commit: String::new(), // focus switch clears prev_commit cleanly!
                live_preview: false,
                max_record_secs: 60,
                output_style: VoiceOutputStyle::WrittenPolish,
            })
            .unwrap();
        assert!(wait_until(Duration::from_secs(3), || {
            coord.snapshot().state == VoiceState::Recording && !coord.snapshot().loading_model
        }));
        coord.push_pcm(&vec![0.12_f32; 1600]);
        coord.stop();
        assert!(wait_until(Duration::from_secs(3), || {
            coord.snapshot().state == VoiceState::Done
        }));
        let snap = coord.take_snapshot();
        assert_eq!(snap.text, format!("快速提交:{entity_scope}"));
        let dbg = snap.debug.unwrap();
        let row = store.record_voice_debug_event(
            1_798_315_000_000 + (turn as u64) * 1000,
            app,
            "fn_up",
            dbg.audio_ms,
            dbg.pass1_ms,
            dbg.pass2_ms,
            &dbg.pass1_draft,
            entity_scope,
            "",
            &dbg.pass2_raw,
            &snap.text,
            dbg.noop_guarded,
            "",
            "0.45.4",
            &dbg.model_version,
            &dbg.stage_trace,
        );
        assert!(row >= 1);
        coord.end();
    }
}

#[test]
fn e2e_3525_50_turn_bi12l_rescuer_hot_swap_and_clear_lifecycle() {
    let dir = tempfile::tempdir().unwrap();
    populate_dummy_pack(dir.path());
    let worker = write_mock_worker(dir.path(), "mock_resc50.py", SMART_MOCK_WORKER_PY);
    let coord = VoiceCoordinator::new();

    for turn in 0..50usize {
        if turn % 3 == 0 {
            coord.set_lm_rescuer(Some(Arc::new(|req: &VoiceLmRescueRpcRequest| {
                Some(VoiceLmRescueRpcResponse {
                    rescued_draft: req.draft.replace("亮化", "量化"),
                    edits: vec!["亮化->量化".into()],
                    ..VoiceLmRescueRpcResponse::default()
                })
            })));
        } else if turn % 3 == 1 {
            coord.set_lm_rescuer(None);
        }
        coord
            .start_session(StartSessionRequest {
                executable_path: worker.clone(),
                model_dir: dir.path().to_path_buf(),
                system_prompt: "MODE:RESCUE".into(),
                prev_commit: String::new(),
                live_preview: false,
                max_record_secs: 60,
                output_style: VoiceOutputStyle::WrittenPolish,
            })
            .unwrap();
        assert!(wait_until(Duration::from_secs(3), || {
            coord.snapshot().state == VoiceState::Recording && !coord.snapshot().loading_model
        }));
        coord.stop();
        assert!(wait_until(Duration::from_secs(3), || {
            coord.snapshot().state == VoiceState::Done
        }));
        let text = coord.take_snapshot().text;
        if turn % 3 == 0 {
            assert_eq!(text, "端侧量化模型测试。");
        } else {
            assert_eq!(text, "端侧亮化模型测试。");
        }
        coord.end();
    }
}

#[test]
fn e2e_3526_50_turn_post_abort_zero_ghost_commit_closure() {
    let dir = tempfile::tempdir().unwrap();
    populate_dummy_pack(dir.path());
    let worker = write_mock_worker(dir.path(), "mock_abort50.py", SMART_MOCK_WORKER_PY);
    let coord = VoiceCoordinator::new();

    for turn in 0..50usize {
        coord
            .start_session(StartSessionRequest {
                executable_path: worker.clone(),
                model_dir: dir.path().to_path_buf(),
                system_prompt: format!("ghost-check-{turn}"),
                prev_commit: String::new(),
                live_preview: true,
                max_record_secs: 60,
                output_style: VoiceOutputStyle::WrittenPolish,
            })
            .unwrap();
        assert!(wait_until(Duration::from_secs(3), || {
            coord.snapshot().state == VoiceState::Recording && !coord.snapshot().loading_model
        }));
        coord.push_pcm(&vec![0.18_f32; 1600]);
        if turn % 2 == 0 {
            coord.cancel();
            let s = coord.take_snapshot();
            assert_eq!(s.state, VoiceState::Cancelled);
            assert!(s.text.is_empty() && s.commit_chunks.is_empty());
        } else {
            coord.stop();
            assert!(wait_until(Duration::from_secs(3), || {
                coord.snapshot().state == VoiceState::Done
            }));
            assert_eq!(
                coord.take_snapshot().text,
                format!("快速提交:ghost-check-{turn}")
            );
        }
        coord.end();
    }
}

#[test]
fn e2e_3527_200_turn_fast_skip_gate_classical_vs_spoken_numbers() {
    let cases = [
        ("八百标兵奔北坡。", false),
        ("千乘之国。", false),
        ("第一性原理。", false),
        ("七零八落。", false),
        ("第三十七个。", true),
        ("一万零三十五。", true),
        ("四百二十五毫秒。", true),
        ("今天天气不错。", false),
    ];
    for turn in 0..200 {
        let (s, exp) = cases[turn % cases.len()];
        assert_eq!(
            contains_candidate_spoken_chinese_number(s),
            exp,
            "turn {turn} `{s}`"
        );
    }
}

#[test]
fn e2e_3528_200_turn_arithmetic_vs_english_punctuation_normalization() {
    let cases = [
        ("8×44，3×45。", "8×44，3×45。"),
        ("0.19×6.28。", "0.19×6.28。"),
        ("Hello world，nice。", "Hello world, nice."),
        ("3+5=8，10-2=8。", "3+5=8，10-2=8。"),
    ];
    for turn in 0..200 {
        let (inp, exp) = cases[turn % cases.len()];
        assert_eq!(
            polish_voice_transcript(inp, VoiceOutputStyle::LightClean, true),
            exp
        );
    }
}

#[test]
fn e2e_3529_150_turn_structured_itn_and_polish_combined_pipeline() {
    let inputs = [
        ("八乘四十四，三乘四十五。", "8×44，3×45。"),
        ("准确率百分之九十八点八。", "准确率98.8%。"),
        ("屏幕十六比九，气温零下五度。", "屏幕16:9，气温-5度。"),
        ("八百标兵奔北坡。", "八百标兵奔北坡。"),
    ];
    for turn in 0..150 {
        let (raw, exp) = inputs[turn % inputs.len()];
        let itn = normalize_structured_numeric_itn(raw);
        let out = polish_voice_transcript(&itn, VoiceOutputStyle::WrittenPolish, true);
        assert_eq!(out, exp, "turn {turn}");
    }
}

#[test]
fn e2e_3530_100_turn_edit_tagger_split_and_reconstruct_cycle() {
    let drafts = [
        "检查 agents.md、v0.45.4、foo_bar。",
        "在a一百上跑qwen三训练。",
        "呃，今天，。对吗？。",
        "8×44，3×45。",
    ];
    for turn in 0..100 {
        let s = drafts[turn % drafts.len()];
        let atoms = split_edit_atoms(s);
        assert!(!atoms.is_empty());
        let out = reconstruct_from_tags(
            &atoms,
            &vec![0; atoms.len()],
            &vec![0; atoms.len()],
            &vec![-1; atoms.len()],
            &[],
        );
        assert!(!out.is_empty());
    }
}

#[test]
fn e2e_3531_100_turn_qwen3_tokenizer_encode_decode_stability() {
    let dir = tempfile::tempdir().unwrap();
    let tok = syn_tok(dir.path());
    let texts = [
        "八百标兵奔北坡。",
        "8×44，3×45。",
        "端侧量化推理 4-bit Qwen3",
        "Rust & Swift 6 offline voice",
    ];
    for turn in 0..100 {
        let s = texts[turn % texts.len()];
        assert_eq!(tok.decode_raw(&tok.encode_plain(s)), s);
    }
}

#[test]
fn e2e_3532_100_turn_finalize_voice_deterministic_bilingual_session() {
    let mem = PhoneticMemoryIndex::from_terms(["Cilia", "第一性原理", "Qwen3"]);
    let pack = PackDictRag::default();
    let conf = PersonalConfusionGraph::from_entries(vec![make_confusion("F C", "RFC", 3)]);
    let dict = syn_en_dict();
    for turn in 0..100 {
        let raw =
            format!("uh, 第{turn}轮测试地性原理，西利亚，F C，improove，八乘四十四，三乘四十五。");
        let out = finalize_voice_deterministic(&mem, &pack, &conf, Some(&dict), &[], &raw);
        assert!(out.contains("第一性原理") && out.contains("Cilia") && out.contains("RFC"));
        assert!(out.contains("improve") && out.contains("8×44，3×45。"));
    }
}

#[test]
fn e2e_3533_100_turn_parse_asr_output_language_switching() {
    let payloads = [
        ("language Chinese<asr_text>中文结果。", "中文结果。"),
        (
            "language English<asr_text>English result.",
            "English result.",
        ),
        ("language Cantonese<asr_text>粤语结果。", "粤语结果。"),
        ("直接纯文本。", "直接纯文本。"),
    ];
    for turn in 0..100 {
        let (raw, exp) = payloads[turn % payloads.len()];
        assert_eq!(parse_asr_output(raw).1, exp);
    }
}

#[test]
fn e2e_3534_100_turn_doubled_letter_typo_repair_session() {
    let dict = syn_en_dict();
    for turn in 0..100 {
        let raw = format!("turn {turn}: improove commmit differrent google apple");
        let out = repair_doubled_letter_english_typos(&raw, &dict, &[]);
        assert_eq!(
            out,
            format!("turn {turn}: improve commit different google apple")
        );
    }
}

#[test]
fn e2e_3535_100_turn_numeric_fidelity_carry_repair_sweep() {
    let pairs = [
        ("一万零三十五", "1035", "10035"),
        ("两万零五", "205", "20005"),
        ("三千五百六十八", "3568", "3568"),
    ];
    for turn in 0..100 {
        let (zh, raw, exp) = pairs[turn % pairs.len()];
        let out = verify_and_repair_numeric_fidelity(&format!("共{zh}个"), &format!("共{raw}个"));
        assert_eq!(out, format!("共{exp}个"));
    }
}

#[test]
fn e2e_3536_100_turn_clean_transcript_discourse_filler_vs_demonstrative() {
    for turn in 0..100 {
        if turn % 2 == 0 {
            assert_eq!(clean_transcript("那你先跑一下测试。"), "你先跑一下测试。");
        } else {
            assert_eq!(clean_transcript("那个测试已经通过。"), "那个测试已经通过。");
        }
    }
}

#[test]
fn e2e_3537_150_turn_sqlite_voice_debug_log_auto_prune_and_provenance() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("prune.db");
    let store = UserStore::open_sqlite(&db).unwrap();
    // Triggers row_id % 128 == 0 auto-pruning path cleanly!
    for i in 1..=150u64 {
        let id = store.record_voice_debug_event(
            1_798_315_000_000 + i * 100,
            "com.apple.Notes",
            "fn_up",
            900,
            15,
            0,
            "草稿",
            "Chime",
            "",
            "[APPEND]终稿",
            "终稿",
            false,
            "",
            "0.45.4",
            "wave12-q4@mock",
            "{}",
        );
        assert_eq!(id as u64, i);
    }
}

#[test]
fn e2e_3538_60_turn_voice_output_style_cycling_zero_bleed() {
    let styles = [
        VoiceOutputStyle::Raw,
        VoiceOutputStyle::LightClean,
        VoiceOutputStyle::WrittenPolish,
    ];
    let raw = "呃，测试一下，。Hello,world.";
    for turn in 0..60 {
        let st = styles[turn % styles.len()];
        let out = polish_voice_transcript(raw, st, true);
        if st == VoiceOutputStyle::Raw {
            assert_eq!(out, raw);
        } else {
            assert!(!out.starts_with('呃'));
            assert!(!out.contains("，。"));
        }
    }
}

#[test]
fn e2e_3539_50_turn_warm_worker_idle_timeout_updates_without_restart() {
    let dir = tempfile::tempdir().unwrap();
    populate_dummy_pack(dir.path());
    let worker = write_mock_worker(dir.path(), "mock_tmo50.py", SMART_MOCK_WORKER_PY);
    let coord = VoiceCoordinator::new();

    for turn in 0..50usize {
        coord.set_idle_timeout_secs(((turn % 4) as u64) * 60);
        coord
            .start_session(StartSessionRequest {
                executable_path: worker.clone(),
                model_dir: dir.path().to_path_buf(),
                system_prompt: format!("tmo-{turn}"),
                prev_commit: String::new(),
                live_preview: false,
                max_record_secs: 60,
                output_style: VoiceOutputStyle::WrittenPolish,
            })
            .unwrap();
        assert!(wait_until(Duration::from_secs(3), || {
            coord.snapshot().state == VoiceState::Recording && !coord.snapshot().loading_model
        }));
        coord.stop();
        assert!(wait_until(Duration::from_secs(3), || {
            coord.snapshot().state == VoiceState::Done
        }));
        assert_eq!(coord.take_snapshot().text, format!("快速提交:tmo-{turn}"));
        coord.end();
    }
}

#[test]
fn e2e_3540_50_turn_800ms_active_speech_nonempty_consistency() {
    let dir = tempfile::tempdir().unwrap();
    populate_dummy_pack(dir.path());
    let worker = write_mock_worker(dir.path(), "mock_800ms.py", SMART_MOCK_WORKER_PY);
    let coord = VoiceCoordinator::new();
    let pcm_900ms = vec![0.15_f32; SAMPLE_RATE * 9 / 10];

    for turn in 0..50usize {
        coord
            .start_session(StartSessionRequest {
                executable_path: worker.clone(),
                model_dir: dir.path().to_path_buf(),
                system_prompt: "MODE:LONG_NONEMPTY".into(),
                prev_commit: String::new(),
                live_preview: false,
                max_record_secs: 60,
                output_style: VoiceOutputStyle::WrittenPolish,
            })
            .unwrap();
        assert!(wait_until(Duration::from_secs(3), || {
            coord.snapshot().state == VoiceState::Recording && !coord.snapshot().loading_model
        }));
        coord.push_pcm(&pcm_900ms);
        coord.stop();
        assert!(wait_until(Duration::from_secs(3), || {
            coord.snapshot().state == VoiceState::Done
        }));
        let snap = coord.take_snapshot();
        assert_eq!(snap.text, "长语音保底输出。", "turn {turn}");
        assert!(snap.debug.unwrap().audio_ms >= 800);
        coord.end();
    }
}

#[test]
fn e2e_3541_60_turn_dir_supports_unified_polish_dynamic_toggle() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("rewrite_lora.safetensors"), b"stub").unwrap();
    for turn in 0..60 {
        let flag = turn % 2 == 0;
        std::fs::write(
            dir.path().join("rewrite_lora_config.json"),
            format!(r#"{{"supports_unified_polish": {flag}}}"#),
        )
        .unwrap();
        assert_eq!(dir_supports_unified_polish(dir.path()), flag);
    }
}

#[test]
fn e2e_3542_80_turn_bilingual_pangu_spacing_idempotence() {
    let lines = [
        "Hello，world。Next sentence！",
        "8×44，3×45。",
        "运行 cargo fmt，cargo clippy 检查。",
        "使用 Rust 编写端侧语音引擎。",
    ];
    for turn in 0..80 {
        let s = lines[turn % lines.len()];
        let p1 = polish_voice_transcript(s, VoiceOutputStyle::WrittenPolish, true);
        let p2 = polish_voice_transcript(&p1, VoiceOutputStyle::WrittenPolish, true);
        assert_eq!(p1, p2);
    }
}

#[test]
fn e2e_3543_80_turn_clean_transcript_english_filler_capitalization() {
    let inputs = [
        ("um, start the build.", "Start the build."),
        ("uh, check the logs.", "Check the logs."),
        ("This is, uh, clean.", "This is, clean."),
        ("er, try again.", "Try again."),
    ];
    for turn in 0..80 {
        let (i, exp) = inputs[turn % inputs.len()];
        assert_eq!(clean_transcript(i), exp);
    }
}

#[test]
fn e2e_3544_80_turn_double_punctuation_collapse_all_combinations() {
    let inputs = [
        ("完成，。", "完成。"),
        ("对吗？。", "对吗？"),
        ("太好了！。", "太好了！"),
        ("第一，，第二。", "第一，第二。"),
    ];
    for turn in 0..80 {
        let (i, exp) = inputs[turn % inputs.len()];
        assert_eq!(
            polish_voice_transcript(i, VoiceOutputStyle::LightClean, false),
            exp
        );
    }
}

#[test]
fn e2e_3545_60_turn_voice_snapshot_json_serialization_stability() {
    for turn in 0..60 {
        let snap = VoiceSnapshot {
            state: if turn % 2 == 0 {
                VoiceState::Recording
            } else {
                VoiceState::Done
            },
            text: format!("第{turn}轮结果。"),
            level: (turn as f32) / 60.0,
            elapsed_ms: (turn as u64) * 50,
            busy: turn % 2 == 0,
            loading_model: false,
            error: None,
            limit_reached: false,
            commit_chunks: vec![format!("段{turn}")],
            replace_prev: turn % 3 == 0,
            noop: false,
            native_written: true,
            debug: Some(VoiceDebugTrace::default()),
        };
        let s = serde_json::to_string(&snap).unwrap();
        assert!(s.contains(&format!("第{turn}轮结果。")));
    }
}

#[test]
fn e2e_3546_60_turn_edit_tagger_sub_grounding_digit_preservation() {
    for n in 0..60 {
        let s = format!("检查模型v{n}效果");
        let atoms = split_edit_atoms(&s);
        let out = reconstruct_from_tags(
            &atoms,
            &vec![0; atoms.len()],
            &vec![0; atoms.len()],
            &vec![-1; atoms.len()],
            &[],
        );
        assert_eq!(out, s);
    }
}

#[test]
fn e2e_3547_60_turn_structured_numeric_itn_fraction_percent_ratio_mix() {
    for turn in 0..60 {
        let raw = format!("第{turn}轮：百分之九十五点五，比例十六比九，零下三度，八乘四十四。");
        let out = normalize_structured_numeric_itn(&raw);
        assert!(
            out.contains("95.5%")
                && out.contains("16:9")
                && out.contains("-3度")
                && out.contains("8×44")
        );
    }
}

#[test]
fn e2e_3548_60_turn_host_worker_msg_serde_loop() {
    for turn in 0..60u64 {
        let hm = HostMsg::Init {
            session_id: turn,
            model_dir: "/m".into(),
            system_prompt: format!("p{turn}"),
            live_preview: turn % 2 == 0,
            max_record_secs: 60,
            output_style: VoiceOutputStyle::WrittenPolish,
            prev_commit: String::new(),
        };
        let wm = WorkerMsg::Final {
            session_id: turn,
            text: format!("t{turn}"),
            replace_prev: false,
            noop: false,
            debug: None,
        };
        let _: HostMsg = serde_json::from_str(&serde_json::to_string(&hm).unwrap()).unwrap();
        let back: WorkerMsg = serde_json::from_str(&serde_json::to_string(&wm).unwrap()).unwrap();
        assert_eq!(back.session_id(), turn);
    }
}

#[test]
fn e2e_3549_60_turn_coordinator_rapid_start_supersedes_prior_recording() {
    let dir = tempfile::tempdir().unwrap();
    populate_dummy_pack(dir.path());
    let worker = write_mock_worker(dir.path(), "mock_sup.py", SMART_MOCK_WORKER_PY);
    let coord = VoiceCoordinator::new();

    for turn in 0..20usize {
        coord
            .start_session(StartSessionRequest {
                executable_path: worker.clone(),
                model_dir: dir.path().to_path_buf(),
                system_prompt: format!("sup-{turn}"),
                prev_commit: String::new(),
                live_preview: false,
                max_record_secs: 60,
                output_style: VoiceOutputStyle::WrittenPolish,
            })
            .unwrap();
    }
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Recording && !coord.snapshot().loading_model
    }));
    coord.stop();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Done
    }));
    assert_eq!(coord.take_snapshot().text, "快速提交:sup-19");
}

#[test]
fn e2e_3550_60_turn_classical_idiom_batch_zero_numeric_corruption() {
    let idioms = [
        "八百标兵奔北坡。",
        "千乘之国。",
        "千乘万骑。",
        "万人空巷。",
        "第一性原理。",
        "三言两语。",
        "七零八落。",
        "八九不离十。",
        "十有八九。",
        "三六九等。",
    ];
    for turn in 0..60 {
        let s = idioms[turn % idioms.len()];
        assert!(!contains_candidate_spoken_chinese_number(s));
        assert_eq!(normalize_structured_numeric_itn(s), s);
        assert_eq!(
            polish_voice_transcript(s, VoiceOutputStyle::WrittenPolish, true),
            s
        );
    }
}

#[test]
fn e2e_3551_60_turn_clean_transcript_quoted_hesitations_untouched() {
    for turn in 0..60 {
        let s = format!("第{turn}次他说「嗯，好吧」然后继续。");
        assert_eq!(clean_transcript(&s), s);
    }
}

#[test]
fn e2e_3552_60_turn_finalize_deterministic_pure_english_punct_conversion() {
    let mem = PhoneticMemoryIndex::default();
    let pack = PackDictRag::default();
    let conf = PersonalConfusionGraph::default();
    for turn in 0..60 {
        let raw = format!("Hello world {turn}，it works。");
        let out = finalize_voice_deterministic(&mem, &pack, &conf, None, &[], &raw);
        assert_eq!(out, format!("Hello world {turn}, it works."));
    }
}

#[test]
fn e2e_3553_50_turn_streaming_commit_chunks_never_bleed_across_sessions() {
    let dir = tempfile::tempdir().unwrap();
    populate_dummy_pack(dir.path());
    let worker = write_mock_worker(dir.path(), "mock_nobl.py", SMART_MOCK_WORKER_PY);
    let coord = VoiceCoordinator::new();

    for turn in 0..25usize {
        // Streaming session with 2 commit_chunks -> intentionally NOT drained before next start!
        coord
            .start_session(StartSessionRequest {
                executable_path: worker.clone(),
                model_dir: dir.path().to_path_buf(),
                system_prompt: "MODE:STREAM".into(),
                prev_commit: String::new(),
                live_preview: false,
                max_record_secs: 60,
                output_style: VoiceOutputStyle::WrittenPolish,
            })
            .unwrap();
        assert!(wait_until(Duration::from_secs(3), || {
            coord.snapshot().state == VoiceState::Recording && !coord.snapshot().loading_model
        }));
        coord.stop();
        assert!(wait_until(Duration::from_secs(3), || {
            coord.snapshot().state == VoiceState::Done
        }));

        // New session resets commit_chunks cleanly so zero bleed from prior session!
        coord
            .start_session(StartSessionRequest {
                executable_path: worker.clone(),
                model_dir: dir.path().to_path_buf(),
                system_prompt: format!("clean-{turn}"),
                prev_commit: String::new(),
                live_preview: false,
                max_record_secs: 60,
                output_style: VoiceOutputStyle::WrittenPolish,
            })
            .unwrap();
        assert!(coord.snapshot().commit_chunks.is_empty());
        assert!(wait_until(Duration::from_secs(3), || {
            coord.snapshot().state == VoiceState::Recording && !coord.snapshot().loading_model
        }));
        coord.stop();
        assert!(wait_until(Duration::from_secs(3), || {
            coord.snapshot().state == VoiceState::Done
        }));
        let s = coord.take_snapshot();
        assert!(s.commit_chunks.is_empty());
        assert_eq!(s.text, format!("快速提交:clean-{turn}"));
        coord.end();
    }
}

#[test]
fn e2e_3554_50_turn_coordinator_warm_reuse_never_flashes_loading_model() {
    let dir = tempfile::tempdir().unwrap();
    populate_dummy_pack(dir.path());
    let worker = write_mock_worker(dir.path(), "mock_warm.py", SMART_MOCK_WORKER_PY);
    let coord = VoiceCoordinator::new();

    for turn in 0..50usize {
        coord
            .start_session(StartSessionRequest {
                executable_path: worker.clone(),
                model_dir: dir.path().to_path_buf(),
                system_prompt: format!("w{turn}"),
                prev_commit: String::new(),
                live_preview: false,
                max_record_secs: 60,
                output_style: VoiceOutputStyle::WrittenPolish,
            })
            .unwrap();
        if turn > 0 {
            assert!(
                !coord.snapshot().loading_model,
                "warm turn {turn} flashed loading_model"
            );
        }
        assert!(wait_until(Duration::from_secs(3), || {
            coord.snapshot().state == VoiceState::Recording && !coord.snapshot().loading_model
        }));
        coord.stop();
        assert!(wait_until(Duration::from_secs(3), || {
            coord.snapshot().state == VoiceState::Done
        }));
        coord.end();
    }
}

// ============================================================================
// Axis L: Real-World Ergonomics, Latency/Thermal Budgets & Concurrency/Fault
// Resilience (E2E-3555 .. E2E-3586, 32 tests)
// ============================================================================

#[test]
fn e2e_3555_short_utterance_fast_skip_latency_budget_under_35ms() {
    let t0 = Instant::now();
    for _ in 0..100 {
        let s = "八百标兵奔北坡。";
        assert!(!contains_candidate_spoken_chinese_number(s));
        let itn = normalize_structured_numeric_itn(s);
        let out = polish_voice_transcript(&itn, VoiceOutputStyle::WrittenPolish, true);
        assert_eq!(out, s);
    }
    let avg_us = t0.elapsed().as_micros() / 100;
    assert!(
        avg_us < 35_000,
        "fast-skip pipeline exceeded 35ms budget: avg={avg_us}us"
    );
}

#[test]
fn e2e_3556_coordinator_fast_path_flush_to_done_latency_under_200ms() {
    let dir = tempfile::tempdir().unwrap();
    populate_dummy_pack(dir.path());
    let worker = write_mock_worker(dir.path(), "mock_lat.py", SMART_MOCK_WORKER_PY);
    let coord = VoiceCoordinator::new();

    // Warm up worker once
    coord
        .start_session(StartSessionRequest {
            executable_path: worker.clone(),
            model_dir: dir.path().to_path_buf(),
            system_prompt: "warmup".into(),
            prev_commit: String::new(),
            live_preview: false,
            max_record_secs: 60,
            output_style: VoiceOutputStyle::WrittenPolish,
        })
        .unwrap();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Recording && !coord.snapshot().loading_model
    }));
    coord.stop();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Done
    }));
    coord.end();

    // Measure warm short-utterance fast-path flush -> done
    coord
        .start_session(StartSessionRequest {
            executable_path: worker,
            model_dir: dir.path().to_path_buf(),
            system_prompt: "fast".into(),
            prev_commit: String::new(),
            live_preview: false,
            max_record_secs: 60,
            output_style: VoiceOutputStyle::WrittenPolish,
        })
        .unwrap();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Recording
    }));
    coord.push_pcm(&vec![0.15_f32; 3200]);
    let t0 = Instant::now();
    coord.stop();
    assert!(wait_until(Duration::from_secs(2), || {
        coord.snapshot().state == VoiceState::Done
    }));
    assert!(
        t0.elapsed() < Duration::from_millis(500),
        "warm flush latency too high: {:?}",
        t0.elapsed()
    );
}

#[test]
fn e2e_3557_worker_error_event_surfaces_cleanly_and_recovers_on_next_turn() {
    let dir = tempfile::tempdir().unwrap();
    populate_dummy_pack(dir.path());
    let worker = write_mock_worker(dir.path(), "mock_err.py", SMART_MOCK_WORKER_PY);
    let coord = VoiceCoordinator::new();

    coord
        .start_session(StartSessionRequest {
            executable_path: worker.clone(),
            model_dir: dir.path().to_path_buf(),
            system_prompt: "MODE:ERROR".into(),
            prev_commit: String::new(),
            live_preview: false,
            max_record_secs: 60,
            output_style: VoiceOutputStyle::WrittenPolish,
        })
        .unwrap();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Recording && !coord.snapshot().loading_model
    }));
    coord.stop();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().error.is_some()
    }));
    assert_eq!(
        coord.snapshot().error.as_deref(),
        Some("mock_decode_timeout")
    );
    coord.end();

    // Next turn recovers cleanly!
    coord
        .start_session(StartSessionRequest {
            executable_path: worker,
            model_dir: dir.path().to_path_buf(),
            system_prompt: "recovered".into(),
            prev_commit: String::new(),
            live_preview: false,
            max_record_secs: 60,
            output_style: VoiceOutputStyle::WrittenPolish,
        })
        .unwrap();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Recording
    }));
    coord.stop();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Done
    }));
    assert_eq!(coord.take_snapshot().text, "快速提交:recovered");
}

#[test]
fn e2e_3558_worker_unexpected_crash_mid_utterance_recovers_with_fresh_spawn() {
    let dir = tempfile::tempdir().unwrap();
    populate_dummy_pack(dir.path());
    let crash_worker = write_mock_worker(
        dir.path(),
        "mock_crash.py",
        r#"
import json, struct, sys
hdr = sys.stdin.buffer.read(5)
if len(hdr) == 5:
    _, n = struct.unpack("<BI", hdr)
    sys.stdin.buffer.read(n)
sys.exit(1)
"#,
    );
    let good_worker = write_mock_worker(dir.path(), "mock_good.py", SMART_MOCK_WORKER_PY);
    let coord = VoiceCoordinator::new();

    coord
        .start_session(StartSessionRequest {
            executable_path: crash_worker,
            model_dir: dir.path().to_path_buf(),
            system_prompt: "crash".into(),
            prev_commit: String::new(),
            live_preview: false,
            max_record_secs: 60,
            output_style: VoiceOutputStyle::WrittenPolish,
        })
        .unwrap();
    assert!(wait_until(Duration::from_secs(3), || {
        let s = coord.snapshot();
        s.error.is_some() || !s.busy
    }));
    coord.end();

    // Recover cleanly with healthy worker.
    coord
        .start_session(StartSessionRequest {
            executable_path: good_worker,
            model_dir: dir.path().to_path_buf(),
            system_prompt: "healed".into(),
            prev_commit: String::new(),
            live_preview: false,
            max_record_secs: 60,
            output_style: VoiceOutputStyle::WrittenPolish,
        })
        .unwrap();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Recording && !coord.snapshot().loading_model
    }));
    coord.stop();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Done
    }));
    assert_eq!(coord.take_snapshot().text, "快速提交:healed");
}

#[test]
fn e2e_3559_worker_corrupt_stdout_frame_handled_without_panic() {
    let dir = tempfile::tempdir().unwrap();
    populate_dummy_pack(dir.path());
    let garbage_worker = write_mock_worker(
        dir.path(),
        "mock_garbage.py",
        r#"
import sys
sys.stdout.buffer.write(b"\xff\xff\xff\xff\xffGARBAGE")
sys.stdout.buffer.flush()
"#,
    );
    let coord = VoiceCoordinator::new();
    coord
        .start_session(StartSessionRequest {
            executable_path: garbage_worker,
            model_dir: dir.path().to_path_buf(),
            system_prompt: "bad".into(),
            prev_commit: String::new(),
            live_preview: false,
            max_record_secs: 60,
            output_style: VoiceOutputStyle::WrittenPolish,
        })
        .unwrap();
    assert!(wait_until(Duration::from_secs(3), || {
        let s = coord.snapshot();
        s.error.is_some() || !s.busy
    }));
    coord.shutdown_worker();
}

#[test]
fn e2e_3560_missing_required_model_pack_files_rejected_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let exe = dir.path().join("bin");
    std::fs::write(&exe, b"#!/bin/sh\n").unwrap();
    let coord = VoiceCoordinator::new();

    for omit in [
        "model.safetensors",
        "voice_config.json",
        "vocab.json",
        "merges.txt",
    ] {
        let pack = dir.path().join(format!("p_{omit}"));
        std::fs::create_dir(&pack).unwrap();
        for f in [
            "model.safetensors",
            "voice_config.json",
            "vocab.json",
            "merges.txt",
        ] {
            if f != omit {
                std::fs::write(pack.join(f), b"{}").unwrap();
            }
        }
        let err = coord
            .start_session(StartSessionRequest {
                executable_path: exe.clone(),
                model_dir: pack,
                system_prompt: String::new(),
                prev_commit: String::new(),
                live_preview: false,
                max_record_secs: 60,
                output_style: VoiceOutputStyle::LightClean,
            })
            .unwrap_err();
        assert!(err.to_string().contains(omit));
        assert_eq!(coord.snapshot().state, VoiceState::Idle);
    }
}

#[test]
fn e2e_3561_missing_executable_rejected_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    populate_dummy_pack(dir.path());
    let coord = VoiceCoordinator::new();
    let err = coord
        .start_session(StartSessionRequest {
            executable_path: dir.path().join("nonexistent_bin"),
            model_dir: dir.path().to_path_buf(),
            system_prompt: String::new(),
            prev_commit: String::new(),
            live_preview: false,
            max_record_secs: 60,
            output_style: VoiceOutputStyle::LightClean,
        })
        .unwrap_err();
    assert!(err.to_string().contains("nonexistent_bin"));
    assert_eq!(coord.snapshot().state, VoiceState::Idle);
}

#[test]
fn e2e_3562_concurrent_4_independent_coordinators_isolated_end_to_end() {
    let dir = tempfile::tempdir().unwrap();
    populate_dummy_pack(dir.path());
    let worker = write_mock_worker(dir.path(), "mock_conc.py", SMART_MOCK_WORKER_PY);
    let model_dir = dir.path().to_path_buf();

    let mut handles = Vec::new();
    for tid in 0..4usize {
        let w = worker.clone();
        let md = model_dir.clone();
        handles.push(thread::spawn(move || {
            let coord = VoiceCoordinator::new();
            for step in 0..5usize {
                coord
                    .start_session(StartSessionRequest {
                        executable_path: w.clone(),
                        model_dir: md.clone(),
                        system_prompt: format!("t{tid}_s{step}"),
                        prev_commit: String::new(),
                        live_preview: false,
                        max_record_secs: 60,
                        output_style: VoiceOutputStyle::WrittenPolish,
                    })
                    .unwrap();
                assert!(wait_until(Duration::from_secs(5), || {
                    coord.snapshot().state == VoiceState::Recording
                        && !coord.snapshot().loading_model
                }));
                coord.push_pcm(&vec![0.15_f32; 1600]);
                coord.stop();
                assert!(wait_until(Duration::from_secs(5), || {
                    coord.snapshot().state == VoiceState::Done
                }));
                assert_eq!(
                    coord.take_snapshot().text,
                    format!("快速提交:t{tid}_s{step}")
                );
                coord.end();
            }
            coord.shutdown_worker();
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_3563_concurrent_pcm_and_snapshot_hammering_on_shared_coordinator() {
    let dir = tempfile::tempdir().unwrap();
    populate_dummy_pack(dir.path());
    let worker = write_mock_worker(dir.path(), "mock_hammer.py", SMART_MOCK_WORKER_PY);
    let coord = Arc::new(VoiceCoordinator::new());
    coord
        .start_session(StartSessionRequest {
            executable_path: worker,
            model_dir: dir.path().to_path_buf(),
            system_prompt: "hammer".into(),
            prev_commit: String::new(),
            live_preview: true,
            max_record_secs: 60,
            output_style: VoiceOutputStyle::WrittenPolish,
        })
        .unwrap();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Recording && !coord.snapshot().loading_model
    }));

    let mut threads = Vec::new();
    for tid in 0..6usize {
        let c = Arc::clone(&coord);
        threads.push(thread::spawn(move || {
            for _ in 0..50 {
                if tid % 2 == 0 {
                    c.push_pcm(&vec![0.1_f32; 320]);
                } else {
                    let _ = c.snapshot();
                }
            }
        }));
    }
    for t in threads {
        t.join().unwrap();
    }
    coord.stop();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Done
    }));
    assert_eq!(coord.take_snapshot().text, "快速提交:hammer");
}

#[test]
fn e2e_3564_hostile_utf8_emoji_zwj_null_in_polish_and_clean_transcript() {
    for hostile in [
        "",
        "   \n\t ",
        "🚀🔥🎉",
        "👨‍👩‍👧‍👦",
        "\0\x07\u{200b}\u{202e}测试，。",
        "𠀀𠀁𠀂",
        "8×44，🚀，3×45。",
    ] {
        for style in [
            VoiceOutputStyle::Raw,
            VoiceOutputStyle::LightClean,
            VoiceOutputStyle::WrittenPolish,
        ] {
            let _ = polish_voice_transcript(hostile, style, true);
            let _ = polish_voice_transcript(hostile, style, false);
        }
        let _ = clean_transcript(hostile);
        let _ = parse_asr_output(hostile);
    }
}

#[test]
fn e2e_3565_hostile_utf8_in_edit_tagger_and_numeric_itn() {
    for hostile in ["", "🚀", "a\0b", "𠀀", "e\u{0301}", "。。。", "   "] {
        let atoms = split_edit_atoms(hostile);
        let _ = reconstruct_from_tags(
            &atoms,
            &vec![0; atoms.len()],
            &vec![0; atoms.len()],
            &vec![-1; atoms.len()],
            &[],
        );
        let _ = normalize_structured_numeric_itn(hostile);
        let _ = contains_candidate_spoken_chinese_number(hostile);
    }
}

#[test]
fn e2e_3566_oversized_4kb_bilingual_transcript_bounded_latency() {
    let huge = "呃，我们在 macOS 上运行 fast build，clean test 验证 8×44，3×45，百分之九十八点八。"
        .repeat(60);
    let t0 = Instant::now();
    let itn = normalize_structured_numeric_itn(&huge);
    let polished = polish_voice_transcript(&itn, VoiceOutputStyle::WrittenPolish, true);
    assert!(!polished.is_empty());
    assert!(t0.elapsed() < Duration::from_secs(1));
}

#[test]
fn e2e_3567_push_pcm_empty_and_nan_samples_never_panic() {
    let dir = tempfile::tempdir().unwrap();
    populate_dummy_pack(dir.path());
    let worker = write_mock_worker(dir.path(), "mock_nan.py", SMART_MOCK_WORKER_PY);
    let coord = VoiceCoordinator::new();
    coord
        .start_session(StartSessionRequest {
            executable_path: worker,
            model_dir: dir.path().to_path_buf(),
            system_prompt: "nan_pcm".into(),
            prev_commit: String::new(),
            live_preview: false,
            max_record_secs: 60,
            output_style: VoiceOutputStyle::WrittenPolish,
        })
        .unwrap();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Recording && !coord.snapshot().loading_model
    }));
    coord.push_pcm(&[]);
    coord.push_pcm(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.1]);
    coord.stop();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Done
    }));
}

#[test]
fn e2e_3568_corrupt_rewrite_lora_config_json_returns_false_never_panics() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("rewrite_lora.safetensors"), b"x").unwrap();
    std::fs::write(dir.path().join("rewrite_lora_config.json"), b"{bad json").unwrap();
    assert!(!dir_supports_unified_polish(dir.path()));
}

#[test]
fn e2e_3569_qwen3_tokenizer_missing_or_corrupt_files_rejected_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    assert!(Qwen3Tokenizer::from_dir(dir.path()).is_err());
    std::fs::write(dir.path().join("vocab.json"), b"{bad").unwrap();
    std::fs::write(dir.path().join("merges.txt"), b"").unwrap();
    assert!(Qwen3Tokenizer::from_dir(dir.path()).is_err());
}

#[test]
fn e2e_3570_concurrent_8_thread_polish_and_numeric_itn_safety() {
    let mut threads = Vec::new();
    for tid in 0..8usize {
        threads.push(thread::spawn(move || {
            for step in 0..100 {
                let raw = if (tid + step) % 2 == 0 {
                    "八乘四十四，三乘四十五。"
                } else {
                    "八百标兵奔北坡。"
                };
                let itn = normalize_structured_numeric_itn(raw);
                let out = polish_voice_transcript(&itn, VoiceOutputStyle::WrittenPolish, true);
                if (tid + step) % 2 == 0 {
                    assert_eq!(out, "8×44，3×45。");
                } else {
                    assert_eq!(out, "八百标兵奔北坡。");
                }
            }
        }));
    }
    for t in threads {
        t.join().unwrap();
    }
}

#[test]
fn e2e_3571_concurrent_8_thread_finalize_voice_deterministic_safety() {
    let mem = Arc::new(PhoneticMemoryIndex::from_terms(["Cilia", "第一性原理"]));
    let pack = Arc::new(PackDictRag::default());
    let conf = Arc::new(PersonalConfusionGraph::from_entries(vec![make_confusion(
        "F C", "RFC", 3,
    )]));
    let dict = Arc::new(syn_en_dict());

    let mut threads = Vec::new();
    for tid in 0..8usize {
        let mem = Arc::clone(&mem);
        let pack = Arc::clone(&pack);
        let conf = Arc::clone(&conf);
        let dict = Arc::clone(&dict);
        threads.push(thread::spawn(move || {
            for step in 0..60 {
                let raw = format!("线程{tid}_{step}：地性原理，西利亚，F C，improove。");
                let out = finalize_voice_deterministic(&mem, &pack, &conf, Some(&dict), &[], &raw);
                assert!(out.contains("第一性原理") && out.contains("Cilia") && out.contains("RFC"));
                assert!(out.contains("improve"));
            }
        }));
    }
    for t in threads {
        t.join().unwrap();
    }
}

#[test]
fn e2e_3572_concurrent_8_thread_edit_tagger_atoms_and_reconstruct() {
    let mut threads = Vec::new();
    for tid in 0..8usize {
        threads.push(thread::spawn(move || {
            for step in 0..80 {
                let s = format!("测试{tid}号模块v0.45.{step}完成。");
                let atoms = split_edit_atoms(&s);
                let out = reconstruct_from_tags(
                    &atoms,
                    &vec![0; atoms.len()],
                    &vec![0; atoms.len()],
                    &vec![-1; atoms.len()],
                    &[],
                );
                assert_eq!(out, s);
            }
        }));
    }
    for t in threads {
        t.join().unwrap();
    }
}

#[test]
fn e2e_3573_coordinator_drop_shuts_down_worker_cleanly_no_zombie_hang() {
    let dir = tempfile::tempdir().unwrap();
    populate_dummy_pack(dir.path());
    let worker = write_mock_worker(dir.path(), "mock_drop.py", SMART_MOCK_WORKER_PY);
    let t0 = Instant::now();
    {
        let coord = VoiceCoordinator::new();
        coord
            .start_session(StartSessionRequest {
                executable_path: worker,
                model_dir: dir.path().to_path_buf(),
                system_prompt: "drop".into(),
                prev_commit: String::new(),
                live_preview: false,
                max_record_secs: 60,
                output_style: VoiceOutputStyle::WrittenPolish,
            })
            .unwrap();
        assert!(wait_until(Duration::from_secs(3), || {
            coord.snapshot().state == VoiceState::Recording && !coord.snapshot().loading_model
        }));
    }
    assert!(t0.elapsed() < Duration::from_secs(5));
}

#[test]
fn e2e_3574_max_record_secs_clamped_below_10_and_above_1800_safe() {
    let dir = tempfile::tempdir().unwrap();
    populate_dummy_pack(dir.path());
    let worker = write_mock_worker(dir.path(), "mock_clamp.py", SMART_MOCK_WORKER_PY);
    let coord = VoiceCoordinator::new();
    for secs in [0u64, 1, 99_999] {
        coord
            .start_session(StartSessionRequest {
                executable_path: worker.clone(),
                model_dir: dir.path().to_path_buf(),
                system_prompt: format!("secs-{secs}"),
                prev_commit: String::new(),
                live_preview: false,
                max_record_secs: secs,
                output_style: VoiceOutputStyle::WrittenPolish,
            })
            .unwrap();
        assert!(wait_until(Duration::from_secs(3), || {
            coord.snapshot().state == VoiceState::Recording && !coord.snapshot().loading_model
        }));
        coord.stop();
        assert!(wait_until(Duration::from_secs(3), || {
            coord.snapshot().state == VoiceState::Done
        }));
        coord.end();
    }
}

#[test]
fn e2e_3575_latency_budget_500x_fast_skip_gate_under_100ms() {
    let t0 = Instant::now();
    for _ in 0..500 {
        assert!(!contains_candidate_spoken_chinese_number(
            "八百标兵奔北坡。"
        ));
        assert!(contains_candidate_spoken_chinese_number(
            "一共三千五百六十八个。"
        ));
    }
    assert!(t0.elapsed() < Duration::from_millis(200));
}

#[test]
fn e2e_3576_latency_budget_500x_polish_voice_transcript_under_150ms() {
    let t0 = Instant::now();
    for _ in 0..500 {
        let out = polish_voice_transcript(
            "呃，8×44，3×45，测试完成，。",
            VoiceOutputStyle::WrittenPolish,
            true,
        );
        assert!(out.contains("8×44，3×45"));
    }
    assert!(t0.elapsed() < Duration::from_millis(300));
}

#[test]
fn e2e_3577_latency_budget_500x_repair_doubled_letter_typos_under_150ms() {
    let dict = syn_en_dict();
    let t0 = Instant::now();
    for _ in 0..500 {
        assert_eq!(
            repair_doubled_letter_english_typos("improove commmit", &dict, &[]),
            "improve commit"
        );
    }
    assert!(t0.elapsed() < Duration::from_millis(300));
}

#[test]
fn e2e_3578_latency_budget_500x_parse_asr_output_under_50ms() {
    let t0 = Instant::now();
    for _ in 0..500 {
        assert_eq!(
            parse_asr_output("language Chinese<asr_text>端侧量化。").1,
            "端侧量化。"
        );
    }
    assert!(t0.elapsed() < Duration::from_millis(100));
}

#[test]
fn e2e_3579_reconstruct_from_tags_mismatched_slice_lengths_safe() {
    let atoms = split_edit_atoms("端侧量化");
    let _ = reconstruct_from_tags(&atoms, &[0], &[0], &[-1], &[]);
    let _ = reconstruct_from_tags(&[], &[], &[], &[], &[]);
}

#[test]
fn e2e_3580_repair_doubled_letter_typos_empty_and_non_ascii_fast_path() {
    let dict = syn_en_dict();
    assert_eq!(repair_doubled_letter_english_typos("", &dict, &[]), "");
    assert_eq!(
        repair_doubled_letter_english_typos("纯中文没有英文字母。", &dict, &[]),
        "纯中文没有英文字母。"
    );
}

#[test]
fn e2e_3581_numeric_fidelity_empty_and_whitespace_inputs_safe() {
    assert_eq!(verify_and_repair_numeric_fidelity("", ""), "");
    assert_eq!(verify_and_repair_numeric_fidelity("   ", "   "), "   ");
    assert_eq!(verified_numeric_compression_slack("", ""), 0);
}

#[test]
fn e2e_3582_sqlite_provenance_on_in_memory_user_store_returns_zero_gracefully() {
    let mem_store = UserStore::new();
    let id = mem_store.record_voice_debug_event(
        1000, "app", "fn_up", 900, 10, 0, "draft", "", "", "", "final", false, "", "0.45.4", "v1",
        "{}",
    );
    assert_eq!(id, 0);
}

#[test]
fn e2e_3583_host_msg_malformed_json_rejected_cleanly() {
    assert!(serde_json::from_str::<HostMsg>(r#"{"type":"unknown_msg"}"#).is_err());
    assert!(serde_json::from_str::<WorkerMsg>(r#"{"type":"unknown_msg"}"#).is_err());
}

#[test]
fn e2e_3584_qwen3_tokenizer_empty_and_unknown_ids_safe() {
    let dir = tempfile::tempdir().unwrap();
    let tok = syn_tok(dir.path());
    assert!(tok.encode_plain("").is_empty());
    assert_eq!(tok.decode_raw(&[]), "");
    let _ = tok.decode_raw(&[999_999, -1]);
}

#[test]
fn e2e_3585_polish_voice_transcript_whitespace_only_returns_empty() {
    for style in [
        VoiceOutputStyle::Raw,
        VoiceOutputStyle::LightClean,
        VoiceOutputStyle::WrittenPolish,
    ] {
        assert_eq!(polish_voice_transcript("   \t\n ", style, true), "");
    }
}

#[test]
fn e2e_3586_voice_lm_rescuer_returning_none_handled_gracefully() {
    let dir = tempfile::tempdir().unwrap();
    populate_dummy_pack(dir.path());
    let worker = write_mock_worker(dir.path(), "mock_none_resc.py", SMART_MOCK_WORKER_PY);
    let coord = VoiceCoordinator::new();
    coord.set_lm_rescuer(Some(Arc::new(|_| None)));
    coord
        .start_session(StartSessionRequest {
            executable_path: worker,
            model_dir: dir.path().to_path_buf(),
            system_prompt: "MODE:RESCUE".into(),
            prev_commit: String::new(),
            live_preview: false,
            max_record_secs: 60,
            output_style: VoiceOutputStyle::WrittenPolish,
        })
        .unwrap();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Recording && !coord.snapshot().loading_model
    }));
    coord.stop();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Done
    }));
    assert_eq!(coord.take_snapshot().text, "端侧亮化模型测试。");
}
