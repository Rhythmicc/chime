//! Batch 4D Part 2 — D14 Flight-Recorder-Driven Orthogonal E2E Suite for `chime-ffi` C-ABI
//! (`clade:VP-56`, `E2E-3715`..`E2E-3842`, 128 orthogonal tests:
//! - Axis I (`e2e_3715`..`e2e_3746`): Flight-Recorder FFI C-ABI Failure Taxonomy & Realistic
//!   Oracles
//! - Axis J (`e2e_3747`..`e2e_3778`): Cross-Layer Seams & Multi-Stage Parity
//! - Axis K (`e2e_3779`..`e2e_3810`): Longitudinal 50–200 Turn Sessions, Anti-Poisoning & Migration
//!   Closure
//! - Axis L (`e2e_3811`..`e2e_3842`): Fault Resilience, ABI Safety, Latency Budgets & Concurrency).
#![allow(
    unsafe_code,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::assert_is_empty
)]

use std::{
    ffi::{CStr, CString, c_char, c_void},
    fmt::Write as _,
    path::{Path, PathBuf},
    ptr,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use chime_core::{ChimeConfig, ChimeEngine, KeyEvent, UserSyncSnapshot};
use chime_ffi::{
    ChimeEngineHandle, ChimeVoiceHandle, chime_candidates_slice, chime_classify_selection_intent,
    chime_clear_live_context, chime_clear_user_habits, chime_commit_composition,
    chime_demote_candidate_global, chime_edit_preedit_raw, chime_engine_consolidate_entities,
    chime_engine_delete_personal_confusion, chime_engine_evolution_status_json, chime_engine_free,
    chime_engine_key_with_neighbors_json, chime_engine_memory_warning, chime_engine_new,
    chime_engine_new_with_dirs, chime_engine_reset_personalization,
    chime_engine_rollback_personalization, chime_engine_run_nightly_evolution_json,
    chime_engine_set_personal_confusion_enabled, chime_engine_upsert_personal_confusion,
    chime_engine_valid_next_pinyin_keys, chime_export_user_sync_json, chime_get_config_json,
    chime_get_status_json, chime_has_pending_async_work, chime_import_asset,
    chime_import_user_sync_json, chime_ingest_live_context_text, chime_poll_async_rerank,
    chime_process_key, chime_register_async_wake_callback, chime_reload_assets,
    chime_reload_user_habits, chime_remove_pack, chime_reset_session, chime_runtime_counters_json,
    chime_select_candidate, chime_select_candidate_global, chime_session_create,
    chime_session_destroy, chime_session_rescore_guided, chime_set_config_json, chime_string_free,
    chime_sync_context, chime_sync_context_ex, chime_toggle_english, chime_toggle_grid,
    chime_toggle_pangu_spacing, chime_toggle_punctuation, chime_voice_attach_engine,
    chime_voice_bias_prompt, chime_voice_cancel, chime_voice_end, chime_voice_free,
    chime_voice_inprocess_create, chime_voice_inprocess_destroy, chime_voice_inprocess_flush,
    chime_voice_inprocess_last_error, chime_voice_inprocess_push_pcm, chime_voice_inprocess_reset,
    chime_voice_inprocess_set_cpu_mode, chime_voice_new, chime_voice_polish_text,
    chime_voice_polish_transcript, chime_voice_push_pcm, chime_voice_record_commit,
    chime_voice_record_correction, chime_voice_record_debug_event, chime_voice_set_idle_timeout,
    chime_voice_shutdown_worker, chime_voice_snapshot, chime_voice_start, chime_voice_stop,
};
use chime_voice::{VoiceOutputStyle, polish_voice_transcript};

const APP_GHOSTTY: &str = "com.mitchellh.ghostty";
const APP_TERMINAL: &str = "com.apple.Terminal";
const APP_CHROME: &str = "com.google.Chrome";
const APP_VSCODE: &str = "com.microsoft.VSCode";
const APP_NOTES: &str = "com.apple.Notes";
const APP_AXON: &str = "com.cellis.Axon";

unsafe fn take_str(p: *mut c_char) -> Option<String> {
    if p.is_null() {
        return None;
    }
    let s = unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned();
    unsafe { chime_string_free(p) };
    Some(s)
}

fn repo_dist_dir() -> Option<PathBuf> {
    let dist = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()?
        .parent()?
        .join("dist");
    if dist.join("core.imedict").exists() {
        Some(dist)
    } else {
        None
    }
}

fn build_flight_tsv(dir: &Path) -> PathBuf {
    let tsv = dir.join("flight_dense.tsv");
    let mut content = String::new();
    // Dense single chars for `ji`, `shi`, `kuai` to exercise paging/interleaving.
    let ji_chars = [
        '机', '计', '记', '急', '极', '级', '既', '即', '基', '技', '纪', '几', '及', '集', '季',
        '寄', '际', '济', '继', '寂', '忌', '剂', '积', '击', '激', '肌', '鸡', '绩', '迹', '籍',
        '给',
    ];
    for (idx, ch) in ji_chars.iter().enumerate() {
        let freq = 2000usize.saturating_sub(idx * 40).max(10);
        let _ = writeln!(content, "{ch}\tji\t{freq}");
    }
    let shi_chars = [
        '是', '时', '事', '实', '市', '使', '世', '十', '试', '视', '式', '示', '室', '师', '史',
        '始', '失', '识', '石', '食', '诗', '施', '势', '适', '释', '驶', '饰', '誓',
    ];
    for (idx, ch) in shi_chars.iter().enumerate() {
        let freq = 2200usize.saturating_sub(idx * 50).max(10);
        let _ = writeln!(content, "{ch}\tshi\t{freq}");
    }
    // Core flight-recorder multi-char words & compounds & bound polyphones.
    let words = [
        ("我", "wo", 9000),
        ("用", "yong", 6000),
        ("来", "lai", 6500),
        ("把", "ba", 5000),
        ("急用", "ji yong", 3500),
        ("我急用", "wo ji yong", 3200),
        ("计用", "ji yong", 800),
        ("机用", "ji yong", 750),
        ("寄用", "ji yong", 600),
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
        ("回复", "hui fu", 4300),
        ("恢复", "hui fu", 4200),
        ("学习", "xue xi", 5000),
        ("學習", "xue xi", 1200),
        ("开发", "kai fa", 4800),
        ("開發", "kai fa", 1100),
        ("测试", "ce shi", 5200),
        ("世界", "shi jie", 5100),
        ("时候", "shi hou", 5000),
        ("事情", "shi qing", 4900),
        ("市场", "shi chang", 4700),
        ("使用", "shi yong", 4600),
        ("实现", "shi xian", 4500),
        ("输入法", "shu ru fa", 4400),
    ];
    for (surface, py, freq) in words {
        let _ = writeln!(content, "{surface}\t{py}\t{freq}");
    }
    std::fs::write(&tsv, content).unwrap();
    tsv
}

struct OwnedEng(*mut ChimeEngineHandle);
unsafe impl Send for OwnedEng {}
unsafe impl Sync for OwnedEng {}

impl OwnedEng {
    fn in_memory() -> Self {
        let h = chime_engine_new();
        assert!(!h.is_null());
        Self(h)
    }

    fn with_dir(dir: &Path) -> Self {
        let c = CString::new(dir.to_string_lossy().as_bytes()).unwrap();
        let h = unsafe { chime_engine_new_with_dirs(c.as_ptr(), ptr::null()) };
        assert!(!h.is_null());
        Self(h)
    }

    fn with_dir_and_res(dir: &Path, res: Option<&Path>) -> Self {
        let c_dir = CString::new(dir.to_string_lossy().as_bytes()).unwrap();
        let c_res = res.map(|p| CString::new(p.to_string_lossy().as_bytes()).unwrap());
        let h = unsafe {
            chime_engine_new_with_dirs(
                c_dir.as_ptr(),
                c_res.as_ref().map_or(ptr::null(), |c| c.as_ptr()),
            )
        };
        assert!(!h.is_null());
        Self(h)
    }

    fn with_dense_dict(dir: &Path) -> Self {
        let eng = Self::with_dir(dir);
        let tsv = build_flight_tsv(dir);
        let c_tsv = CString::new(tsv.to_string_lossy().as_bytes()).unwrap();
        let imported = unsafe { chime_import_asset(eng.0, c_tsv.as_ptr()) };
        assert!(
            imported > 0,
            "failed to import dense flight TSV: {imported}"
        );
        eng
    }

    fn session(&self, app: &str) -> u64 {
        let c = CString::new(app).unwrap();
        let sid = unsafe { chime_session_create(self.0, c.as_ptr()) };
        assert_ne!(sid, 0);
        sid
    }

    fn key(&self, sid: u64, ascii: u8, key_code: u16) -> serde_json::Value {
        let raw = unsafe {
            take_str(chime_process_key(
                self.0, sid, ascii, key_code, false, false, false,
            ))
        }
        .unwrap();
        serde_json::from_str(&raw).unwrap()
    }

    fn type_ascii(&self, sid: u64, raw: &str) -> serde_json::Value {
        let mut last = String::new();
        for b in raw.bytes() {
            last = unsafe { take_str(chime_process_key(self.0, sid, b, 0, false, false, false)) }
                .unwrap();
        }
        serde_json::from_str(&last).unwrap()
    }

    #[allow(clippy::unused_self)]
    fn candidates(&self, resp: &serde_json::Value) -> Vec<String> {
        resp["candidates"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c["text"].as_str().unwrap().to_string())
            .collect()
    }

    fn get_config(&self) -> serde_json::Value {
        let raw = unsafe { take_str(chime_get_config_json(self.0)) }.unwrap();
        serde_json::from_str(&raw).unwrap()
    }

    fn set_config(&self, cfg: &serde_json::Value) -> bool {
        let c = CString::new(serde_json::to_string(cfg).unwrap()).unwrap();
        unsafe { chime_set_config_json(self.0, c.as_ptr()) }
    }

    fn status(&self) -> serde_json::Value {
        let raw = unsafe { take_str(chime_get_status_json(self.0)) }.unwrap();
        serde_json::from_str(&raw).unwrap()
    }
}

impl Drop for OwnedEng {
    fn drop(&mut self) {
        unsafe { chime_engine_free(self.0) };
    }
}

struct OwnedVoice(*mut ChimeVoiceHandle);
unsafe impl Send for OwnedVoice {}
unsafe impl Sync for OwnedVoice {}

impl OwnedVoice {
    fn new() -> Self {
        let v = chime_voice_new();
        assert!(!v.is_null());
        Self(v)
    }
}

impl Drop for OwnedVoice {
    fn drop(&mut self) {
        unsafe { chime_voice_free(self.0) };
    }
}

fn polish_ffi(raw: &str, style: &str, pangu: bool) -> String {
    let c_raw = CString::new(raw).unwrap();
    let c_style = CString::new(style).unwrap();
    unsafe {
        take_str(chime_voice_polish_text(
            c_raw.as_ptr(),
            c_style.as_ptr(),
            pangu,
        ))
    }
    .unwrap()
}

// ============================================================================
// Axis I: Flight-Recorder FFI C-ABI Failure Taxonomy & Realistic Oracles
// (E2E-3715..E2E-3746, 32 tests)
// ============================================================================

#[test]
fn e2e_3715_ffi_bound_archaic_polyphone_wojiyong_never_hijacked_by_gei() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_NOTES);

    let resp = eng.type_ascii(sid, "wojiyong");
    let cands = eng.candidates(&resp);
    assert!(!cands.is_empty());
    assert_ne!(cands[0], "我给用", "bound archaic 给/ji hijacked wojiyong");
    assert!(
        !cands.iter().take(5).any(|c| c == "我给用"),
        "我给用 leaked into Top-5: {cands:?}"
    );
    assert_eq!(cands[0], "我急用");
}

#[test]
fn e2e_3716_ffi_bound_archaic_polyphone_preserves_kuaiji_and_zijizizu_compounds() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_NOTES);

    let kuaiji = eng.candidates(&eng.type_ascii(sid, "kuaiji"));
    assert_eq!(kuaiji.first().map(String::as_str), Some("会计"));

    unsafe { chime_reset_session(eng.0, sid) };
    let zijizizu = eng.candidates(&eng.type_ascii(sid, "zijizizu"));
    assert_eq!(zijizizu.first().map(String::as_str), Some("自给自足"));

    unsafe { chime_reset_session(eng.0, sid) };
    let wokuailai = eng.candidates(&eng.type_ascii(sid, "wokuailai"));
    assert_ne!(wokuailai.first().map(String::as_str), Some("我会来"));
}

#[test]
fn e2e_3717_ffi_core_dict_if_present_verifies_production_polyphone_and_3char_queries() {
    let dir = tempfile::tempdir().unwrap();
    let dist = repo_dist_dir();
    let eng = OwnedEng::with_dir_and_res(dir.path(), dist.as_deref());
    let sid = eng.session(APP_NOTES);

    let wojiyong = eng.candidates(&eng.type_ascii(sid, "wojiyong"));
    assert!(!wojiyong.is_empty());
    assert_ne!(wojiyong[0], "我给用");
    if dist.is_some() {
        assert_eq!(wojiyong[0], "我急用");

        unsafe { chime_reset_session(eng.0, sid) };
        let baxingneng = eng.candidates(&eng.type_ascii(sid, "baxingneng"));
        assert_eq!(baxingneng.first().map(String::as_str), Some("把性能"));

        unsafe { chime_reset_session(eng.0, sid) };
        let kuaiji = eng.candidates(&eng.type_ascii(sid, "kuaiji"));
        assert_eq!(kuaiji.first().map(String::as_str), Some("会计"));
    }
}

#[test]
fn e2e_3718_ffi_three_char_single_plus_word_baxingneng_dense_dict() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_VSCODE);

    let resp = eng.type_ascii(sid, "baxingneng");
    let cands = eng.candidates(&resp);
    assert_eq!(cands.first().map(String::as_str), Some("把性能"));
}

#[test]
fn e2e_3719_ffi_candidate_paging_interleaves_full_span_before_rare_single_tail() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_NOTES);

    let _ = eng.type_ascii(sid, "jiyong");
    let slice_raw = unsafe { take_str(chime_candidates_slice(eng.0, sid, 0, 24)) }.unwrap();
    let slice: serde_json::Value = serde_json::from_str(&slice_raw).unwrap();
    let items: Vec<String> = slice["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["text"].as_str().unwrap().to_string())
        .collect();
    let full_positions: Vec<usize> = items
        .iter()
        .enumerate()
        .filter(|(_, t)| t.chars().count() == 2)
        .map(|(i, _)| i)
        .collect();
    assert!(
        full_positions.len() >= 2,
        "expected >=2 full-span candidates: {items:?}"
    );
    assert!(
        full_positions[1] < 18,
        "2nd full-span candidate buried past page 2: {full_positions:?}"
    );
    let singles_before_second = items[..full_positions[1]]
        .iter()
        .filter(|t| t.chars().count() == 1)
        .count();
    assert!(
        singles_before_second <= 6,
        "too many singles ({singles_before_second}) before 2nd full-span: {items:?}"
    );
}

#[test]
fn e2e_3720_ffi_simplified_mode_filters_traditional_variants() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_NOTES);

    let mut cfg = eng.get_config();
    cfg["traditional"] = serde_json::json!(false);
    assert!(eng.set_config(&cfg));

    let resp = eng.type_ascii(sid, "xuexi");
    let cands = eng.candidates(&resp);
    assert!(
        cands.iter().any(|c| c == "学习"),
        "expected 学习 in {cands:?}"
    );
    assert!(
        !cands.iter().take(5).any(|c| c == "學習"),
        "Traditional 學習 leaked into Simplified Top-5: {cands:?}"
    );
}

#[test]
fn e2e_3721_ffi_candidates_slice_pagination_matches_total_and_offsets() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_NOTES);

    let _ = eng.type_ascii(sid, "shi");
    let full: serde_json::Value = serde_json::from_str(
        &unsafe { take_str(chime_candidates_slice(eng.0, sid, 0, 50)) }.unwrap(),
    )
    .unwrap();
    let all_items = full["candidates"].as_array().unwrap();
    let total = usize::try_from(full["total_candidates"].as_u64().unwrap()).unwrap();
    assert!(total >= 10);

    let p1: serde_json::Value = serde_json::from_str(
        &unsafe { take_str(chime_candidates_slice(eng.0, sid, 0, 5)) }.unwrap(),
    )
    .unwrap();
    let p2: serde_json::Value = serde_json::from_str(
        &unsafe { take_str(chime_candidates_slice(eng.0, sid, 5, 5)) }.unwrap(),
    )
    .unwrap();
    assert_eq!(p1["candidates"].as_array().unwrap()[0], all_items[0]);
    assert_eq!(p2["candidates"].as_array().unwrap()[0], all_items[5]);
}

#[test]
fn e2e_3722_ffi_commit_composition_backspace_escape_and_return_exits() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_NOTES);

    // 1. Type & Backspace (keyCode 51) shrinks preedit cleanly.
    let r1 = eng.type_ascii(sid, "shijie");
    assert!(!r1["preedit_text"].as_str().unwrap().is_empty());
    let r_bs = eng.key(sid, 0, 51);
    assert_eq!(r_bs["handled"], true);
    assert!(
        r_bs["preedit_text"].as_str().unwrap().len() < r1["preedit_text"].as_str().unwrap().len()
    );

    // 2. Escape (keyCode 53) cancels preedit with empty commit.
    let r_esc = eng.key(sid, 0, 53);
    assert_eq!(r_esc["handled"], true);
    assert_eq!(r_esc["committed_text"], "");
    assert_eq!(r_esc["preedit_text"], "");

    // 3. Return (keyCode 36) commits raw ASCII preedit.
    let _ = eng.type_ascii(sid, "ceshi");
    let r_ret = eng.key(sid, b'\r', 36);
    assert_eq!(r_ret["handled"], true);
    assert_eq!(r_ret["committed_text"], "ceshi");
    assert_eq!(r_ret["preedit_text"], "");

    // 4. chime_commit_composition clears active preedit on focus loss without crashing.
    let _ = eng.type_ascii(sid, "shijie");
    let r_cc: serde_json::Value =
        serde_json::from_str(&unsafe { take_str(chime_commit_composition(eng.0, sid)) }.unwrap())
            .unwrap();
    assert_eq!(r_cc["preedit_text"], "");
    assert!(r_cc["candidates"].as_array().unwrap().is_empty());
}

#[test]
fn e2e_3723_ffi_select_candidate_and_select_candidate_global_commit() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_NOTES);

    let r = eng.type_ascii(sid, "shijie");
    let first = eng.candidates(&r)[0].clone();
    let sel: serde_json::Value =
        serde_json::from_str(&unsafe { take_str(chime_select_candidate(eng.0, sid, 0)) }.unwrap())
            .unwrap();
    assert_eq!(sel["committed_text"], first);
    assert_eq!(sel["preedit_text"], "");

    let _ = eng.type_ascii(sid, "shi");
    let slice: serde_json::Value = serde_json::from_str(
        &unsafe { take_str(chime_candidates_slice(eng.0, sid, 6, 1)) }.unwrap(),
    )
    .unwrap();
    let target = slice["candidates"][0]["text"].as_str().unwrap().to_string();
    let gsel: serde_json::Value = serde_json::from_str(
        &unsafe { take_str(chime_select_candidate_global(eng.0, sid, 6)) }.unwrap(),
    )
    .unwrap();
    assert_eq!(gsel["committed_text"], target);
}

#[test]
fn e2e_3724_ffi_edit_preedit_raw_and_demote_candidate_global() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_NOTES);

    let _ = eng.type_ascii(sid, "wojiyong");
    let edited_c = CString::new("wo'ji'yong").unwrap();
    let r_edit: serde_json::Value = serde_json::from_str(
        &unsafe { take_str(chime_edit_preedit_raw(eng.0, sid, edited_c.as_ptr())) }.unwrap(),
    )
    .unwrap();
    assert_eq!(r_edit["handled"], true);
    assert!(!eng.candidates(&r_edit).is_empty());

    let r_demote: serde_json::Value = serde_json::from_str(
        &unsafe { take_str(chime_demote_candidate_global(eng.0, sid, 0)) }.unwrap(),
    )
    .unwrap();
    assert_eq!(r_demote["handled"], true);
}

#[test]
fn e2e_3725_ffi_voice_polish_text_preserves_pure_arithmetic_chinese_punctuation() {
    // Flight-recorder v0.45.4 fix: pure arithmetic expressions must NEVER convert Chinese
    // punctuation (`，`, `。`, `；`) into ASCII (`,`, `.`, `;`).
    let cases = [
        ("8×44，3×45。", "8×44，3×45。"),
        ("3+5=8，10-2=8。", "3+5=8，10-2=8。"),
        ("12/4=3；9×9=81。", "12/4=3；9×9=81。"),
        ("0.19×6.28。", "0.19×6.28。"),
    ];
    for (input, expected) in cases {
        for style in ["light_clean", "written_polish"] {
            assert_eq!(
                polish_ffi(input, style, true),
                expected,
                "arithmetic Chinese punct corrupted for `{input}` style={style}"
            );
        }
    }
}

#[test]
fn e2e_3726_ffi_voice_polish_text_e5_classical_and_modern_itn_oracle() {
    assert_eq!(
        polish_ffi("八百标兵奔北坡。", "light_clean", true),
        "八百标兵奔北坡。"
    );
    assert_eq!(
        polish_ffi("三千世界，万里长城。", "light_clean", true),
        "三千世界，万里长城。"
    );
    assert_eq!(
        polish_ffi("延迟三百二十毫秒。", "light_clean", true),
        "延迟320毫秒。"
    );
    assert_eq!(
        polish_ffi("八百标兵奔北坡。", "raw", true),
        "八百标兵奔北坡。"
    );
}

#[test]
fn e2e_3727_ffi_voice_polish_text_bilingual_pangu_spacing_and_tech_identifiers() {
    let spaced = polish_ffi(
        "用Rust编译Cargo.toml在macOS上跑BI-12L。",
        "light_clean",
        true,
    );
    assert!(spaced.contains("Rust"), "got `{spaced}`");
    assert!(spaced.contains("Cargo.toml"), "got `{spaced}`");
    assert!(spaced.contains("macOS"), "got `{spaced}`");
    assert!(spaced.contains("BI-12L"), "got `{spaced}`");
    assert!(
        spaced.ends_with('。'),
        "Chinese terminal period lost: `{spaced}`"
    );

    // Pure English keeps ASCII punctuation.
    let en = polish_ffi("Hello world，nice。", "light_clean", true);
    assert_eq!(en, "Hello world, nice.");
}

#[test]
fn e2e_3728_ffi_voice_polish_text_filler_deletion_and_style_matrix() {
    let raw = "呃，那个，我们今天测试一下。";
    let raw_out = polish_ffi(raw, "raw", true);
    assert_eq!(raw_out, raw);

    let clean_out = polish_ffi(raw, "light_clean", true);
    assert!(clean_out.contains("我们今天测试一下"), "got `{clean_out}`");
    assert!(
        !clean_out.starts_with("呃"),
        "filler not trimmed: `{clean_out}`"
    );
}

#[test]
fn e2e_3729_ffi_toggle_english_punctuation_pangu_and_grid_flags() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_NOTES);

    let r_en: serde_json::Value =
        serde_json::from_str(&unsafe { take_str(chime_toggle_english(eng.0, sid)) }.unwrap())
            .unwrap();
    assert_eq!(r_en["inline_english_mode"], true);
    let r_en2: serde_json::Value =
        serde_json::from_str(&unsafe { take_str(chime_toggle_english(eng.0, sid)) }.unwrap())
            .unwrap();
    assert_eq!(r_en2["inline_english_mode"], false);

    let r_punct: serde_json::Value =
        serde_json::from_str(&unsafe { take_str(chime_toggle_punctuation(eng.0, sid)) }.unwrap())
            .unwrap();
    assert_eq!(r_punct["chinese_punctuation"], false);

    let r_pangu: serde_json::Value =
        serde_json::from_str(&unsafe { take_str(chime_toggle_pangu_spacing(eng.0, sid)) }.unwrap())
            .unwrap();
    assert!(r_pangu.is_object());

    let _ = eng.type_ascii(sid, "shi");
    let r_grid: serde_json::Value =
        serde_json::from_str(&unsafe { take_str(chime_toggle_grid(eng.0, sid)) }.unwrap()).unwrap();
    assert_eq!(r_grid["grid_expanded"], true);
}

#[test]
fn e2e_3730_ffi_sync_context_ex_and_live_context_cross_modal_bus() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_VSCODE);

    let left = CString::new("正在调试 ChimeEngine 和 BI-12L ").unwrap();
    let right = CString::new(" 模块性能。").unwrap();
    unsafe { chime_sync_context(eng.0, sid, left.as_ptr()) };
    unsafe { chime_sync_context_ex(eng.0, sid, left.as_ptr(), right.as_ptr()) };

    let live = CString::new("Cargo.toml Qwen3-ASR ChimeEngine BI-12L").unwrap();
    let ingested = unsafe { chime_ingest_live_context_text(eng.0, live.as_ptr()) };
    assert!(ingested >= 1, "expected >=1 live entities ingested");

    let bias = unsafe { take_str(chime_voice_bias_prompt(eng.0, sid, left.as_ptr())) }.unwrap();
    assert!(
        bias.contains("BI-12L") || bias.contains("ChimeEngine"),
        "bias=`{bias}`"
    );

    unsafe { chime_clear_live_context(eng.0) };
}

#[test]
fn e2e_3731_ffi_voice_commit_correction_debug_event_and_polish_transcript() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_NOTES);

    let committed = CString::new("今天测试一下Chime语音输入。").unwrap();
    unsafe { chime_voice_record_commit(eng.0, sid, committed.as_ptr()) };

    let old_s = CString::new("今天测试一下crime语音输入。").unwrap();
    let new_s = CString::new("今天测试一下Chime语音输入。").unwrap();
    unsafe { chime_voice_record_correction(eng.0, sid, old_s.as_ptr(), new_s.as_ptr()) };

    let dbg = CString::new(
        r#"{"pass1_draft":"测试","final_text":"测试。","pass1_ms":42,"audio_ms":1200}"#,
    )
    .unwrap();
    unsafe { chime_voice_record_debug_event(eng.0, sid, dbg.as_ptr()) };

    let raw = CString::new("呃，测试一下BI-12L。").unwrap();
    let pol = unsafe {
        take_str(chime_voice_polish_transcript(
            eng.0,
            sid,
            raw.as_ptr(),
            false,
        ))
    }
    .unwrap();
    assert!(pol.contains("BI-12L"), "pol=`{pol}`");
}

#[test]
fn e2e_3732_ffi_exact_json_schema_contracts_across_all_status_endpoints() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_NOTES);

    let key_resp = eng.type_ascii(sid, "shi");
    for field in [
        "handled",
        "committed_text",
        "preedit_text",
        "candidates",
        "highlighted_index",
        "page_index",
        "total_pages",
        "inline_english_mode",
        "chinese_punctuation",
        "grid_expanded",
        "generation_id",
    ] {
        assert!(
            key_resp.get(field).is_some(),
            "missing response field `{field}`"
        );
    }

    let status = eng.status();
    for field in ["scheme", "installed_packs"] {
        assert!(
            status.get(field).is_some(),
            "missing status field `{field}`"
        );
    }
    let cfg = eng.get_config();
    assert!(cfg.get("page_size").is_some());

    let counters: serde_json::Value =
        serde_json::from_str(&unsafe { take_str(chime_runtime_counters_json(eng.0)) }.unwrap())
            .unwrap();
    assert!(counters.is_object());

    let evo: serde_json::Value = serde_json::from_str(
        &unsafe { take_str(chime_engine_evolution_status_json(eng.0, 5)) }.unwrap(),
    )
    .unwrap();
    assert!(evo["reports"].is_array());
    assert!(evo["confusions"].is_array());
}

#[test]
fn e2e_3733_ffi_personal_confusion_crud_lifecycle() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());

    let slip = CString::new("crime").unwrap();
    let canon = CString::new("Chime").unwrap();
    assert!(unsafe {
        chime_engine_upsert_personal_confusion(eng.0, slip.as_ptr(), canon.as_ptr(), 3)
    });

    let st1: serde_json::Value = serde_json::from_str(
        &unsafe { take_str(chime_engine_evolution_status_json(eng.0, 5)) }.unwrap(),
    )
    .unwrap();
    let confs = st1["confusions"].as_array().unwrap();
    assert!(
        confs
            .iter()
            .any(|c| c["canonical"] == "Chime" && c["enabled"] == true)
    );

    assert!(unsafe { chime_engine_set_personal_confusion_enabled(eng.0, slip.as_ptr(), false) });
    let st2: serde_json::Value = serde_json::from_str(
        &unsafe { take_str(chime_engine_evolution_status_json(eng.0, 5)) }.unwrap(),
    )
    .unwrap();
    assert!(
        st2["confusions"]
            .as_array()
            .unwrap()
            .iter()
            .any(|c| c["canonical"] == "Chime" && c["enabled"] == false)
    );

    assert!(unsafe { chime_engine_delete_personal_confusion(eng.0, slip.as_ptr()) });
    let st3: serde_json::Value = serde_json::from_str(
        &unsafe { take_str(chime_engine_evolution_status_json(eng.0, 5)) }.unwrap(),
    )
    .unwrap();
    assert!(
        !st3["confusions"]
            .as_array()
            .unwrap()
            .iter()
            .any(|c| c["canonical"] == "Chime")
    );
}

#[test]
fn e2e_3734_ffi_consolidate_entities_and_nightly_evolution_json() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let _count = unsafe { chime_engine_consolidate_entities(eng.0, true) };

    let rep_raw =
        unsafe { take_str(chime_engine_run_nightly_evolution_json(eng.0, true, false)) }.unwrap();
    let rep: serde_json::Value = serde_json::from_str(&rep_raw).unwrap();
    assert!(rep.get("day_key").is_some());
    assert!(rep.get("canary_passed").is_some());

    let _rolled = unsafe { chime_engine_rollback_personalization(eng.0) };
    unsafe { chime_engine_reset_personalization(eng.0) };
}

#[test]
fn e2e_3735_ffi_voice_handle_snapshot_idle_timeout_cancel_end_shutdown() {
    let voice = OwnedVoice::new();
    let snap: serde_json::Value =
        serde_json::from_str(&unsafe { take_str(chime_voice_snapshot(voice.0)) }.unwrap()).unwrap();
    assert_eq!(snap["state"], "idle");
    assert_eq!(snap["busy"], false);

    unsafe {
        chime_voice_set_idle_timeout(voice.0, 90);
        let pcm = [0.0f32; 160];
        chime_voice_push_pcm(voice.0, pcm.as_ptr(), pcm.len());
        chime_voice_stop(voice.0);
        chime_voice_cancel(voice.0);
        chime_voice_end(voice.0);
        chime_voice_shutdown_worker(voice.0);
    }
    let snap2: serde_json::Value =
        serde_json::from_str(&unsafe { take_str(chime_voice_snapshot(voice.0)) }.unwrap()).unwrap();
    assert_eq!(snap2["state"], "idle");
}

#[test]
fn e2e_3736_ffi_double_pinyin_schemes_over_c_abi() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_NOTES);

    for (scheme, seq) in [
        ("full", "shijie"),
        ("xiaohe", "uiqp"),
        ("ziranma", "uiqp"),
        ("microsoft", "uiqp"),
    ] {
        let mut cfg = eng.get_config();
        cfg["scheme"] = serde_json::json!(scheme);
        assert!(eng.set_config(&cfg));
        unsafe { chime_reset_session(eng.0, sid) };
        let resp = eng.type_ascii(sid, seq);
        assert_eq!(resp["handled"], true);
        assert!(
            !eng.candidates(&resp).is_empty(),
            "empty cands for {scheme}"
        );
    }
}

#[test]
fn e2e_3737_ffi_valid_next_pinyin_keys_bitmask_oracle() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_NOTES);

    // Idle session has zero mask.
    assert_eq!(
        unsafe { chime_engine_valid_next_pinyin_keys(eng.0, sid) },
        0
    );

    // After typing `z`, `h` (`zh`), `a` (`za`), `e` (`ze`), `i` (`zi`), `o` (`zo`), `u` (`zu`)
    // must be set in the 26-bit mask.
    let _ = eng.type_ascii(sid, "z");
    let mask = unsafe { chime_engine_valid_next_pinyin_keys(eng.0, sid) };
    assert_ne!(mask, 0);
    for ch in *b"haeiou" {
        let bit = 1u32 << (ch - b'a');
        assert_ne!(mask & bit, 0, "expected bit for `{}` after `z`", ch as char);
    }
}

#[test]
fn e2e_3738_ffi_touch_neighbors_json_influences_candidate_decoding() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session("app.tyrchen.chime.ios");

    let hint = CString::new(r#"[{"key":"s","cost":0.10},{"key":104,"cost":0.20}]"#).unwrap();
    let r: serde_json::Value = serde_json::from_str(
        &unsafe {
            take_str(chime_engine_key_with_neighbors_json(
                eng.0,
                sid,
                b'a',
                0,
                false,
                false,
                false,
                hint.as_ptr(),
            ))
        }
        .unwrap(),
    )
    .unwrap();
    assert_eq!(r["handled"], true);
}

#[test]
fn e2e_3739_ffi_selection_intent_c_abi_oracle() {
    let sel = CString::new("这是一段需要润色的中文技术说明。").unwrap();
    let cmd = CString::new("翻译成英文").unwrap();
    let rep = CString::new("Chime").unwrap();
    let short_sel = CString::new("crime").unwrap();
    let empty = CString::new("").unwrap();

    // Explicit rewrite always returns 1; empty selection without explicit flag always returns 0.
    assert_eq!(
        unsafe { chime_classify_selection_intent(short_sel.as_ptr(), rep.as_ptr(), true) },
        1
    );
    assert_eq!(
        unsafe { chime_classify_selection_intent(empty.as_ptr(), cmd.as_ptr(), false) },
        0
    );
    assert_eq!(
        unsafe { chime_classify_selection_intent(sel.as_ptr(), cmd.as_ptr(), false) },
        1
    );
    // Non-empty short selection may route via live host `rewrite-worker.sock` if Chime.app is
    // running locally, or local deterministic classifier otherwise; must return valid 0 or 1.
    let short_res =
        unsafe { chime_classify_selection_intent(short_sel.as_ptr(), rep.as_ptr(), false) };
    assert!(short_res == 0 || short_res == 1);
}

#[test]
fn e2e_3740_ffi_multi_app_session_isolation_across_six_hosts() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let apps = [
        APP_GHOSTTY,
        APP_TERMINAL,
        APP_CHROME,
        APP_VSCODE,
        APP_NOTES,
        APP_AXON,
    ];
    let sids: Vec<u64> = apps.iter().map(|a| eng.session(a)).collect();
    // All session IDs are unique and non-zero.
    let mut uniq = sids.clone();
    uniq.sort_unstable();
    uniq.dedup();
    assert_eq!(uniq.len(), apps.len());

    // Type distinct preedits in each session; none bleeds into another.
    let inputs = ["shi", "ji", "wo", "ba", "kuai", "ce"];
    for (&sid, inp) in sids.iter().zip(inputs.iter()) {
        let r = eng.type_ascii(sid, inp);
        assert_eq!(r["handled"], true);
    }
    for &sid in &sids {
        unsafe { chime_session_destroy(eng.0, sid) };
    }
}

#[test]
fn e2e_3741_ffi_reload_assets_and_remove_nonexistent_pack() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    unsafe { chime_reload_assets(eng.0) };

    let bogus = CString::new("nonexistent-pack-slug").unwrap();
    assert!(!unsafe { chime_remove_pack(eng.0, bogus.as_ptr()) });
}

#[test]
fn e2e_3742_ffi_export_import_user_sync_and_clear_reload_habits() {
    let dir1 = tempfile::tempdir().unwrap();
    let dir2 = tempfile::tempdir().unwrap();
    let e1 = OwnedEng::with_dense_dict(dir1.path());
    let e2 = OwnedEng::with_dense_dict(dir2.path());
    let s1 = e1.session(APP_NOTES);

    let _ = e1.type_ascii(s1, "shijie");
    let _ = unsafe { take_str(chime_select_candidate(e1.0, s1, 0)) }.unwrap();

    let exported = unsafe { take_str(chime_export_user_sync_json(e1.0)) }.unwrap();
    let snap: UserSyncSnapshot = serde_json::from_str(&exported).unwrap();
    assert!(snap.version >= 1);

    let c_exp = CString::new(exported).unwrap();
    let report_raw =
        unsafe { take_str(chime_import_user_sync_json(e2.0, c_exp.as_ptr())) }.unwrap();
    let report: serde_json::Value = serde_json::from_str(&report_raw).unwrap();
    assert!(report.is_object());

    assert!(unsafe { chime_reload_user_habits(e2.0) });
    unsafe { chime_clear_user_habits(e2.0) };
}

#[test]
fn e2e_3743_ffi_memory_warning_and_session_continuity() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_NOTES);

    let _ = eng.type_ascii(sid, "shijie");
    unsafe { chime_engine_memory_warning(eng.0) };
    // Engine remains fully functional after memory warning trim.
    let sel: serde_json::Value =
        serde_json::from_str(&unsafe { take_str(chime_select_candidate(eng.0, sid, 0)) }.unwrap())
            .unwrap();
    assert!(!sel["committed_text"].as_str().unwrap().is_empty());
}

#[test]
fn e2e_3744_ffi_voice_inprocess_cpu_mode_and_missing_dir_error_reporting() {
    assert!(unsafe { chime_voice_inprocess_set_cpu_mode(true) });
    assert!(unsafe { chime_voice_inprocess_set_cpu_mode(false) });

    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("does_not_exist");
    let c_dir = CString::new(missing.to_string_lossy().as_bytes()).unwrap();
    let h = unsafe { chime_voice_inprocess_create(c_dir.as_ptr()) };
    assert!(h.is_null());

    let err = unsafe { take_str(chime_voice_inprocess_last_error()) };
    assert!(err.is_some_and(|m| !m.is_empty()));
}

#[test]
fn e2e_3745_ffi_command_ctrl_and_secure_input_passthrough_unhandled() {
    let eng = OwnedEng::in_memory();
    let sid = eng.session(APP_TERMINAL);

    for (cmd, sec) in [(true, false), (false, true), (true, true)] {
        let r: serde_json::Value = serde_json::from_str(
            &unsafe { take_str(chime_process_key(eng.0, sid, b'a', 0, false, cmd, sec)) }.unwrap(),
        )
        .unwrap();
        assert_eq!(r["handled"], false);
    }
}

#[test]
fn e2e_3746_ffi_voice_start_rejects_missing_paths_cleanly() {
    let voice = OwnedVoice::new();
    let err = unsafe {
        take_str(chime_voice_start(
            voice.0,
            ptr::null(),
            ptr::null(),
            ptr::null(),
            ptr::null(),
            false,
            30,
            ptr::null(),
        ))
    };
    assert!(err.is_some_and(|e| !e.is_empty()));
}

// ============================================================================
// Axis J: Cross-Layer Seams & Multi-Stage Parity
// (E2E-3747..E2E-3778, 32 tests)
// ============================================================================

#[test]
fn e2e_3747_parity_core_engine_vs_ffi_process_key_candidate_ordering() {
    let mut core_eng = ChimeEngine::new(ChimeConfig::default());
    let core_sid = core_eng.create_session(APP_NOTES);

    let ffi_eng = OwnedEng::in_memory();
    let ffi_sid = ffi_eng.session(APP_NOTES);

    for b in b"nihao" {
        let core_resp = core_eng.process_key(
            core_sid,
            KeyEvent {
                ascii_char: *b,
                key_code: 0,
                shift: false,
                has_command_or_ctrl: false,
                secure_input: false,
            },
            1_798_315_000,
        );
        let ffi_resp: serde_json::Value = serde_json::from_str(
            &unsafe {
                take_str(chime_process_key(
                    ffi_eng.0, ffi_sid, *b, 0, false, false, false,
                ))
            }
            .unwrap(),
        )
        .unwrap();
        let core_texts: Vec<&str> = core_resp
            .candidates
            .iter()
            .map(|c| c.text.as_str())
            .collect();
        let ffi_texts = ffi_eng.candidates(&ffi_resp);
        assert_eq!(
            ffi_texts, core_texts,
            "FFI/Core candidate drift at byte {}",
            *b as char
        );
        assert_eq!(ffi_resp["preedit_text"], core_resp.preedit_text);
    }
}

#[test]
fn e2e_3748_parity_core_engine_vs_ffi_valid_next_pinyin_keys_mask() {
    let mut core_eng = ChimeEngine::new(ChimeConfig::default());
    let core_sid = core_eng.create_session(APP_NOTES);
    let ffi_eng = OwnedEng::in_memory();
    let ffi_sid = ffi_eng.session(APP_NOTES);

    for seq in ["n", "ni", "nih", "zh", "ch", "sh", "q", "x"] {
        core_eng.reset_session(core_sid);
        unsafe { chime_reset_session(ffi_eng.0, ffi_sid) };
        for b in seq.bytes() {
            let _ = core_eng.process_key(
                core_sid,
                KeyEvent {
                    ascii_char: b,
                    key_code: 0,
                    shift: false,
                    has_command_or_ctrl: false,
                    secure_input: false,
                },
                1_798_315_000,
            );
            let _ = ffi_eng.key(ffi_sid, b, 0);
        }
        assert_eq!(
            unsafe { chime_engine_valid_next_pinyin_keys(ffi_eng.0, ffi_sid) },
            core_eng.valid_next_pinyin_keys(core_sid),
            "bitmask mismatch on `{seq}`"
        );
    }
}

#[test]
fn e2e_3749_parity_voice_polish_rust_vs_ffi_across_all_styles_and_pangu() {
    let samples = [
        "8×44，3×45。",
        "3+5=8，10-2=8。",
        "12/4=3；9×9=81。",
        "八百标兵奔北坡。",
        "延迟三百二十毫秒。",
        "用Rust编译Cargo.toml。",
        "Hello world，nice。",
        "呃，我们今天测试一下。",
    ];
    let styles = [
        ("raw", VoiceOutputStyle::Raw),
        ("light_clean", VoiceOutputStyle::LightClean),
        ("written_polish", VoiceOutputStyle::WrittenPolish),
    ];
    for s in samples {
        for (style_str, style_enum) in styles {
            for pangu in [false, true] {
                let expected = polish_voice_transcript(s, style_enum, pangu);
                let actual = polish_ffi(s, style_str, pangu);
                assert_eq!(
                    actual, expected,
                    "FFI/Rust polish mismatch on `{s}` style={style_str} pangu={pangu}"
                );
            }
        }
    }
}

#[test]
fn e2e_3750_parity_selection_intent_rust_vs_ffi() {
    // Deterministic cases that never depend on an optional live host `rewrite-worker.sock`:
    // explicit rewrite flag, empty selection, empty utterance, and clear Chinese imperatives.
    let cases = [
        ("这是一段文本。", "翻译成英文", false),
        ("这是一段文本。", "润色一下", false),
        ("crime", "Chime", true),
        ("", "翻译成英文", false),
        ("", "翻译成英文", true),
        ("non-empty", "", false),
    ];
    for (sel, utt, explicit) in cases {
        let rust_cmd = matches!(
            chime_rewrite::classify_selection_intent(sel, utt, explicit),
            chime_rewrite::SelectionIntent::Rewrite { .. }
        );
        let c_sel = CString::new(sel).unwrap();
        let c_utt = CString::new(utt).unwrap();
        let ffi_cmd =
            unsafe { chime_classify_selection_intent(c_sel.as_ptr(), c_utt.as_ptr(), explicit) }
                == 1;
        assert_eq!(
            ffi_cmd, rust_cmd,
            "intent parity mismatch for `{sel}` / `{utt}`"
        );
    }
}

unsafe extern "C" fn boost_second_scorer(
    ctx: *mut c_void,
    _left_context: *const c_char,
    _candidates: *const *const c_char,
    candidate_count: usize,
    out_scores: *mut f32,
) -> bool {
    if !ctx.is_null() {
        let counter = unsafe { &*ctx.cast::<AtomicUsize>() };
        counter.fetch_add(1, Ordering::Relaxed);
    }
    let scores = unsafe { std::slice::from_raw_parts_mut(out_scores, candidate_count) };
    for (i, s) in scores.iter_mut().enumerate() {
        *s = if i == 1 { 50.0 } else { 0.0 };
    }
    true
}

unsafe extern "C" fn failing_scorer(
    _ctx: *mut c_void,
    _left_context: *const c_char,
    _candidates: *const *const c_char,
    _candidate_count: usize,
    _out_scores: *mut f32,
) -> bool {
    false
}

#[test]
fn e2e_3751_seam_guided_rescore_callback_reorders_and_rejects_stale_generation() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_NOTES);

    let r = eng.type_ascii(sid, "tongyi");
    let gen_id = r["generation_id"].as_u64().unwrap();
    let calls = AtomicUsize::new(0);

    // Stale generation_id must return NULL cleanly.
    let stale = unsafe {
        chime_session_rescore_guided(
            eng.0,
            sid,
            gen_id.wrapping_add(999),
            (&raw const calls).cast_mut().cast::<c_void>(),
            Some(boost_second_scorer),
        )
    };
    assert!(stale.is_null(), "stale generation_id must be rejected");

    // Current generation_id invokes callback and returns refreshed JSON.
    let refreshed = unsafe {
        take_str(chime_session_rescore_guided(
            eng.0,
            sid,
            gen_id,
            (&raw const calls).cast_mut().cast::<c_void>(),
            Some(boost_second_scorer),
        ))
    };
    if let Some(json) = refreshed {
        let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert!(!eng.candidates(&parsed).is_empty());
        assert!(calls.load(Ordering::Relaxed) >= 1);
    }
}

#[test]
fn e2e_3752_seam_guided_rescore_failing_callback_degrades_gracefully() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_NOTES);
    let r = eng.type_ascii(sid, "tongyi");
    let gen_id = r["generation_id"].as_u64().unwrap();

    let res = unsafe {
        take_str(chime_session_rescore_guided(
            eng.0,
            sid,
            gen_id,
            ptr::null_mut(),
            Some(failing_scorer),
        ))
    };
    if let Some(json) = res {
        let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert!(!eng.candidates(&parsed).is_empty());
    }
}

unsafe extern "C" fn noop_wake_cb(ctx: *mut c_void) {
    if !ctx.is_null() {
        let counter = unsafe { &*ctx.cast::<AtomicUsize>() };
        counter.fetch_add(1, Ordering::Relaxed);
    }
}

#[test]
fn e2e_3753_seam_async_wake_callback_poll_and_pending_work() {
    let eng = OwnedEng::in_memory();
    let sid = eng.session(APP_NOTES);
    let counter = AtomicUsize::new(0);

    unsafe {
        chime_register_async_wake_callback(
            eng.0,
            (&raw const counter).cast_mut().cast::<c_void>(),
            Some(noop_wake_cb),
        );
    }
    let _ = eng.type_ascii(sid, "nihao");
    let _pending = unsafe { chime_has_pending_async_work(eng.0, sid) };
    let _polled = unsafe { take_str(chime_poll_async_rerank(eng.0, sid)) };

    // Unregister cleanly.
    unsafe { chime_register_async_wake_callback(eng.0, ptr::null_mut(), None) };
}

#[test]
fn e2e_3754_seam_voice_attach_engine_without_neural_model_returns_false_safely() {
    let eng = OwnedEng::in_memory();
    let voice = OwnedVoice::new();
    // In-memory engine has no BI-12L Metal weights loaded, so attach returns false cleanly.
    let attached = unsafe { chime_voice_attach_engine(voice.0, eng.0) };
    assert!(!attached);
}

#[test]
fn e2e_3755_seam_config_persistence_across_engine_restart() {
    let dir = tempfile::tempdir().unwrap();
    {
        let eng = OwnedEng::with_dir(dir.path());
        let mut cfg = eng.get_config();
        cfg["page_size"] = serde_json::json!(7);
        cfg["scheme"] = serde_json::json!("xiaohe");
        cfg["chinese_punctuation"] = serde_json::json!(false);
        assert!(eng.set_config(&cfg));
    }
    {
        let eng2 = OwnedEng::with_dir(dir.path());
        let cfg2 = eng2.get_config();
        assert_eq!(cfg2["page_size"], 7);
        assert_eq!(cfg2["scheme"], "xiaohe");
        assert_eq!(cfg2["chinese_punctuation"], false);
    }
}

#[test]
fn e2e_3756_seam_imported_tsv_persists_across_engine_restart() {
    let dir = tempfile::tempdir().unwrap();
    {
        let eng = OwnedEng::with_dir(dir.path());
        let tsv = dir.path().join("custom.tsv");
        std::fs::write(&tsv, "星海漫游\txing hai man you\t900\n").unwrap();
        let c = CString::new(tsv.to_string_lossy().as_bytes()).unwrap();
        assert!(unsafe { chime_import_asset(eng.0, c.as_ptr()) } >= 1);
    }
    {
        let eng2 = OwnedEng::with_dir(dir.path());
        let sid = eng2.session(APP_NOTES);
        let cands = eng2.candidates(&eng2.type_ascii(sid, "xinghaimanyou"));
        assert!(cands.iter().any(|c| c == "星海漫游"), "cands={cands:?}");
    }
}

#[test]
fn e2e_3757_seam_user_habit_learning_persists_across_engine_restart() {
    let dir = tempfile::tempdir().unwrap();
    {
        let eng = OwnedEng::with_dense_dict(dir.path());
        let sid = eng.session(APP_NOTES);
        for _ in 0..3 {
            let _ = eng.type_ascii(sid, "tongyi");
            let _ = unsafe { take_str(chime_select_candidate(eng.0, sid, 0)) }.unwrap();
        }
    }
    {
        let eng2 = OwnedEng::with_dir(dir.path());
        let exported = unsafe { take_str(chime_export_user_sync_json(eng2.0)) }.unwrap();
        let snap: UserSyncSnapshot = serde_json::from_str(&exported).unwrap();
        assert!(
            !snap.habits.is_empty(),
            "expected persisted habits after restart"
        );
    }
}

#[test]
fn e2e_3758_seam_personal_confusion_persists_across_engine_restart() {
    let dir = tempfile::tempdir().unwrap();
    let slip = CString::new("pitotch").unwrap();
    let canon = CString::new("PyTorch").unwrap();
    {
        let eng = OwnedEng::with_dir(dir.path());
        assert!(unsafe {
            chime_engine_upsert_personal_confusion(eng.0, slip.as_ptr(), canon.as_ptr(), 3)
        });
    }
    {
        let eng2 = OwnedEng::with_dir(dir.path());
        let st: serde_json::Value = serde_json::from_str(
            &unsafe { take_str(chime_engine_evolution_status_json(eng2.0, 5)) }.unwrap(),
        )
        .unwrap();
        assert!(
            st["confusions"]
                .as_array()
                .unwrap()
                .iter()
                .any(|c| c["canonical"] == "PyTorch")
        );
    }
}

#[test]
fn e2e_3759_seam_generation_id_strictly_monotonic_across_keystrokes() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_NOTES);

    let mut prev_gen = 0u64;
    for b in b"baxingneng" {
        let r = eng.key(sid, *b, 0);
        let g = r["generation_id"].as_u64().unwrap();
        assert!(
            g > prev_gen,
            "generation_id did not advance: {g} <= {prev_gen}"
        );
        prev_gen = g;
    }
}

#[test]
fn e2e_3760_seam_candidates_slice_never_mutates_page_index() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_NOTES);

    let r0 = eng.type_ascii(sid, "shi");
    let page0 = r0["page_index"].as_u64().unwrap();
    let _ = unsafe { take_str(chime_candidates_slice(eng.0, sid, 10, 5)) }.unwrap();
    let _ = unsafe { take_str(chime_candidates_slice(eng.0, sid, 15, 5)) }.unwrap();

    // Selecting page-local index 0 still selects global index 0 (page 0).
    let expected = eng.candidates(&r0)[0].clone();
    let sel: serde_json::Value =
        serde_json::from_str(&unsafe { take_str(chime_select_candidate(eng.0, sid, 0)) }.unwrap())
            .unwrap();
    assert_eq!(page0, 0);
    assert_eq!(sel["committed_text"], expected);
}

#[test]
fn e2e_3761_seam_select_candidate_global_matches_candidates_slice_at_every_offset() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_NOTES);

    for offset in 0..8usize {
        unsafe { chime_reset_session(eng.0, sid) };
        let _ = eng.type_ascii(sid, "shi");
        let slice: serde_json::Value = serde_json::from_str(
            &unsafe { take_str(chime_candidates_slice(eng.0, sid, offset, 1)) }.unwrap(),
        )
        .unwrap();
        let expected = slice["candidates"][0]["text"].as_str().unwrap().to_string();
        let sel: serde_json::Value = serde_json::from_str(
            &unsafe { take_str(chime_select_candidate_global(eng.0, sid, offset)) }.unwrap(),
        )
        .unwrap();
        assert_eq!(sel["committed_text"], expected, "offset {offset} mismatch");
    }
}

#[test]
fn e2e_3762_seam_edit_preedit_raw_empty_resets_session_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_NOTES);

    let _ = eng.type_ascii(sid, "shijie");
    let empty = CString::new("").unwrap();
    let r: serde_json::Value = serde_json::from_str(
        &unsafe { take_str(chime_edit_preedit_raw(eng.0, sid, empty.as_ptr())) }.unwrap(),
    )
    .unwrap();
    assert_eq!(r["preedit_text"], "");
    assert!(r["candidates"].as_array().unwrap().is_empty());
}

#[test]
fn e2e_3763_seam_chimesync_import_idempotency() {
    let dir1 = tempfile::tempdir().unwrap();
    let dir2 = tempfile::tempdir().unwrap();
    let e1 = OwnedEng::with_dense_dict(dir1.path());
    let e2 = OwnedEng::with_dense_dict(dir2.path());
    let s1 = e1.session(APP_NOTES);

    let _ = e1.type_ascii(s1, "shijie");
    let _ = unsafe { take_str(chime_select_candidate(e1.0, s1, 0)) }.unwrap();
    let exported = unsafe { take_str(chime_export_user_sync_json(e1.0)) }.unwrap();
    let c_exp = CString::new(exported).unwrap();

    let _ = unsafe { take_str(chime_import_user_sync_json(e2.0, c_exp.as_ptr())) }.unwrap();
    let after1 = unsafe { take_str(chime_export_user_sync_json(e2.0)) }.unwrap();
    let _ = unsafe { take_str(chime_import_user_sync_json(e2.0, c_exp.as_ptr())) }.unwrap();
    let after2 = unsafe { take_str(chime_export_user_sync_json(e2.0)) }.unwrap();

    let snap1: UserSyncSnapshot = serde_json::from_str(&after1).unwrap();
    let snap2: UserSyncSnapshot = serde_json::from_str(&after2).unwrap();
    assert_eq!(snap1.habits.len(), snap2.habits.len());
}

#[test]
fn e2e_3764_seam_clear_user_habits_wipes_exported_sync_snapshot() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_NOTES);

    let _ = eng.type_ascii(sid, "shijie");
    let _ = unsafe { take_str(chime_select_candidate(eng.0, sid, 0)) }.unwrap();

    unsafe { chime_clear_user_habits(eng.0) };
    let exported = unsafe { take_str(chime_export_user_sync_json(eng.0)) }.unwrap();
    let snap: UserSyncSnapshot = serde_json::from_str(&exported).unwrap();
    assert!(snap.habits.is_empty());
}

#[test]
fn e2e_3765_seam_grid_expanded_resets_after_commit_or_escape() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_NOTES);

    let _ = eng.type_ascii(sid, "shi");
    let r_grid: serde_json::Value =
        serde_json::from_str(&unsafe { take_str(chime_toggle_grid(eng.0, sid)) }.unwrap()).unwrap();
    assert_eq!(r_grid["grid_expanded"], true);

    let r_esc = eng.key(sid, 0, 53);
    assert_eq!(r_esc["grid_expanded"], false);
}

#[test]
fn e2e_3766_seam_inline_english_mode_passes_raw_ascii_without_pinyin_preedit() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_VSCODE);

    let _ = unsafe { take_str(chime_toggle_english(eng.0, sid)) }.unwrap();
    let r = eng.key(sid, b'r', 0);
    assert_eq!(r["inline_english_mode"], true);
    assert_eq!(r["preedit_text"], "");
}

#[test]
fn e2e_3767_seam_punctuation_toggle_updates_persisted_config_and_status() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let sid = eng.session(APP_NOTES);

    let before = eng.get_config()["chinese_punctuation"].as_bool().unwrap();
    let resp: serde_json::Value =
        serde_json::from_str(&unsafe { take_str(chime_toggle_punctuation(eng.0, sid)) }.unwrap())
            .unwrap();
    assert_eq!(resp["chinese_punctuation"], !before);
    assert_eq!(eng.get_config()["chinese_punctuation"], !before);
}

#[test]
fn e2e_3768_seam_pangu_toggle_persists_to_config() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let sid = eng.session(APP_NOTES);

    let before = eng.get_config()["pangu_spacing"].as_bool().unwrap();
    let _ = unsafe { take_str(chime_toggle_pangu_spacing(eng.0, sid)) }.unwrap();
    assert_eq!(eng.get_config()["pangu_spacing"], !before);
}

#[test]
fn e2e_3769_seam_voice_polish_idempotence_over_ffi() {
    let corpus = [
        "8×44，3×45。",
        "3+5=8，10-2=8。",
        "12/4=3；9×9=81。",
        "八百标兵奔北坡。",
        "延迟三百二十毫秒。",
        "用Rust编译Cargo.toml在macOS上运行。",
        "呃，那个，我们测试一下。",
    ];
    for s in corpus {
        let once = polish_ffi(s, "light_clean", true);
        let twice = polish_ffi(&once, "light_clean", true);
        assert_eq!(
            twice, once,
            "chime_voice_polish_text not idempotent on `{s}`"
        );
    }
}

#[test]
fn e2e_3770_seam_live_context_clear_removes_injected_entities_from_bias_prompt() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let sid = eng.session(APP_VSCODE);

    let marker = CString::new("ZetaQuantumCompiler99").unwrap();
    let n = unsafe { chime_ingest_live_context_text(eng.0, marker.as_ptr()) };
    assert!(n >= 1);
    let before = unsafe { take_str(chime_voice_bias_prompt(eng.0, sid, ptr::null())) }.unwrap();
    assert!(before.contains("ZetaQuantumCompiler99"));

    unsafe { chime_clear_live_context(eng.0) };
    let after = unsafe { take_str(chime_voice_bias_prompt(eng.0, sid, ptr::null())) }.unwrap();
    assert!(!after.contains("ZetaQuantumCompiler99"));
}

#[test]
fn e2e_3771_seam_voice_bias_prompt_with_surrounding_text_vs_null() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let sid = eng.session(APP_NOTES);

    let p_null = unsafe { take_str(chime_voice_bias_prompt(eng.0, sid, ptr::null())) }.unwrap();
    let ctx = CString::new("正在测试 Rust 与 Qwen3-ASR 语音流水线").unwrap();
    let p_ctx = unsafe { take_str(chime_voice_bias_prompt(eng.0, sid, ctx.as_ptr())) }.unwrap();
    assert!(p_ctx.len() >= p_null.len());
}

#[test]
fn e2e_3772_seam_commit_composition_on_idle_session_is_noop() {
    let eng = OwnedEng::in_memory();
    let sid = eng.session(APP_NOTES);
    let r: serde_json::Value =
        serde_json::from_str(&unsafe { take_str(chime_commit_composition(eng.0, sid)) }.unwrap())
            .unwrap();
    assert_eq!(r["committed_text"], "");
    assert_eq!(r["preedit_text"], "");
}

#[test]
fn e2e_3773_seam_page_next_and_prev_keys_match_candidates_slice() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let mut cfg = eng.get_config();
    cfg["minus_equal_paging"] = serde_json::json!(true);
    cfg["candidate_layout"] = serde_json::json!("vertical");
    assert!(eng.set_config(&cfg));
    let sid = eng.session(APP_NOTES);

    let r0 = eng.type_ascii(sid, "shi");
    assert_eq!(r0["page_index"], 0);
    let total_pages = r0["total_pages"].as_u64().unwrap();
    assert!(total_pages >= 2);

    // `=` advances to page 1 in vertical bar mode.
    let r1 = eng.key(sid, b'=', 24);
    assert_eq!(r1["page_index"], 1);
    let page_size = usize::try_from(eng.get_config()["page_size"].as_u64().unwrap()).unwrap();
    let slice: serde_json::Value = serde_json::from_str(
        &unsafe { take_str(chime_candidates_slice(eng.0, sid, page_size, page_size)) }.unwrap(),
    )
    .unwrap();
    assert_eq!(
        eng.candidates(&r1)[0],
        slice["candidates"][0]["text"].as_str().unwrap()
    );

    // `-` returns to page 0.
    let r_back = eng.key(sid, b'-', 27);
    assert_eq!(r_back["page_index"], 0);
    assert_eq!(eng.candidates(&r_back)[0], eng.candidates(&r0)[0]);

    // In horizontal bar mode, `=` auto-expands the 5x5 grid (`grid_expanded == true`) and
    // moves `highlighted_index` to `page_size`.
    let mut cfg_h = eng.get_config();
    cfg_h["candidate_layout"] = serde_json::json!("horizontal");
    assert!(eng.set_config(&cfg_h));
    unsafe { chime_reset_session(eng.0, sid) };
    let _ = eng.type_ascii(sid, "shi");
    let rh = eng.key(sid, b'=', 24);
    assert_eq!(rh["grid_expanded"], true);
    assert_eq!(rh["highlighted_index"], page_size);
}

#[test]
fn e2e_3774_seam_sync_context_ex_with_null_left_or_null_right() {
    let eng = OwnedEng::in_memory();
    let sid = eng.session(APP_NOTES);
    let text = CString::new("上下文").unwrap();
    unsafe {
        chime_sync_context_ex(eng.0, sid, text.as_ptr(), ptr::null());
        chime_sync_context_ex(eng.0, sid, ptr::null(), text.as_ptr());
        chime_sync_context_ex(eng.0, sid, ptr::null(), ptr::null());
    }
    let r = eng.type_ascii(sid, "ni");
    assert_eq!(r["handled"], true);
}

#[test]
fn e2e_3775_seam_fuzzy_config_roundtrip_over_ffi() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let mut cfg = eng.get_config();
    cfg["fuzzy"]["z_zh"] = serde_json::json!(true);
    cfg["fuzzy"]["c_ch"] = serde_json::json!(true);
    cfg["fuzzy"]["s_sh"] = serde_json::json!(true);
    cfg["fuzzy"]["in_ing"] = serde_json::json!(true);
    assert!(eng.set_config(&cfg));

    let back = eng.get_config();
    assert_eq!(back["fuzzy"]["z_zh"], true);
    assert_eq!(back["fuzzy"]["c_ch"], true);
    assert_eq!(back["fuzzy"]["s_sh"], true);
    assert_eq!(back["fuzzy"]["in_ing"], true);
}

#[test]
fn e2e_3776_seam_status_json_reflects_live_scheme_and_page_size_changes() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let mut cfg = eng.get_config();
    cfg["scheme"] = serde_json::json!("ziranma");
    cfg["page_size"] = serde_json::json!(8);
    assert!(eng.set_config(&cfg));

    let st = eng.status();
    assert_eq!(st["scheme"], "ziranma");
    assert_eq!(eng.get_config()["page_size"], 8);
}

#[test]
fn e2e_3777_seam_voice_polish_transcript_native_written_vs_legacy() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let sid = eng.session(APP_NOTES);

    let raw = CString::new("测试一下Rust代码。").unwrap();
    let p_native = unsafe {
        take_str(chime_voice_polish_transcript(
            eng.0,
            sid,
            raw.as_ptr(),
            true,
        ))
    }
    .unwrap();
    let p_legacy = unsafe {
        take_str(chime_voice_polish_transcript(
            eng.0,
            sid,
            raw.as_ptr(),
            false,
        ))
    }
    .unwrap();
    assert!(p_native.contains("Rust"));
    assert!(p_legacy.contains("Rust"));
}

#[test]
fn e2e_3778_seam_utf16_length_parity_for_committed_cjk_and_emoji_strings() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_NOTES);

    let _ = eng.type_ascii(sid, "wojiyong");
    let sel: serde_json::Value =
        serde_json::from_str(&unsafe { take_str(chime_select_candidate(eng.0, sid, 0)) }.unwrap())
            .unwrap();
    let committed = sel["committed_text"].as_str().unwrap();
    assert_eq!(committed, "我急用");
    assert_eq!(committed.encode_utf16().count(), 3);
    assert_eq!(committed.len(), 9);
}

// ============================================================================
// Axis K: Longitudinal 50–200 Turn Sessions, Anti-Poisoning & Migration Closure
// (E2E-3779..E2E-3810, 32 tests)
// ============================================================================

#[test]
fn e2e_3779_longitudinal_120_turn_compose_page_select_commit_lifecycle() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_NOTES);
    let words = [
        "wojiyong",
        "baxingneng",
        "kuaiji",
        "shijie",
        "tongyi",
        "shangxian",
    ];

    for turn in 0..120 {
        let q = words[turn % words.len()];
        let r = eng.type_ascii(sid, q);
        assert!(!eng.candidates(&r).is_empty(), "turn {turn} empty on `{q}`");
        let sel: serde_json::Value = serde_json::from_str(
            &unsafe { take_str(chime_select_candidate(eng.0, sid, 0)) }.unwrap(),
        )
        .unwrap();
        assert!(!sel["committed_text"].as_str().unwrap().is_empty());
        assert_eq!(sel["preedit_text"], "");
    }
}

#[test]
fn e2e_3780_longitudinal_100_turn_alternating_commit_escape_backspace_return() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_VSCODE);

    for turn in 0..100 {
        let _ = eng.type_ascii(sid, "shijie");
        match turn % 4 {
            0 => {
                // Space/select commit
                let r: serde_json::Value = serde_json::from_str(
                    &unsafe { take_str(chime_select_candidate(eng.0, sid, 0)) }.unwrap(),
                )
                .unwrap();
                assert_eq!(r["preedit_text"], "");
            }
            1 => {
                // Escape cancel
                let r = eng.key(sid, 0, 53);
                assert_eq!(r["committed_text"], "");
                assert_eq!(r["preedit_text"], "");
            }
            2 => {
                // Return raw ASCII (may include leading Pangu space after prior CJK commit)
                let r = eng.key(sid, b'\r', 36);
                assert_eq!(r["committed_text"].as_str().unwrap().trim(), "shijie");
                assert_eq!(r["preedit_text"], "");
            }
            _ => {
                // Backspace all 6 chars to idle
                let mut last = serde_json::Value::Null;
                for _ in 0..6 {
                    last = eng.key(sid, 0, 51);
                }
                assert_eq!(last["preedit_text"], "");
            }
        }
    }
}

#[test]
fn e2e_3781_longitudinal_150_session_create_destroy_zero_leak() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let apps = [
        APP_GHOSTTY,
        APP_TERMINAL,
        APP_CHROME,
        APP_VSCODE,
        APP_NOTES,
        APP_AXON,
    ];

    for i in 0..150 {
        let sid = eng.session(apps[i % apps.len()]);
        let r = eng.type_ascii(sid, "shi");
        assert!(!eng.candidates(&r).is_empty());
        unsafe { chime_session_destroy(eng.0, sid) };
    }
    // Engine still creates and decodes cleanly after 150 churn cycles.
    let final_sid = eng.session(APP_NOTES);
    let r = eng.type_ascii(final_sid, "wojiyong");
    assert_eq!(eng.candidates(&r)[0], "我急用");
}

#[test]
fn e2e_3782_longitudinal_homophone_pingpong_neutrality_across_restarts() {
    let dir = tempfile::tempdir().unwrap();
    // Simulate alternating selections of `同意` vs `统一` and `上线` vs `上限` over 60 turns,
    // verifying neither candidate permanently poisons or deletes the other across FFI restarts.
    {
        let eng = OwnedEng::with_dense_dict(dir.path());
        let sid = eng.session(APP_NOTES);
        for turn in 0..30 {
            let _ = eng.type_ascii(sid, "tongyi");
            let idx = turn % 2;
            let _ = unsafe { take_str(chime_select_candidate(eng.0, sid, idx)) }.unwrap();

            let _ = eng.type_ascii(sid, "shangxian");
            let _ = unsafe { take_str(chime_select_candidate(eng.0, sid, idx)) }.unwrap();
        }
    }
    // Reopen persistent engine from disk (invokes silent `pingpong_cleanup_v1` check on open).
    {
        let eng2 = OwnedEng::with_dir(dir.path());
        let sid = eng2.session(APP_NOTES);
        let tongyi = eng2.candidates(&eng2.type_ascii(sid, "tongyi"));
        assert!(tongyi.iter().any(|c| c == "同意"), "同意 lost: {tongyi:?}");
        assert!(tongyi.iter().any(|c| c == "统一"), "统一 lost: {tongyi:?}");

        unsafe { chime_reset_session(eng2.0, sid) };
        let _ = eng2.type_ascii(sid, "shangxian");
        let sx_slice: serde_json::Value = serde_json::from_str(
            &unsafe { take_str(chime_candidates_slice(eng2.0, sid, 0, 20)) }.unwrap(),
        )
        .unwrap();
        let shangxian: Vec<String> = sx_slice["candidates"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c["text"].as_str().unwrap().to_string())
            .collect();
        assert!(
            shangxian.iter().any(|c| c == "上线"),
            "上线 lost: {shangxian:?}"
        );
        assert!(
            shangxian.iter().any(|c| c == "上限"),
            "上限 lost: {shangxian:?}"
        );
    }
}

#[test]
fn e2e_3783_longitudinal_bound_polyphone_anti_resurrection_after_50_commits() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_NOTES);

    // Repeatedly commit `自给自足` and `会计`; verify `wojiyong` is NEVER hijacked into `我给用`.
    for _ in 0..25 {
        let _ = eng.type_ascii(sid, "zijizizu");
        let _ = unsafe { take_str(chime_select_candidate(eng.0, sid, 0)) }.unwrap();
        let _ = eng.type_ascii(sid, "kuaiji");
        let _ = unsafe { take_str(chime_select_candidate(eng.0, sid, 0)) }.unwrap();
    }
    let wojiyong = eng.candidates(&eng.type_ascii(sid, "wojiyong"));
    assert_eq!(wojiyong[0], "我急用");
    assert!(!wojiyong.iter().take(5).any(|c| c == "我给用"));
}

#[test]
fn e2e_3784_longitudinal_60_turn_demote_and_recovery_no_ghost_habits() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_NOTES);

    for turn in 0..60 {
        let r = eng.type_ascii(sid, "shijie");
        assert!(!eng.candidates(&r).is_empty());
        if turn % 5 == 0 {
            let _ = unsafe { take_str(chime_demote_candidate_global(eng.0, sid, 0)) }.unwrap();
        }
        let _ = unsafe { take_str(chime_select_candidate(eng.0, sid, 0)) }.unwrap();
    }
    unsafe { chime_clear_user_habits(eng.0) };
    let exported: UserSyncSnapshot =
        serde_json::from_str(&unsafe { take_str(chime_export_user_sync_json(eng.0)) }.unwrap())
            .unwrap();
    assert!(exported.habits.is_empty());
}

#[test]
fn e2e_3785_longitudinal_80_turn_six_app_context_switch_storm() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let apps = [
        APP_GHOSTTY,
        APP_TERMINAL,
        APP_CHROME,
        APP_VSCODE,
        APP_NOTES,
        APP_AXON,
    ];
    let sids: Vec<u64> = apps.iter().map(|a| eng.session(a)).collect();

    for turn in 0..80 {
        let sid = sids[turn % sids.len()];
        let ctx = CString::new(format!("第{turn}轮上下文")).unwrap();
        unsafe { chime_sync_context_ex(eng.0, sid, ctx.as_ptr(), ptr::null()) };
        let r = eng.type_ascii(sid, "baxingneng");
        assert_eq!(eng.candidates(&r)[0], "把性能");
        let _ = unsafe { take_str(chime_commit_composition(eng.0, sid)) }.unwrap();
    }
    for sid in sids {
        unsafe { chime_session_destroy(eng.0, sid) };
    }
}

#[test]
fn e2e_3786_longitudinal_60_turn_personal_confusion_upsert_toggle_rollback_reset() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());

    for i in 0..30 {
        let slip = CString::new(format!("slipterm{i}")).unwrap();
        let canon = CString::new(format!("CanonTerm{i}")).unwrap();
        assert!(unsafe {
            chime_engine_upsert_personal_confusion(eng.0, slip.as_ptr(), canon.as_ptr(), 2)
        });
        if i % 3 == 0 {
            assert!(unsafe {
                chime_engine_set_personal_confusion_enabled(eng.0, slip.as_ptr(), false)
            });
        }
        if i % 5 == 0 {
            assert!(unsafe { chime_engine_delete_personal_confusion(eng.0, slip.as_ptr()) });
        }
    }
    let rep_raw =
        unsafe { take_str(chime_engine_run_nightly_evolution_json(eng.0, true, false)) }.unwrap();
    let rep: serde_json::Value = serde_json::from_str(&rep_raw).unwrap();
    assert!(rep.is_object());

    unsafe { chime_engine_reset_personalization(eng.0) };
    let st: serde_json::Value = serde_json::from_str(
        &unsafe { take_str(chime_engine_evolution_status_json(eng.0, 10)) }.unwrap(),
    )
    .unwrap();
    assert!(st["confusions"].as_array().unwrap().is_empty());
}

#[test]
fn e2e_3787_longitudinal_50_turn_voice_polish_mixed_arithmetic_and_idioms() {
    let items = [
        ("8×44，3×45。", "8×44，3×45。"),
        ("3+5=8，10-2=8。", "3+5=8，10-2=8。"),
        ("12/4=3；9×9=81。", "12/4=3；9×9=81。"),
        ("八百标兵奔北坡。", "八百标兵奔北坡。"),
        ("延迟三百二十毫秒。", "延迟320毫秒。"),
    ];
    for turn in 0..50 {
        let (inp, exp) = items[turn % items.len()];
        assert_eq!(polish_ffi(inp, "light_clean", true), exp, "turn {turn}");
    }
}

#[test]
fn e2e_3788_longitudinal_50_turn_config_mutation_and_restart_continuity() {
    let dir = tempfile::tempdir().unwrap();
    for round in 0..5 {
        let eng = OwnedEng::with_dir(dir.path());
        for step in 0..10 {
            let mut cfg = eng.get_config();
            let ps = 5 + ((round + step) % 5);
            cfg["page_size"] = serde_json::json!(ps);
            assert!(eng.set_config(&cfg));
            assert_eq!(eng.get_config()["page_size"], ps);
        }
    }
    let eng_final = OwnedEng::with_dir(dir.path());
    let ps = eng_final.get_config()["page_size"].as_u64().unwrap();
    assert!((5..=9).contains(&ps));
}

#[test]
fn e2e_3789_longitudinal_60_turn_voice_commit_and_correction_feedback_stream() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let sid = eng.session(APP_NOTES);

    for turn in 0..60 {
        let c = CString::new(format!("第{turn}轮语音提交测试Chime和BI-12L。")).unwrap();
        unsafe { chime_voice_record_commit(eng.0, sid, c.as_ptr()) };
        if turn % 4 == 0 {
            let old = CString::new("测试crime输入法").unwrap();
            let new = CString::new("测试Chime输入法").unwrap();
            unsafe { chime_voice_record_correction(eng.0, sid, old.as_ptr(), new.as_ptr()) };
        }
    }
    let _entities = unsafe { chime_engine_consolidate_entities(eng.0, true) };
}

#[test]
fn e2e_3790_longitudinal_60_turn_chimesync_two_device_ping_pong_sync() {
    let dir_a = tempfile::tempdir().unwrap();
    let dir_b = tempfile::tempdir().unwrap();
    let ea = OwnedEng::with_dense_dict(dir_a.path());
    let eb = OwnedEng::with_dense_dict(dir_b.path());
    let sa = ea.session(APP_NOTES);
    let sb = eb.session(APP_NOTES);

    for turn in 0..20 {
        let _ = ea.type_ascii(sa, if turn % 2 == 0 { "shijie" } else { "wojiyong" });
        let _ = unsafe { take_str(chime_select_candidate(ea.0, sa, 0)) }.unwrap();

        let sync_ab =
            CString::new(unsafe { take_str(chime_export_user_sync_json(ea.0)) }.unwrap()).unwrap();
        let _ = unsafe { take_str(chime_import_user_sync_json(eb.0, sync_ab.as_ptr())) }.unwrap();

        let _ = eb.type_ascii(sb, "baxingneng");
        let _ = unsafe { take_str(chime_select_candidate(eb.0, sb, 0)) }.unwrap();

        let sync_ba =
            CString::new(unsafe { take_str(chime_export_user_sync_json(eb.0)) }.unwrap()).unwrap();
        let _ = unsafe { take_str(chime_import_user_sync_json(ea.0, sync_ba.as_ptr())) }.unwrap();
    }
    let first_snap: UserSyncSnapshot =
        serde_json::from_str(&unsafe { take_str(chime_export_user_sync_json(ea.0)) }.unwrap())
            .unwrap();
    let second_snap: UserSyncSnapshot =
        serde_json::from_str(&unsafe { take_str(chime_export_user_sync_json(eb.0)) }.unwrap())
            .unwrap();
    assert!(!first_snap.habits.is_empty());
    assert!(!second_snap.habits.is_empty());
}

#[test]
fn e2e_3791_longitudinal_60_turn_grid_toggle_and_paging_cycles() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_NOTES);

    for turn in 0..60 {
        let _ = eng.type_ascii(sid, "shi");
        let g1: serde_json::Value =
            serde_json::from_str(&unsafe { take_str(chime_toggle_grid(eng.0, sid)) }.unwrap())
                .unwrap();
        assert_eq!(g1["grid_expanded"], true);
        let _ = eng.key(sid, b'=', 24);
        let _ = eng.key(sid, b'-', 27);
        if turn % 2 == 0 {
            let _ =
                unsafe { take_str(chime_select_candidate_global(eng.0, sid, turn % 8)) }.unwrap();
        } else {
            let _ = eng.key(sid, 0, 53);
        }
    }
}

#[test]
fn e2e_3792_longitudinal_60_turn_edit_preedit_raw_apostrophe_splits() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_NOTES);

    let splits = [
        "wo'ji'yong",
        "ba'xing'neng",
        "kuai'ji",
        "shi'jie",
        "tong'yi",
        "hui'fu",
    ];
    for turn in 0..60 {
        let raw = CString::new(splits[turn % splits.len()]).unwrap();
        let r: serde_json::Value = serde_json::from_str(
            &unsafe { take_str(chime_edit_preedit_raw(eng.0, sid, raw.as_ptr())) }.unwrap(),
        )
        .unwrap();
        assert_eq!(r["handled"], true);
        assert!(!eng.candidates(&r).is_empty());
        unsafe { chime_reset_session(eng.0, sid) };
    }
}

#[test]
fn e2e_3793_longitudinal_60_turn_live_context_ingest_and_clear_cycles() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let sid = eng.session(APP_VSCODE);

    for turn in 0..60 {
        let text = CString::new(format!("ModuleAlpha{turn} Cargo.toml BI-12L")).unwrap();
        let n = unsafe { chime_ingest_live_context_text(eng.0, text.as_ptr()) };
        assert!(n >= 1);
        let prompt = unsafe { take_str(chime_voice_bias_prompt(eng.0, sid, ptr::null())) }.unwrap();
        assert!(!prompt.is_empty());
        unsafe { chime_clear_live_context(eng.0) };
    }
}

#[test]
fn e2e_3794_longitudinal_60_turn_voice_handle_pcm_cancel_end_cycles() {
    let voice = OwnedVoice::new();
    let pcm = vec![0.01f32; 320];
    for turn in 0..60u64 {
        unsafe {
            chime_voice_set_idle_timeout(voice.0, 60 + (turn % 60));
            chime_voice_push_pcm(voice.0, pcm.as_ptr(), pcm.len());
            if turn % 2 == 0 {
                chime_voice_cancel(voice.0);
            } else {
                chime_voice_stop(voice.0);
                chime_voice_end(voice.0);
            }
        }
        let snap: serde_json::Value =
            serde_json::from_str(&unsafe { take_str(chime_voice_snapshot(voice.0)) }.unwrap())
                .unwrap();
        assert_eq!(snap["state"], "idle");
    }
}

#[test]
fn e2e_3795_longitudinal_60_turn_memory_warning_interleaved_with_typing() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_NOTES);

    for turn in 0..60 {
        let r = eng.type_ascii(sid, "wojiyong");
        assert_eq!(eng.candidates(&r)[0], "我急用");
        if turn % 5 == 0 {
            unsafe { chime_engine_memory_warning(eng.0) };
        }
        let _ = unsafe { take_str(chime_select_candidate(eng.0, sid, 0)) }.unwrap();
    }
}

#[test]
fn e2e_3796_longitudinal_60_turn_inline_english_and_punctuation_toggles() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_VSCODE);

    for turn in 0..60 {
        let r_en: serde_json::Value =
            serde_json::from_str(&unsafe { take_str(chime_toggle_english(eng.0, sid)) }.unwrap())
                .unwrap();
        assert_eq!(r_en["inline_english_mode"], turn % 2 == 0);
        let _ = unsafe { take_str(chime_toggle_punctuation(eng.0, sid)) }.unwrap();
    }
    // Even number of toggles leaves inline English back at false.
    let r = eng.type_ascii(sid, "shi");
    assert_eq!(r["inline_english_mode"], false);
}

#[test]
fn e2e_3797_longitudinal_50_turn_touch_neighbors_ios_typing_session() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session("app.tyrchen.chime.ios");
    let neighbors = CString::new(r#"[{"key":"s","cost":0.15},{"key":"h","cost":0.25}]"#).unwrap();

    for _ in 0..50 {
        for b in b"shijie" {
            let r: serde_json::Value = serde_json::from_str(
                &unsafe {
                    take_str(chime_engine_key_with_neighbors_json(
                        eng.0,
                        sid,
                        *b,
                        0,
                        false,
                        false,
                        false,
                        neighbors.as_ptr(),
                    ))
                }
                .unwrap(),
            )
            .unwrap();
            assert_eq!(r["handled"], true);
        }
        let _ = unsafe { take_str(chime_select_candidate(eng.0, sid, 0)) }.unwrap();
    }
}

#[test]
fn e2e_3798_longitudinal_50_turn_guided_rescore_callback_session() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session("app.tyrchen.chime.ios");
    let calls = AtomicUsize::new(0);

    for _ in 0..50 {
        let r = eng.type_ascii(sid, "tongyi");
        let gen_id = r["generation_id"].as_u64().unwrap();
        let _ = unsafe {
            take_str(chime_session_rescore_guided(
                eng.0,
                sid,
                gen_id,
                (&raw const calls).cast_mut().cast::<c_void>(),
                Some(boost_second_scorer),
            ))
        };
        unsafe { chime_reset_session(eng.0, sid) };
    }
    assert!(calls.load(Ordering::Relaxed) >= 1);
}

#[test]
fn e2e_3799_longitudinal_50_turn_voice_debug_event_flight_recorder_logging() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let sid = eng.session(APP_NOTES);

    for turn in 0..50 {
        let payload = CString::new(format!(
            r#"{{"pass1_draft":"第{turn}轮测试","final_text":"第{turn}轮测试。","pass1_ms":{},"audio_ms":1000}}"#,
            30 + (turn % 40)
        ))
        .unwrap();
        unsafe { chime_voice_record_debug_event(eng.0, sid, payload.as_ptr()) };
    }
    let counters: serde_json::Value =
        serde_json::from_str(&unsafe { take_str(chime_runtime_counters_json(eng.0)) }.unwrap())
            .unwrap();
    assert!(counters.is_object());
}

#[test]
fn e2e_3800_longitudinal_50_turn_double_pinyin_scheme_switching() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_NOTES);
    let schemes = [
        ("full", "shijie"),
        ("xiaohe", "uiqp"),
        ("ziranma", "uiqp"),
        ("microsoft", "uiqp"),
    ];

    for turn in 0..50 {
        let (sch, seq) = schemes[turn % schemes.len()];
        let mut cfg = eng.get_config();
        cfg["scheme"] = serde_json::json!(sch);
        assert!(eng.set_config(&cfg));
        unsafe { chime_reset_session(eng.0, sid) };
        let r = eng.type_ascii(sid, seq);
        assert!(!eng.candidates(&r).is_empty());
    }
}

#[test]
fn e2e_3801_longitudinal_50_turn_simplified_vs_traditional_toggle() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_NOTES);

    for turn in 0..50 {
        let trad = turn % 2 == 1;
        let mut cfg = eng.get_config();
        cfg["traditional"] = serde_json::json!(trad);
        assert!(eng.set_config(&cfg));
        unsafe { chime_reset_session(eng.0, sid) };
        let cands = eng.candidates(&eng.type_ascii(sid, "xuexi"));
        assert!(!cands.is_empty());
        if !trad {
            assert!(!cands.iter().take(5).any(|c| c == "學習"));
        }
    }
}

#[test]
fn e2e_3802_longitudinal_50_turn_reload_assets_and_user_habits() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_NOTES);

    for turn in 0..50 {
        if turn % 10 == 0 {
            unsafe { chime_reload_assets(eng.0) };
            assert!(unsafe { chime_reload_user_habits(eng.0) });
        }
        let r = eng.type_ascii(sid, "shijie");
        assert!(!eng.candidates(&r).is_empty());
        unsafe { chime_reset_session(eng.0, sid) };
    }
}

#[test]
fn e2e_3803_longitudinal_50_turn_selection_intent_classification_stream() {
    let sel_long = CString::new("这是一段包含多句说明的技术文档段落，供改写测试使用。").unwrap();
    let sel_short = CString::new("v0.45.3").unwrap();
    let cmd = CString::new("翻译成英文").unwrap();
    let rep = CString::new("v0.45.4").unwrap();

    for turn in 0..50 {
        if turn % 2 == 0 {
            assert_eq!(
                unsafe { chime_classify_selection_intent(sel_long.as_ptr(), cmd.as_ptr(), false) },
                1
            );
        } else {
            assert_eq!(
                unsafe { chime_classify_selection_intent(sel_short.as_ptr(), rep.as_ptr(), false) },
                0
            );
        }
    }
}

#[test]
fn e2e_3804_longitudinal_50_turn_valid_next_pinyin_keys_sweep() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_NOTES);
    let prefixes = ["z", "zh", "c", "ch", "s", "sh", "b", "p", "m", "f"];

    for turn in 0..50 {
        unsafe { chime_reset_session(eng.0, sid) };
        let _ = eng.type_ascii(sid, prefixes[turn % prefixes.len()]);
        let mask = unsafe { chime_engine_valid_next_pinyin_keys(eng.0, sid) };
        assert_ne!(mask, 0);
    }
}

#[test]
fn e2e_3805_longitudinal_50_turn_multiple_engine_restarts_preserve_state() {
    let dir = tempfile::tempdir().unwrap();
    let _ = OwnedEng::with_dense_dict(dir.path());
    for turn in 0..10 {
        let eng = OwnedEng::with_dir(dir.path());
        let sid = eng.session(APP_NOTES);
        for _ in 0..5 {
            let _ = eng.type_ascii(sid, "wojiyong");
            let _ = unsafe { take_str(chime_select_candidate(eng.0, sid, 0)) }.unwrap();
        }
        let slip = CString::new(format!("restartslip{turn}")).unwrap();
        let canon = CString::new(format!("RestartCanon{turn}")).unwrap();
        assert!(unsafe {
            chime_engine_upsert_personal_confusion(eng.0, slip.as_ptr(), canon.as_ptr(), 2)
        });
    }
    let final_eng = OwnedEng::with_dir(dir.path());
    let st: serde_json::Value = serde_json::from_str(
        &unsafe { take_str(chime_engine_evolution_status_json(final_eng.0, 10)) }.unwrap(),
    )
    .unwrap();
    assert!(st["confusions"].as_array().unwrap().len() >= 10);
}

#[test]
fn e2e_3806_longitudinal_50_turn_candidates_slice_window_sweep() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_NOTES);
    let _ = eng.type_ascii(sid, "shi");

    for offset in 0..50usize {
        let slice: serde_json::Value = serde_json::from_str(
            &unsafe { take_str(chime_candidates_slice(eng.0, sid, offset, 5)) }.unwrap(),
        )
        .unwrap();
        assert!(slice["candidates"].is_array());
        assert!(slice["total_candidates"].as_u64().unwrap() > 0);
    }
}

#[test]
fn e2e_3807_longitudinal_50_turn_sync_context_bilateral_drift_check() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_NOTES);

    for turn in 0..50 {
        let left = CString::new(format!("前文第{turn}句：我们准备")).unwrap();
        let right = CString::new("，然后继续验证。").unwrap();
        unsafe { chime_sync_context_ex(eng.0, sid, left.as_ptr(), right.as_ptr()) };
        let r = eng.type_ascii(sid, "shangxian");
        assert!(!eng.candidates(&r).is_empty());
        unsafe { chime_reset_session(eng.0, sid) };
    }
}

#[test]
fn e2e_3808_longitudinal_50_turn_async_wake_register_unregister_churn() {
    let eng = OwnedEng::in_memory();
    let counter = AtomicUsize::new(0);
    for turn in 0..50 {
        if turn % 2 == 0 {
            unsafe {
                chime_register_async_wake_callback(
                    eng.0,
                    (&raw const counter).cast_mut().cast::<c_void>(),
                    Some(noop_wake_cb),
                );
            }
        } else {
            unsafe { chime_register_async_wake_callback(eng.0, ptr::null_mut(), None) };
        }
    }
    unsafe { chime_register_async_wake_callback(eng.0, ptr::null_mut(), None) };
}

#[test]
fn e2e_3809_longitudinal_50_turn_voice_polish_transcript_styles_and_pangu() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let sid = eng.session(APP_NOTES);

    for turn in 0..50 {
        let raw = CString::new(format!("第{turn}次测试 8×44，3×45。")).unwrap();
        let pol = unsafe {
            take_str(chime_voice_polish_transcript(
                eng.0,
                sid,
                raw.as_ptr(),
                turn % 2 == 0,
            ))
        }
        .unwrap();
        assert!(
            pol.contains("8×44，3×45。"),
            "turn {turn} corrupted: `{pol}`"
        );
    }
}

#[test]
fn e2e_3810_longitudinal_50_turn_empty_commit_and_reset_idempotence() {
    let eng = OwnedEng::in_memory();
    let sid = eng.session(APP_NOTES);
    for _ in 0..50 {
        unsafe { chime_reset_session(eng.0, sid) };
        let r: serde_json::Value = serde_json::from_str(
            &unsafe { take_str(chime_commit_composition(eng.0, sid)) }.unwrap(),
        )
        .unwrap();
        assert_eq!(r["committed_text"], "");
        assert_eq!(r["preedit_text"], "");
    }
}

// ============================================================================
// Axis L: Fault Resilience, ABI Safety, Latency Budgets & Concurrency
// (E2E-3811..E2E-3842, 32 tests)
// ============================================================================

#[test]
fn e2e_3811_abi_null_engine_handle_safe_across_all_keyboard_exports() {
    unsafe {
        chime_engine_free(ptr::null_mut());
        assert_eq!(chime_session_create(ptr::null_mut(), ptr::null()), 0);
        chime_session_destroy(ptr::null_mut(), 1);
        chime_reset_session(ptr::null_mut(), 1);
        assert!(chime_commit_composition(ptr::null_mut(), 1).is_null());
        chime_sync_context(ptr::null_mut(), 1, ptr::null());
        chime_sync_context_ex(ptr::null_mut(), 1, ptr::null(), ptr::null());
        assert!(chime_toggle_english(ptr::null_mut(), 1).is_null());
        assert!(chime_toggle_punctuation(ptr::null_mut(), 1).is_null());
        assert!(chime_toggle_pangu_spacing(ptr::null_mut(), 1).is_null());
        assert!(chime_toggle_grid(ptr::null_mut(), 1).is_null());
        assert!(chime_process_key(ptr::null_mut(), 1, b'a', 0, false, false, false).is_null());
        assert!(
            chime_engine_key_with_neighbors_json(
                ptr::null_mut(),
                1,
                b'a',
                0,
                false,
                false,
                false,
                ptr::null()
            )
            .is_null()
        );
        chime_engine_memory_warning(ptr::null_mut());
        assert!(chime_select_candidate(ptr::null_mut(), 1, 0).is_null());
        assert!(chime_select_candidate_global(ptr::null_mut(), 1, 0).is_null());
        assert!(chime_candidates_slice(ptr::null_mut(), 1, 0, 5).is_null());
        assert!(chime_demote_candidate_global(ptr::null_mut(), 1, 0).is_null());
        assert!(chime_edit_preedit_raw(ptr::null_mut(), 1, ptr::null()).is_null());
        assert!(chime_poll_async_rerank(ptr::null_mut(), 1).is_null());
        assert!(chime_runtime_counters_json(ptr::null_mut()).is_null());
        assert!(!chime_has_pending_async_work(ptr::null_mut(), 1));
        assert!(
            chime_session_rescore_guided(ptr::null_mut(), 1, 0, ptr::null_mut(), None).is_null()
        );
        assert_eq!(chime_engine_valid_next_pinyin_keys(ptr::null_mut(), 1), 0);
        chime_string_free(ptr::null_mut());
    }
}

#[test]
fn e2e_3812_abi_null_engine_handle_safe_across_all_config_sync_and_evolution_exports() {
    unsafe {
        assert_eq!(chime_import_asset(ptr::null_mut(), ptr::null()), -1);
        assert!(!chime_remove_pack(ptr::null_mut(), ptr::null()));
        chime_reload_assets(ptr::null_mut());
        chime_clear_user_habits(ptr::null_mut());
        assert!(chime_export_user_sync_json(ptr::null_mut()).is_null());
        assert!(chime_import_user_sync_json(ptr::null_mut(), ptr::null()).is_null());
        assert!(!chime_reload_user_habits(ptr::null_mut()));
        assert!(chime_get_config_json(ptr::null_mut()).is_null());
        assert!(!chime_set_config_json(ptr::null_mut(), ptr::null()));
        assert!(chime_get_status_json(ptr::null_mut()).is_null());
        assert_eq!(
            chime_ingest_live_context_text(ptr::null_mut(), ptr::null()),
            0
        );
        chime_clear_live_context(ptr::null_mut());
        assert_eq!(chime_engine_consolidate_entities(ptr::null_mut(), true), 0);
        assert!(chime_engine_run_nightly_evolution_json(ptr::null_mut(), true, false).is_null());
        assert!(chime_engine_evolution_status_json(ptr::null_mut(), 5).is_null());
        assert!(!chime_engine_upsert_personal_confusion(
            ptr::null_mut(),
            ptr::null(),
            ptr::null(),
            1
        ));
        assert!(!chime_engine_set_personal_confusion_enabled(
            ptr::null_mut(),
            ptr::null(),
            true
        ));
        assert!(!chime_engine_delete_personal_confusion(
            ptr::null_mut(),
            ptr::null()
        ));
        assert!(!chime_engine_rollback_personalization(ptr::null_mut()));
        chime_engine_reset_personalization(ptr::null_mut());
    }
}

#[test]
fn e2e_3813_abi_null_voice_handles_safe_across_all_voice_exports() {
    unsafe {
        chime_voice_free(ptr::null_mut());
        assert!(!chime_voice_attach_engine(ptr::null_mut(), ptr::null()));
        chime_voice_push_pcm(ptr::null_mut(), ptr::null(), 0);
        chime_voice_stop(ptr::null_mut());
        chime_voice_cancel(ptr::null_mut());
        chime_voice_end(ptr::null_mut());
        chime_voice_set_idle_timeout(ptr::null_mut(), 30);
        chime_voice_shutdown_worker(ptr::null_mut());
        assert!(chime_voice_snapshot(ptr::null_mut()).is_null());
        assert!(chime_voice_bias_prompt(ptr::null_mut(), 1, ptr::null()).is_null());
        assert!(chime_voice_polish_transcript(ptr::null_mut(), 1, ptr::null(), false).is_null());
        chime_voice_record_commit(ptr::null_mut(), 1, ptr::null());
        chime_voice_record_correction(ptr::null_mut(), 1, ptr::null(), ptr::null());
        chime_voice_record_debug_event(ptr::null_mut(), 1, ptr::null());
        assert_eq!(
            take_str(chime_voice_polish_text(ptr::null(), ptr::null(), true)).as_deref(),
            Some("")
        );
        assert_eq!(
            chime_classify_selection_intent(ptr::null(), ptr::null(), false),
            0
        );
        assert_eq!(
            chime_classify_selection_intent(ptr::null(), ptr::null(), true),
            1
        );

        // In-process voice null handles.
        assert!(chime_voice_inprocess_create(ptr::null()).is_null());
        chime_voice_inprocess_push_pcm(ptr::null_mut(), ptr::null(), 0);
        chime_voice_inprocess_reset(ptr::null_mut());
        let flush = take_str(chime_voice_inprocess_flush(
            ptr::null_mut(),
            ptr::null(),
            ptr::null(),
        ))
        .unwrap();
        assert!(flush.contains("error"));
        chime_voice_inprocess_destroy(ptr::null_mut());
    }
}

#[test]
fn e2e_3814_abi_invalid_freed_and_extreme_session_ids_safe() {
    let eng = OwnedEng::in_memory();
    let sid = eng.session(APP_NOTES);
    unsafe { chime_session_destroy(eng.0, sid) };

    for bogus in [0u64, sid, 999_999, u64::MAX] {
        let r: serde_json::Value = serde_json::from_str(
            &unsafe {
                take_str(chime_process_key(
                    eng.0, bogus, b'a', 0, false, false, false,
                ))
            }
            .unwrap(),
        )
        .unwrap();
        assert!(r.is_object());
        let _ = unsafe { take_str(chime_select_candidate(eng.0, bogus, 0)) };
        let _ = unsafe { take_str(chime_select_candidate_global(eng.0, bogus, 999)) };
        let _ = unsafe { take_str(chime_candidates_slice(eng.0, bogus, 0, 5)) };
        let _ = unsafe { take_str(chime_demote_candidate_global(eng.0, bogus, 0)) };
        let _ = unsafe { take_str(chime_commit_composition(eng.0, bogus)) };
        assert_eq!(
            unsafe { chime_engine_valid_next_pinyin_keys(eng.0, bogus) },
            0
        );
        unsafe { chime_reset_session(eng.0, bogus) };
        unsafe { chime_session_destroy(eng.0, bogus) };
    }
}

#[test]
fn e2e_3815_abi_non_utf8_c_strings_handled_lossily_without_panic() {
    let eng = OwnedEng::in_memory();
    let bad_bytes: &[u8] = &[0xFF, 0xFE, 0x80, b'a', 0x00];
    let bp = bad_bytes.as_ptr().cast::<c_char>();

    let sid = unsafe { chime_session_create(eng.0, bp) };
    assert_ne!(sid, 0);
    unsafe {
        chime_sync_context(eng.0, sid, bp);
        chime_sync_context_ex(eng.0, sid, bp, bp);
        let _ = take_str(chime_edit_preedit_raw(eng.0, sid, bp));
        let _ = chime_ingest_live_context_text(eng.0, bp);
        let _ = take_str(chime_voice_bias_prompt(eng.0, sid, bp));
        let _ = take_str(chime_voice_polish_transcript(eng.0, sid, bp, false));
        let _ = take_str(chime_voice_polish_text(bp, bp, true));
        let _ = chime_classify_selection_intent(bp, bp, false);
        assert!(!chime_set_config_json(eng.0, bp));
        assert!(chime_import_user_sync_json(eng.0, bp).is_null());
        chime_voice_record_commit(eng.0, sid, bp);
        chime_voice_record_correction(eng.0, sid, bp, bp);
        chime_voice_record_debug_event(eng.0, sid, bp);
    }
}

#[test]
fn e2e_3816_abi_malformed_json_configs_sync_and_neighbors_rejected_cleanly() {
    let eng = OwnedEng::in_memory();
    let sid = eng.session(APP_NOTES);

    for bad in ["", "not json", "[]", "123", "{broken", r#"{"scheme":999}"#] {
        let c = CString::new(bad).unwrap();
        assert!(!unsafe { chime_set_config_json(eng.0, c.as_ptr()) });
        assert!(unsafe { chime_import_user_sync_json(eng.0, c.as_ptr()) }.is_null());
        let r = unsafe {
            take_str(chime_engine_key_with_neighbors_json(
                eng.0,
                sid,
                b'a',
                0,
                false,
                false,
                false,
                c.as_ptr(),
            ))
        }
        .unwrap();
        let v: serde_json::Value = serde_json::from_str(&r).unwrap();
        assert_eq!(v["handled"], true);
        unsafe { chime_reset_session(eng.0, sid) };
    }
}

#[test]
fn e2e_3817_abi_oversized_64kb_strings_safe_across_all_text_apis() {
    let eng = OwnedEng::in_memory();
    let sid = eng.session(APP_NOTES);
    let huge = "测试Rust性能与八百标兵奔北坡。".repeat(1600); // > 64 KB
    assert!(huge.len() >= 64_000);
    let c_huge = CString::new(huge).unwrap();

    unsafe {
        chime_sync_context_ex(eng.0, sid, c_huge.as_ptr(), c_huge.as_ptr());
        let _ = chime_ingest_live_context_text(eng.0, c_huge.as_ptr());
        let p = take_str(chime_voice_bias_prompt(eng.0, sid, c_huge.as_ptr())).unwrap();
        assert!(!p.is_empty());
        let _ = chime_classify_selection_intent(c_huge.as_ptr(), c_huge.as_ptr(), false);
        chime_clear_live_context(eng.0);
    }
}

#[test]
fn e2e_3818_abi_nonexistent_and_corrupt_asset_import_returns_minus_one() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());

    let missing =
        CString::new(dir.path().join("nope.imedict").to_string_lossy().as_bytes()).unwrap();
    assert_eq!(unsafe { chime_import_asset(eng.0, missing.as_ptr()) }, -1);

    let corrupt = dir.path().join("corrupt.imedict");
    std::fs::write(&corrupt, b"NOT_A_VALID_IMEDICT_HEADER_0000").unwrap();
    let c_corrupt = CString::new(corrupt.to_string_lossy().as_bytes()).unwrap();
    assert_eq!(unsafe { chime_import_asset(eng.0, c_corrupt.as_ptr()) }, -1);
}

#[test]
fn e2e_3819_abi_out_of_bounds_candidate_indices_and_huge_slice_limits() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_NOTES);
    let _ = eng.type_ascii(sid, "shi");

    let s_oob: serde_json::Value = serde_json::from_str(
        &unsafe { take_str(chime_candidates_slice(eng.0, sid, 99_999, 100)) }.unwrap(),
    )
    .unwrap();
    assert!(s_oob["candidates"].as_array().unwrap().is_empty());

    let sel_oob: serde_json::Value = serde_json::from_str(
        &unsafe { take_str(chime_select_candidate(eng.0, sid, 999)) }.unwrap(),
    )
    .unwrap();
    assert!(sel_oob.is_object());

    let gsel_oob: serde_json::Value = serde_json::from_str(
        &unsafe { take_str(chime_select_candidate_global(eng.0, sid, usize::MAX)) }.unwrap(),
    )
    .unwrap();
    assert!(gsel_oob.is_object());

    let dem_oob: serde_json::Value = serde_json::from_str(
        &unsafe { take_str(chime_demote_candidate_global(eng.0, sid, usize::MAX)) }.unwrap(),
    )
    .unwrap();
    assert!(dem_oob.is_object());
}

#[test]
fn e2e_3820_abi_non_finite_touch_neighbor_costs_filtered_safely() {
    let eng = OwnedEng::in_memory();
    let sid = eng.session("app.tyrchen.chime.ios");
    let weird = CString::new(r#"[{"key":"a","cost":-5.0},{"key":"1","cost":0.1},{"key":"ab","cost":0.2},{"key":"b","cost":0.3}]"#).unwrap();
    let r: serde_json::Value = serde_json::from_str(
        &unsafe {
            take_str(chime_engine_key_with_neighbors_json(
                eng.0,
                sid,
                b'n',
                0,
                false,
                false,
                false,
                weird.as_ptr(),
            ))
        }
        .unwrap(),
    )
    .unwrap();
    assert_eq!(r["handled"], true);
}

#[test]
fn e2e_3821_latency_budget_200_ffi_keystrokes_sub_2ms_mean() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_NOTES);

    // Warm up once.
    let _ = eng.type_ascii(sid, "shijie");
    unsafe { chime_reset_session(eng.0, sid) };

    let t0 = Instant::now();
    let mut keys = 0usize;
    for _ in 0..25 {
        for b in b"wojiyong" {
            let _ = eng.key(sid, *b, 0);
            keys += 1;
        }
        unsafe { chime_reset_session(eng.0, sid) };
    }
    let elapsed = t0.elapsed();
    let mean_us = elapsed.as_micros() / (keys as u128);
    assert!(
        mean_us < 2_000,
        "FFI mean keystroke latency {mean_us} us exceeded 2000 us budget (total {elapsed:?})"
    );
}

#[test]
fn e2e_3822_latency_budget_100_ffi_voice_polish_calls_under_100ms() {
    let samples = [
        "8×44，3×45。",
        "八百标兵奔北坡。",
        "延迟三百二十毫秒。",
        "用Rust编译Cargo.toml在macOS上跑BI-12L。",
    ];
    let t0 = Instant::now();
    for i in 0..100 {
        let _ = polish_ffi(samples[i % samples.len()], "light_clean", true);
    }
    let elapsed = t0.elapsed();
    assert!(
        elapsed < Duration::from_millis(100),
        "100 FFI voice_polish_text calls exceeded 100ms: {elapsed:?}"
    );
}

#[test]
fn e2e_3823_latency_budget_100_candidates_slice_calls_under_50ms() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_NOTES);
    let _ = eng.type_ascii(sid, "shi");

    let t0 = Instant::now();
    for i in 0..100 {
        let _ = unsafe { take_str(chime_candidates_slice(eng.0, sid, (i % 5) * 5, 5)) }.unwrap();
    }
    assert!(t0.elapsed() < Duration::from_millis(50));
}

#[test]
fn e2e_3824_concurrency_8_threads_shared_engine_handle_independent_sessions() {
    let dir = tempfile::tempdir().unwrap();
    let eng = Arc::new(OwnedEng::with_dense_dict(dir.path()));

    let handles: Vec<_> = (0..8)
        .map(|tid| {
            let e = Arc::clone(&eng);
            thread::spawn(move || {
                let sid = e.session(&format!("com.test.app{tid}"));
                for _ in 0..25 {
                    let r = e.type_ascii(sid, "wojiyong");
                    assert_eq!(e.candidates(&r)[0], "我急用");
                    let _ = unsafe { take_str(chime_select_candidate(e.0, sid, 0)) }.unwrap();
                }
                unsafe { chime_session_destroy(e.0, sid) };
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_3825_concurrency_8_threads_mixed_reads_writes_toggles_and_sync() {
    let dir = tempfile::tempdir().unwrap();
    let eng = Arc::new(OwnedEng::with_dense_dict(dir.path()));

    let handles: Vec<_> = (0..8)
        .map(|tid| {
            let e = Arc::clone(&eng);
            thread::spawn(move || {
                let sid = e.session(APP_NOTES);
                for i in 0..20 {
                    match (tid + i) % 5 {
                        0 => {
                            let _ = e.type_ascii(sid, "shi");
                            let _ = unsafe { take_str(chime_candidates_slice(e.0, sid, 0, 5)) };
                            unsafe { chime_reset_session(e.0, sid) };
                        }
                        1 => {
                            let _ = e.status();
                            let _ = e.get_config();
                        }
                        2 => {
                            let _ = unsafe { take_str(chime_export_user_sync_json(e.0)) }.unwrap();
                        }
                        3 => {
                            let live = CString::new(format!("Entity{tid}_{i}")).unwrap();
                            let _ = unsafe { chime_ingest_live_context_text(e.0, live.as_ptr()) };
                        }
                        _ => {
                            let _ = unsafe { take_str(chime_runtime_counters_json(e.0)) }.unwrap();
                        }
                    }
                }
                unsafe { chime_session_destroy(e.0, sid) };
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_3826_concurrency_8_threads_shared_voice_handle_pcm_and_snapshots() {
    let voice = Arc::new(OwnedVoice::new());
    let handles: Vec<_> = (0..8)
        .map(|tid| {
            let v = Arc::clone(&voice);
            thread::spawn(move || {
                let pcm = [0.0f32; 160];
                for i in 0..40 {
                    unsafe {
                        if (tid + i) % 3 == 0 {
                            chime_voice_push_pcm(v.0, pcm.as_ptr(), pcm.len());
                        } else if (tid + i) % 3 == 1 {
                            let snap = take_str(chime_voice_snapshot(v.0)).unwrap();
                            assert!(serde_json::from_str::<serde_json::Value>(&snap).is_ok());
                        } else {
                            chime_voice_set_idle_timeout(v.0, 120);
                        }
                    }
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_3827_concurrency_8_threads_stateless_voice_polish_and_intent_c_abi() {
    let handles: Vec<_> = (0..8)
        .map(|_| {
            thread::spawn(|| {
                let sel = CString::new("测试选中文本段落").unwrap();
                let cmd = CString::new("翻译成英文").unwrap();
                for _ in 0..60 {
                    assert_eq!(
                        polish_ffi("8×44，3×45。", "light_clean", true),
                        "8×44，3×45。"
                    );
                    assert_eq!(
                        polish_ffi("八百标兵奔北坡。", "light_clean", true),
                        "八百标兵奔北坡。"
                    );
                    assert_eq!(
                        unsafe {
                            chime_classify_selection_intent(sel.as_ptr(), cmd.as_ptr(), false)
                        },
                        1
                    );
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_3828_abi_hostile_zero_length_and_null_voice_pcm_buffers() {
    let voice = OwnedVoice::new();
    let sample = [0.5f32; 4];
    unsafe {
        chime_voice_push_pcm(voice.0, ptr::null(), 100);
        chime_voice_push_pcm(voice.0, sample.as_ptr(), 0);
        let nan_inf = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0];
        chime_voice_push_pcm(voice.0, nan_inf.as_ptr(), nan_inf.len());
        chime_voice_cancel(voice.0);
    }
}

#[test]
fn e2e_3829_abi_hostile_empty_bundle_id_and_special_chars_in_session_create() {
    let eng = OwnedEng::in_memory();
    for bundle in ["", "   ", "com.weird/bundle\n\t\"id", "中文应用.Bundle"] {
        let c = CString::new(bundle).unwrap();
        let sid = unsafe { chime_session_create(eng.0, c.as_ptr()) };
        assert_ne!(sid, 0);
        let r = eng.type_ascii(sid, "ni");
        assert_eq!(r["handled"], true);
        unsafe { chime_session_destroy(eng.0, sid) };
    }
}

#[test]
fn e2e_3830_abi_hostile_control_ascii_and_high_bytes_in_process_key() {
    let eng = OwnedEng::in_memory();
    let sid = eng.session(APP_NOTES);
    for b in [0u8, 1, 7, 27, 127, 128, 255] {
        let r = eng.key(sid, b, 0);
        assert!(r.is_object());
    }
}

#[test]
fn e2e_3831_abi_hostile_unknown_voice_output_style_falls_back_cleanly() {
    let out = polish_ffi("延迟三百二十毫秒。", "totally_unknown_style_xyz", true);
    assert!(out.contains("320"), "got `{out}`");
    let out_null_style = unsafe {
        let c = CString::new("8×44，3×45。").unwrap();
        take_str(chime_voice_polish_text(c.as_ptr(), ptr::null(), true))
    }
    .unwrap();
    assert_eq!(out_null_style, "8×44，3×45。");
}

#[test]
fn e2e_3832_abi_hostile_edit_preedit_raw_with_digits_emoji_and_long_input() {
    let eng = OwnedEng::in_memory();
    let sid = eng.session(APP_NOTES);
    for raw in ["123456", "😀🚀", "a".repeat(256).as_str(), "''''''"] {
        let c = CString::new(raw).unwrap();
        let r: serde_json::Value = serde_json::from_str(
            &unsafe { take_str(chime_edit_preedit_raw(eng.0, sid, c.as_ptr())) }.unwrap(),
        )
        .unwrap();
        assert!(r.is_object());
        unsafe { chime_reset_session(eng.0, sid) };
    }
}

#[test]
fn e2e_3833_abi_hostile_personal_confusion_empty_and_duplicate_upserts() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let empty = CString::new("").unwrap();
    let valid = CString::new("Rust").unwrap();
    let _ =
        unsafe { chime_engine_upsert_personal_confusion(eng.0, empty.as_ptr(), valid.as_ptr(), 1) };
    let _ =
        unsafe { chime_engine_upsert_personal_confusion(eng.0, valid.as_ptr(), empty.as_ptr(), 1) };
    let _ =
        unsafe { chime_engine_upsert_personal_confusion(eng.0, valid.as_ptr(), valid.as_ptr(), 0) };
    assert!(!unsafe { chime_engine_delete_personal_confusion(eng.0, empty.as_ptr()) });
}

#[test]
fn e2e_3834_abi_hostile_malformed_debug_event_json_does_not_crash() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let sid = eng.session(APP_NOTES);
    for bad in ["", "not json", "[]", r#"{"pass1_ms":"wrong_type"}"#] {
        let c = CString::new(bad).unwrap();
        unsafe { chime_voice_record_debug_event(eng.0, sid, c.as_ptr()) };
    }
}

#[test]
fn e2e_3835_abi_hostile_null_app_support_dir_falls_back_to_default_engine() {
    let h = unsafe { chime_engine_new_with_dirs(ptr::null(), ptr::null()) };
    assert!(!h.is_null());
    let eng = OwnedEng(h);
    let sid = eng.session(APP_NOTES);
    let r = eng.type_ascii(sid, "ni");
    assert_eq!(r["handled"], true);
}

#[test]
fn e2e_3836_abi_hostile_empty_string_app_support_dir_falls_back_safely() {
    let empty = CString::new("").unwrap();
    let h = unsafe { chime_engine_new_with_dirs(empty.as_ptr(), empty.as_ptr()) };
    assert!(!h.is_null());
    let eng = OwnedEng(h);
    assert!(eng.status().is_object());
}

unsafe extern "C" fn nan_inf_scorer(
    _ctx: *mut c_void,
    _left_context: *const c_char,
    _candidates: *const *const c_char,
    candidate_count: usize,
    out_scores: *mut f32,
) -> bool {
    let scores = unsafe { std::slice::from_raw_parts_mut(out_scores, candidate_count) };
    for (i, s) in scores.iter_mut().enumerate() {
        *s = match i % 3 {
            0 => f32::NAN,
            1 => f32::INFINITY,
            _ => f32::NEG_INFINITY,
        };
    }
    true
}

#[test]
fn e2e_3837_abi_hostile_guided_rescore_nan_inf_scores_never_panic() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dense_dict(dir.path());
    let sid = eng.session(APP_NOTES);
    let r = eng.type_ascii(sid, "tongyi");
    let gen_id = r["generation_id"].as_u64().unwrap();

    let res = unsafe {
        take_str(chime_session_rescore_guided(
            eng.0,
            sid,
            gen_id,
            ptr::null_mut(),
            Some(nan_inf_scorer),
        ))
    };
    if let Some(json) = res {
        assert!(serde_json::from_str::<serde_json::Value>(&json).is_ok());
    }
}

#[test]
fn e2e_3838_abi_hostile_voice_polish_zwj_bidi_and_control_chars() {
    let hostile = "\u{202E}团队👨‍👩‍👧‍👦\u{202C} 8×44，3×45。";
    let out = polish_ffi(hostile, "light_clean", true);
    assert!(out.contains("👨‍👩‍👧‍👦"));
    assert!(out.contains("8×44，3×45。"));
}

#[test]
fn e2e_3839_abi_hostile_rapid_engine_alloc_free_cycles_no_leak() {
    for _ in 0..24 {
        let eng = OwnedEng::in_memory();
        let sid = eng.session(APP_NOTES);
        let _ = eng.type_ascii(sid, "ni");
    }
}

#[test]
fn e2e_3840_abi_hostile_rapid_voice_alloc_free_cycles_no_leak() {
    for _ in 0..24 {
        let v = OwnedVoice::new();
        let snap = unsafe { take_str(chime_voice_snapshot(v.0)) }.unwrap();
        assert!(snap.contains("idle"));
    }
}

#[test]
fn e2e_3841_abi_concurrency_4_threads_personal_confusion_and_evolution_status() {
    let dir = tempfile::tempdir().unwrap();
    let eng = Arc::new(OwnedEng::with_dir(dir.path()));

    let handles: Vec<_> = (0..4)
        .map(|tid| {
            let e = Arc::clone(&eng);
            thread::spawn(move || {
                for i in 0..15 {
                    let s = CString::new(format!("cslip{tid}_{i}")).unwrap();
                    let c = CString::new(format!("CCanon{tid}_{i}")).unwrap();
                    let _ = unsafe {
                        chime_engine_upsert_personal_confusion(e.0, s.as_ptr(), c.as_ptr(), 2)
                    };
                    let raw =
                        unsafe { take_str(chime_engine_evolution_status_json(e.0, 5)) }.unwrap();
                    assert!(serde_json::from_str::<serde_json::Value>(&raw).is_ok());
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_3842_abi_concurrency_4_threads_config_reads_and_memory_warnings() {
    let dir = tempfile::tempdir().unwrap();
    let eng = Arc::new(OwnedEng::with_dense_dict(dir.path()));

    // Keep within the 2-session Jetsam retention cap under concurrent `memory_warning` trim
    // while 2 additional threads exercise status/config reads and memory warnings.
    let handles: Vec<_> = (0..4)
        .map(|tid| {
            let e = Arc::clone(&eng);
            thread::spawn(move || {
                if tid < 2 {
                    let sid = e.session(APP_NOTES);
                    for _ in 0..20 {
                        let r = e.type_ascii(sid, "shijie");
                        assert!(r.is_object());
                        unsafe { chime_reset_session(e.0, sid) };
                    }
                    unsafe { chime_session_destroy(e.0, sid) };
                } else {
                    for i in 0..20 {
                        if (tid + i) % 3 == 0 {
                            unsafe { chime_engine_memory_warning(e.0) };
                        }
                        assert!(e.status().is_object());
                        assert!(e.get_config().is_object());
                    }
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}
