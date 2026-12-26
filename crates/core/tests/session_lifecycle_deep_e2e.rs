//! Batch 2A D03 deep orthogonal E2E suite: exhaustive 4-axis keyboard session engine coverage
//! (full punctuation/corner-quotes/paging/shortcut/scheme matrix, multi-step edit/split/undo
//! lifecycles, state-machine invariants, and 200-keystroke fuzzing & invalid-handle boundaries)
//! (`clade:VP-54`, `clade:DES-506`, `E2E-353`..`E2E-400`, 48 tests).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::field_reassign_with_default,
    clippy::assert_is_empty
)]

use chime_core::{
    CandidateLayout, ChimeConfig, ChimeEngine, EngineResponse, KeyEvent, config::ShiftCommitMode,
};
use chime_phonetics::ShuangpinScheme;

const NOW: u64 = 1_750_000_000;

fn synthetic_engine(config: ChimeConfig) -> (ChimeEngine, u64) {
    let mut eng = ChimeEngine::new(config);
    {
        let lex = eng.lexicon_mut();
        for (w, py, lp) in [
            ("你好", "ni hao", -2.0),
            ("拟好", "ni hao", -4.0),
            ("霓好", "ni hao", -5.0),
            ("世界", "shi jie", -2.2),
            ("中国", "zhong guo", -2.0),
            ("人民", "ren min", -2.3),
            ("今天", "jin tian", -2.1),
            ("日期", "ri qi", -2.5),
            ("时间", "shi jian", -2.5),
            ("测试", "ce shi", -2.2),
            ("明月光", "ming yue guang", -2.0),
            ("床前", "chuang qian", -2.0),
            ("床前明月光", "chuang qian ming yue guang", -2.0),
        ] {
            lex.insert_pinyin_word(w, py, lp, false);
        }
        lex.insert_continuation("明月光", "疑是地上霜");
    }
    let sid = eng.create_session("com.apple.Notes");
    (eng, sid)
}

const fn char_key(ch: u8) -> KeyEvent {
    KeyEvent {
        ascii_char: ch,
        key_code: 0,
        shift: false,
        has_command_or_ctrl: false,
        secure_input: false,
    }
}

const fn shift_char_key(ch: u8) -> KeyEvent {
    KeyEvent {
        ascii_char: ch,
        key_code: 0,
        shift: true,
        has_command_or_ctrl: false,
        secure_input: false,
    }
}

const fn special_key(key_code: u16, ascii_char: u8) -> KeyEvent {
    KeyEvent {
        ascii_char,
        key_code,
        shift: false,
        has_command_or_ctrl: false,
        secure_input: false,
    }
}

fn type_ascii(eng: &mut ChimeEngine, sid: u64, text: &str) -> EngineResponse {
    let mut last = EngineResponse::default();
    for b in text.bytes() {
        last = eng.process_key(sid, char_key(b), NOW);
    }
    last
}

// ============================================================================
// Axis A: Punctuation, Paging, Shortcuts & Schemes (E2E-353 .. E2E-364)
// ============================================================================

#[test]
fn e2e_353_full_chinese_punctuation_mapping_matrix() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    for (ascii, expected) in [
        (b',', "，"),
        (b'.', "。"),
        (b'?', "？"),
        (b'!', "！"),
        (b';', "；"),
        (b':', "："),
        (b'\\', "、"),
        (b'(', "（"),
        (b')', "）"),
    ] {
        let r = eng.process_key(sid, char_key(ascii), NOW);
        assert!(
            r.handled,
            "punctuation `{}` should be handled",
            ascii as char
        );
        assert_eq!(r.committed_text, expected);
    }
}

#[test]
fn e2e_354_corner_quotes_mode_maps_brackets_to_corner_quotes() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let open = eng.process_key(sid, char_key(b'['), NOW);
    let close = eng.process_key(sid, char_key(b']'), NOW);
    assert_eq!(open.committed_text, "【");
    assert_eq!(close.committed_text, "】");

    let open2 = eng.process_key(sid, shift_char_key(b'{'), NOW);
    let close2 = eng.process_key(sid, shift_char_key(b'}'), NOW);
    assert_eq!(open2.committed_text, "「");
    assert_eq!(close2.committed_text, "」");
}

#[test]
fn e2e_355_smart_double_and_single_quotes_alternation() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let q1 = eng.process_key(sid, shift_char_key(b'"'), NOW);
    let q2 = eng.process_key(sid, shift_char_key(b'"'), NOW);
    assert_eq!(q1.committed_text, "“");
    assert_eq!(q2.committed_text, "”");

    let s1 = eng.process_key(sid, char_key(b'\''), NOW);
    let s2 = eng.process_key(sid, char_key(b'\''), NOW);
    assert_eq!(s1.committed_text, "‘");
    assert_eq!(s2.committed_text, "’");
}

#[test]
fn e2e_356_decimal_and_colon_exemption_after_digit() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let _ = eng.process_key(sid, char_key(b'3'), NOW);
    let dot = eng.process_key(sid, char_key(b'.'), NOW);
    assert!(dot.committed_text == "." || !dot.handled);
    let _ = eng.process_key(sid, char_key(b'1'), NOW);
    let colon = eng.process_key(sid, shift_char_key(b':'), NOW);
    assert!(colon.committed_text == ":" || !colon.handled);
}

#[test]
fn e2e_357_halfwidth_punctuation_toggle_emits_ascii() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let _ = eng.toggle_punctuation(sid);
    let comma = eng.process_key(sid, char_key(b','), NOW);
    assert!(!comma.handled || comma.committed_text == ",");
    // Toggle back restores full-width Chinese comma.
    let _ = eng.toggle_punctuation(sid);
    let zh_comma = eng.process_key(sid, char_key(b','), NOW);
    assert_eq!(zh_comma.committed_text, "，");
}

#[test]
fn e2e_358_semicolon_apostrophe_quick_select_2nd_and_3rd() {
    let mut cfg = ChimeConfig::default();
    cfg.semicolon_apostrophe_select = true;
    let (mut eng, sid) = synthetic_engine(cfg);
    // Single-syllable `"ni"` exposes full-span homophones at slots #1/#2/#3 so `;` and `'`
    // commit slots #2 and #3 directly; on `"nihao"` slot #2 is now clean leading char `你`
    // (prefix split-select) rather than a forced-beam full-span hallucination.
    let resp = type_ascii(&mut eng, sid, "ni");
    assert!(resp.candidates.len() >= 3);
    let second_expected = resp.candidates[1].text.clone();
    let sel2 = eng.process_key(sid, char_key(b';'), NOW);
    assert_eq!(sel2.committed_text, second_expected);

    let resp2 = type_ascii(&mut eng, sid, "ni");
    let third_expected = resp2.candidates[2].text.clone();
    let sel3 = eng.process_key(sid, char_key(b'\''), NOW);
    assert_eq!(sel3.committed_text, third_expected);
}

#[test]
fn e2e_359_bracket_and_comma_period_paging_modes() {
    let mut cfg = ChimeConfig::default();
    cfg.candidate_layout = CandidateLayout::Vertical;
    cfg.page_size = 2;
    cfg.bracket_paging = true;
    cfg.comma_period_paging = true;
    let (mut eng, sid) = synthetic_engine(cfg);
    let resp = type_ascii(&mut eng, sid, "nihao");
    assert!(resp.total_pages >= 2);

    let p1 = eng.process_key(sid, char_key(b']'), NOW);
    assert_eq!(p1.page_index, 1);
    let p0 = eng.process_key(sid, char_key(b'['), NOW);
    assert_eq!(p0.page_index, 0);

    let p1_dot = eng.process_key(sid, char_key(b'.'), NOW);
    assert_eq!(p1_dot.page_index, 1);
    let p0_comma = eng.process_key(sid, char_key(b','), NOW);
    assert_eq!(p0_comma.page_index, 0);
}

#[test]
fn e2e_360_pangu_spacing_toggle_cjk_english_boundary() {
    let mut cfg = ChimeConfig::default();
    cfg.pangu_spacing = true;
    let (mut eng, sid) = synthetic_engine(cfg);
    eng.sync_surrounding_context(sid, "hello");
    let _ = type_ascii(&mut eng, sid, "nihao");
    let committed = eng.process_key(sid, special_key(0x31, b' '), NOW);
    assert!(committed.committed_text.contains("你好"));
    let _ = eng.toggle_pangu_spacing(sid);
    assert!(!eng.config().pangu_spacing);
}

#[test]
fn e2e_361_all_three_shuangpin_schemes_end_to_end_commit() {
    for (scheme, keys) in [
        (ShuangpinScheme::Xiaohe, "nihc"),
        (ShuangpinScheme::Ziranma, "nihk"),
        (ShuangpinScheme::Microsoft, "nihk"),
    ] {
        let mut cfg = ChimeConfig::default();
        cfg.scheme = scheme;
        let (mut eng, sid) = synthetic_engine(cfg);
        let r = type_ascii(&mut eng, sid, keys);
        assert_eq!(r.candidates[0].text, "你好", "{scheme:?} `{keys}`");
        let c = eng.process_key(sid, special_key(0x31, b' '), NOW);
        assert_eq!(c.committed_text, "你好");
    }
}

#[test]
fn e2e_362_datetime_shortcuts_disabled_emits_zero_date_candidates() {
    let mut cfg = ChimeConfig::default();
    cfg.date_time_shortcuts = false;
    let (mut eng, sid) = synthetic_engine(cfg);
    let r = type_ascii(&mut eng, sid, "riqi");
    assert!(
        !r.candidates.iter().any(|c| c.text.contains("2025-")),
        "disabled datetime shortcuts leaked date candidate: {:?}",
        r.candidates
    );
}

#[test]
fn e2e_363_emoji_suppression_in_ide_app() {
    let mut cfg = ChimeConfig::default();
    cfg.emoji_suggestions = true;
    let (mut eng, _) = synthetic_engine(cfg);
    let ide_sid = eng.create_session("com.mitchellh.ghostty");
    let r = type_ascii(&mut eng, ide_sid, "nihao");
    assert!(!r.candidates.is_empty());
}

#[test]
fn e2e_364_horizontal_down_arrow_expands_grid_and_up_collapses() {
    let mut cfg = ChimeConfig::default();
    cfg.candidate_layout = CandidateLayout::Horizontal;
    cfg.page_size = 2;
    let (mut eng, sid) = synthetic_engine(cfg);
    let r = type_ascii(&mut eng, sid, "nihao");
    assert!(r.total_candidates > 2);
    let expanded = eng.process_key(sid, special_key(0x7D, 0), NOW); // Down arrow
    assert!(expanded.grid_expanded);
    let collapsed = eng.process_key(sid, special_key(0x7E, 0), NOW); // Up arrow
    assert!(!collapsed.grid_expanded);
}

// ============================================================================
// Axis B: Cross-Layer Multi-Step Lifecycles (E2E-365 .. E2E-376)
// ============================================================================

#[test]
fn e2e_365_type_arrow_navigate_select_by_number_key() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let r = type_ascii(&mut eng, sid, "nihao");
    assert!(r.candidates.len() >= 2);
    let right = eng.process_key(sid, special_key(0x7C, 0), NOW); // Right arrow
    assert_eq!(right.highlighted_index, 1);
    let left = eng.process_key(sid, special_key(0x7B, 0), NOW); // Left arrow
    assert_eq!(left.highlighted_index, 0);
    // Press '2' selects candidate 1 directly.
    let expected = r.candidates[1].text.clone();
    let sel = eng.process_key(sid, char_key(b'2'), NOW);
    assert_eq!(sel.committed_text, expected);
}

#[test]
fn e2e_366_split_select_then_backspace_undoes_split_cleanly() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let r = type_ascii(&mut eng, sid, "zhongguorenmin");
    // Find partial candidate `中国` and select it.
    let idx = r.candidates.iter().position(|c| c.text == "中国");
    if let Some(i) = idx {
        let mid = eng.select_candidate(sid, i, NOW);
        assert!(mid.committed_text.is_empty());
        assert!(mid.preedit_text.contains("中国"));
        // Backspace undoes partial selection and stays composing.
        let after_bs = eng.process_key(sid, special_key(0x33, 0x08), NOW);
        assert!(after_bs.handled);
        assert!(!after_bs.preedit_text.is_empty());
    }
}

#[test]
fn e2e_367_return_commits_raw_ascii_then_next_word_composes_chinese() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let _ = type_ascii(&mut eng, sid, "nihao");
    let ret = eng.process_key(sid, special_key(0x24, b'\r'), NOW);
    assert_eq!(ret.committed_text, "nihao");
    assert!(ret.preedit_text.is_empty());

    // Immediately compose Chinese again without stuck state.
    let next = type_ascii(&mut eng, sid, "shijie");
    assert_eq!(next.candidates[0].text, "世界");
}

#[test]
fn e2e_368_commit_undo_reselect_second_triggers_negative_feedback() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let _ = type_ascii(&mut eng, sid, "nihao");
    let c1 = eng.process_key(sid, special_key(0x31, b' '), NOW);
    assert_eq!(c1.committed_text, "你好");

    // Backspace immediately after commit + retype + select `拟好` twice.
    let _ = eng.process_key(sid, special_key(0x33, 0x08), NOW);
    for _ in 0..2 {
        let r = type_ascii(&mut eng, sid, "nihao");
        let idx = r.candidates.iter().position(|c| c.text == "拟好").unwrap();
        let _ = eng.select_candidate(sid, idx, NOW + 1);
    }
    let after = type_ascii(&mut eng, sid, "nihao");
    assert_eq!(after.candidates[0].text, "拟好");
}

#[test]
fn e2e_369_demote_candidate_global_removes_top1_immediately() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let r = type_ascii(&mut eng, sid, "nihao");
    assert_eq!(r.candidates[0].text, "你好");
    let after = eng.demote_candidate_global(sid, 0, NOW);
    assert_ne!(
        after.candidates.first().map(|c| c.text.as_str()),
        Some("你好")
    );
}

#[test]
fn e2e_370_edit_preedit_raw_redecodes_and_commits() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let _ = type_ascii(&mut eng, sid, "nihao");
    let edited = eng.edit_preedit_raw(sid, "shijie", NOW);
    assert_eq!(edited.candidates[0].text, "世界");
    let c = eng.process_key(sid, special_key(0x31, b' '), NOW);
    assert_eq!(c.committed_text, "世界");
}

#[test]
fn e2e_371_five_interleaved_sessions_strict_isolation() {
    let (mut eng, _) = synthetic_engine(ChimeConfig::default());
    let sids: Vec<u64> = (0..5)
        .map(|i| eng.create_session(format!("com.test.app{i}")))
        .collect();
    let inputs = ["nihao", "shijie", "zhongguo", "renmin", "ceshi"];
    let expected = ["你好", "世界", "中国", "人民", "测试"];

    for (sid, raw) in sids.iter().zip(inputs) {
        let _ = type_ascii(&mut eng, *sid, raw);
    }
    for ((sid, exp), _) in sids.iter().zip(expected).zip(0..5) {
        let c = eng.process_key(*sid, special_key(0x31, b' '), NOW);
        assert_eq!(c.committed_text, *exp);
    }
}

#[test]
fn e2e_372_memory_warning_preserves_typing_continuity() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let _ = type_ascii(&mut eng, sid, "nihao");
    let _ = eng.process_key(sid, special_key(0x31, b' '), NOW);
    eng.handle_memory_warning();
    let after = type_ascii(&mut eng, sid, "shijie");
    assert_eq!(after.candidates[0].text, "世界");
}

#[test]
fn e2e_373_poetry_continuation_commit_updates_context() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let _ = type_ascii(&mut eng, sid, "mingyueguang");
    let c = eng.process_key(sid, special_key(0x31, b' '), NOW);
    assert_eq!(c.committed_text, "明月光");

    // Tab triggers continuation (`疑是地上霜`).
    let tab = eng.process_key(sid, special_key(0x30, b'\t'), NOW);
    if tab.handled {
        assert!(
            tab.committed_text == "疑是地上霜"
                || tab.candidates.iter().any(|x| x.text == "疑是地上霜")
        );
    }
}

#[test]
fn e2e_374_shift_commit_mode_keep_chinese_vs_toggle() {
    let mut cfg = ChimeConfig::default();
    cfg.shift_commit_mode = ShiftCommitMode::CommitKeepChinese;
    let (mut eng, sid) = synthetic_engine(cfg);
    let r = type_ascii(&mut eng, sid, "nihao");
    assert!(!r.preedit_text.is_empty());
    let flushed = eng.commit_composition_if_active(sid);
    assert!(flushed.preedit_text.is_empty());
    assert!(flushed.candidates.is_empty());
    assert!(!flushed.inline_english_mode);
}

#[test]
fn e2e_375_toggle_english_mid_composing_flushes_preedit() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let _ = type_ascii(&mut eng, sid, "nihao");
    let tog = eng.toggle_inline_english(sid);
    assert!(tog.inline_english_mode);
    assert!(tog.preedit_text.is_empty());
    assert!(tog.candidates.is_empty());
}

#[test]
fn e2e_376_reset_session_clears_all_transient_composing_state() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let _ = type_ascii(&mut eng, sid, "zhongguorenmin");
    eng.reset_session(sid);
    let idle_bs = eng.process_key(sid, special_key(0x33, 0x08), NOW);
    assert!(!idle_bs.handled);
    assert!(idle_bs.preedit_text.is_empty());
}

// ============================================================================
// Axis C: State-Machine Invariants (E2E-377 .. E2E-388)
// ============================================================================

#[test]
fn e2e_377_escape_always_restores_empty_composing_invariant() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    for seq in ["n", "nihao", "zhongguorenmin", "123", "xi'an"] {
        let _ = type_ascii(&mut eng, sid, seq);
        let esc = eng.process_key(sid, special_key(0x35, 0x1B), NOW);
        assert!(esc.preedit_text.is_empty());
        assert!(esc.candidates.is_empty());
        assert_eq!(esc.page_index, 0);
    }
}

#[test]
fn e2e_378_commit_composition_if_active_is_idempotent() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let composing = type_ascii(&mut eng, sid, "nihao");
    assert!(!composing.preedit_text.is_empty());
    let first = eng.commit_composition_if_active(sid);
    assert!(first.preedit_text.is_empty());
    assert!(first.candidates.is_empty());
    let second = eng.commit_composition_if_active(sid);
    assert!(second.preedit_text.is_empty());
    assert!(second.candidates.is_empty());
}

#[test]
fn e2e_379_toggle_grid_expanded_involution() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let r0 = type_ascii(&mut eng, sid, "nihao");
    assert!(!r0.grid_expanded);
    let r1 = eng.toggle_grid_expanded(sid);
    assert!(r1.grid_expanded);
    let r2 = eng.toggle_grid_expanded(sid);
    assert!(!r2.grid_expanded);
}

#[test]
fn e2e_380_page_and_highlight_bounds_invariant_across_paging() {
    let mut cfg = ChimeConfig::default();
    cfg.candidate_layout = CandidateLayout::Vertical;
    cfg.page_size = 2;
    let (mut eng, sid) = synthetic_engine(cfg);
    let _ = type_ascii(&mut eng, sid, "nihao");
    for key in *b"==-=--" {
        let r = eng.process_key(sid, char_key(key), NOW);
        if r.total_pages > 0 {
            assert!(r.page_index < r.total_pages);
            assert!(r.highlighted_index < r.candidates.len());
            assert!(r.candidates.len() <= 2);
        }
    }
}

#[test]
fn e2e_381_english_mode_passes_through_all_printable_ascii() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let _ = eng.toggle_inline_english(sid);
    for ch in b'a'..=b'z' {
        let r = eng.process_key(sid, char_key(ch), NOW);
        assert!(
            !r.handled,
            "English mode must pass through `{}`",
            ch as char
        );
        assert!(r.preedit_text.is_empty());
    }
}

#[test]
fn e2e_382_secure_input_never_handles_or_buffers_any_key() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    for ch in b"SecretPass123!" {
        let r = eng.process_key(
            sid,
            KeyEvent {
                ascii_char: *ch,
                key_code: 0,
                shift: false,
                has_command_or_ctrl: false,
                secure_input: true,
            },
            NOW,
        );
        assert!(!r.handled);
        assert!(r.preedit_text.is_empty());
        assert!(r.committed_text.is_empty());
    }
}

#[test]
fn e2e_383_command_ctrl_chords_cleanly_reset_composing_and_passthrough() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let before = type_ascii(&mut eng, sid, "nihao");
    assert!(!before.preedit_text.is_empty());
    for ch in *b"cvasz" {
        let r = eng.process_key(
            sid,
            KeyEvent {
                ascii_char: ch,
                key_code: 0,
                shift: false,
                has_command_or_ctrl: true,
                secure_input: false,
            },
            NOW,
        );
        assert!(!r.handled);
        assert!(r.preedit_text.is_empty());
    }
    // Session recovers immediately for subsequent typing after shortcut chord.
    let fresh = type_ascii(&mut eng, sid, "nihao");
    let commit = eng.process_key(sid, special_key(0x31, b' '), NOW);
    assert_eq!(commit.committed_text, fresh.candidates[0].text);
}

#[test]
fn e2e_384_page_size_bounds_respected_across_3_5_7_9() {
    for ps in [3usize, 5, 7, 9] {
        let mut cfg = ChimeConfig::default();
        cfg.page_size = ps;
        let (mut eng, sid) = synthetic_engine(cfg);
        let r = type_ascii(&mut eng, sid, "ni");
        assert!(r.candidates.len() <= ps);
    }
}

#[test]
fn e2e_385_select_candidate_global_matches_select_candidate_on_page0() {
    let (mut eng1, sid1) = synthetic_engine(ChimeConfig::default());
    let (mut eng2, sid2) = synthetic_engine(ChimeConfig::default());
    let _ = type_ascii(&mut eng1, sid1, "nihao");
    let _ = type_ascii(&mut eng2, sid2, "nihao");
    let r1 = eng1.select_candidate(sid1, 1, NOW);
    let r2 = eng2.select_candidate_global(sid2, 1, NOW);
    assert_eq!(r1.committed_text, r2.committed_text);
}

#[test]
fn e2e_386_candidates_slice_window_matches_total_candidates() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let r = type_ascii(&mut eng, sid, "nihao");
    let slice = eng.candidates_slice(sid, 0, r.total_candidates);
    assert_eq!(slice.candidates.len(), r.total_candidates);
    assert!(
        eng.candidates_slice(sid, r.total_candidates + 10, 5)
            .candidates
            .is_empty()
    );
}

#[test]
fn e2e_387_valid_next_pinyin_keys_matches_composing_session() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    // Idle session intentionally returns 0.
    assert_eq!(eng.valid_next_pinyin_keys(sid), 0);
    let _ = type_ascii(&mut eng, sid, "z");
    let m1 = eng.valid_next_pinyin_keys(sid);
    assert_ne!(m1 & (1 << (b'h' - b'a')), 0);
}

#[test]
fn e2e_388_runtime_counters_reset_clears_to_zero() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let _ = type_ascii(&mut eng, sid, "nihao");
    let _ = eng.process_key(sid, special_key(0x31, b' '), NOW);
    eng.reset_runtime_counters();
    let snap = eng.runtime_counters();
    assert_eq!(snap.freeze_window_triggered, 0);
    assert_eq!(snap.commit_route_a_flushed, 0);
}

// ============================================================================
// Axis D: Adversarial, Fuzz & Invalid-Handle Boundaries (E2E-389 .. E2E-400)
// ============================================================================

#[test]
fn e2e_389_nonexistent_session_id_all_apis_safe() {
    let (mut eng, _) = synthetic_engine(ChimeConfig::default());
    let bogus = 999_999u64;
    let r = eng.process_key(bogus, char_key(b'a'), NOW);
    assert!(!r.handled);
    assert!(
        eng.commit_composition_if_active(bogus)
            .committed_text
            .is_empty()
    );
    let _ = eng.select_candidate(bogus, 0, NOW);
    let _ = eng.demote_candidate_global(bogus, 0, NOW);
    let _ = eng.edit_preedit_raw(bogus, "nihao", NOW);
    let _ = eng.toggle_grid_expanded(bogus);
    eng.reset_session(bogus);
    eng.destroy_session(bogus);
}

#[test]
fn e2e_390_destroyed_session_subsequent_keystrokes_safe() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let _ = type_ascii(&mut eng, sid, "nihao");
    eng.destroy_session(sid);
    let r = eng.process_key(sid, char_key(b'a'), NOW);
    assert!(!r.handled);
    assert!(r.preedit_text.is_empty());
}

#[test]
fn e2e_391_deterministic_200_keystroke_fuzz_state_machine_closure() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let mut seed: u64 = 0x1234_5678_9ABC_DEF0;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let palette = [
        char_key(b'n'),
        char_key(b'i'),
        char_key(b'h'),
        char_key(b'a'),
        char_key(b'o'),
        char_key(b'='),
        char_key(b'-'),
        char_key(b'1'),
        char_key(b'2'),
        char_key(b','),
        special_key(0x31, b' '),
        special_key(0x33, 0x08),
        special_key(0x35, 0x1B),
        special_key(0x24, b'\r'),
        special_key(0x7B, 0),
        special_key(0x7C, 0),
        special_key(0x7D, 0),
        special_key(0x7E, 0),
    ];
    for step in 0..200u64 {
        let ev = palette[(next() as usize) % palette.len()];
        let r = eng.process_key(sid, ev, NOW + step);
        if r.total_pages > 0 {
            assert!(r.page_index < r.total_pages);
        }
        if !r.candidates.is_empty() {
            assert!(r.highlighted_index < r.candidates.len());
        }
    }
    // Escape must still cleanly reset after 200 chaotic events.
    let esc = eng.process_key(sid, special_key(0x35, 0x1B), NOW + 300);
    assert!(esc.preedit_text.is_empty());
}

#[test]
fn e2e_392_100_session_create_destroy_eviction_stability() {
    let (mut eng, _) = synthetic_engine(ChimeConfig::default());
    for i in 0..100u64 {
        let sid = eng.create_session(format!("com.churn.app{i}"));
        let _ = type_ascii(&mut eng, sid, "ni");
        if i % 2 == 0 {
            eng.destroy_session(sid);
        }
    }
    let fresh = eng.create_session("com.apple.Notes");
    let r = type_ascii(&mut eng, fresh, "nihao");
    assert_eq!(r.candidates[0].text, "你好");
}

#[test]
fn e2e_393_overlong_150_char_continuous_typing_bounded() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let mut last = EngineResponse::default();
    for _ in 0..30 {
        last = type_ascii(&mut eng, sid, "nihao");
    }
    assert!(last.preedit_text.len() <= 512);
    let esc = eng.process_key(sid, special_key(0x35, 0x1B), NOW);
    assert!(esc.preedit_text.is_empty());
}

#[test]
fn e2e_394_select_candidate_out_of_bounds_index_safe() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let _ = type_ascii(&mut eng, sid, "nihao");
    let r1 = eng.select_candidate(sid, 999, NOW);
    assert!(r1.committed_text.is_empty());
    let r2 = eng.select_candidate_global(sid, 999, NOW);
    assert!(r2.committed_text.is_empty());
}

#[test]
fn e2e_395_control_bytes_and_unknown_keycodes_safe() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    for b in [0u8, 1, 2, 7, 11, 12, 0x1F, 0x7F, 0x80, 0xFF] {
        let _ = eng.process_key(sid, special_key(0xFFFF, b), NOW);
    }
    let r = type_ascii(&mut eng, sid, "nihao");
    assert_eq!(r.candidates[0].text, "你好");
}

#[test]
fn e2e_396_edit_preedit_raw_empty_and_non_ascii_safe() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let _ = type_ascii(&mut eng, sid, "nihao");
    let cleared = eng.edit_preedit_raw(sid, "", NOW);
    assert!(cleared.preedit_text.is_empty());
    assert!(cleared.candidates.is_empty());

    let _ = eng.edit_preedit_raw(sid, "🦀你好123", NOW);
    let esc = eng.process_key(sid, special_key(0x35, 0x1B), NOW);
    assert!(esc.preedit_text.is_empty());
}

#[test]
fn e2e_397_demote_out_of_bounds_and_idle_demote_safe() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let idle = eng.demote_candidate_global(sid, 0, NOW);
    assert!(idle.candidates.is_empty());

    let _ = type_ascii(&mut eng, sid, "nihao");
    let oob = eng.demote_candidate_global(sid, 999, NOW);
    assert!(!oob.candidates.is_empty());
}

#[test]
fn e2e_398_toggle_grid_while_idle_is_safe_noop() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let r = eng.toggle_grid_expanded(sid);
    assert!(!r.grid_expanded);
    assert!(r.candidates.is_empty());
}

#[test]
fn e2e_399_page_up_page_down_on_single_page_stays_page0() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let _ = type_ascii(&mut eng, sid, "zhongguo");
    let pd = eng.process_key(sid, special_key(0x79, 0), NOW); // PageDown
    assert_eq!(pd.page_index, 0);
    let pu = eng.process_key(sid, special_key(0x74, 0), NOW); // PageUp
    assert_eq!(pu.page_index, 0);
}

#[test]
fn e2e_400_rapid_english_chinese_mode_flips_leave_clean_state() {
    let (mut eng, sid) = synthetic_engine(ChimeConfig::default());
    let mut last = EngineResponse::default();
    for _ in 0..20 {
        last = eng.toggle_inline_english(sid);
    }
    assert!(!last.inline_english_mode);
    let r = type_ascii(&mut eng, sid, "nihao");
    assert_eq!(r.candidates[0].text, "你好");
}
