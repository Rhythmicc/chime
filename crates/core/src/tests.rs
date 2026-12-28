use super::*;
use crate::voice_bridge::{
    generate_filler_deletion_proposals, is_high_information_entity, is_phonetic_repair_of_voice,
    strip_custom_voice_fillers,
};

fn key(ascii_char: u8, key_code: u16) -> KeyEvent {
    KeyEvent {
        ascii_char,
        key_code,
        shift: false,
        has_command_or_ctrl: false,
        secure_input: false,
    }
}

#[test]
fn test_should_auto_commit_candidate_and_fullwidth_punctuation_on_comma() {
    let mut engine = ChimeEngine::default();
    let sid = engine.create_session("md.obsidian");
    for b in *b"nihao" {
        let _ = engine.process_key(sid, key(b, 0), 100);
    }
    let resp = engine.process_key(sid, key(b',', 0x2B), 100);
    assert_eq!(resp.committed_text, "你好，");
    assert_eq!(resp.preedit_text, "");
}

#[test]
fn test_corner_quotes_commit_preedit_with_or_without_bracket_paging() {
    for paging in [false, true] {
        for (ascii, code, quote) in [(b'{', 0x21, "「"), (b'}', 0x1E, "」")] {
            let mut engine = ChimeEngine::default();
            let mut cfg = engine.config().clone();
            cfg.bracket_paging = paging;
            engine
                .update_config(cfg)
                .unwrap_or_else(|_| std::process::abort());
            let sid = engine.create_session("md.obsidian");
            let shifted = KeyEvent {
                shift: true,
                ..key(ascii, code)
            };
            let idle = engine.process_key(sid, shifted, 100);
            assert!(idle.handled);
            assert_eq!(idle.committed_text, quote);
            assert!(!idle.inline_english_mode);
            engine.reset_session(sid);
            for b in *b"nihao" {
                let _ = engine.process_key(sid, key(b, 0), 100);
            }
            let resp = engine.process_key(sid, shifted, 100);
            assert!(resp.handled);
            assert_eq!(resp.committed_text, format!("你好{quote}"));
            assert_eq!(resp.preedit_text, "");
            assert_eq!(resp.candidates, [] as [chime_decoder::Candidate; 0]);
            assert!(!resp.inline_english_mode);
        }
    }
}

#[test]
fn test_corner_quotes_do_not_page_and_commit_the_highlighted_candidate() {
    for (ascii, code, quote) in [(b'{', 0x21, "「"), (b'}', 0x1E, "」")] {
        let mut engine = ChimeEngine::default();
        let mut cfg = engine.config().clone();
        cfg.bracket_paging = true;
        cfg.pangu_spacing = false;
        engine
            .update_config(cfg)
            .unwrap_or_else(|_| std::process::abort());
        let sid = engine.create_session("md.obsidian");
        for b in *b"shi" {
            let _ = engine.process_key(sid, key(b, 0), 100);
        }
        let next = engine.process_key(sid, key(b']', 0x1E), 100);
        assert!(next.grid_expanded);
        assert_eq!(next.highlighted_index, 5);
        assert_eq!(next.committed_text, "");
        let prev = engine.process_key(sid, key(b'[', 0x21), 100);
        assert_eq!(prev.page_index, 0);
        assert_eq!(prev.committed_text, "");
        let paged = engine.process_key(sid, key(b']', 0x1E), 100);
        assert_eq!(paged.page_index, 1);
        let selected = paged.candidates[paged.highlighted_index].text.clone();
        let resp = engine.process_key(
            sid,
            KeyEvent {
                shift: true,
                ..key(ascii, code)
            },
            100,
        );
        assert!(resp.handled);
        assert_eq!(resp.committed_text, format!("{selected}{quote}"));
        assert_eq!(resp.preedit_text, "");
        assert_eq!(resp.candidates, [] as [chime_decoder::Candidate; 0]);
    }
}

#[test]
fn test_paging_keys_auto_expand_grid_in_horizontal_layout_only() {
    let mut engine = ChimeEngine::default();
    let sid = engine.create_session("md.obsidian");
    for b in *b"shi" {
        let _ = engine.process_key(sid, key(b, 0), 100);
    }

    // `=` (next page) auto-expands the 5x5 grid in horizontal layout and advances one compact page.
    let expanded = engine.process_key(sid, key(b'=', 0x18), 100);
    assert!(expanded.grid_expanded);
    assert_eq!(expanded.highlighted_index, 5);
    assert!(expanded.candidates.len() > 5);

    // Once expanded, paging moves by full grid pages (25).
    let grid_page = engine.process_key(sid, key(b'=', 0x18), 100);
    assert!(grid_page.grid_expanded);
    assert_eq!(grid_page.page_index, 1);
    assert_eq!(grid_page.highlighted_index, 0);

    // Escape collapses back to the compact bar without cancelling composition.
    let collapsed = engine.process_key(sid, key(0, 0x35), 100);
    assert!(!collapsed.grid_expanded);
    assert_ne!(collapsed.preedit_text, "");

    // PageDown & PageUp also auto-expand in horizontal layout.
    let page_down = engine.process_key(sid, key(0, 0x79), 100);
    assert!(page_down.grid_expanded);
    let _ = engine.process_key(sid, key(0, 0x35), 100);
    let page_up = engine.process_key(sid, key(0, 0x74), 100);
    assert!(page_up.grid_expanded);

    // Vertical layout keeps paging vertically without forcing 5x5 horizontal grid expansion.
    let mut vcfg = engine.config().clone();
    vcfg.candidate_layout = CandidateLayout::Vertical;
    engine
        .update_config(vcfg)
        .unwrap_or_else(|_| std::process::abort());
    let vsid = engine.create_session("md.obsidian");
    for b in *b"shi" {
        let _ = engine.process_key(vsid, key(b, 0), 100);
    }
    let vpaged = engine.process_key(vsid, key(b'=', 0x18), 100);
    assert!(!vpaged.grid_expanded);
    assert_eq!(vpaged.page_index, 1);
}

#[test]
fn test_corner_quotes_respect_punctuation_and_english_modes() {
    let mut engine = ChimeEngine::default();
    let sid = engine.create_session("md.obsidian");
    assert!(!engine.toggle_punctuation(sid).chinese_punctuation);
    for (ascii, code) in [(b'{', 0x21), (b'}', 0x1E)] {
        let event = KeyEvent {
            shift: true,
            ..key(ascii, code)
        };
        let resp = engine.process_key(sid, event, 100);
        assert!(!resp.handled);
        assert_eq!(resp.committed_text, "");
    }
    assert!(engine.toggle_punctuation(sid).chinese_punctuation);
    assert!(engine.toggle_inline_english(sid).inline_english_mode);
    for (ascii, code) in [(b'{', 0x21), (b'}', 0x1E)] {
        let event = KeyEvent {
            shift: true,
            ..key(ascii, code)
        };
        let resp = engine.process_key(sid, event, 100);
        assert!(!resp.handled);
        assert_eq!(resp.committed_text, "");
        assert!(resp.inline_english_mode);
    }
    assert!(!engine.toggle_inline_english(sid).inline_english_mode);
    for (ascii, code, quote) in [(b'{', 0x21, "「"), (b'}', 0x1E, "」")] {
        let event = KeyEvent {
            shift: true,
            ..key(ascii, code)
        };
        for bypass in [
            KeyEvent {
                has_command_or_ctrl: true,
                ..event
            },
            KeyEvent {
                secure_input: true,
                ..event
            },
        ] {
            let resp = engine.process_key(sid, bypass, 100);
            assert!(!resp.handled);
            assert_eq!(resp.committed_text, "");
        }
        let resp = engine.process_key(sid, event, 100);
        assert!(resp.handled);
        assert_eq!(resp.committed_text, quote);
    }
}

#[test]
fn test_should_rollback_typo_correction_on_tab_and_support_step_by_step_prefix() {
    let mut engine = ChimeEngine::default();
    let sid = engine.create_session("md.obsidian");
    let mut last = EngineResponse::default();
    for b in *b"shaung" {
        last = engine.process_key(sid, key(b, 0), 100);
    }
    assert_eq!(last.candidates[0].text, "双");
    assert_eq!(last.candidates[0].kind, MatchKind::TypoCorrected);

    // Press Tab (0x30) -> jumps highlight to un-corrected raw `shaung`!
    let rolled = engine.process_key(sid, key(0, 0x30), 100);
    assert_eq!(rolled.candidates[rolled.highlighted_index].text, "shaung");

    // Reset and test step-by-step partial prefix commit on `jintianwomen`!
    engine.reset_session(sid);
    for b in *b"jintianwomen" {
        last = engine.process_key(sid, key(b, 0), 100);
    }
    assert_eq!(last.preedit_text, "jin'tian'wo'men");
    // Find partial candidate "今天" and select it:
    if let Some(pos) = last.candidates.iter().position(|c| c.text == "今天") {
        let step1 = engine.select_candidate(sid, pos, 100);
        assert_eq!(step1.committed_text, "");
        assert_eq!(step1.preedit_text, "今天 wo'men");
        // Now press Space (0x31) to finish remaining `women` -> commits `"今天我们"`!
        let step2 = engine.process_key(sid, key(b' ', 0x31), 100);
        assert_eq!(step2.committed_text, "今天我们");
    }
}

#[test]
fn test_should_expand_5x5_grid_pick_single_chars_and_learn_online_habits() {
    let mut engine = ChimeEngine::default();
    let sid = engine.create_session("com.mitchellh.ghostty");

    // 1. Cross-commit Pangu spacing (`调整` + `chatgpt` -> `调整 ChatGPT`)
    for b in *b"tiaozheng" {
        let _ = engine.process_key(sid, key(b, 0), 200);
    }
    let c1 = engine.process_key(sid, key(b' ', 0x31), 200);
    assert_eq!(c1.committed_text, "调整");

    for b in *b"chatgpt" {
        let _ = engine.process_key(sid, key(b, 0), 200);
    }
    let c2 = engine.process_key(sid, key(b' ', 0x31), 200);
    assert_eq!(c2.committed_text, " ChatGPT");

    // 2. Press Down Arrow (`0x7D`) on `shi` to expand `5x5` grid (`candidates.len() > 5`)
    for b in *b"shi" {
        let _ = engine.process_key(sid, key(b, 0), 200);
    }
    let expanded = engine.process_key(sid, key(0, 0x7D), 200);
    assert!(expanded.grid_expanded);
    assert!(expanded.candidates.len() > 5);
    let _ = engine.process_key(sid, key(0, 0x35), 200); // collapse grid
    let _ = engine.process_key(sid, key(0, 0x35), 200); // cancel composition

    // 3. Punctuation toggle (`chinese_punctuation = true -> false -> true`)
    let p_off = engine.toggle_punctuation(sid);
    assert!(!p_off.chinese_punctuation);
    let p_on = engine.toggle_punctuation(sid);
    assert!(p_on.chinese_punctuation);

    // 4. `一路 Tab` poetry completion (`tianshengwocai` -> `天生我材必有用` -> `，千金散尽还复来`)
    engine.reset_session(sid);
    for b in *b"tianshengwocai" {
        let _ = engine.process_key(sid, key(b, 0), 200);
    }
    let t1 = engine.process_key(sid, key(0, 0x30), 200);
    assert!(t1.committed_text.contains("必有用"));
    assert_eq!(t1.ghost_text, "，千金散尽还复来");
    let t2 = engine.process_key(sid, key(0, 0x30), 200);
    assert_eq!(t2.committed_text, "，千金散尽还复来");
    assert_eq!(t2.ghost_text, "。烹羊宰牛且为乐");

    // 5. Verify `yueyoubeihuanlihe` -> Space -> `commit_composition_if_active` preserves
    //    `ghost_text = "，人有旦夕祸福"` and `Tab` commits it!
    engine.reset_session(sid);
    for b in *b"yueyoubeihuanlihe" {
        let _ = engine.process_key(sid, key(b, 0), 200);
    }
    let c_moon = engine.process_key(sid, key(b' ', 0x31), 200);
    assert_eq!(c_moon.committed_text, "月有悲欢离合");
    assert_eq!(c_moon.ghost_text, "，人有旦夕祸福");
    // Simulate macOS TSM calling `commitComposition` right after `setMarkedText("")`:
    let after_tsm = engine.commit_composition_if_active(sid);
    assert_eq!(after_tsm.ghost_text, "，人有旦夕祸福");
    let c_next = engine.process_key(sid, key(0, 0x30), 200);
    assert_eq!(c_next.committed_text, "，人有旦夕祸福");

    // 6. Verify single-char habit (`cheng -> 成`) does NOT poison `guochengzhong` (`过程中`), and
    //    idle Backspace (`0x33`) reverts mistaken auto-commits & pops `left_context`!
    for b in *b"cheng" {
        let _ = engine.process_key(sid, key(b, 0), 200);
    }
    let _ = engine.process_key(sid, key(b' ', 0x31), 200);
    let mut gc = EngineResponse::default();
    for b in *b"guochengzhong" {
        gc = engine.process_key(sid, key(b, 0), 200);
    }
    assert_eq!(gc.candidates[0].text, "过程中");
}

#[test]
fn test_pangu_spacing_strictly_cjk_english_boundary_only() {
    let mut engine = ChimeEngine::default();
    let sid = engine.create_session("com.mitchellh.ghostty");

    // 1. Direct boundary helper: ONLY CJK <-> ASCII alnum gets a space; never EN+EN or after space!
    assert_eq!(apply_boundary_pangu_spacing("你好", "Rust", true), " Rust");
    assert_eq!(apply_boundary_pangu_spacing("Rust", "你好", true), " 你好");
    assert_eq!(
        apply_boundary_pangu_spacing("hello", "world", true),
        "world"
    );
    assert_eq!(apply_boundary_pangu_spacing("你好 ", "Rust", true), "Rust");
    assert_eq!(apply_boundary_pangu_spacing("Rust ", "你好", true), "你好");
    assert_eq!(apply_boundary_pangu_spacing("", "Rust", true), "Rust");

    // 2. Typing Chinese then moving cursor (`Left` arrow) or clearing context (`""`) must NOT
    //    insert a stray leading space before an English letter in inline English mode.
    engine.sync_surrounding_context(sid, "你好");
    let _ = engine.toggle_inline_english(sid);
    let _ = engine.process_key(sid, key(0, 0x7B), 300); // Left arrow clears stale CJK
    let after_arrow = engine.process_key(sid, key(b'a', 0), 300);
    assert!(!after_arrow.handled);
    assert_eq!(after_arrow.committed_text, "");

    // 3. After `sync_surrounding_context("hello")` (cursor right after English letter), typing
    //    another English letter NEVER prepends a space!
    engine.sync_surrounding_context(sid, "hello");
    let after_en = engine.process_key(sid, key(b'x', 0), 300);
    assert!(!after_en.handled);
    assert_eq!(after_en.committed_text, "");

    // 4. After `sync_surrounding_context("你好 ")` (space already present), typing English NEVER
    //    inserts a second space!
    engine.sync_surrounding_context(sid, "你好 ");
    let after_space = engine.process_key(sid, key(b'y', 0), 300);
    assert!(!after_space.handled);
    assert_eq!(after_space.committed_text, "");

    // 5. After `sync_surrounding_context("")` (empty field / start of line), typing English clears
    //    stale CJK and NEVER inserts a leading space!
    engine.sync_surrounding_context(sid, "你好");
    engine.sync_surrounding_context(sid, "");
    let at_start = engine.process_key(sid, key(b'z', 0), 300);
    assert!(!at_start.handled);
    assert_eq!(at_start.committed_text, "");
}

#[test]
fn test_should_support_sogou_doubao_usability_settings_pangu_numbers_shift_and_paging() {
    let mut engine = ChimeEngine::default();
    let sid = engine.create_session("md.obsidian");

    // 1. Default `pangu_spacing = true`: symmetric spacing around numbers (`我有 100 个`)
    for b in *b"woyou" {
        let _ = engine.process_key(sid, key(b, 0), 300);
    }
    let r_woyou = engine.process_key(sid, key(b' ', 0x31), 300);
    assert_eq!(r_woyou.committed_text, "我有");

    let r_d1 = engine.process_key(sid, key(b'1', 0x12), 300);
    assert!(r_d1.handled);
    assert_eq!(r_d1.committed_text, " 1");
    let r_d0 = engine.process_key(sid, key(b'0', 0x1D), 300);
    assert!(!r_d0.handled); // subsequent digits pass through natively
    let _ = engine.process_key(sid, key(b'0', 0x1D), 300);

    for b in *b"ge" {
        let _ = engine.process_key(sid, key(b, 0), 300);
    }
    let r_ge = engine.process_key(sid, key(b' ', 0x31), 300);
    assert_eq!(r_ge.committed_text, " 个");

    // 2. Toggle `pangu_spacing = false`: zero spaces inserted around numbers or English!
    let _ = engine.toggle_pangu_spacing(sid);
    assert!(!engine.config().pangu_spacing);
    engine.reset_session(sid);
    for b in *b"woyou" {
        let _ = engine.process_key(sid, key(b, 0), 300);
    }
    let _ = engine.process_key(sid, key(b' ', 0x31), 300);
    let r_no_space = engine.process_key(sid, key(b'5', 0x17), 300);
    assert!(!r_no_space.handled);
    assert_eq!(r_no_space.committed_text, "");
    for b in *b"ge" {
        let _ = engine.process_key(sid, key(b, 0), 300);
    }
    let r_ge_nospace = engine.process_key(sid, key(b' ', 0x31), 300);
    assert_eq!(r_ge_nospace.committed_text, "个");

    // Re-enable `pangu_spacing = true` and verify inline English mode (`Shift`) spacing!
    let _ = engine.toggle_pangu_spacing(sid);
    for b in *b"shiyong" {
        let _ = engine.process_key(sid, key(b, 0), 300);
    }
    let _ = engine.process_key(sid, key(b' ', 0x31), 300); // commits `使用` (or ` 使用`)
    let to_eng = engine.toggle_inline_english(sid);
    assert!(to_eng.inline_english_mode);
    let first_eng = engine.process_key(sid, key(b'R', 0x0F), 300);
    assert!(first_eng.handled);
    assert_eq!(first_eng.committed_text, " R");
    let _ = engine.process_key(sid, key(b'u', 0), 300);
    let _ = engine.process_key(sid, key(b's', 0), 300);
    let _ = engine.process_key(sid, key(b't', 0), 300);
    let back_zh = engine.toggle_inline_english(sid);
    assert!(!back_zh.inline_english_mode);

    // 3. Leading uppercase direct English (`Mac` -> exact `Mac` in bar; untyped `MacBook`
    //    completion is strictly Tab-only and NEVER leaks into numbered bar slots!)
    let mut up_resp = EngineResponse::default();
    for b in *b"Mac" {
        up_resp = engine.process_key(sid, key(b, 0), 300);
    }
    assert_eq!(up_resp.candidates[0].text, "Mac");
    assert!(
        up_resp
            .candidates
            .iter()
            .all(|c| c.kind != MatchKind::Completion)
    );
    let committed_mac = engine.process_key(sid, key(b' ', 0x31), 300);
    assert!(committed_mac.committed_text.ends_with("Mac"));
    for b in *b"MacB" {
        let _ = engine.process_key(sid, key(b, 0), 300);
    }
    let tab_macbook = engine.process_key(sid, key(0, 0x30), 300);
    assert!(tab_macbook.committed_text.ends_with("MacBook"));

    // 4. `ShiftCommitMode::CommitKeepChinese` commits raw ASCII while staying in Chinese mode!
    let mut cfg = engine.config().clone();
    cfg.shift_commit_mode = ShiftCommitMode::CommitKeepChinese;
    cfg.bracket_paging = true;
    cfg.semicolon_apostrophe_select = true;
    engine
        .update_config(cfg)
        .unwrap_or_else(|_| std::process::abort());
    for b in *b"dev" {
        let _ = engine.process_key(sid, key(b, 0), 300);
    }
    let keep_zh = engine.toggle_inline_english(sid);
    assert!(!keep_zh.inline_english_mode);
    assert!(keep_zh.committed_text.ends_with("dev"));

    // 5. Smart numeric colon exemption (`12:30` -> `:` stays half-width!)
    let _ = engine.process_key(sid, key(b'1', 0x12), 300);
    let _ = engine.process_key(sid, key(b'2', 0x13), 300);
    let colon_resp = engine.process_key(sid, key(b':', 0x29), 300);
    assert_eq!(colon_resp.committed_text, ":");

    // 6. Bracket paging (`]`) auto-expands the 5x5 grid; Escape collapses back to compact bar, then
    //    `;` 2nd-candidate quick selection + `clear_user_habits`
    for b in *b"shi" {
        let _ = engine.process_key(sid, key(b, 0), 300);
    }
    let paged = engine.process_key(sid, key(b']', 0x1E), 300);
    assert!(paged.grid_expanded);
    assert_eq!(paged.highlighted_index, 5);
    let collapsed = engine.process_key(sid, key(0, 0x35), 300);
    assert!(!collapsed.grid_expanded);
    assert_eq!(collapsed.page_index, 1);
    let second_on_p2 = collapsed.candidates[1].text.clone();
    let quick_sel = engine.process_key(sid, key(b';', 0x29), 300);
    assert!(quick_sel.committed_text.ends_with(&second_on_p2));

    assert!(engine.status().learned_habits > 0);
    engine.clear_user_habits();
    assert_eq!(engine.status().learned_habits, 0);
    assert!(engine.config().auto_check_updates);
}

#[test]
fn test_should_report_and_remove_installed_imepack_safely() {
    let support_dir = tempfile::tempdir().unwrap_or_else(|_| std::process::abort());
    let pack_build_dir = tempfile::tempdir().unwrap_or_else(|_| std::process::abort());
    let pack_src = pack_build_dir.path().join("demo-pack.imepack");
    let _ = crate::personalize::build_imepack_v2(
        &crate::personalize::PackBuildOptions {
            id: "demo-pack",
            name: "Demo Pack",
            description: "Unit test pack",
            version: "0.9.0",
            routing: crate::personalize::LoraRouting::Developer,
            lora_scale: 1.0,
            lexicon_tsv: None,
            continuations_tsv: None,
            ngrams_tsv: None,
            lora_safetensors: None,
            neural_dir: None,
            private_pack: false,
        },
        &pack_src,
    )
    .unwrap_or_else(|_| std::process::abort());

    let mut engine = ChimeEngine::with_data_dir(support_dir.path(), None)
        .unwrap_or_else(|_| std::process::abort());
    let _ = engine
        .import_external_asset(&pack_src)
        .unwrap_or_else(|_| std::process::abort());

    let st = engine.status();
    assert_eq!(st.installed_packs, 1);
    assert_eq!(st.pack_details.len(), 1);
    assert_eq!(st.pack_details[0].id, "demo-pack");
    assert_eq!(st.pack_details[0].version, "0.9.0");

    // Reject path-traversal attempts cleanly
    assert!(!engine.remove_installed_pack("../etc"));
    assert!(engine.remove_installed_pack("demo-pack"));
    assert_eq!(engine.status().installed_packs, 0);
    assert_eq!(engine.status().pack_details.len(), 0);
}

#[test]
fn test_should_auto_correct_inline_english_preserve_case_exempt_terminals_and_undo_on_backspace() {
    let mut engine = ChimeEngine::default();
    let sid = engine.create_session("md.obsidian");
    let toggled = engine.toggle_inline_english(sid);
    assert!(toggled.inline_english_mode);

    // 1. Capitalized `Teh ` -> `The ` (`replace_prev_chars == 3`, `toast_override == "Teh → The"`)
    for b in *b"Teh" {
        let r = engine.process_key(sid, key(b, 0), 500);
        assert!(!r.handled);
    }
    let r_space = engine.process_key(sid, key(b' ', 0x31), 500);
    assert!(r_space.handled);
    assert_eq!(r_space.replace_prev_chars, 3);
    assert_eq!(r_space.committed_text, "The ");
    assert_eq!(r_space.toast_override, "Teh → The");

    // 2. Press single `Backspace` (`0x33`) -> instant undo back to `"Teh"` AND suppresses future
    //    auto-correct on `"teh"`!
    let r_undo = engine.process_key(sid, key(0, 0x33), 500);
    assert!(r_undo.handled);
    assert_eq!(r_undo.replace_prev_chars, 4);
    assert_eq!(r_undo.committed_text, "Teh");
    assert!(r_undo.toast_override.contains("Teh"));

    // Pressing Space right after undo keeps `"Teh "` without re-correcting!
    let r_retype_space = engine.process_key(sid, key(b' ', 0x31), 500);
    assert!(!r_retype_space.handled);

    // 3. Sentence punctuation boundary (`recieve.` -> `receive.`) & camelCase exemption (`useEfect
    //    ` -> untouched)
    for b in *b"recieve" {
        let _ = engine.process_key(sid, key(b, 0), 500);
    }
    let r_dot = engine.process_key(sid, key(b'.', 0x2F), 500);
    assert!(r_dot.handled);
    assert_eq!(r_dot.replace_prev_chars, 7);
    assert_eq!(r_dot.committed_text, "receive.");

    let _ = engine.process_key(sid, key(b' ', 0x31), 500);
    for b in *b"useEfect" {
        let _ = engine.process_key(sid, key(b, 0), 500);
    }
    let r_camel = engine.process_key(sid, key(b' ', 0x31), 500);
    assert!(!r_camel.handled);

    // 4. Terminal apps (`com.mitchellh.ghostty`) are strictly exempted in `En` mode!
    let term_sid = engine.create_session("com.mitchellh.ghostty");
    for b in *b"definately" {
        let _ = engine.process_key(term_sid, key(b, 0), 500);
    }
    let r_term = engine.process_key(term_sid, key(b' ', 0x31), 500);
    assert!(!r_term.handled);
}

#[cfg(feature = "neural-mlx")]
#[test]
fn test_should_decode_with_route_a_constrained_neural_beam_in_engine() {
    if !chime_neural::is_metal_available() {
        return;
    }
    let support = tempfile::tempdir().unwrap_or_else(|_| std::process::abort());
    let bundle = tempfile::tempdir().unwrap_or_else(|_| std::process::abort());
    let neural_dir = bundle.path().join("neural");
    chime_neural::TinyModelBuilder::write_demo_bundle(
        &neural_dir,
        &[("今天", "使用"), ("使用", "模型")],
    )
    .unwrap_or_else(|_| std::process::abort());

    let vocab_bytes =
        std::fs::read(neural_dir.join("vocab.json")).unwrap_or_else(|_| std::process::abort());
    let vocab_tokens: Vec<String> =
        serde_json::from_slice(&vocab_bytes).unwrap_or_else(|_| std::process::abort());
    let tid_of = |s: &str| -> u32 {
        u32::try_from(vocab_tokens.iter().position(|t| t == s).unwrap_or(0)).unwrap_or(0)
    };
    let tp_json = serde_json::json!({
        "vocab_size": vocab_tokens.len(),
        "cjk": [
            [tid_of("今天"), [["jin", "tian"]]],
            [tid_of("使用"), [["shi", "yong"]]],
            [tid_of("模型"), [["mo", "xing"]]]
        ],
        "trad": [],
        "en": [],
        "en_multi": []
    });
    std::fs::write(
        neural_dir.join("token_pinyin.json"),
        serde_json::to_string(&tp_json).unwrap_or_else(|_| std::process::abort()),
    )
    .unwrap_or_else(|_| std::process::abort());

    let mut engine = ChimeEngine::with_data_dir(support.path(), Some(bundle.path()))
        .unwrap_or_else(|_| std::process::abort());
    assert!(engine.status().neural_loaded);
    assert!(
        engine
            .async_reranker
            .as_ref()
            .is_some_and(AsyncRerankHandle::has_constrained_decoder)
    );

    let sid = engine.create_session("md.obsidian");
    let mut resp = EngineResponse::default();
    for b in *b"jintianshiyongmoxing" {
        resp = engine.process_key(sid, key(b, 0), 600);
    }
    assert_eq!(
        resp.candidates.first().map(|c| c.text.as_str()),
        Some("今天使用模型"),
        "ChimeEngine should route through Route A constrained beam: {:?}",
        resp.candidates
    );

    // Verify Backspace shrink still works seamlessly with `RouteABeamCache`!
    let _ = engine.process_key(sid, key(0, 0x33), 600); // drop 'g' -> jintianshiyongmoxin
    let resp_back = engine.process_key(sid, key(b'g', 0), 600); // re-type 'g'
    assert_eq!(
        resp_back.candidates.first().map(|c| c.text.as_str()),
        Some("今天使用模型")
    );
}

#[test]
fn test_should_suggest_offline_emoji_and_kaomoji_cleanly() {
    let mut engine = ChimeEngine::new(ChimeConfig::default());
    let chat_sid = engine.create_session("com.tencent.xinWeChat");

    // 1. Explicit browse keyword (`biaoqing` -> Emoji palette right after #1)
    let mut resp = EngineResponse::default();
    for b in *b"biaoqing" {
        resp = engine.process_key(chat_sid, key(b, 0), 700);
    }
    assert!(
        resp.candidates.len() >= 2,
        "biaoqing should surface emoji candidates: {:?}",
        resp.candidates
    );
    assert_ne!(
        resp.candidates[0].kind,
        MatchKind::Emoji,
        "Emoji must never steal candidate #1"
    );
    let emoji_idx = resp
        .candidates
        .iter()
        .position(|c| c.kind == MatchKind::Emoji)
        .unwrap_or_else(|| std::process::abort());
    let emoji_text = resp.candidates[emoji_idx].text.clone();

    // Committing an emoji must emit the emoji without polluting left_context or learned habits
    let habits_before = engine.status().learned_habits;
    let commit_resp = engine.select_candidate(chat_sid, emoji_idx, 701);
    assert_eq!(commit_resp.committed_text, emoji_text);
    assert_eq!(engine.status().learned_habits, habits_before);
    let pos = engine
        .sessions
        .iter()
        .position(|s| s.id == SessionId(chat_sid))
        .unwrap_or_else(|| std::process::abort());
    assert!(
        !engine.sessions[pos].context.left().contains(&emoji_text),
        "Emoji commit must not pollute neural LM left_context"
    );

    // 2. By default (`suppress_emoji_in_ide = false`), emojis work inside terminals too; when the
    //    user enables `suppress_emoji_in_ide`, auto-emojis are suppressed in IDEs while explicit
    //    `yanwenzi` still works.
    let ide_sid = engine.create_session("com.mitchellh.ghostty");
    let mut ide_haha_default = EngineResponse::default();
    for b in *b"haha" {
        ide_haha_default = engine.process_key(ide_sid, key(b, 0), 702);
    }
    assert!(
        ide_haha_default
            .candidates
            .iter()
            .skip(1)
            .any(|c| c.kind == MatchKind::Emoji),
        "Default config should allow emojis in terminals: {:?}",
        ide_haha_default.candidates
    );

    let mut cfg_quiet = engine.config().clone();
    cfg_quiet.suppress_emoji_in_ide = true;
    let _ = engine.update_config(cfg_quiet);
    let _ = engine.process_key(ide_sid, key(0, 0x35), 702);
    let mut ide_haha = EngineResponse::default();
    for b in *b"haha" {
        ide_haha = engine.process_key(ide_sid, key(b, 0), 702);
    }
    assert!(
        ide_haha
            .candidates
            .iter()
            .all(|c| c.kind != MatchKind::Emoji),
        "suppress_emoji_in_ide=true should suppress auto-emojis in IDE: {:?}",
        ide_haha.candidates
    );

    let _ = engine.process_key(ide_sid, key(0, 0x35), 703); // Esc
    let mut ide_ywz = EngineResponse::default();
    for b in *b"yanwenzi" {
        ide_ywz = engine.process_key(ide_sid, key(b, 0), 704);
    }
    assert!(
        ide_ywz
            .candidates
            .iter()
            .any(|c| c.kind == MatchKind::Emoji),
        "Explicit yanwenzi browse should still work in IDE: {:?}",
        ide_ywz.candidates
    );

    // 3. Disabling both toggles removes all emoji/kaomoji candidates immediately
    let mut cfg = engine.config().clone();
    cfg.emoji_suggestions = false;
    cfg.kaomoji_suggestions = false;
    let _ = engine.update_config(cfg);
    let _ = engine.process_key(chat_sid, key(0, 0x35), 705);
    let mut disabled = EngineResponse::default();
    for b in *b"biaoqing" {
        disabled = engine.process_key(chat_sid, key(b, 0), 706);
    }
    assert!(
        disabled
            .candidates
            .iter()
            .all(|c| c.kind != MatchKind::Emoji),
        "Disabled config must not inject emojis: {:?}",
        disabled.candidates
    );
}

#[test]
fn test_voice_custom_fillers_and_proposals() {
    // Custom fillers strip unquoted occurrences and clean dangling commas while preserving
    // quoted mentions.
    assert_eq!(
        strip_custom_voice_fillers("可以，那个发布了。", "那个, 就是说"),
        "可以发布了。"
    );
    assert_eq!(
        strip_custom_voice_fillers("我说的词儿是“那个”，可以发布了。", "那个"),
        "我说的词儿是“那个”，可以发布了。"
    );
    // Never erase the entire utterance if it only contains the custom filler.
    assert_eq!(strip_custom_voice_fillers("那个。", "那个"), "那个。");

    // Ambiguous filler proposal generator produces clean deletion variants outside quotes.
    let props = generate_filler_deletion_proposals("可以，那个发布了。");
    assert!(
        props.iter().any(|p| p == "可以发布了。"),
        "expected filler deletion proposal in {props:?}"
    );
    let quoted_props = generate_filler_deletion_proposals("我说的词儿是“那个”。");
    assert!(
        quoted_props.is_empty(),
        "quoted filler must not generate deletion proposals: {quoted_props:?}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_voice_closed_loop_entities_diff_and_phonetic_repair() {
    let mut engine = ChimeEngine::new(ChimeConfig::default());
    engine
        .lexicon
        .insert_pinyin_word("我们", "wo men", -2.5, false);
    engine
        .lexicon
        .insert_pinyin_word("基座", "ji zuo", -6.2, false);
    engine
        .lexicon
        .insert_pinyin_word("瘦金体", "shou jin ti", -6.8, false);

    // Information-theoretic entity selection: rare 2-char domain words & ASCII pass, common
    // high-frequency 2-char stopwords (`我们`) and 2-letter English stopwords (`is`) do not.
    assert!(is_high_information_entity(&engine.lexicon, "基座"));
    assert!(is_high_information_entity(&engine.lexicon, "苹方"));
    assert!(is_high_information_entity(&engine.lexicon, "Fn"));
    assert!(!is_high_information_entity(&engine.lexicon, "我们"));
    assert!(!is_high_information_entity(&engine.lexicon, "is"));

    // Pre-speech surrounding document context extracts high-surprisal entities.
    let sid = engine.create_session("com.apple.TextEdit");
    let prompt = engine.voice_bias_prompt_with_context(
        sid,
        "我们在讨论北宋徽宗皇帝的瘦金体和基座字体，以及 Fn 键在 Qwen3-ASR 里的触发。",
        1_700_000_000,
    );
    assert!(prompt.contains("瘦金体"), "prompt={prompt}");
    assert!(prompt.contains("基座"), "prompt={prompt}");
    assert!(prompt.contains("Fn"), "prompt={prompt}");
    assert!(prompt.contains("Qwen3-ASR"), "prompt={prompt}");
    assert!(!prompt.contains("我们"), "prompt={prompt}");

    // Pure-voice `[REPLACE]` diff extraction & immediate bias promotion.
    let learned_fn = engine.record_voice_correction(
        sid,
        "因为我们在说话的时候是一直摁住F1的。",
        "因为我们在说话的时候是一直摁住Fn的。",
        1_700_000_010,
    );
    assert_eq!(learned_fn.as_deref(), Some("Fn"));

    let learned_jz = engine.record_voice_correction(sid, "机作字体。", "基座字体。", 1_700_000_020);
    assert_eq!(learned_jz.as_deref(), Some("基座"));

    let next_prompt = engine.voice_bias_prompt(sid, 1_700_000_025);
    assert!(next_prompt.contains("基座"), "next_prompt={next_prompt}");
    assert!(next_prompt.contains("Fn"), "next_prompt={next_prompt}");

    // Phonetic repair detection for passive keyboard Backspace+retype learning.
    assert!(is_phonetic_repair_of_voice("机作字体很清晰。", "基座"));
    assert!(is_phonetic_repair_of_voice(
        "北宋徽宗皇帝的受精体。",
        "瘦金体"
    ));
    assert!(!is_phonetic_repair_of_voice("今天天气很好。", "基座"));

    // Common 3-char discourse phrases must not crowd out rare lifetime personal entities,
    // and `瘦金体` split across multiple Pinyin readings must aggregate & surface in both
    // pre-speech line 1 AND lifetime `memory:` line 2 (even months later!).
    assert!(!is_high_information_entity(&engine.lexicon, "你看看"));
    assert!(!is_high_information_entity(&engine.lexicon, "是不是"));
    for _ in 0..15 {
        engine
            .user_store
            .record_commit("nikankan", "你看看", "", 1_700_000_030);
        engine
            .user_store
            .record_commit("shibushi", "是不是", "", 1_700_000_030);
    }
    engine
        .user_store
        .record_commit("shoujinti", "瘦金体", "", 1_690_000_000);
    engine
        .user_store
        .record_commit("shoujingti", "瘦金体", "", 1_690_000_000);
    let far_future_prompt = engine.voice_bias_prompt(sid, 1_710_000_000);
    assert!(
        far_future_prompt.contains("memory:") && far_future_prompt.contains("瘦金体"),
        "expected lifetime memory recall for 瘦金体 months later, got: {far_future_prompt}"
    );
    assert!(
        !far_future_prompt.contains("你看看") && !far_future_prompt.contains("是不是"),
        "discourse stopwords should not pollute prompt: {far_future_prompt}"
    );

    // Flight-recorder #752/#753/#754/#756: raw ASR OOV hallucinations (`cineapps`, `cannap`)
    // must NOT self-pollute Pass 1 pre-speech bias or `memory:` (`user_habits`), whereas typing
    // `Synapse ` in inline English mode immediately learns `Synapse` AND detects the post-voice
    // English phonetic repair!
    engine.record_voice_commit(sid, "cineapps还有什么需要去做的事情呢？", 1_710_000_010);
    let bias_after_asr = engine.voice_bias_prompt(sid, 1_710_000_012);
    let non_history_lines: String = bias_after_asr
        .lines()
        .filter(|l| !l.starts_with("history:"))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        !non_history_lines.contains("cineapps"),
        "unverified ASR OOV hallucination must not pollute Pass 1 or personal memory: \
         {non_history_lines}"
    );
    assert!(is_phonetic_repair_of_voice(
        "cineapps还有什么需要去做的事情呢？",
        "Synapse"
    ));
    assert!(is_phonetic_repair_of_voice("在Ligang的下面", "ligand"));
    assert!(is_phonetic_repair_of_voice(
        "另外，Phlour应用还没有注册到Cilera里面。",
        "Fluor"
    ));
    assert!(is_phonetic_repair_of_voice(
        "另外，Phlour应用还没有注册到Cilera里面。",
        "Cilia"
    ));
    // Acronym, split-token, and compound-word phonetic repair capture (Stage 1B):
    assert!(is_phonetic_repair_of_voice("写到IFC里面去。", "RFC"));
    assert!(is_phonetic_repair_of_voice("写个FC文档。", "RFC"));
    assert!(is_phonetic_repair_of_voice(
        "网上没有一个ISDN的数据库吗？",
        "ISBN"
    ));
    assert!(is_phonetic_repair_of_voice(
        "我现在自己的C NAPS怎么样？",
        "Synapse"
    ));
    assert!(is_phonetic_repair_of_voice(
        "然后在TestFly里面设置。",
        "TestFlight"
    ));
    // Unverified ALLCAPS/CamelCase ASR commits must NEVER self-poison Pass 1 or `user_habits`:
    engine.record_voice_commit(sid, "写到IFC里面然后在TestFly验证ISDN。", 1_710_000_015);
    let after_raw_voice = engine.voice_bias_prompt(sid, 1_710_000_016);
    let after_raw_non_history: String = after_raw_voice
        .lines()
        .filter(|l| !l.starts_with("history:"))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        !after_raw_non_history.contains("IFC")
            && !after_raw_non_history.contains("TestFly")
            && !after_raw_non_history.contains("ISDN"),
        "unverified ASR acronyms/CamelCase must not self-poison user_habits: \
         {after_raw_non_history}"
    );
    // L2 Scene Memory isolation: Chrome `文体` preference must not overtake Ghostty's 20x
    // `问题`.
    for _ in 0..20 {
        engine
            .user_store
            .record_commit("wenti", "问题", "com.mitchellh.ghostty", 1_710_000_018);
    }
    engine
        .user_store
        .record_negative_feedback("wenti", "问题", "文体");
    let ghostty_wenti =
        engine
            .user_store
            .score_boost("wenti", "问题", "com.mitchellh.ghostty", 1_710_000_019);
    let ghostty_wenti_alt =
        engine
            .user_store
            .score_boost("wenti", "文体", "com.mitchellh.ghostty", 1_710_000_019);
    assert!(
        ghostty_wenti > ghostty_wenti_alt,
        "Ghostty L2 scene affinity for 问题 ({ghostty_wenti}) must beat cross-app override 文体 \
         ({ghostty_wenti_alt})"
    );
    engine.inline_english_mode = true;
    for &b in b"Synapse " {
        let _ = engine.process_key(sid, key(b, 0), 1_710_000_020);
    }
    let after_en_type = engine.voice_bias_prompt(sid, 1_710_000_025);
    assert!(
        after_en_type.contains("Synapse"),
        "typed inline English entity `Synapse` must enter voice memory immediately: \
         {after_en_type}"
    );
}

#[test]
fn test_should_apply_2d_touch_neighbor_hints_and_trim_on_memory_warning() {
    let mut engine = ChimeEngine::new(ChimeConfig::default());
    engine
        .lexicon_mut()
        .insert_pinyin_word("你好", "ni hao", -2.0, false);
    let sid = engine.create_session("com.apple.MobileSMS");

    // Tap `n`, then `o` with 2D touch neighbor `i` (cost 0.18), then `h`, `a`, `o`.
    let _ = engine.process_key_with_touch_hint(sid, key(b'n', 0), TouchKeyHint::default(), 100);
    let mut o_hint = TouchKeyHint::default();
    o_hint.neighbors.push(TouchKeyAlt {
        key: b'i',
        cost: 0.18,
    });
    let _ = engine.process_key_with_touch_hint(sid, key(b'o', 0), o_hint, 100);
    let _ = engine.process_key_with_touch_hint(sid, key(b'h', 0), TouchKeyHint::default(), 100);
    let _ = engine.process_key_with_touch_hint(sid, key(b'a', 0), TouchKeyHint::default(), 100);
    let resp = engine.process_key_with_touch_hint(sid, key(b'o', 0), TouchKeyHint::default(), 100);
    assert!(
        resp.candidates.iter().take(3).any(|c| c.text == "你好"),
        "expected 你好 in top-3 for touch-hinted `nohao`, got {:?}",
        resp.candidates
    );

    // Verify memory-warning trims excess inactive sessions without crashing active typing.
    for _ in 0..5 {
        let _ = engine.create_session("com.apple.mobilesafari");
    }
    engine.handle_memory_warning();
    assert!(engine.sessions.len() <= 2);
}

#[test]
fn incomplete_syllable_tail_detects_mid_syllable_without_blocking_typos() {
    // Common mid-syllable states while typing `zhongguo`, `jintian`, `xuanze`, `qiong`
    assert!(has_incomplete_syllable_tail("zho"));
    assert!(has_incomplete_syllable_tail("zhon"));
    assert!(has_incomplete_syllable_tail("zhongg"));
    assert!(has_incomplete_syllable_tail("jintia"));
    assert!(has_incomplete_syllable_tail("jintianzhon"));
    assert!(has_incomplete_syllable_tail("xua"));
    assert!(has_incomplete_syllable_tail("qion"));
    assert!(has_incomplete_syllable_tail("nia"));

    // Real typos / non-prefixes must NOT be treated as incomplete tails
    assert!(!has_incomplete_syllable_tail("zhog"));
    assert!(!has_incomplete_syllable_tail("hucihou"));
    assert!(!has_incomplete_syllable_tail("xyz"));
}

#[test]
fn test_live_context_entity_bus_privacy_stage1_and_voice_recall() {
    let mut engine = ChimeEngine::default();
    let sid = engine.create_session("com.mitchellh.ghostty");

    // 1. Credentials / secrets must be rejected strictly before entering RAM entity bus.
    assert_eq!(
        engine.ingest_live_context_text("export OPENAI_API_KEY=sk-proj-1234567890abcdef"),
        0
    );
    assert_eq!(
        engine.ingest_live_context_text("contact user@example.com phone 13800138000"),
        0
    );
    assert_eq!(engine.active_live_entities(), Vec::<String>::new());

    // 2. Window title + clipboard technical/CJK entities enter the shared cross-modal bus.
    let n = engine.ingest_live_context_text("BidirEditTagger.rs — Clade 架构评审 陈晓岚");
    assert!(n >= 3, "expected >=3 live entities, got {n}");
    let live = engine.active_live_entities();
    assert!(live.iter().any(|e| e == "BidirEditTagger"), "live={live:?}");
    assert!(live.iter().any(|e| e == "Clade"), "live={live:?}");
    assert!(live.iter().any(|e| e == "陈晓岚"), "live={live:?}");

    // 3. Frame-0 Stage-1 keeps untyped prefix completions strictly Tab-only (NEVER polluting
    //    Space/1..9 candidate bar slots), while exact matches (`陈晓岚`) appear at #1.
    let mut last = EngineResponse::default();
    for ch in b"bidiredit" {
        last = engine.process_key(sid, key(*ch, 0), 1_700_000_000);
    }
    assert!(
        last.candidates
            .iter()
            .all(|c| c.kind != MatchKind::Completion),
        "untyped Completion must NEVER enter numbered candidate bar: {:?}",
        last.candidates
    );
    let tab_commit = engine.process_key(sid, key(0, 0x30), 1_700_000_000);
    assert_eq!(tab_commit.committed_text, "BidirEditTagger");

    engine.reset_session(sid);
    for ch in b"chenxiaolan" {
        last = engine.process_key(sid, key(*ch, 0), 1_700_000_000);
    }
    assert_eq!(
        last.candidates.first().map(|c| c.text.as_str()),
        Some("陈晓岚"),
        "expected 陈晓岚 at #1 on Stage-1 from live screen context"
    );

    // 4. Voice bias prompt automatically receives the same live entities in Line 1 & memory:.
    let prompt = engine.voice_bias_prompt(sid, 1_700_000_005);
    assert!(prompt.contains("BidirEditTagger"), "prompt={prompt}");
    assert!(prompt.contains("Clade"), "prompt={prompt}");
    assert!(prompt.contains("陈晓岚"), "prompt={prompt}");
    assert!(prompt.contains("memory:"), "prompt={prompt}");

    // 5. Clear live context wipes RAM bus cleanly.
    engine.clear_live_context();
    assert_eq!(engine.active_live_entities(), Vec::<String>::new());
}

#[test]
fn test_completions_never_enter_candidate_bar_and_only_trigger_on_tab() {
    let mut engine = ChimeEngine::default();
    let sid = engine.create_session("com.mitchellh.ghostty");

    // Typing `tianshengwocai` (4 syllables): numbered bar MUST contain ZERO untyped
    // `MatchKind::Completion` entries (`天生我材必有用`), so Space / `1` / `2` commit ONLY
    // what the user typed, while pressing `Tab` explicitly triggers the completion.
    let mut resp = EngineResponse::default();
    for ch in b"tianshengwocai" {
        resp = engine.process_key(sid, key(*ch, 0), 300);
    }
    assert!(
        resp.candidates
            .iter()
            .all(|c| c.kind != MatchKind::Completion && c.text != "天生我材必有用"),
        "untyped verse completion leaked into numbered candidate bar: {:?}",
        resp.candidates
    );
    let tab_resp = engine.process_key(sid, key(0, 0x30), 300);
    assert_eq!(tab_resp.committed_text, "天生我材必有用");
}

#[test]
fn test_polish_de_particles_preserves_original_top1_candidate() {
    #[derive(Debug)]
    struct PreferDeVerbReranker;
    impl NeuralReranker for PreferDeVerbReranker {
        fn score_batch(
            &self,
            _left_context: &str,
            _app_bundle_id: &str,
            candidates: &[Candidate],
        ) -> Vec<f32> {
            candidates
                .iter()
                .map(|c| match c.text.as_str() {
                    "得" | "走得很快" => 1.0,
                    "的" | "走的很快" => 0.2,
                    _ => 0.0,
                })
                .collect()
        }
    }

    let make_cand = |text: &str, score: f32| Candidate {
        text: text.to_string(),
        consumed_bytes: 2,
        score,
        kind: MatchKind::Exact,
    };

    // Single-char `de`: promoting `得` to Top-1 MUST keep `的` right at Top-2,
    // NEVER erasing `的` from the candidate list.
    let mut cands = vec![
        make_cand("的", 10.0),
        make_cand("得", 9.0),
        make_cand("地", 8.0),
        make_cand("德", 7.0),
    ];
    ChimeEngine::polish_top_candidate_de_particles(
        "说",
        "com.tencent.xin",
        &PreferDeVerbReranker,
        &mut cands,
    );
    let texts: Vec<&str> = cands.iter().map(|c| c.text.as_str()).collect();
    assert_eq!(texts, vec!["得", "的", "地", "德"]);

    // Multi-char phrase: promoting swapped `走得很快` MUST also preserve original `走的很快`.
    let mut phrase_cands = vec![make_cand("走的很快", 10.0), make_cand("走得很块", 8.0)];
    ChimeEngine::polish_top_candidate_de_particles(
        "他",
        "com.tencent.xin",
        &PreferDeVerbReranker,
        &mut phrase_cands,
    );
    let phrase_texts: Vec<&str> = phrase_cands.iter().map(|c| c.text.as_str()).collect();
    assert_eq!(phrase_texts, vec!["走得很快", "走的很快", "走得很块"]);
}

#[test]
fn test_block_sliding_discourse_history_preserves_kv_prefix_and_app_isolation() {
    // 1. Append-only prefix stability up to 1,200 chars, then clean `\n`-aligned compaction
    // down to ~600 chars so the GPU KV prefix cache keeps ~93% hit rate across turns.
    let mut store: HashMap<String, (String, Instant)> = HashMap::new();
    for i in 0..10 {
        let line = format!("第{i}句测试内容用于验证前缀稳定。\n");
        let prev = store
            .get("com.apple.Terminal")
            .map_or_default(|(s, _)| s.clone());
        context_bus::append_block_sliding_window(&mut store, "com.apple.Terminal", &line);
        let cur = &store["com.apple.Terminal"].0;
        assert!(
            cur.starts_with(&prev),
            "buffer under 1200 chars must stay strictly append-only for KV cache hits"
        );
    }
    let turn_str = "这是一段用于测试块滑动压缩的较长对话内容，确保超出阈值后按换行边界对齐。\n";
    let mut compacted = false;
    for _ in 0..50 {
        let prev_len = store["com.apple.Terminal"].0.chars().count();
        context_bus::append_block_sliding_window(&mut store, "com.apple.Terminal", turn_str);
        let cur_len = store["com.apple.Terminal"].0.chars().count();
        if cur_len < prev_len {
            compacted = true;
            break;
        }
    }
    assert!(
        compacted,
        "exceeding 1200 chars must trigger block compaction"
    );
    let cur = &store["com.apple.Terminal"].0;
    assert!(
        cur.chars().count() <= 700,
        "exceeding max_chars must compact oldest half down near 600 chars, got {} chars",
        cur.chars().count()
    );
    assert!(
        cur.starts_with("第") || cur.starts_with("这是一段"),
        "compaction must align on a clean turn newline boundary, got: {cur}"
    );

    // 2. Per-app isolation & unified cross-modal (keyboard + voice) `history:` emission.
    let mut engine = ChimeEngine::new(ChimeConfig::default());
    let sid_a = engine.create_session("com.apple.Terminal");
    let sid_b = engine.create_session("com.apple.Notes");
    engine.record_voice_commit(sid_a, "先把代码跑一下。", 1_710_000_000);
    engine.record_app_discourse_history("com.apple.Terminal", "cargo test --lib\n");

    let prompt_a = engine.voice_bias_prompt(sid_a, 1_710_000_005);
    let hist_a = prompt_a
        .lines()
        .find(|l| l.starts_with("history:"))
        .unwrap_or("");
    assert!(
        hist_a.contains("先把代码跑一下。") && hist_a.contains("cargo test --lib"),
        "Terminal history must unify voice and keyboard turns: {hist_a}"
    );

    let prompt_b = engine.voice_bias_prompt(sid_b, 1_710_000_005);
    assert!(
        !prompt_b.contains("先把代码跑一下") && !prompt_b.contains("cargo test"),
        "Notes session must NOT leak Terminal discourse history: {prompt_b}"
    );
}

#[test]
fn rfc64_p4_effective_left_supplements_short_ax_and_tracks_right_context() {
    let mut engine = ChimeEngine::new(ChimeConfig::default());
    let sid = engine.create_session("com.apple.Notes");
    engine.record_app_rolling_context("com.apple.Notes", "昨天讨论了重构方案。");
    engine.sync_surrounding_context_with_right(sid, "今天准备", "上线测试");

    let idx = engine
        .sessions
        .iter()
        .position(|s| s.id == SessionId(sid))
        .unwrap();
    let eff = engine.effective_left_context(idx);
    assert!(
        eff.contains("昨天讨论了重构方案。") && eff.ends_with("今天准备"),
        "short AX left_context must be supplemented by rolling app context, got: {eff}"
    );
    assert_eq!(engine.sessions[idx].context.right(), "上线测试");

    // When AX text already matches the rolling tail, do not duplicate it.
    engine.sync_surrounding_context_with_right(sid, "昨天讨论了重构方案。", "");
    let eff_dedup = engine.effective_left_context(idx);
    assert_eq!(
        eff_dedup.matches("昨天讨论了重构方案。").count(),
        1,
        "overlapping rolling tail must not be duplicated: {eff_dedup}"
    );
    assert!(engine.sessions[idx].context.right().is_empty());
}

#[test]
fn candidates_slice_and_global_select_cover_all_homophones_without_paging() {
    let mut engine = ChimeEngine::new(ChimeConfig::default());
    let sid = engine.create_session("com.apple.MobileSMS");
    let mut resp = EngineResponse::default();
    for b in *b"yi" {
        resp = engine.process_key(sid, key(b, 0), 100);
    }
    assert!(
        resp.total_candidates > resp.candidates.len(),
        "single syllable `yi` should expose more candidates than first page"
    );

    let slice = engine.candidates_slice(sid, resp.candidates.len(), 20);
    assert_eq!(slice.offset, resp.candidates.len());
    assert_eq!(slice.total_candidates, resp.total_candidates);
    assert!(!slice.candidates.is_empty());
    let target_idx = slice.offset + slice.candidates.len() / 2;
    let target_text = slice.candidates[slice.candidates.len() / 2].text.clone();

    let commit = engine.select_candidate_global(sid, target_idx, 101);
    assert_eq!(commit.committed_text, target_text);
    assert!(commit.preedit_text.is_empty());
}

#[test]
fn candidate_tones_demote_and_edit_preedit_raw_work_cleanly() {
    let mut engine = ChimeEngine::new(ChimeConfig::default());
    let sid = engine.create_session("ios.keyboard");
    let mut resp = EngineResponse::default();
    for b in *b"shi" {
        resp = engine.process_key(sid, key(b, 0), 200);
    }
    assert_eq!(resp.candidate_tones.len(), resp.candidates.len());
    assert!(
        resp.candidate_tones.iter().any(|&m| m != 0),
        "CJK candidates should report non-zero Mandarin tone masks"
    );

    let slice = engine.candidates_slice(sid, 0, 30);
    assert_eq!(slice.candidate_tones.len(), slice.candidates.len());

    // Edit raw preedit buffer with syllable split (`xi'an`)
    let split_resp = engine.edit_preedit_raw(sid, "xi'an", 201);
    assert!(split_resp.preedit_text.contains('\'') || split_resp.preedit_text.contains("xi"));
    assert!(!split_resp.candidates.is_empty());

    // Long-press demote must keep session valid and report toast
    let demoted = engine.demote_candidate_global(sid, 0, 202);
    assert!(!demoted.toast_override.is_empty());
    assert!(!demoted.candidates.is_empty());
}

#[cfg(feature = "neural-mlx")]
#[test]
fn issue100_63_31_route_a_merge_protects_personal_names_and_user_dict_jianpin() {
    use chime_decoder::{Candidate, MatchKind};
    use chime_lexicon::{CompiledDict, CompiledDictBuilder, Lexicon};
    use chime_neural::NeuralBeamCandidate;

    let mut cfg = ChimeConfig::default();
    cfg.scheme = ShuangpinScheme::Xiaohe;
    let mut engine = ChimeEngine::new(cfg);

    // Mount a user custom dictionary containing `张聚夫` and `肖军伟`.
    let mut user_lex = Lexicon::new();
    user_lex.insert_pinyin_word("张聚夫", "zhang ju fu", -2.5, false);
    user_lex.insert_pinyin_word("肖军伟", "xiao jun wei", -2.5, false);
    let user_bytes = CompiledDictBuilder::from_lexicon(&user_lex).build_bytes();
    let user_dict = CompiledDict::from_bytes(user_bytes).expect("valid compiled user dict");
    engine.lexicon_mut().mount_user_compiled_dict(user_dict);

    let now = 1_710_000_000;
    // 1. Xiaohe high-habit + negative-feedback name (`vhjufu -> 张聚夫`) must beat `BI-12L`'s
    //    higher LM-probability homophone (`长居府`, `长句复`) even with a 6-nat LM gap.
    for i in 0..16 {
        engine
            .user_store
            .record_commit("vhjufu", "张聚夫", "com.tencent.xinWeChat", now + i);
    }
    engine
        .user_store
        .record_negative_feedback("vhjufu", "长居府", "张聚夫");
    let stage1 = vec![
        Candidate {
            text: "张聚夫".into(),
            score: -2.5,
            kind: MatchKind::Exact,
            consumed_bytes: 6,
        },
        Candidate {
            text: "长".into(),
            score: -3.0,
            kind: MatchKind::Exact,
            consumed_bytes: 2,
        },
    ];
    let ncands = vec![
        NeuralBeamCandidate {
            text: "长居府".into(),
            score: -7.5,
            lm_log_prob: -7.5,
            channel_cost: 0.0,
            consumed_bytes: 6,
            is_exact: true,
        },
        NeuralBeamCandidate {
            text: "长句复".into(),
            score: -8.0,
            lm_log_prob: -8.0,
            channel_cost: 0.0,
            consumed_bytes: 6,
            is_exact: true,
        },
        NeuralBeamCandidate {
            text: "张聚夫".into(),
            score: -14.0,
            lm_log_prob: -14.0,
            channel_cost: 0.0,
            consumed_bytes: 6,
            is_exact: true,
        },
    ];
    let merged = engine.merge_route_a_candidates(
        "com.tencent.xinWeChat",
        "",
        "vhjufu",
        now + 100,
        &stage1,
        ncands,
    );
    assert_eq!(
        merged[0].text,
        "张聚夫",
        "personal name must stay #1 after Route A merge: {:?}",
        merged.iter().map(|c| &c.text).collect::<Vec<_>>()
    );

    // 2. Custom-dict Jianpin (`xjw -> 肖军伟`, GitHub #31) omitted from `ncands` must be promoted
    //    out of Stage-1 rather than banished to `tail_base` / `overflow`.
    let stage1_jp = vec![
        Candidate {
            text: "肖军伟".into(),
            score: -4.0,
            kind: MatchKind::Abbreviation,
            consumed_bytes: 3,
        },
        Candidate {
            text: "小".into(),
            score: -2.0,
            kind: MatchKind::Exact,
            consumed_bytes: 1,
        },
    ];
    let ncands_jp = vec![NeuralBeamCandidate {
        text: "新纪元".into(),
        score: -9.0,
        lm_log_prob: -7.5,
        channel_cost: -1.5,
        consumed_bytes: 3,
        is_exact: false,
    }];
    let merged_jp = engine.merge_route_a_candidates(
        "com.tencent.xinWeChat",
        "",
        "xjw",
        now + 100,
        &stage1_jp,
        ncands_jp,
    );
    assert_eq!(
        merged_jp[0].text,
        "肖军伟",
        "custom-dict Jianpin must stay #1 even when Route A omits it: {:?}",
        merged_jp.iter().map(|c| &c.text).collect::<Vec<_>>()
    );

    // 3. Short 2-char exact homophone (`mgnq -> 蒙牛`) must stay ahead of single-char partials.
    let stage1_mn = vec![
        Candidate {
            text: "蒙牛".into(),
            score: -4.0,
            kind: MatchKind::Exact,
            consumed_bytes: 4,
        },
        Candidate {
            text: "蒙".into(),
            score: -2.0,
            kind: MatchKind::Exact,
            consumed_bytes: 2,
        },
        Candidate {
            text: "梦".into(),
            score: -2.1,
            kind: MatchKind::Exact,
            consumed_bytes: 2,
        },
    ];
    let ncands_mn = vec![
        NeuralBeamCandidate {
            text: "猛牛".into(),
            score: -7.0,
            lm_log_prob: -7.0,
            channel_cost: 0.0,
            consumed_bytes: 4,
            is_exact: true,
        },
        NeuralBeamCandidate {
            text: "蒙牛".into(),
            score: -9.8,
            lm_log_prob: -9.8,
            channel_cost: 0.0,
            consumed_bytes: 4,
            is_exact: true,
        },
    ];
    let merged_mn = engine.merge_route_a_candidates(
        "com.apple.Notes",
        "",
        "mgnq",
        now + 100,
        &stage1_mn,
        ncands_mn,
    );
    let top3: Vec<&str> = merged_mn.iter().take(3).map(|c| c.text.as_str()).collect();
    assert!(
        top3.contains(&"蒙牛"),
        "exact 2-char homophone `蒙牛` must remain visible ahead of partials: {top3:?}"
    );
}

#[test]
fn test_single_letter_shortcuts_resolve_lone_initials_only_when_enabled() {
    let top = |engine: &mut ChimeEngine, sid, ch: u8| -> Vec<(String, MatchKind)> {
        let resp = engine.process_key(sid, key(ch, 0), 200);
        let out = resp
            .candidates
            .iter()
            .map(|c| (c.text.clone(), c.kind))
            .collect();
        let _ = engine.process_key(sid, key(0x1b, 0x35), 200);
        out
    };

    // Default (off): a lone `w` has no Chinese candidate and Space never commits `我` (GitHub #56).
    let mut off = ChimeEngine::new(ChimeConfig::default());
    let sid = off.create_session("com.apple.TextEdit");
    assert!(top(&mut off, sid, b'w').iter().all(|(t, _)| t != "我"));

    // On: the lexicon's own most frequent characters of that initial, as `Abbreviation`.
    let on_cfg = ChimeConfig {
        single_letter_shortcuts: true,
        ..ChimeConfig::default()
    };
    let mut on = ChimeEngine::new(on_cfg.clone());
    let sid = on.create_session("com.apple.TextEdit");
    let w = top(&mut on, sid, b'w');
    assert_eq!(w[0], ("我".to_string(), MatchKind::Abbreviation), "{w:?}");
    let _ = on.process_key(sid, key(b'w', 0), 200);
    assert_eq!(
        on.process_key(sid, key(b' ', 0x31), 200).committed_text,
        "我"
    );
    let _ = on.process_key(sid, key(b'd', 0), 200);
    assert_eq!(
        on.process_key(sid, key(b' ', 0x31), 200).committed_text,
        "的"
    );

    // Several characters are offered, not just one.
    let h: Vec<String> = top(&mut on, sid, b'h')
        .into_iter()
        .map(|(t, _)| t)
        .collect();
    assert!(h.len() >= 4, "{h:?}");

    // Complete syllables are never affected by the flag.
    for keys in ["de", "wo"] {
        let mut a = ChimeEngine::new(ChimeConfig::default());
        let sa = a.create_session("com.apple.TextEdit");
        let mut b = ChimeEngine::new(on_cfg.clone());
        let sb = b.create_session("com.apple.TextEdit");
        let (mut ra, mut rb) = (EngineResponse::default(), EngineResponse::default());
        for ch in keys.bytes() {
            ra = a.process_key(sa, key(ch, 0), 200);
            rb = b.process_key(sb, key(ch, 0), 200);
        }
        assert_eq!(ra.candidates, rb.candidates, "{keys}");
    }

    // Shuangpin already resolves a trailing initial itself; the flag must change nothing there.
    let sp = |enabled: bool| {
        let cfg = ChimeConfig {
            single_letter_shortcuts: enabled,
            scheme: chime_phonetics::ShuangpinScheme::Xiaohe,
            ..ChimeConfig::default()
        };
        let mut e = ChimeEngine::new(cfg);
        let sid = e.create_session("com.apple.TextEdit");
        e.process_key(sid, key(b'd', 0), 200).candidates
    };
    assert_eq!(sp(true), sp(false));
}

#[test]
fn test_single_letter_shortcuts_learn_from_picks_via_the_regular_habit_pipeline() {
    let cfg = ChimeConfig {
        single_letter_shortcuts: true,
        ..ChimeConfig::default()
    };
    let mut engine = ChimeEngine::new(cfg);
    let sid = engine.create_session("com.apple.TextEdit");
    let order = |engine: &mut ChimeEngine, now: u64| -> Vec<String> {
        let resp = engine.process_key(sid, key(b'h', 0), now);
        resp.candidates.iter().map(|c| c.text.clone()).collect()
    };

    let before = order(&mut engine, 1_000);
    let slot = before
        .iter()
        .position(|t| t == "好")
        .expect("好 is offered");
    assert!(
        slot > 0,
        "好 must start behind the more frequent characters: {before:?}"
    );
    let digit = b'1' + u8::try_from(slot).unwrap();
    let done = engine.process_key(sid, key(digit, 0x12), 1_000);
    assert_eq!(done.committed_text, "好");

    // The ordinary `(reading, surface)` habit boost promotes the picked character.
    let after = order(&mut engine, 1_001);
    assert_eq!(after[0], "好", "{after:?}");
}

#[test]
fn test_single_letter_shortcuts_leave_no_trace_once_switched_off() {
    let on_cfg = ChimeConfig {
        single_letter_shortcuts: true,
        ..ChimeConfig::default()
    };
    let mut engine = ChimeEngine::new(on_cfg);
    let sid = engine.create_session("com.apple.TextEdit");
    let _ = engine.process_key(sid, key(b'w', 0), 1_000);
    assert_eq!(
        engine
            .process_key(sid, key(b' ', 0x31), 1_000)
            .committed_text,
        "我"
    );

    // Picks made while the feature was on must not keep committing `我` after it is switched off.
    engine.update_config(ChimeConfig::default()).unwrap();
    let off = engine.process_key(sid, key(b'w', 0), 1_001);
    assert!(off.candidates.iter().all(|c| c.text != "我"), "{off:?}");
    // (A space may be inserted between the preceding Chinese and the raw Latin letter.)
    let committed = engine
        .process_key(sid, key(b' ', 0x31), 1_001)
        .committed_text;
    assert_eq!(committed.trim(), "w");
}

#[test]
fn test_issue76_variant_normalization_keyboard_voice_toggle_and_user_tsv() {
    // 1. Exact repro + dedup: lexicon containing non-standard `部份` alongside `部分` normalizes
    //    and deduplicates cleanly when `normalize_variants = true`.
    let mut engine = ChimeEngine::new(ChimeConfig::default());
    engine
        .lexicon_mut()
        .insert_pinyin_word("部份", "bu fen", -1.0, false);
    engine
        .lexicon_mut()
        .insert_pinyin_word("部分", "bu fen", -3.0, false);
    let sid = engine.create_session("com.apple.Notes");
    let mut resp = EngineResponse::default();
    for &b in b"bufen" {
        resp = engine.process_key(sid, key(b, 0), 2_000);
    }
    let texts: Vec<&str> = resp.candidates.iter().map(|c| c.text.as_str()).collect();
    assert_eq!(texts.first().copied(), Some("部分"), "candidates={texts:?}");
    assert!(
        !texts.contains(&"部份"),
        "variant must be normalized away: {texts:?}"
    );
    assert_eq!(
        texts.iter().filter(|&&t| t == "部分").count(),
        1,
        "normalized duplicate must collapse into one candidate: {texts:?}"
    );

    // 2. Sibling path: Voice dictation output normalization (native_written + raw exemption).
    let polished = engine.polish_voice_transcript_ex(sid, "这只是想像的一部份，为甚么？", true);
    assert_eq!(polished, "这只是想象的一部分，为什么？");

    let mut raw_cfg = ChimeConfig::default();
    raw_cfg.voice.output_style = "raw".to_string();
    engine.update_config(raw_cfg).unwrap();
    let raw_out = engine.polish_voice_transcript_ex(sid, "这一部份", true);
    assert_eq!(
        raw_out, "这一部份",
        "raw voice style must never rewrite characters"
    );

    // 3. Boundary counter-example: disabling `normalize_variants` preserves original `部份`.
    let off_cfg = ChimeConfig {
        normalize_variants: false,
        ..ChimeConfig::default()
    };
    engine.update_config(off_cfg).unwrap();
    let sid2 = engine.create_session("com.apple.Notes");
    let mut off_resp = EngineResponse::default();
    for &b in b"bufen" {
        off_resp = engine.process_key(sid2, key(b, 0), 2_001);
    }
    assert_eq!(
        off_resp.candidates.first().map(|c| c.text.as_str()),
        Some("部份")
    );
    assert_eq!(
        engine.polish_voice_transcript_ex(sid2, "这一部份", true),
        "这一部份"
    );

    // 4. Cross-layer user `variants.tsv` hot-reload in `with_data_dir`: custom add + self-disable.
    let tmp = tempfile::tempdir().unwrap();
    std::fs::write(
        tmp.path().join("variants.tsv"),
        "# Custom rules\n部份\t部份\n登陆系统\t登录系统\n",
    )
    .unwrap();
    let mut disk_engine = ChimeEngine::with_data_dir(tmp.path(), None).unwrap();
    let dsid = disk_engine.create_session("com.apple.Notes");
    assert_eq!(
        disk_engine.polish_voice_transcript_ex(dsid, "这一部份需要登陆系统", true),
        "这一部份需要登录系统"
    );
}

#[test]
fn test_issue71_import_external_asset_handles_encodings_formats_and_chimesync() {
    let tmp = tempfile::tempdir().unwrap();
    let mut engine = ChimeEngine::with_data_dir(tmp.path(), None).unwrap();

    // 1. Exact repro: UTF-16LE Sogou exported `.txt` (`'pinyin word`) that previously failed
    //    `std::fs::read_to_string`.
    let sogou_src = "'xing'yun'ci 幸运词\r\n'chao'kuai 超快\r\n";
    let mut utf16 = vec![0xFFu8, 0xFEu8];
    for unit in sogou_src.encode_utf16() {
        utf16.extend_from_slice(&unit.to_le_bytes());
    }
    let sogou_path = tmp.path().join("sogou_export.txt");
    std::fs::write(&sogou_path, &utf16).unwrap();
    let imported = engine.import_external_asset(&sogou_path).unwrap();
    assert_eq!(imported, 2);
    let sid = engine.create_session("com.apple.TextEdit");
    let mut resp = EngineResponse::default();
    for &b in b"xingyunci" {
        resp = engine.process_key(sid, key(b, 0), 3_000);
    }
    assert!(
        resp.candidates.iter().any(|c| c.text == "幸运词"),
        "UTF-16LE Sogou import must be live immediately: {:?}",
        resp.candidates
    );

    // 2. Sibling format: UTF-8 BOM Rime `.dict.yaml` with uppercase extension `.DICT.YAML`.
    let rime_path = tmp.path().join("Custom.DICT.YAML");
    std::fs::write(
        &rime_path,
        "\u{FEFF}---\nname: custom\nversion: \"1.0\"\n...\n云端同步\tyun duan tong bu\t500\n",
    )
    .unwrap();
    assert_eq!(engine.import_external_asset(&rime_path).unwrap(), 1);

    // 3. Cross-layer `.chimesync` import directly through `import_external_asset`.
    let mut donor = ChimeEngine::new(ChimeConfig::default());
    donor
        .user_store
        .record_commit("maoli", "毛利", "com.apple.Notes", 4_000);
    let snap = donor.export_user_sync_snapshot();
    let sync_path = tmp.path().join("backup.chimesync");
    std::fs::write(&sync_path, serde_json::to_string(&snap).unwrap()).unwrap();
    assert!(engine.import_external_asset(&sync_path).unwrap() >= 1);

    // 4. Boundary counter-example: malformed `.chimesync` returns `Err`, never silently succeeds.
    let bad_sync = tmp.path().join("corrupt.chimesync");
    std::fs::write(&bad_sync, "{not valid json").unwrap();
    assert!(engine.import_external_asset(&bad_sync).is_err());
}

#[test]
fn emoji_and_idle_tab_clear_left_context_without_leaking_pangu_spacing() {
    let mut cfg = ChimeConfig::default();
    cfg.pangu_spacing = true;
    let mut lex = Lexicon::with_builtin_seed();
    lex.insert_pinyin_word("你好", "ni hao", -2.0, false);
    let mut engine = ChimeEngine::with_custom_assets(
        cfg,
        lex,
        UserStore::new(),
        #[cfg(feature = "neural-mlx")]
        None,
        TuningConfig::default(),
    );
    let sid = engine.create_session("com.microsoft.VSCode");
    let now = 1_720_000_000_u64;

    // 1. Commit CJK (`你好`), then commit an Emoji candidate (`MatchKind::Emoji`) — subsequent
    //    ASCII digit must NOT inherit stale `你好` and insert a spurious Pangu space.
    for &b in b"nihao" {
        let _ = engine.process_key(sid, key(b, 0), now);
    }
    let committed = engine.process_key(sid, key(b' ', 49), now);
    assert_eq!(committed.committed_text, "你好");

    let mut emoji_idx = None;
    for &b in b"haha" {
        let _ = engine.process_key(sid, key(b, 0), now + 1);
    }
    let slice = engine.candidates_slice(sid, 0, 30);
    for (i, c) in slice.candidates.iter().enumerate() {
        if c.kind == chime_decoder::MatchKind::Emoji {
            emoji_idx = Some(i);
            break;
        }
    }
    if let Some(eidx) = emoji_idx {
        let er = engine.select_candidate_global(sid, eidx, now + 2);
        assert!(!er.committed_text.is_empty());
        let digit = engine.process_key(sid, key(b'1', 0), now + 3);
        assert!(
            !digit.committed_text.starts_with(' '),
            "emoji commit must clear rolling left_context so trailing digits never inherit stale \
             CJK spacing: {digit:?}"
        );
    } else {
        let _ = engine.process_key(sid, key(0, 53), now + 2);
    }

    // 2. Idle Tab with no ghost clears rolling left_context so subsequent digits do not get spaced.
    for &b in b"nihao" {
        let _ = engine.process_key(sid, key(b, 0), now + 10);
    }
    let _ = engine.process_key(sid, key(b' ', 49), now + 10);
    let _ = engine.process_key(sid, key(0, 48), now + 11); // Tab
    let digit = engine.process_key(sid, key(b'2', 0), now + 12);
    assert!(
        !digit.committed_text.starts_with(' '),
        "idle Tab must clear rolling left_context: {digit:?}"
    );
}

#[test]
fn native_oov_partial_composition_feeds_protection_consolidation_voice_rag_and_nightly_evolution() {
    let mut lex = Lexicon::with_builtin_seed();
    lex.insert_pinyin_word("掌小伞", "zhang xiao san", -3.0, false);
    for (surf, py, lp) in [
        ("张", "zhang", -3.8),
        ("掌", "zhang", -3.2),
        ("小", "xiao", -3.9),
        ("晓", "xiao", -2.5),
        ("三", "san", -3.7),
        ("伞", "san", -3.4),
    ] {
        lex.insert_pinyin_word(surf, py, lp, false);
    }

    let mut engine = ChimeEngine::with_custom_assets(
        ChimeConfig::default(),
        lex,
        UserStore::new(),
        #[cfg(feature = "neural-mlx")]
        None,
        TuningConfig::default(),
    );
    let sid = engine.create_session("com.apple.Notes");
    let now = 1_720_000_000_u64;

    // 1. Partial composition (`zhang'xiao'san` -> `张` -> `小` -> `三`) records negative feedback
    //    against `#1` (`掌小伞`) and normalizes apostrophes for OOV readings.
    let mut resp = EngineResponse::default();
    for &b in b"zhang'xiao'san" {
        resp = engine.process_key(sid, key(b, 0), now);
    }
    assert_eq!(
        resp.candidates.first().map(|c| c.text.as_str()),
        Some("掌小伞")
    );
    let idx_zhang = engine
        .candidates_slice(sid, 0, 20)
        .candidates
        .iter()
        .position(|c| c.text == "张")
        .expect("partial `张` must exist");
    let _ = engine.select_candidate_global(sid, idx_zhang, now + 1);
    let idx_xiao = engine
        .candidates_slice(sid, 0, 20)
        .candidates
        .iter()
        .position(|c| c.text == "小")
        .expect("partial `小` must exist");
    let _ = engine.select_candidate_global(sid, idx_xiao, now + 2);
    let idx_san = engine
        .candidates_slice(sid, 0, 20)
        .candidates
        .iter()
        .position(|c| c.text == "三")
        .expect("tail `三` must exist");
    let commit = engine.select_candidate_global(sid, idx_san, now + 3);
    assert_eq!(commit.committed_text, "张小三");

    let auth = engine
        .user_store()
        .candidate_authority("zhangxiaosan", "张小三", now + 4);
    assert_eq!(auth.commit_count, 1);
    assert!(auth.is_custom_phrase);
    assert!(
        auth.neg_pref_count >= 1,
        "partial composition must record negative feedback against rejected `#1`"
    );

    // 2. Retyping both `zhangxiaosan` and `zhang'xiao'san` surfaces `张小三` at `#1`.
    for query in [b"zhangxiaosan".as_slice(), b"zhang'xiao'san".as_slice()] {
        let mut r = EngineResponse::default();
        for &b in query {
            r = engine.process_key(sid, key(b, 0), now + 10);
        }
        assert_eq!(
            r.candidates.first().map(|c| c.text.as_str()),
            Some("张小三"),
            "remembered OOV name must surface at #1 for {}: {:?}",
            String::from_utf8_lossy(query),
            r.candidates
        );
        let _ = engine.process_key(sid, key(0, 53), now + 11); // Esc
    }

    // 3. App-scoped live entity isolation (#131/#132): active in Notes, NOT leaking into Ghostty.
    assert!(
        engine
            .active_live_entities_for_app("com.apple.Notes")
            .iter()
            .any(|e| e == "张小三")
    );
    assert!(
        !engine
            .active_live_entities_for_app("com.mitchellh.ghostty")
            .iter()
            .any(|e| e == "张小三"),
        "keyboard OOV commit must stay app-scoped for Pass-1 voice prompt"
    );

    // 4. RFC-119 daily consolidation preserves common-char OOV name via negative feedback, and
    //    Voice Pass-2 `memory:` RAG includes it even after RAM live context is cleared!
    let rep =
        engine
            .user_store
            .consolidate_entities_with_lexicon(Some(&engine.lexicon), now + 100, true);
    assert!(rep.ran);
    assert!(
        engine
            .user_store
            .consolidated_entities()
            .iter()
            .any(|e| e.canonical == "张小三"),
        "RFC-119 v3 consolidation must retain partial-composed OOV name"
    );
    engine.clear_live_context();
    let voice_prompt = engine.voice_bias_prompt_with_context(sid, "", now + 120);
    assert!(
        voice_prompt.contains("memory:") && voice_prompt.contains("张小三"),
        "consolidated common-char OOV name must reach Voice Pass-2 memory RAG: {voice_prompt}"
    );

    // 5. RFC-121 nightly evolution runs cleanly with 60/60 general canary (0 regressions).
    let evo_opts = crate::evolution::NightlyEvolutionOptions {
        force: true,
        dry_run: false,
        enable_lora: false,
        enable_resident_llm_review: false,
        now_secs: now + 200,
    };
    let evo_report = crate::evolution::run_nightly_evolution(
        &mut engine.user_store,
        &engine.lexicon,
        None,
        &evo_opts,
        None,
    );
    assert!(evo_report.canary_passed, "evolution report: {evo_report:?}");
    assert_eq!(evo_report.canary_score, "60/60");
    assert!(evo_report.promoted);
}

#[test]
fn native_oov_guards_prevent_polyphone_false_positives_backspace_mismatch_and_apostrophe_hijack() {
    let mut lex = Lexicon::new();
    for (surf, py, lp) in [
        ("掌小伞", "zhang xiao san", -3.0),
        ("张", "zhang", -3.5),
        ("掌", "zhang", -2.5),
        ("小", "xiao", -3.6),
        ("晓", "xiao", -2.2),
        ("三", "san", -3.7),
        ("四", "si", -3.5),
        ("他", "ta", -1.8),
        ("很", "hen", -2.0),
        ("好", "hao", -2.0),
        ("今天", "jin tian", -2.5),
        ("开会", "kai hui", -3.2),
        ("西安", "xi an", -3.5),
        ("先", "xian", -2.2),
        // Polyphonic in-dictionary words whose real readings differ from first default readings.
        ("银行", "yin hang", -2.8),
        ("重庆", "chong qing", -3.1),
        ("会计", "kuai ji", -3.4),
        ("长大", "zhang da", -3.2),
    ] {
        lex.insert_pinyin_word(surf, py, lp, false);
    }

    // 1. Polyphonic dictionary words, particles, and decomposable phrases are NEVER OOV names.
    assert!(!voice_bridge::is_oov_personal_cjk_phrase(&lex, "银行"));
    assert!(!voice_bridge::is_oov_personal_cjk_phrase(&lex, "重庆"));
    assert!(!voice_bridge::is_oov_personal_cjk_phrase(&lex, "会计"));
    assert!(!voice_bridge::is_oov_personal_cjk_phrase(&lex, "长大"));
    assert!(!voice_bridge::is_oov_personal_cjk_phrase(&lex, "他很好"));
    assert!(!voice_bridge::is_oov_personal_cjk_phrase(&lex, "今天开会"));
    assert!(!voice_bridge::is_oov_personal_cjk_phrase(&lex, "西安"));
    assert!(voice_bridge::is_oov_personal_cjk_phrase(&lex, "张小三"));

    // 2. Shuangpin apostrophe guard: `fold_oov_apostrophes` never touches Shuangpin schemes.
    assert_eq!(
        chime_phonetics::fold_oov_apostrophes("zhang'xiao'san", ShuangpinScheme::Full).as_deref(),
        Some("zhangxiaosan")
    );
    assert_eq!(
        chime_phonetics::fold_oov_apostrophes("xi'an", ShuangpinScheme::Full),
        None
    );
    assert_eq!(
        chime_phonetics::fold_oov_apostrophes("zhang'xiao'san", ShuangpinScheme::Xiaohe),
        None
    );

    let mut engine = ChimeEngine::with_custom_assets(
        ChimeConfig::default(),
        lex,
        UserStore::new(),
        #[cfg(feature = "neural-mlx")]
        None,
        TuningConfig::default(),
    );
    let sid = engine.create_session("com.apple.Notes");
    let now = 1_720_000_000_u64;

    let type_pick = |engine: &mut ChimeEngine, py: &str, target: &str, ts: u64| {
        for &b in py.as_bytes() {
            let _ = engine.process_key(sid, key(b, 0), ts);
        }
        let pos = engine
            .candidates_slice(sid, 0, 20)
            .candidates
            .iter()
            .position(|c| c.text == target)
            .unwrap();
        let _ = engine.select_candidate_global(sid, pos, ts);
    };

    // 3. Separate single-char commits NEVER silently stitch synthetic multi-char entries.
    type_pick(&mut engine, "zhang", "张", now);
    type_pick(&mut engine, "xiao", "小", now + 1);
    type_pick(&mut engine, "san", "三", now + 2);
    assert_eq!(
        engine
            .user_store()
            .candidate_authority("zhangxiaosan", "张小三", now + 3)
            .commit_count,
        0
    );

    // 4. Editing the remaining keys with Backspace mid-partial invalidates `initial_rejected_top1`
    //    so negative feedback for `zhangxiaosan` (`掌小伞`) never leaks onto `zhangxiaosi`.
    for &b in b"zhangxiaosan" {
        let _ = engine.process_key(sid, key(b, 0), now + 10);
    }
    let idx_zhang = engine
        .candidates_slice(sid, 0, 20)
        .candidates
        .iter()
        .position(|c| c.text == "张")
        .unwrap();
    let _ = engine.select_candidate_global(sid, idx_zhang, now + 11);
    for _ in 0..3 {
        let _ = engine.process_key(sid, key(0, 0x33), now + 12); // Backspace `san`
    }
    for &b in b"si" {
        let _ = engine.process_key(sid, key(b, 0), now + 13);
    }
    let idx_xiao = engine
        .candidates_slice(sid, 0, 20)
        .candidates
        .iter()
        .position(|c| c.text == "小")
        .unwrap();
    let _ = engine.select_candidate_global(sid, idx_xiao, now + 14);
    let idx_si = engine
        .candidates_slice(sid, 0, 20)
        .candidates
        .iter()
        .position(|c| c.text == "四")
        .unwrap();
    let commit = engine.select_candidate_global(sid, idx_si, now + 15);
    assert_eq!(commit.committed_text, "张小四");
    assert_eq!(
        engine
            .user_store()
            .candidate_authority("zhangxiaosi", "张小四", now + 16)
            .neg_pref_count,
        0,
        "editing keys after partial selection must not record stale negative feedback"
    );

    // 5. Apostrophe single-syllable safety: committing `xi'an -> 西安` NEVER hijacks `xian -> 先`!
    let _ = engine.process_key(sid, key(b',', 0), now + 35);
    type_pick(&mut engine, "xi'an", "西安", now + 40);
    let mut xian_resp = EngineResponse::default();
    for &b in b"xian" {
        xian_resp = engine.process_key(sid, key(b, 0), now + 42);
    }
    assert_eq!(
        xian_resp.candidates.first().map(|c| c.text.as_str()),
        Some("先"),
        "single-syllable `xian` must stay `先` and never be hijacked by `xi'an`: {:?}",
        xian_resp.candidates
    );
}

#[cfg(feature = "neural-mlx")]
#[test]
fn native_oov_route_a_preserves_in_dict_context_and_decays_single_commit_oov() {
    use chime_decoder::{Candidate, MatchKind};
    use chime_neural::NeuralBeamCandidate;

    let mut lex = Lexicon::new();
    for (surf, py, lp) in [
        ("事实", "shi shi", -3.0),
        ("实施", "shi shi", -3.1),
        ("掌小伞", "zhang xiao san", -3.0),
        ("张", "zhang", -4.0),
        ("小", "xiao", -4.1),
        ("三", "san", -4.0),
        ("他", "ta", -2.0),
        ("她", "ta", -2.2),
        ("很", "hen", -2.0),
        ("好", "hao", -2.0),
    ] {
        lex.insert_pinyin_word(surf, py, lp, false);
    }

    let mut engine = ChimeEngine::with_custom_assets(
        ChimeConfig::default(),
        lex,
        UserStore::new(),
        None,
        TuningConfig::default(),
    );
    let now = 1_720_000_000_u64;

    // 1. In-dictionary homophones (`实施` vs `事实`): 2 plain commits of `实施` MUST NOT override
    //    `BI-12L` contextual preference for `事实`!
    engine
        .user_store
        .record_commit("shishi", "实施", "com.apple.Notes", now);
    engine
        .user_store
        .record_commit("shishi", "实施", "com.apple.Notes", now + 1);
    let stage1_ss = vec![
        Candidate {
            text: "实施".into(),
            score: -2.5,
            kind: MatchKind::Exact,
            consumed_bytes: 6,
        },
        Candidate {
            text: "事实".into(),
            score: -3.0,
            kind: MatchKind::Exact,
            consumed_bytes: 6,
        },
    ];
    let ncands_ss = vec![
        NeuralBeamCandidate {
            text: "事实".into(),
            score: -4.0,
            lm_log_prob: -4.0,
            channel_cost: 0.0,
            consumed_bytes: 6,
            is_exact: true,
        },
        NeuralBeamCandidate {
            text: "实施".into(),
            score: -7.5,
            lm_log_prob: -7.5,
            channel_cost: 0.0,
            consumed_bytes: 6,
            is_exact: true,
        },
    ];
    let merged_ss = engine.merge_route_a_candidates(
        "com.apple.Notes",
        "这是一个",
        "shishi",
        now + 10,
        &stage1_ss,
        ncands_ss,
    );
    assert_eq!(
        merged_ss[0].text, "事实",
        "BI-12L contextual disambiguation on in-dict words must stay untouched: {merged_ss:?}"
    );

    // 2. Pronouns/particles (`他很好` vs `她很好`): 1 commit of `他很好` MUST NOT override `BI-12L`
    //    preferring `她很好` in female context!
    engine
        .user_store
        .record_commit("tahenhao", "他很好", "com.apple.Notes", now);
    let stage1_th = vec![
        Candidate {
            text: "他很好".into(),
            score: -2.0,
            kind: MatchKind::Exact,
            consumed_bytes: 8,
        },
        Candidate {
            text: "她".into(),
            score: -3.0,
            kind: MatchKind::Exact,
            consumed_bytes: 2,
        },
    ];
    let ncands_th = vec![
        NeuralBeamCandidate {
            text: "她很好".into(),
            score: -4.5,
            lm_log_prob: -4.5,
            channel_cost: 0.0,
            consumed_bytes: 8,
            is_exact: true,
        },
        NeuralBeamCandidate {
            text: "他很好".into(),
            score: -7.0,
            lm_log_prob: -7.0,
            channel_cost: 0.0,
            consumed_bytes: 8,
            is_exact: true,
        },
    ];
    let merged_th = engine.merge_route_a_candidates(
        "com.apple.Notes",
        "妈妈说",
        "tahenhao",
        now + 10,
        &stage1_th,
        ncands_th,
    );
    assert_eq!(
        merged_th[0].text, "她很好",
        "particle/pronoun clause must never override BI-12L context: {merged_th:?}"
    );

    // 3. Fresh 1-commit OOV name (`张小三`) DOES beat `BI-12L` `掌小伞`, AND after 12 days
    //    (`decayed_weight < 0.65`) steps down to `#2` (still visible ahead of partials via fixed
    //    `protected_lead`) instead of overriding forever!
    engine
        .user_store
        .record_commit("zhangxiaosan", "张小三", "com.apple.Notes", now);
    let stage1_oov = vec![
        Candidate {
            text: "张小三".into(),
            score: -2.0,
            kind: MatchKind::Exact,
            consumed_bytes: 12,
        },
        Candidate {
            text: "张".into(),
            score: -3.0,
            kind: MatchKind::Exact,
            consumed_bytes: 5,
        },
    ];
    let ncands_oov = vec![NeuralBeamCandidate {
        text: "掌小伞".into(),
        score: -7.0,
        lm_log_prob: -7.0,
        channel_cost: 0.0,
        consumed_bytes: 12,
        is_exact: true,
    }];
    let merged_fresh = engine.merge_route_a_candidates(
        "com.apple.Notes",
        "",
        "zhangxiaosan",
        now + 60,
        &stage1_oov,
        ncands_oov.clone(),
    );
    assert_eq!(merged_fresh[0].text, "张小三");

    let merged_decayed = engine.merge_route_a_candidates(
        "com.apple.Notes",
        "",
        "zhangxiaosan",
        now + 12 * 86_400,
        &stage1_oov,
        ncands_oov,
    );
    assert_eq!(
        merged_decayed[0].text, "掌小伞",
        "single-commit OOV name should decay out of #1 after 12 days"
    );
    assert_eq!(
        merged_decayed[1].text, "张小三",
        "decayed OOV phrase must stay at #2 ahead of partials: {merged_decayed:?}"
    );
}

#[test]
fn full_lifecycle_closure_idle_backspace_symmetrically_reverts_habits_and_app_affinity() {
    let tmp = tempfile::tempdir().unwrap();
    let db_path = tmp.path().join("user_store.db");
    let store = UserStore::open_sqlite(&db_path).unwrap();
    let mut lex = Lexicon::new();
    lex.insert_pinyin_word("你好", "ni hao", -2.0, false);

    let mut engine = ChimeEngine::with_custom_assets(
        ChimeConfig::default(),
        lex,
        store,
        #[cfg(feature = "neural-mlx")]
        None,
        TuningConfig::default(),
    );
    let app = "com.apple.Notes";
    let sid = engine.create_session(app);
    let now = 1_720_000_000_u64;

    // 1. Commit `你好` via Space — writes to `user_habits`, `custom_words`, AND `app_affinity`.
    for &b in b"nihao" {
        let _ = engine.process_key(sid, key(b, 0), now);
    }
    let committed = engine.process_key(sid, key(b' ', 49), now);
    assert_eq!(committed.committed_text, "你好");
    assert_eq!(
        engine
            .user_store()
            .candidate_authority("nihao", "你好", now + 1)
            .commit_count,
        1
    );
    assert_eq!(engine.user_store().app_affinity_count(app, "你好"), 1);

    // 2. Immediate idle Backspace (`Delete`) must symmetrically revert BOTH `user_habits` AND
    //    `app_affinity` in RAM and on disk (SQLite WAL), leaving zero ghost entries.
    let _ = engine.process_key(sid, key(0, 0x33), now + 2);
    assert_eq!(
        engine
            .user_store()
            .candidate_authority("nihao", "你好", now + 3)
            .commit_count,
        0
    );
    assert_eq!(
        engine.user_store().app_affinity_count(app, "你好"),
        0,
        "idle Backspace revert must symmetrically roll back app_affinity in RAM"
    );

    // 3. Reopen SQLite from disk and verify zero ghost rows persisted.
    drop(engine);
    let reopened = UserStore::open_sqlite(&db_path).unwrap();
    assert_eq!(
        reopened
            .candidate_authority("nihao", "你好", now + 4)
            .commit_count,
        0
    );
    assert_eq!(
        reopened.app_affinity_count(app, "你好"),
        0,
        "idle Backspace revert must symmetrically delete app_affinity row in SQLite"
    );
}

#[test]
fn static_lexicon_lookup_trait_decouples_oov_classifier_for_unit_stubs() {
    struct StubLexicon;
    impl StaticLexiconLookup for StubLexicon {
        fn lookup_exact(
            &self,
            _syllables: &[chime_phonetics::SyllableId],
        ) -> Vec<chime_lexicon::WordEntry> {
            Vec::new()
        }

        fn lookup_exact_static_surface_log_prob(
            &self,
            _syllables: &[chime_phonetics::SyllableId],
            _surface: &str,
        ) -> Option<f32> {
            None
        }

        fn lookup_cjk_static_log_prob(&self, surface: &str) -> Option<f32> {
            match surface {
                "银行" => Some(-2.8),
                "今天" => Some(-2.5),
                "开会" => Some(-3.1),
                _ => None,
            }
        }

        fn is_user_dict_match(
            &self,
            _raw_lower: &str,
            _surface: &str,
            _scheme: ShuangpinScheme,
        ) -> bool {
            false
        }

        fn bigram_bonus(&self, _prev: &str, _next: &str) -> f32 {
            0.0
        }
    }

    let stub = StubLexicon;
    assert!(!voice_bridge::is_oov_personal_cjk_phrase(&stub, "银行"));
    assert!(!voice_bridge::is_oov_personal_cjk_phrase(&stub, "今天开会"));
    assert!(!voice_bridge::is_oov_personal_cjk_phrase(&stub, "他很好"));
    assert!(voice_bridge::is_oov_personal_cjk_phrase(&stub, "张小三"));
}

#[cfg(feature = "neural-mlx")]
#[test]
fn route_a_merge_keeps_short_phrase_top4_and_interleaves_overflow_before_rare_singles() {
    use chime_decoder::{Candidate, MatchKind};
    use chime_neural::NeuralBeamCandidate;

    let engine = ChimeEngine::new(ChimeConfig::default());

    // 1) 8-byte 3-char query (`wojiyong`): legacy `raw.len() <= 6` kept only 1 full-span when score
    //    gap > 2.25; character-count aware keep_full must keep up to 4 exact full-span candidates
    //    right on Page 1 ahead of partials, and put remaining overflow BEFORE rare single-char tail
    //    (#7..#20).
    let mut stage1_short: Vec<Candidate> = vec![Candidate {
        text: "我既用".to_string(),
        score: -8.0,
        kind: MatchKind::Exact,
        consumed_bytes: 8,
    }];
    let wo_singles = [
        "我", "窝", "握", "卧", "沃", "蜗", "莴", "喔", "倭", "斡", "肟", "龌",
    ];
    for (i, ch) in wo_singles.iter().enumerate() {
        #[allow(clippy::cast_precision_loss)]
        stage1_short.push(Candidate {
            text: (*ch).to_string(),
            score: -10.0 - (i as f32) * 0.1,
            kind: MatchKind::Exact,
            consumed_bytes: 2,
        });
    }
    let ncands_short: Vec<NeuralBeamCandidate> = [
        ("我急用", -15.0),
        ("我即用", -16.0),
        ("我既用", -18.5),
        ("我急拥", -21.5),
        ("我喜歡", -22.0),
    ]
    .into_iter()
    .map(|(text, score)| NeuralBeamCandidate {
        text: text.to_string(),
        score,
        lm_log_prob: score,
        channel_cost: 0.0,
        is_exact: true,
        consumed_bytes: 8,
    })
    .collect();

    let merged_short = engine.merge_route_a_candidates(
        "com.mitchellh.ghostty",
        "本地能不能先把这 10 款字体安装了，",
        "wojiyong",
        1_798_315_000,
        &stage1_short,
        ncands_short,
    );
    assert_eq!(merged_short[0].text, "我急用");
    assert_eq!(
        merged_short[1].text, "我即用",
        "tight runner-up within 1.5 nats stays on Page 1: {merged_short:?}"
    );
    assert_eq!(
        merged_short[2].text, "我",
        "once no more plausible full-span words exist, leading single chars fill Page 1 \
         immediately: {merged_short:?}"
    );
    assert!(
        !merged_short.iter().any(|c| c.text == "我急拥"),
        "extreme forced-beam garbage (> 5.5 nats ungrounded) must be pruned: {merged_short:?}"
    );
    assert!(
        !merged_short.iter().any(|c| c.text == "我喜歡"),
        "stray Traditional variant must be filtered in Simplified mode: {merged_short:?}"
    );
    let pos_overflow = merged_short
        .iter()
        .position(|c| c.text == "我既用")
        .expect("moderate runner-up `我既用` must land on Page 2");
    let pos_rare_single = merged_short
        .iter()
        .position(|c| c.text == "龌")
        .expect("rare single char `龌` must stay reachable");
    assert!(
        pos_overflow < pos_rare_single && pos_overflow <= 10,
        "full-span overflow (`我既用` at {pos_overflow}) must appear on Page 2 before rare single \
         tail (`龌` at {pos_rare_single}): {merged_short:?}"
    );

    // 2) 5-char sentence: tight #2 stays on Page 1, and #3/#4 overflow appears immediately after
    //    prefix words + top 6 single chars (strictly before rare single chars #7..#12).
    let mut stage1_long: Vec<Candidate> = vec![
        Candidate {
            text: "今天天气真好".to_string(),
            score: -7.0,
            kind: MatchKind::Exact,
            consumed_bytes: 21,
        },
        Candidate {
            text: "今天".to_string(),
            score: -9.0,
            kind: MatchKind::Exact,
            consumed_bytes: 7,
        },
    ];
    for (i, ch) in wo_singles.iter().enumerate() {
        #[allow(clippy::cast_precision_loss)]
        stage1_long.push(Candidate {
            text: (*ch).to_string(),
            score: -10.0 - (i as f32) * 0.1,
            kind: MatchKind::Exact,
            consumed_bytes: 3,
        });
    }
    let ncands_long: Vec<NeuralBeamCandidate> = [
        ("今天天气真好", -12.0),
        ("今天天气正好", -13.5),
        ("今天天气真号", -16.0),
        ("今天天气珍好", -17.0),
    ]
    .into_iter()
    .map(|(text, score)| NeuralBeamCandidate {
        text: text.to_string(),
        score,
        lm_log_prob: score,
        channel_cost: 0.0,
        is_exact: true,
        consumed_bytes: 21,
    })
    .collect();
    let merged_long = engine.merge_route_a_candidates(
        "com.apple.Notes",
        "",
        "jintiantianqizhenhao",
        1_798_315_000,
        &stage1_long,
        ncands_long,
    );
    assert_eq!(merged_long[1].text, "今天天气正好");
    let pos_long3 = merged_long
        .iter()
        .position(|c| c.text == "今天天气真号")
        .unwrap();
    let pos_rare = merged_long.iter().position(|c| c.text == "龌").unwrap();
    assert!(
        pos_long3 < pos_rare && pos_long3 <= 10,
        "sentence full-span #3 (`{pos_long3}`) must land on Page 2 before rare singles \
         (`{pos_rare}`)"
    );
}

#[cfg(feature = "neural-mlx")]
#[test]
fn route_a_merge_never_drops_exact_stage1_words_or_lets_single_rejection_bury_habit() {
    use chime_decoder::{Candidate, MatchKind};
    use chime_neural::NeuralBeamCandidate;

    let mut engine = ChimeEngine::new(ChimeConfig::default());
    let now = 1_798_410_000_u64;
    for i in 0..30 {
        engine
            .user_store
            .record_commit("bushu", "部署", "com.mitchellh.ghostty", now - 60 + i);
    }
    for i in 0..5 {
        engine
            .user_store
            .record_commit("bushu", "步数", "com.mitchellh.ghostty", now - 20 + i);
    }
    // Repro: a single contextual pick of `步数` over `部署`.
    engine
        .user_store
        .record_negative_feedback("bushu", "部署", "步数");

    // Stage 1 produces exact dictionary words `部署`, `步数`, `部属`, `不输` plus partial singles.
    let stage1 = vec![
        Candidate {
            text: "步数".into(),
            score: -2.0,
            kind: MatchKind::Exact,
            consumed_bytes: 5,
        },
        Candidate {
            text: "部署".into(),
            score: -2.5,
            kind: MatchKind::Exact,
            consumed_bytes: 5,
        },
        Candidate {
            text: "部属".into(),
            score: -4.8,
            kind: MatchKind::Exact,
            consumed_bytes: 5,
        },
        Candidate {
            text: "不输".into(),
            score: -5.2,
            kind: MatchKind::Exact,
            consumed_bytes: 5,
        },
        Candidate {
            text: "不".into(),
            score: -6.0,
            kind: MatchKind::Exact,
            consumed_bytes: 2,
        },
        Candidate {
            text: "部".into(),
            score: -6.2,
            kind: MatchKind::Exact,
            consumed_bytes: 2,
        },
    ];

    // Simulate Route A beam returning wide-spread neural candidates where `部属` is omitted from
    // `ncands` (falling to `tail_base`, > 9.0 nats below `top_score`) AND an ungrounded forced-beam
    // garbage candidate (`布暑`) also appears far below `top_score`.
    let ncands = vec![
        NeuralBeamCandidate {
            text: "步数".into(),
            score: -2.5,
            lm_log_prob: -2.5,
            channel_cost: 0.0,
            is_exact: true,
            consumed_bytes: 5,
        },
        NeuralBeamCandidate {
            text: "不输".into(),
            score: -10.5,
            lm_log_prob: -10.5,
            channel_cost: 0.0,
            is_exact: true,
            consumed_bytes: 5,
        },
        NeuralBeamCandidate {
            text: "布暑".into(),
            score: -11.0,
            lm_log_prob: -11.0,
            channel_cost: 0.0,
            is_exact: true,
            consumed_bytes: 5,
        },
    ];

    let merged = engine.merge_route_a_candidates(
        "com.mitchellh.ghostty",
        "当然",
        "bushu",
        now,
        &stage1,
        ncands,
    );
    let texts: Vec<&str> = merged.iter().map(|c| c.text.as_str()).collect();

    // 1. 30-commit habit `部署` MUST survive Route A merge and stay on Page 1 (top 4)!
    let pos_bushu = texts.iter().position(|&t| t == "部署");
    assert!(
        pos_bushu.is_some_and(|p| p < 4),
        "30-commit `部署` must remain on Page 1 after Route A merge, got {texts:?}"
    );
    // 2. Even exact Stage-1 dictionary word `部属` omitted from `ncands` with delta > 9.0 MUST
    //    remain reachable in the candidate list instead of disappearing!
    assert!(
        texts.contains(&"部属"),
        "exact Stage-1 word `部属` must never be pruned from candidate list, got {texts:?}"
    );
    // 3. Ungrounded forced-beam garbage (`布暑`, delta > 5.5) is still pruned cleanly!
    assert!(
        !texts.contains(&"布暑"),
        "ungrounded garbage `布暑` should still be pruned, got {texts:?}"
    );
}

#[cfg(feature = "neural-mlx")]
fn make_stage1_cand(text: &str, score: f32, kind: MatchKind, consumed_bytes: usize) -> Candidate {
    Candidate {
        text: text.into(),
        score,
        kind,
        consumed_bytes,
    }
}

#[cfg(feature = "neural-mlx")]
fn make_neural_cand(
    text: &str,
    lm_log_prob: f32,
    channel_cost: f32,
    is_exact: bool,
    consumed_bytes: usize,
) -> chime_neural::NeuralBeamCandidate {
    chime_neural::NeuralBeamCandidate {
        text: text.into(),
        score: lm_log_prob + channel_cost,
        lm_log_prob,
        channel_cost,
        is_exact,
        consumed_bytes,
    }
}

#[cfg(feature = "neural-mlx")]
fn make_reg_engine(cfg: ChimeConfig) -> ChimeEngine {
    let mut lex = Lexicon::new();
    for (surf, py, lp) in [
        ("升级", "sheng ji", -3.45),
        ("审计", "shen ji", -4.24),
        ("神机", "shen ji", -5.87),
        ("乘机", "cheng ji", -4.60),
        ("千乘", "qian sheng", -6.20),
        ("墨迹", "mo ji", -5.50),
        ("会计", "kuai ji", -4.10),
        ("汇集", "hui ji", -4.80),
        ("省级", "sheng ji", -3.91),
        ("生计", "sheng ji", -4.65),
        ("深基", "shen ji", -6.20),
        ("生", "sheng", -5.0),
        ("省", "sheng", -5.1),
        ("致谢", "zhi xie", -5.17),
        ("之", "zhi", -4.0),
        ("苛刻", "ke ke", -5.00),
        ("可可", "ke ke", -4.70),
        ("可", "ke", -4.0),
        ("实时", "shi shi", -3.80),
        ("试试", "shi shi", -3.79),
        ("是", "shi", -2.5),
        ("落寞", "luo mo", -4.50),
        ("落", "luo", -5.0),
    ] {
        lex.insert_pinyin_word(surf, py, lp, false);
    }
    ChimeEngine::with_custom_assets(cfg, lex, UserStore::new(), None, TuningConfig::default())
}

#[cfg(feature = "neural-mlx")]
#[test]
fn reg283_fuzzy_shengji_preserves_shenji_on_page1_and_shenji_pref_beats_fuzzy_upgrade() {
    let mut cfg = ChimeConfig::default();
    cfg.fuzzy.en_eng = true;
    cfg.fuzzy.fuzzy_penalty = 0.35;
    let mut engine = make_reg_engine(cfg);
    let now = 1_798_536_000_u64;

    // 1. Exact repro: `升级` committed 19 times under `shengji`, while `审计` is a grounded
    //    `en_eng` fuzzy match whose delta from `升级` exceeds 7.5 nats once habit boost applies.
    for i in 0..19 {
        engine
            .user_store
            .record_commit("shengji", "升级", "com.mitchellh.ghostty", now - 60 + i);
    }
    let stage1 = vec![
        make_stage1_cand("升级", -3.45, MatchKind::Exact, 7),
        make_stage1_cand("审计", -4.59, MatchKind::Fuzzy, 7),
        make_stage1_cand("神机", -6.22, MatchKind::Fuzzy, 7),
        make_stage1_cand("深基", -6.50, MatchKind::Fuzzy, 7),
        make_stage1_cand("省级", -3.91, MatchKind::Exact, 7),
        make_stage1_cand("生计", -4.65, MatchKind::Exact, 7),
        make_stage1_cand("生", -12.41, MatchKind::Exact, 5),
        make_stage1_cand("省", -12.45, MatchKind::Exact, 5),
    ];
    // Repro exact screenshot scenario (`ctx="好"`): `神机` slightly edges `审计` in raw BI-12L
    // (`-14.64` vs `-14.88`), yet `审计` has much higher dictionary frequency (`-4.59` vs `-6.22`)
    // and Ghostty app affinity (`4` commits under `shenji`) -> `审计` must beat `神机` on Page 1!
    for i in 0..4 {
        engine
            .user_store
            .record_commit("shenji", "审计", "com.mitchellh.ghostty", now - 30 + i);
    }
    let ncands = vec![
        make_neural_cand("升级", -4.22, 0.0, true, 7),
        make_neural_cand("神机", -14.64, -0.70, false, 7),
        make_neural_cand("审计", -14.88, -0.70, false, 7),
        make_neural_cand("生计", -13.89, 0.0, true, 7),
    ];
    let merged = engine.merge_route_a_candidates(
        "com.mitchellh.ghostty",
        "好",
        "shengji",
        now,
        &stage1,
        ncands,
    );
    let pos_shenji = merged.iter().position(|c| c.text == "审计");
    let pos_shenji_rare = merged.iter().position(|c| c.text == "神机");
    let pos_single = merged.iter().position(|c| c.text == "生").unwrap();
    assert!(
        pos_shenji.is_some_and(|p| p < pos_single && p < 4),
        "fuzzy `审计` must appear on Page 1 ahead of single-char partials, got {:?}",
        merged.iter().map(|c| (&c.text, c.kind)).collect::<Vec<_>>()
    );
    assert!(
        pos_shenji_rare.is_some_and(|r| pos_shenji.unwrap() < r),
        "common fuzzy `审计` must rank ahead of rare `神机`, got {:?}",
        merged.iter().map(|c| (&c.text, c.kind)).collect::<Vec<_>>()
    );
    assert!(
        chime_phonetics::is_bound_archaic_polyphone_reading('乘', "sheng"),
        "archaic reading `乘=sheng` must be guarded so `乘机` does not hijack `shengji`"
    );
    assert_eq!(
        merged[pos_shenji.unwrap()].kind,
        MatchKind::Fuzzy,
        "fuzzy Route-A candidate must retain MatchKind::Fuzzy instead of TypoCorrected"
    );
    assert!(
        merged.iter().any(|c| c.text == "深基"),
        "secondary Stage-1 fuzzy candidate omitted from Route-A must never be dropped"
    );

    // 2. Sibling repro: typing exact `shenji` after rejecting fuzzy `升级` in favor of `审计` must
    //    immediately lift exact `审计` to #1 over fuzzy `升级`.
    engine
        .user_store
        .record_negative_feedback("shenji", "升级", "审计");
    let stage1_exact = vec![
        make_stage1_cand("审计", -4.24, MatchKind::Exact, 6),
        make_stage1_cand("升级", -3.80, MatchKind::Fuzzy, 6),
        make_stage1_cand("什", -12.65, MatchKind::Exact, 4),
    ];
    let ncands_exact = vec![
        make_neural_cand("升级", -4.22, -0.70, false, 6),
        make_neural_cand("审计", -10.66, 0.0, true, 6),
    ];
    let merged_exact = engine.merge_route_a_candidates(
        "com.mitchellh.ghostty",
        "从一个苛刻的攻击者的角度继续大幅度",
        "shenji",
        now,
        &stage1_exact,
        ncands_exact,
    );
    assert_eq!(
        merged_exact[0].text, "审计",
        "preferred exact `审计` must beat fuzzy `升级` on `shenji`"
    );
}

#[cfg(feature = "neural-mlx")]
#[test]
fn reg284_grounded_short_words_beat_ungrounded_split_nonwords_with_context() {
    let engine = make_reg_engine(ChimeConfig::default());
    let now = 1_798_536_000_u64;

    // 1. `zhixie` under `...补上对 #249 的`: grounded `致谢` must beat ungrounded `值写`/`值解`.
    let merged_zhixie = engine.merge_route_a_candidates(
        "com.mitchellh.ghostty",
        "fix CI 然后合并 252，补上对 #249 的",
        "zhixie",
        now,
        &[
            make_stage1_cand("致谢", -5.17, MatchKind::Exact, 6),
            make_stage1_cand("之", -12.14, MatchKind::Exact, 3),
        ],
        vec![
            make_neural_cand("值写", -11.98, 0.0, true, 6),
            make_neural_cand("值解", -13.05, 0.0, true, 6),
            make_neural_cand("致谢", -13.41, 0.0, true, 6),
        ],
    );
    assert_eq!(
        merged_zhixie[0].text,
        "致谢",
        "grounded dictionary word `致谢` must beat ungrounded non-word `值写`, got {:?}",
        merged_zhixie
            .iter()
            .take(4)
            .map(|c| &c.text)
            .collect::<Vec<_>>()
    );

    // 2. `keke` under `...从一个`: grounded `苛刻` must beat ungrounded `磕磕`/`科科`.
    let merged_keke = engine.merge_route_a_candidates(
        "com.mitchellh.ghostty",
        "用同样的方式角度，从一个",
        "keke",
        now,
        &[
            make_stage1_cand("可可", -4.70, MatchKind::Exact, 4),
            make_stage1_cand("苛刻", -5.00, MatchKind::Exact, 4),
            make_stage1_cand("可", -12.24, MatchKind::Exact, 2),
        ],
        vec![
            make_neural_cand("磕磕", -12.25, 0.0, true, 4),
            make_neural_cand("科科", -13.12, 0.0, true, 4),
            make_neural_cand("苛刻", -13.62, 0.0, true, 4),
        ],
    );
    assert_eq!(
        merged_keke[0].text,
        "苛刻",
        "grounded dictionary word `苛刻` must beat ungrounded `磕磕`, got {:?}",
        merged_keke
            .iter()
            .take(4)
            .map(|c| &c.text)
            .collect::<Vec<_>>()
    );
}

#[cfg(feature = "neural-mlx")]
#[test]
fn reg285_contextual_habit_yields_to_strong_context_but_keeps_standalone_and_oov_authority() {
    let mut engine = make_reg_engine(ChimeConfig::default());
    let now = 1_798_536_000_u64;

    // Build a 9-commit habit for `shishi -> 试试` (which would previously hard-lock #1).
    for i in 0..9 {
        engine
            .user_store
            .record_commit("shishi", "试试", "com.mitchellh.ghostty", now - 60 + i);
    }
    let stage1 = vec![
        make_stage1_cand("实时", -3.80, MatchKind::Exact, 6),
        make_stage1_cand("试试", -3.79, MatchKind::Exact, 6),
        make_stage1_cand("是", -11.27, MatchKind::Exact, 3),
    ];
    let ncands = vec![
        make_neural_cand("实时", -6.03, 0.0, true, 6),
        make_neural_cand("试试", -13.50, 0.0, true, 6),
    ];

    // 1. With strong left context (`查看日志的`), `实时` must win #1 while `试试` stays visible on
    //    Page 1.
    let merged_ctx = engine.merge_route_a_candidates(
        "com.mitchellh.ghostty",
        "查看日志的",
        "shishi",
        now,
        &stage1,
        ncands.clone(),
    );
    assert_eq!(
        merged_ctx[0].text, "实时",
        "strong contextual winner `实时` must beat historical habit `试试`"
    );
    let pos_habit = merged_ctx.iter().position(|c| c.text == "试试");
    assert!(
        pos_habit.is_some_and(|p| p < 4),
        "frequent habit `试试` must remain visible on Page 1, got {:?}",
        merged_ctx
            .iter()
            .take(5)
            .map(|c| &c.text)
            .collect::<Vec<_>>()
    );

    // 2. Boundary counter-example: with empty left context (`""`), standalone `shishi` still
    //    respects the user's personal habit floor (`试试` leads #1).
    let merged_no_ctx = engine.merge_route_a_candidates(
        "com.mitchellh.ghostty",
        "",
        "shishi",
        now,
        &stage1,
        ncands,
    );
    assert_eq!(
        merged_no_ctx[0].text, "试试",
        "standalone no-context typing must preserve personal habit priority"
    );

    // 3. Boundary counter-example: previously committed OOV phrase is never penalized by ungrounded
    //    non-word penalty even under active left context.
    engine
        .user_store
        .record_commit("luomo", "落墨", "com.mitchellh.ghostty", now - 10);
    let merged_oov = engine.merge_route_a_candidates(
        "com.mitchellh.ghostty",
        "启动",
        "luomo",
        now,
        &[
            make_stage1_cand("落寞", -4.50, MatchKind::Exact, 5),
            make_stage1_cand("落", -11.0, MatchKind::Exact, 3),
        ],
        vec![
            make_neural_cand("落墨", -8.00, 0.0, true, 5),
            make_neural_cand("落寞", -9.00, 0.0, true, 5),
        ],
    );
    assert_eq!(
        merged_oov[0].text, "落墨",
        "committed personal OOV phrase `落墨` must never suffer ungrounded penalty"
    );
}

#[cfg(feature = "neural-mlx")]
#[test]
fn reg286_apply_route_a_result_preserves_rolling_context_when_ax_context_is_empty() {
    use chime_neural::{NeuralBeamCandidate, RouteAResult};

    let mut engine = make_reg_engine(ChimeConfig::default());
    let sid = engine.create_session("com.mitchellh.ghostty");
    let now = 1_798_536_000_u64;

    // Seed rolling app context (as happens in Ghostty when AX `context.left()` is empty) and a
    // 9-commit habit for `试试` so empty-context merge would wrongly force `试试` to #1!
    for i in 0..9 {
        engine
            .user_store
            .record_commit("shishi", "试试", "com.mitchellh.ghostty", now - 60 + i);
    }
    engine.record_app_rolling_context("com.mitchellh.ghostty", "查看日志的");

    // Type `shishi` with empty AX left context.
    for b in *b"shishi" {
        let _ = engine.process_key(sid, key(b, 0), now);
    }
    let pos = engine
        .sessions
        .iter()
        .position(|s| s.id == SessionId(sid))
        .unwrap();
    assert!(
        engine.sessions[pos].context.left().is_empty(),
        "test requires empty AX left context to exercise rolling-context fallback"
    );
    assert!(
        engine.effective_left_context(pos).contains("查看日志的"),
        "effective_left_context must supplement empty AX left context from rolling entity bus"
    );

    let gen_id = engine.sessions[pos].composing.generation.raw();
    let applied = engine.apply_route_a_result(
        RouteAResult {
            session_id: sid,
            generation_id: gen_id,
            candidates: vec![
                NeuralBeamCandidate {
                    text: "实时".into(),
                    score: -6.03,
                    lm_log_prob: -6.03,
                    channel_cost: 0.0,
                    is_exact: true,
                    consumed_bytes: 6,
                },
                NeuralBeamCandidate {
                    text: "试试".into(),
                    score: -13.50,
                    lm_log_prob: -13.50,
                    channel_cost: 0.0,
                    is_exact: true,
                    consumed_bytes: 6,
                },
            ],
            elapsed_ms: 12,
            is_tier2: false,
        },
        SessionId(sid),
        60,
        now,
    );
    assert!(applied, "apply_route_a_result must apply fresh generation");
    assert_eq!(
        engine.sessions[pos].composing.all_candidates[0].text, "实时",
        "async Route-A delivery must use effective_left_context so `实时` beats habit `试试`"
    );
}

#[cfg(feature = "neural-mlx")]
#[test]
fn reg287_universal_polyphone_grounding_vetoes_false_word_readings_in_route_a_merge() {
    let mut cfg = ChimeConfig::default();
    cfg.fuzzy.en_eng = true;
    cfg.fuzzy.fuzzy_penalty = 0.35;
    let engine = make_reg_engine(cfg);
    let now = 1_798_536_000_u64;

    // 1. `shengji`: `乘机` (authoritative reading `cheng ji`, NOT `sheng ji`) must be vetoed and
    //    excluded from Page 1 even if raw BI-12L scored it higher than `升级` and `审计`!
    let merged_shengji = engine.merge_route_a_candidates(
        "com.mitchellh.ghostty",
        "好\n",
        "shengji",
        now,
        &[
            make_stage1_cand("升级", -3.45, MatchKind::Exact, 7),
            make_stage1_cand("审计", -4.59, MatchKind::Fuzzy, 7),
            make_stage1_cand("生", -12.41, MatchKind::Exact, 5),
        ],
        vec![
            make_neural_cand("乘机", -11.44, 0.0, true, 7),
            make_neural_cand("升级", -12.50, 0.0, true, 7),
            make_neural_cand("审计", -13.10, -0.70, false, 7),
        ],
    );
    assert_eq!(merged_shengji[0].text, "升级");
    let pos_single = merged_shengji.iter().position(|c| c.text == "生").unwrap();
    let pos_chengji = merged_shengji.iter().position(|c| c.text == "乘机");
    assert!(
        pos_chengji.is_none_or(|p| p > pos_single),
        "false polyphone `乘机` must never appear on Page 1 for `shengji`, got {:?}",
        merged_shengji.iter().map(|c| &c.text).collect::<Vec<_>>()
    );

    // 2. `moji`: unlicensed secondary polyphone stitch `没记` (`没=mo`) must lose to `墨迹`.
    let merged_moji = engine.merge_route_a_candidates(
        "com.mitchellh.ghostty",
        "写字的",
        "moji",
        now,
        &[
            make_stage1_cand("墨迹", -5.50, MatchKind::Exact, 4),
            make_stage1_cand("模", -12.55, MatchKind::Exact, 2),
        ],
        vec![
            make_neural_cand("没记", -12.00, 0.0, true, 4),
            make_neural_cand("墨迹", -14.00, 0.0, true, 4),
        ],
    );
    assert_eq!(
        merged_moji[0].text, "墨迹",
        "grounded `墨迹` must beat unlicensed secondary-polyphone stitch `没记`"
    );

    // 3. `huiji`: contradictory dictionary reading `会计` (`kuai ji`, NOT `hui ji`) must be vetoed
    //    so `汇集` wins #1.
    let merged_huiji = engine.merge_route_a_candidates(
        "com.mitchellh.ghostty",
        "把数据",
        "huiji",
        now,
        &[
            make_stage1_cand("汇集", -4.80, MatchKind::Exact, 5),
            make_stage1_cand("会", -11.00, MatchKind::Exact, 3),
        ],
        vec![
            make_neural_cand("会计", -8.00, 0.0, true, 5),
            make_neural_cand("汇集", -11.00, 0.0, true, 5),
        ],
    );
    assert_eq!(
        merged_huiji[0].text, "汇集",
        "contradictory `会计` under `huiji` must be vetoed so `汇集` wins #1"
    );

    // 4. Attested classical compound `qiansheng -> 千乘` passes cleanly at #1!
    let merged_qiansheng = engine.merge_route_a_candidates(
        "com.mitchellh.ghostty",
        "",
        "qiansheng",
        now,
        &[
            make_stage1_cand("千乘", -6.20, MatchKind::Exact, 9),
            make_stage1_cand("千", -10.00, MatchKind::Exact, 4),
        ],
        vec![make_neural_cand("千乘", -10.00, 0.0, true, 9)],
    );
    assert_eq!(merged_qiansheng[0].text, "千乘");
}

#[cfg(feature = "neural-mlx")]
#[test]
fn reg289_raw_canonical_pinyin_never_enters_candidates_even_if_historically_in_user_habits() {
    let mut engine = make_reg_engine(ChimeConfig::default());
    let now = 1_798_536_000_u64;

    // Simulate historical pollution where `('shengji', 'shengji')` was recorded in `user_habits`.
    engine
        .user_store
        .record_commit("shengji", "shengji", "com.mitchellh.ghostty", now - 30);

    // 1. Stage-1 decode must NOT surface raw lowercase Pinyin `shengji` in candidates.
    let s1 = engine.decode_stateless("shengji", "", "com.mitchellh.ghostty");
    assert!(
        !s1.iter().any(|c| c.text.eq_ignore_ascii_case("shengji")),
        "raw canonical Pinyin `shengji` must not occupy Stage-1 candidates, got {:?}",
        s1.iter().map(|c| &c.text).collect::<Vec<_>>()
    );

    // 2. Route-A merge must ALSO exclude raw canonical Pinyin `shengji` even if passed in.
    let merged = engine.merge_route_a_candidates(
        "com.mitchellh.ghostty",
        "",
        "shengji",
        now,
        &[
            make_stage1_cand("升级", -3.45, MatchKind::Exact, 7),
            make_stage1_cand("shengji", -1.31, MatchKind::Exact, 7),
            make_stage1_cand("省级", -3.91, MatchKind::Exact, 7),
            make_stage1_cand("生", -12.41, MatchKind::Exact, 5),
        ],
        vec![
            make_neural_cand("升级", -4.22, 0.0, true, 7),
            make_neural_cand("shengji", -6.00, 0.0, true, 7),
            make_neural_cand("省级", -13.59, 0.0, true, 7),
        ],
    );
    assert!(
        !merged
            .iter()
            .any(|c| c.text.eq_ignore_ascii_case("shengji")),
        "raw canonical Pinyin `shengji` must never occupy any candidate slot, got {:?}",
        merged.iter().map(|c| &c.text).collect::<Vec<_>>()
    );

    // 3. Boundary counter-example: genuine non-Pinyin tech word (`tensa`) is still preserved.
    engine
        .user_store
        .record_commit("tensa", "tensa", "com.mitchellh.ghostty", now - 10);
    let s1_en = engine.decode_stateless("tensa", "", "com.mitchellh.ghostty");
    assert!(
        s1_en.iter().any(|c| c.text == "tensa"),
        "non-Pinyin English/tech word `tensa` must remain in candidates, got {:?}",
        s1_en.iter().map(|c| &c.text).collect::<Vec<_>>()
    );
}

#[cfg(feature = "neural-mlx")]
#[test]
fn reg290_long_sentence_fuzzy_and_calibrated_dynamic_entities_preserve_shenji() {
    let mut cfg = ChimeConfig::default();
    cfg.fuzzy.en_eng = true;
    cfg.fuzzy.in_ing = true;
    cfg.fuzzy.fuzzy_penalty = 0.35;
    let mut engine = make_reg_engine(cfg);
    engine
        .lexicon
        .insert_pinyin_word("升级", "sheng ji", -3.40, false);
    engine
        .lexicon
        .insert_pinyin_word("省级", "sheng ji", -3.95, false);
    engine
        .lexicon
        .insert_pinyin_word("生计", "sheng ji", -4.75, false);
    engine
        .lexicon
        .insert_pinyin_word("审计", "shen ji", -4.24, false);
    engine
        .lexicon
        .insert_pinyin_word("结果", "jie guo", -3.10, false);
    engine
        .lexicon
        .insert_pinyin_word("如何", "ru he", -3.25, false);
    engine
        .lexicon
        .insert_pinyin_word("金农", "jin nong", -6.30, false);
    let now = 1_798_571_400_u64;

    // 1. Exact repro: committing everyday common dictionary word `shengji -> 升级` 19 times and
    //    recording it as a recent entity MUST NOT inject `升级` with a +4.2 nat dynamic entity
    //    bonus into `shengjijieguoruhe`, whereas OOV personal names (`陈晓岚`) and rare domain
    //    terms (`金农`, lp=-6.30) ARE preserved with calibrated boosts!
    for i in 0..19 {
        engine
            .user_store
            .record_commit("shengji", "升级", "com.mitchellh.ghostty", now - 600 + i);
    }
    engine.entity_bus.record_recent_entity("升级");
    engine
        .user_store
        .record_commit("chenxiaolan", "陈晓岚", "com.mitchellh.ghostty", now - 60);
    engine
        .user_store
        .record_commit("jinnong", "金农", "com.mitchellh.ghostty", now - 30);
    engine.entity_bus.record_recent_entity("落墨");

    let dyn_shengji =
        engine.active_dynamic_entities("shengjijieguoruhe", "com.mitchellh.ghostty", now);
    assert!(
        !dyn_shengji.iter().any(|(_, surf, _)| surf == "升级"),
        "everyday common word `升级` must not be injected as a Route-A DynamicEntity, got \
         {dyn_shengji:?}"
    );
    let dyn_oov = engine.active_dynamic_entities(
        "zhao_chenxiaolan_jinnong_luomo",
        "com.mitchellh.ghostty",
        now,
    );
    assert!(
        dyn_oov
            .iter()
            .any(|(_, surf, boost)| surf == "陈晓岚" && *boost >= 2.1),
        "OOV personal name `陈晓岚` must retain full DynamicEntity boost, got {dyn_oov:?}"
    );
    assert!(
        dyn_oov
            .iter()
            .any(|(_, surf, boost)| surf == "金农" && *boost <= 1.20 && *boost > 0.0),
        "rare domain term `金农` must receive a bounded calibrated boost (<=1.20), got {dyn_oov:?}"
    );
    assert!(
        dyn_oov.iter().any(|(_, surf, _)| surf == "落墨"),
        "recent OOV entity `落墨` must remain active in DynamicEntity, got {dyn_oov:?}"
    );

    // 2. Sibling: 6-char sentence `审计结果如何` is lexically grounded (`审计+结果+如何`), so
    //    `merge_route_a_candidates` keeps fuzzy `审计结果如何` on Page 1 even as runner-up AND
    //    Stage-1 partial prefixes preserve fuzzy `审计` for `shengjijieguoruhe`.
    assert!(
        chime_lexicon::is_lexically_grounded_cjk_sentence(&engine.lexicon, "审计结果如何"),
        "valid 6-char sentence `审计结果如何` must be recognized as lexically grounded"
    );
    let s1_long = engine.decode_stateless("shengjijieguoruhe", "", "com.mitchellh.ghostty");
    assert!(
        s1_long
            .iter()
            .take(6)
            .any(|c| c.text == "审计" && c.kind == MatchKind::Fuzzy),
        "Stage-1 Page-1 prefixes for `shengjijieguoruhe` with en_eng=true must include fuzzy \
         `审计`, got {:?}",
        s1_long
            .iter()
            .take(6)
            .map(|c| (&c.text, c.kind, c.score))
            .collect::<Vec<_>>()
    );

    let merged_long = engine.merge_route_a_candidates(
        "com.mitchellh.ghostty",
        "好。",
        "shengjijieguoruhe",
        now,
        &s1_long,
        vec![
            make_neural_cand("升级结果如何", -21.20, 0.0, true, 17),
            make_neural_cand("审计结果如何", -21.30, -0.70, false, 17),
            make_neural_cand("生计结果如何", -28.40, 0.0, true, 17),
        ],
    );
    let top2: Vec<&str> = merged_long
        .iter()
        .take(2)
        .map(|c| c.text.as_str())
        .collect();
    assert_eq!(
        top2,
        vec!["升级结果如何", "审计结果如何"],
        "lexically grounded 6-char fuzzy sentence `审计结果如何` must stay on Page-1 Slot #2 when \
         runner-up, got {:?}",
        merged_long
            .iter()
            .take(6)
            .map(|c| (&c.text, c.kind, c.score))
            .collect::<Vec<_>>()
    );

    // 3. Boundary counter-examples: forced 6-char gibberish stitch is NOT grounded, and disabling
    //    `en_eng` prevents fuzzy `审计` from appearing in `shengjijieguoruhe` Stage-1 prefixes.
    assert!(
        !chime_lexicon::is_lexically_grounded_cjk_sentence(&engine.lexicon, "中果人明很号"),
        "6-char forced gibberish stitch must not be classified as lexically grounded"
    );
    let mut strict_engine = make_reg_engine(ChimeConfig::default());
    strict_engine
        .lexicon
        .insert_pinyin_word("升级", "sheng ji", -3.40, false);
    strict_engine
        .lexicon
        .insert_pinyin_word("审计", "shen ji", -4.24, false);
    strict_engine
        .lexicon
        .insert_pinyin_word("结果", "jie guo", -3.10, false);
    strict_engine
        .lexicon
        .insert_pinyin_word("如何", "ru he", -3.25, false);
    let s1_strict =
        strict_engine.decode_stateless("shengjijieguoruhe", "", "com.mitchellh.ghostty");
    assert!(
        !s1_strict.iter().take(6).any(|c| c.text == "审计"),
        "with en_eng=false, `审计` must not appear in `shengjijieguoruhe` prefixes, got {:?}",
        s1_strict
            .iter()
            .take(6)
            .map(|c| &c.text)
            .collect::<Vec<_>>()
    );
}

#[cfg(feature = "neural-mlx")]
#[test]
fn reg291_expanded_grid_prunes_long_sentence_viterbi_spam_and_promotes_winning_prefix_and_fuzzy_chars()
 {
    let mut cfg = ChimeConfig::default();
    cfg.fuzzy.en_eng = true;
    cfg.fuzzy.in_ing = true;
    cfg.fuzzy.fuzzy_penalty = 0.35;
    let mut engine = make_reg_engine(cfg);
    for (surf, py, lp) in [
        ("升级", "sheng ji", -3.40),
        ("省级", "sheng ji", -3.95),
        ("生计", "sheng ji", -4.15),
        ("审计", "shen ji", -4.24),
        ("结果", "jie guo", -3.10),
        ("出来", "chu lai", -3.20),
        ("告诉", "gao su", -3.30),
        ("生", "sheng", -2.30),
        ("省", "sheng", -3.10),
        ("眚", "sheng", -8.40),
        ("审", "shen", -3.60),
        ("床前明月光", "chuang qian ming yue guang", -4.20),
    ] {
        engine.lexicon.insert_pinyin_word(surf, py, lp, false);
    }
    let now = 1_798_572_700_u64;
    let raw = "shengjijieguochulaigaosuwo";

    // 1. Exact repro: Stage-1 Viterbi full-span tail spam (`审计结果出来告诉沃/窝/蜗/卧`,
    //    `生技结果出来告诉我`) must be pruned on 5+ char sentences, while legitimate tight neural
    //    runner-up (`升级结果出来告诉我`) stays reachable AND #1's leading prefix `审计` is
    //    promoted right to Slot #2!
    let s1 = vec![
        make_stage1_cand("升级结果出来告诉我", -9.0, MatchKind::Exact, raw.len()),
        make_stage1_cand("生技结果出来告诉我", -10.1, MatchKind::Exact, raw.len()),
        make_stage1_cand("审计结果出来告诉沃", -10.5, MatchKind::Fuzzy, raw.len()),
        make_stage1_cand("审计结果出来告诉窝", -10.6, MatchKind::Fuzzy, raw.len()),
        make_stage1_cand("审计结果出来告诉蜗", -10.7, MatchKind::Fuzzy, raw.len()),
        make_stage1_cand("审计结果出来告诉卧", -10.8, MatchKind::Fuzzy, raw.len()),
        make_stage1_cand("升级", -9.05, MatchKind::Exact, 7),
        make_stage1_cand("省级", -9.51, MatchKind::Exact, 7),
        make_stage1_cand("生计", -9.71, MatchKind::Exact, 7),
        make_stage1_cand("审计", -10.22, MatchKind::Fuzzy, 7),
        make_stage1_cand("生", -12.41, MatchKind::Exact, 5),
        make_stage1_cand("省", -12.45, MatchKind::Exact, 5),
    ];
    let merged = engine.merge_route_a_candidates(
        "com.mitchellh.ghostty",
        "",
        raw,
        now,
        &s1,
        vec![
            make_neural_cand("审计结果出来告诉我", -22.50, -0.70, false, raw.len()),
            make_neural_cand("升级结果出来告诉我", -27.20, 0.0, true, raw.len()),
        ],
    );
    assert_eq!(merged[0].text, "审计结果出来告诉我");
    assert_eq!(
        merged[1].text,
        "审计",
        "leading word `审计` of #1 Route-A winner must promote to Slot #2, got {:?}",
        merged.iter().take(8).map(|c| &c.text).collect::<Vec<_>>()
    );
    assert!(
        merged.iter().any(|c| c.text == "升级结果出来告诉我"),
        "tight neural runner-up `升级结果出来告诉我` must remain reachable"
    );
    for spam in [
        "生技结果出来告诉我",
        "审计结果出来告诉沃",
        "审计结果出来告诉窝",
        "审计结果出来告诉蜗",
        "审计结果出来告诉卧",
    ] {
        assert!(
            !merged.iter().any(|c| c.text == spam),
            "Stage-1 Viterbi long-sentence spam `{spam}` must be pruned, got {:?}",
            merged.iter().map(|c| &c.text).collect::<Vec<_>>()
        );
    }

    // 2. Sibling: common fuzzy single char `审` sorts ahead of obscure exact single char `眚` while
    //    common exact chars (`生`, `省`) still lead cleanly.
    let s1_decode = engine.decode_stateless(raw, "", "com.mitchellh.ghostty");
    let pos_sheng = s1_decode.iter().position(|c| c.text == "生");
    let pos_shen = s1_decode.iter().position(|c| c.text == "审");
    let pos_rare = s1_decode.iter().position(|c| c.text == "眚");
    assert!(
        pos_sheng.is_some() && pos_shen.is_some() && pos_rare.is_some(),
        "expected 生/审/眚 in Stage-1 single-char candidates, got {:?}",
        s1_decode.iter().map(|c| &c.text).collect::<Vec<_>>()
    );
    assert!(pos_sheng < pos_shen && pos_shen < pos_rare);

    // 3. Boundary counter-example: genuine whole-phrase 5-char static poem (`床前明月光`) in
    //    Stage-1 is still preserved in overflow even when a neural competitor leads.
    let raw_poem = "chuangqianmingyueguang";
    let merged_poem = engine.merge_route_a_candidates(
        "com.mitchellh.ghostty",
        "",
        raw_poem,
        now,
        &[
            make_stage1_cand("床前明月光", -4.20, MatchKind::Exact, raw_poem.len()),
            make_stage1_cand("床前", -9.00, MatchKind::Exact, 10),
        ],
        vec![make_neural_cand(
            "窗前明月光",
            -14.00,
            0.0,
            true,
            raw_poem.len(),
        )],
    );
    assert!(
        merged_poem.iter().any(|c| c.text == "床前明月光"),
        "whole-phrase static poem `床前明月光` must remain preserved in overflow"
    );
}

#[test]
fn test_personal_habit_initialism_recall_after_single_commit() {
    let mut lex = Lexicon::new();
    lex.insert_pinyin_word("李", "li", -2.2, false);
    lex.insert_pinyin_word("易", "yi", -2.5, false);
    lex.insert_pinyin_word("达", "da", -2.4, false);
    lex.insert_pinyin_word("老一代", "lao yi dai", -4.6, false);
    lex.insert_pinyin_word("为什么", "wei shen me", -2.3, false);
    lex.insert_pinyin_word("王", "wang", -2.1, false);
    lex.insert_pinyin_word("世", "shi", -2.6, false);
    lex.insert_pinyin_word("明", "ming", -2.3, false);

    let now = 1_750_000_000_u64;
    let mut engine = ChimeEngine::new(ChimeConfig::default());
    engine.lexicon = lex;
    let sid = engine.create_session("com.apple.Notes");

    // 1. User types `liyida` and composes OOV name `李易达` once via partial character picks.
    for b in *b"liyida" {
        let _ = engine.process_key(sid, key(b, 0), now);
    }
    let pick = |eng: &mut ChimeEngine, target: &str| {
        let idx = eng.sessions[0]
            .composing
            .all_candidates
            .iter()
            .position(|c| c.text == target)
            .unwrap_or_else(|| {
                panic!(
                    "expected `{target}` in {:?}",
                    eng.sessions[0]
                        .composing
                        .all_candidates
                        .iter()
                        .map(|c| &c.text)
                        .collect::<Vec<_>>()
                )
            });
        eng.commit_candidate_global(0, idx, now, false)
    };
    let _ = pick(&mut engine, "李");
    let _ = pick(&mut engine, "易");
    let committed = pick(&mut engine, "达");
    assert_eq!(committed.committed_text, "李易达");

    // 2. Next time the user presses `lyd`, `李易达` must appear immediately at #1!
    let mut resp = EngineResponse::default();
    for b in *b"lyd" {
        resp = engine.process_key(sid, key(b, 0), now + 10);
    }
    let texts: Vec<&str> = resp.candidates.iter().map(|c| c.text.as_str()).collect();
    assert_eq!(
        texts.first().copied(),
        Some("李易达"),
        "typing `lyd` after 1 commit of `李易达` must promote it to #1, got {texts:?}"
    );

    // 3. Everyday Jianpin (`wsm -> 为什么`) stays #1 while learned `王世明` surfaces on Page 1.
    engine.reset_session(sid);
    engine
        .user_store
        .record_commit("wangshiming", "王世明", "com.apple.Notes", now + 20);
    for b in *b"wsm" {
        resp = engine.process_key(sid, key(b, 0), now + 30);
    }
    let wsm_texts: Vec<&str> = resp.candidates.iter().map(|c| c.text.as_str()).collect();
    assert_eq!(
        wsm_texts.first().copied(),
        Some("为什么"),
        "everyday `为什么` must stay #1 on `wsm`, got {wsm_texts:?}"
    );
    assert!(
        wsm_texts.iter().take(3).any(|&t| t == "王世明"),
        "learned name `王世明` must surface on Page 1 of `wsm`, got {wsm_texts:?}"
    );
}

#[cfg(feature = "neural-mlx")]
#[test]
fn test_route_a_protects_derived_personal_initialism_without_hijacking_everyday_jianpin() {
    use chime_neural::NeuralBeamCandidate;

    let mut lex = Lexicon::new();
    lex.insert_pinyin_word("老一代", "lao yi dai", -5.5, false);
    lex.insert_pinyin_word("为什么", "wei shen me", -2.3, false);

    let now = 1_750_000_000_u64;
    let mut engine = ChimeEngine::new(ChimeConfig::default());
    engine.lexicon = lex;
    engine
        .user_store
        .record_commit("liyida", "李易达", "com.apple.Notes", now);
    engine
        .user_store
        .record_commit("wangshiming", "王世明", "com.apple.Notes", now);

    // 1. `lyd`: Route A omits `李易达` and proposes non-everyday `老一代`; `李易达` stays #1.
    let stage1_lyd = vec![
        Candidate {
            text: "李易达".into(),
            score: -3.9,
            kind: MatchKind::Abbreviation,
            consumed_bytes: 3,
        },
        Candidate {
            text: "老一代".into(),
            score: -6.8,
            kind: MatchKind::Abbreviation,
            consumed_bytes: 3,
        },
    ];
    let ncands_lyd = vec![NeuralBeamCandidate {
        text: "老一代".into(),
        score: -7.2,
        lm_log_prob: -5.8,
        channel_cost: -1.4,
        consumed_bytes: 3,
        is_exact: false,
    }];
    let merged_lyd = engine.merge_route_a_candidates(
        "com.apple.Notes",
        "",
        "lyd",
        now + 60,
        &stage1_lyd,
        ncands_lyd,
    );
    assert_eq!(
        merged_lyd[0].text,
        "李易达",
        "Route A must protect derived `lyd -> 李易达` at #1, got {:?}",
        merged_lyd.iter().map(|c| &c.text).collect::<Vec<_>>()
    );

    // 2. `wsm`: Route A proposes everyday `为什么`; `为什么` stays #1 and `王世明` stays #2.
    let stage1_wsm = vec![
        Candidate {
            text: "为什么".into(),
            score: -3.65,
            kind: MatchKind::Abbreviation,
            consumed_bytes: 3,
        },
        Candidate {
            text: "王世明".into(),
            score: -3.90,
            kind: MatchKind::Abbreviation,
            consumed_bytes: 3,
        },
    ];
    let ncands_wsm = vec![NeuralBeamCandidate {
        text: "为什么".into(),
        score: -4.2,
        lm_log_prob: -2.8,
        channel_cost: -1.4,
        consumed_bytes: 3,
        is_exact: false,
    }];
    let merged_wsm = engine.merge_route_a_candidates(
        "com.apple.Notes",
        "",
        "wsm",
        now + 60,
        &stage1_wsm,
        ncands_wsm,
    );
    let wsm_texts: Vec<&str> = merged_wsm.iter().map(|c| c.text.as_str()).collect();
    assert_eq!(wsm_texts[0], "为什么", "got {wsm_texts:?}");
    assert_eq!(wsm_texts[1], "王世明", "got {wsm_texts:?}");
}
