//! Batch 4A D03 flight-recorder orthogonal E2E suite for `chime-core` keyboard session lifecycle
//! (`clade:VP-56`, `E2E-2307`..`E2E-2434`, 128 tests: 32 Axis I, 32 Axis J, 32 Axis K, 32 Axis L).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::field_reassign_with_default,
    clippy::assert_is_empty,
    clippy::similar_names,
    clippy::too_many_lines
)]

use std::{
    path::Path,
    sync::{Arc, OnceLock},
    thread,
    time::Instant,
};

use chime_core::{
    ChimeConfig, ChimeEngine, EngineResponse, EntityScope, KeyEvent, MAX_ACTIVE_SESSIONS,
    ShiftCommitMode, TuningConfig, evolution::NightlyEvolutionOptions,
};
use chime_decoder::MatchKind;
use chime_lexicon::{CompiledDict, CompiledDictBuilder, Lexicon, UserStore};
use chime_phonetics::{FuzzyConfig, ShuangpinScheme, TouchKeyAlt, TouchKeyHint};

const NOW: u64 = 1_798_315_000;

const APP_GHOSTTY: &str = "com.mitchellh.ghostty";
const APP_TERMINAL: &str = "com.apple.Terminal";
const APP_CHROME: &str = "com.google.Chrome";
const APP_VSCODE: &str = "com.microsoft.VSCode";
const APP_NOTES: &str = "com.apple.Notes";
const APP_AXON: &str = "com.cellis.Axon";

static DENSE_DICT_BYTES: OnceLock<Arc<Vec<u8>>> = OnceLock::new();

fn dense_dict_bytes() -> &'static Arc<Vec<u8>> {
    DENSE_DICT_BYTES.get_or_init(|| {
        let lex = build_dense_lexicon_raw();
        Arc::new(CompiledDictBuilder::from_lexicon(&lex).build_bytes())
    })
}

fn dense_lexicon() -> Lexicon {
    let mut lex = Lexicon::new();
    let dict = CompiledDict::from_bytes(dense_dict_bytes().as_ref().clone()).unwrap();
    lex.mount_compiled_dict(dict);
    // Keep 5-char poetry couplet & its sub-phrases directly mounted for ghost-tab tests.
    lex.insert_pinyin_word("床前", "chuang qian", -2.0, false);
    lex.insert_pinyin_word("明月光", "ming yue guang", -2.0, false);
    lex.insert_pinyin_word("床前明月光", "chuang qian ming yue guang", -1.8, false);
    lex.insert_continuation("床前明月光", "疑是地上霜");
    lex
}

fn build_dense_lexicon_raw() -> Lexicon {
    let mut lex = Lexicon::new();

    let dense_tables: [(&str, &[char]); 7] = [
        (
            "ji",
            &[
                '机', '计', '记', '急', '极', '级', '既', '即', '基', '技', '纪', '几', '及', '集',
                '季', '寄', '际', '济', '继', '寂', '忌', '剂', '积', '击', '激', '肌', '鸡', '绩',
                '迹', '籍', '挤', '脊', '己', '饥', '讥', '缉', '稽', '畸', '箕', '叽', '唧', '跻',
                '齑', '吉', '疾', '嫉', '棘', '辑', '汲', '岌', '笈', '佶', '戟', '麂', '掎', '伎',
                '妓', '祭', '冀', '骥', '暨', '悸', '蓟', '霁', '鲫', '髻',
            ],
        ),
        (
            "jian",
            &[
                '建', '简', '检', '减', '见', '件', '间', '健', '键', '坚', '监', '兼', '肩', '尖',
                '艰', '奸', '煎', '笺', '歼', '缄', '拣', '剪', '碱', '茧', '俭', '柬', '捡', '睑',
                '翦', '蹇', '渐', '鉴', '践', '箭', '剑', '舰', '荐', '贱', '溅', '槛', '涧', '谏',
                '僭', '饯', '毽', '锏', '腱', '踺', '鲣', '鞯', '蒹', '搛', '菅', '缣', '鹣', '囝',
                '裥', '谫',
            ],
        ),
        (
            "yu",
            &[
                '育', '预', '域', '语', '与', '于', '遇', '余', '雨', '鱼', '玉', '欲', '愈', '宇',
                '羽', '予', '喻', '裕', '誉', '御', '狱', '浴', '寓', '郁', '娱', '愚', '逾', '榆',
                '渔', '舆', '虞', '愉', '瑜', '隅', '盂', '渝', '腴', '萸', '窬', '觎', '臾', '妤',
                '纡', '迂', '淤', '瘀', '吁', '妪', '驭', '芋', '熨', '蔚', '昱', '煜', '毓', '谕',
                '鬻', '鹬',
            ],
        ),
        (
            "wo",
            &[
                '我', '握', '窝', '卧', '沃', '蜗', '莴', '喔', '倭', '斡', '肟', '龌', '挝', '涡',
                '呙', '幄', '渥', '硪', '腽', '捰', '偓', '踒', '馧', '婐', '楃', '薶', '涴', '捤',
                '猧', '艧', '擭', '唩', '捾', '楇', '濣', '瞃', '矆', '蘁', '齷',
            ],
        ),
        (
            "shi",
            &[
                '是', '时', '事', '市', '实', '使', '试', '世', '师', '十', '式', '示', '室', '视',
                '势', '适', '识', '史', '始', '士', '失', '施', '湿', '诗', '狮', '尸', '虱', '食',
                '拾', '蚀', '矢', '屎', '驶', '氏', '饰', '释', '誓', '逝', '嗜', '噬', '拭', '侍',
                '柿', '轼', '谥', '弑', '恃', '仕', '峙', '舐', '蓍', '鲺', '炻', '莳', '贳', '铈',
            ],
        ),
        (
            "yi",
            &[
                '一', '以', '已', '意', '易', '义', '亿', '艺', '议', '益', '医', '依', '衣', '伊',
                '仪', '宜', '移', '遗', '疑', '夷', '姨', '胰', '怡', '颐', '乙', '椅', '蚁', '倚',
                '矣', '尾', '抑', '亦', '役', '译', '翼', '疫', '逸', '毅', '诣', '邑', '弈', '溢',
                '绎', '驿', '异', '屹', '刈', '呓', '佚', '佾', '熠', '懿', '肄', '翳', '镒', '镱',
            ],
        ),
        (
            "zhi",
            &[
                '之', '知', '只', '直', '指', '制', '质', '治', '至', '置', '志', '智', '支', '织',
                '枝', '汁', '脂', '肢', '执', '职', '植', '殖', '值', '侄', '止', '纸', '址', '旨',
                '趾', '咫', '致', '秩', '滞', '稚', '掷', '炙', '峙', '痔', '窒', '挚', '帜', '栉',
                '轵', '枳', '芷', '酯', '陟', '骘', '桎', '踯', '帙', '贽', '卮', '栀', '祗', '胝',
            ],
        ),
    ];

    for (syl, chars) in dense_tables {
        for (i, ch) in chars.iter().enumerate() {
            let lp = if i == 0 {
                -1.45
            } else {
                -2.0 - (i as f32) * 0.14
            };
            lex.insert_pinyin_word(ch.to_string(), syl, lp, false);
        }
    }

    for (surf, py, lp) in [
        ("给", "ji", -3.9),
        ("给", "gei", -2.1),
        ("会", "kuai", -3.9),
        ("会", "hui", -1.9),
        ("的", "di", -3.7),
        ("的", "de", -1.4),
        ("说", "shui", -3.9),
        ("说", "shuo", -2.0),
        ("大", "dai", -3.9),
        ("大", "da", -1.9),
        ("奇", "ji", -4.0),
        ("其", "ji", -4.0),
        ("数", "shuo", -4.0),
        ("度", "duo", -4.0),
        ("省", "xing", -4.0),
        ("石", "dan", -4.0),
        ("秘", "bi", -4.0),
        ("吓", "he", -4.0),
        ("埋", "man", -4.0),
        ("脉", "mo", -4.0),
        ("差", "ci", -4.0),
        ("谷", "yu", -4.0),
        ("给予", "ji yu", -3.2),
        ("供给", "gong ji", -3.3),
        ("自给自足", "zi ji zi zu", -2.2),
        ("会计", "kuai ji", -2.9),
        ("的确", "di que", -2.8),
        ("游说", "you shui", -3.3),
        ("大夫", "dai fu", -3.1),
        ("快", "kuai", -2.8),
        ("睡", "shui", -2.4),
        ("带", "dai", -2.7),
        ("用", "yong", -2.3),
        ("把", "ba", -2.4),
        ("吧", "ba", -2.1),
        ("不", "bu", -1.7),
        ("再", "zai", -2.3),
        ("你", "ni", -1.8),
        ("他", "ta", -1.9),
        ("她", "ta", -2.2),
        ("这", "zhe", -1.8),
        ("很", "hen", -2.0),
        ("没", "mei", -2.0),
        ("想", "xiang", -2.3),
        ("发", "fa", -2.4),
        ("做", "zuo", -2.3),
        ("看", "kan", -2.1),
        ("改", "gai", -2.6),
        ("好", "hao", -2.0),
        ("来", "lai", -2.1),
        ("了", "le", -1.6),
        ("先", "xian", -2.3),
        ("中", "zhong", -2.1),
        ("种", "zhong", -2.5),
        ("重", "zhong", -2.6),
        ("终", "zhong", -2.8),
        ("众", "zhong", -2.9),
        ("忠", "zhong", -3.0),
        ("张", "zhang", -3.5),
        ("掌", "zhang", -2.6),
        ("小", "xiao", -3.5),
        ("晓", "xiao", -2.5),
        ("三", "san", -3.5),
        ("伞", "san", -2.5),
        ("四", "si", -3.4),
    ] {
        lex.insert_pinyin_word(surf, py, lp, false);
    }

    for (surf, py, lp, tech) in [
        ("你好", "ni hao", -2.0, false),
        ("急用", "ji yong", -3.5, false),
        ("即用", "ji yong", -4.4, false),
        ("既用", "ji yong", -4.8, false),
        ("我急用", "wo ji yong", -3.3, false),
        ("性能", "xing neng", -2.7, true),
        ("功能", "gong neng", -2.6, true),
        ("方案", "fang an", -2.5, false),
        ("问题", "wen ti", -2.2, false),
        ("文体", "wen ti", -3.4, false),
        ("时间", "shi jian", -2.2, false),
        ("日期", "ri qi", -2.2, false),
        ("星期", "xing qi", -2.2, false),
        ("系统", "xi tong", -2.4, true),
        ("靠谱", "kao pu", -3.1, false),
        ("看看", "kan kan", -2.6, false),
        ("觉得", "jue de", -2.3, false),
        ("需要", "xu yao", -2.2, false),
        ("须要", "xu yao", -3.8, false),
        ("用户", "yong hu", -2.4, true),
        ("这个", "zhe ge", -1.9, false),
        ("稳定", "wen ding", -2.7, true),
        ("确认", "que ren", -2.6, false),
        ("版本", "ban ben", -2.6, true),
        ("测试", "ce shi", -2.4, true),
        ("日志", "ri zhi", -2.7, true),
        ("代码", "dai ma", -2.4, true),
        ("好吧", "hao ba", -2.4, false),
        ("中国", "zhong guo", -2.0, false),
        ("中國", "zhong guo", -2.3, false),
        ("中国人", "zhong guo ren", -2.2, false),
        ("西安", "xi an", -2.7, false),
        ("开心", "kai xin", -2.1, false),
        ("哈哈", "ha ha", -2.2, false),
        ("同意", "tong yi", -2.4, false),
        ("统一", "tong yi", -2.5, false),
        ("上线", "shang xian", -2.5, true),
        ("上限", "shang xian", -2.7, false),
        ("回复", "hui fu", -2.4, false),
        ("恢复", "hui fu", -2.5, false),
        ("消费", "xiao fei", -2.4, false),
        ("小费", "xiao fei", -3.1, false),
        ("清晰", "qing xi", -2.5, false),
        ("清洗", "qing xi", -2.9, false),
        ("掌小伞", "zhang xiao san", -3.0, false),
        ("临执行", "lin zhi xing", -3.0, false),
        ("技术架构", "ji shi jia gou", -2.0, true),
        ("即时加购", "ji shi jia gou", -2.3, false),
        ("计时加工", "ji shi jia gou", -2.6, false),
        ("纪实加工", "ji shi jia gou", -2.9, false),
        ("床前明月光", "chuang qian ming yue guang", -1.8, false),
    ] {
        lex.insert_pinyin_word(surf, py, lp, tech);
    }

    lex.insert_bigram_boost("我", "给", 2.0);
    lex.insert_bigram_boost("把", "性能", 1.8);
    lex.insert_continuation("床前明月光", "疑是地上霜");
    lex.upsert_calibrated_english("macOS", -2.2, true);
    lex.upsert_calibrated_english("GitHub", -2.2, true);
    lex.upsert_calibrated_english("Rust", -2.2, true);
    lex.upsert_calibrated_english("the", -2.0, false);
    lex
}

fn new_engine(cfg: ChimeConfig, store: UserStore) -> ChimeEngine {
    ChimeEngine::with_custom_assets(cfg, dense_lexicon(), store, None, TuningConfig::default())
}

fn new_engine_session(cfg: ChimeConfig, app: &str) -> (ChimeEngine, u64) {
    let mut eng = new_engine(cfg, UserStore::new());
    let sid = eng.create_session(app);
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

const KEY_SPACE: KeyEvent = special_key(49, b' ');
const KEY_RETURN: KeyEvent = special_key(0x24, b'\r');
const KEY_TAB: KeyEvent = special_key(0x30, b'\t');
const KEY_BACKSPACE: KeyEvent = special_key(0x33, 0);
const KEY_ESC: KeyEvent = special_key(0x35, 0x1B);
const KEY_LEFT: KeyEvent = special_key(0x7B, 0);
const KEY_RIGHT: KeyEvent = special_key(0x7C, 0);
const KEY_DOWN: KeyEvent = special_key(0x7D, 0);
const KEY_UP: KeyEvent = special_key(0x7E, 0);
const KEY_PAGE_UP: KeyEvent = special_key(0x74, 0);
const KEY_PAGE_DOWN: KeyEvent = special_key(0x79, 0);

fn type_ascii(eng: &mut ChimeEngine, sid: u64, raw: &str, ts: u64) -> EngineResponse {
    let mut last = EngineResponse::default();
    for b in raw.bytes() {
        let ev = if b.is_ascii_uppercase() {
            shift_char_key(b)
        } else {
            char_key(b)
        };
        last = eng.process_key(sid, ev, ts);
    }
    last
}

// ============================================================================
// Axis I: 8-Dimension Full Lifecycle Closure under Flight-Recorder Patterns
// (E2E-2307 .. E2E-2338, 32 tests)
// ============================================================================

#[test]
fn e2e_2307_flight_15s_delete_and_retype_multi_char_to_single_char_fallback() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_GHOSTTY);
    // User types `wojiyong`, commits #1 (`我急用`), immediately deletes and falls back to 1+2 split
    // within 15s (`wo` -> `我`, `jiyong` -> `急用`).
    let _ = type_ascii(&mut eng, sid, "wojiyong", NOW);
    let c1 = eng.process_key(sid, KEY_SPACE, NOW);
    assert_eq!(c1.committed_text, "我急用");
    // Delete all 3 chars in idle (reverts auto-commit symmetrically on first Backspace!).
    for dt in 1..=3u64 {
        let b = eng.process_key(sid, KEY_BACKSPACE, NOW + dt);
        assert!(!b.handled, "idle Backspace must pass through to host app");
    }
    assert_eq!(
        eng.user_store()
            .candidate_authority("wojiyong", "我急用", NOW + 4)
            .commit_count,
        0
    );
    // Retype as 1+2 split within 15s!
    let _ = type_ascii(&mut eng, sid, "wo", NOW + 8);
    let w = eng.process_key(sid, KEY_SPACE, NOW + 9);
    assert_eq!(w.committed_text, "我");
    let _ = type_ascii(&mut eng, sid, "jiyong", NOW + 11);
    let jy = eng.process_key(sid, KEY_SPACE, NOW + 12);
    assert_eq!(jy.committed_text, "急用");
    // Separate commits must NOT synthesize bogus multi-char entry or leak stale preedit.
    assert!(jy.preedit_text.is_empty());
    assert!(jy.candidates.is_empty());
}

#[test]
fn e2e_2308_flight_partial_commit_1_plus_2_split_wo_then_jiyong() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_GHOSTTY);
    let r = type_ascii(&mut eng, sid, "wojiyong", NOW);
    assert_eq!(r.candidates[0].text, "我急用");
    // User chooses partial single-char `我` first, then commits remaining `急用`!
    let slice = eng.candidates_slice(sid, 0, 20);
    let wo_idx = slice
        .candidates
        .iter()
        .position(|c| c.text == "我")
        .unwrap();
    let step1 = eng.select_candidate_global(sid, wo_idx, NOW + 1);
    assert!(
        step1.committed_text.is_empty(),
        "partial step must stay composing"
    );
    assert!(
        step1.preedit_text.starts_with('我'),
        "preedit={}",
        step1.preedit_text
    );
    assert_eq!(step1.candidates[0].text, "急用");

    let step2 = eng.process_key(sid, KEY_SPACE, NOW + 2);
    assert_eq!(step2.committed_text, "我急用");
    assert!(step2.preedit_text.is_empty());
}

#[test]
fn e2e_2309_flight_apostrophe_commit_wo_ji_yong_and_xi_an() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let r1 = type_ascii(&mut eng, sid, "wo'ji'yong", NOW);
    assert_eq!(r1.preedit_text, "wo'ji'yong");
    assert_eq!(r1.candidates[0].text, "我急用");
    let c1 = eng.process_key(sid, KEY_SPACE, NOW + 1);
    assert_eq!(c1.committed_text, "我急用");

    let r2 = type_ascii(&mut eng, sid, "xi'an", NOW + 5);
    assert_eq!(r2.candidates[0].text, "西安");
    let c2 = eng.process_key(sid, KEY_SPACE, NOW + 6);
    assert_eq!(c2.committed_text, "西安");

    // Subsequent `xian` without apostrophe must still yield `先`!
    let r3 = type_ascii(&mut eng, sid, "xian", NOW + 10);
    assert_eq!(r3.candidates[0].text, "先");
}

#[test]
fn e2e_2310_flight_apostrophe_mid_edit_backspace_and_retype() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let _ = type_ascii(&mut eng, sid, "fang'an", NOW);
    // Backspace `n`, `a`, `'` -> leaves `fang`, then type `an` -> `方案`.
    for i in 1..=3u64 {
        let _ = eng.process_key(sid, KEY_BACKSPACE, NOW + i);
    }
    let r = type_ascii(&mut eng, sid, "an", NOW + 5);
    assert_eq!(r.candidates[0].text, "方案");
    assert_eq!(
        eng.process_key(sid, KEY_SPACE, NOW + 6).committed_text,
        "方案"
    );
}

#[test]
fn e2e_2311_flight_backspace_across_syllable_boundaries_to_empty() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let raw = "baxingneng";
    let r = type_ascii(&mut eng, sid, raw, NOW);
    assert_eq!(r.candidates[0].text, "把性能");
    for i in 0..raw.len() {
        let b = eng.process_key(sid, KEY_BACKSPACE, NOW + 1 + i as u64);
        assert!(b.handled);
        if i + 1 == raw.len() {
            assert!(b.preedit_text.is_empty());
            assert!(b.candidates.is_empty());
            assert_eq!(b.total_candidates, 0);
        } else {
            assert!(!b.preedit_text.is_empty());
        }
    }
    // Next backspace is idle pass-through!
    let idle_bs = eng.process_key(sid, KEY_BACKSPACE, NOW + 30);
    assert!(!idle_bs.handled);
}

#[test]
fn e2e_2312_flight_backspace_erodes_partial_prefix_after_keys_empty() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let _ = type_ascii(&mut eng, sid, "wojiyong", NOW);
    let wo_idx = eng
        .candidates_slice(sid, 0, 20)
        .candidates
        .iter()
        .position(|c| c.text == "我")
        .unwrap();
    let _ = eng.select_candidate_global(sid, wo_idx, NOW + 1);
    // Backspace all 6 bytes of `jiyong`: once remaining keys empty, session returns to clean state.
    let mut last = EngineResponse::default();
    for i in 0..6u64 {
        last = eng.process_key(sid, KEY_BACKSPACE, NOW + 2 + i);
        assert!(last.handled);
    }
    // If partial prefix still remains, one more Backspace clears it cleanly to idle.
    if !last.preedit_text.is_empty() {
        last = eng.process_key(sid, KEY_BACKSPACE, NOW + 10);
        assert!(last.handled);
    }
    assert!(last.preedit_text.is_empty());
    assert!(last.candidates.is_empty());
}

#[test]
fn e2e_2313_flight_escape_interrupt_clears_composing_and_partial_without_commit() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let _ = type_ascii(&mut eng, sid, "wojiyong", NOW);
    let wo_idx = eng
        .candidates_slice(sid, 0, 20)
        .candidates
        .iter()
        .position(|c| c.text == "我")
        .unwrap();
    let _ = eng.select_candidate_global(sid, wo_idx, NOW + 1);
    let esc = eng.process_key(sid, KEY_ESC, NOW + 2);
    assert!(esc.handled);
    assert!(esc.committed_text.is_empty());
    assert!(esc.preedit_text.is_empty());
    assert!(esc.candidates.is_empty());
    assert!(!esc.grid_expanded);
}

#[test]
fn e2e_2314_flight_return_commits_raw_ascii_during_composing() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_GHOSTTY);
    let _ = type_ascii(&mut eng, sid, "wojiyong", NOW);
    let ret = eng.process_key(sid, KEY_RETURN, NOW + 1);
    assert!(ret.handled);
    assert_eq!(ret.committed_text, "wojiyong");
    assert!(ret.preedit_text.is_empty());
}

#[test]
fn e2e_2315_flight_tab_accepts_couplet_ghost_and_escape_dismisses_ghost() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let _ = type_ascii(&mut eng, sid, "chuangqianmingyueguang", NOW);
    let c = eng.process_key(sid, KEY_SPACE, NOW + 1);
    assert_eq!(c.committed_text, "床前明月光");
    assert_eq!(c.ghost_text, "疑是地上霜");

    // Tab accepts ghost!
    let t = eng.process_key(sid, KEY_TAB, NOW + 2);
    assert!(t.handled);
    assert_eq!(t.committed_text, "疑是地上霜");

    // Re-trigger ghost and dismiss via Escape.
    let _ = type_ascii(&mut eng, sid, "chuangqianmingyueguang", NOW + 10);
    let c2 = eng.process_key(sid, KEY_SPACE, NOW + 11);
    assert_eq!(c2.ghost_text, "疑是地上霜");
    let esc = eng.process_key(sid, KEY_ESC, NOW + 12);
    assert!(esc.handled);
    assert!(esc.ghost_text.is_empty());
    assert!(esc.committed_text.is_empty());
}

#[test]
fn e2e_2316_flight_arrow_navigation_and_page_turning_in_1x5_bar() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let r = type_ascii(&mut eng, sid, "ji", NOW);
    assert_eq!(r.highlighted_index, 0);
    assert!(r.total_pages >= 10);

    let r1 = eng.process_key(sid, KEY_RIGHT, NOW + 1);
    assert_eq!(r1.highlighted_index, 1);
    let r0 = eng.process_key(sid, KEY_LEFT, NOW + 2);
    assert_eq!(r0.highlighted_index, 0);

    // Page down (`=`) auto-expands the 5×5 grid and advances page cleanly!
    let p1 = eng.process_key(sid, char_key(b'='), NOW + 3);
    assert!(p1.grid_expanded, "`=` page-down auto-expands 5x5 grid");
    assert_eq!(p1.candidates.len(), 25);
    let p2 = eng.process_key(sid, char_key(b'='), NOW + 4);
    assert!(p2.page_index >= 1);
    let p0 = eng.process_key(sid, char_key(b'-'), NOW + 5);
    assert_eq!(p0.page_index, p2.page_index - 1);
}

#[test]
fn e2e_2317_flight_down_arrow_toggles_5x5_grid_and_up_arrow_navigates() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let r = type_ascii(&mut eng, sid, "ji", NOW);
    assert!(!r.grid_expanded);

    let g = eng.process_key(sid, KEY_DOWN, NOW + 1);
    assert!(g.grid_expanded);
    assert_eq!(
        g.candidates.len(),
        25,
        "5x5 expanded grid must show 25 candidates"
    );
    let _ = eng.process_key(sid, KEY_UP, NOW + 2);
    let _ = eng.process_key(sid, KEY_PAGE_DOWN, NOW + 3);
    let _ = eng.process_key(sid, KEY_PAGE_UP, NOW + 4);
    let esc = eng.process_key(sid, KEY_ESC, NOW + 5);
    assert!(!esc.grid_expanded);
}

#[test]
fn e2e_2318_flight_cmd_ctrl_and_secure_input_interrupt_resets_composing() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let _ = type_ascii(&mut eng, sid, "wojiyong", NOW);
    let cmd_c = KeyEvent {
        ascii_char: b'c',
        key_code: 8,
        shift: false,
        has_command_or_ctrl: true,
        secure_input: false,
    };
    let r = eng.process_key(sid, cmd_c, NOW + 1);
    assert!(!r.handled);
    assert_eq!(eng.candidates_slice(sid, 0, 10).total_candidates, 0);

    let _ = type_ascii(&mut eng, sid, "baxingneng", NOW + 2);
    let sec = KeyEvent {
        ascii_char: b'a',
        key_code: 0,
        shift: false,
        has_command_or_ctrl: false,
        secure_input: true,
    };
    let r2 = eng.process_key(sid, sec, NOW + 3);
    assert!(!r2.handled);
    assert_eq!(eng.candidates_slice(sid, 0, 10).total_candidates, 0);
}

#[test]
fn e2e_2319_flight_emoji_exit_clears_left_context_and_records_zero_habits() {
    let mut cfg = ChimeConfig::default();
    cfg.emoji_suggestions = true;
    cfg.pangu_spacing = true;
    let (mut eng, sid) = new_engine_session(cfg, APP_NOTES);

    let _ = type_ascii(&mut eng, sid, "kaixin", NOW);
    let slice = eng.candidates_slice(sid, 0, 30);
    let em_idx = slice
        .candidates
        .iter()
        .position(|c| c.kind == MatchKind::Emoji)
        .expect("emoji candidate expected for `kaixin`");
    let committed = eng.select_candidate_global(sid, em_idx, NOW + 1);
    assert!(!committed.committed_text.is_empty());
    // Must not pollute habits or trigger stale Pangu space before trailing digit!
    assert_eq!(eng.user_store().habit_count(), 0);
    let d = eng.process_key(sid, char_key(b'5'), NOW + 2);
    assert!(!d.committed_text.starts_with(' '));
}

#[test]
fn e2e_2320_flight_punctuation_exit_commits_top1_plus_fullwidth_mark() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let _ = type_ascii(&mut eng, sid, "meiwenti", NOW);
    let c = eng.process_key(sid, char_key(b'!'), NOW + 1);
    assert!(c.handled);
    assert_eq!(c.committed_text, "没问题！");
    assert!(c.preedit_text.is_empty());
}

#[test]
fn e2e_2321_flight_inline_english_mode_toggle_and_shift_commit_keep_chinese() {
    let mut cfg = ChimeConfig::default();
    cfg.shift_commit_mode = ShiftCommitMode::CommitKeepChinese;
    let (mut eng, sid) = new_engine_session(cfg, APP_NOTES);
    let _ = type_ascii(&mut eng, sid, "wojiyong", NOW);
    let toggled = eng.toggle_inline_english(sid);
    assert_eq!(toggled.committed_text, "wojiyong");
    assert!(
        !toggled.inline_english_mode,
        "CommitKeepChinese must stay in Chinese mode after committing active preedit"
    );

    // Toggling while idle switches to inline English mode.
    let en_on = eng.toggle_inline_english(sid);
    assert!(en_on.inline_english_mode);
    let pass = eng.process_key(sid, char_key(b'a'), NOW + 1);
    assert!(!pass.handled, "inline English passes letters through");
    let en_off = eng.toggle_inline_english(sid);
    assert!(!en_off.inline_english_mode);
}

#[test]
fn e2e_2322_flight_number_key_quick_select_1_through_5() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let r = type_ascii(&mut eng, sid, "ji", NOW);
    let target2 = r.candidates[1].text.clone();
    let pick2 = eng.process_key(sid, char_key(b'2'), NOW + 1);
    assert_eq!(pick2.committed_text, target2);

    let r2 = type_ascii(&mut eng, sid, "ji", NOW + 2);
    let target5 = r2.candidates[4].text.clone();
    let pick5 = eng.process_key(sid, char_key(b'5'), NOW + 3);
    assert_eq!(pick5.committed_text, target5);
}

#[test]
fn e2e_2323_flight_semicolon_apostrophe_quick_select_2_and_3() {
    let mut cfg = ChimeConfig::default();
    cfg.semicolon_apostrophe_select = true;
    let (mut eng, sid) = new_engine_session(cfg, APP_NOTES);
    let r = type_ascii(&mut eng, sid, "tongyi", NOW);
    assert_eq!(r.candidates[0].text, "同意");
    let second = r.candidates[1].text.clone();
    let pick = eng.process_key(sid, char_key(b';'), NOW + 1);
    assert_eq!(pick.committed_text, second);
}

#[test]
fn e2e_2324_flight_punctuation_toggle_switches_chinese_vs_ascii_marks() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let c1 = eng.process_key(sid, char_key(b','), NOW);
    assert_eq!(c1.committed_text, "，");
    let t = eng.toggle_punctuation(sid);
    assert!(!t.chinese_punctuation);
    let c2 = eng.process_key(sid, char_key(b','), NOW + 1);
    assert!(!c2.handled);
    let t2 = eng.toggle_punctuation(sid);
    assert!(t2.chinese_punctuation);
}

#[test]
fn e2e_2325_flight_shuangpin_xiaohe_full_session_commit_and_undo() {
    let mut cfg = ChimeConfig::default();
    cfg.scheme = ShuangpinScheme::Xiaohe;
    let (mut eng, sid) = new_engine_session(cfg, APP_NOTES);
    let r = type_ascii(&mut eng, sid, "xkng", NOW);
    assert_eq!(r.candidates[0].text, "性能");
    let c = eng.process_key(sid, KEY_SPACE, NOW + 1);
    assert_eq!(c.committed_text, "性能");
    assert_eq!(
        eng.user_store()
            .candidate_authority("xkng", "性能", NOW + 2)
            .commit_count,
        1
    );
    let _ = eng.process_key(sid, KEY_BACKSPACE, NOW + 3);
    assert_eq!(
        eng.user_store()
            .candidate_authority("xkng", "性能", NOW + 4)
            .commit_count,
        0
    );
}

#[test]
fn e2e_2326_flight_shuangpin_microsoft_semicolon_ing_does_not_quick_select() {
    let mut cfg = ChimeConfig::default();
    cfg.scheme = ShuangpinScheme::Microsoft;
    cfg.semicolon_apostrophe_select = true;
    let (mut eng, sid) = new_engine_session(cfg, APP_NOTES);
    let r = type_ascii(&mut eng, sid, "x;ng", NOW);
    assert!(r.committed_text.is_empty());
    assert_eq!(r.candidates[0].text, "性能");
}

#[test]
fn e2e_2327_flight_object_reuse_reset_session_clears_all_substates() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let _ = type_ascii(&mut eng, sid, "wojiyong", NOW);
    let _ = eng.toggle_grid_expanded(sid);
    eng.reset_session(sid);
    assert_eq!(eng.candidates_slice(sid, 0, 10).total_candidates, 0);
    // Reuse same session immediately for fresh query.
    let r = type_ascii(&mut eng, sid, "baxingneng", NOW + 1);
    assert!(!r.grid_expanded);
    assert_eq!(r.candidates[0].text, "把性能");
}

#[test]
fn e2e_2328_flight_commit_composition_if_active_preserves_ghost_when_idle() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let _ = type_ascii(&mut eng, sid, "chuangqianmingyueguang", NOW);
    let c = eng.process_key(sid, KEY_SPACE, NOW + 1);
    assert_eq!(c.ghost_text, "疑是地上霜");
    // Host fires commitComposition while idle -> ghost MUST survive!
    let snap = eng.commit_composition_if_active(sid);
    assert_eq!(snap.ghost_text, "疑是地上霜");
    // When composing -> clears preedit cleanly.
    let _ = type_ascii(&mut eng, sid, "wojiyong", NOW + 2);
    let snap2 = eng.commit_composition_if_active(sid);
    assert!(snap2.preedit_text.is_empty());
}

#[test]
fn e2e_2329_flight_destroy_and_recreate_session_never_leaks_composing_state() {
    let (mut eng, sid1) = new_engine_session(ChimeConfig::default(), APP_GHOSTTY);
    let _ = type_ascii(&mut eng, sid1, "wojiyong", NOW);
    eng.destroy_session(sid1);
    assert!(!eng.process_key(sid1, KEY_SPACE, NOW + 1).handled);
    let sid2 = eng.create_session(APP_NOTES);
    assert_ne!(sid1, sid2);
    assert_eq!(eng.candidates_slice(sid2, 0, 10).total_candidates, 0);
}

#[test]
fn e2e_2330_flight_entity_scope_isolation_across_sessions_and_apps() {
    let mut eng = new_engine(ChimeConfig::default(), UserStore::new());
    let s_ghostty = eng.create_session(APP_GHOSTTY);
    let s_notes = eng.create_session(APP_NOTES);
    eng.ingest_live_context_text_for_app("TensorKernelPass", APP_GHOSTTY);
    let p_g = eng.voice_bias_prompt(s_ghostty, NOW);
    let p_n = eng.voice_bias_prompt(s_notes, NOW);
    let line1 = |p: &str| -> String {
        p.lines()
            .find(|l| !l.starts_with("memory:") && !l.starts_with("history:"))
            .unwrap_or("")
            .to_string()
    };
    assert!(line1(&p_g).contains("TensorKernelPass"));
    assert!(!line1(&p_n).contains("TensorKernelPass"));
    assert_eq!(
        EntityScope::from_bundle_id(APP_GHOSTTY),
        EntityScope::App(APP_GHOSTTY.into())
    );
    assert_eq!(EntityScope::from_bundle_id(""), EntityScope::Global);
}

#[test]
fn e2e_2331_flight_sync_surrounding_context_updates_and_clears_left_context() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    eng.sync_surrounding_context(sid, "我姐姐说");
    let r = type_ascii(&mut eng, sid, "taxuyao", NOW);
    assert_eq!(r.candidates[0].text, "她需要");
    let _ = eng.process_key(sid, KEY_ESC, NOW + 1);
    // Empty surrounding clears stale feminine antecedent!
    eng.sync_surrounding_context(sid, "");
    let r2 = type_ascii(&mut eng, sid, "taxuyao", NOW + 2);
    assert_eq!(r2.candidates[0].text, "他需要");
}

#[test]
fn e2e_2332_flight_bound_polyphone_session_commit_wojiyong_stays_clean() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_GHOSTTY);
    let r = type_ascii(&mut eng, sid, "wojiyong", NOW);
    assert_eq!(r.candidates[0].text, "我急用");
    assert!(!r.candidates.iter().any(|c| c.text == "我给用"));
    let c = eng.process_key(sid, KEY_SPACE, NOW + 1);
    assert_eq!(c.committed_text, "我急用");
}

#[test]
fn e2e_2333_flight_sentence_initial_particle_baxingneng_session_commit() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_GHOSTTY);
    let r = type_ascii(&mut eng, sid, "baxingneng", NOW);
    assert_eq!(r.candidates[0].text, "把性能");
    let c = eng.process_key(sid, KEY_SPACE, NOW + 1);
    assert_eq!(c.committed_text, "把性能");
}

#[test]
fn e2e_2334_flight_pangu_spacing_on_digit_after_cjk_and_toggle_off() {
    let mut cfg = ChimeConfig::default();
    cfg.pangu_spacing = true;
    let (mut eng, sid) = new_engine_session(cfg, APP_NOTES);
    let _ = type_ascii(&mut eng, sid, "wojiyong", NOW);
    let _ = eng.process_key(sid, KEY_SPACE, NOW + 1);
    let d1 = eng.process_key(sid, char_key(b'3'), NOW + 2);
    assert!(d1.handled);
    assert_eq!(d1.committed_text, " 3");

    let _ = eng.toggle_pangu_spacing(sid);
    let _ = type_ascii(&mut eng, sid, "wojiyong", NOW + 5);
    let _ = eng.process_key(sid, KEY_SPACE, NOW + 6);
    let d2 = eng.process_key(sid, char_key(b'4'), NOW + 7);
    assert!(!d2.committed_text.starts_with(' '));
}

#[test]
fn e2e_2335_flight_datetime_shortcut_commit_is_ephemeral_not_in_habits() {
    let mut cfg = ChimeConfig::default();
    cfg.date_time_shortcuts = true;
    let (mut eng, sid) = new_engine_session(cfg, APP_NOTES);
    let r = type_ascii(&mut eng, sid, "riqi", NOW);
    assert_eq!(r.candidates[0].text, "日期");
    assert!(r.candidates.len() >= 2);
    // Commit slot #2 (ephemeral date string): must NOT be recorded as a user habit!
    let c = eng.select_candidate(sid, 1, NOW + 1);
    assert!(!c.committed_text.is_empty());
    assert_eq!(eng.user_store().habit_count(), 0);
}

#[test]
fn e2e_2336_flight_touch_hint_key_event_recovers_near_miss_in_session() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let _ = eng.process_key_with_touch_hint(sid, char_key(b'n'), TouchKeyHint::default(), NOW);
    let hint_i = TouchKeyHint {
        neighbors: std::iter::once(TouchKeyAlt {
            key: b'i',
            cost: 0.15,
        })
        .collect(),
    };
    let r = eng.process_key_with_touch_hint(sid, char_key(b'o'), hint_i, NOW + 1);
    assert!(r.candidates.iter().any(|c| c.text == "你"));
}

#[test]
fn e2e_2337_flight_idle_arrow_keys_clear_stale_left_context_before_digit() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let _ = type_ascii(&mut eng, sid, "wojiyong", NOW);
    let _ = eng.process_key(sid, KEY_SPACE, NOW + 1);
    // Idle Left arrow signals unknown cursor jump -> clears left_context so digit has no space!
    let _ = eng.process_key(sid, KEY_LEFT, NOW + 2);
    let d = eng.process_key(sid, char_key(b'9'), NOW + 3);
    assert!(!d.committed_text.starts_with(' '));
}

#[test]
fn e2e_2338_flight_voice_commit_feeds_subsequent_keyboard_feminine_context() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    eng.record_voice_commit(sid, "我姐姐说", NOW);
    let r = type_ascii(&mut eng, sid, "taxuyao", NOW + 1);
    assert_eq!(
        r.candidates[0].text, "她需要",
        "voice commit must update session left_context for subsequent keyboard turn"
    );
}

// ============================================================================
// Axis J: Session <-> UserStore <-> Decoder <-> NegativeFeedback <-> Undo Seams
// (E2E-2339 .. E2E-2370, 32 tests)
// ============================================================================

#[test]
fn e2e_2339_seam_idle_backspace_undo_zero_ghost_shards_ram_and_sqlite() {
    let tmp = tempfile::tempdir().unwrap();
    let db = tmp.path().join("undo_seam.db");
    {
        let store = UserStore::open_sqlite(&db).unwrap();
        let mut eng = new_engine(ChimeConfig::default(), store);
        let sid = eng.create_session(APP_GHOSTTY);
        let _ = type_ascii(&mut eng, sid, "baxingneng", NOW);
        assert_eq!(
            eng.process_key(sid, KEY_SPACE, NOW + 1).committed_text,
            "把性能"
        );
        assert_eq!(
            eng.user_store()
                .candidate_authority("baxingneng", "把性能", NOW + 2)
                .commit_count,
            1
        );
        assert_eq!(
            eng.user_store().app_affinity_count(APP_GHOSTTY, "把性能"),
            1
        );

        // Idle Backspace reverts both RAM and SQLite symmetrically!
        let _ = eng.process_key(sid, KEY_BACKSPACE, NOW + 3);
        assert_eq!(
            eng.user_store()
                .candidate_authority("baxingneng", "把性能", NOW + 4)
                .commit_count,
            0
        );
        assert_eq!(
            eng.user_store().app_affinity_count(APP_GHOSTTY, "把性能"),
            0
        );
    }
    let reopened = UserStore::open_sqlite(&db).unwrap();
    assert_eq!(
        reopened
            .candidate_authority("baxingneng", "把性能", NOW + 5)
            .commit_count,
        0
    );
    assert_eq!(reopened.app_affinity_count(APP_GHOSTTY, "把性能"), 0);
}

#[test]
fn e2e_2340_seam_manual_slot2_pick_records_negative_feedback_against_slot1() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let r = type_ascii(&mut eng, sid, "tongyi", NOW);
    assert_eq!(r.candidates[0].text, "同意");
    let pos_uni = eng
        .candidates_slice(sid, 0, 10)
        .candidates
        .iter()
        .position(|c| c.text == "统一")
        .unwrap();
    let c = eng.select_candidate_global(sid, pos_uni, NOW + 1);
    assert_eq!(c.committed_text, "统一");
    assert_eq!(
        eng.user_store()
            .candidate_authority("tongyi", "统一", NOW + 2)
            .neg_pref_count,
        1
    );
}

#[test]
fn e2e_2341_seam_partial_selection_captures_initial_rejected_top1_for_oov() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let r = type_ascii(&mut eng, sid, "zhangxiaosan", NOW);
    assert_eq!(r.candidates[0].text, "掌小伞");
    for target in ["张", "小", "三"] {
        let pos = eng
            .candidates_slice(sid, 0, 20)
            .candidates
            .iter()
            .position(|c| c.text == target)
            .unwrap();
        let _ = eng.select_candidate_global(sid, pos, NOW + 1);
    }
    let auth = eng
        .user_store()
        .candidate_authority("zhangxiaosan", "张小三", NOW + 2);
    assert_eq!(auth.commit_count, 1);
    assert!(auth.neg_pref_count >= 1);
}

#[test]
fn e2e_2342_seam_backspace_mid_partial_invalidates_initial_rejected_top1() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let _ = type_ascii(&mut eng, sid, "zhangxiaosan", NOW);
    let pos_z = eng
        .candidates_slice(sid, 0, 20)
        .candidates
        .iter()
        .position(|c| c.text == "张")
        .unwrap();
    let _ = eng.select_candidate_global(sid, pos_z, NOW + 1);
    for _ in 0..3 {
        let _ = eng.process_key(sid, KEY_BACKSPACE, NOW + 2);
    }
    let _ = type_ascii(&mut eng, sid, "si", NOW + 3);
    for target in ["小", "四"] {
        let pos = eng
            .candidates_slice(sid, 0, 20)
            .candidates
            .iter()
            .position(|c| c.text == target)
            .unwrap();
        let _ = eng.select_candidate_global(sid, pos, NOW + 4);
    }
    assert_eq!(
        eng.user_store()
            .candidate_authority("zhangxiaosi", "张小四", NOW + 5)
            .neg_pref_count,
        0,
        "editing keys mid-partial must invalidate stale initial_rejected_top1"
    );
}

#[test]
fn e2e_2343_seam_appending_key_mid_partial_invalidates_initial_rejected_top1() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let _ = type_ascii(&mut eng, sid, "zhangxiao", NOW);
    let pos_z = eng
        .candidates_slice(sid, 0, 20)
        .candidates
        .iter()
        .position(|c| c.text == "张")
        .unwrap();
    let _ = eng.select_candidate_global(sid, pos_z, NOW + 1);
    let _ = type_ascii(&mut eng, sid, "san", NOW + 2);
    for target in ["小", "三"] {
        let pos = eng
            .candidates_slice(sid, 0, 20)
            .candidates
            .iter()
            .position(|c| c.text == target)
            .unwrap();
        let _ = eng.select_candidate_global(sid, pos, NOW + 3);
    }
    assert_eq!(
        eng.user_store()
            .candidate_authority("zhangxiaosan", "张小三", NOW + 4)
            .neg_pref_count,
        0
    );
}

#[test]
fn e2e_2344_seam_demote_candidate_global_purges_learned_override() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let _ = type_ascii(&mut eng, sid, "tongyi", NOW);
    let p = eng
        .candidates_slice(sid, 0, 10)
        .candidates
        .iter()
        .position(|c| c.text == "统一")
        .unwrap();
    let _ = eng.select_candidate_global(sid, p, NOW + 1);

    // Retype `tongyi` and demote #1 (`统一`): single demote must purge both `user_habits` AND
    // `app_affinity` symmetrically and immediately restore `同意` at #1.
    let r = type_ascii(&mut eng, sid, "tongyi", NOW + 2);
    assert_eq!(r.candidates[0].text, "统一");
    let dem = eng.demote_candidate_global(sid, 0, NOW + 3);
    assert_eq!(
        eng.user_store()
            .candidate_authority("tongyi", "统一", NOW + 3)
            .commit_count,
        0,
        "1st demote must purge `user_habits` commit_count"
    );
    assert_eq!(
        eng.user_store().app_affinity_count(APP_NOTES, "统一"),
        0,
        "1st demote must symmetrically purge `app_affinity` ghost score"
    );
    assert_eq!(dem.candidates[0].text, "同意");
}

#[test]
fn e2e_2345_seam_edit_preedit_raw_recomputes_and_bumps_generation() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let r1 = type_ascii(&mut eng, sid, "wojiyong", NOW);
    assert_eq!(r1.candidates[0].text, "我急用");
    let r2 = eng.edit_preedit_raw(sid, "baxingneng", NOW + 1);
    assert!(r2.generation_id > r1.generation_id);
    assert_eq!(r2.candidates[0].text, "把性能");
}

#[test]
fn e2e_2346_seam_candidates_slice_matches_paginated_bar_1_to_1() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let p0 = type_ascii(&mut eng, sid, "ji", NOW);
    let s0 = eng.candidates_slice(sid, 0, p0.candidates.len());
    assert_eq!(p0.candidates, s0.candidates);
    assert_eq!(p0.candidate_tones, s0.candidate_tones);
    assert_eq!(p0.total_candidates, s0.total_candidates);

    // Pressing `=` auto-expands the 5×5 grid (page size = 25); slice offset = page_index * 25.
    let p1 = eng.process_key(sid, char_key(b'='), NOW + 1);
    let eff_page = if p1.grid_expanded {
        25
    } else {
        p0.candidates.len()
    };
    let s1 = eng.candidates_slice(sid, p1.page_index * eff_page, p1.candidates.len());
    assert_eq!(p1.candidates, s1.candidates);
}

#[test]
fn e2e_2347_seam_select_candidate_page_relative_vs_global_index_parity() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let p0 = type_ascii(&mut eng, sid, "ji", NOW);
    // Expand to 5×5 grid and turn to page 1 (offset 25), then compare page-relative slot 2 vs
    // global 27.
    let _ = eng.toggle_grid_expanded(sid);
    let p1 = eng.process_key(sid, char_key(b'='), NOW + 1);
    let eff_page = if p1.grid_expanded {
        25
    } else {
        p0.candidates.len()
    };
    let expected_global = p1.page_index * eff_page + 2;
    let expected = p1.candidates[2].text.clone();
    let c_rel = eng.select_candidate(sid, 2, NOW + 2);
    assert_eq!(c_rel.committed_text, expected);

    // Repeat with global index `expected_global` (reset habits first so ranking stays identical).
    eng.clear_user_habits();
    let _ = type_ascii(&mut eng, sid, "ji", NOW + 5);
    let c_glob = eng.select_candidate_global(sid, expected_global, NOW + 6);
    assert_eq!(c_glob.committed_text, expected);
}

#[test]
fn e2e_2348_seam_valid_next_pinyin_keys_zero_when_idle_nonzero_when_composing() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    assert_eq!(eng.valid_next_pinyin_keys(sid), 0);
    let _ = type_ascii(&mut eng, sid, "zhon", NOW);
    let mask = eng.valid_next_pinyin_keys(sid);
    assert_ne!(mask & (1u32 << (b'g' - b'a')), 0);
    let _ = eng.process_key(sid, KEY_ESC, NOW + 1);
    assert_eq!(eng.valid_next_pinyin_keys(sid), 0);
}

#[test]
fn e2e_2349_seam_decode_stateless_matches_fresh_session_top1() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    for raw in [
        "wojiyong",
        "baxingneng",
        "zhongguo",
        "kuaiji",
        "jishijiagou",
    ] {
        let stateless = eng.decode_stateless(raw, "", APP_NOTES);
        let sess_r = type_ascii(&mut eng, sid, raw, NOW);
        assert_eq!(stateless[0].text, sess_r.candidates[0].text);
        let _ = eng.process_key(sid, KEY_ESC, NOW + 1);
    }
}

#[test]
fn e2e_2350_seam_generation_id_strictly_monotonic_across_edits() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let mut last_gen = 0u64;
    for ch in b"wojiyong" {
        let r = eng.process_key(sid, char_key(*ch), NOW);
        assert!(r.generation_id > last_gen);
        last_gen = r.generation_id;
    }
    let bs = eng.process_key(sid, KEY_BACKSPACE, NOW + 1);
    assert!(bs.generation_id > last_gen);
}

#[test]
fn e2e_2351_seam_commit_then_idle_return_clears_last_auto_commit_guard() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let _ = type_ascii(&mut eng, sid, "wojiyong", NOW);
    let _ = eng.process_key(sid, KEY_SPACE, NOW + 1);
    // Idle Return seals the commit so a later Backspace does NOT revert an earlier line's habit!
    let _ = eng.process_key(sid, KEY_RETURN, NOW + 2);
    let _ = eng.process_key(sid, KEY_BACKSPACE, NOW + 3);
    assert_eq!(
        eng.user_store()
            .candidate_authority("wojiyong", "我急用", NOW + 4)
            .commit_count,
        1
    );
}

#[test]
fn e2e_2352_seam_commit_then_backspace_then_retype_homophone_records_override() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    // Auto-commit #1 `同意`, delete it, retype `tongyi` and choose `统一`.
    let _ = type_ascii(&mut eng, sid, "tongyi", NOW);
    assert_eq!(
        eng.process_key(sid, KEY_SPACE, NOW + 1).committed_text,
        "同意"
    );
    let _ = eng.process_key(sid, KEY_BACKSPACE, NOW + 2);
    let _ = eng.process_key(sid, KEY_BACKSPACE, NOW + 3);
    let _ = type_ascii(&mut eng, sid, "tongyi", NOW + 4);
    let pos_uni = eng
        .candidates_slice(sid, 0, 10)
        .candidates
        .iter()
        .position(|c| c.text == "统一")
        .unwrap();
    assert_eq!(
        eng.select_candidate_global(sid, pos_uni, NOW + 5)
            .committed_text,
        "统一"
    );
    assert_eq!(
        eng.user_store()
            .candidate_authority("tongyi", "同意", NOW + 6)
            .commit_count,
        0
    );
    assert_eq!(
        eng.user_store()
            .candidate_authority("tongyi", "统一", NOW + 6)
            .commit_count,
        1
    );
}

#[test]
fn e2e_2353_seam_candidates_slice_out_of_bounds_returns_empty_safely() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let r = type_ascii(&mut eng, sid, "ji", NOW);
    let oob = eng.candidates_slice(sid, r.total_candidates + 100, 10);
    assert!(oob.candidates.is_empty());
    assert_eq!(oob.offset, r.total_candidates);
    let zero = eng.candidates_slice(sid, 0, 0);
    assert!(zero.candidates.is_empty());
}

#[test]
fn e2e_2354_seam_candidate_tones_aligned_1_to_1_with_candidates_on_every_page() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let p0 = type_ascii(&mut eng, sid, "ji", NOW);
    assert_eq!(p0.candidates.len(), p0.candidate_tones.len());
    let g = eng.toggle_grid_expanded(sid);
    assert_eq!(g.candidates.len(), g.candidate_tones.len());
    assert!(g.candidate_tones.iter().all(|&m| m <= 0x0F));
}

#[test]
fn e2e_2355_seam_update_config_scheme_switch_live_effect() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let mut cfg = eng.config().clone();
    cfg.scheme = ShuangpinScheme::Xiaohe;
    eng.update_config(cfg).unwrap();
    let r = type_ascii(&mut eng, sid, "xkng", NOW);
    assert_eq!(r.candidates[0].text, "性能");
}

#[test]
fn e2e_2356_seam_update_config_fuzzy_live_effect() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let mut cfg = eng.config().clone();
    cfg.fuzzy = FuzzyConfig {
        in_ing: true,
        en_eng: true,
        fuzzy_penalty: 0.35,
        ..FuzzyConfig::default()
    };
    eng.update_config(cfg).unwrap();
    let r = type_ascii(&mut eng, sid, "xinnen", NOW);
    assert!(r.candidates.iter().any(|c| c.text == "性能"));
}

#[test]
fn e2e_2357_seam_clear_user_habits_wipes_learned_preferences_immediately() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let _ = type_ascii(&mut eng, sid, "tongyi", NOW);
    let pos = eng
        .candidates_slice(sid, 0, 10)
        .candidates
        .iter()
        .position(|c| c.text == "统一")
        .unwrap();
    let _ = eng.select_candidate_global(sid, pos, NOW + 1);
    assert!(eng.user_store().habit_count() >= 1);
    eng.clear_user_habits();
    assert_eq!(eng.user_store().habit_count(), 0);
    let r = type_ascii(&mut eng, sid, "tongyi", NOW + 5);
    assert_eq!(r.candidates[0].text, "同意");
}

#[test]
fn e2e_2358_seam_handle_memory_warning_preserves_active_composing_state() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let r1 = type_ascii(&mut eng, sid, "wojiyong", NOW);
    eng.handle_memory_warning();
    // Active composing buffer must survive memory warning untouched!
    let slice = eng.candidates_slice(sid, 0, 5);
    assert_eq!(slice.candidates[0].text, r1.candidates[0].text);
    assert_eq!(
        eng.process_key(sid, KEY_SPACE, NOW + 1).committed_text,
        "我急用"
    );
}

#[test]
fn e2e_2359_seam_status_reports_accurate_word_and_habit_counts() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let s0 = eng.status();
    assert!(s0.word_entries >= 350);
    assert_eq!(s0.learned_habits, 0);
    let _ = type_ascii(&mut eng, sid, "wojiyong", NOW);
    let _ = eng.process_key(sid, KEY_SPACE, NOW + 1);
    assert!(eng.status().learned_habits >= 1);
}

#[test]
fn e2e_2360_seam_tab_completion_separated_out_of_numbered_candidate_bar() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let r = type_ascii(&mut eng, sid, "ji", NOW);
    let all = eng.candidates_slice(sid, 0, r.total_candidates);
    assert!(
        all.candidates
            .iter()
            .all(|c| c.kind != MatchKind::Completion),
        "MatchKind::Completion must stay out of numbered candidate bar"
    );
}

#[test]
fn e2e_2361_seam_grid_expanded_resets_automatically_after_commit() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let _ = type_ascii(&mut eng, sid, "ji", NOW);
    let g = eng.toggle_grid_expanded(sid);
    assert!(g.grid_expanded);
    let c = eng.select_candidate(sid, 0, NOW + 1);
    assert!(!c.grid_expanded);
    let next = type_ascii(&mut eng, sid, "ji", NOW + 2);
    assert!(!next.grid_expanded);
}

#[test]
fn e2e_2362_seam_space_on_highlighted_non_zero_candidate_commits_highlighted() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let r0 = type_ascii(&mut eng, sid, "tongyi", NOW);
    let r1 = eng.process_key(sid, KEY_RIGHT, NOW + 1);
    assert_eq!(r1.highlighted_index, 1);
    let target = r0.candidates[1].text.clone();
    let c = eng.process_key(sid, KEY_SPACE, NOW + 2);
    assert_eq!(c.committed_text, target);
}

#[test]
fn e2e_2363_seam_punctuation_commit_while_partial_flushes_full_preedit() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let _ = type_ascii(&mut eng, sid, "wojiyong", NOW);
    let wo_idx = eng
        .candidates_slice(sid, 0, 20)
        .candidates
        .iter()
        .position(|c| c.text == "我")
        .unwrap();
    let _ = eng.select_candidate_global(sid, wo_idx, NOW + 1);
    let c = eng.process_key(sid, char_key(b','), NOW + 2);
    assert_eq!(c.committed_text, "我急用，");
    assert!(c.preedit_text.is_empty());
}

#[test]
fn e2e_2364_seam_unknown_session_id_operations_fail_safely_no_panic() {
    let mut eng = new_engine(ChimeConfig::default(), UserStore::new());
    let bad = 999_999u64;
    assert!(!eng.process_key(bad, char_key(b'a'), NOW).handled);
    assert!(eng.select_candidate(bad, 0, NOW).committed_text.is_empty());
    assert!(
        eng.select_candidate_global(bad, 0, NOW)
            .committed_text
            .is_empty()
    );
    assert!(eng.candidates_slice(bad, 0, 10).candidates.is_empty());
    assert_eq!(eng.valid_next_pinyin_keys(bad), 0);
    assert!(
        eng.demote_candidate_global(bad, 0, NOW)
            .candidates
            .is_empty()
    );
    assert!(eng.edit_preedit_raw(bad, "ji", NOW).candidates.is_empty());
    eng.reset_session(bad);
    eng.destroy_session(bad);
}

#[test]
fn e2e_2365_seam_sync_surrounding_context_ignored_while_actively_composing() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let _ = type_ascii(&mut eng, sid, "wojiyong", NOW);
    eng.sync_surrounding_context(sid, "正在输入");
    // Composing candidates stay intact!
    assert_eq!(eng.candidates_slice(sid, 0, 5).candidates[0].text, "我急用");
}

#[test]
fn e2e_2366_seam_real_core_imedict_session_contract_if_present() {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../dist/core.imedict");
    let mut lex = if p.exists() {
        let mut l = Lexicon::new();
        l.mount_compiled_mmap(&p).unwrap();
        l
    } else {
        dense_lexicon()
    };
    let _ = &mut lex;
    let mut eng = ChimeEngine::with_custom_assets(
        ChimeConfig::default(),
        lex,
        UserStore::new(),
        None,
        TuningConfig::default(),
    );
    let sid = eng.create_session(APP_GHOSTTY);
    let r = type_ascii(&mut eng, sid, "baxingneng", NOW);
    assert_eq!(r.candidates[0].text, "把性能");
    let c = eng.process_key(sid, KEY_SPACE, NOW + 1);
    assert_eq!(c.committed_text, "把性能");
}

#[test]
fn e2e_2367_seam_variant_normalization_on_session_candidates() {
    let mut cfg = ChimeConfig::default();
    cfg.normalize_variants = true;
    let (mut eng, sid) = new_engine_session(cfg, APP_NOTES);
    let r = type_ascii(&mut eng, sid, "zhongguo", NOW);
    assert_eq!(r.candidates[0].text, "中国");
    assert!(!r.candidates.iter().any(|c| c.text == "中國"));
}

#[test]
fn e2e_2368_seam_inline_english_mode_persists_to_newly_created_sessions() {
    let (mut eng, sid1) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let _ = eng.toggle_inline_english(sid1);
    let sid2 = eng.create_session(APP_CHROME);
    let pass = eng.process_key(sid2, char_key(b'x'), NOW);
    assert!(!pass.handled);
    assert!(pass.inline_english_mode);
}

#[test]
fn e2e_2369_seam_user_sync_snapshot_roundtrip_via_engine_api() {
    let (mut donor, s_donor) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    for i in 0..3u64 {
        let _ = type_ascii(&mut donor, s_donor, "wojiyong", NOW + i);
        let _ = donor.process_key(s_donor, KEY_SPACE, NOW + i);
    }
    let snap = donor.export_user_sync_snapshot();
    let (mut target, _) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let rep = target.import_user_sync_snapshot(snap).unwrap();
    assert!(rep.habits_merged >= 1);
    assert_eq!(
        target
            .user_store()
            .candidate_authority("wojiyong", "我急用", NOW + 10)
            .commit_count,
        3
    );
}

#[test]
fn e2e_2370_seam_personal_confusion_crud_api_parity() {
    let (mut eng, _) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    assert!(eng.upsert_personal_confusion("眼开", "颜楷", 2, NOW));
    assert_eq!(eng.personal_confusions().len(), 1);
    assert!(eng.set_personal_confusion_enabled("眼开", false));
    assert!(!eng.personal_confusions()[0].enabled);
    assert!(eng.delete_personal_confusion("眼开"));
    assert!(eng.personal_confusions().is_empty());
}

// ============================================================================
// Axis K: Longitudinal 100–200 Turn Full Session Lifecycles
// (E2E-2371 .. E2E-2402, 32 tests)
// ============================================================================

#[test]
fn e2e_2371_longitudinal_120_turn_mixed_commits_and_idle_backspace_reverts() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_GHOSTTY);
    let phrases = [
        ("wojiyong", "我急用"),
        ("baxingneng", "把性能"),
        ("meiwenti", "没问题"),
        ("zhefangan", "这方案"),
        ("gaidaima", "改代码"),
        ("zuoceshi", "做测试"),
    ];
    for turn in 0..120u64 {
        let (py, expected) = phrases[(turn as usize) % phrases.len()];
        let r = type_ascii(&mut eng, sid, py, NOW + turn * 2);
        assert_eq!(r.candidates[0].text, expected, "turn {turn} `{py}`");
        let c = eng.process_key(sid, KEY_SPACE, NOW + turn * 2 + 1);
        assert_eq!(c.committed_text, expected);
        if turn % 5 == 0 {
            let _ = eng.process_key(sid, KEY_BACKSPACE, NOW + turn * 2 + 1);
        }
    }
    // gcd(6, 5) = 1: 120 commits minus 24 evenly distributed reverts = 96 net commits (16 per
    // phrase).
    for (py, expected) in phrases {
        let cnt = eng
            .user_store()
            .candidate_authority(py, expected, NOW + 300)
            .commit_count;
        assert_eq!(
            cnt, 16,
            "`{py}` `{expected}` expected 16 net commits, got {cnt}"
        );
    }
}

#[test]
fn e2e_2372_longitudinal_100_turn_homophone_ping_pong_tongyi_in_session() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    for turn in 0..100u64 {
        let target = if turn % 2 == 0 { "统一" } else { "同意" };
        let _ = type_ascii(&mut eng, sid, "tongyi", NOW + turn);
        let pos = eng
            .candidates_slice(sid, 0, 10)
            .candidates
            .iter()
            .position(|c| c.text == target)
            .unwrap();
        let c = eng.select_candidate_global(sid, pos, NOW + turn);
        assert_eq!(c.committed_text, target);
    }
    // Both must still remain in Top-2 with balanced negative feedback!
    let r = type_ascii(&mut eng, sid, "tongyi", NOW + 200);
    let top2: Vec<&str> = r
        .candidates
        .iter()
        .take(2)
        .map(|c| c.text.as_str())
        .collect();
    assert!(
        top2.contains(&"同意") && top2.contains(&"统一"),
        "top2={top2:?}"
    );
}

#[test]
fn e2e_2373_longitudinal_120_turn_all_6_homophone_pairs_zero_poisoning() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let pairs = [
        ("tongyi", "同意", "统一"),
        ("shangxian", "上线", "上限"),
        ("huifu", "回复", "恢复"),
        ("xiaofei", "消费", "小费"),
        ("qingxi", "清晰", "清洗"),
        ("wenti", "问题", "文体"),
    ];
    for turn in 0..120u64 {
        let (py, a, b) = pairs[(turn as usize) % pairs.len()];
        let target = if (turn / 6) % 2 == 0 { b } else { a };
        let _ = type_ascii(&mut eng, sid, py, NOW + turn);
        let pos = eng
            .candidates_slice(sid, 0, 10)
            .candidates
            .iter()
            .position(|c| c.text == target)
            .unwrap();
        let _ = eng.select_candidate_global(sid, pos, NOW + turn);
    }
    for (py, a, b) in pairs {
        let r = type_ascii(&mut eng, sid, py, NOW + 300);
        let slice = eng.candidates_slice(sid, 0, 5);
        assert!(slice.candidates.iter().any(|c| c.text == a));
        assert!(slice.candidates.iter().any(|c| c.text == b));
        let _ = eng.process_key(sid, KEY_ESC, NOW + 301);
        let _ = r;
    }
}

#[test]
fn e2e_2374_longitudinal_100_turn_partial_selection_retries_and_escapes() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    for turn in 0..100u64 {
        let _ = type_ascii(&mut eng, sid, "wojiyong", NOW + turn);
        let wo_idx = eng
            .candidates_slice(sid, 0, 20)
            .candidates
            .iter()
            .position(|c| c.text == "我")
            .unwrap();
        let _ = eng.select_candidate_global(sid, wo_idx, NOW + turn);
        if turn % 2 == 0 {
            let _ = eng.process_key(sid, KEY_ESC, NOW + turn);
        } else {
            let c = eng.process_key(sid, KEY_SPACE, NOW + turn);
            assert_eq!(c.committed_text, "我急用");
        }
    }
    assert_eq!(eng.candidates_slice(sid, 0, 10).total_candidates, 0);
}

#[test]
fn e2e_2375_longitudinal_sqlite_persistence_across_5_engine_restarts() {
    let tmp = tempfile::tempdir().unwrap();
    let db = tmp.path().join("session_persist.db");
    for restart in 0..5u64 {
        let store = UserStore::open_sqlite(&db).unwrap();
        let mut eng = new_engine(ChimeConfig::default(), store);
        let sid = eng.create_session(APP_GHOSTTY);
        let _ = type_ascii(&mut eng, sid, "wojiyong", NOW + restart * 10);
        let _ = eng.process_key(sid, KEY_SPACE, NOW + restart * 10 + 1);
    }
    let final_store = UserStore::open_sqlite(&db).unwrap();
    assert_eq!(
        final_store
            .candidate_authority("wojiyong", "我急用", NOW + 100)
            .commit_count,
        5
    );
}

#[test]
fn e2e_2376_longitudinal_focus_switches_between_6_apps_120_turns() {
    let mut eng = new_engine(ChimeConfig::default(), UserStore::new());
    let apps = [
        APP_GHOSTTY,
        APP_TERMINAL,
        APP_CHROME,
        APP_VSCODE,
        APP_NOTES,
        APP_AXON,
    ];
    let sids: Vec<u64> = apps.iter().map(|a| eng.create_session(*a)).collect();
    for turn in 0..120usize {
        let sid = sids[turn % sids.len()];
        let r = type_ascii(&mut eng, sid, "baxingneng", NOW + turn as u64);
        assert_eq!(r.candidates[0].text, "把性能");
        let c = eng.process_key(sid, KEY_SPACE, NOW + turn as u64);
        assert_eq!(c.committed_text, "把性能");
    }
    for app in apps {
        assert_eq!(eng.user_store().app_affinity_count(app, "把性能"), 20);
    }
}

#[test]
fn e2e_2377_longitudinal_50_turn_demote_and_relearn_cycle() {
    // 50 select -> demote cycles must symmetrically purge `user_habits` and `app_affinity` on
    // every single turn, leaving zero accumulated ghost affinity.
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    for turn in 0..50u64 {
        let _ = type_ascii(&mut eng, sid, "tongyi", NOW + turn * 3);
        let pos = eng
            .candidates_slice(sid, 0, 10)
            .candidates
            .iter()
            .position(|c| c.text == "统一")
            .unwrap();
        let _ = eng.select_candidate_global(sid, pos, NOW + turn * 3 + 1);
        let _ = type_ascii(&mut eng, sid, "tongyi", NOW + turn * 3 + 2);
        let uni_pos = eng
            .candidates_slice(sid, 0, 10)
            .candidates
            .iter()
            .position(|c| c.text == "统一")
            .unwrap();
        let _ = eng.demote_candidate_global(sid, uni_pos, NOW + turn * 3 + 2);
        assert_eq!(
            eng.user_store()
                .candidate_authority("tongyi", "统一", NOW + turn * 3 + 2)
                .commit_count,
            0,
            "turn {turn}: demote must purge `user_habits` commit_count"
        );
        assert_eq!(
            eng.user_store().app_affinity_count(APP_NOTES, "统一"),
            0,
            "turn {turn}: demote must leave zero ghost `app_affinity`"
        );
        let _ = eng.process_key(sid, KEY_ESC, NOW + turn * 3 + 2);
    }
    let r = type_ascii(&mut eng, sid, "tongyi", NOW + 500);
    assert_eq!(r.candidates[0].text, "同意");
    let all = eng.candidates_slice(sid, 0, r.total_candidates);
    assert!(
        all.candidates.iter().any(|c| c.text == "同意"),
        "`同意` must remain reachable: {:?}",
        all.candidates
    );
    assert!(
        all.candidates.iter().any(|c| c.text == "统一"),
        "`统一` must remain reachable: {:?}",
        all.candidates
    );
}

#[test]
fn e2e_2378_longitudinal_reset_personalization_and_rollback_closure() {
    let tmp = tempfile::tempdir().unwrap();
    let mut eng = ChimeEngine::with_data_dir(tmp.path(), None).unwrap();
    assert!(eng.upsert_personal_confusion("眼开", "颜楷", 2, NOW));
    assert_eq!(eng.personal_confusions().len(), 1);
    eng.reset_personalization();
    assert!(eng.personal_confusions().is_empty());
    // Rollback when no daily pack exists returns false safely.
    assert!(!eng.rollback_personalization());
}

#[test]
fn e2e_2379_longitudinal_60_turn_apostrophe_oov_and_hiatus_mixed_session() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    for turn in 0..60u64 {
        if turn % 2 == 0 {
            let _ = type_ascii(&mut eng, sid, "xi'an", NOW + turn);
            assert_eq!(
                eng.process_key(sid, KEY_SPACE, NOW + turn).committed_text,
                "西安"
            );
        } else {
            let r = type_ascii(&mut eng, sid, "xian", NOW + turn);
            assert_eq!(r.candidates[0].text, "先");
            let _ = eng.process_key(sid, KEY_SPACE, NOW + turn);
        }
    }
}

#[test]
fn e2e_2380_longitudinal_80_turn_rapid_edit_preedit_raw_churn() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let inputs = [
        "wojiyong",
        "baxingneng",
        "meiwenti",
        "zhefangan",
        "ji",
        "zhongguo",
    ];
    let mut prev_gen = 0u64;
    for turn in 0..80usize {
        let r = eng.edit_preedit_raw(sid, inputs[turn % inputs.len()], NOW + turn as u64);
        assert!(r.generation_id > prev_gen);
        prev_gen = r.generation_id;
        assert!(!r.candidates.is_empty());
    }
}

#[test]
fn e2e_2381_longitudinal_100_turn_grid_expand_collapse_and_paging_cycle() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let _ = type_ascii(&mut eng, sid, "ji", NOW);
    for turn in 0..100u64 {
        let g = eng.toggle_grid_expanded(sid);
        assert_eq!(g.grid_expanded, turn % 2 == 0);
        if g.grid_expanded {
            assert_eq!(g.candidates.len(), 25);
        } else {
            assert_eq!(g.candidates.len(), eng.config().page_size);
        }
    }
    let _ = eng.process_key(sid, KEY_ESC, NOW + 101);
}

#[test]
fn e2e_2382_longitudinal_80_turn_punctuation_and_pangu_toggles() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    for turn in 0..80u64 {
        let p = eng.toggle_punctuation(sid);
        assert_eq!(p.chinese_punctuation, turn % 2 == 1);
        let _ = eng.toggle_pangu_spacing(sid);
    }
    assert!(eng.config().chinese_punctuation);
}

#[test]
fn e2e_2383_longitudinal_80_turn_inline_english_and_chinese_alternation() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_VSCODE);
    for turn in 0..80u64 {
        if turn % 2 == 0 {
            let r = type_ascii(&mut eng, sid, "gaidaima", NOW + turn);
            assert_eq!(r.candidates[0].text, "改代码");
            let _ = eng.process_key(sid, KEY_SPACE, NOW + turn);
        } else {
            let on = eng.toggle_inline_english(sid);
            assert!(on.inline_english_mode);
            // First ASCII letter after CJK `改代码` receives Pangu spacing `" x"`, second letter
            // passes through!
            let _ = eng.process_key(sid, char_key(b'x'), NOW + turn);
            assert!(!eng.process_key(sid, char_key(b'y'), NOW + turn).handled);
            let off = eng.toggle_inline_english(sid);
            assert!(!off.inline_english_mode);
        }
    }
}

#[test]
fn e2e_2384_longitudinal_60_turn_couplet_ghost_accept_and_dismiss_cycle() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    for turn in 0..60u64 {
        let _ = type_ascii(&mut eng, sid, "chuangqianmingyueguang", NOW + turn * 2);
        let c = eng.process_key(sid, KEY_SPACE, NOW + turn * 2);
        assert_eq!(c.ghost_text, "疑是地上霜");
        if turn % 2 == 0 {
            let t = eng.process_key(sid, KEY_TAB, NOW + turn * 2 + 1);
            assert_eq!(t.committed_text, "疑是地上霜");
        } else {
            let e = eng.process_key(sid, KEY_ESC, NOW + turn * 2 + 1);
            assert!(e.ghost_text.is_empty());
        }
    }
}

#[test]
fn e2e_2385_longitudinal_100_turn_scheme_switching_full_xiaohe_ziranma_microsoft() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let cases = [
        (ShuangpinScheme::Full, "xingneng"),
        (ShuangpinScheme::Xiaohe, "xkng"),
        (ShuangpinScheme::Ziranma, "xyng"),
        (ShuangpinScheme::Microsoft, "x;ng"),
    ];
    for turn in 0..100usize {
        let (scheme, keys) = cases[turn % cases.len()];
        let mut cfg = eng.config().clone();
        cfg.scheme = scheme;
        eng.update_config(cfg).unwrap();
        let r = type_ascii(&mut eng, sid, keys, NOW + turn as u64);
        assert_eq!(r.candidates[0].text, "性能", "turn {turn} {scheme:?}");
        let _ = eng.process_key(sid, KEY_ESC, NOW + turn as u64);
    }
}

#[test]
fn e2e_2386_longitudinal_60_turn_oov_partial_composition_and_consolidation() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    for turn in 0..3u64 {
        let _ = type_ascii(&mut eng, sid, "zhang'xiao'san", NOW + turn * 5);
        if turn == 0 {
            for target in ["张", "小", "三"] {
                let pos = eng
                    .candidates_slice(sid, 0, 20)
                    .candidates
                    .iter()
                    .position(|c| c.text == target)
                    .unwrap();
                let _ = eng.select_candidate_global(sid, pos, NOW + turn * 5 + 1);
            }
        } else {
            let c = eng.process_key(sid, KEY_SPACE, NOW + turn * 5 + 1);
            assert_eq!(c.committed_text, "张小三");
        }
    }
    let rep = eng.consolidate_personal_entities(NOW + 100, true);
    assert!(rep.ran);
    // Continue 57 ordinary turns and verify `张小三` remains intact!
    for turn in 3..60u64 {
        let _ = type_ascii(&mut eng, sid, "meiwenti", NOW + 110 + turn);
        let _ = eng.process_key(sid, KEY_SPACE, NOW + 110 + turn);
    }
    let r = type_ascii(&mut eng, sid, "zhangxiaosan", NOW + 300);
    assert_eq!(r.candidates[0].text, "张小三");
}

#[test]
fn e2e_2387_longitudinal_50_turn_single_char_dense_paging_and_selection() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    for turn in 0..50usize {
        let _ = type_ascii(&mut eng, sid, "ji", NOW + turn as u64);
        let idx = turn % 25;
        let expected = eng.candidates_slice(sid, idx, 1).candidates[0].text.clone();
        let c = eng.select_candidate_global(sid, idx, NOW + turn as u64);
        assert_eq!(c.committed_text, expected);
    }
}

#[test]
fn e2e_2388_longitudinal_50_turn_emoji_never_pollutes_user_store() {
    let mut cfg = ChimeConfig::default();
    cfg.emoji_suggestions = true;
    let (mut eng, sid) = new_engine_session(cfg, APP_NOTES);
    for turn in 0..50u64 {
        let _ = type_ascii(&mut eng, sid, "kaixin", NOW + turn);
        let em_idx = eng
            .candidates_slice(sid, 0, 30)
            .candidates
            .iter()
            .position(|c| c.kind == MatchKind::Emoji)
            .unwrap();
        let _ = eng.select_candidate_global(sid, em_idx, NOW + turn);
    }
    assert_eq!(eng.user_store().habit_count(), 0);
}

#[test]
fn e2e_2389_longitudinal_50_turn_datetime_shortcuts_never_pollute_user_store() {
    let mut cfg = ChimeConfig::default();
    cfg.date_time_shortcuts = true;
    let (mut eng, sid) = new_engine_session(cfg, APP_NOTES);
    for turn in 0..50u64 {
        let _ = type_ascii(&mut eng, sid, "riqi", NOW + turn);
        let _ = eng.select_candidate(sid, 1, NOW + turn);
    }
    assert_eq!(eng.user_store().habit_count(), 0);
}

#[test]
fn e2e_2390_longitudinal_60_turn_session_create_commit_destroy_churn() {
    let mut eng = new_engine(ChimeConfig::default(), UserStore::new());
    for turn in 0..60u64 {
        let sid = eng.create_session(APP_GHOSTTY);
        let r = type_ascii(&mut eng, sid, "wojiyong", NOW + turn);
        assert_eq!(r.candidates[0].text, "我急用");
        let _ = eng.process_key(sid, KEY_SPACE, NOW + turn);
        eng.destroy_session(sid);
    }
    assert_eq!(
        eng.user_store()
            .candidate_authority("wojiyong", "我急用", NOW + 100)
            .commit_count,
        60
    );
}

#[test]
fn e2e_2391_longitudinal_50_turn_punctuation_committing_phrases_cleanly() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let marks = [(b',', "，"), (b'.', "。"), (b'?', "？"), (b'!', "！")];
    for turn in 0..50usize {
        let (ascii, zh) = marks[turn % marks.len()];
        let _ = type_ascii(&mut eng, sid, "meiwenti", NOW + turn as u64);
        let c = eng.process_key(sid, char_key(ascii), NOW + turn as u64);
        assert_eq!(c.committed_text, format!("没问题{zh}"));
    }
}

#[test]
fn e2e_2392_longitudinal_50_turn_backspace_mid_word_never_leaves_ghost_candidates() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    for turn in 0..50u64 {
        let _ = type_ascii(&mut eng, sid, "baxing", NOW + turn);
        for _ in 0..6 {
            let _ = eng.process_key(sid, KEY_BACKSPACE, NOW + turn);
        }
        assert_eq!(eng.candidates_slice(sid, 0, 10).total_candidates, 0);
    }
}

#[test]
fn e2e_2393_longitudinal_60_turn_live_context_ingestion_and_clear_cycle() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_VSCODE);
    for turn in 0..60usize {
        let ident = format!("WidgetModule{turn}");
        let _ = eng.ingest_live_context_text_for_app(&ident, APP_VSCODE);
        if turn % 10 == 9 {
            eng.clear_live_context();
            assert!(eng.active_live_entities().is_empty());
        }
    }
    let _ = eng.voice_bias_prompt(sid, NOW + 100);
}

#[test]
fn e2e_2394_longitudinal_50_turn_arrow_navigation_wrap_and_bounds() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let _ = type_ascii(&mut eng, sid, "ji", NOW);
    for i in 0..50u64 {
        let r = eng.process_key(sid, KEY_RIGHT, NOW + i);
        assert!(r.highlighted_index < r.candidates.len());
    }
    for i in 0..50u64 {
        let r = eng.process_key(sid, KEY_LEFT, NOW + 60 + i);
        assert!(r.highlighted_index < r.candidates.len());
    }
    let _ = eng.process_key(sid, KEY_ESC, NOW + 120);
}

#[test]
fn e2e_2395_longitudinal_50_turn_return_raw_commits_never_corrupt_pinyin_habits() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_GHOSTTY);
    for turn in 0..50u64 {
        let _ = type_ascii(&mut eng, sid, "wojiyong", NOW + turn);
        let c = eng.process_key(sid, KEY_RETURN, NOW + turn);
        assert_eq!(c.committed_text, "wojiyong");
    }
    assert_eq!(eng.user_store().habit_count(), 0);
}

#[test]
fn e2e_2396_longitudinal_50_turn_escape_cancels_never_record_habits() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    for turn in 0..50u64 {
        let _ = type_ascii(&mut eng, sid, "baxingneng", NOW + turn);
        let e = eng.process_key(sid, KEY_ESC, NOW + turn);
        assert!(e.committed_text.is_empty());
    }
    assert_eq!(eng.user_store().habit_count(), 0);
}

#[test]
fn e2e_2397_longitudinal_50_turn_memory_warning_interleaved_with_commits() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    for turn in 0..50u64 {
        let _ = type_ascii(&mut eng, sid, "wojiyong", NOW + turn);
        eng.handle_memory_warning();
        let c = eng.process_key(sid, KEY_SPACE, NOW + turn);
        assert_eq!(c.committed_text, "我急用");
    }
}

#[test]
fn e2e_2398_longitudinal_50_turn_surrounding_context_sync_switching() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    for turn in 0..50u64 {
        if turn % 2 == 0 {
            eng.sync_surrounding_context(sid, "我姐姐说");
            let r = type_ascii(&mut eng, sid, "taxuyao", NOW + turn);
            assert_eq!(r.candidates[0].text, "她需要");
        } else {
            eng.sync_surrounding_context(sid, "");
            let r = type_ascii(&mut eng, sid, "taxuyao", NOW + turn);
            assert_eq!(r.candidates[0].text, "他需要");
        }
        let _ = eng.process_key(sid, KEY_ESC, NOW + turn);
    }
}

#[test]
fn e2e_2399_longitudinal_50_turn_voice_commit_then_keyboard_turn() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    for turn in 0..50u64 {
        eng.record_voice_commit(sid, "刚才在看性能报告。", NOW + turn * 2);
        let r = type_ascii(&mut eng, sid, "baxingneng", NOW + turn * 2 + 1);
        assert_eq!(r.candidates[0].text, "把性能");
        let _ = eng.process_key(sid, KEY_SPACE, NOW + turn * 2 + 1);
    }
    assert!(eng.active_discourse_history(APP_NOTES).is_some());
}

#[test]
fn e2e_2400_longitudinal_sqlite_reload_user_habits_from_disk() {
    let tmp = tempfile::tempdir().unwrap();
    let mut eng = ChimeEngine::with_data_dir(tmp.path(), None).unwrap();
    assert!(eng.reload_user_habits().is_ok());
}

#[test]
fn e2e_2401_longitudinal_nightly_evolution_runs_cleanly_after_session_activity() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    for turn in 0..10u64 {
        let _ = type_ascii(&mut eng, sid, "wojiyong", NOW + turn);
        let _ = eng.process_key(sid, KEY_SPACE, NOW + turn);
    }
    let opts = NightlyEvolutionOptions {
        force: true,
        dry_run: false,
        enable_lora: false,
        enable_resident_llm_review: false,
        now_secs: NOW + 200,
    };
    let rep = eng.run_nightly_evolution(&opts);
    assert!(
        rep.canary_passed,
        "nightly evolution canary failed: {rep:?}"
    );
}

#[test]
fn e2e_2402_longitudinal_200_turn_grand_mixed_flight_session() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_GHOSTTY);
    let corpus = [
        ("wojiyong", "我急用"),
        ("baxingneng", "把性能"),
        ("bukaopu", "不靠谱"),
        ("zaikankan", "再看看"),
        ("nijuede", "你觉得"),
        ("zhefangan", "这方案"),
        ("geiyonghu", "给用户"),
        ("yongzhege", "用这个"),
        ("henwending", "很稳定"),
        ("meiwenti", "没问题"),
    ];
    for turn in 0..200u64 {
        let (py, exp) = corpus[(turn as usize) % corpus.len()];
        let r = type_ascii(&mut eng, sid, py, NOW + turn);
        assert_eq!(r.candidates[0].text, exp);
        if turn % 5 == 0 {
            let _ = eng.process_key(sid, KEY_ESC, NOW + turn);
        } else {
            let c = eng.process_key(sid, KEY_SPACE, NOW + turn);
            assert_eq!(c.committed_text, exp);
        }
    }
    assert_eq!(eng.candidates_slice(sid, 0, 5).total_candidates, 0);
}

// ============================================================================
// Axis L: Real-World UX Ergonomics, Multi-Host Isolation & Stress
// (E2E-2403 .. E2E-2434, 32 tests)
// ============================================================================

#[test]
fn e2e_2403_multihost_6_apps_entity_scope_strict_isolation() {
    let mut eng = new_engine(ChimeConfig::default(), UserStore::new());
    let apps = [
        (APP_GHOSTTY, "GhosttyGridPass"),
        (APP_TERMINAL, "TerminalPtyLoop"),
        (APP_CHROME, "ChromeTabSync"),
        (APP_VSCODE, "VscodeLspBridge"),
        (APP_NOTES, "NotesDraftTag"),
        (APP_AXON, "AxonEventBus"),
    ];
    let mut sids = Vec::new();
    for (app, ent) in apps {
        let sid = eng.create_session(app);
        eng.ingest_live_context_text_for_app(ent, app);
        sids.push((app, ent, sid));
    }
    for (app, own_ent, sid) in &sids {
        let prompt = eng.voice_bias_prompt(*sid, NOW);
        let line1 = prompt
            .lines()
            .find(|l| !l.starts_with("memory:") && !l.starts_with("history:"))
            .unwrap_or("");
        assert!(
            line1.contains(own_ent),
            "{app} missing own `{own_ent}`: {prompt}"
        );
        for (other_app, other_ent, _) in &sids {
            if other_app != app {
                assert!(
                    !line1.contains(other_ent),
                    "{app} leaked `{other_ent}` from {other_app}: {prompt}"
                );
            }
        }
    }
}

#[test]
fn e2e_2404_multihost_ide_suppresses_word_emoji_allows_explicit_browse() {
    let mut cfg = ChimeConfig::default();
    cfg.emoji_suggestions = true;
    cfg.suppress_emoji_in_ide = true;
    let mut eng = new_engine(cfg, UserStore::new());
    for ide in [APP_GHOSTTY, APP_TERMINAL, APP_VSCODE] {
        let sid = eng.create_session(ide);
        let r = type_ascii(&mut eng, sid, "kaixin", NOW);
        let all = eng.candidates_slice(sid, 0, r.total_candidates);
        assert!(
            all.candidates.iter().all(|c| c.kind != MatchKind::Emoji),
            "{ide} leaked emoji"
        );
        let _ = eng.process_key(sid, KEY_ESC, NOW + 1);
        let br = type_ascii(&mut eng, sid, "emoji", NOW + 2);
        let br_all = eng.candidates_slice(sid, 0, br.total_candidates);
        assert!(br_all.candidates.iter().any(|c| c.kind == MatchKind::Emoji));
    }
}

#[test]
fn e2e_2405_multihost_non_ide_apps_surface_word_emoji() {
    let mut cfg = ChimeConfig::default();
    cfg.emoji_suggestions = true;
    cfg.suppress_emoji_in_ide = true;
    let mut eng = new_engine(cfg, UserStore::new());
    for app in [APP_NOTES, APP_CHROME] {
        let sid = eng.create_session(app);
        let r = type_ascii(&mut eng, sid, "kaixin", NOW);
        let all = eng.candidates_slice(sid, 0, r.total_candidates);
        assert!(
            all.candidates.iter().any(|c| c.kind == MatchKind::Emoji),
            "{app} should show emoji"
        );
    }
}

#[test]
fn e2e_2406_multihost_pangu_spacing_cjk_to_english_and_english_to_cjk() {
    let mut cfg = ChimeConfig::default();
    cfg.pangu_spacing = true;
    let (mut eng, sid) = new_engine_session(cfg, APP_AXON);
    let _ = type_ascii(&mut eng, sid, "woyongrust", NOW);
    let c = eng.process_key(sid, KEY_SPACE, NOW + 1);
    assert_eq!(c.committed_text, "我用 Rust");
    // Following CJK after `Rust` automatically receives leading Pangu space!
    let _ = type_ascii(&mut eng, sid, "gaidaima", NOW + 2);
    let c2 = eng.process_key(sid, KEY_SPACE, NOW + 3);
    assert_eq!(c2.committed_text, " 改代码");
}

#[test]
fn e2e_2407_multihost_lru_eviction_beyond_max_active_sessions() {
    let mut eng = new_engine(ChimeConfig::default(), UserStore::new());
    let mut first_sid = 0u64;
    for i in 0..(MAX_ACTIVE_SESSIONS + 8) {
        let sid = eng.create_session(format!("com.test.App{i}"));
        if i == 0 {
            first_sid = sid;
        }
    }
    // Oldest session was evicted cleanly without panicking.
    assert!(!eng.process_key(first_sid, char_key(b'a'), NOW).handled);
}

#[test]
fn e2e_2408_multihost_lru_touch_protects_recently_active_session_from_eviction() {
    let mut eng = new_engine(ChimeConfig::default(), UserStore::new());
    let kept = eng.create_session(APP_GHOSTTY);
    for i in 0..(MAX_ACTIVE_SESSIONS - 1) {
        let _ = eng.create_session(format!("com.test.App{i}"));
    }
    // Touch `kept` so it moves to MRU tail, then allocate 1 new session -> evicts App0, NOT `kept`!
    let _ = type_ascii(&mut eng, kept, "ji", NOW);
    let _ = eng.create_session(APP_AXON);
    assert!(eng.candidates_slice(kept, 0, 5).total_candidates > 0);
}

#[test]
fn e2e_2409_ux_ergonomics_rapid_burst_typing_latency_budget_100_keys() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_GHOSTTY);
    let t0 = Instant::now();
    for _ in 0..10 {
        let _ = type_ascii(&mut eng, sid, "baxingneng", NOW);
        let _ = eng.process_key(sid, KEY_SPACE, NOW);
    }
    let elapsed = t0.elapsed();
    assert!(
        elapsed.as_millis() < 600,
        "100 burst keystrokes took {elapsed:?}"
    );
}

#[test]
fn e2e_2410_ux_ergonomics_dense_single_syllable_5x5_grid_paging_latency() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let t0 = Instant::now();
    let _ = type_ascii(&mut eng, sid, "ji", NOW);
    let g = eng.toggle_grid_expanded(sid);
    assert_eq!(g.candidates.len(), 25);
    let p1 = eng.process_key(sid, char_key(b'='), NOW + 1);
    assert_eq!(p1.page_index, 1);
    assert!(t0.elapsed().as_millis() < 150);
}

#[test]
fn e2e_2411_ux_ergonomics_page1_of_wojiyong_never_starved_by_rare_wo_chars() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_GHOSTTY);
    let r = type_ascii(&mut eng, sid, "wojiyong", NOW);
    assert_eq!(r.candidates[0].text, "我急用");
    assert!(r.candidates.iter().any(|c| c.text == "我"));
    assert!(!r.candidates.iter().any(|c| c.text == "龌"));
}

#[test]
fn e2e_2412_ux_ergonomics_page1_page2_reachability_of_4char_alternatives() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let _ = type_ascii(&mut eng, sid, "jishijiagou", NOW);
    let top12 = eng.candidates_slice(sid, 0, 12);
    let texts: Vec<&str> = top12.candidates.iter().map(|c| c.text.as_str()).collect();
    assert!(texts.contains(&"技术架构"));
    assert!(texts.contains(&"即时加购"));
    assert!(texts.contains(&"计时加工"));
}

#[test]
fn e2e_2413_ux_ergonomics_uppercase_english_pass_through_in_ide() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_VSCODE);
    let r = type_ascii(&mut eng, sid, "GitHub", NOW);
    assert_eq!(r.candidates[0].text, "GitHub");
    assert_eq!(r.candidates[0].kind, MatchKind::CodeSwitch);
}

#[test]
fn e2e_2414_ux_ergonomics_url_and_file_path_keep_ascii_dot_slash() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_GHOSTTY);
    let r = type_ascii(&mut eng, sid, "src/lib.rs", NOW);
    assert_eq!(r.candidates[0].text, "src/lib.rs");
    let c = eng.process_key(sid, KEY_RETURN, NOW + 1);
    assert_eq!(c.committed_text, "src/lib.rs");
}

#[test]
fn e2e_2415_ux_ergonomics_number_decimal_exempts_chinese_period() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let _ = eng.process_key(sid, char_key(b'3'), NOW);
    let dot = eng.process_key(sid, char_key(b'.'), NOW + 1);
    assert_eq!(
        dot.committed_text, ".",
        "decimal after digit must stay ASCII `.`"
    );
}

#[test]
fn e2e_2416_ux_ergonomics_smart_paired_quotes_alternation() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let q1 = eng.process_key(sid, shift_char_key(b'"'), NOW);
    let q2 = eng.process_key(sid, shift_char_key(b'"'), NOW + 1);
    assert_eq!(q1.committed_text, "“");
    assert_eq!(q2.committed_text, "”");
}

#[test]
fn e2e_2417_ux_ergonomics_hostile_non_printable_keys_do_not_corrupt_session() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let _ = type_ascii(&mut eng, sid, "wojiyong", NOW);
    for bad in [0u8, 1, 2, 7, 127, 0xFF] {
        let _ = eng.process_key(sid, char_key(bad), NOW + 1);
    }
    assert_eq!(eng.candidates_slice(sid, 0, 5).candidates[0].text, "我急用");
}

#[test]
fn e2e_2418_ux_ergonomics_hostile_edit_preedit_raw_empty_resets_session() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let _ = type_ascii(&mut eng, sid, "wojiyong", NOW);
    let cleared = eng.edit_preedit_raw(sid, "", NOW + 1);
    assert!(cleared.preedit_text.is_empty());
    assert!(cleared.candidates.is_empty());
}

#[test]
fn e2e_2419_ux_ergonomics_hostile_select_out_of_range_candidate_no_panic() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let _ = type_ascii(&mut eng, sid, "wojiyong", NOW);
    let oob = eng.select_candidate_global(sid, 999_999, NOW + 1);
    assert!(oob.committed_text.is_empty());
    // Session stays usable!
    assert_eq!(
        eng.process_key(sid, KEY_SPACE, NOW + 2).committed_text,
        "我急用"
    );
}

#[test]
fn e2e_2420_ux_ergonomics_hostile_page_boundary_underflow_and_overflow() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let _ = type_ascii(&mut eng, sid, "wojiyong", NOW);
    let p_prev = eng.process_key(sid, char_key(b'-'), NOW + 1);
    assert_eq!(p_prev.page_index, 0);
    for i in 0..30u64 {
        let p = eng.process_key(sid, char_key(b'='), NOW + 2 + i);
        assert!(p.page_index < p.total_pages);
    }
}

#[test]
fn e2e_2421_concurrency_8_threads_independent_engines_dense_sessions() {
    let handles: Vec<_> = (0..8)
        .map(|tid| {
            thread::spawn(move || {
                let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_GHOSTTY);
                let q = if tid % 2 == 0 {
                    "wojiyong"
                } else {
                    "baxingneng"
                };
                let exp = if tid % 2 == 0 {
                    "我急用"
                } else {
                    "把性能"
                };
                for step in 0..25u64 {
                    let r = type_ascii(&mut eng, sid, q, NOW + step);
                    assert_eq!(r.candidates[0].text, exp);
                    let c = eng.process_key(sid, KEY_SPACE, NOW + step);
                    assert_eq!(c.committed_text, exp);
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_2422_ux_ergonomics_secret_text_rejected_by_live_context_bus() {
    let (mut eng, _) = new_engine_session(ChimeConfig::default(), APP_GHOSTTY);
    assert_eq!(
        eng.ingest_live_context_text_for_app(
            "ghp_1234567890abcdefghijklmnopqrstuvwxyz",
            APP_GHOSTTY
        ),
        0
    );
    assert!(eng.active_live_entities().is_empty());
}

#[test]
fn e2e_2423_ux_ergonomics_config_normalization_clamps_page_size_and_font() {
    let mut cfg = ChimeConfig::default();
    cfg.page_size = 0;
    cfg.candidate_font_size = 99;
    let norm = cfg.normalized();
    assert!(
        (3..=9).contains(&norm.page_size),
        "clamped page_size={}",
        norm.page_size
    );
    assert!(
        (13..=48).contains(&norm.candidate_font_size),
        "clamped font={}",
        norm.candidate_font_size
    );
}

#[test]
fn e2e_2424_ux_ergonomics_preedit_segmented_with_partial_prefix_space() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let _ = type_ascii(&mut eng, sid, "wojiyong", NOW);
    let wo_idx = eng
        .candidates_slice(sid, 0, 20)
        .candidates
        .iter()
        .position(|c| c.text == "我")
        .unwrap();
    let step = eng.select_candidate_global(sid, wo_idx, NOW + 1);
    assert_eq!(step.preedit_text, "我 ji'yong");
}

#[test]
fn e2e_2425_ux_ergonomics_zero_length_raw_edit_while_idle_is_noop() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let r = eng.edit_preedit_raw(sid, "", NOW);
    assert!(r.preedit_text.is_empty());
    assert!(r.candidates.is_empty());
}

#[test]
fn e2e_2426_ux_ergonomics_number_key_0_or_out_of_page_ignored_or_handled_cleanly() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let _ = type_ascii(&mut eng, sid, "wojiyong", NOW);
    let r = eng.process_key(sid, char_key(b'9'), NOW + 1);
    // Out-of-page digit never panics.
    let _ = r;
}

#[test]
fn e2e_2427_ux_ergonomics_demote_out_of_bounds_returns_snapshot_safely() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let _ = type_ascii(&mut eng, sid, "wojiyong", NOW);
    let d = eng.demote_candidate_global(sid, 9999, NOW + 1);
    assert!(!d.handled);
    assert_eq!(d.candidates[0].text, "我急用");
}

#[test]
fn e2e_2428_ux_ergonomics_single_syllable_jian_5x5_grid_all_modern_chars_page1() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let _ = type_ascii(&mut eng, sid, "jian", NOW);
    let g = eng.toggle_grid_expanded(sid);
    let texts: Vec<&str> = g.candidates.iter().map(|c| c.text.as_str()).collect();
    for ch in ["建", "简", "检", "减", "见", "件", "间", "健", "键"] {
        assert!(
            texts.contains(&ch),
            "`{ch}` missing from 5x5 grid of `jian`"
        );
    }
}

#[test]
fn e2e_2429_ux_ergonomics_single_syllable_yu_5x5_grid_all_modern_chars_page1() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    let _ = type_ascii(&mut eng, sid, "yu", NOW);
    let g = eng.toggle_grid_expanded(sid);
    let texts: Vec<&str> = g.candidates.iter().map(|c| c.text.as_str()).collect();
    for ch in ["育", "预", "域", "语", "与", "于", "遇", "余"] {
        assert!(texts.contains(&ch), "`{ch}` missing from 5x5 grid of `yu`");
    }
}

#[test]
fn e2e_2430_ux_ergonomics_sync_surrounding_with_right_context_captured() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    eng.sync_surrounding_context_with_right(sid, "这里需要", "一下");
    let r = type_ascii(&mut eng, sid, "ceshi", NOW);
    assert_eq!(r.candidates[0].text, "测试");
}

#[test]
fn e2e_2431_ux_ergonomics_multiple_concurrent_sessions_isolated_preedit_buffers() {
    let mut eng = new_engine(ChimeConfig::default(), UserStore::new());
    let s1 = eng.create_session(APP_GHOSTTY);
    let s2 = eng.create_session(APP_NOTES);
    let r1 = type_ascii(&mut eng, s1, "wojiyong", NOW);
    let r2 = type_ascii(&mut eng, s2, "baxingneng", NOW);
    assert_eq!(r1.candidates[0].text, "我急用");
    assert_eq!(r2.candidates[0].text, "把性能");
    assert_eq!(eng.candidates_slice(s1, 0, 1).candidates[0].text, "我急用");
    assert_eq!(eng.candidates_slice(s2, 0, 1).candidates[0].text, "把性能");
}

#[test]
fn e2e_2432_ux_ergonomics_idle_tab_without_ghost_clears_left_context() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_VSCODE);
    let _ = type_ascii(&mut eng, sid, "wojiyong", NOW);
    let _ = eng.process_key(sid, KEY_SPACE, NOW + 1);
    let tab = eng.process_key(sid, KEY_TAB, NOW + 2);
    assert!(!tab.handled);
    let d = eng.process_key(sid, char_key(b'7'), NOW + 3);
    assert!(!d.committed_text.starts_with(' '));
}

#[test]
fn e2e_2433_ux_ergonomics_reload_assets_in_memory_engine_resets_cleanly() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_NOTES);
    eng.reload_assets();
    // In-memory engine without data_dir falls back cleanly to built-in seed vocabulary.
    let r = type_ascii(&mut eng, sid, "nihao", NOW);
    assert!(!r.candidates.is_empty());
}

#[test]
fn e2e_2434_ux_ergonomics_full_session_lifecycle_flight_smoke() {
    let (mut eng, sid) = new_engine_session(ChimeConfig::default(), APP_GHOSTTY);
    // Type -> partial -> escape -> retype -> commit -> idle backspace undo -> retype -> commit.
    let _ = type_ascii(&mut eng, sid, "wojiyong", NOW);
    let wo_idx = eng
        .candidates_slice(sid, 0, 20)
        .candidates
        .iter()
        .position(|c| c.text == "我")
        .unwrap();
    let _ = eng.select_candidate_global(sid, wo_idx, NOW + 1);
    let _ = eng.process_key(sid, KEY_ESC, NOW + 2);
    let r = type_ascii(&mut eng, sid, "baxingneng", NOW + 3);
    assert_eq!(r.candidates[0].text, "把性能");
    assert_eq!(
        eng.process_key(sid, KEY_SPACE, NOW + 4).committed_text,
        "把性能"
    );
    let _ = eng.process_key(sid, KEY_BACKSPACE, NOW + 5);
    assert_eq!(
        eng.user_store()
            .candidate_authority("baxingneng", "把性能", NOW + 6)
            .commit_count,
        0
    );
}
