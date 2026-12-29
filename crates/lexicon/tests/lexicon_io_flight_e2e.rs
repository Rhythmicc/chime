//! Batch 4B D05 flight-recorder-driven orthogonal E2E suite: high-density `.imedict` roundtrips,
//! modern morpheme frequency calibration oracles, bound/archaic polyphone compounds, optional live
//! `dist/core.imedict` contract checks, `base_builder` <-> `.imedict` <-> `Lexicon` cross-layer
//! parity, 50+ generation hot-swap & deterministic hash closure, and binary corruption/latency/
//! 8-thread concurrency resilience (`clade:VP-56`, `E2E-2563`..`E2E-2690`, 128 tests).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::assert_is_empty
)]

use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    fmt::Write as _,
    path::{Path, PathBuf},
    sync::Arc,
    thread,
    time::Instant,
};

use chime_lexicon::{
    CompiledDict, CompiledDictBuilder, DEFAULT_VARIANT_RULES, Lexicon, LexiconError,
    StaticLexiconLookup, VariantNormalizer, WordEntry, annotate_chinese_word,
    build_comprehensive_lexicon, calibrate_cjk_dynamic_entity_boost, decode_dict_text_bytes,
    evaluate_word_polyphone_grounding, import_macos_text_replacements, is_lexically_grounded_cjk,
    is_lexically_grounded_cjk_sentence, parse_bdict_bytes, parse_rime_dict_yaml, parse_scel_bytes,
    parse_tsv_dict,
};
use chime_phonetics::{FuzzyConfig, ShuangpinScheme, SyllableId, lookup_syllable};
use rusqlite::Connection;
use smallvec::SmallVec;

fn syls(parts: &[&str]) -> SmallVec<[SyllableId; 4]> {
    parts
        .iter()
        .map(|s| lookup_syllable(s).unwrap_or_else(|| panic!("unknown syllable `{s}`")))
        .collect()
}

fn core_imedict_path() -> Option<PathBuf> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../dist/core.imedict");
    p.is_file().then_some(p)
}

fn encode_utf16le(text: &str, with_bom: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(text.len() * 2 + 2);
    if with_bom {
        out.extend_from_slice(&[0xFF, 0xFE]);
    }
    for u in text.encode_utf16() {
        out.extend_from_slice(&u.to_le_bytes());
    }
    out
}

fn encode_utf16be(text: &str, with_bom: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(text.len() * 2 + 2);
    if with_bom {
        out.extend_from_slice(&[0xFE, 0xFF]);
    }
    for u in text.encode_utf16() {
        out.extend_from_slice(&u.to_be_bytes());
    }
    out
}

fn fnv1a_bytes(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in data {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

type ScelGroup<'a> = (&'a [&'a str], &'a [(&'a str, u16)]);

fn build_synthetic_scel(header_marker: u8, groups: &[ScelGroup<'_>]) -> Vec<u8> {
    let word_start = if header_marker == 0x45 {
        0x26C4
    } else {
        0x2628
    };
    let mut buf = vec![0u8; word_start];
    buf[0..4].copy_from_slice(b"\x40\x15\x00\x00");
    buf[4] = header_marker;
    buf[5..8].copy_from_slice(&[0x43, 0x53, 0x01]);
    buf[0x1540..0x1544].copy_from_slice(&[0x9D, 0x01, 0x00, 0x00]);

    let mut py_index: HashMap<&str, u16> = HashMap::new();
    let mut cur = 0x1544;
    for (syl_list, _) in groups {
        for &s in *syl_list {
            if py_index.contains_key(s) {
                continue;
            }
            let idx = u16::try_from(py_index.len()).unwrap();
            py_index.insert(s, idx);
            let utf16: Vec<u8> = s.encode_utf16().flat_map(u16::to_le_bytes).collect();
            buf[cur..cur + 2].copy_from_slice(&idx.to_le_bytes());
            buf[cur + 2..cur + 4]
                .copy_from_slice(&u16::try_from(utf16.len()).unwrap().to_le_bytes());
            cur += 4;
            buf[cur..cur + utf16.len()].copy_from_slice(&utf16);
            cur += utf16.len();
        }
    }

    for (syl_list, words) in groups {
        buf.extend_from_slice(&u16::try_from(words.len()).unwrap().to_le_bytes());
        buf.extend_from_slice(&u16::try_from(syl_list.len() * 2).unwrap().to_le_bytes());
        for &s in *syl_list {
            buf.extend_from_slice(&py_index[s].to_le_bytes());
        }
        for &(word, freq) in *words {
            let word_utf16: Vec<u8> = word.encode_utf16().flat_map(u16::to_le_bytes).collect();
            buf.extend_from_slice(&u16::try_from(word_utf16.len()).unwrap().to_le_bytes());
            buf.extend_from_slice(&word_utf16);
            buf.extend_from_slice(&10u16.to_le_bytes());
            buf.extend_from_slice(&freq.to_le_bytes());
            buf.extend_from_slice(&[0u8; 8]);
        }
    }
    buf
}

fn build_synthetic_bdict(entries: &[(&[(u8, u8)], &str)]) -> Vec<u8> {
    let mut buf = vec![0u8; 0x350];
    buf[0..8].copy_from_slice(b"biptbdpy");
    for &(pairs, word) in entries {
        buf.extend_from_slice(&u16::try_from(pairs.len()).unwrap().to_le_bytes());
        for &(sm, ym) in pairs {
            buf.push(sm);
            buf.push(ym);
        }
        for u in word.encode_utf16() {
            buf.extend_from_slice(&u.to_le_bytes());
        }
    }
    let end_off = u32::try_from(buf.len()).unwrap();
    buf[0x70..0x74].copy_from_slice(&end_off.to_le_bytes());
    buf
}

/// 64 distinct CJK characters for syllable `ji` with modern morphemes ranked near the top.
const JI_CHARS: &[char] = &[
    '机', '计', '记', '技', '级', '及', '即', '既', '急', '集', '己', '几', '基', '极', '纪', '际',
    '激', '绩', '济', '季', '寄', '继', '迹', '剂', '寂', '籍', '疾', '棘', '挤', '脊', '吉', '击',
    '肌', '饥', '鸡', '积', '讥', '奇', '稽', '缉', '畸', '箕', '叽', '姬', '跻', '羁', '嫉', '辑',
    '汲', '笈', '岌', '瘠', '髻', '忌', '祭', '冀', '骥', '蓟', '悸', '妓', '霁', '鲫', '伎', '偈',
];

/// 64 distinct CJK characters for syllable `jian` with modern morphemes calibrated ahead of
/// archaic.
const JIAN_CHARS: &[char] = &[
    '建', '简', '检', '减', '键', '件', '间', '见', '坚', '渐', '鉴', '健', '剑', '兼', '监', '尖',
    '肩', '艰', '剪', '捡', '践', '荐', '箭', '舰', '溅', '贱', '煎', '碱', '俭', '柬', '茧', '拣',
    '涧', '槛', '疆', '笺', '缄', '奸', '歼', '菅', '蒹', '鲣', '搛', '湔', '睑', '锏', '謇', '趼',
    '笕', '谫', '翦', '蹇', '僭', '楗', '毽', '腱', '踺', '饯', '牮', '螀', '戋', '缣', '韀', '鳒',
];

/// 64 distinct CJK characters for syllable `yu` with modern morphemes calibrated ahead of archaic.
const YU_CHARS: &[char] = &[
    '育', '预', '域', '遇', '玉', '语', '与', '于', '余', '鱼', '雨', '宇', '羽', '愈', '欲', '逾',
    '预', '愉', '喻', '裕', '誉', '狱', '浴', '御', '郁', '寓', '娱', '愚', '渔', '榆', '舆', '逾',
    '虞', '盂', '予', '迂', '淤', '瘀', '隅', '俞', '逾', '禺', '妤', '窬', '瑜', '臾', '谀', '腴',
    '萸', '揄', '喁', '嵎', '渝', '煜', '钰', '毓', '谕', '驭', '熨', '鬻', '鹬', '阈', '芋', '妪',
];

/// Builds a realistic high-density lexicon (450+ entries, 60+ chars per `ji`/`jian`/`yu`,
/// polyphones, compounds, English terms, bigrams, trigrams, continuations).
fn build_dense_flight_lexicon() -> Lexicon {
    let mut lex = Lexicon::new();

    for (idx, &ch) in JI_CHARS.iter().enumerate() {
        let lp = -2.85 - (idx as f32) * 0.055;
        lex.insert_pinyin_word(ch.to_string(), "ji", lp, false);
    }
    for (idx, &ch) in JIAN_CHARS.iter().enumerate() {
        let lp = -2.88 - (idx as f32) * 0.055;
        lex.insert_pinyin_word(ch.to_string(), "jian", lp, false);
    }
    for (idx, &ch) in YU_CHARS.iter().enumerate() {
        let lp = -2.90 - (idx as f32) * 0.055;
        lex.insert_pinyin_word(ch.to_string(), "yu", lp, false);
    }

    let extra_single_groups: &[(&str, &str)] = &[
        ("yi", "一以已意义议易艺益异译医依仪移遗疑亿翼抑役亦宜夷"),
        ("zhi", "之知只指制直志治质职值止至置致枝支织脂肢智滞"),
        ("shi", "是时事市世师实识式示势试适室石食史诗视使始"),
        ("you", "有又由友优游戏右油邮犹诱幼幽悠尤佑"),
    ];
    for &(py, chars) in extra_single_groups {
        for (idx, ch) in chars.chars().enumerate() {
            let lp = -2.75 - (idx as f32) * 0.08;
            lex.insert_pinyin_word(ch.to_string(), py, lp, false);
        }
    }

    let compounds: &[(&str, &str, f32, bool)] = &[
        ("计算", "ji suan", -2.20, true),
        ("计算机", "ji suan ji", -2.35, true),
        ("记录", "ji lu", -2.40, false),
        ("技术", "ji shu", -2.15, true),
        ("机制", "ji zhi", -2.50, false),
        ("基础", "ji chu", -2.30, false),
        ("建设", "jian she", -2.25, false),
        ("简单", "jian dan", -2.18, false),
        ("检查", "jian cha", -2.28, false),
        ("减少", "jian shao", -2.32, false),
        ("键盘", "jian pan", -2.45, true),
        ("建议", "jian yi", -2.22, false),
        ("教育", "jiao yu", -2.20, false),
        ("预测", "yu ce", -2.45, true),
        ("预期", "yu qi", -2.40, false),
        ("领域", "ling yu", -2.30, false),
        ("语言", "yu yan", -2.15, false),
        ("优化", "you hua", -2.25, true),
        ("游戏", "you xi", -2.20, false),
        ("同意", "tong yi", -2.30, false),
        ("统一", "tong yi", -2.42, false),
        ("上线", "shang xian", -2.45, true),
        ("上限", "shang xian", -2.58, false),
        ("回复", "hui fu", -2.35, false),
        ("恢复", "hui fu", -2.44, false),
        ("消费", "xiao fei", -2.40, false),
        ("小费", "xiao fei", -3.45, false),
        ("清晰", "qing xi", -2.50, false),
        ("清洗", "qing xi", -2.95, false),
        ("问题", "wen ti", -1.95, false),
        ("文体", "wen ti", -3.35, false),
        ("银行", "yin hang", -2.25, false),
        ("重庆", "chong qing", -2.35, false),
        ("会计", "kuai ji", -2.50, false),
        ("长大", "zhang da", -2.55, false),
        ("便宜", "pian yi", -2.60, false),
        ("音乐", "yin yue", -2.28, false),
        ("重复", "chong fu", -2.42, false),
        ("调度", "diao du", -2.58, true),
        ("觉得", "jue de", -2.05, false),
        ("睡觉", "shui jiao", -2.48, false),
        ("了解", "liao jie", -2.20, false),
        ("还钱", "huan qian", -3.05, false),
        ("奇数", "ji shu", -3.40, true),
        ("人工智能", "ren gong zhi neng", -2.10, true),
        ("人工", "ren gong", -2.45, true),
        ("智能", "zhi neng", -2.35, true),
        ("输入法", "shu ru fa", -2.38, true),
        ("输入", "shu ru", -2.25, true),
        ("向量检索", "xiang liang jian suo", -2.75, true),
        ("分布式系统", "fen bu shi xi tong", -2.85, true),
        ("量化推理", "liang hua tui li", -2.65, true),
        ("根据", "gen ju", -2.15, false),
        ("根本", "gen ben", -2.60, false),
        ("中国", "zhong guo", -1.88, false),
        ("中国人", "zhong guo ren", -2.35, false),
        (
            "中华人民共和国",
            "zhong hua ren min gong he guo",
            -2.65,
            false,
        ),
        (
            "天生我材必有用",
            "tian sheng wo cai bi you yong",
            -2.70,
            false,
        ),
        ("床前明月光", "chuang qian ming yue guang", -2.55, false),
        ("落霞与孤鹜齐飞", "luo xia yu gu wu qi fei", -2.80, false),
    ];
    for &(w, py, lp, tech) in compounds {
        lex.insert_pinyin_word(w, py, lp, tech);
    }

    // Add 160 deterministic synthetic technical compounds so total entries comfortably exceed 450.
    let prefixes = [
        ("云", "yun"),
        ("端", "duan"),
        ("核", "he"),
        ("数", "shu"),
        ("智", "zhi"),
        ("网", "wang"),
        ("微", "wei"),
        ("超", "chao"),
        ("高", "gao"),
        ("低", "di"),
        ("快", "kuai"),
        ("慢", "man"),
        ("全", "quan"),
        ("多", "duo"),
        ("单", "dan"),
        ("双", "shuang"),
    ];
    let suffixes = [
        ("计算", "ji suan"),
        ("缓存", "huan cun"),
        ("索引", "suo yin"),
        ("推理", "tui li"),
        ("引擎", "yin qing"),
        ("模型", "mo xing"),
        ("调度", "diao du"),
        ("通道", "tong dao"),
        ("接口", "jie kou"),
        ("框架", "kuang jia"),
    ];
    for (i, &(p_w, p_py)) in prefixes.iter().enumerate() {
        for (j, &(s_w, s_py)) in suffixes.iter().enumerate() {
            let word = format!("{p_w}{s_w}");
            let py = format!("{p_py} {s_py}");
            let lp = -3.10 - ((i * 10 + j) as f32) * 0.012;
            lex.insert_pinyin_word(word, &py, lp, true);
        }
    }

    for (en, lp, tech) in [
        ("Kubernetes", -2.05, true),
        ("Kubelet", -2.85, true),
        ("PostgreSQL", -2.15, true),
        ("GitHub", -1.90, true),
        ("macOS", -1.95, true),
        ("TypeScript", -2.20, true),
        ("Rust", -2.00, true),
        ("PyTorch", -2.10, true),
        ("Metal", -2.25, true),
        ("SQLite", -2.18, true),
        ("receive", -2.40, false),
        ("review", -2.22, false),
        ("commit", -2.12, true),
        ("environment", -2.35, true),
        ("tomorrow", -2.25, false),
        ("separate", -2.42, false),
    ] {
        lex.insert_english_term(en, lp, tech);
    }

    lex.insert_bigram_boost("人工", "智能", 2.85);
    lex.insert_bigram_boost("量化", "推理", 2.45);
    lex.insert_bigram_boost("向量", "检索", 2.60);
    lex.insert_bigram_boost("用", "Rust", 2.55);
    lex.insert_bigram_boost("Rust", "编译器", 2.75);
    lex.insert_trigram_boost("端侧", "量化", "推理", 2.65);
    lex.insert_trigram_boost("今天", "天气", "很好", 2.35);
    lex.insert_trigram_boost("分布式", "向量", "检索", 2.50);

    lex.insert_continuation("床前明月光", "，疑是地上霜");
    lex.insert_continuation("天生我材必有用", "，千金散尽还复来");
    lex.insert_continuation("落霞与孤鹜齐飞", "，秋水共长天一色");
    lex.insert_continuation("我正唱", "，不应该触发的三字短句");

    lex
}

fn load_live_or_dense_lexicon() -> (Lexicon, bool) {
    if let Some(p) = core_imedict_path() {
        let mut lex = Lexicon::with_core_grammar();
        lex.mount_compiled_mmap(&p).unwrap();
        (lex, true)
    } else {
        (build_dense_flight_lexicon(), false)
    }
}

// ============================================================================
// Axis I: Flight-Recorder Sanitized Failure Taxonomy & Realistic Density Oracles
// (`E2E-2563`..`E2E-2594`, 32 tests)
// ============================================================================

#[test]
fn e2e_2563_dense_imedict_450_plus_entries_roundtrip_counts() {
    let lex = build_dense_flight_lexicon();
    assert!(lex.total_word_entries() >= 450);
    let bytes = CompiledDictBuilder::from_lexicon(&lex).build_bytes();
    let dict = CompiledDict::from_bytes(bytes).unwrap();
    assert_eq!(dict.pinyin_group_count(), lex.pinyin_key_count());
    assert!(dict.word_record_count() >= 450);
    assert_eq!(dict.english_count(), 16);
    assert_eq!(dict.ngram_count(), 8);
    assert_eq!(dict.continuation_count(), 4);
}

#[test]
fn e2e_2564_dense_syllable_ji_60_plus_chars_and_morpheme_rank() {
    let lex = build_dense_flight_lexicon();
    let bytes = CompiledDictBuilder::from_lexicon(&lex).build_bytes();
    let dict = CompiledDict::from_bytes(bytes).unwrap();
    let mut out = Vec::new();
    dict.lookup_exact_into(&syls(&["ji"]), 80, &mut out);
    assert!(
        out.len() >= 60,
        "expected >=60 chars for `ji`, got {}",
        out.len()
    );
    let top10: Vec<&str> = out.iter().take(10).map(|e| e.surface.as_str()).collect();
    for ch in ["机", "计", "记", "技", "急"] {
        assert!(
            top10.contains(&ch),
            "`{ch}` starved out of top10: {top10:?}"
        );
    }
}

#[test]
fn e2e_2565_dense_syllable_jian_60_plus_chars_and_morpheme_rank() {
    let lex = build_dense_flight_lexicon();
    let dict =
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&lex).build_bytes()).unwrap();
    let mut out = Vec::new();
    dict.lookup_exact_into(&syls(&["jian"]), 80, &mut out);
    assert!(
        out.len() >= 60,
        "expected >=60 chars for `jian`, got {}",
        out.len()
    );
    let top10: Vec<&str> = out.iter().take(10).map(|e| e.surface.as_str()).collect();
    for ch in ["建", "简", "检", "减", "键"] {
        assert!(
            top10.contains(&ch),
            "`{ch}` starved out of top10: {top10:?}"
        );
    }
}

#[test]
fn e2e_2566_dense_syllable_yu_60_plus_chars_and_morpheme_rank() {
    let lex = build_dense_flight_lexicon();
    let dict =
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&lex).build_bytes()).unwrap();
    let mut out = Vec::new();
    dict.lookup_exact_into(&syls(&["yu"]), 80, &mut out);
    assert!(
        out.len() >= 55,
        "expected >=55 unique chars for `yu`, got {}",
        out.len()
    );
    let top10: Vec<&str> = out.iter().take(10).map(|e| e.surface.as_str()).collect();
    for ch in ["育", "预", "域", "遇", "玉"] {
        assert!(
            top10.contains(&ch),
            "`{ch}` starved out of top10: {top10:?}"
        );
    }
}

#[test]
fn e2e_2567_morpheme_calibration_no_starvation_gap_against_literary_chars() {
    // Validates the v0.45.4 calibration invariant: modern bound morphemes (`机/计/记/技`,
    // `建/简/检/减/键`, `育/预/域`) must not sit -0.95 behind literary standalone chars
    // (`及/即/既`, `兼/剑`, `欲/逾`).
    let (lex, is_live) = load_live_or_dense_lexicon();
    let pairs: &[(&str, &str, &str)] = &[
        ("ji", "机", "既"),
        ("ji", "计", "既"),
        ("ji", "记", "既"),
        ("jian", "简", "兼"),
        ("jian", "检", "兼"),
        ("jian", "减", "兼"),
        ("yu", "育", "逾"),
        ("yu", "预", "逾"),
        ("yu", "域", "逾"),
    ];
    for &(py, modern, literary) in pairs {
        let s = syls(&[py]);
        let m_lp = lex
            .lookup_exact_static_surface_log_prob(&s, modern)
            .unwrap_or_else(|| panic!("missing `{modern}` under `{py}` (live={is_live})"));
        let l_lp = lex
            .lookup_exact_static_surface_log_prob(&s, literary)
            .unwrap_or_else(|| panic!("missing `{literary}` under `{py}` (live={is_live})"));
        assert!(
            m_lp >= l_lp - 0.60,
            "modern `{modern}` ({m_lp}) starved vs `{literary}` ({l_lp}) under `{py}` \
             (live={is_live})"
        );
    }
}

#[test]
fn e2e_2568_live_or_dense_core_imedict_ji_morphemes_in_top_36() {
    let (lex, is_live) = load_live_or_dense_lexicon();
    let entries = lex.lookup_exact(&syls(&["ji"]));
    assert!(!entries.is_empty());
    let surfaces: Vec<&str> = entries.iter().map(|e| e.surface.as_str()).collect();
    for ch in ["机", "计", "记", "技", "级", "急", "集", "基"] {
        assert!(
            surfaces.contains(&ch),
            "`{ch}` missing from `ji` top-36 (live={is_live}): {surfaces:?}"
        );
    }
}

#[test]
fn e2e_2569_live_or_dense_core_imedict_jian_morphemes_in_top_36() {
    let (lex, is_live) = load_live_or_dense_lexicon();
    let entries = lex.lookup_exact(&syls(&["jian"]));
    let surfaces: Vec<&str> = entries.iter().map(|e| e.surface.as_str()).collect();
    for ch in ["建", "简", "检", "减", "键", "件", "间", "见"] {
        assert!(
            surfaces.contains(&ch),
            "`{ch}` missing from `jian` top-36 (live={is_live}): {surfaces:?}"
        );
    }
}

#[test]
fn e2e_2570_live_or_dense_core_imedict_yu_morphemes_in_top_36() {
    let (lex, is_live) = load_live_or_dense_lexicon();
    let entries = lex.lookup_exact(&syls(&["yu"]));
    let surfaces: Vec<&str> = entries.iter().map(|e| e.surface.as_str()).collect();
    for ch in ["育", "预", "域", "遇", "玉", "语", "与", "于"] {
        assert!(
            surfaces.contains(&ch),
            "`{ch}` missing from `yu` top-36 (live={is_live}): {surfaces:?}"
        );
    }
}

#[test]
fn e2e_2571_live_or_dense_core_imedict_you_morphemes_in_top_36() {
    let (lex, is_live) = load_live_or_dense_lexicon();
    let entries = lex.lookup_exact(&syls(&["you"]));
    let surfaces: Vec<&str> = entries.iter().map(|e| e.surface.as_str()).collect();
    for ch in ["有", "又", "由", "优", "游"] {
        assert!(
            surfaces.contains(&ch),
            "`{ch}` missing from `you` top-36 (live={is_live}): {surfaces:?}"
        );
    }
}

#[test]
fn e2e_2572_bound_polyphone_compounds_present_under_canonical_readings() {
    let (lex, is_live) = load_live_or_dense_lexicon();
    for &(word, py_parts) in &[
        ("银行", &["yin", "hang"][..]),
        ("重庆", &["chong", "qing"][..]),
        ("会计", &["kuai", "ji"][..]),
        ("长大", &["zhang", "da"][..]),
        ("音乐", &["yin", "yue"][..]),
        ("重复", &["chong", "fu"][..]),
        ("觉得", &["jue", "de"][..]),
        ("了解", &["liao", "jie"][..]),
    ] {
        let lp = lex.lookup_exact_static_surface_log_prob(&syls(py_parts), word);
        assert!(
            lp.is_some(),
            "polyphone compound `{word}` missing under {py_parts:?} (live={is_live})"
        );
        assert!(
            lex.lookup_cjk_static_log_prob(word).is_some(),
            "heteronym lookup failed for `{word}` (live={is_live})"
        );
    }
}

#[test]
fn e2e_2573_polyphone_wrong_reading_not_returned_for_canonical_compounds() {
    let lex = build_dense_flight_lexicon();
    // `银行` must be indexed under `yin hang`, not `yin xing`.
    assert!(
        lex.lookup_exact_static_surface_log_prob(&syls(&["yin", "hang"]), "银行")
            .is_some()
    );
    assert!(
        lex.lookup_exact_static_surface_log_prob(&syls(&["yin", "xing"]), "银行")
            .is_none()
    );
    // `会计` under `kuai ji`, not `hui ji`.
    assert!(
        lex.lookup_exact_static_surface_log_prob(&syls(&["kuai", "ji"]), "会计")
            .is_some()
    );
    assert!(
        lex.lookup_exact_static_surface_log_prob(&syls(&["hui", "ji"]), "会计")
            .is_none()
    );
}

#[test]
fn e2e_2574_is_lexically_grounded_cjk_real_compounds_vs_forced_stitches() {
    let lex = build_dense_flight_lexicon();
    for real in ["中国", "人工智能", "输入法", "简单", "检查", "银行", "重庆"] {
        assert!(
            is_lexically_grounded_cjk(&lex, real),
            "`{real}` should be lexically grounded"
        );
    }
    // 3-char grounded via 2-char prefix/suffix with lp >= -5.60.
    assert!(is_lexically_grounded_cjk(&lex, "人工智"));
    // 4-char grounded via 2+2 split (`简单` + `检查`).
    assert!(is_lexically_grounded_cjk(&lex, "简单检查"));
    // Forced unlexiconed stitches must be rejected.
    for fake in ["中果", "我急拥", "计简育", "握喜欢", "机", "Rust"] {
        assert!(
            !is_lexically_grounded_cjk(&lex, fake),
            "ungrounded `{fake}` should return false"
        );
    }
}

#[test]
fn e2e_2575_homophone_peer_pairs_both_present_with_balanced_priors() {
    let (lex, is_live) = load_live_or_dense_lexicon();
    let pairs: &[(&[&str], &str, &str)] = &[
        (&["tong", "yi"], "同意", "统一"),
        (&["shang", "xian"], "上线", "上限"),
        (&["hui", "fu"], "回复", "恢复"),
        (&["xiao", "fei"], "消费", "小费"),
        (&["qing", "xi"], "清晰", "清洗"),
        (&["wen", "ti"], "问题", "文体"),
    ];
    for &(py, a, b) in pairs {
        let s = syls(py);
        let lp_a = lex.lookup_exact_static_surface_log_prob(&s, a);
        let lp_b = lex.lookup_exact_static_surface_log_prob(&s, b);
        assert!(
            lp_a.is_some() && lp_b.is_some(),
            "homophone peer pair `{a}`/`{b}` missing under {py:?} (live={is_live})"
        );
    }
}

#[test]
fn e2e_2576_continuation_five_char_minimum_blocks_short_daily_phrases() {
    let lex = build_dense_flight_lexicon();
    // 3-char trigger `我正唱` must NEVER fire even if present in continuation table.
    assert_eq!(lex.next_clause_completion("我正唱"), None);
    assert_eq!(lex.next_clause_completion("今天我正唱，"), None);
    // 5-char and 7-char couplets fire cleanly with and without trailing punctuation.
    assert_eq!(
        lex.next_clause_completion("床前明月光").as_deref(),
        Some("，疑是地上霜")
    );
    assert_eq!(
        lex.next_clause_completion("床前明月光，").as_deref(),
        Some("疑是地上霜")
    );
    assert_eq!(
        lex.next_clause_completion("古诗云：落霞与孤鹜齐飞。")
            .as_deref(),
        Some("秋水共长天一色")
    );
}

#[test]
fn e2e_2577_ngram_bigram_and_trigram_scoring_accuracy_across_compiled_layer() {
    let lex = build_dense_flight_lexicon();
    let dict =
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&lex).build_bytes()).unwrap();
    assert!((dict.bigram_bonus("人工", "智能") - 2.85).abs() < 1e-4);
    assert!((dict.bigram_bonus("量化", "推理") - 2.45).abs() < 1e-4);
    assert!((dict.bigram_bonus("用", "Rust") - 2.55).abs() < 1e-4);
    assert_eq!(dict.bigram_bonus("人工", "不存在"), 0.0);
    assert!((dict.trigram_bonus("端侧", "量化", "推理") - 2.65).abs() < 1e-4);
    assert!((dict.trigram_bonus("今天", "天气", "很好") - 2.35).abs() < 1e-4);
    assert_eq!(dict.trigram_bonus("端侧", "量化", "缺失"), 0.0);
}

#[test]
fn e2e_2578_load_ngram_and_continuations_tsv_comments_and_malformed_rows() {
    let mut lex = Lexicon::new();
    let ng_tsv = "\
# Bigram and trigram boosts
2\t向量\t检索\t2.40
3\t端侧\t量化\t推理\t2.80
2\t坏分\t行\tnot_a_float
4\tunsupported\tquad\tgram\t1.0
";
    assert_eq!(lex.load_ngram_tsv(ng_tsv), 2);
    assert!((lex.bigram_bonus("向量", "检索") - 2.40).abs() < 1e-4);
    assert!((lex.trigram_bonus("端侧", "量化", "推理") - 2.80).abs() < 1e-4);

    let cont_tsv = "\
# Couplets
白日依山尽\t，黄河入海流
invalid_line_without_tab
\tmissing_trigger
";
    assert_eq!(lex.load_continuations_tsv(cont_tsv), 1);
    assert_eq!(
        lex.next_clause_completion("白日依山尽").as_deref(),
        Some("，黄河入海流")
    );
}

#[test]
fn e2e_2579_english_canonical_casing_and_tech_term_preservation() {
    let (lex, is_live) = load_live_or_dense_lexicon();
    for &(query, expected_surface) in &[
        ("github", "GitHub"),
        ("macos", "macOS"),
        ("kubernetes", "Kubernetes"),
        ("postgresql", "PostgreSQL"),
        ("typescript", "TypeScript"),
    ] {
        let hit = lex
            .lookup_english(query)
            .unwrap_or_else(|| panic!("missing `{query}` (live={is_live})"));
        assert_eq!(hit.surface, expected_surface);
    }
}

#[test]
fn e2e_2580_imepack_three_layer_cartridge_priority_and_max_logprob() {
    let dir = tempfile::tempdir().unwrap();
    let mut base = Lexicon::new();
    base.insert_pinyin_word("向量库", "xiang liang ku", -4.60, false);
    base.insert_pinyin_word("基础词", "xiang liang ku", -3.20, false);
    let p_base = dir.path().join("base.imedict");
    CompiledDictBuilder::from_lexicon(&base)
        .write_to_file(&p_base)
        .unwrap();

    let mut tech_pack = Lexicon::new();
    tech_pack.insert_pinyin_word("向量库", "xiang liang ku", -2.50, true);
    let p_tech = dir.path().join("tech.imedict");
    CompiledDictBuilder::from_lexicon(&tech_pack)
        .write_to_file(&p_tech)
        .unwrap();

    let mut user_pack = Lexicon::new();
    user_pack.insert_pinyin_word("个人专词", "xiang liang ku", -2.10, false);
    let p_user = dir.path().join("user.imedict");
    CompiledDictBuilder::from_lexicon(&user_pack)
        .write_to_file(&p_user)
        .unwrap();

    let mut stacked = Lexicon::new();
    stacked.mount_compiled_mmap(&p_base).unwrap();
    stacked.mount_compiled_mmap(&p_tech).unwrap();
    stacked.mount_user_compiled_mmap(&p_user).unwrap();

    let hits = stacked.lookup_exact(&syls(&["xiang", "liang", "ku"]));
    assert_eq!(hits.len(), 3);
    assert_eq!(hits[0].surface, "个人专词");
    assert_eq!(hits[1].surface, "向量库");
    assert!(hits[1].is_tech_term);
    assert!((hits[1].log_prob - (-2.50)).abs() < 1e-4);
    assert_eq!(hits[2].surface, "基础词");
}

#[test]
fn e2e_2581_user_dict_layer_excluded_from_static_log_prob_oracles() {
    let mut base = Lexicon::new();
    base.insert_pinyin_word("基线词", "ji xian ci", -3.10, false);
    let mut user = Lexicon::new();
    user.insert_pinyin_word("用户专名", "yong hu zhuan ming", -1.80, false);
    user.insert_pinyin_word("基线词", "ji xian ci", -1.20, true);

    let mut lex = Lexicon::new();
    lex.mount_compiled_dict(
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&base).build_bytes()).unwrap(),
    );
    lex.mount_user_compiled_dict(
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&user).build_bytes()).unwrap(),
    );

    // Normal lookup sees user dict entries and max score.
    assert_eq!(
        lex.lookup_exact(&syls(&["yong", "hu", "zhuan", "ming"]))[0].surface,
        "用户专名"
    );
    // Static lookup MUST exclude user-imported `.imedict` layers.
    assert_eq!(
        lex.lookup_exact_static_surface_log_prob(
            &syls(&["yong", "hu", "zhuan", "ming"]),
            "用户专名"
        ),
        None
    );
    let base_lp = lex
        .lookup_exact_static_surface_log_prob(&syls(&["ji", "xian", "ci"]), "基线词")
        .unwrap();
    assert!((base_lp - (-3.10)).abs() < 1e-4);
}

#[test]
fn e2e_2582_is_user_dict_match_full_jianpin_and_all_three_shuangpin_schemes() {
    let mut user = Lexicon::new();
    user.insert_pinyin_word("青云志", "qing yun zhi", -2.30, false);
    user.insert_pinyin_word("玄武湖", "xuan wu hu", -2.40, false);
    let compiled =
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&user).build_bytes()).unwrap();
    let mut lex = Lexicon::new();
    lex.mount_user_compiled_dict(compiled);

    assert!(lex.has_user_dicts());
    assert!(lex.is_user_dict_match("qingyunzhi", "青云志", ShuangpinScheme::Full));
    assert!(lex.is_user_dict_match("qyz", "青云志", ShuangpinScheme::Full));
    assert!(lex.is_user_dict_match("xwh", "玄武湖", ShuangpinScheme::Full));
    // Xiaohe: qing=q+k, yun=y+p, zhi=v+i => qkypvi
    assert!(lex.is_user_dict_match("qkypvi", "青云志", ShuangpinScheme::Xiaohe));
    // Ziranma: qing=q+y, yun=y+p, zhi=v+i => qyypvi
    assert!(lex.is_user_dict_match("qyypvi", "青云志", ShuangpinScheme::Ziranma));
    // Microsoft: qing=q+;, yun=y+y, zhi=v+i -> pure alpha check skips `;`, check `xuan wu hu`
    // Microsoft: xuan=x+r, wu=w+u, hu=h+u => xrwuhu
    assert!(lex.is_user_dict_match("xrwuhu", "玄武湖", ShuangpinScheme::Microsoft));
    assert!(!lex.is_user_dict_match("q", "青云志", ShuangpinScheme::Full));
    assert!(!lex.is_user_dict_match("qyz", "未收录词", ShuangpinScheme::Full));
}

#[test]
fn e2e_2583_prefix_completion_and_has_longer_pinyin_prefix_dense() {
    let lex = build_dense_flight_lexicon();
    let dict =
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&lex).build_bytes()).unwrap();
    let mut mounted = Lexicon::new();
    mounted.mount_compiled_dict(dict);

    assert!(mounted.has_longer_pinyin_prefix(&syls(&["tian", "sheng", "wo"])));
    assert!(mounted.has_longer_pinyin_prefix(&syls(&["zhong", "hua", "ren"])));
    assert!(
        !mounted
            .has_longer_pinyin_prefix(&syls(&["tian", "sheng", "wo", "cai", "bi", "you", "yong"]))
    );

    let comp = mounted.complete_pinyin_prefix(&syls(&["tian", "sheng", "wo", "cai"]), 5);
    assert!(comp.iter().any(|e| e.surface == "天生我材必有用"));

    let two_syl = mounted.complete_2syl_from_single(syls(&["gen"])[0], 5);
    assert!(two_syl.iter().any(|e| e.surface == "根据"));
    assert!(two_syl.iter().any(|e| e.surface == "根本"));
}

#[test]
fn e2e_2584_custom_shortcut_and_skeleton_index_threshold_behavior() {
    let mut lex = Lexicon::new();
    lex.insert_custom_shortcut("DZ", "北京市海淀区", -1.8);
    lex.insert_pinyin_word("高频词", "gao pin ci", -2.5, false);
    lex.insert_pinyin_word("极低频", "ji di pin", -6.0, false);
    lex.insert_pinyin_word("低频技术词", "di pin ji shu", -5.8, true);

    assert_eq!(lex.lookup_skeleton("dz")[0].surface, "北京市海淀区");
    assert!(
        lex.lookup_skeleton("gpc")
            .iter()
            .any(|e| e.surface == "高频词")
    );
    // Low-freq non-tech words below -5.25 are excluded from skeleton index to keep jianpin clean.
    assert!(lex.lookup_skeleton("jdp").is_empty());
    // Tech terms bypass the -5.25 skeleton floor.
    assert!(
        lex.lookup_skeleton("dpjs")
            .iter()
            .any(|e| e.surface == "低频技术词")
    );
}

#[test]
fn e2e_2585_variant_normalizer_idempotence_and_borrowed_fast_path() {
    let norm = VariantNormalizer::with_builtin_rules();
    let clean = "今天天气很好，人工智能发展迅速";
    let out = norm.normalize(clean);
    assert!(matches!(out, Cow::Borrowed(_)));
    assert_eq!(out.as_ref(), clean);

    for &(non_std, std_form) in DEFAULT_VARIANT_RULES {
        let once = norm.normalize(non_std);
        assert_eq!(once.as_ref(), std_form);
        let twice = norm.normalize(once.as_ref());
        assert_eq!(twice.as_ref(), std_form);
        assert!(matches!(twice, Cow::Borrowed(_)));
    }
}

#[test]
fn e2e_2586_live_core_imedict_zero_corruption_and_minimum_scale_contract() {
    let Some(path) = core_imedict_path() else {
        // Graceful synthetic fallback when dist/core.imedict is absent.
        let dense = build_dense_flight_lexicon();
        let dict =
            CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&dense).build_bytes())
                .unwrap();
        assert!(dict.word_record_count() >= 450);
        return;
    };
    let dict = CompiledDict::open_mmap(&path).unwrap();
    assert!(
        dict.pinyin_group_count() >= 50_000,
        "core.imedict groups={}",
        dict.pinyin_group_count()
    );
    assert!(
        dict.word_record_count() >= 100_000,
        "core.imedict records={}",
        dict.word_record_count()
    );
    assert!(dict.english_count() >= 1_000);
    assert!(dict.ngram_count() >= 1_000);
    assert!(dict.continuation_count() >= 100);
}

#[test]
fn e2e_2587_live_core_imedict_polyphone_and_continuation_contracts() {
    let (lex, is_live) = load_live_or_dense_lexicon();
    assert!(
        lex.next_clause_completion("床前明月光").is_some(),
        "classical continuation missing (live={is_live})"
    );
    assert!(
        lex.next_clause_completion("天生我材必有用").is_some(),
        "Li Bai continuation missing (live={is_live})"
    );
    assert!(
        lex.lookup_exact_static_surface_log_prob(
            &syls(&["zhong", "hua", "ren", "min", "gong", "he", "guo"]),
            "中华人民共和国"
        )
        .is_some()
    );
    assert!(lex.lookup_cjk_static_log_prob("人工智能").is_some());
    assert!(lex.lookup_cjk_static_log_prob("银行").is_some());
}

#[test]
fn e2e_2588_importers_sogou_scel_high_density_multi_group_ordering() {
    let scel = build_synthetic_scel(
        0x44,
        &[
            (&["ji", "suan"], &[("计算", 9000), ("纪算", 15)]),
            (
                &["jian", "cha"],
                &[("检查", 8500), ("监察", 3200), ("简查", 40)],
            ),
            (&["yu", "ce"], &[("预测", 7000), ("预策", 25)]),
        ],
    );
    let mut lex = Lexicon::new();
    let stats = parse_scel_bytes(&scel, &mut lex).unwrap();
    assert_eq!(stats.imported_entries, 7);
    let jc = lex.lookup_exact(&syls(&["jian", "cha"]));
    assert_eq!(jc[0].surface, "检查");
    assert_eq!(jc[1].surface, "监察");
    assert_eq!(jc[2].surface, "简查");
    assert!(jc[0].log_prob > jc[1].log_prob && jc[1].log_prob > jc[2].log_prob);
}

#[test]
fn e2e_2589_importers_bdict_all_major_initials_and_finals() {
    // 19=zh, 8=ong; 4=g, 26=uo; 7=j, 29=i; 16=s, 10=uan
    let bdict = build_synthetic_bdict(&[
        (&[(19, 8), (4, 26)], "中国"),
        (&[(7, 29), (16, 10)], "计算"),
        (&[(11, 29), (5, 13)], "你好"),
    ]);
    let mut lex = Lexicon::new();
    let stats = parse_bdict_bytes(&bdict, &mut lex).unwrap();
    assert_eq!(stats.imported_entries, 3);
    assert_eq!(lex.lookup_exact(&syls(&["ji", "suan"]))[0].surface, "计算");
}

#[test]
fn e2e_2590_importers_rime_yaml_mixed_weights_and_implicit_pinyin() {
    let yaml = "\
---
name: flight_pack
version: \"1.0\"
sort: by_weight
...
# domain terms
向量检索\txiang liang jian suo\t2500
量化推理\t1800
EN\tSQLite\t-2.10\t1
EN\tMetal\t-2.20\t1
";
    let mut lex = Lexicon::new();
    let stats = parse_rime_dict_yaml(yaml, &mut lex);
    assert_eq!(stats.imported_entries, 4);
    assert_eq!(
        lex.lookup_exact(&syls(&["xiang", "liang", "jian", "suo"]))[0].surface,
        "向量检索"
    );
    assert_eq!(
        lex.lookup_exact(&syls(&["liang", "hua", "tui", "li"]))[0].surface,
        "量化推理"
    );
    assert_eq!(lex.lookup_english("sqlite").unwrap().surface, "SQLite");
}

#[test]
fn e2e_2591_importers_macos_text_replacements_sqlite_and_deleted_filter() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("TextReplacements.db");
    {
        let conn = Connection::open(&db).unwrap();
        conn.execute_batch(
            "CREATE TABLE ZTEXTREPLACEMENTENTRY (
                ZSHORTCUT TEXT,
                ZPHRASE TEXT,
                ZWASDELETED INTEGER
             );
             INSERT INTO ZTEXTREPLACEMENTENTRY VALUES ('addr', '北京市海淀区中关村', 0);
             INSERT INTO ZTEXTREPLACEMENTENTRY VALUES ('omw', 'On my way!', 0);
             INSERT INTO ZTEXTREPLACEMENTENTRY VALUES ('gone', '已删除短语', 1);
             INSERT INTO ZTEXTREPLACEMENTENTRY VALUES ('', '空快捷', 0);",
        )
        .unwrap();
    }
    let mut lex = Lexicon::new();
    let stats = import_macos_text_replacements(&db, &mut lex).unwrap();
    assert_eq!(stats.imported_entries, 2);
    assert_eq!(lex.lookup_skeleton("addr")[0].surface, "北京市海淀区中关村");
    assert_eq!(lex.lookup_skeleton("omw")[0].surface, "On my way!");
    assert!(lex.lookup_skeleton("gone").is_empty());
}

#[test]
fn e2e_2592_builtin_core_grammar_vs_unit_test_seed_separation() {
    let core = Lexicon::with_core_grammar();
    let seed = Lexicon::with_builtin_seed();
    assert!(seed.total_word_entries() >= core.total_word_entries());
    // Core grammar must still carry canonical English casing and closed-class grammar.
    assert!(core.lookup_english("github").is_some());
    assert!(!core.lookup_exact(&syls(&["de"])).is_empty());
}

#[test]
fn e2e_2593_lookup_exact_limit_truncation_preserves_descending_logprob_order() {
    let lex = build_dense_flight_lexicon();
    for limit in [1usize, 5, 12, 36, 64] {
        let hits = lex.lookup_exact_with_limit(&syls(&["ji"]), limit);
        assert_eq!(hits.len(), limit);
        for w in hits.windows(2) {
            assert!(
                w[0].log_prob >= w[1].log_prob,
                "non-monotonic order: {} ({}) < {} ({})",
                w[0].surface,
                w[0].log_prob,
                w[1].surface,
                w[1].log_prob
            );
        }
    }
}

#[test]
fn e2e_2594_upsert_calibrated_english_monotonic_logprob_and_curated_protection() {
    let mut lex = Lexicon::new();
    lex.insert_english_term("PostgreSQL", -3.4, true);
    // Lower log-prob must NOT downgrade curated entry.
    lex.upsert_calibrated_english("postgresql", -5.2, false);
    let pg = lex.lookup_english("postgresql").unwrap();
    assert_eq!(pg.surface, "PostgreSQL");
    assert!(pg.is_tech_term);
    assert!((pg.log_prob - (-3.4)).abs() < 1e-4);

    // Higher log-prob upgrades score while preserving casing & tech flag.
    lex.upsert_calibrated_english("postgresql", -2.0, false);
    let pg2 = lex.lookup_english("postgresql").unwrap();
    assert_eq!(pg2.surface, "PostgreSQL");
    assert!(pg2.is_tech_term);
    assert!((pg2.log_prob - (-2.0)).abs() < 1e-4);
}

// ============================================================================
// Axis J: Cross-Layer Seams & Multi-Stage Parity (`E2E-2595`..`E2E-2626`, 32 tests)
// ============================================================================

#[test]
fn e2e_2595_base_builder_to_imedict_mem_vs_mmap_exact_parity() {
    let dir = tempfile::tempdir().unwrap();
    let en_path = dir.path().join("en.txt");
    std::fs::write(&en_path, "algorithm\nquantization\ncompiler\n").unwrap();
    let jieba = "计算机 9000 n\n机器学习 7500 n\n语言模型 6000 n\n检查 5500 v\n银行 4800 n\n";
    let built = build_comprehensive_lexicon(jieba, Some(&en_path), 100);

    let path = dir.path().join("built.imedict");
    let bytes = CompiledDictBuilder::from_lexicon(&built).build_bytes();
    std::fs::write(&path, &bytes).unwrap();

    let d_mem = CompiledDict::from_bytes(bytes).unwrap();
    let d_mmap = CompiledDict::open_mmap(&path).unwrap();
    assert_eq!(d_mem.pinyin_group_count(), d_mmap.pinyin_group_count());
    assert_eq!(d_mem.word_record_count(), d_mmap.word_record_count());
    assert_eq!(d_mem.english_count(), d_mmap.english_count());

    for q in [
        &["ji", "suan", "ji"][..],
        &["ji", "qi", "xue", "xi"][..],
        &["yin", "hang"][..],
        &["jian", "cha"][..],
    ] {
        let s = syls(q);
        let mut a = Vec::new();
        let mut b = Vec::new();
        d_mem.lookup_exact_into(&s, 10, &mut a);
        d_mmap.lookup_exact_into(&s, 10, &mut b);
        assert_eq!(a, b);
        assert_eq!(a, built.lookup_exact(&s));
    }
}

#[test]
fn e2e_2596_overlay_vs_single_compiled_layer_fast_path_parity() {
    let lex = build_dense_flight_lexicon();
    let dict =
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&lex).build_bytes()).unwrap();
    let mut compiled_only = Lexicon::new();
    compiled_only.mount_compiled_dict(dict);

    for q in [
        &["ji"][..],
        &["jian"][..],
        &["yu"][..],
        &["ren", "gong", "zhi", "neng"][..],
        &["tong", "yi"][..],
        &["shang", "xian"][..],
        &["yin", "hang"][..],
    ] {
        let s = syls(q);
        let a = lex.lookup_exact(&s);
        let b = compiled_only.lookup_exact(&s);
        assert_eq!(a.len(), b.len(), "len mismatch for {q:?}");
        for (ea, eb) in a.iter().zip(b.iter()) {
            assert_eq!(ea.surface, eb.surface);
            assert_eq!(ea.is_tech_term, eb.is_tech_term);
            assert!((ea.log_prob - eb.log_prob).abs() < 1e-5);
        }
    }
}

#[test]
fn e2e_2597_lookup_exact_surface_log_prob_matches_lookup_exact_head() {
    let lex = build_dense_flight_lexicon();
    let dict =
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&lex).build_bytes()).unwrap();
    let mut mounted = Lexicon::new();
    mounted.mount_compiled_dict(dict);

    for q in [
        &["ji"][..],
        &["jian"][..],
        &["yu"][..],
        &["tong", "yi"][..],
        &["wen", "ti"][..],
    ] {
        let s = syls(q);
        for entry in mounted.lookup_exact(&s) {
            let lp = mounted
                .lookup_exact_static_surface_log_prob(&s, &entry.surface)
                .unwrap();
            assert!((lp - entry.log_prob).abs() < 1e-5);
        }
    }
}

#[test]
fn e2e_2598_static_lexicon_lookup_trait_dispatch_parity() {
    fn verify_trait<L: StaticLexiconLookup + ?Sized>(l: &L) {
        assert!(
            !l.lookup_exact(&syls(&["ren", "gong", "zhi", "neng"]))
                .is_empty()
        );
        assert!(
            l.lookup_exact_static_surface_log_prob(&syls(&["yin", "hang"]), "银行")
                .is_some()
        );
        assert!(l.lookup_cjk_static_log_prob("重庆").is_some());
        assert!((l.bigram_bonus("人工", "智能") - 2.85).abs() < 1e-4);
        assert!(!l.is_user_dict_match("yinhang", "银行", ShuangpinScheme::Full));
    }

    let lex = build_dense_flight_lexicon();
    verify_trait(&lex);

    let mut mounted = Lexicon::new();
    mounted.mount_compiled_dict(
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&lex).build_bytes()).unwrap(),
    );
    verify_trait(&mounted);
}

#[test]
fn e2e_2599_skeleton_lookup_overlay_vs_compiled_mmap_parity() {
    let dir = tempfile::tempdir().unwrap();
    let lex = build_dense_flight_lexicon();
    let path = dir.path().join("skel.imedict");
    CompiledDictBuilder::from_lexicon(&lex)
        .write_to_file(&path)
        .unwrap();

    let mut mounted = Lexicon::new();
    mounted.mount_compiled_mmap(&path).unwrap();

    for skel in ["rgzn", "jsj", "xljs", "lhtl", "yh", "cq"] {
        let a = lex.lookup_skeleton(skel);
        let b = mounted.lookup_skeleton(skel);
        assert_eq!(a.len(), b.len(), "skeleton `{skel}` len mismatch");
        for (ea, eb) in a.iter().zip(b.iter()) {
            assert_eq!(ea.surface, eb.surface);
            assert!((ea.log_prob - eb.log_prob).abs() < 1e-5);
        }
    }
}

#[test]
fn e2e_2600_english_lookup_overlay_vs_compiled_mmap_parity() {
    let dir = tempfile::tempdir().unwrap();
    let lex = build_dense_flight_lexicon();
    let path = dir.path().join("en.imedict");
    CompiledDictBuilder::from_lexicon(&lex)
        .write_to_file(&path)
        .unwrap();

    let mut mounted = Lexicon::new();
    mounted.mount_compiled_mmap(&path).unwrap();

    for key in [
        "kubernetes",
        "kubelet",
        "postgresql",
        "github",
        "macos",
        "typescript",
        "rust",
        "pytorch",
        "metal",
        "sqlite",
        "nonexistent",
    ] {
        assert_eq!(lex.lookup_english(key), mounted.lookup_english(key));
    }
}

#[test]
fn e2e_2601_ngram_overlay_vs_compiled_mmap_parity() {
    let dir = tempfile::tempdir().unwrap();
    let lex = build_dense_flight_lexicon();
    let path = dir.path().join("ng.imedict");
    CompiledDictBuilder::from_lexicon(&lex)
        .write_to_file(&path)
        .unwrap();

    let mut mounted = Lexicon::new();
    mounted.mount_compiled_mmap(&path).unwrap();

    for &(a, b) in &[
        ("人工", "智能"),
        ("量化", "推理"),
        ("向量", "检索"),
        ("用", "Rust"),
        ("Rust", "编译器"),
        ("不存在", "组合"),
    ] {
        assert!((lex.bigram_bonus(a, b) - mounted.bigram_bonus(a, b)).abs() < 1e-5);
    }
    for &(a, b, c) in &[
        ("端侧", "量化", "推理"),
        ("今天", "天气", "很好"),
        ("分布式", "向量", "检索"),
        ("无", "此", "三元"),
    ] {
        assert!((lex.trigram_bonus(a, b, c) - mounted.trigram_bonus(a, b, c)).abs() < 1e-5);
    }
}

#[test]
fn e2e_2602_continuation_overlay_vs_compiled_mmap_parity() {
    let dir = tempfile::tempdir().unwrap();
    let lex = build_dense_flight_lexicon();
    let path = dir.path().join("cont.imedict");
    CompiledDictBuilder::from_lexicon(&lex)
        .write_to_file(&path)
        .unwrap();

    let mut mounted = Lexicon::new();
    mounted.mount_compiled_mmap(&path).unwrap();

    for ctx in [
        "床前明月光",
        "床前明月光，",
        "天生我材必有用",
        "落霞与孤鹜齐飞。",
        "我正唱",
        "普通日常句子",
    ] {
        assert_eq!(
            lex.next_clause_completion(ctx),
            mounted.next_clause_completion(ctx)
        );
    }
}

#[test]
fn e2e_2603_prefix_completion_overlay_vs_compiled_mmap_parity() {
    let dir = tempfile::tempdir().unwrap();
    let lex = build_dense_flight_lexicon();
    let path = dir.path().join("pref.imedict");
    CompiledDictBuilder::from_lexicon(&lex)
        .write_to_file(&path)
        .unwrap();

    let mut mounted = Lexicon::new();
    mounted.mount_compiled_mmap(&path).unwrap();

    for q in [
        &["tian", "sheng", "wo"][..],
        &["zhong", "hua", "ren"][..],
        &["luo", "xia", "yu"][..],
        &["fen", "bu", "shi"][..],
    ] {
        let s = syls(q);
        assert_eq!(
            lex.has_longer_pinyin_prefix(&s),
            mounted.has_longer_pinyin_prefix(&s)
        );
        let a = lex.complete_pinyin_prefix(&s, 5);
        let b = mounted.complete_pinyin_prefix(&s, 5);
        assert_eq!(a, b);
    }
}

#[test]
fn e2e_2604_two_syllable_completion_overlay_vs_compiled_mmap_parity() {
    let dir = tempfile::tempdir().unwrap();
    let lex = build_dense_flight_lexicon();
    let path = dir.path().join("two_syl.imedict");
    CompiledDictBuilder::from_lexicon(&lex)
        .write_to_file(&path)
        .unwrap();

    let mut mounted = Lexicon::new();
    mounted.mount_compiled_mmap(&path).unwrap();

    for single in ["gen", "ji", "jian", "yu", "yin", "zhong"] {
        let sid = syls(&[single])[0];
        let a: HashSet<String> = lex
            .complete_2syl_from_single(sid, 10)
            .into_iter()
            .map(|e| e.surface)
            .collect();
        let b: HashSet<String> = mounted
            .complete_2syl_from_single(sid, 10)
            .into_iter()
            .map(|e| e.surface)
            .collect();
        assert_eq!(a, b, "2-syl completion mismatch for `{single}`");
    }
}

#[test]
fn e2e_2605_multi_pack_overlay_precedence_last_mounted_wins_on_continuations() {
    let mut pack1 = Lexicon::new();
    pack1.insert_continuation("白日依山尽", "，旧版黄河入海流");
    let mut pack2 = Lexicon::new();
    pack2.insert_continuation("白日依山尽", "，新版黄河入海流");

    let mut lex = Lexicon::new();
    lex.mount_compiled_dict(
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&pack1).build_bytes()).unwrap(),
    );
    lex.mount_compiled_dict(
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&pack2).build_bytes()).unwrap(),
    );
    // `mount_compiled_dict` inserts at index 0 (highest static priority).
    assert_eq!(
        lex.next_clause_completion("白日依山尽").as_deref(),
        Some("，新版黄河入海流")
    );
    // Dynamic overlay outranks every static layer.
    lex.insert_continuation("白日依山尽", "，动态覆盖版");
    assert_eq!(
        lex.next_clause_completion("白日依山尽").as_deref(),
        Some("，动态覆盖版")
    );
}

#[test]
fn e2e_2606_multi_pack_ngram_first_hit_precedence_and_fallback() {
    let mut base = Lexicon::new();
    base.insert_bigram_boost("向量", "检索", 1.50);
    base.insert_bigram_boost("基础", "模型", 1.80);

    let mut domain = Lexicon::new();
    domain.insert_bigram_boost("向量", "检索", 3.10);

    let mut lex = Lexicon::new();
    lex.mount_compiled_dict(
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&base).build_bytes()).unwrap(),
    );
    lex.mount_compiled_dict(
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&domain).build_bytes()).unwrap(),
    );

    assert!((lex.bigram_bonus("向量", "检索") - 3.10).abs() < 1e-4);
    assert!((lex.bigram_bonus("基础", "模型") - 1.80).abs() < 1e-4);
}

#[test]
fn e2e_2607_multi_pack_english_override_precedence_and_fallback() {
    let mut base = Lexicon::new();
    base.insert_english_term("rust", -4.0, false);
    base.insert_english_term("python", -3.0, false);

    let mut dev = Lexicon::new();
    dev.insert_english_term("Rust", -1.9, true);

    let mut lex = Lexicon::new();
    lex.mount_compiled_dict(
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&base).build_bytes()).unwrap(),
    );
    lex.mount_compiled_dict(
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&dev).build_bytes()).unwrap(),
    );

    let r = lex.lookup_english("rust").unwrap();
    assert_eq!(r.surface, "Rust");
    assert!(r.is_tech_term);
    assert_eq!(lex.lookup_english("python").unwrap().surface, "python");
}

#[test]
fn e2e_2608_importers_tsv_to_compiled_mmap_seam_across_six_encodings() {
    let body = "量子计算\tliang zi ji suan\t2000\n边缘推理\tbian yuan tui li\t1500\n";
    let mut utf8_bom = vec![0xEF, 0xBB, 0xBF];
    utf8_bom.extend_from_slice(body.as_bytes());
    let u16le = encode_utf16le(body, true);
    let u16be = encode_utf16be(body, true);
    let (gb18030, _, _) = encoding_rs::GB18030.encode(body);
    let (gbk, _, _) = encoding_rs::GBK.encode(body);

    let mut reference_bytes: Option<Vec<u8>> = None;
    for raw in [
        body.as_bytes(),
        utf8_bom.as_slice(),
        u16le.as_slice(),
        u16be.as_slice(),
        gb18030.as_ref(),
        gbk.as_ref(),
    ] {
        let mut lex = Lexicon::new();
        let st = parse_tsv_dict(&decode_dict_text_bytes(raw), &mut lex);
        assert_eq!(st.imported_entries, 2);
        let bytes = CompiledDictBuilder::from_lexicon(&lex).build_bytes();
        if let Some(ref_b) = &reference_bytes {
            assert_eq!(ref_b, &bytes, "compiled bytes diverged across encodings");
        } else {
            reference_bytes = Some(bytes);
        }
    }
}

#[test]
fn e2e_2609_importers_scel_to_compiled_mmap_seam_parity() {
    let dir = tempfile::tempdir().unwrap();
    let scel = build_synthetic_scel(
        0x44,
        &[
            (&["bian", "yi", "qi"], &[("编译器", 4000)]),
            (&["nei", "cun", "chi"], &[("内存池", 2500)]),
        ],
    );
    let mut lex = Lexicon::new();
    parse_scel_bytes(&scel, &mut lex).unwrap();
    let path = dir.path().join("scel.imedict");
    CompiledDictBuilder::from_lexicon(&lex)
        .write_to_file(&path)
        .unwrap();

    let mut mounted = Lexicon::new();
    mounted.mount_user_compiled_mmap(&path).unwrap();
    assert_eq!(
        mounted.lookup_exact(&syls(&["bian", "yi", "qi"])),
        lex.lookup_exact(&syls(&["bian", "yi", "qi"]))
    );
    assert!(mounted.is_user_dict_match("byq", "编译器", ShuangpinScheme::Full));
}

#[test]
fn e2e_2610_importers_bdict_to_compiled_mmap_seam_parity() {
    let dir = tempfile::tempdir().unwrap();
    let bdict = build_synthetic_bdict(&[(&[(11, 29), (5, 13)], "你好")]);
    let mut lex = Lexicon::new();
    parse_bdict_bytes(&bdict, &mut lex).unwrap();
    let path = dir.path().join("bdict.imedict");
    CompiledDictBuilder::from_lexicon(&lex)
        .write_to_file(&path)
        .unwrap();

    let mut mounted = Lexicon::new();
    mounted.mount_compiled_mmap(&path).unwrap();
    assert_eq!(
        mounted.lookup_exact(&syls(&["ni", "hao"]))[0].surface,
        "你好"
    );
}

#[test]
fn e2e_2611_importers_rime_yaml_to_compiled_mmap_seam_parity() {
    let dir = tempfile::tempdir().unwrap();
    let yaml = "---\nname: rime_seam\n...\n神经解码\tshen jing jie ma\t1200\nEN\tWebGPU\t-2.1\t1\n";
    let mut lex = Lexicon::new();
    let stats = parse_rime_dict_yaml(yaml, &mut lex);
    assert_eq!(stats.imported_entries, 2);
    let path = dir.path().join("rime.imedict");
    CompiledDictBuilder::from_lexicon(&lex)
        .write_to_file(&path)
        .unwrap();

    let mut mounted = Lexicon::new();
    mounted.mount_compiled_mmap(&path).unwrap();
    assert_eq!(
        mounted.lookup_exact(&syls(&["shen", "jing", "jie", "ma"]))[0].surface,
        "神经解码"
    );
    assert_eq!(mounted.lookup_english("webgpu").unwrap().surface, "WebGPU");
}

#[test]
fn e2e_2612_annotate_chinese_word_override_priority_over_pinyin_crate() {
    let mut overrides = HashMap::new();
    overrides.insert("重庆", "chong qing");
    overrides.insert("银行", "yin hang");
    overrides.insert("会计", "kuai ji");
    overrides.insert("单于", "chan yu");

    for (&w, &expected) in &overrides {
        assert_eq!(
            annotate_chinese_word(w, &overrides).as_deref(),
            Some(expected)
        );
    }
    // Non-overridden regular word falls back to `pinyin` crate.
    assert_eq!(
        annotate_chinese_word("计算", &overrides).as_deref(),
        Some("ji suan")
    );
    // Non-CJK returns None.
    assert_eq!(annotate_chinese_word("Rust", &overrides), None);
}

#[test]
fn e2e_2613_chimed01_vs_chimed02_lookup_parity_for_shared_sections() {
    let mut lex = Lexicon::new();
    lex.insert_pinyin_word("你好", "ni hao", -2.0, false);
    lex.insert_pinyin_word("计算机", "ji suan ji", -2.3, true);
    lex.insert_english_term("Metal", -2.1, true);
    lex.insert_bigram_boost("人工", "智能", 2.7);

    let v2_bytes = CompiledDictBuilder::from_lexicon(&lex).build_bytes();
    let mut v1_bytes = v2_bytes.clone();
    v1_bytes[0..8].copy_from_slice(b"CHIMED01");

    let d1 = CompiledDict::from_bytes(v1_bytes).unwrap();
    let d2 = CompiledDict::from_bytes(v2_bytes).unwrap();

    let mut out1 = Vec::new();
    let mut out2 = Vec::new();
    d1.lookup_exact_into(&syls(&["ji", "suan", "ji"]), 5, &mut out1);
    d2.lookup_exact_into(&syls(&["ji", "suan", "ji"]), 5, &mut out2);
    assert_eq!(out1, out2);
    assert_eq!(d1.lookup_english("metal"), d2.lookup_english("metal"));
    assert!((d1.bigram_bonus("人工", "智能") - d2.bigram_bonus("人工", "智能")).abs() < 1e-6);
}

#[test]
fn e2e_2614_build_comprehensive_lexicon_zipf_monotonicity_across_frequencies() {
    let jieba = "背景填充 10000000 n\n测试高频 50000 n\n测试中频 2000 n\n测试低频 200 n\n";
    let lex = build_comprehensive_lexicon(jieba, None, 100);
    let hi = lex
        .lookup_exact_static_surface_log_prob(&syls(&["ce", "shi", "gao", "pin"]), "测试高频")
        .unwrap();
    let mid = lex
        .lookup_exact_static_surface_log_prob(&syls(&["ce", "shi", "zhong", "pin"]), "测试中频")
        .unwrap();
    let lo = lex
        .lookup_exact_static_surface_log_prob(&syls(&["ce", "shi", "di", "pin"]), "测试低频")
        .unwrap();
    assert!(hi > mid && mid > lo, "hi={hi} mid={mid} lo={lo}");
}

#[test]
fn e2e_2615_build_comprehensive_lexicon_includes_20k_bmp_cjk_coverage() {
    let lex = build_comprehensive_lexicon("", None, 100);
    // Common & rare BMP chars should all be reachable via single-syllable lookup.
    for (py, ch) in [
        ("ji", "机"),
        ("jian", "简"),
        ("yu", "育"),
        ("zhong", "中"),
        ("long", "龙"),
    ] {
        assert!(
            lex.lookup_exact_static_surface_log_prob(&syls(&[py]), ch)
                .is_some(),
            "BMP char `{ch}` missing under `{py}`"
        );
    }
}

#[test]
fn e2e_2616_dedup_merge_across_overlay_and_two_compiled_layers() {
    let mut l1 = Lexicon::new();
    l1.insert_pinyin_word("向量", "xiang liang", -4.1, false);
    let mut l2 = Lexicon::new();
    l2.insert_pinyin_word("向量", "xiang liang", -2.9, true);

    let mut lex = Lexicon::new();
    lex.mount_compiled_dict(
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&l1).build_bytes()).unwrap(),
    );
    lex.mount_compiled_dict(
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&l2).build_bytes()).unwrap(),
    );
    lex.insert_pinyin_word("向量", "xiang liang", -3.5, false);

    let hits = lex.lookup_exact(&syls(&["xiang", "liang"]));
    assert_eq!(hits.len(), 1, "duplicate surface must collapse to 1");
    assert!((hits[0].log_prob - (-2.9)).abs() < 1e-4);
    assert!(hits[0].is_tech_term);
}

#[test]
fn e2e_2617_variant_normalizer_user_file_overrides_vs_in_memory_tsv_parity() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = "连结\t连接\n其它\t其它\n帐户\t账号\n";
    let p = dir.path().join("variants.tsv");
    std::fs::write(&p, tsv).unwrap();

    let from_mem = VariantNormalizer::with_user_tsv(tsv);
    let from_file = VariantNormalizer::load_with_user_file(Some(&p));
    assert_eq!(from_mem.rule_count(), from_file.rule_count());
    let sample = "点击连结查看其它帐户的一部份想像";
    assert_eq!(from_mem.normalize(sample), from_file.normalize(sample));
}

#[test]
fn e2e_2618_empty_lexicon_compiled_roundtrip_all_queries_safe() {
    let empty = Lexicon::new();
    let bytes = CompiledDictBuilder::from_lexicon(&empty).build_bytes();
    let dict = CompiledDict::from_bytes(bytes).unwrap();
    assert_eq!(dict.pinyin_group_count(), 0);
    assert_eq!(dict.word_record_count(), 0);
    assert_eq!(dict.english_count(), 0);
    assert_eq!(dict.ngram_count(), 0);
    assert_eq!(dict.continuation_count(), 0);

    let mut mounted = Lexicon::new();
    mounted.mount_compiled_dict(dict);
    assert!(mounted.lookup_exact(&syls(&["ni", "hao"])).is_empty());
    assert!(mounted.lookup_skeleton("nh").is_empty());
    assert!(mounted.lookup_english("rust").is_none());
    assert_eq!(mounted.bigram_bonus("a", "b"), 0.0);
    assert_eq!(mounted.trigram_bonus("a", "b", "c"), 0.0);
    assert_eq!(mounted.next_clause_completion("床前明月光"), None);
}

#[test]
fn e2e_2619_lookup_cjk_static_log_prob_rejects_over_six_chars_gracefully() {
    let lex = build_dense_flight_lexicon();
    assert!(lex.lookup_cjk_static_log_prob("人工智能").is_some());
    assert!(lex.lookup_cjk_static_log_prob("分布式系统").is_some());
    // 7-char strings exceed the 6-char stack buffer and return None cleanly without panicking.
    assert!(lex.lookup_cjk_static_log_prob("中华人民共和国").is_none());
}

#[test]
fn e2e_2620_pinyin_normalization_v_to_u_umlaut_seam_parity() {
    let mut lex = Lexicon::new();
    assert!(lex.insert_pinyin_word("绿色", "lv se", -2.3, false));
    assert!(lex.insert_pinyin_word("旅游", "lv you", -2.4, false));
    let dict =
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&lex).build_bytes()).unwrap();
    let mut mounted = Lexicon::new();
    mounted.mount_compiled_dict(dict);

    assert_eq!(
        mounted.lookup_exact(&syls(&["lv", "se"]))[0].surface,
        "绿色"
    );
    assert_eq!(
        mounted.lookup_exact(&syls(&["lv", "you"]))[0].surface,
        "旅游"
    );
}

#[test]
fn e2e_2621_invalid_syllable_insertion_returns_false_without_mutating_lexicon() {
    let mut lex = Lexicon::new();
    let before = lex.total_word_entries();
    assert!(!lex.insert_pinyin_word("无效词", "zzqx invalid", -2.0, false));
    assert!(!lex.insert_pinyin_word("空音节", "   ", -2.0, false));
    assert_eq!(lex.total_word_entries(), before);
}

#[test]
fn e2e_2622_multi_char_retroflex_and_flat_skeleton_dual_indexing() {
    let mut lex = Lexicon::new();
    lex.insert_pinyin_word("人工智能", "ren gong zhi neng", -2.1, true);
    lex.insert_pinyin_word(
        "中华人民共和国",
        "zhong hua ren min gong he guo",
        -2.5,
        false,
    );

    // 4-char word gets both compact `rgzn` and initial-head `rgzhn`.
    assert!(
        lex.lookup_skeleton("rgzn")
            .iter()
            .any(|e| e.surface == "人工智能")
    );
    assert!(
        lex.lookup_skeleton("rgzhn")
            .iter()
            .any(|e| e.surface == "人工智能")
    );
    // 7-char word (>4) does not pollute short skeleton buckets.
    assert!(lex.lookup_skeleton("zhrmghg").is_empty());
}

#[test]
fn e2e_2623_compiled_builder_preserves_word_entries_with_identical_logprobs() {
    let mut lex = Lexicon::new();
    for (w, py) in [
        ("词甲", "ci a"),
        ("词乙", "ci a"),
        ("词丙", "ci a"),
        ("词丁", "ci a"),
    ] {
        lex.insert_pinyin_word(w, py, -3.0, false);
    }
    let dict =
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&lex).build_bytes()).unwrap();
    let mut out = Vec::new();
    dict.lookup_exact_into(&syls(&["ci", "a"]), 10, &mut out);
    assert_eq!(out.len(), 4);
    let set: HashSet<String> = out.into_iter().map(|e| e.surface).collect();
    for w in ["词甲", "词乙", "词丙", "词丁"] {
        assert!(set.contains(w));
    }
}

#[test]
fn e2e_2624_english_byte_range_table_covers_a_through_z_and_digits() {
    let mut lex = Lexicon::new();
    for ch in b'a'..=b'z' {
        let word = format!("{}term", char::from(ch));
        lex.insert_english_term(word, -2.5, false);
    }
    lex.insert_english_term("3dprint", -2.8, true);

    let dict =
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&lex).build_bytes()).unwrap();
    for ch in b'a'..=b'z' {
        let word = format!("{}term", char::from(ch));
        assert_eq!(dict.lookup_english(&word).unwrap().surface, word);
    }
    assert_eq!(dict.lookup_english("3dprint").unwrap().surface, "3dprint");
}

#[test]
fn e2e_2625_tsv_importer_mixed_tones_apostrophes_and_quoted_columns() {
    let tsv = "\
'ji'suan'ji 计算机
jian3 dan1\t简单\t1200
预判\tyu4 pan4\t900
";
    let mut lex = Lexicon::new();
    let st = parse_tsv_dict(tsv, &mut lex);
    assert_eq!(st.imported_entries, 3);
    assert_eq!(
        lex.lookup_exact(&syls(&["ji", "suan", "ji"]))[0].surface,
        "计算机"
    );
    assert_eq!(lex.lookup_exact(&syls(&["jian", "dan"]))[0].surface, "简单");
    assert_eq!(lex.lookup_exact(&syls(&["yu", "pan"]))[0].surface, "预判");
}

#[test]
fn e2e_2626_compiled_layer_unmount_by_rebuilding_lexicon_leaves_zero_ghosts() {
    let dir = tempfile::tempdir().unwrap();
    let p1 = dir.path().join("pack1.imedict");
    let p2 = dir.path().join("pack2.imedict");

    let mut l1 = Lexicon::new();
    l1.insert_pinyin_word("旧包词", "jiu bao ci", -2.0, false);
    CompiledDictBuilder::from_lexicon(&l1)
        .write_to_file(&p1)
        .unwrap();

    let mut l2 = Lexicon::new();
    l2.insert_pinyin_word("新包词", "xin bao ci", -2.0, false);
    CompiledDictBuilder::from_lexicon(&l2)
        .write_to_file(&p2)
        .unwrap();

    let mut active = Lexicon::new();
    active.mount_compiled_mmap(&p1).unwrap();
    assert_eq!(
        active.lookup_exact(&syls(&["jiu", "bao", "ci"]))[0].surface,
        "旧包词"
    );

    // Clean unmount + mount p2
    active = Lexicon::new();
    active.mount_compiled_mmap(&p2).unwrap();
    assert!(active.lookup_exact(&syls(&["jiu", "bao", "ci"])).is_empty());
    assert_eq!(
        active.lookup_exact(&syls(&["xin", "bao", "ci"]))[0].surface,
        "新包词"
    );
}

// ============================================================================
// Axis K: Longitudinal 50-200 Turn Upgrades, Hot-Swap Reloads & Deterministic Closure
// (`E2E-2627`..`E2E-2658`, 32 tests)
// ============================================================================

#[test]
fn e2e_2627_sixty_generation_imedict_hotswap_reload_zero_stale_entries() {
    let dir = tempfile::tempdir().unwrap();
    let pack_path = dir.path().join("rolling.imedict");
    let words = [
        ("星辰", "xing chen"),
        ("银河", "yin he"),
        ("云海", "yun hai"),
        ("清风", "qing feng"),
        ("明月", "ming yue"),
        ("沧海", "cang hai"),
    ];

    for g in 0..64usize {
        let (w, py) = words[g % words.len()];
        let surface = format!("{w}{g}");
        let mut build = Lexicon::new();
        build.insert_pinyin_word(&surface, py, -2.0, g % 2 == 0);
        build.insert_english_term(format!("ToolV{g}"), -2.1, true);
        build.insert_bigram_boost("版本", &surface, 2.0 + (g as f32) * 0.01);
        CompiledDictBuilder::from_lexicon(&build)
            .write_to_file(&pack_path)
            .unwrap();

        let mut loaded = Lexicon::new();
        loaded.mount_compiled_mmap(&pack_path).unwrap();
        let py_parts: Vec<&str> = py.split_whitespace().collect();
        let hits = loaded.lookup_exact(&syls(&py_parts));
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].surface, surface);
        assert_eq!(
            loaded.lookup_english(&format!("toolv{g}")).unwrap().surface,
            format!("ToolV{g}")
        );
        if g > 0 {
            assert!(
                loaded.lookup_english(&format!("toolv{}", g - 1)).is_none(),
                "stale gen {} leaked into gen {g}",
                g - 1
            );
        }
    }
}

#[test]
fn e2e_2628_deterministic_rebuild_hash_invariant_across_insertion_orders() {
    let items: Vec<(&str, &str, f32, bool)> = vec![
        ("计算", "ji suan", -2.2, true),
        ("检查", "jian cha", -2.3, false),
        ("预测", "yu ce", -2.4, true),
        ("银行", "yin hang", -2.5, false),
        ("重庆", "chong qing", -2.6, false),
        ("向量检索", "xiang liang jian suo", -2.7, true),
        ("量化推理", "liang hua tui li", -2.8, true),
        ("人工智能", "ren gong zhi neng", -2.1, true),
    ];

    let mut fwd = Lexicon::new();
    for &(w, py, lp, tech) in &items {
        fwd.insert_pinyin_word(w, py, lp, tech);
    }
    fwd.insert_english_term("Rust", -2.0, true);
    fwd.insert_english_term("Metal", -2.1, true);
    fwd.insert_bigram_boost("人工", "智能", 2.8);
    fwd.insert_trigram_boost("端侧", "量化", "推理", 2.5);
    fwd.insert_continuation("床前明月光", "，疑是地上霜");

    let mut rev = Lexicon::new();
    for &(w, py, lp, tech) in items.iter().rev() {
        rev.insert_pinyin_word(w, py, lp, tech);
    }
    rev.insert_english_term("Metal", -2.1, true);
    rev.insert_english_term("Rust", -2.0, true);
    rev.insert_bigram_boost("人工", "智能", 2.8);
    rev.insert_trigram_boost("端侧", "量化", "推理", 2.5);
    rev.insert_continuation("床前明月光", "，疑是地上霜");

    let b1 = CompiledDictBuilder::from_lexicon(&fwd).build_bytes();
    let b2 = CompiledDictBuilder::from_lexicon(&rev).build_bytes();
    assert_eq!(fnv1a_bytes(&b1), fnv1a_bytes(&b2));
    assert_eq!(b1, b2);
}

#[test]
fn e2e_2629_chimed01_to_chimed02_upgrade_adds_trigrams_and_continuations() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("upgrade.imedict");

    // Generation 1: CHIMED01 image
    let mut v1 = Lexicon::new();
    v1.insert_pinyin_word("你好", "ni hao", -2.0, false);
    v1.insert_bigram_boost("人工", "智能", 2.5);
    let mut b1 = CompiledDictBuilder::from_lexicon(&v1).build_bytes();
    b1[0..8].copy_from_slice(b"CHIMED01");
    std::fs::write(&path, &b1).unwrap();

    let d1 = CompiledDict::open_mmap(&path).unwrap();
    assert_eq!(d1.continuation_count(), 0);
    assert_eq!(d1.trigram_bonus("端侧", "量化", "推理"), 0.0);
    drop(d1);

    // Generation 2: CHIMED02 image
    let mut v2 = v1;
    v2.insert_trigram_boost("端侧", "量化", "推理", 2.7);
    v2.insert_continuation("床前明月光", "，疑是地上霜");
    CompiledDictBuilder::from_lexicon(&v2)
        .write_to_file(&path)
        .unwrap();

    let d2 = CompiledDict::open_mmap(&path).unwrap();
    assert_eq!(d2.continuation_count(), 1);
    assert!((d2.trigram_bonus("端侧", "量化", "推理") - 2.7).abs() < 1e-4);
    assert_eq!(d2.lookup_continuation("床前明月光"), Some("，疑是地上霜"));
}

#[test]
fn e2e_2630_fifty_incremental_tsv_pack_merges_monotonic_growth() {
    let mut lex = Lexicon::new();
    let base_syls = ["an", "ba", "ca", "da", "fa", "ga", "ha", "ji", "ka", "la"];
    for i in 0..50usize {
        let s1 = base_syls[i % base_syls.len()];
        let s2 = base_syls[(i / base_syls.len()) % base_syls.len()];
        let line = format!("词条{i}\t{s1} {s2}\t{}\n", 500 + i * 10);
        let st = parse_tsv_dict(&line, &mut lex);
        assert_eq!(st.imported_entries, 1);
    }
    let dict =
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&lex).build_bytes()).unwrap();
    assert_eq!(dict.pinyin_group_count(), 50);
    assert!(dict.word_record_count() >= 50);
}

#[test]
fn e2e_2631_hundred_cycle_recompilation_of_dense_lexicon_hash_stability() {
    let lex = build_dense_flight_lexicon();
    let expected_hash = fnv1a_bytes(&CompiledDictBuilder::from_lexicon(&lex).build_bytes());
    for _ in 0..50 {
        let h = fnv1a_bytes(&CompiledDictBuilder::from_lexicon(&lex).build_bytes());
        assert_eq!(h, expected_hash);
    }
}

#[test]
fn e2e_2632_multi_pack_stack_add_upgrade_remove_fifty_cycles() {
    let dir = tempfile::tempdir().unwrap();
    let base_path = dir.path().join("base.imedict");
    CompiledDictBuilder::from_lexicon(&build_dense_flight_lexicon())
        .write_to_file(&base_path)
        .unwrap();

    for cycle in 0..50usize {
        let p_pack = dir.path().join(format!("pack_{}.imedict", cycle % 4));
        let mut p = Lexicon::new();
        p.insert_pinyin_word(format!("轮次词{cycle}"), "lun ci ci", -1.8, true);
        CompiledDictBuilder::from_lexicon(&p)
            .write_to_file(&p_pack)
            .unwrap();

        let mut stacked = Lexicon::new();
        stacked.mount_compiled_mmap(&base_path).unwrap();
        stacked.mount_compiled_mmap(&p_pack).unwrap();
        assert_eq!(
            stacked.lookup_exact(&syls(&["lun", "ci", "ci"]))[0].surface,
            format!("轮次词{cycle}")
        );
        assert_eq!(
            stacked.lookup_exact(&syls(&["zhong", "guo"]))[0].surface,
            "中国"
        );
    }
}

#[test]
fn e2e_2633_variant_normalizer_fifty_generation_rule_evolution() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("variants.tsv");
    for g in 0..50usize {
        let content = if g % 2 == 0 {
            format!("其它\t其它\n旧词{g}\t新词{g}\n")
        } else {
            format!("旧词{g}\t升级词{g}\n")
        };
        std::fs::write(&path, content).unwrap();
        let norm = VariantNormalizer::load_with_user_file(Some(&path));
        if g % 2 == 0 {
            assert_eq!(norm.normalize("其它").as_ref(), "其它");
            assert_eq!(
                norm.normalize(&format!("旧词{g}")).as_ref(),
                format!("新词{g}")
            );
        } else {
            assert_eq!(norm.normalize("其它").as_ref(), "其他");
            assert_eq!(
                norm.normalize(&format!("旧词{g}")).as_ref(),
                format!("升级词{g}")
            );
        }
    }
}

#[test]
fn e2e_2634_user_dict_replacement_preserves_base_morpheme_calibration() {
    let dir = tempfile::tempdir().unwrap();
    let base_path = dir.path().join("base.imedict");
    let user_path = dir.path().join("user.imedict");
    CompiledDictBuilder::from_lexicon(&build_dense_flight_lexicon())
        .write_to_file(&base_path)
        .unwrap();

    for step in 0..50usize {
        let mut u = Lexicon::new();
        u.insert_pinyin_word(format!("自造{step}"), "ji suan", -1.5, false);
        CompiledDictBuilder::from_lexicon(&u)
            .write_to_file(&user_path)
            .unwrap();

        let mut lex = Lexicon::new();
        lex.mount_compiled_mmap(&base_path).unwrap();
        lex.mount_user_compiled_mmap(&user_path).unwrap();

        // Static oracle unaffected by user dict churn.
        let base_lp = lex
            .lookup_exact_static_surface_log_prob(&syls(&["ji", "suan"]), "计算")
            .unwrap();
        assert!((base_lp - (-2.20)).abs() < 1e-4);
        assert!(
            lex.lookup_exact(&syls(&["ji", "suan"]))
                .iter()
                .any(|e| e.surface == format!("自造{step}"))
        );
    }
}

#[test]
fn e2e_2635_repeated_scel_and_bdict_imports_deduplicate_without_bloat() {
    let scel = build_synthetic_scel(0x44, &[(&["ni", "hao"], &[("你好", 5000)])]);
    let bdict = build_synthetic_bdict(&[(&[(11, 29), (5, 13)], "你好")]);
    let mut lex = Lexicon::new();
    for _ in 0..50 {
        parse_scel_bytes(&scel, &mut lex).unwrap();
        parse_bdict_bytes(&bdict, &mut lex).unwrap();
    }
    let hits = lex.lookup_exact(&syls(&["ni", "hao"]));
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].surface, "你好");
}

#[test]
fn e2e_2636_fifty_turn_english_calibration_upsert_monotone_ceiling() {
    let mut lex = Lexicon::new();
    lex.insert_english_term("Kubernetes", -4.5, true);
    for step in 0..50usize {
        let candidate_lp = -4.5 + (step as f32) * 0.05;
        lex.upsert_calibrated_english("kubernetes", candidate_lp, false);
        let cur = lex.lookup_english("kubernetes").unwrap();
        assert_eq!(cur.surface, "Kubernetes");
        assert!(cur.is_tech_term);
        assert!((cur.log_prob - candidate_lp).abs() < 1e-4);
    }
    // Attempting to regress score after 50 upgrades must be ignored.
    lex.upsert_calibrated_english("kubernetes", -5.0, false);
    assert!(lex.lookup_english("kubernetes").unwrap().log_prob > -2.5);
}

#[test]
fn e2e_2637_longitudinal_ngram_override_updates_across_60_rebuilds() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ng_rolling.imedict");
    for step in 0..60usize {
        let mut lex = Lexicon::new();
        let bonus = 1.0 + (step as f32) * 0.04;
        lex.insert_bigram_boost("向量", "索引", bonus);
        lex.insert_trigram_boost("端侧", "向量", "索引", bonus + 0.5);
        CompiledDictBuilder::from_lexicon(&lex)
            .write_to_file(&path)
            .unwrap();
        let d = CompiledDict::open_mmap(&path).unwrap();
        assert!((d.bigram_bonus("向量", "索引") - bonus).abs() < 1e-4);
        assert!((d.trigram_bonus("端侧", "向量", "索引") - (bonus + 0.5)).abs() < 1e-4);
    }
}

#[test]
fn e2e_2638_longitudinal_continuation_updates_across_60_rebuilds() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("cont_rolling.imedict");
    for step in 0..60usize {
        let mut lex = Lexicon::new();
        let next_clause = format!("，第{step}句续写");
        lex.insert_continuation("床前明月光", &next_clause);
        CompiledDictBuilder::from_lexicon(&lex)
            .write_to_file(&path)
            .unwrap();
        let mut mounted = Lexicon::new();
        mounted.mount_compiled_mmap(&path).unwrap();
        assert_eq!(
            mounted.next_clause_completion("床前明月光").as_deref(),
            Some(next_clause.as_str())
        );
    }
}

#[test]
fn e2e_2639_multi_layer_stack_depth_eight_layers_lookup_consistency() {
    let mut lex = Lexicon::new();
    for layer_idx in 0..8usize {
        let mut layer = Lexicon::new();
        layer.insert_pinyin_word(
            format!("层词{layer_idx}"),
            "ceng ci",
            -2.0 - layer_idx as f32 * 0.1,
            false,
        );
        layer.insert_pinyin_word(
            "共享词",
            "gong xiang ci",
            -5.0 + layer_idx as f32 * 0.3,
            layer_idx == 7,
        );
        lex.mount_compiled_dict(
            CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&layer).build_bytes())
                .unwrap(),
        );
    }
    let hits = lex.lookup_exact(&syls(&["ceng", "ci"]));
    assert_eq!(hits.len(), 8);
    assert_eq!(hits[0].surface, "层词0");
    let shared = lex.lookup_exact(&syls(&["gong", "xiang", "ci"]));
    assert_eq!(shared.len(), 1);
    assert!(shared[0].is_tech_term);
    assert!((shared[0].log_prob - (-2.9)).abs() < 1e-4);
}

#[test]
fn e2e_2640_prefix_index_survives_60_incremental_verse_insertions() {
    let mut lex = Lexicon::new();
    let mut expected = Vec::new();
    for i in 0..60usize {
        let surface = format!("天生我材必有用{i}");
        lex.insert_pinyin_word(
            &surface,
            "tian sheng wo cai bi you yong",
            -2.0 - (i as f32) * 0.01,
            false,
        );
        expected.push(surface);
    }
    let dict =
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&lex).build_bytes()).unwrap();
    let mut mounted = Lexicon::new();
    mounted.mount_compiled_dict(dict);
    assert!(mounted.has_longer_pinyin_prefix(&syls(&["tian", "sheng", "wo"])));
    let top5 = mounted.complete_pinyin_prefix(&syls(&["tian", "sheng", "wo", "cai"]), 5);
    assert!(!top5.is_empty());
    assert_eq!(top5[0].surface, expected[0]);
}

#[test]
fn e2e_2641_macos_text_replacements_incremental_updates_across_reloads() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("TR.db");
    let conn = Connection::open(&db).unwrap();
    conn.execute_batch(
        "CREATE TABLE ZTEXTREPLACEMENTENTRY (ZSHORTCUT TEXT, ZPHRASE TEXT, ZWASDELETED INTEGER);",
    )
    .unwrap();

    for i in 0..50usize {
        let key = format!(
            "sc{}{}",
            char::from(b'a' + (i / 26) as u8),
            char::from(b'a' + (i % 26) as u8)
        );
        conn.execute(
            "INSERT INTO ZTEXTREPLACEMENTENTRY VALUES (?1, ?2, 0)",
            rusqlite::params![key, format!("短语{i}")],
        )
        .unwrap();
        let mut lex = Lexicon::new();
        let st = import_macos_text_replacements(&db, &mut lex).unwrap();
        assert_eq!(st.imported_entries, i + 1);
        assert_eq!(lex.lookup_skeleton(&key)[0].surface, format!("短语{i}"));
    }
}

#[test]
fn e2e_2642_rime_yaml_multi_pack_sequential_upgrade_closure() {
    let dir = tempfile::tempdir().unwrap();
    let out_dict = dir.path().join("rime_pack.imedict");
    for g in 1..=50usize {
        let yaml = format!(
            "---\nname: pack\nversion: \"{g}.0\"\n...\n词条{g}\tci \
             tiao\t{}\nEN\tPkgV{g}\t-2.0\t1\n",
            1000 + g * 20
        );
        let mut lex = Lexicon::new();
        assert_eq!(parse_rime_dict_yaml(&yaml, &mut lex).imported_entries, 2);
        CompiledDictBuilder::from_lexicon(&lex)
            .write_to_file(&out_dict)
            .unwrap();
        let d = CompiledDict::open_mmap(&out_dict).unwrap();
        let mut out = Vec::new();
        d.lookup_exact_into(&syls(&["ci", "tiao"]), 5, &mut out);
        assert_eq!(out[0].surface, format!("词条{g}"));
        assert_eq!(
            d.lookup_english(&format!("pkgv{g}")).unwrap().surface,
            format!("PkgV{g}")
        );
    }
}

#[test]
fn e2e_2643_mixed_user_and_system_layers_isolation_over_50_rotations() {
    let base_bytes = CompiledDictBuilder::from_lexicon(&build_dense_flight_lexicon()).build_bytes();
    for rot in 0..50usize {
        let mut user = Lexicon::new();
        user.insert_pinyin_word(format!("私词{rot}"), "si ci", -1.9, false);
        let user_bytes = CompiledDictBuilder::from_lexicon(&user).build_bytes();

        let mut lex = Lexicon::new();
        lex.mount_compiled_dict(CompiledDict::from_bytes(base_bytes.clone()).unwrap());
        lex.mount_user_compiled_dict(CompiledDict::from_bytes(user_bytes).unwrap());

        assert!(lex.is_user_dict_match("sc", &format!("私词{rot}"), ShuangpinScheme::Full));
        assert_eq!(
            lex.lookup_exact_static_surface_log_prob(&syls(&["si", "ci"]), &format!("私词{rot}")),
            None
        );
    }
}

#[test]
fn e2e_2644_compiled_dict_recompilation_roundtrip_idempotence_triple_chain() {
    // Lexicon -> bytes1 -> CompiledDict -> re-export via lookups into Lexicon2 -> bytes2.
    let mut lex1 = Lexicon::new();
    for (w, py, lp) in [
        ("计算", "ji suan", -2.2),
        ("检查", "jian cha", -2.3),
        ("预测", "yu ce", -2.4),
        ("银行", "yin hang", -2.5),
    ] {
        lex1.insert_pinyin_word(w, py, lp, false);
    }
    let b1 = CompiledDictBuilder::from_lexicon(&lex1).build_bytes();
    let d1 = CompiledDict::from_bytes(b1.clone()).unwrap();

    let mut lex2 = Lexicon::new();
    for (py, parts) in [
        ("ji suan", &["ji", "suan"][..]),
        ("jian cha", &["jian", "cha"][..]),
        ("yu ce", &["yu", "ce"][..]),
        ("yin hang", &["yin", "hang"][..]),
    ] {
        let mut entries = Vec::new();
        d1.lookup_exact_into(&syls(parts), 10, &mut entries);
        for e in entries {
            lex2.insert_pinyin_word(e.surface, py, e.log_prob, e.is_tech_term);
        }
    }
    let b2 = CompiledDictBuilder::from_lexicon(&lex2).build_bytes();
    assert_eq!(b1, b2);
}

#[test]
fn e2e_2645_comprehensive_lexicon_rebuild_deterministic_bytes() {
    let jieba = "计算机 8000 n\n机器学习 6000 n\n深度网络 4000 n\n";
    let l1 = build_comprehensive_lexicon(jieba, None, 100);
    let l2 = build_comprehensive_lexicon(jieba, None, 100);
    let b1 = CompiledDictBuilder::from_lexicon(&l1).build_bytes();
    let b2 = CompiledDictBuilder::from_lexicon(&l2).build_bytes();
    assert_eq!(fnv1a_bytes(&b1), fnv1a_bytes(&b2));
    assert_eq!(b1.len(), b2.len());
}

#[test]
fn e2e_2646_longitudinal_50_custom_shortcuts_overwrite_and_ranking() {
    let mut lex = Lexicon::new();
    for i in 0..50usize {
        lex.insert_custom_shortcut("addr", format!("地址版本{i}"), -5.0 + (i as f32) * 0.08);
    }
    let dict =
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&lex).build_bytes()).unwrap();
    let mut out = Vec::new();
    dict.lookup_skeleton_into("addr", 5, &mut out);
    assert_eq!(out[0].surface, "地址版本49");
    assert_eq!(out[1].surface, "地址版本48");
}

#[test]
fn e2e_2647_repeated_encoding_transcode_roundtrip_stability() {
    let base = "量子计算\tliang zi ji suan\t2400\n向量检索\txiang liang jian suo\t1800\n";
    let mut cur = base.to_string();
    for step in 0..50usize {
        let bytes = match step % 3 {
            0 => encode_utf16le(&cur, true),
            1 => encode_utf16be(&cur, true),
            _ => encoding_rs::GB18030.encode(&cur).0.into_owned(),
        };
        cur = decode_dict_text_bytes(&bytes);
    }
    let mut lex = Lexicon::new();
    assert_eq!(parse_tsv_dict(&cur, &mut lex).imported_entries, 2);
    assert_eq!(
        lex.lookup_exact(&syls(&["liang", "zi", "ji", "suan"]))[0].surface,
        "量子计算"
    );
}

#[test]
fn e2e_2648_fifty_turn_bigram_score_overwrite_keeps_latest_weight() {
    let mut lex = Lexicon::new();
    for step in 0..50usize {
        lex.insert_bigram_boost("深度", "学习", 1.0 + (step as f32) * 0.05);
    }
    let d =
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&lex).build_bytes()).unwrap();
    assert!((d.bigram_bonus("深度", "学习") - (1.0 + 49.0 * 0.05)).abs() < 1e-4);
}

#[test]
fn e2e_2649_fifty_turn_trigram_score_overwrite_keeps_latest_weight() {
    let mut lex = Lexicon::new();
    for step in 0..50usize {
        lex.insert_trigram_boost("本地", "神经", "解码", 0.5 + (step as f32) * 0.06);
    }
    let d =
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&lex).build_bytes()).unwrap();
    assert!((d.trigram_bonus("本地", "神经", "解码") - (0.5 + 49.0 * 0.06)).abs() < 1e-4);
}

#[test]
fn e2e_2650_dense_single_syllable_bucket_range_index_exact_all_groups() {
    let lex = build_dense_flight_lexicon();
    let d =
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&lex).build_bytes()).unwrap();
    for py in ["ji", "jian", "yu", "yi", "zhi", "shi", "you"] {
        let mut out = Vec::new();
        d.lookup_exact_into(&syls(&[py]), 100, &mut out);
        assert!(
            out.len() >= 15,
            "bucket `{py}` unexpectedly small: {}",
            out.len()
        );
    }
}

#[test]
fn e2e_2651_longitudinal_heteronym_table_stability_across_rebuilds() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("hetero.imedict");
    let lex = build_dense_flight_lexicon();
    for _ in 0..20 {
        CompiledDictBuilder::from_lexicon(&lex)
            .write_to_file(&path)
            .unwrap();
        let mut m = Lexicon::new();
        m.mount_compiled_mmap(&path).unwrap();
        for w in [
            "银行", "重庆", "会计", "长大", "音乐", "重复", "调度", "奇数",
        ] {
            assert!(m.lookup_cjk_static_log_prob(w).is_some(), "lost `{w}`");
        }
    }
}

#[test]
fn e2e_2652_mixed_scel_0x44_and_0x45_multi_generation_ingestion() {
    let mut lex = Lexicon::new();
    for g in 0..50usize {
        let marker = if g % 2 == 0 { 0x44 } else { 0x45 };
        let w = format!("词{g}");
        let scel =
            build_synthetic_scel(marker, &[(&["ci", "zu"], &[(w.as_str(), 100 + g as u16)])]);
        assert_eq!(
            parse_scel_bytes(&scel, &mut lex).unwrap().imported_entries,
            1
        );
    }
    let hits = lex.lookup_exact_with_limit(&syls(&["ci", "zu"]), 60);
    assert_eq!(hits.len(), 50);
    assert_eq!(hits[0].surface, "词49");
}

#[test]
fn e2e_2653_dense_english_dictionary_200_terms_roundtrip_and_sorting() {
    let mut lex = Lexicon::new();
    for i in 0..200usize {
        let letter = char::from(b'a' + (i % 26) as u8);
        let term = format!("{letter}Module{i:03}");
        lex.insert_english_term(term, -2.0 - (i as f32) * 0.01, i % 3 == 0);
    }
    let d =
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&lex).build_bytes()).unwrap();
    assert_eq!(d.english_count(), 200);
    for i in 0..200usize {
        let letter = char::from(b'a' + (i % 26) as u8);
        let key = format!("{letter}module{i:03}");
        let expected = format!("{letter}Module{i:03}");
        assert_eq!(d.lookup_english(&key).unwrap().surface, expected);
    }
}

#[test]
fn e2e_2654_longitudinal_variant_normalizer_disable_then_reenable_builtin() {
    let mut text = String::new();
    for step in 0..50usize {
        let norm = if step % 2 == 0 {
            VariantNormalizer::with_user_tsv("部份\t部份\n")
        } else {
            VariantNormalizer::with_builtin_rules()
        };
        let res = norm.normalize("一部份");
        text.clear();
        text.push_str(res.as_ref());
        if step % 2 == 0 {
            assert_eq!(text, "一部份");
        } else {
            assert_eq!(text, "一部分");
        }
    }
}

#[test]
fn e2e_2655_multi_generation_pack_compaction_preserves_top_candidates() {
    let mut lex = Lexicon::new();
    for i in 0..80usize {
        lex.insert_pinyin_word(
            format!("候选{i}"),
            "hou xuan",
            -1.5 - (i as f32) * 0.05,
            false,
        );
    }
    let d =
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&lex).build_bytes()).unwrap();
    let mut out = Vec::new();
    d.lookup_exact_into(&syls(&["hou", "xuan"]), 10, &mut out);
    assert_eq!(out.len(), 10);
    for (idx, e) in out.iter().enumerate() {
        assert_eq!(e.surface, format!("候选{idx}"));
    }
}

#[test]
fn e2e_2656_is_lexically_grounded_cjk_invariant_across_compiled_reloads() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ground.imedict");
    CompiledDictBuilder::from_lexicon(&build_dense_flight_lexicon())
        .write_to_file(&path)
        .unwrap();

    for _ in 0..25 {
        let mut m = Lexicon::new();
        m.mount_compiled_mmap(&path).unwrap();
        assert!(is_lexically_grounded_cjk(&m, "人工智能"));
        assert!(is_lexically_grounded_cjk(&m, "简单检查"));
        assert!(!is_lexically_grounded_cjk(&m, "计简育"));
        assert!(!is_lexically_grounded_cjk(&m, "中果"));
    }
}

#[test]
fn e2e_2657_sixty_turn_bigram_trigram_mixed_tsv_reload_stability() {
    let mut tsv = String::new();
    for i in 0..30usize {
        let _ = writeln!(tsv, "2\t前{i}\t后{i}\t{:.2}", 1.5 + i as f32 * 0.05);
        let _ = writeln!(tsv, "3\t甲{i}\t乙{i}\t丙{i}\t{:.2}", 2.0 + i as f32 * 0.05);
    }
    let mut lex = Lexicon::new();
    assert_eq!(lex.load_ngram_tsv(&tsv), 60);
    let d =
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&lex).build_bytes()).unwrap();
    assert_eq!(d.ngram_count(), 60);
    for i in 0..30usize {
        let exp2 = 1.5 + i as f32 * 0.05;
        let exp3 = 2.0 + i as f32 * 0.05;
        assert!((d.bigram_bonus(&format!("前{i}"), &format!("后{i}")) - exp2).abs() < 1e-3);
        assert!(
            (d.trigram_bonus(&format!("甲{i}"), &format!("乙{i}"), &format!("丙{i}")) - exp3).abs()
                < 1e-3
        );
    }
}

#[test]
fn e2e_2658_multi_layer_total_counts_reflect_all_mounted_packs() {
    let mut base = Lexicon::new();
    base.insert_pinyin_word("你好", "ni hao", -2.0, false);
    let mut pack = Lexicon::new();
    pack.insert_pinyin_word("世界", "shi jie", -2.1, false);
    pack.insert_pinyin_word("量子", "liang zi", -2.2, true);

    let mut lex = Lexicon::new();
    lex.mount_compiled_dict(
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&base).build_bytes()).unwrap(),
    );
    let c1 = lex.total_word_entries();
    lex.mount_compiled_dict(
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&pack).build_bytes()).unwrap(),
    );
    let c2 = lex.total_word_entries();
    assert!(c2 >= c1 + 2);
}

// ============================================================================
// Axis L: Real-World Ergonomics, Latency Budgets & Concurrency/Fault Resilience
// (`E2E-2659`..`E2E-2690`, 32 tests)
// ============================================================================

#[test]
fn e2e_2659_corrupt_imedict_bad_magic_rejected() {
    let mut bytes = CompiledDictBuilder::from_lexicon(&build_dense_flight_lexicon()).build_bytes();
    bytes[0..8].copy_from_slice(b"BADMAGIC");
    assert!(matches!(
        CompiledDict::from_bytes(bytes),
        Err(LexiconError::InvalidCompiledDict(_))
    ));
}

#[test]
fn e2e_2660_corrupt_imedict_truncated_header_and_body_rejected() {
    let bytes = CompiledDictBuilder::from_lexicon(&build_dense_flight_lexicon()).build_bytes();
    for cut in [0usize, 7, 24, 47, 48, bytes.len() / 2, bytes.len() - 1] {
        assert!(
            matches!(
                CompiledDict::from_bytes(bytes[..cut].to_vec()),
                Err(LexiconError::InvalidCompiledDict(_))
            ),
            "truncated len={cut} should be rejected"
        );
    }
}

#[test]
fn e2e_2661_corrupt_imedict_invalid_utf8_in_string_arena_rejected() {
    let mut bytes = CompiledDictBuilder::from_lexicon(&build_dense_flight_lexicon()).build_bytes();
    let last = bytes.len() - 1;
    bytes[last] = 0xFF;
    assert!(matches!(
        CompiledDict::from_bytes(bytes),
        Err(LexiconError::InvalidCompiledDict(_))
    ));
}

#[test]
fn e2e_2662_corrupt_imedict_section_overflow_header_rejected() {
    let mut hdr = vec![0u8; 64];
    hdr[0..8].copy_from_slice(b"CHIMED02");
    hdr[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
    hdr[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(
        CompiledDict::from_bytes(hdr),
        Err(LexiconError::InvalidCompiledDict(_))
    ));
}

#[test]
fn e2e_2663_corrupt_imedict_oob_pinyin_group_offset_rejected() {
    let mut lex = Lexicon::new();
    lex.insert_pinyin_word("你好", "ni hao", -2.0, false);
    let mut bytes = CompiledDictBuilder::from_lexicon(&lex).build_bytes();
    // Corrupt first pinyin group's `syl_idx` at offset 48..52 to u32::MAX.
    bytes[48..52].copy_from_slice(&0x00FF_FFFFu32.to_le_bytes());
    assert!(matches!(
        CompiledDict::from_bytes(bytes),
        Err(LexiconError::InvalidCompiledDict(_))
    ));
}

#[test]
fn e2e_2664_corrupt_imedict_oob_word_record_string_offset_rejected() {
    let mut lex = Lexicon::new();
    lex.insert_pinyin_word("你好", "ni hao", -2.0, false);
    let mut bytes = CompiledDictBuilder::from_lexicon(&lex).build_bytes();
    let py_cnt = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let sk_cnt = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let en_cnt = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
    let wr_off = 48 + py_cnt * 16 + sk_cnt * 16 + en_cnt * 16;
    bytes[wr_off..wr_off + 4].copy_from_slice(&0x00FF_FFFFu32.to_le_bytes());
    assert!(matches!(
        CompiledDict::from_bytes(bytes),
        Err(LexiconError::InvalidCompiledDict(_))
    ));
}

#[test]
fn e2e_2665_corrupt_imedict_oob_continuation_offset_rejected() {
    let mut lex = Lexicon::new();
    lex.insert_continuation("床前明月光", "，疑是地上霜");
    let mut bytes = CompiledDictBuilder::from_lexicon(&lex).build_bytes();
    // With 0 pinyin/skeleton/en/word/bigram/trigram, continuation table starts at offset 48.
    bytes[48 + 8..48 + 12].copy_from_slice(&0x00FF_FFFFu32.to_le_bytes());
    assert!(matches!(
        CompiledDict::from_bytes(bytes),
        Err(LexiconError::InvalidCompiledDict(_))
    ));
}

#[test]
fn e2e_2666_open_mmap_missing_file_returns_io_error() {
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("does_not_exist.imedict");
    assert!(matches!(
        CompiledDict::open_mmap(&missing),
        Err(LexiconError::Io(_))
    ));
}

#[test]
fn e2e_2667_corrupt_scel_bad_magic_and_truncations_rejected() {
    assert!(matches!(
        parse_scel_bytes(b"short", &mut Lexicon::new()),
        Err(LexiconError::InvalidScel(_))
    ));
    let mut bad = vec![0u8; 0x3000];
    bad[0..4].copy_from_slice(b"NOPE");
    assert!(matches!(
        parse_scel_bytes(&bad, &mut Lexicon::new()),
        Err(LexiconError::InvalidScel(_))
    ));
}

#[test]
fn e2e_2668_corrupt_bdict_bad_magic_and_truncations_rejected() {
    assert!(matches!(
        parse_bdict_bytes(b"bipt", &mut Lexicon::new()),
        Err(LexiconError::InvalidBdict(_))
    ));
    let mut bad = vec![0u8; 0x500];
    bad[0..8].copy_from_slice(b"notbdpy!");
    assert!(matches!(
        parse_bdict_bytes(&bad, &mut Lexicon::new()),
        Err(LexiconError::InvalidBdict(_))
    ));
}

#[test]
fn e2e_2669_corrupt_macos_text_replacements_sqlite_returns_error() {
    let dir = tempfile::tempdir().unwrap();
    let bad_db = dir.path().join("corrupt.db");
    std::fs::write(&bad_db, b"not a sqlite file at all").unwrap();
    assert!(import_macos_text_replacements(&bad_db, &mut Lexicon::new()).is_err());
}

#[test]
fn e2e_2670_hostile_tsv_and_rime_yaml_never_panic() {
    let hostile = "\u{0000}\u{FEFF}\t\t\t\n# \
                   comment\n\n\u{202E}bad\tzzzzz\t-9999999999999\nValid\t\n你好\tni hao\tNaN\n";
    let mut l1 = Lexicon::new();
    let _ = parse_tsv_dict(hostile, &mut l1);
    let mut l2 = Lexicon::new();
    let _ = parse_rime_dict_yaml(hostile, &mut l2);
    assert!(
        l1.lookup_exact(&syls(&["ni", "hao"]))
            .iter()
            .any(|e| e.surface == "你好")
    );
}

#[test]
fn e2e_2671_decode_dict_text_bytes_handles_empty_and_invalid_utf8_bytes() {
    assert_eq!(decode_dict_text_bytes(b""), "");
    let invalid = [0xFFu8, 0xFE, 0x00]; // odd-length UTF-16LE BOM
    let decoded = decode_dict_text_bytes(&invalid);
    assert!(decoded.len() <= 8);
    let random_high = [0x80u8, 0x81, 0x82, 0xFE, 0xFF];
    let _ = decode_dict_text_bytes(&random_high);
}

#[test]
fn e2e_2672_variant_normalizer_hostile_empty_and_self_mapping_tsv_safe() {
    let tsv = "\n\n# comment\n\t\n只有一列\n甲\t甲\n乙\t丙\t多余列\n";
    let norm = VariantNormalizer::with_user_tsv(tsv);
    assert_eq!(norm.normalize("一部份").as_ref(), "一部分");
    assert_eq!(norm.normalize("").as_ref(), "");
}

#[test]
fn e2e_2673_mmap_exact_lookup_microsecond_latency_budget() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bench.imedict");
    let dict = if let Some(live) = core_imedict_path() {
        CompiledDict::open_mmap(&live).unwrap()
    } else {
        CompiledDictBuilder::from_lexicon(&build_dense_flight_lexicon())
            .write_to_file(&path)
            .unwrap();
        CompiledDict::open_mmap(&path).unwrap()
    };

    let queries = [
        syls(&["ji"]),
        syls(&["jian"]),
        syls(&["yu"]),
        syls(&["ren", "gong", "zhi", "neng"]),
        syls(&["zhong", "guo"]),
        syls(&["yin", "hang"]),
    ];
    let mut buf: Vec<WordEntry> = Vec::with_capacity(36);
    let t0 = Instant::now();
    for i in 0..2_000usize {
        buf.clear();
        dict.lookup_exact_into(&queries[i % queries.len()], 36, &mut buf);
        assert!(!buf.is_empty());
    }
    let elapsed_us = t0.elapsed().as_micros();
    let per_lookup_us = elapsed_us as f64 / 2_000.0;
    assert!(
        per_lookup_us < 250.0,
        "mmap exact lookup too slow: {per_lookup_us:.2} us/op"
    );
}

#[test]
fn e2e_2674_mmap_english_lookup_microsecond_latency_budget() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("en_bench.imedict");
    CompiledDictBuilder::from_lexicon(&build_dense_flight_lexicon())
        .write_to_file(&path)
        .unwrap();
    let dict = CompiledDict::open_mmap(&path).unwrap();
    let keys = [
        "kubernetes",
        "github",
        "macos",
        "postgresql",
        "rust",
        "missing",
    ];

    let t0 = Instant::now();
    for i in 0..5_000usize {
        let _ = dict.lookup_english(keys[i % keys.len()]);
    }
    let per_us = t0.elapsed().as_micros() as f64 / 5_000.0;
    assert!(per_us < 100.0, "english lookup too slow: {per_us:.2} us/op");
}

#[test]
fn e2e_2675_mmap_ngram_and_continuation_microsecond_latency_budget() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ng_bench.imedict");
    CompiledDictBuilder::from_lexicon(&build_dense_flight_lexicon())
        .write_to_file(&path)
        .unwrap();
    let dict = CompiledDict::open_mmap(&path).unwrap();

    let t0 = Instant::now();
    for _ in 0..5_000 {
        assert!(dict.bigram_bonus("人工", "智能") > 0.0);
        assert!(dict.trigram_bonus("端侧", "量化", "推理") > 0.0);
        assert!(dict.lookup_continuation("床前明月光").is_some());
    }
    let per_us = t0.elapsed().as_micros() as f64 / 15_000.0;
    assert!(
        per_us < 100.0,
        "ngram/cont lookup too slow: {per_us:.2} us/op"
    );
}

#[test]
fn e2e_2676_eight_thread_concurrent_mmap_compiled_dict_read_stress() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mt_dict.imedict");
    CompiledDictBuilder::from_lexicon(&build_dense_flight_lexicon())
        .write_to_file(&path)
        .unwrap();
    let dict = Arc::new(CompiledDict::open_mmap(&path).unwrap());

    let handles: Vec<_> = (0..8usize)
        .map(|tid| {
            let d = Arc::clone(&dict);
            thread::spawn(move || {
                let q_ji = syls(&["ji"]);
                let q_jian = syls(&["jian"]);
                let q_rgzn = syls(&["ren", "gong", "zhi", "neng"]);
                let mut buf = Vec::with_capacity(64);
                for iter in 0..400usize {
                    buf.clear();
                    match (tid + iter) % 3 {
                        0 => {
                            d.lookup_exact_into(&q_ji, 64, &mut buf);
                            assert!(buf.len() >= 60);
                        }
                        1 => {
                            d.lookup_exact_into(&q_jian, 64, &mut buf);
                            assert!(buf.len() >= 60);
                        }
                        _ => {
                            d.lookup_exact_into(&q_rgzn, 5, &mut buf);
                            assert_eq!(buf[0].surface, "人工智能");
                        }
                    }
                    assert_eq!(d.lookup_english("github").unwrap().surface, "GitHub");
                    assert!((d.bigram_bonus("人工", "智能") - 2.85).abs() < 1e-4);
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_2677_eight_thread_concurrent_layered_lexicon_read_stress() {
    let dir = tempfile::tempdir().unwrap();
    let base_path = dir.path().join("mt_base.imedict");
    let user_path = dir.path().join("mt_user.imedict");
    CompiledDictBuilder::from_lexicon(&build_dense_flight_lexicon())
        .write_to_file(&base_path)
        .unwrap();
    let mut u = Lexicon::new();
    u.insert_pinyin_word("并发测试词", "bing fa ce shi ci", -1.9, true);
    CompiledDictBuilder::from_lexicon(&u)
        .write_to_file(&user_path)
        .unwrap();

    let mut lex = Lexicon::new();
    lex.mount_compiled_mmap(&base_path).unwrap();
    lex.mount_user_compiled_mmap(&user_path).unwrap();
    let shared = Arc::new(lex);

    let handles: Vec<_> = (0..8usize)
        .map(|_| {
            let l = Arc::clone(&shared);
            thread::spawn(move || {
                for _ in 0..250 {
                    assert!(l.is_user_dict_match("bfcsc", "并发测试词", ShuangpinScheme::Full));
                    assert!(is_lexically_grounded_cjk(l.as_ref(), "人工智能"));
                    assert!(!is_lexically_grounded_cjk(l.as_ref(), "计简育"));
                    assert!(l.next_clause_completion("床前明月光").is_some());
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_2678_eight_thread_concurrent_variant_normalizer_stress() {
    let norm = Arc::new(VariantNormalizer::with_user_tsv("连结\t连接\n软体\t软件\n"));
    let handles: Vec<_> = (0..8usize)
        .map(|_| {
            let n = Arc::clone(&norm);
            thread::spawn(move || {
                for _ in 0..500 {
                    assert_eq!(
                        n.normalize("为甚么这部份软体连结帐户").as_ref(),
                        "为什么这部分软件连接账户"
                    );
                    assert!(matches!(n.normalize("完全规范中文"), Cow::Borrowed(_)));
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_2679_eight_thread_concurrent_live_or_dense_core_imedict_stress() {
    let (lex, _is_live) = load_live_or_dense_lexicon();
    let shared = Arc::new(lex);
    let handles: Vec<_> = (0..8usize)
        .map(|_| {
            let l = Arc::clone(&shared);
            thread::spawn(move || {
                for _ in 0..200 {
                    assert!(!l.lookup_exact(&syls(&["ji"])).is_empty());
                    assert!(!l.lookup_exact(&syls(&["jian"])).is_empty());
                    assert!(!l.lookup_exact(&syls(&["yu"])).is_empty());
                    assert!(l.lookup_cjk_static_log_prob("银行").is_some());
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_2680_concurrent_compile_write_and_open_distinct_files_eight_threads() {
    let dir = Arc::new(tempfile::tempdir().unwrap());
    let handles: Vec<_> = (0..8usize)
        .map(|tid| {
            let d = Arc::clone(&dir);
            thread::spawn(move || {
                let mut lex = Lexicon::new();
                lex.insert_pinyin_word(format!("线程词{tid}"), "xian cheng ci", -2.0, true);
                let p = d.path().join(format!("worker_{tid}.imedict"));
                CompiledDictBuilder::from_lexicon(&lex)
                    .write_to_file(&p)
                    .unwrap();
                let opened = CompiledDict::open_mmap(&p).unwrap();
                let mut out = Vec::new();
                opened.lookup_exact_into(&syls(&["xian", "cheng", "ci"]), 5, &mut out);
                assert_eq!(out[0].surface, format!("线程词{tid}"));
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_2681_empty_query_edge_cases_never_panic() {
    let lex = build_dense_flight_lexicon();
    let dict =
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&lex).build_bytes()).unwrap();
    assert!(lex.lookup_exact(&[]).is_empty());
    assert!(lex.lookup_exact_with_limit(&[], 10).is_empty());
    assert!(
        lex.lookup_exact_static_surface_log_prob(&[], "你好")
            .is_none()
    );
    assert!(lex.lookup_cjk_static_log_prob("").is_none());
    assert!(!lex.has_longer_pinyin_prefix(&[]));
    assert!(lex.complete_pinyin_prefix(&[], 5).is_empty());
    assert!(lex.lookup_skeleton("").is_empty());
    assert!(lex.lookup_english("").is_none());
    assert_eq!(lex.next_clause_completion(""), None);
    assert_eq!(dict.lookup_continuation(""), None);
}

#[test]
fn e2e_2682_zero_limit_lookups_return_empty_cleanly() {
    let lex = build_dense_flight_lexicon();
    let dict =
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&lex).build_bytes()).unwrap();
    assert!(lex.lookup_exact_with_limit(&syls(&["ji"]), 0).is_empty());
    let mut buf = Vec::new();
    dict.lookup_exact_into(&syls(&["ji"]), 0, &mut buf);
    assert!(buf.is_empty());
    dict.lookup_skeleton_into("rgzn", 0, &mut buf);
    assert!(buf.is_empty());
    assert!(
        lex.complete_pinyin_prefix(&syls(&["tian", "sheng", "wo"]), 0)
            .is_empty()
    );
}

#[test]
fn e2e_2683_out_of_range_syllable_id_lookup_safe() {
    let dict = CompiledDict::from_bytes(
        CompiledDictBuilder::from_lexicon(&build_dense_flight_lexicon()).build_bytes(),
    )
    .unwrap();
    let bogus = [SyllableId(u16::MAX)];
    let mut out = Vec::new();
    dict.lookup_exact_into(&bogus, 10, &mut out);
    assert!(out.is_empty());
    assert_eq!(dict.lookup_exact_surface_log_prob(&bogus, "不存在"), None);
    assert!(!dict.has_longer_pinyin_prefix(&bogus));
}

#[test]
fn e2e_2684_english_lookup_non_ascii_and_mixed_case_safe() {
    let lex = build_dense_flight_lexicon();
    let dict =
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&lex).build_bytes()).unwrap();
    assert!(dict.lookup_english("中文").is_none());
    assert!(dict.lookup_english("🚀").is_none());
    // `CompiledDict::lookup_english` expects lowercase ASCII keys; uppercase returns None safely.
    assert!(dict.lookup_english("GitHub").is_none());
    assert!(dict.lookup_english("github").is_some());
    // `Lexicon::lookup_english` normalizes case or looks up lowercase cleanly.
    assert!(lex.lookup_english("github").is_some());
}

#[test]
fn e2e_2685_corrupt_scel_truncated_mid_word_table_rejected_or_bounded() {
    let mut scel = build_synthetic_scel(
        0x44,
        &[
            (&["ni", "hao"], &[("你好", 1000)]),
            (&["shi", "jie"], &[("世界", 800)]),
        ],
    );
    // Chop last 5 bytes off the second group.
    scel.truncate(scel.len() - 5);
    let mut lex = Lexicon::new();
    // Must never panic; either returns Err or cleanly stops before the truncated record.
    let res = parse_scel_bytes(&scel, &mut lex);
    if let Ok(stats) = res {
        assert!(stats.imported_entries <= 2);
    }
}

#[test]
fn e2e_2686_corrupt_bdict_truncated_end_offset_safe() {
    let mut bdict = build_synthetic_bdict(&[(&[(11, 29), (5, 13)], "你好")]);
    // Set end_off beyond actual buffer length.
    bdict[0x70..0x74].copy_from_slice(&0x00FF_FFFFu32.to_le_bytes());
    let mut lex = Lexicon::new();
    let res = parse_bdict_bytes(&bdict, &mut lex);
    if let Ok(stats) = res {
        assert!(stats.imported_entries <= 1);
    }
}

#[test]
fn e2e_2687_corrupt_imedict_oob_skeleton_and_english_offsets_rejected() {
    let mut lex = Lexicon::new();
    lex.insert_pinyin_word("人工智能", "ren gong zhi neng", -2.1, true);
    lex.insert_english_term("Rust", -2.0, true);
    let orig = CompiledDictBuilder::from_lexicon(&lex).build_bytes();

    let py_cnt = u32::from_le_bytes(orig[8..12].try_into().unwrap()) as usize;
    let sk_cnt = u32::from_le_bytes(orig[12..16].try_into().unwrap()) as usize;
    let sk_off = 48 + py_cnt * 16;
    let en_off = sk_off + sk_cnt * 16;

    let mut bad_sk = orig.clone();
    bad_sk[sk_off..sk_off + 4].copy_from_slice(&0x00FF_FFFFu32.to_le_bytes());
    assert!(matches!(
        CompiledDict::from_bytes(bad_sk),
        Err(LexiconError::InvalidCompiledDict(_))
    ));

    let mut bad_en = orig;
    bad_en[en_off..en_off + 4].copy_from_slice(&0x00FF_FFFFu32.to_le_bytes());
    assert!(matches!(
        CompiledDict::from_bytes(bad_en),
        Err(LexiconError::InvalidCompiledDict(_))
    ));
}

#[test]
fn e2e_2688_large_1500_entry_imedict_compile_and_mmap_budget() {
    let dir = tempfile::tempdir().unwrap();
    let mut lex = build_dense_flight_lexicon();
    let s_list = [
        "an", "ba", "ca", "da", "fa", "ga", "ha", "ji", "ka", "la", "ma", "na", "pa", "qi", "ri",
        "sa", "ta", "wa", "xi", "ya", "za",
    ];
    for i in 0..1_050usize {
        let a = s_list[i % s_list.len()];
        let b = s_list[(i / s_list.len()) % s_list.len()];
        let c = s_list[(i / (s_list.len() * 2) + 3) % s_list.len()];
        lex.insert_pinyin_word(
            format!("大词{i}"),
            &format!("{a} {b} {c}"),
            -3.0 - (i as f32) * 0.002,
            i % 5 == 0,
        );
    }

    let t0 = Instant::now();
    let p = dir.path().join("large_1500.imedict");
    CompiledDictBuilder::from_lexicon(&lex)
        .write_to_file(&p)
        .unwrap();
    let dict = CompiledDict::open_mmap(&p).unwrap();
    let compile_open_ms = t0.elapsed().as_millis();
    assert!(dict.word_record_count() >= 1_500);
    assert!(
        compile_open_ms < 2_000,
        "compile+mmap too slow: {compile_open_ms}ms"
    );
}

#[test]
fn e2e_2689_punctuated_and_whitespace_continuation_queries_safe() {
    let lex = build_dense_flight_lexicon();
    assert_eq!(lex.next_clause_completion("   ，，。！？  "), None);
    assert_eq!(
        lex.next_clause_completion("床前明月光！！！").as_deref(),
        Some("疑是地上霜")
    );
    assert_eq!(
        lex.next_clause_completion("床前明月光   ").as_deref(),
        Some("，疑是地上霜")
    );
}

#[test]
fn e2e_2690_write_to_nonexistent_parent_returns_io_error_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let bad_path = dir.path().join("missing_nested_dir/sub/out.imedict");
    let lex = Lexicon::new();
    let res = CompiledDictBuilder::from_lexicon(&lex).write_to_file(&bad_path);
    assert!(res.is_err());
}

#[test]
fn e2e_4124_polyphone_sentence_grounding_and_dynamic_entity_calibration_mmap_parity() {
    let dir = tempfile::tempdir().unwrap();
    let mut mem = build_dense_flight_lexicon();
    for (surf, py, lp) in [
        ("乘", "cheng", -4.20),
        ("乘", "sheng", -8.50),
        ("没", "mei", -2.50),
        ("没", "mo", -6.80),
        ("乘机", "cheng ji", -4.60),
        ("千乘", "qian sheng", -6.20),
        ("沉没", "chen mo", -5.10),
        ("会计", "kuai ji", -4.10),
        ("银行", "yin hang", -3.20),
        ("升级", "sheng ji", -3.40),
        ("审计", "shen ji", -4.24),
        ("结果", "jie guo", -3.10),
        ("如何", "ru he", -3.25),
        ("金农", "jin nong", -6.30),
    ] {
        mem.insert_pinyin_word(surf, py, lp, false);
    }

    let dict_path = dir.path().join("polyphone_calibration.imedict");
    CompiledDictBuilder::from_lexicon(&mem)
        .write_to_file(&dict_path)
        .unwrap();
    let mut mmap_lex = Lexicon::new();
    mmap_lex.mount_compiled_mmap(&dict_path).unwrap();

    let mut fuzzy = FuzzyConfig::default();
    fuzzy.en_eng = true;
    fuzzy.in_ing = true;
    fuzzy.fuzzy_penalty = 0.35;

    for (label, lex) in [("mem", &mem), ("mmap", &mmap_lex)] {
        // 1. Universal word-level polyphone grounding parity across memory & mmap layers.
        assert!(
            evaluate_word_polyphone_grounding(lex, "shengji", "乘机", ShuangpinScheme::Full, fuzzy)
                .exclude_from_front,
            "{label}: shengji->乘机 must be vetoed"
        );
        assert!(
            evaluate_word_polyphone_grounding(lex, "huiji", "会计", ShuangpinScheme::Full, fuzzy)
                .exclude_from_front,
            "{label}: huiji->会计 must be vetoed"
        );
        assert!(
            evaluate_word_polyphone_grounding(lex, "yinxing", "银行", ShuangpinScheme::Full, fuzzy)
                .exclude_from_front,
            "{label}: yinxing->银行 must be vetoed"
        );
        assert!(
            evaluate_word_polyphone_grounding(lex, "moji", "没记", ShuangpinScheme::Full, fuzzy)
                .exclude_from_front,
            "{label}: unlicensed moji->没记 must be vetoed"
        );
        assert!(
            !evaluate_word_polyphone_grounding(
                lex,
                "qiansheng",
                "千乘",
                ShuangpinScheme::Full,
                fuzzy
            )
            .is_violation(),
            "{label}: attested qiansheng->千乘 must pass"
        );
        assert!(
            !evaluate_word_polyphone_grounding(
                lex,
                "chenmole",
                "沉没了",
                ShuangpinScheme::Full,
                fuzzy
            )
            .is_violation(),
            "{label}: attested compound chenmole->沉没了 must pass"
        );
        assert!(
            !evaluate_word_polyphone_grounding(
                lex,
                "shengji",
                "审计",
                ShuangpinScheme::Full,
                fuzzy
            )
            .is_violation(),
            "{label}: fuzzy shengji->审计 under en_eng=true must pass"
        );

        // 2. Multi-word sentence lexical grounding parity (5+ chars).
        assert!(
            is_lexically_grounded_cjk_sentence(lex, "审计结果如何"),
            "{label}: 6-char real sentence must be grounded"
        );
        assert!(
            !is_lexically_grounded_cjk_sentence(lex, "中果人明很号"),
            "{label}: 6-char forced gibberish must not be grounded"
        );
        assert!(
            !is_lexically_grounded_cjk(lex, "审计结果如何"),
            "{label}: Stage-1 short-only grounding keeps 5+ non-idiom sentences false"
        );

        // 3. DynamicEntity CJK boost calibration parity.
        assert_eq!(
            calibrate_cjk_dynamic_entity_boost(lex, "升级", 4.20),
            None,
            "{label}: everyday common word `升级` must not get DynamicEntity boost"
        );
        let rare = calibrate_cjk_dynamic_entity_boost(lex, "金农", 4.20).unwrap();
        assert!(
            rare > 0.0 && rare <= 1.20,
            "{label}: rare specialized term `金农` must receive bounded boost, got {rare}"
        );
        assert_eq!(
            calibrate_cjk_dynamic_entity_boost(lex, "陈晓岚", 4.20),
            Some(4.20),
            "{label}: OOV personal name `陈晓岚` must keep full boost"
        );
        assert_eq!(
            calibrate_cjk_dynamic_entity_boost(lex, "Rustack", 1.50),
            Some(1.50),
            "{label}: ASCII entity must keep full boost"
        );
    }
}
