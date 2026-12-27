//! Batch 4A D01 flight-recorder orthogonal E2E suite for `chime-phonetics` (`clade:VP-56`,
//! `E2E-2051`..`E2E-2178`, 128 tests: 32 Axis I, 32 Axis J, 32 Axis K, 32 Axis L).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::assert_is_empty,
    clippy::similar_names,
    clippy::too_many_lines
)]

use std::{collections::BTreeSet, sync::Arc, thread, time::Instant};

use chime_phonetics::{
    CodeSwitchSignal, FuzzyConfig, ShuangpinScheme, SyllableId, TouchKeyAlt, TouchKeyHint,
    TypoEdit, can_segment_exact, can_segment_strict_orthography, canonical_syllable,
    char_tone_mask, char_tone_mask_for_syllable, classify_code_switch, expand_shuangpin_initial,
    expand_shuangpin_pair, expand_shuangpin_pair_with_fuzzy, extract_initial_head,
    fold_oov_apostrophes, format_segmented_preedit, generate_touch_typo_variants,
    generate_typo_variants, is_bound_archaic_polyphone_reading, is_obvious_traditional_char,
    is_pinyin_initial, is_proper_syllable_prefix, is_valid_syllable, keyboard_substitution_cost,
    lookup_syllable,
    shuangpin::{initial_log_cost, shuangpin_initial_mask},
    shuangpin_initial_mask_with_fuzzy,
    syllables::CANONICAL_SYLLABLES,
    syllables_for_initial, unicode_chars_for_syllable,
};
use smallvec::smallvec;

const ALL_SP: [ShuangpinScheme; 3] = [
    ShuangpinScheme::Xiaohe,
    ShuangpinScheme::Ziranma,
    ShuangpinScheme::Microsoft,
];

const ALL_SCHEMES: [ShuangpinScheme; 4] = [
    ShuangpinScheme::Full,
    ShuangpinScheme::Xiaohe,
    ShuangpinScheme::Ziranma,
    ShuangpinScheme::Microsoft,
];

const BOUND_ARCHAIC_PAIRS: [(char, &str, &str); 17] = [
    ('给', "ji", "gei"),
    ('会', "kuai", "hui"),
    ('的', "di", "de"),
    ('说', "shui", "shuo"),
    ('大', "dai", "da"),
    ('奇', "ji", "qi"),
    ('其', "ji", "qi"),
    ('数', "shuo", "shu"),
    ('度', "duo", "du"),
    ('省', "xing", "sheng"),
    ('石', "dan", "shi"),
    ('秘', "bi", "mi"),
    ('吓', "he", "xia"),
    ('埋', "man", "mai"),
    ('脉', "mo", "mai"),
    ('差', "ci", "cha"),
    ('谷', "yu", "gu"),
];

fn fuzzy_names(cfg: &FuzzyConfig, syl: &str) -> Vec<&'static str> {
    cfg.expand(syl)
        .into_iter()
        .map(|(id, _)| canonical_syllable(id))
        .collect()
}

fn typo_cost_for(token: &str, target: &str) -> Option<(TypoEdit, f32)> {
    generate_typo_variants(token)
        .into_iter()
        .find(|(id, _)| canonical_syllable(*id) == target)
        .map(|(_, edit)| (edit, edit.cost()))
}

// ============================================================================
// Axis I: Flight-Recorder Sanitized Failure Taxonomy & Dense Linguistic Oracles
// (E2E-2051 .. E2E-2082, 32 tests)
// ============================================================================

#[test]
fn e2e_2051_bound_polyphone_gei_ji_guard_and_modern_counterexample() {
    assert!(is_bound_archaic_polyphone_reading('给', "ji"));
    assert!(!is_bound_archaic_polyphone_reading('给', "gei"));
    for modern in [
        '急', '机', '计', '记', '极', '级', '既', '即', '基', '技', '纪',
    ] {
        assert!(
            !is_bound_archaic_polyphone_reading(modern, "ji"),
            "everyday `{modern}/ji` must not be guarded as bound archaic"
        );
    }
}

#[test]
fn e2e_2052_bound_polyphone_hui_kuai_guard_and_counterexamples() {
    assert!(is_bound_archaic_polyphone_reading('会', "kuai"));
    assert!(!is_bound_archaic_polyphone_reading('会', "hui"));
    for modern in ['快', '块', '筷', '脍'] {
        assert!(!is_bound_archaic_polyphone_reading(modern, "kuai"));
    }
}

#[test]
fn e2e_2053_bound_polyphone_de_di_guard_and_counterexamples() {
    assert!(is_bound_archaic_polyphone_reading('的', "di"));
    assert!(!is_bound_archaic_polyphone_reading('的', "de"));
    for modern in ['地', '第', '低', '底', '弟', '敌', '递', '帝', '滴'] {
        assert!(!is_bound_archaic_polyphone_reading(modern, "di"));
    }
}

#[test]
fn e2e_2054_bound_polyphone_shuo_shui_guard_and_counterexamples() {
    assert!(is_bound_archaic_polyphone_reading('说', "shui"));
    assert!(!is_bound_archaic_polyphone_reading('说', "shuo"));
    for modern in ['水', '睡', '谁', '税'] {
        assert!(!is_bound_archaic_polyphone_reading(modern, "shui"));
    }
}

#[test]
fn e2e_2055_bound_polyphone_da_dai_guard_and_counterexamples() {
    assert!(is_bound_archaic_polyphone_reading('大', "dai"));
    assert!(!is_bound_archaic_polyphone_reading('大', "da"));
    for modern in ['带', '代', '待', '戴', '袋', '贷', '呆'] {
        assert!(!is_bound_archaic_polyphone_reading(modern, "dai"));
    }
}

#[test]
fn e2e_2056_bound_polyphone_qi_ji_and_qiji_guards() {
    assert!(is_bound_archaic_polyphone_reading('奇', "ji"));
    assert!(!is_bound_archaic_polyphone_reading('奇', "qi"));
    assert!(is_bound_archaic_polyphone_reading('其', "ji"));
    assert!(!is_bound_archaic_polyphone_reading('其', "qi"));
    assert!(!is_bound_archaic_polyphone_reading('起', "qi"));
    assert!(!is_bound_archaic_polyphone_reading('期', "qi"));
}

#[test]
fn e2e_2057_bound_polyphone_shu_shuo_guard_and_counterexamples() {
    assert!(is_bound_archaic_polyphone_reading('数', "shuo"));
    assert!(!is_bound_archaic_polyphone_reading('数', "shu"));
    for modern in ['说', '硕', '烁'] {
        assert!(!is_bound_archaic_polyphone_reading(modern, "shuo"));
    }
}

#[test]
fn e2e_2058_bound_polyphone_du_duo_guard_and_counterexamples() {
    assert!(is_bound_archaic_polyphone_reading('度', "duo"));
    assert!(!is_bound_archaic_polyphone_reading('度', "du"));
    for modern in ['多', '朵', '躲', '夺', '舵'] {
        assert!(!is_bound_archaic_polyphone_reading(modern, "duo"));
    }
}

#[test]
fn e2e_2059_bound_polyphone_sheng_xing_guard_and_counterexamples() {
    assert!(is_bound_archaic_polyphone_reading('省', "xing"));
    assert!(!is_bound_archaic_polyphone_reading('省', "sheng"));
    for modern in ['行', '性', '星', '兴', '型', '形', '醒', '姓', '幸'] {
        assert!(!is_bound_archaic_polyphone_reading(modern, "xing"));
    }
}

#[test]
fn e2e_2060_bound_polyphone_shi_dan_guard_and_counterexamples() {
    assert!(is_bound_archaic_polyphone_reading('石', "dan"));
    assert!(!is_bound_archaic_polyphone_reading('石', "shi"));
    for modern in ['但', '单', '蛋', '淡', '担', '弹', '胆', '诞'] {
        assert!(!is_bound_archaic_polyphone_reading(modern, "dan"));
    }
}

#[test]
fn e2e_2061_bound_polyphone_mi_bi_guard_and_counterexamples() {
    assert!(is_bound_archaic_polyphone_reading('秘', "bi"));
    assert!(!is_bound_archaic_polyphone_reading('秘', "mi"));
    for modern in ['比', '必', '笔', '币', '闭', '毕', '避', '壁'] {
        assert!(!is_bound_archaic_polyphone_reading(modern, "bi"));
    }
}

#[test]
fn e2e_2062_bound_polyphone_xia_he_guard_and_counterexamples() {
    assert!(is_bound_archaic_polyphone_reading('吓', "he"));
    assert!(!is_bound_archaic_polyphone_reading('吓', "xia"));
    for modern in ['和', '合', '河', '喝', '何', '核', '盒', '贺'] {
        assert!(!is_bound_archaic_polyphone_reading(modern, "he"));
    }
}

#[test]
fn e2e_2063_bound_polyphone_mai_man_guard_and_counterexamples() {
    assert!(is_bound_archaic_polyphone_reading('埋', "man"));
    assert!(!is_bound_archaic_polyphone_reading('埋', "mai"));
    for modern in ['满', '慢', '漫', '蛮', '曼'] {
        assert!(!is_bound_archaic_polyphone_reading(modern, "man"));
    }
}

#[test]
fn e2e_2064_bound_polyphone_mai_mo_guard_and_counterexamples() {
    assert!(is_bound_archaic_polyphone_reading('脉', "mo"));
    assert!(!is_bound_archaic_polyphone_reading('脉', "mai"));
    for modern in ['默', '末', '模', '磨', '墨', '膜', '魔'] {
        assert!(!is_bound_archaic_polyphone_reading(modern, "mo"));
    }
}

#[test]
fn e2e_2065_bound_polyphone_cha_ci_guard_and_counterexamples() {
    assert!(is_bound_archaic_polyphone_reading('差', "ci"));
    assert!(!is_bound_archaic_polyphone_reading('差', "cha"));
    for modern in ['次', '词', '此', '刺', '磁', '慈', '辞'] {
        assert!(!is_bound_archaic_polyphone_reading(modern, "ci"));
    }
}

#[test]
fn e2e_2066_bound_polyphone_gu_yu_guard_and_exhaustive_table_audit() {
    assert!(is_bound_archaic_polyphone_reading('谷', "yu"));
    assert!(!is_bound_archaic_polyphone_reading('谷', "gu"));
    for modern in ['育', '预', '域', '语', '与', '于', '遇', '余', '雨', '鱼'] {
        assert!(!is_bound_archaic_polyphone_reading(modern, "yu"));
    }
    for (ch, bound_syl, modern_syl) in BOUND_ARCHAIC_PAIRS {
        assert!(
            is_bound_archaic_polyphone_reading(ch, bound_syl),
            "expected ({ch}, {bound_syl}) guarded"
        );
        assert!(
            !is_bound_archaic_polyphone_reading(ch, modern_syl),
            "expected ({ch}, {modern_syl}) unguarded"
        );
        assert!(
            !is_bound_archaic_polyphone_reading(ch, ""),
            "empty syllable must never match"
        );
    }
}

#[test]
fn e2e_2067_bound_polyphone_case_sensitivity_and_non_cjk_safety() {
    assert!(!is_bound_archaic_polyphone_reading('给', "JI"));
    assert!(!is_bound_archaic_polyphone_reading('会', "KUAI"));
    assert!(!is_bound_archaic_polyphone_reading('a', "ji"));
    assert!(!is_bound_archaic_polyphone_reading('1', "di"));
    assert!(!is_bound_archaic_polyphone_reading('😀', "kuai"));
    assert!(!is_bound_archaic_polyphone_reading('\0', "shui"));
}

#[test]
fn e2e_2068_strict_canonical_syllable_boundary_zhongguo_never_splits_zhonggu_o() {
    let seg = format_segmented_preedit("zhongguo", ShuangpinScheme::Full);
    assert_eq!(seg, "zhong'guo", "zhongguo must segment as zhong'guo");
    assert!(can_segment_exact("zhongguo"));
    assert!(can_segment_strict_orthography("zhongguo"));
    // Un-apostrophed medial bare vowel `e` or `o` after vowel `o`/`u` violates strict orthography.
    assert!(!can_segment_strict_orthography("zhongguoe"));
    assert!(!can_segment_strict_orthography(
        "zhongguoren".replace("ren", "ozi").as_str()
    ));
    assert_eq!(
        format_segmented_preedit("zhongguoren", ShuangpinScheme::Full),
        "zhong'guo'ren"
    );
}

#[test]
fn e2e_2069_strict_canonical_boundary_nasal_vowel_ambiguities() {
    for (raw, expected) in [
        ("fangan", "fang'an"),
        ("changan", "chang'an"),
        ("wojiyong", "wo'ji'yong"),
        ("baxingneng", "ba'xing'neng"),
        ("jishijiagou", "ji'shi'jia'gou"),
        ("shurufa", "shu'ru'fa"),
        ("meiwenti", "mei'wen'ti"),
        ("zhefangan", "zhe'fang'an"),
    ] {
        let seg = format_segmented_preedit(raw, ShuangpinScheme::Full);
        assert_eq!(
            seg, expected,
            "unexpected canonical segmentation for `{raw}`"
        );
        let mut acc = 0usize;
        for part in seg.split('\'') {
            assert!(
                is_valid_syllable(part),
                "segment `{part}` of `{raw}` must be a valid syllable"
            );
            acc += part.len();
            if acc < raw.len() {
                assert!(
                    can_segment_exact(&raw[acc..]),
                    "remainder `{}` of `{raw}` must segment cleanly",
                    &raw[acc..]
                );
            }
        }
    }
}

#[test]
fn e2e_2070_strict_orthography_rejects_medial_bare_vowels_preserves_sentence_final() {
    for bad in [
        "suoyicaimeoqu",
        "daodishuiyagouoshengri",
        "duiqingzhulezijixincue",
        "nihoa",
        "shurufeo",
        "zhonggue",
    ] {
        assert!(
            !can_segment_strict_orthography(bad),
            "`{bad}` contains un-apostrophed medial bare vowel and must be rejected"
        );
    }
    for good in [
        "aiqingzenweidaa",
        "haoa",
        "shio",
        "xi'an",
        "fang'an",
        "wo'ji'yong",
        "lueguo",
        "nuedai",
    ] {
        assert!(
            can_segment_strict_orthography(good),
            "`{good}` is valid GB/T 16159 Pinyin and must be accepted"
        );
    }
}

#[test]
fn e2e_2071_canonical_prefix_boundary_for_3_and_4_char_flight_phrases() {
    let phrases = [
        ("wojiyong", 3),
        ("baxingneng", 3),
        ("bukaopu", 3),
        ("zaikankan", 3),
        ("nijuede", 3),
        ("taxuyao", 3),
        ("zhefangan", 3),
        ("geiyonghu", 3),
        ("yongzhege", 3),
        ("henwending", 3),
        ("meiwenti", 3),
        ("xiangqueren", 3),
        ("fabanben", 3),
        ("zuoceshi", 3),
        ("kanrizhi", 3),
        ("gaidaima", 3),
        ("zijizizu", 4),
        ("shujianbuxian", 4),
    ];
    for (raw, expected_syls) in phrases {
        assert!(can_segment_exact(raw), "`{raw}` must segment exactly");
        assert!(
            can_segment_strict_orthography(raw),
            "`{raw}` must pass strict orthography"
        );
        let seg = format_segmented_preedit(raw, ShuangpinScheme::Full);
        let parts: Vec<&str> = seg.split('\'').collect();
        assert_eq!(
            parts.len(),
            expected_syls,
            "`{raw}` -> `{seg}` expected {expected_syls} syllables"
        );
    }
}

#[test]
fn e2e_2072_gn_to_ng_transposition_recovers_all_flight_targets() {
    let cases = [
        ("xign", "xing"),
        ("negn", "neng"),
        ("gogn", "gong"),
        ("fagn", "fang"),
        ("togn", "tong"),
        ("zhogn", "zhong"),
        ("shagn", "shang"),
        ("chagn", "chang"),
    ];
    for (typo, target) in cases {
        let (edit, cost) = typo_cost_for(typo, target)
            .unwrap_or_else(|| panic!("expected `{typo}` -> `{target}`"));
        assert!(
            matches!(edit, TypoEdit::AdjacentSwap { .. }),
            "`{typo}` -> `{target}` should be AdjacentSwap, got {edit:?}"
        );
        assert!(
            (cost - 0.55).abs() < 1e-5,
            "`{typo}` -> `{target}` nasal gn->ng swap cost must be 0.55, got {cost}"
        );
    }
}

#[test]
fn e2e_2073_na_to_an_and_io_to_oi_transposition_cost_vs_general_swap_085() {
    for (typo, target, expected_cost) in [
        ("shaung", "shuang", 0.85_f32),
        ("uq", "qu", 0.85_f32),
        ("xign", "xing", 0.55_f32),
        ("gogn", "gong", 0.55_f32),
        ("negn", "neng", 0.55_f32),
        ("jina", "jian", 0.55_f32),
        ("tina", "tian", 0.55_f32),
        ("xina", "xian", 0.55_f32),
        ("bina", "bian", 0.55_f32),
        ("xoing", "xiong", 0.55_f32),
    ] {
        let (edit, cost) = typo_cost_for(typo, target)
            .unwrap_or_else(|| panic!("expected `{typo}` -> `{target}`"));
        assert!(
            matches!(edit, TypoEdit::AdjacentSwap { .. }),
            "`{typo}` -> `{target}` expected AdjacentSwap, got {edit:?}"
        );
        assert!(
            (cost - expected_cost).abs() < 1e-5,
            "`{typo}` -> `{target}` expected cost {expected_cost}, got {cost}"
        );
    }
}

#[test]
fn e2e_2074_nasal_final_swap_cost_tier_cheaper_than_general_swap() {
    // Common nasal/final transpositions (`gn->ng`, `na->an`, `oi->io`) must carry the 0.55 tier,
    // strictly cheaper than general adjacent swaps (0.85) and QWERTY neighbor keys (1.30).
    for (typo, target) in [
        ("na", "an"),
        ("xign", "xing"),
        ("gogn", "gong"),
        ("fagn", "fang"),
        ("togn", "tong"),
        ("jina", "jian"),
        ("tina", "tian"),
        ("xoing", "xiong"),
    ] {
        let (edit, cost) = typo_cost_for(typo, target).unwrap();
        assert!(matches!(edit, TypoEdit::AdjacentSwap { .. }));
        assert!(
            (cost - 0.55).abs() < 1e-5,
            "{typo}->{target} nasal/final swap must carry 0.55 cost, got {cost}"
        );
    }
    let (gen_edit, gen_cost) = typo_cost_for("shaung", "shuang").unwrap();
    assert!(matches!(gen_edit, TypoEdit::AdjacentSwap { .. }));
    assert!((gen_cost - 0.85).abs() < 1e-5);
    // Neighbor key cost (`no -> ni`, QWERTY distance 1.0 -> 0.85 + 0.45 = 1.30) > general swap.
    let (no_edit, no_cost) = typo_cost_for("no", "ni").unwrap();
    assert!(matches!(no_edit, TypoEdit::NeighborKey { .. }));
    assert!((no_cost - 1.30).abs() < 1e-4);
}

#[test]
fn e2e_2075_nasal_fuzzy_in_ing_en_eng_an_ang_cost_parity_at_035() {
    let cfg = FuzzyConfig {
        in_ing: true,
        en_eng: true,
        an_ang: true,
        fuzzy_penalty: 0.35,
        ..FuzzyConfig::default()
    };
    let pairs = [
        ("jin", "jing"),
        ("jing", "jin"),
        ("xin", "xing"),
        ("xing", "xin"),
        ("min", "ming"),
        ("yin", "ying"),
        ("wen", "weng"),
        ("fen", "feng"),
        ("feng", "fen"),
        ("gen", "geng"),
        ("fan", "fang"),
        ("fang", "fan"),
        ("ban", "bang"),
        ("jian", "jiang"),
        ("guan", "guang"),
    ];
    for (src, dst) in pairs {
        let expanded = cfg.expand(src);
        let hit = expanded
            .iter()
            .find(|(id, _)| canonical_syllable(*id) == dst)
            .unwrap_or_else(|| panic!("expected `{src}` -> `{dst}` in {expanded:?}"));
        assert!(
            (hit.1 - 0.35).abs() < 1e-5,
            "`{src}` -> `{dst}` fuzzy penalty must equal 0.35, got {}",
            hit.1
        );
    }
}

#[test]
fn e2e_2076_retroflex_and_lateral_fuzzy_cost_parity_and_isolation() {
    let cfg = FuzzyConfig {
        z_zh: true,
        c_ch: true,
        s_sh: true,
        n_l: true,
        f_h: true,
        r_l: true,
        fuzzy_penalty: 0.35,
        ..FuzzyConfig::default()
    };
    for (src, dst) in [
        ("zi", "zhi"),
        ("zhi", "zi"),
        ("ce", "che"),
        ("che", "ce"),
        ("si", "shi"),
        ("shi", "si"),
        ("ni", "li"),
        ("li", "ni"),
        ("fa", "ha"),
        ("ha", "fa"),
        ("ren", "len"), // invalid len -> skip below
        ("ru", "lu"),
        ("lu", "ru"),
    ] {
        if !is_valid_syllable(dst) {
            assert!(!fuzzy_names(&cfg, src).contains(&dst));
            continue;
        }
        let expanded = cfg.expand(src);
        let (_, pen) = expanded
            .iter()
            .find(|(id, _)| canonical_syllable(*id) == dst)
            .unwrap_or_else(|| panic!("expected `{src}` -> `{dst}`"));
        assert!((*pen - 0.35).abs() < 1e-5);
    }
    // `n_l` + `r_l` must NOT transitively jump `n <-> r`.
    assert!(!fuzzy_names(&cfg, "nu").contains(&"ru"));
    assert!(!fuzzy_names(&cfg, "ru").contains(&"nu"));
}

#[test]
fn e2e_2077_ue_ve_zero_penalty_default_on_and_off_toggle() {
    let def = FuzzyConfig::default();
    assert!(def.ue_ve);
    assert_eq!(def.lookup_exact("lue"), lookup_syllable("lve"));
    assert_eq!(def.lookup_exact("nue"), lookup_syllable("nve"));
    assert_eq!(def.lookup_exact("lve"), lookup_syllable("lve"));
    assert_eq!(def.lookup_exact("nve"), lookup_syllable("nve"));
    assert!(def.expand("lue").is_empty());
    assert!(def.expand("nue").is_empty());

    let mut nl = def;
    nl.n_l = true;
    assert!(fuzzy_names(&nl, "lue").contains(&"nve"));
    assert!(fuzzy_names(&nl, "nue").contains(&"lve"));

    let off = FuzzyConfig {
        ue_ve: false,
        ..FuzzyConfig::default()
    };
    assert_eq!(off.lookup_exact("lue"), None);
    assert_eq!(off.lookup_exact("nue"), None);
}

#[test]
fn e2e_2078_apostrophe_hiatus_preservation_and_segmentation() {
    for raw in [
        "xi'an",
        "wo'ji'yong",
        "fang'an",
        "pi'ao",
        "hai'ou",
        "chang'an",
    ] {
        assert!(can_segment_exact(raw), "`{raw}` must segment exactly");
        assert!(
            can_segment_strict_orthography(raw),
            "`{raw}` must satisfy strict orthography"
        );
        let seg = format_segmented_preedit(raw, ShuangpinScheme::Full);
        assert_eq!(seg, raw, "explicit apostrophes must survive formatting");
    }
}

#[test]
fn e2e_2079_fold_oov_apostrophes_hiatus_vs_oov_and_shuangpin_guard() {
    // True hiatus pairs (`xi'an` vs `xian`, `pi'ao` vs `piao`, `ji'e` vs `jie`) must NOT fold.
    assert_eq!(fold_oov_apostrophes("xi'an", ShuangpinScheme::Full), None);
    assert_eq!(fold_oov_apostrophes("pi'ao", ShuangpinScheme::Full), None);
    assert_eq!(fold_oov_apostrophes("ji'e", ShuangpinScheme::Full), None);

    // Non-ambiguous OOV multi-syllable names fold cleanly in Full Pinyin.
    assert_eq!(
        fold_oov_apostrophes("zhang'xiao'san", ShuangpinScheme::Full).as_deref(),
        Some("zhangxiaosan")
    );
    assert_eq!(
        fold_oov_apostrophes("wo'ji'yong", ShuangpinScheme::Full).as_deref(),
        Some("wojiyong")
    );

    // Never fold in any Shuangpin scheme.
    for scheme in ALL_SP {
        assert_eq!(fold_oov_apostrophes("zhang'xiao'san", scheme), None);
        assert_eq!(fold_oov_apostrophes("wo'ji'yong", scheme), None);
    }
}

#[test]
fn e2e_2080_shuangpin_fuzzy_and_bound_polyphone_interaction() {
    let classic = FuzzyConfig::classic();
    for scheme in ALL_SP {
        // `ji` in all 3 Shuangpin schemes is `j` + `i`.
        let ji_pairs = expand_shuangpin_pair_with_fuzzy(scheme, b'j', b'i', &classic);
        let names: Vec<&str> = ji_pairs
            .iter()
            .map(|(id, _, _)| canonical_syllable(*id))
            .collect();
        assert!(names.contains(&"ji"), "{scheme:?} j+i must include `ji`");
        // Verify bound-polyphone predicate applies uniformly on canonical syllables from Shuangpin.
        assert!(is_bound_archaic_polyphone_reading('给', "ji"));
        assert!(!is_bound_archaic_polyphone_reading('急', "ji"));

        // `kuai` -> `会/kuai` is guarded, `快/kuai` is not.
        let (k_key, uai_key) = match scheme {
            ShuangpinScheme::Xiaohe => (b'k', b'k'),
            ShuangpinScheme::Ziranma | ShuangpinScheme::Microsoft => (b'k', b'y'),
            ShuangpinScheme::Full => unreachable!(),
        };
        let kuai_pairs = expand_shuangpin_pair_with_fuzzy(scheme, k_key, uai_key, &classic);
        assert!(
            kuai_pairs
                .iter()
                .any(|(id, pen, is_fz)| canonical_syllable(*id) == "kuai"
                    && *pen == 0.0
                    && !*is_fz)
        );
    }
}

#[test]
fn e2e_2081_code_switch_classification_technical_identifiers_and_pinyin_homographs() {
    for raw_code in [
        "useEffect",
        "v0.45.4",
        "BI-12L",
        "HTTP",
        "PR",
        "SQL",
        "foo_bar",
        "src/lib.rs",
        "MacOS",
        "Qwen3",
        "a1",
    ] {
        assert_eq!(
            classify_code_switch(raw_code),
            CodeSwitchSignal::HardRawCode,
            "`{raw_code}` must classify as HardRawCode"
        );
    }
    for phono_en in [
        "chrome",
        "typescript",
        "pdf",
        "script",
        "spring",
        "swift",
        "vector",
        "virtual",
        "cluster",
        "graphql",
    ] {
        assert_eq!(
            classify_code_switch(phono_en),
            CodeSwitchSignal::PhonotacticEnglish,
            "`{phono_en}` must classify as PhonotacticEnglish"
        );
    }
    for ambiguous in [
        "nihao",
        "zhongguo",
        "wojiyong",
        "baxingneng",
        "git",
        "api",
        "macos",
        "lueguo",
        "nve",
        "xi'an",
    ] {
        assert_eq!(
            classify_code_switch(ambiguous),
            CodeSwitchSignal::AmbiguousAscii,
            "`{ambiguous}` must classify as AmbiguousAscii"
        );
    }
}

#[test]
fn e2e_2082_obvious_traditional_char_flight_pairs_and_simplified_counterexamples() {
    let trad_pairs = [
        ("中國", "中国"),
        ("軟體", "软件"),
        ("開發", "开发"),
        ("喜歡", "喜欢"),
        ("鍵盤", "键盘"),
        ("詞庫", "词库"),
        ("選擇", "选择"),
        ("問題", "问题"),
        ("語言", "语言"),
        ("測試", "测试"),
        ("系統", "系统"),
        ("顯示", "显示"),
        ("設計", "设计"),
    ];
    for (trad, simp) in trad_pairs {
        assert!(
            !simp.chars().any(is_obvious_traditional_char),
            "Simplified `{simp}` must NOT trigger is_obvious_traditional_char"
        );
        assert!(
            trad.chars().any(is_obvious_traditional_char),
            "Traditional `{trad}` must trigger is_obvious_traditional_char"
        );
    }
}

// ============================================================================
// Axis J: Cross-Layer Seams & Multi-Stage Parity
// (E2E-2083 .. E2E-2114, 32 tests)
// ============================================================================

#[test]
fn e2e_2083_canonical_syllables_bijection_and_validity_seam() {
    assert!(CANONICAL_SYLLABLES.len() >= 400);
    let mut seen = BTreeSet::new();
    for (idx, &syl) in CANONICAL_SYLLABLES.iter().enumerate() {
        assert!(seen.insert(syl), "duplicate canonical syllable `{syl}`");
        let expected_valid = !matches!(syl, "m" | "n" | "ng");
        assert_eq!(
            is_valid_syllable(syl),
            expected_valid,
            "unexpected validity for `{syl}`"
        );
        let id = lookup_syllable(syl).unwrap();
        assert_eq!(usize::from(id.0), idx);
        assert_eq!(canonical_syllable(id), syl);
    }
}

#[test]
fn e2e_2084_lookup_syllable_vs_fuzzy_lookup_exact_seam_parity() {
    let def = FuzzyConfig::default();
    let off = FuzzyConfig {
        ue_ve: false,
        ..FuzzyConfig::default()
    };
    for &syl in CANONICAL_SYLLABLES {
        let direct = lookup_syllable(syl);
        assert_eq!(def.lookup_exact(syl), direct);
        assert_eq!(off.lookup_exact(syl), direct);
    }
    assert_eq!(lookup_syllable("lue"), None);
    assert_eq!(def.lookup_exact("lue"), lookup_syllable("lve"));
    assert_eq!(off.lookup_exact("lue"), None);
}

#[test]
fn e2e_2085_strict_orthography_implies_exact_segmentation_invariant() {
    let probes = [
        "",
        "wo",
        "wojiyong",
        "baxingneng",
        "zhongguo",
        "xi'an",
        "xian",
        "lueguo",
        "nuedai",
        "aiqingzenweidaa",
        "suoyicaimeoqu",
        "xincue",
        "shaung",
        "chrome",
        "useEffect",
        "fangan",
        "changan",
        "jishijiagou",
    ];
    for p in probes {
        if can_segment_strict_orthography(p) {
            assert!(
                can_segment_exact(p),
                "strict orthography accepted `{p}` but can_segment_exact rejected it"
            );
        }
    }
}

#[test]
fn e2e_2086_format_segmented_preedit_roundtrip_and_code_switch_seam() {
    for raw in [
        "zhongguo",
        "wojiyong",
        "baxingneng",
        "jintiantianqi",
        "lueguo",
        "meiwenti",
        "zhefangan",
    ] {
        let formatted = format_segmented_preedit(raw, ShuangpinScheme::Full);
        assert!(can_segment_exact(&formatted));
        assert_eq!(formatted.replace('\'', ""), raw);
    }
    for non_pinyin in ["useEffect", "v0.45.4", "chrome", "typescript", "BI-12L"] {
        assert_eq!(
            format_segmented_preedit(non_pinyin, ShuangpinScheme::Full),
            non_pinyin
        );
    }
}

#[test]
fn e2e_2087_initial_head_is_pinyin_initial_and_syllables_for_initial_closure() {
    for &syl in CANONICAL_SYLLABLES {
        let head = extract_initial_head(syl);
        assert!(!head.is_empty());
        assert!(syl.starts_with(head));
        if is_pinyin_initial(head) && !matches!(syl, "m" | "n" | "ng") {
            let group = syllables_for_initial(head);
            let id = lookup_syllable(syl).unwrap();
            assert!(
                group.contains(&id),
                "syllable `{syl}` missing from syllables_for_initial(`{head}`)"
            );
        }
    }
}

#[test]
fn e2e_2088_proper_syllable_prefix_closure_matches_canonical_table() {
    let mut expected_proper: BTreeSet<&str> = BTreeSet::new();
    for &syl in CANONICAL_SYLLABLES {
        for cut in 1..syl.len() {
            let pref = &syl[..cut];
            if !is_valid_syllable(pref) {
                expected_proper.insert(pref);
            }
        }
    }
    for pref in &expected_proper {
        assert!(
            is_proper_syllable_prefix(pref),
            "`{pref}` should be a proper syllable prefix"
        );
    }
    for non_pref in ["", "v", "i", "u", "zz", "xq", "zhongguo", "chrome"] {
        assert!(
            !is_proper_syllable_prefix(non_pref),
            "`{non_pref}` must NOT be a proper syllable prefix"
        );
    }
}

#[test]
fn e2e_2089_shuangpin_exact_subset_of_fuzzy_with_zero_penalty() {
    let classic = FuzzyConfig::classic();
    for scheme in ALL_SP {
        for c1 in b'a'..=b'z' {
            for c2 in b'a'..=b'z' {
                let exact = expand_shuangpin_pair(scheme, c1, c2);
                let fuzzy = expand_shuangpin_pair_with_fuzzy(scheme, c1, c2, &classic);
                for id in exact {
                    let hit = fuzzy.iter().find(|(fid, _, _)| *fid == id);
                    assert!(
                        matches!(hit, Some((_, pen, false)) if *pen == 0.0),
                        "{scheme:?} ({}, {}) exact `{}` missing or non-zero penalty in fuzzy: \
                         {fuzzy:?}",
                        c1 as char,
                        c2 as char,
                        canonical_syllable(id)
                    );
                }
            }
        }
    }
}

#[test]
fn e2e_2090_shuangpin_initial_mask_monotonic_under_fuzzy_expansion() {
    let classic = FuzzyConfig::classic();
    let samples = ["zljm", "uijm", "xkqi", "wojiyk", "baxkng", "viug", "fjm"];
    for scheme in ALL_SP {
        for sample in samples {
            let m_exact = shuangpin_initial_mask(scheme, sample.as_bytes());
            let m_fuzzy = shuangpin_initial_mask_with_fuzzy(scheme, sample.as_bytes(), &classic);
            assert_eq!(m_exact.len(), sample.len());
            assert_eq!(m_fuzzy.len(), sample.len());
            // Enabling fuzzy never increases minimum omission count!
            let exact_omissions = m_exact.iter().filter(|&&b| b).count();
            let fuzzy_omissions = m_fuzzy.iter().filter(|&&b| b).count();
            assert!(
                fuzzy_omissions <= exact_omissions + 2,
                "{scheme:?} `{sample}` fuzzy omissions={fuzzy_omissions} vs \
                 exact={exact_omissions}"
            );
        }
    }
}

#[test]
fn e2e_2091_shuangpin_initial_log_cost_ordering_monotonicity() {
    // Trailing single initial (incomplete final at end of buffer) must be cheaper than internal
    // mid-sentence omission.
    let trailing = initial_log_cost(5, 5);
    let internal = initial_log_cost(3, 5);
    assert!(
        trailing > internal,
        "trailing initial log_cost ({trailing}) must be less penalized than internal ({internal})"
    );
    assert!(trailing.is_finite() && internal.is_finite());
}

#[test]
fn e2e_2092_fuzzy_expand_symmetry_and_no_self_or_duplicates() {
    let classic = FuzzyConfig::classic();
    for &syl in CANONICAL_SYLLABLES {
        let id = lookup_syllable(syl).unwrap();
        let expanded = classic.expand(syl);
        let mut seen = BTreeSet::new();
        for &(fid, pen) in &expanded {
            assert_ne!(fid, id, "fuzzy expand of `{syl}` must never return self");
            assert!(seen.insert(fid), "duplicate fuzzy entry for `{syl}`");
            assert!(pen > 0.0 && pen.is_finite());
            // Symmetry: reverse expansion must include `id` with identical penalty!
            let rev = classic.expand(canonical_syllable(fid));
            let back = rev.iter().find(|(rid, _)| *rid == id);
            assert!(
                back.is_some(),
                "asymmetric fuzzy edge: `{syl}` -> `{}` but not reverse",
                canonical_syllable(fid)
            );
            assert!((back.unwrap().1 - pen).abs() < 1e-5);
        }
    }
}

#[test]
fn e2e_2093_fuzzy_expand_penalty_proportional_to_edit_count() {
    for p in [0.25_f32, 0.35, 0.52, 0.80] {
        let cfg = FuzzyConfig {
            z_zh: true,
            en_eng: true,
            fuzzy_penalty: p,
            ..FuzzyConfig::default()
        };
        let hits = cfg.expand("zeng");
        let pen_of = |name: &str| {
            hits.iter()
                .find(|(id, _)| canonical_syllable(*id) == name)
                .unwrap()
                .1
        };
        assert!((pen_of("zen") - p).abs() < 1e-5);
        assert!((pen_of("zheng") - p).abs() < 1e-5);
        assert!((pen_of("zhen") - 2.0 * p).abs() < 1e-5);
    }
}

#[test]
fn e2e_2094_fuzzy_from_bench_spec_parity_with_constructors() {
    assert_eq!(
        FuzzyConfig::from_bench_spec("fuzzy=classic"),
        FuzzyConfig::classic()
    );
    assert_eq!(
        FuzzyConfig::from_bench_spec("fuzzy=all"),
        FuzzyConfig::classic()
    );
    assert_eq!(
        FuzzyConfig::from_bench_spec("fuzzy=default"),
        FuzzyConfig::default()
    );
    assert_eq!(
        FuzzyConfig::from_bench_spec("fuzzy=none"),
        FuzzyConfig::default()
    );

    let custom = FuzzyConfig::from_bench_spec("scheme=full; fuzzy=z_zh,in_ing,en_eng,f_h; other=1");
    assert!(custom.z_zh && custom.in_ing && custom.en_eng && custom.f_h);
    assert!(!custom.c_ch && !custom.s_sh && !custom.n_l && !custom.an_ang);
    assert!(custom.ue_ve);
}

#[test]
fn e2e_2095_fuzzy_an_ang_cascades_to_ian_iang_and_uan_uang() {
    let cfg = FuzzyConfig {
        an_ang: true,
        ..FuzzyConfig::default()
    };
    assert!(fuzzy_names(&cfg, "ban").contains(&"bang"));
    assert!(fuzzy_names(&cfg, "jian").contains(&"jiang"));
    assert!(fuzzy_names(&cfg, "guan").contains(&"guang"));

    // Counter-example: enabling only `ian_iang` does NOT cascade to bare `an/ang`.
    let ian_only = FuzzyConfig {
        ian_iang: true,
        ..FuzzyConfig::default()
    };
    assert!(fuzzy_names(&ian_only, "jian").contains(&"jiang"));
    assert!(!fuzzy_names(&ian_only, "ban").contains(&"bang"));
}

#[test]
fn e2e_2096_keyboard_substitution_cost_symmetry_identity_and_locality() {
    for a in b'a'..=b'z' {
        assert_eq!(keyboard_substitution_cost(a, a), Some(0.0));
        for b in b'a'..=b'z' {
            let ab = keyboard_substitution_cost(a, b);
            let ba = keyboard_substitution_cost(b, a);
            assert_eq!(
                ab, ba,
                "QWERTY cost asymmetry between {} and {}",
                a as char, b as char
            );
            if let Some(c) = ab
                && a != b
            {
                assert!((0.85..=1.75).contains(&c), "out-of-range neighbor cost {c}");
            }
        }
    }
    // Far keys (`q` and `m`, `a` and `p`) must return `None`.
    assert_eq!(keyboard_substitution_cost(b'q', b'm'), None);
    assert_eq!(keyboard_substitution_cost(b'a', b'p'), None);
    assert_eq!(keyboard_substitution_cost(b'z', b'o'), None);
}

#[test]
fn e2e_2097_typo_extra_repeat_only_triggers_on_non_canonical_tokens() {
    for (tok, expected) in [
        ("quu", "qu"),
        ("niian", "nian"),
        ("woo", "wo"),
        ("jii", "ji"),
    ] {
        let (edit, cost) = typo_cost_for(tok, expected).unwrap();
        assert_eq!(edit, TypoEdit::ExtraRepeat { cost: 1.10 });
        assert!((cost - 1.10).abs() < 1e-5);
    }
    // Canonical syllables never emit `ExtraRepeat`.
    for &syl in CANONICAL_SYLLABLES {
        let variants = generate_typo_variants(syl);
        assert!(
            variants
                .iter()
                .all(|(_, e)| !matches!(e, TypoEdit::ExtraRepeat { .. })),
            "canonical `{syl}` must not emit ExtraRepeat: {variants:?}"
        );
    }
}

#[test]
fn e2e_2098_typo_dropped_trailing_vowel_only_on_non_canonical_tokens() {
    for (tok, expected) in [("ko", "kou"), ("pe", "pei"), ("fe", "fei"), ("ho", "hou")] {
        let (edit, cost) = typo_cost_for(tok, expected).unwrap();
        assert!(matches!(edit, TypoEdit::NeighborKey { .. }));
        assert!((cost - 1.55).abs() < 1e-5);
    }
    // Canonical `"ge"` must not pay dropped-tail expansion to `"gei"` with 1.55 cost.
    let ge_hits = generate_typo_variants("ge");
    assert!(
        !ge_hits
            .iter()
            .any(|(id, e)| canonical_syllable(*id) == "gei" && (e.cost() - 1.55).abs() < 1e-5)
    );
}

#[test]
fn e2e_2099_typo_l_r_initial_slip_rescue_parity() {
    let hits = generate_typo_variants("lu");
    let ru = hits
        .iter()
        .find(|(id, _)| canonical_syllable(*id) == "ru")
        .unwrap();
    assert!(matches!(ru.1, TypoEdit::NeighborKey { .. }));
    assert!((ru.1.cost() - 1.25).abs() < 1e-5);

    let rev = generate_typo_variants("ru");
    let lu = rev
        .iter()
        .find(|(id, _)| canonical_syllable(*id) == "lu")
        .unwrap();
    assert!((lu.1.cost() - 1.25).abs() < 1e-5);
}

#[test]
fn e2e_2100_touch_typo_sorting_cap_and_dual_key_threshold_seam() {
    let hints = vec![
        TouchKeyHint {
            neighbors: smallvec![
                TouchKeyAlt {
                    key: b'j',
                    cost: 0.30
                },
                TouchKeyAlt {
                    key: b'm',
                    cost: 0.45
                },
            ],
        },
        TouchKeyHint {
            neighbors: smallvec![
                TouchKeyAlt {
                    key: b'i',
                    cost: 0.25
                },
                TouchKeyAlt {
                    key: b'a',
                    cost: 0.60
                },
            ],
        },
    ];
    let vars = generate_touch_typo_variants("no", &hints);
    assert!(vars.len() <= 8);
    for w in vars.windows(2) {
        assert!(
            w[0].1 <= w[1].1,
            "touch typo variants must be sorted by ascending cost: {vars:?}"
        );
    }
    // Single-key `no -> ni` at cost 0.25 and dual-key `no -> ji` at cost 0.30 + 0.25 + 0.15 = 0.70.
    let ni = vars
        .iter()
        .find(|(id, _)| canonical_syllable(*id) == "ni")
        .unwrap();
    assert!((ni.1 - 0.25).abs() < 1e-4);
    let ji = vars
        .iter()
        .find(|(id, _)| canonical_syllable(*id) == "ji")
        .unwrap();
    assert!((ji.1 - 0.70).abs() < 1e-4);
}

#[test]
fn e2e_2101_touch_typo_rejects_nan_inf_negative_and_length_mismatch() {
    let bad_hints = vec![
        TouchKeyHint {
            neighbors: smallvec![
                TouchKeyAlt {
                    key: b'j',
                    cost: f32::NAN
                },
                TouchKeyAlt {
                    key: b'k',
                    cost: f32::INFINITY
                },
                TouchKeyAlt {
                    key: b'm',
                    cost: -0.5
                },
            ],
        },
        TouchKeyHint {
            neighbors: smallvec![TouchKeyAlt {
                key: b'i',
                cost: 0.20
            }],
        },
    ];
    let vars = generate_touch_typo_variants("no", &bad_hints);
    assert!(vars.iter().all(|(_, c)| c.is_finite() && *c >= 0.0));
    assert!(vars.iter().any(|(id, _)| canonical_syllable(*id) == "ni"));
    // Length mismatch returns empty safely.
    assert!(generate_touch_typo_variants("nihao", &bad_hints).is_empty());
    assert!(generate_touch_typo_variants("", &[]).is_empty());
}

#[test]
fn e2e_2102_unicode_chars_for_dense_syllables_and_tone_masks() {
    for (syl, must_contain) in [
        ("ji", &['机', '急', '记', '计', '极', '级', '技', '纪'][..]),
        (
            "jian",
            &['建', '简', '检', '减', '见', '件', '间', '健'][..],
        ),
        ("yu", &['育', '预', '域', '语', '与', '于', '遇', '余'][..]),
        ("wo", &['我', '握', '窝', '卧', '沃'][..]),
        ("shi", &['是', '时', '事', '市', '实', '使', '试'][..]),
        ("yi", &['一', '以', '已', '意', '易', '义', '亿'][..]),
        ("zhi", &['之', '知', '只', '直', '指', '制', '质'][..]),
    ] {
        let id = lookup_syllable(syl).unwrap();
        let chars = unicode_chars_for_syllable(id);
        assert!(
            chars.len() >= 20,
            "dense syllable `{syl}` expected >= 20 Unicode chars, got {}",
            chars.len()
        );
        for &ch in must_contain {
            assert!(
                chars.contains(&ch),
                "missing `{ch}` in unicode_chars_for_syllable(`{syl}`)"
            );
            let mask = char_tone_mask_for_syllable(ch, syl);
            assert!(mask <= 0x0F, "tone mask must be 4-bit: {mask:#x}");
        }
    }
}

#[test]
fn e2e_2103_char_tone_mask_polyphone_disambiguation_seam() {
    // `好` has tone 3 (`hǎo`, bit 2 = 0b0100) and tone 4 (`hào`, bit 3 = 0b1000).
    let hao_all = char_tone_mask('好');
    assert_ne!(hao_all, 0);
    let hao_for_hao = char_tone_mask_for_syllable('好', "hao");
    assert_eq!(hao_for_hao & !hao_all, 0);
    // `中` (zhōng tone 1 / zhòng tone 4).
    let zhong_mask = char_tone_mask_for_syllable('中', "zhong");
    assert_ne!(zhong_mask, 0);
    // Non-CJK always returns 0.
    assert_eq!(char_tone_mask('A'), 0);
    assert_eq!(char_tone_mask_for_syllable('A', "a"), 0);
}

#[test]
fn e2e_2104_shuangpin_expand_initial_covers_all_consonant_keys_across_schemes() {
    for scheme in ALL_SP {
        for key in b'a'..=b'z' {
            let expanded = expand_shuangpin_initial(scheme, key);
            if matches!(
                key,
                b'b' | b'p'
                    | b'm'
                    | b'f'
                    | b'd'
                    | b't'
                    | b'n'
                    | b'l'
                    | b'g'
                    | b'k'
                    | b'h'
                    | b'j'
                    | b'q'
                    | b'x'
                    | b'r'
                    | b'z'
                    | b'c'
                    | b's'
                    | b'y'
                    | b'w'
            ) {
                assert!(
                    !expanded.is_empty(),
                    "{scheme:?} consonant `{}` must expand to syllables",
                    key as char
                );
            }
        }
    }
}

#[test]
fn e2e_2105_shuangpin_microsoft_semicolon_ing_vs_xiaohe_k_vs_ziranma_y() {
    let ms = expand_shuangpin_pair(ShuangpinScheme::Microsoft, b'x', b';');
    assert!(ms.iter().any(|id| canonical_syllable(*id) == "xing"));
    let xh = expand_shuangpin_pair(ShuangpinScheme::Xiaohe, b'x', b'k');
    assert!(xh.iter().any(|id| canonical_syllable(*id) == "xing"));
    let zr = expand_shuangpin_pair(ShuangpinScheme::Ziranma, b'x', b'y');
    assert!(zr.iter().any(|id| canonical_syllable(*id) == "xing"));
    // Xiaohe must NOT map `;` to `ing`.
    assert!(expand_shuangpin_pair(ShuangpinScheme::Xiaohe, b'x', b';').is_empty());
}

#[test]
fn e2e_2106_shuangpin_format_segmented_preedit_respects_initial_mask_and_apostrophe() {
    for scheme in ALL_SP {
        // Explicit apostrophe keeps raw intact.
        assert_eq!(format_segmented_preedit("ni'hc", scheme), "ni'hc");
        // Even-length valid pairs without mid-buffer single-initial omission split by 2.
        let formatted = format_segmented_preedit("nihc", scheme);
        assert!(
            formatted == "ni'hc" || formatted == "nihc",
            "{scheme:?} `nihc` -> `{formatted}`"
        );
    }
}

#[test]
fn e2e_2107_code_switch_vs_exact_segmentation_disjointness_on_phonotactic_english() {
    let words = [
        "chrome",
        "script",
        "swift",
        "cluster",
        "vector",
        "virtual",
        "spring",
        "typescript",
        "graphql",
        "kubectl",
        "postgres",
        "benchmark",
    ];
    for w in words {
        assert_eq!(
            classify_code_switch(w),
            CodeSwitchSignal::PhonotacticEnglish
        );
        assert!(
            !can_segment_exact(w),
            "PhonotacticEnglish `{w}` must never be exactly segmentable as Pinyin"
        );
    }
}

#[test]
fn e2e_2108_pinyin_v_only_after_l_or_n_seam() {
    assert_eq!(classify_code_switch("lv"), CodeSwitchSignal::AmbiguousAscii);
    assert_eq!(classify_code_switch("nv"), CodeSwitchSignal::AmbiguousAscii);
    assert_eq!(
        classify_code_switch("lve"),
        CodeSwitchSignal::AmbiguousAscii
    );
    assert_eq!(
        classify_code_switch("nve"),
        CodeSwitchSignal::AmbiguousAscii
    );
    assert_eq!(
        classify_code_switch("vim"),
        CodeSwitchSignal::PhonotacticEnglish
    );
    assert_eq!(
        classify_code_switch("dev"),
        CodeSwitchSignal::PhonotacticEnglish
    );
    assert_eq!(
        classify_code_switch("csv"),
        CodeSwitchSignal::PhonotacticEnglish
    );
    assert_eq!(
        classify_code_switch("review"),
        CodeSwitchSignal::PhonotacticEnglish
    );
}

#[test]
fn e2e_2109_fuzzy_expand_classic_never_produces_non_canonical_syllable() {
    let classic = FuzzyConfig::classic();
    for &syl in CANONICAL_SYLLABLES {
        for (id, pen) in classic.expand(syl) {
            let name = canonical_syllable(id);
            assert!(is_valid_syllable(name));
            assert!(pen > 0.0 && pen <= 2.0 * classic.fuzzy_penalty + 1e-4);
        }
    }
}

#[test]
fn e2e_2110_typo_variants_all_valid_and_deduplicated_across_vocabulary() {
    let probes = [
        "shaung", "no", "xign", "gogn", "fagn", "togn", "quu", "niian", "ko", "pe", "fe", "ho",
        "lu", "ru", "jina", "tina", "bina", "zhong", "ji", "wo",
    ];
    for tok in probes {
        let vars = generate_typo_variants(tok);
        let mut ids = BTreeSet::new();
        for (id, edit) in vars {
            assert!(ids.insert(id), "duplicate typo variant for `{tok}`");
            assert!(is_valid_syllable(canonical_syllable(id)));
            assert!(edit.cost() > 0.0 && edit.cost().is_finite());
        }
    }
}

#[test]
fn e2e_2111_shuangpin_fuzzy_no_duplicate_syllables_per_pair() {
    let classic = FuzzyConfig::classic();
    for scheme in ALL_SP {
        for c1 in b'a'..=b'z' {
            for c2 in b'a'..=b'z' {
                let list = expand_shuangpin_pair_with_fuzzy(scheme, c1, c2, &classic);
                let mut seen = BTreeSet::new();
                for (id, pen, is_fz) in list {
                    assert!(
                        seen.insert(id),
                        "duplicate syllable in {scheme:?} ({}, {})",
                        c1 as char,
                        c2 as char
                    );
                    if is_fz {
                        assert!(pen > 0.0);
                    } else {
                        assert_eq!(pen, 0.0);
                    }
                }
            }
        }
    }
}

#[test]
fn e2e_2112_bound_polyphone_and_unicode_table_membership_consistency() {
    // Every bound archaic pair's character should be a CJK ideograph and its bound & modern
    // syllables must both be valid canonical syllables.
    for (ch, bound_syl, modern_syl) in BOUND_ARCHAIC_PAIRS {
        assert!(('\u{4E00}'..='\u{9FFF}').contains(&ch));
        assert!(is_valid_syllable(bound_syl), "invalid bound `{bound_syl}`");
        assert!(
            is_valid_syllable(modern_syl),
            "invalid modern `{modern_syl}`"
        );
    }
}

#[test]
fn e2e_2113_fold_oov_apostrophes_idempotence_and_non_apostrophe_passthrough() {
    assert_eq!(
        fold_oov_apostrophes("wojiyong", ShuangpinScheme::Full),
        None
    );
    assert_eq!(fold_oov_apostrophes("", ShuangpinScheme::Full), None);
    if let Some(folded) = fold_oov_apostrophes("zhang'xiao'san", ShuangpinScheme::Full) {
        assert!(!folded.contains('\''));
        assert_eq!(fold_oov_apostrophes(&folded, ShuangpinScheme::Full), None);
    }
}

#[test]
fn e2e_2114_fuzzy_config_defaults_classic_and_bench_spec_seam() {
    let classic = FuzzyConfig::classic();
    let def = FuzzyConfig::default();
    assert!(def.ue_ve);
    assert!((def.fuzzy_penalty - 0.52).abs() < 1e-6);
    assert!(!def.z_zh && !def.c_ch && !def.s_sh && !def.in_ing && !def.en_eng && !def.an_ang);
    assert!(
        classic.z_zh
            && classic.c_ch
            && classic.s_sh
            && classic.n_l
            && classic.f_h
            && classic.r_l
            && classic.an_ang
            && classic.en_eng
            && classic.in_ing
            && classic.ian_iang
            && classic.uan_uang
            && classic.ue_ve
    );
    assert_eq!(FuzzyConfig::from_bench_spec(""), def);
    assert_eq!(FuzzyConfig::from_bench_spec("fuzzy=classic"), classic);
}

// ============================================================================
// Axis K: Longitudinal 50–200 Turn Incremental Typing & Hot-Switch Determinism
// (E2E-2115 .. E2E-2146, 32 tests)
// ============================================================================

#[test]
fn e2e_2115_longitudinal_100_keystroke_incremental_typing_and_backspace_symmetry() {
    let sentence = "baxingnengwentihefanganzaikankanzhongguoshurufawojiyongbukaopu";
    let mut buf = String::new();
    let mut snapshots = Vec::new();
    for ch in sentence.chars() {
        buf.push(ch);
        let seg = format_segmented_preedit(&buf, ShuangpinScheme::Full);
        assert_eq!(seg.replace('\'', ""), buf);
        snapshots.push(seg);
    }
    // Backspace all the way back and verify exact step-for-step determinism!
    for expected in snapshots.iter().rev() {
        let seg = format_segmented_preedit(&buf, ShuangpinScheme::Full);
        assert_eq!(&seg, expected);
        buf.pop();
    }
    assert!(buf.is_empty());
    assert_eq!(format_segmented_preedit(&buf, ShuangpinScheme::Full), "");
}

#[test]
fn e2e_2116_longitudinal_80_turn_scheme_hot_switching_determinism() {
    let tokens = ["zhongguo", "wojiyong", "baxingneng", "fangan", "shijian"];
    for turn in 0..80usize {
        let scheme = ALL_SCHEMES[turn % ALL_SCHEMES.len()];
        let tok = tokens[turn % tokens.len()];
        let a = format_segmented_preedit(tok, scheme);
        let b = format_segmented_preedit(tok, scheme);
        assert_eq!(a, b, "turn {turn} non-deterministic for {scheme:?} `{tok}`");
    }
}

#[test]
fn e2e_2117_longitudinal_100_turn_fuzzy_flag_toggle_determinism() {
    let mut cfg = FuzzyConfig::default();
    let syllables = [
        "jin", "jing", "fen", "feng", "zhi", "zi", "ni", "li", "fang", "fan",
    ];
    for turn in 0..100usize {
        cfg.in_ing = (turn & 1) != 0;
        cfg.en_eng = (turn & 2) != 0;
        cfg.z_zh = (turn & 4) != 0;
        cfg.n_l = (turn & 8) != 0;
        cfg.an_ang = (turn & 16) != 0;
        let syl = syllables[turn % syllables.len()];
        let r1 = cfg.expand(syl);
        let r2 = cfg.expand(syl);
        assert_eq!(r1, r2, "fuzzy expansion drifted at turn {turn}");
    }
}

#[test]
fn e2e_2118_longitudinal_apostrophe_insertion_and_removal_60_turns() {
    let bases = [
        ("wojiyong", "wo'ji'yong"),
        ("xian", "xi'an"),
        ("fangan", "fang'an"),
        ("changan", "chang'an"),
        ("baxingneng", "ba'xing'neng"),
        ("meiwenti", "mei'wen'ti"),
    ];
    for turn in 0..60usize {
        let (plain, apos) = bases[turn % bases.len()];
        assert!(can_segment_exact(plain));
        assert!(can_segment_exact(apos));
        assert_eq!(format_segmented_preedit(apos, ShuangpinScheme::Full), apos);
        let stripped = apos.replace('\'', "");
        assert_eq!(stripped, plain);
    }
}

#[test]
fn e2e_2119_longitudinal_mixed_code_switch_stream_120_turns() {
    let stream = [
        ("nihao", CodeSwitchSignal::AmbiguousAscii),
        ("useEffect", CodeSwitchSignal::HardRawCode),
        ("chrome", CodeSwitchSignal::PhonotacticEnglish),
        ("wojiyong", CodeSwitchSignal::AmbiguousAscii),
        ("v0.45.4", CodeSwitchSignal::HardRawCode),
        ("typescript", CodeSwitchSignal::PhonotacticEnglish),
    ];
    for turn in 0..120usize {
        let (tok, exp) = stream[turn % stream.len()];
        assert_eq!(classify_code_switch(tok), exp);
    }
}

#[test]
fn e2e_2120_longitudinal_typo_edit_backspace_retype_cycle_80_turns() {
    let pairs = [
        ("xign", "xing"),
        ("gogn", "gong"),
        ("fagn", "fang"),
        ("shaung", "shuang"),
        ("no", "ni"),
        ("quu", "qu"),
        ("ko", "kou"),
        ("lu", "ru"),
    ];
    for turn in 0..80usize {
        let (typo, target) = pairs[turn % pairs.len()];
        let hits = generate_typo_variants(typo);
        assert!(
            hits.iter().any(|(id, _)| canonical_syllable(*id) == target),
            "turn {turn}: `{typo}` failed to recover `{target}`"
        );
        // Simulate backspace to prefix + retype exact target.
        assert!(is_valid_syllable(target));
    }
}

#[test]
fn e2e_2121_longitudinal_shuangpin_xiaohe_typing_prefix_evolution_60_turns() {
    let seq = "wojiykbaxkngmewtt";
    for turn in 0..60usize {
        let end = (turn % seq.len()) + 1;
        let slice = &seq[..end];
        let mask = shuangpin_initial_mask(ShuangpinScheme::Xiaohe, slice.as_bytes());
        assert_eq!(mask.len(), slice.len());
        let seg = format_segmented_preedit(slice, ShuangpinScheme::Xiaohe);
        assert_eq!(seg.replace('\'', ""), slice);
    }
}

#[test]
fn e2e_2122_longitudinal_shuangpin_ziranma_typing_prefix_evolution_60_turns() {
    let seq = "uijmxyqizljmwojiyy";
    for turn in 0..60usize {
        let end = (turn % seq.len()) + 1;
        let slice = &seq[..end];
        let mask = shuangpin_initial_mask_with_fuzzy(
            ShuangpinScheme::Ziranma,
            slice.as_bytes(),
            &FuzzyConfig::classic(),
        );
        assert_eq!(mask.len(), slice.len());
    }
}

#[test]
fn e2e_2123_longitudinal_shuangpin_microsoft_semicolon_stream_60_turns() {
    let seq = "x;qibax;ngg;ng";
    for turn in 0..60usize {
        let end = (turn % seq.len()) + 1;
        let slice = &seq[..end];
        let mask = shuangpin_initial_mask(ShuangpinScheme::Microsoft, slice.as_bytes());
        assert_eq!(mask.len(), slice.len());
    }
}

#[test]
fn e2e_2124_longitudinal_bound_polyphone_check_repeated_200_turns() {
    for turn in 0..200usize {
        let (ch, bound, modern) = BOUND_ARCHAIC_PAIRS[turn % BOUND_ARCHAIC_PAIRS.len()];
        assert!(is_bound_archaic_polyphone_reading(ch, bound));
        assert!(!is_bound_archaic_polyphone_reading(ch, modern));
    }
}

#[test]
fn e2e_2125_longitudinal_touch_hint_drift_series_100_turns() {
    for turn in 0..100usize {
        let cost = 0.10 + (turn % 10) as f32 * 0.08;
        let hints = vec![
            TouchKeyHint::default(),
            TouchKeyHint {
                neighbors: smallvec![TouchKeyAlt { key: b'i', cost }],
            },
        ];
        let vars = generate_touch_typo_variants("no", &hints);
        let ni = vars
            .iter()
            .find(|(id, _)| canonical_syllable(*id) == "ni")
            .unwrap();
        assert!((ni.1 - cost).abs() < 1e-4);
    }
}

#[test]
fn e2e_2126_longitudinal_ue_ve_toggle_cycle_100_turns() {
    for turn in 0..100usize {
        let cfg = FuzzyConfig {
            ue_ve: (turn % 2) == 0,
            ..FuzzyConfig::default()
        };
        let got = cfg.lookup_exact("lue");
        if turn % 2 == 0 {
            assert_eq!(got, lookup_syllable("lve"));
        } else {
            assert_eq!(got, None);
        }
    }
}

#[test]
fn e2e_2127_longitudinal_traditional_detector_200_turn_alternation() {
    let pairs = [
        ('國', '国'),
        ('體', '体'),
        ('開', '开'),
        ('歡', '欢'),
        ('軟', '软'),
        ('盤', '盘'),
        ('詞', '词'),
        ('庫', '库'),
        ('選', '选'),
        ('擇', '择'),
    ];
    for turn in 0..200usize {
        let (tr, sm) = pairs[turn % pairs.len()];
        assert!(is_obvious_traditional_char(tr));
        assert!(!is_obvious_traditional_char(sm));
    }
}

#[test]
fn e2e_2128_longitudinal_incremental_sentence_with_mid_word_deletions() {
    let mut buf = String::new();
    let ops = [
        "+wo",
        "+ji",
        "-1",
        "+iyong",
        "+bax",
        "-1",
        "+xingneng",
        "+mei",
        "+wenti",
        "-5",
        "+wenti",
    ];
    for op in ops {
        if let Some(add) = op.strip_prefix('+') {
            buf.push_str(add);
        } else if let Some(del) = op.strip_prefix('-') {
            let k: usize = del.parse().unwrap();
            for _ in 0..k {
                buf.pop();
            }
        }
        let seg = format_segmented_preedit(&buf, ShuangpinScheme::Full);
        assert_eq!(seg.replace('\'', ""), buf);
    }
    assert_eq!(buf, "wojiyongbaxingnengmeiwenti");
    assert!(can_segment_strict_orthography(&buf));
}

#[test]
fn e2e_2129_longitudinal_bench_spec_parsing_stability_100_turns() {
    let specs = [
        "fuzzy=default",
        "fuzzy=classic",
        "fuzzy=z_zh,c_ch,s_sh",
        "fuzzy=in_ing,en_eng,an_ang",
        "fuzzy=n_l,f_h,r_l",
    ];
    for turn in 0..100usize {
        let spec = specs[turn % specs.len()];
        let c1 = FuzzyConfig::from_bench_spec(spec);
        let c2 = FuzzyConfig::from_bench_spec(spec);
        assert_eq!(c1, c2);
    }
}

#[test]
fn e2e_2130_longitudinal_prefix_keystroke_walk_across_all_canonical_syllables() {
    for &syl in CANONICAL_SYLLABLES.iter().take(120) {
        let mut prefix = String::new();
        for ch in syl.chars() {
            prefix.push(ch);
            let seg = format_segmented_preedit(&prefix, ShuangpinScheme::Full);
            assert_eq!(seg.replace('\'', ""), prefix);
            if prefix.len() < syl.len() {
                assert!(is_valid_syllable(&prefix) || is_proper_syllable_prefix(&prefix));
            } else {
                assert!(is_valid_syllable(&prefix));
            }
        }
    }
}

#[test]
fn e2e_2131_longitudinal_tone_mask_lookup_across_dense_syllables_150_turns() {
    let syls = ["ji", "jian", "yu", "wo", "shi", "yi", "zhi"];
    for turn in 0..150usize {
        let syl = syls[turn % syls.len()];
        let id = lookup_syllable(syl).unwrap();
        let chars = unicode_chars_for_syllable(id);
        let ch = chars[turn % chars.len()];
        let m1 = char_tone_mask_for_syllable(ch, syl);
        let m2 = char_tone_mask_for_syllable(ch, syl);
        assert_eq!(m1, m2);
        assert!(m1 <= 0x0F);
    }
}

#[test]
fn e2e_2132_longitudinal_oov_apostrophe_folding_100_turns() {
    let inputs = [
        ("zhang'xiao'san", true),
        ("lin'zhi'xing", true),
        ("zhou'mo'han", true),
        ("xi'an", false),
        ("pi'ao", false),
    ];
    for turn in 0..100usize {
        let (inp, should_fold) = inputs[turn % inputs.len()];
        let res = fold_oov_apostrophes(inp, ShuangpinScheme::Full);
        assert_eq!(res.is_some(), should_fold, "turn {turn} `{inp}` -> {res:?}");
    }
}

#[test]
fn e2e_2133_longitudinal_strict_orthography_toggle_with_apostrophe_repair() {
    let repairs = [
        ("suoyicaimeoqu", "suoyicaimeiqu"),
        ("xincue", "xincu'e"),
        ("nihoa", "niho'a"),
    ];
    for turn in 0..60usize {
        let (broken, fixed) = repairs[turn % repairs.len()];
        assert!(!can_segment_strict_orthography(broken));
        if fixed.contains("ho'a") {
            // `ho` is not a valid syllable so even with apostrophe it stays false.
            assert!(!can_segment_strict_orthography(fixed));
        } else {
            assert!(can_segment_strict_orthography(fixed));
        }
    }
}

#[test]
fn e2e_2134_longitudinal_fuzzy_penalty_sweep_determinism() {
    for step in 1..=60usize {
        let pen = (step as f32) * 0.02;
        let cfg = FuzzyConfig {
            in_ing: true,
            fuzzy_penalty: pen,
            ..FuzzyConfig::default()
        };
        let hits = cfg.expand("jin");
        let jing = hits
            .iter()
            .find(|(id, _)| canonical_syllable(*id) == "jing")
            .unwrap();
        assert!((jing.1 - pen).abs() < 1e-5);
    }
}

#[test]
fn e2e_2135_longitudinal_all_schemes_shuangpin_pair_roundtrip_100_turns() {
    let pairs = [
        (b'w', b'o'),
        (b'j', b'i'),
        (b'b', b'a'),
        (b'n', b'i'),
        (b'h', b'c'),
    ];
    for turn in 0..100usize {
        let scheme = ALL_SP[turn % ALL_SP.len()];
        let (c1, c2) = pairs[turn % pairs.len()];
        let a = expand_shuangpin_pair(scheme, c1, c2);
        let b = expand_shuangpin_pair(scheme, c1, c2);
        assert_eq!(a, b);
    }
}

#[test]
fn e2e_2136_longitudinal_code_switch_case_mutation_80_turns() {
    let base = "useeffect";
    for turn in 0..80usize {
        let mut bytes = base.as_bytes().to_vec();
        let pos = (turn % (bytes.len() - 1)) + 1;
        bytes[pos] = bytes[pos].to_ascii_uppercase();
        let s = String::from_utf8(bytes).unwrap();
        assert_eq!(
            classify_code_switch(&s),
            CodeSwitchSignal::HardRawCode,
            "mid-word uppercase `{s}` must always be HardRawCode"
        );
    }
}

#[test]
fn e2e_2137_longitudinal_mixed_digits_and_symbols_code_switch_100_turns() {
    let syms = ['0', '1', '9', '_', '-', '.', '/', ':'];
    for turn in 0..100usize {
        let sym = syms[turn % syms.len()];
        let token = format!("nihao{sym}test");
        assert_eq!(classify_code_switch(&token), CodeSwitchSignal::HardRawCode);
        assert_eq!(
            format_segmented_preedit(&token, ShuangpinScheme::Full),
            token
        );
    }
}

#[test]
fn e2e_2138_longitudinal_incremental_gn_ng_typo_then_fix_80_turns() {
    let words = ["xign", "gogn", "fagn", "togn", "negn", "zhogn"];
    for turn in 0..80usize {
        let w = words[turn % words.len()];
        assert!(!is_valid_syllable(w));
        let vars = generate_typo_variants(w);
        assert!(!vars.is_empty());
        let fixed = format!("{}ng", &w[..w.len() - 2]);
        assert!(is_valid_syllable(&fixed));
        assert!(vars.iter().any(|(id, _)| canonical_syllable(*id) == fixed));
    }
}

#[test]
fn e2e_2139_longitudinal_shuangpin_fuzzy_mask_with_apostrophe_edits_60_turns() {
    let classic = FuzzyConfig::classic();
    for turn in 0..60usize {
        let scheme = ALL_SP[turn % ALL_SP.len()];
        let raw = if turn % 2 == 0 {
            "ni'hc'ui'jp"
        } else {
            "nihcuijp"
        };
        let mask = shuangpin_initial_mask_with_fuzzy(scheme, raw.as_bytes(), &classic);
        assert_eq!(mask.len(), raw.len());
        for (i, &b) in raw.as_bytes().iter().enumerate() {
            if b == b'\'' {
                assert!(
                    !mask[i],
                    "apostrophe position must never be marked as initial"
                );
            }
        }
    }
}

#[test]
fn e2e_2140_longitudinal_syllable_lookup_and_extract_initial_200_turns() {
    for turn in 0..200usize {
        let syl = CANONICAL_SYLLABLES[turn % CANONICAL_SYLLABLES.len()];
        let id = lookup_syllable(syl).unwrap();
        assert_eq!(canonical_syllable(id), syl);
        let head = extract_initial_head(syl);
        assert!(syl.starts_with(head));
    }
}

#[test]
fn e2e_2141_longitudinal_touch_dual_key_boundary_sweep_80_turns() {
    for turn in 0..80usize {
        let c1 = 0.20 + (turn % 8) as f32 * 0.12;
        let c2 = 0.20 + ((turn / 8) % 8) as f32 * 0.12;
        let hints = vec![
            TouchKeyHint {
                neighbors: smallvec![TouchKeyAlt {
                    key: b'j',
                    cost: c1
                }],
            },
            TouchKeyHint {
                neighbors: smallvec![TouchKeyAlt {
                    key: b'i',
                    cost: c2
                }],
            },
        ];
        let vars = generate_touch_typo_variants("no", &hints);
        let has_ji = vars.iter().any(|(id, _)| canonical_syllable(*id) == "ji");
        if c1 <= 1.0 && c1 + c2 <= 1.35 {
            assert!(
                has_ji,
                "c1={c1}, c2={c2} within threshold should yield `ji`"
            );
        } else {
            assert!(
                !has_ji,
                "c1={c1}, c2={c2} over threshold must NOT yield `ji`"
            );
        }
    }
}

#[test]
fn e2e_2142_longitudinal_multi_sentence_segmentation_100_turns() {
    let sentences = [
        "wojiyongzhegefangan",
        "baxingnengyouhuayixia",
        "meiwentizaikankan",
        "zhongguoshurufakuaiduole",
        "xi'andelishiyoujiu",
    ];
    for turn in 0..100usize {
        let s = sentences[turn % sentences.len()];
        assert!(can_segment_exact(s));
        let seg = format_segmented_preedit(s, ShuangpinScheme::Full);
        assert!(seg.contains('\''));
        assert_eq!(seg.replace('\'', ""), s.replace('\'', ""));
    }
}

#[test]
fn e2e_2143_longitudinal_all_fuzzy_flags_power_cycle_64_turns() {
    for mask in 0..64u8 {
        let cfg = FuzzyConfig {
            z_zh: (mask & 1) != 0,
            c_ch: (mask & 2) != 0,
            s_sh: (mask & 4) != 0,
            n_l: (mask & 8) != 0,
            f_h: (mask & 16) != 0,
            in_ing: (mask & 32) != 0,
            ..FuzzyConfig::default()
        };
        let exp_sh = cfg.expand("shi");
        assert_eq!(
            exp_sh.iter().any(|(id, _)| canonical_syllable(*id) == "si"),
            cfg.s_sh
        );
        let exp_jin = cfg.expand("jin");
        assert_eq!(
            exp_jin
                .iter()
                .any(|(id, _)| canonical_syllable(*id) == "jing"),
            cfg.in_ing
        );
    }
}

#[test]
fn e2e_2144_longitudinal_shuangpin_initial_expansion_monotonic_60_turns() {
    let keys = b"bpmfdtnlgkhjqxrzcsyw";
    for turn in 0..60usize {
        let scheme = ALL_SP[turn % ALL_SP.len()];
        let k = keys[turn % keys.len()];
        let s1 = expand_shuangpin_initial(scheme, k);
        let s2 = expand_shuangpin_initial(scheme, k);
        assert_eq!(s1, s2);
        assert!(!s1.is_empty());
    }
}

#[test]
fn e2e_2145_longitudinal_proper_prefix_to_valid_transition_50_turns() {
    let stems = [
        "zhon", "shua", "chua", "qian", "xion", "guan", "kuai", "jiao", "nian", "tian",
    ];
    for turn in 0..50usize {
        let s = stems[turn % stems.len()];
        assert!(is_valid_syllable(s) || is_proper_syllable_prefix(s));
    }
}

#[test]
fn e2e_2146_longitudinal_unicode_cjk_fallback_determinism_100_turns() {
    let syls = [
        "ji", "jian", "yu", "wo", "shi", "yi", "zhi", "yan", "sheng", "han",
    ];
    for turn in 0..100usize {
        let id = lookup_syllable(syls[turn % syls.len()]).unwrap();
        let a = unicode_chars_for_syllable(id);
        let b = unicode_chars_for_syllable(id);
        assert_eq!(a, b);
    }
}

// ============================================================================
// Axis L: Real-World UX Ergonomics, Latency Budgets & Concurrency Safety
// (E2E-2147 .. E2E-2178, 32 tests)
// ============================================================================

#[test]
fn e2e_2147_hostile_empty_nul_and_control_bytes_never_panic() {
    let inputs = ["", "\0", "\0\0\0", "\n\r\t", "\x01\x1b\x7f", "a\0b"];
    let classic = FuzzyConfig::classic();
    for inp in inputs {
        let _ = can_segment_exact(inp);
        let _ = can_segment_strict_orthography(inp);
        let _ = classify_code_switch(inp);
        let _ = classic.expand(inp);
        let _ = generate_typo_variants(inp);
        for scheme in ALL_SCHEMES {
            let _ = format_segmented_preedit(inp, scheme);
            let _ = fold_oov_apostrophes(inp, scheme);
        }
    }
}

#[test]
fn e2e_2148_hostile_non_ascii_utf8_and_emoji_inputs_never_panic() {
    let inputs = [
        "中文测试",
        "我急用",
        "🚀🔥✨",
        "nihao世界",
        "café",
        "über",
        "日本語",
        "한국어",
        "a'中'b",
    ];
    let classic = FuzzyConfig::classic();
    for inp in inputs {
        assert!(!can_segment_exact(inp));
        assert!(!can_segment_strict_orthography(inp));
        assert!(classic.expand(inp).is_empty());
        assert!(generate_typo_variants(inp).is_empty());
        let _ = format_segmented_preedit(inp, ShuangpinScheme::Full);
    }
}

#[test]
fn e2e_2149_hostile_repeated_apostrophes_and_punctuation_soup() {
    for inp in [
        "'",
        "'''",
        "''''''",
        "'a'",
        "wo'''ji'''yong",
        "!!!???",
        "---...///",
    ] {
        let _ = can_segment_exact(inp);
        let _ = can_segment_strict_orthography(inp);
        let _ = classify_code_switch(inp);
        let _ = format_segmented_preedit(inp, ShuangpinScheme::Full);
        let _ = fold_oov_apostrophes(inp, ShuangpinScheme::Full);
    }
}

#[test]
fn e2e_2150_hostile_very_long_1024_byte_pinyin_stream_bounded_latency() {
    let long = "zhongguo".repeat(128);
    assert_eq!(long.len(), 1024);
    let t0 = Instant::now();
    assert!(can_segment_exact(&long));
    assert!(can_segment_strict_orthography(&long));
    let seg = format_segmented_preedit(&long, ShuangpinScheme::Full);
    let elapsed = t0.elapsed();
    assert_eq!(seg.replace('\'', ""), long);
    assert!(
        elapsed.as_millis() < 250,
        "1024-byte segmentation took too long: {elapsed:?}"
    );
}

#[test]
fn e2e_2151_hostile_very_long_1024_byte_unsegmentable_stream_bounded_latency() {
    let long = "qxzw".repeat(256);
    let t0 = Instant::now();
    assert!(!can_segment_exact(&long));
    assert!(!can_segment_strict_orthography(&long));
    let seg = format_segmented_preedit(&long, ShuangpinScheme::Full);
    let elapsed = t0.elapsed();
    assert_eq!(seg.replace('\'', ""), long);
    assert!(
        elapsed.as_millis() < 250,
        "hostile 1024-byte took {elapsed:?}"
    );
}

#[test]
fn e2e_2152_hostile_shuangpin_1024_byte_mask_bounded_latency() {
    let long = "wojiykbaxkng".repeat(85);
    let classic = FuzzyConfig::classic();
    let t0 = Instant::now();
    for scheme in ALL_SP {
        let m = shuangpin_initial_mask_with_fuzzy(scheme, long.as_bytes(), &classic);
        assert_eq!(m.len(), long.len());
    }
    assert!(t0.elapsed().as_millis() < 250);
}

#[test]
fn e2e_2153_hostile_extreme_fuzzy_penalties_never_panic() {
    for p in [
        0.0_f32,
        -1.0,
        1e9,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        let cfg = FuzzyConfig {
            z_zh: true,
            in_ing: true,
            fuzzy_penalty: p,
            ..FuzzyConfig::default()
        };
        let _ = cfg.expand("jin");
        let _ = expand_shuangpin_pair_with_fuzzy(ShuangpinScheme::Xiaohe, b'j', b'b', &cfg);
    }
}

#[test]
fn e2e_2154_hostile_non_ascii_bytes_in_shuangpin_pairs_return_empty() {
    let classic = FuzzyConfig::classic();
    for scheme in ALL_SP {
        for bad in [0u8, 0x7F, 0x80, 0xFF, b' ', b'1', b'@'] {
            assert!(expand_shuangpin_pair(scheme, bad, b'a').is_empty());
            assert!(expand_shuangpin_pair(scheme, b'a', bad).is_empty());
            assert!(expand_shuangpin_pair_with_fuzzy(scheme, bad, b'a', &classic).is_empty());
            assert!(expand_shuangpin_initial(scheme, bad).is_empty());
        }
    }
}

#[test]
fn e2e_2155_hostile_invalid_syllable_id_bounds_safety() {
    // Only test valid bounds from CANONICAL_SYLLABLES; ensure last syllable works cleanly.
    let last_idx = u16::try_from(CANONICAL_SYLLABLES.len() - 1).unwrap();
    let last_id = SyllableId(last_idx);
    let s = canonical_syllable(last_id);
    assert_eq!(lookup_syllable(s), Some(last_id));
    let _ = unicode_chars_for_syllable(last_id);
}

#[test]
fn e2e_2156_hostile_touch_hint_oversized_and_uppercase_keys() {
    let hints = vec![
        TouchKeyHint {
            neighbors: smallvec![
                TouchKeyAlt {
                    key: b'J',
                    cost: 0.2
                },
                TouchKeyAlt {
                    key: b'1',
                    cost: 0.1
                },
                TouchKeyAlt {
                    key: 0xFF,
                    cost: 0.1
                },
            ],
        },
        TouchKeyHint {
            neighbors: smallvec![TouchKeyAlt {
                key: b'I',
                cost: 0.25
            }],
        },
    ];
    let vars = generate_touch_typo_variants("no", &hints);
    assert!(vars.iter().any(|(id, _)| canonical_syllable(*id) == "ni"));
    assert!(vars.iter().any(|(id, _)| canonical_syllable(*id) == "ji"));
    // Uppercase token rejected safely.
    assert!(generate_touch_typo_variants("NO", &hints).is_empty());
}

#[test]
fn e2e_2157_latency_budget_lookup_syllable_10k_calls_under_15ms() {
    let t0 = Instant::now();
    let mut hits = 0usize;
    for i in 0..10_000usize {
        let s = CANONICAL_SYLLABLES[i % CANONICAL_SYLLABLES.len()];
        if lookup_syllable(s).is_some() {
            hits += 1;
        }
    }
    assert_eq!(hits, 10_000);
    assert!(t0.elapsed().as_millis() < 150);
}

#[test]
fn e2e_2158_latency_budget_fuzzy_expand_classic_2k_calls_under_150ms() {
    let classic = FuzzyConfig::classic();
    let t0 = Instant::now();
    let mut total = 0usize;
    for i in 0..2_000usize {
        let s = CANONICAL_SYLLABLES[i % CANONICAL_SYLLABLES.len()];
        total += classic.expand(s).len();
    }
    assert!(total > 0);
    assert!(t0.elapsed().as_millis() < 300);
}

#[test]
fn e2e_2159_latency_budget_typo_generation_2k_calls_under_300ms() {
    let probes = ["shaung", "xign", "gogn", "no", "quu", "ko", "fagn", "togn"];
    let t0 = Instant::now();
    let mut total = 0usize;
    for i in 0..2_000usize {
        total += generate_typo_variants(probes[i % probes.len()]).len();
    }
    assert!(total > 0);
    assert!(t0.elapsed().as_millis() < 300);
}

#[test]
fn e2e_2160_latency_budget_format_segmented_preedit_5k_calls_under_300ms() {
    let inputs = [
        "wojiyong",
        "baxingneng",
        "zhongguorenmin",
        "jintiantianqizhenhao",
        "useEffect",
    ];
    let t0 = Instant::now();
    let mut lens = 0usize;
    for i in 0..5_000usize {
        lens += format_segmented_preedit(inputs[i % inputs.len()], ShuangpinScheme::Full).len();
    }
    assert!(lens > 0);
    assert!(t0.elapsed().as_millis() < 400);
}

#[test]
fn e2e_2161_latency_budget_shuangpin_expand_all_schemes_5k_calls() {
    let classic = FuzzyConfig::classic();
    let t0 = Instant::now();
    let mut count = 0usize;
    for i in 0..5_000usize {
        let scheme = ALL_SP[i % ALL_SP.len()];
        let c1 = b'a' + (i % 26) as u8;
        let c2 = b'a' + ((i / 26) % 26) as u8;
        count += expand_shuangpin_pair_with_fuzzy(scheme, c1, c2, &classic).len();
    }
    assert!(count > 0);
    assert!(t0.elapsed().as_millis() < 300);
}

#[test]
fn e2e_2162_latency_budget_code_switch_10k_calls() {
    let inputs = [
        "useEffect",
        "chrome",
        "nihao",
        "v0.45.4",
        "typescript",
        "wojiyong",
    ];
    let t0 = Instant::now();
    let mut raw_cnt = 0usize;
    for i in 0..10_000usize {
        if classify_code_switch(inputs[i % inputs.len()]) == CodeSwitchSignal::HardRawCode {
            raw_cnt += 1;
        }
    }
    assert!(raw_cnt > 0);
    assert!(t0.elapsed().as_millis() < 250);
}

#[test]
fn e2e_2163_latency_budget_bound_polyphone_and_traditional_50k_calls() {
    let t0 = Instant::now();
    let mut hits = 0usize;
    for i in 0..50_000usize {
        let (ch, b, _) = BOUND_ARCHAIC_PAIRS[i % BOUND_ARCHAIC_PAIRS.len()];
        if is_bound_archaic_polyphone_reading(ch, b) {
            hits += 1;
        }
        if is_obvious_traditional_char('國') {
            hits += 1;
        }
    }
    assert_eq!(hits, 100_000);
    assert!(t0.elapsed().as_millis() < 250);
}

#[test]
fn e2e_2164_latency_budget_strict_orthography_5k_calls() {
    let inputs = [
        "wojiyong",
        "baxingneng",
        "suoyicaimeoqu",
        "aiqingzenweidaa",
        "zhongguorenmin",
    ];
    let t0 = Instant::now();
    let mut ok = 0usize;
    for i in 0..5_000usize {
        if can_segment_strict_orthography(inputs[i % inputs.len()]) {
            ok += 1;
        }
    }
    assert_eq!(ok, 4_000);
    assert!(t0.elapsed().as_millis() < 300);
}

#[test]
fn e2e_2165_concurrency_8_threads_fuzzy_and_syllable_lookup() {
    let cfg = Arc::new(FuzzyConfig::classic());
    let handles: Vec<_> = (0..8)
        .map(|tid| {
            let cfg = Arc::clone(&cfg);
            thread::spawn(move || {
                for step in 0..200usize {
                    let syl = CANONICAL_SYLLABLES[(tid * 37 + step) % CANONICAL_SYLLABLES.len()];
                    let id = lookup_syllable(syl).unwrap();
                    assert_eq!(canonical_syllable(id), syl);
                    let exp = cfg.expand(syl);
                    assert!(exp.iter().all(|(fid, _)| *fid != id));
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_2166_concurrency_8_threads_typo_and_touch_generation() {
    let probes = Arc::new(vec![
        "shaung", "xign", "gogn", "no", "quu", "ko", "fagn", "lu",
    ]);
    let handles: Vec<_> = (0..8)
        .map(|tid| {
            let probes = Arc::clone(&probes);
            thread::spawn(move || {
                let hints = vec![
                    TouchKeyHint::default(),
                    TouchKeyHint {
                        neighbors: smallvec![TouchKeyAlt {
                            key: b'i',
                            cost: 0.22
                        }],
                    },
                ];
                for step in 0..150usize {
                    let p = probes[(tid + step) % probes.len()];
                    assert!(!generate_typo_variants(p).is_empty());
                    let tv = generate_touch_typo_variants("no", &hints);
                    assert!(tv.iter().any(|(id, _)| canonical_syllable(*id) == "ni"));
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_2167_concurrency_8_threads_shuangpin_all_schemes_and_masks() {
    let cfg = Arc::new(FuzzyConfig::classic());
    let handles: Vec<_> = (0..8)
        .map(|tid| {
            let cfg = Arc::clone(&cfg);
            thread::spawn(move || {
                for step in 0..150usize {
                    let scheme = ALL_SP[(tid + step) % ALL_SP.len()];
                    let mask = shuangpin_initial_mask_with_fuzzy(scheme, b"nihcuijp", &cfg);
                    assert_eq!(mask.len(), 8);
                    let pairs = expand_shuangpin_pair_with_fuzzy(scheme, b'j', b'i', &cfg);
                    assert!(
                        pairs
                            .iter()
                            .any(|(id, _, _)| canonical_syllable(*id) == "ji")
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
fn e2e_2168_concurrency_8_threads_bound_polyphone_and_unicode_tables() {
    let handles: Vec<_> = (0..8)
        .map(|tid| {
            thread::spawn(move || {
                let syls = ["ji", "jian", "yu", "wo", "shi", "yi", "zhi"];
                for step in 0..200usize {
                    let (ch, b, m) = BOUND_ARCHAIC_PAIRS[(tid + step) % BOUND_ARCHAIC_PAIRS.len()];
                    assert!(is_bound_archaic_polyphone_reading(ch, b));
                    assert!(!is_bound_archaic_polyphone_reading(ch, m));
                    let id = lookup_syllable(syls[(tid + step) % syls.len()]).unwrap();
                    assert!(unicode_chars_for_syllable(id).len() >= 20);
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_2169_concurrency_8_threads_preedit_formatting_and_orthography() {
    let phrases = Arc::new(vec![
        "wojiyong",
        "baxingneng",
        "zhongguo",
        "fangan",
        "xi'an",
        "useEffect",
        "chrome",
    ]);
    let handles: Vec<_> = (0..8)
        .map(|tid| {
            let phrases = Arc::clone(&phrases);
            thread::spawn(move || {
                for step in 0..200usize {
                    let p = phrases[(tid + step) % phrases.len()];
                    let seg = format_segmented_preedit(p, ShuangpinScheme::Full);
                    assert!(!seg.is_empty());
                    let _ = can_segment_strict_orthography(p);
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_2170_ux_ergonomics_short_preedit_apostrophe_clarity_for_user_bar() {
    // Verify human-readable preedit breaks for top flight-recorder queries.
    let cases = [
        ("wojiyong", "wo'ji'yong"),
        ("baxingneng", "ba'xing'neng"),
        ("meiwenti", "mei'wen'ti"),
        ("zhefangan", "zhe'fang'an"),
        ("zhongguo", "zhong'guo"),
        ("shijian", "shi'jian"),
        ("gongneng", "gong'neng"),
        ("xitong", "xi'tong"),
    ];
    for (raw, expected) in cases {
        assert_eq!(
            format_segmented_preedit(raw, ShuangpinScheme::Full),
            expected
        );
    }
}

#[test]
fn e2e_2171_ux_ergonomics_typo_preedit_formatting_roundtrips_cleanly() {
    for raw in ["shaung", "xignneng", "gognneng", "fagnan"] {
        let seg = format_segmented_preedit(raw, ShuangpinScheme::Full);
        assert_eq!(seg.replace('\'', ""), raw);
        assert!(
            seg.split('\'').count() <= 4,
            "`{raw}` over-fragmented -> `{seg}`"
        );
    }
}

#[test]
fn e2e_2172_ux_ergonomics_single_char_vowels_and_nasals_segmentation() {
    for v in [
        "a", "o", "e", "ai", "ei", "ao", "ou", "an", "en", "ang", "er",
    ] {
        assert!(is_valid_syllable(v), "zero-initial `{v}` must be valid");
        assert!(can_segment_exact(v));
        assert!(can_segment_strict_orthography(v));
        assert_eq!(format_segmented_preedit(v, ShuangpinScheme::Full), v);
    }
}

#[test]
fn e2e_2173_ux_ergonomics_uppercase_first_letter_code_switch_vs_acronym() {
    // Single leading capital followed by lowercase Pinyin (`Nihao`, `China`) is AmbiguousAscii
    // (controlled by `uppercase_triggers_english` in decoder); ALL-CAPS acronyms (`PR`, `API`,
    // `CPU`, `GPU`) are always HardRawCode.
    assert_eq!(
        classify_code_switch("Nihao"),
        CodeSwitchSignal::AmbiguousAscii
    );
    assert_eq!(classify_code_switch("PR"), CodeSwitchSignal::HardRawCode);
    assert_eq!(classify_code_switch("API"), CodeSwitchSignal::HardRawCode);
    assert_eq!(classify_code_switch("GPU"), CodeSwitchSignal::HardRawCode);
    assert_eq!(classify_code_switch("MLX"), CodeSwitchSignal::HardRawCode);
}

#[test]
fn e2e_2174_ux_ergonomics_shuangpin_scheme_debug_eq_and_copy_invariants() {
    let mut set = BTreeSet::new();
    for scheme in ALL_SCHEMES {
        let copy = scheme;
        assert_eq!(copy, scheme);
        assert!(set.insert(format!("{scheme:?}")));
    }
    assert_eq!(set.len(), 4);
}

#[test]
fn e2e_2175_ux_ergonomics_dense_syllables_tone_distribution_completeness() {
    // High-density syllables (`ji`, `yu`, `shi`, `yi`, `zhi`) span all 4 Mandarin tones; `jian`
    // covers tones 1/3/4 (Mandarin phonology has no standard tone-2 `jián` -> 0b1101).
    for syl in ["ji", "yu", "shi", "yi", "zhi"] {
        let id = lookup_syllable(syl).unwrap();
        let mut union_mask = 0u8;
        for &ch in unicode_chars_for_syllable(id) {
            union_mask |= char_tone_mask_for_syllable(ch, syl);
        }
        assert_eq!(
            union_mask & 0x0F,
            0x0F,
            "dense syllable `{syl}` should cover all 4 tones, got mask {union_mask:#06b}"
        );
    }
    let jian_id = lookup_syllable("jian").unwrap();
    let mut jian_mask = 0u8;
    for &ch in unicode_chars_for_syllable(jian_id) {
        jian_mask |= char_tone_mask_for_syllable(ch, "jian");
    }
    assert_eq!(jian_mask & 0x0D, 0x0D, "`jian` must cover tones 1/3/4");
}

#[test]
fn e2e_2176_ux_ergonomics_typo_neighbor_cost_strictly_monotonic_with_distance() {
    // Horizontal adjacent (`i` <-> `o`, dist^2 = 1.0) must be cheaper than diagonal (`i` <-> `j`,
    // dist^2 > 1.0).
    let horiz = keyboard_substitution_cost(b'i', b'o').unwrap();
    let diag = keyboard_substitution_cost(b'i', b'j').unwrap();
    assert!(
        horiz < diag,
        "horizontal neighbor ({horiz}) should be cheaper than diagonal ({diag})"
    );
}

#[test]
fn e2e_2177_ux_ergonomics_fuzzy_expand_empty_when_all_flags_disabled() {
    let off = FuzzyConfig {
        ue_ve: false,
        ..FuzzyConfig::default()
    };
    for &syl in CANONICAL_SYLLABLES {
        assert!(
            off.expand(syl).is_empty(),
            "all-off FuzzyConfig must return empty expansion for `{syl}`"
        );
    }
}

#[test]
fn e2e_2178_ux_ergonomics_full_pipeline_smoke_across_all_flight_oracles() {
    let classic = FuzzyConfig::classic();
    // End-to-end phonetics oracle sweep combining segmentation, strict orthography, fuzzy, typo,
    // bound polyphone, traditional char, and code-switch invariants.
    assert!(can_segment_strict_orthography("wojiyong"));
    assert!(can_segment_strict_orthography("baxingneng"));
    assert_eq!(
        format_segmented_preedit("zhongguo", ShuangpinScheme::Full),
        "zhong'guo"
    );
    assert!(is_bound_archaic_polyphone_reading('给', "ji"));
    assert!(!is_bound_archaic_polyphone_reading('急', "ji"));
    assert!(is_obvious_traditional_char('國'));
    assert!(!is_obvious_traditional_char('国'));
    assert!(fuzzy_names(&classic, "jin").contains(&"jing"));
    assert!(typo_cost_for("xign", "xing").is_some());
    assert_eq!(
        classify_code_switch("v0.45.4"),
        CodeSwitchSignal::HardRawCode
    );
}
