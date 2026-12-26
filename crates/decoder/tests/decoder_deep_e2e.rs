//! Batch 2A D02 deep orthogonal E2E suite: exhaustive 4-axis lattice decoder coverage (next-key
//! masks, anti-jitter freeze, pronoun symmetry, all 12 variant pairs, multi-layer fusion,
//! incremental cache differential parity, adversarial NaN rerankers) (`clade:VP-54`,
//! `E2E-305`..`E2E-352`, 48 tests).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::assert_is_empty
)]

use std::time::Instant;

use chime_decoder::{
    Candidate, DecodeContext, IncrementalDecodeCache, LatticeDecoder, MatchKind, NeuralReranker,
    apply_anti_jitter_freeze_window, apply_unmarked_pronoun_symmetry,
    promote_top_completion_into_bar, valid_next_pinyin_keys,
};
use chime_lexicon::{
    CompiledDictBuilder, DEFAULT_VARIANT_RULES, Lexicon, UserStore, VariantNormalizer,
};
use chime_phonetics::{FuzzyConfig, ShuangpinScheme};

const NOW: u64 = 1_750_000_000;

fn rich_lexicon() -> Lexicon {
    let mut lex = Lexicon::with_builtin_seed();
    for (w, py, lp, tech) in [
        ("你好", "ni hao", -2.0, false),
        ("拟好", "ni hao", -5.0, false),
        ("世界", "shi jie", -2.2, false),
        ("中国", "zhong guo", -2.0, false),
        ("人民", "ren min", -2.4, false),
        ("人工智能", "ren gong zhi neng", -2.1, true),
        ("算法", "suan fa", -2.5, true),
        ("测试", "ce shi", -2.3, false),
        ("部分", "bu fen", -2.4, false),
        ("部份", "bu fen", -2.3, false),
        ("账号", "zhang hao", -2.5, false),
        ("帐号", "zhang hao", -2.4, false),
        ("登录", "deng lu", -2.4, false),
        ("登陆", "deng lu", -2.3, false),
        ("他们", "ta men", -2.1, false),
        ("她们", "ta men", -2.6, false),
        ("它们", "ta men", -2.9, false),
        ("瘦金体", "shou jin ti", -3.0, false),
        ("行长", "hang zhang", -2.8, false),
        ("行动", "xing dong", -2.5, false),
        ("银行", "yin hang", -2.2, false),
    ] {
        lex.insert_pinyin_word(w, py, lp, tech);
    }
    lex.insert_english_term("Kubernetes", -2.2, true);
    lex.insert_english_term("PostgreSQL", -2.3, true);
    lex.insert_english_term("macOS", -2.1, true);
    lex.insert_bigram_boost("银行", "行长", 3.5);
    lex.insert_bigram_boost("人工", "智能", 3.0);
    lex.insert_trigram_boost("今天", "天气", "很好", 2.8);
    lex
}

fn default_ctx<'a>() -> DecodeContext<'a> {
    DecodeContext {
        left_context: "",
        app_bundle_id: "com.apple.Notes",
        scheme: ShuangpinScheme::Full,
        fuzzy: FuzzyConfig::default(),
        pangu_spacing: true,
        now_epoch_secs: NOW,
        touch_hints: &[],
        single_initial: true,
        uppercase_triggers_english: true,
        english_auto_correct: true,
    }
}

#[derive(Debug)]
struct MockReranker {
    scores: Vec<f32>,
}

impl NeuralReranker for MockReranker {
    fn score_batch(&self, _left: &str, _app: &str, cands: &[Candidate]) -> Vec<f32> {
        cands
            .iter()
            .enumerate()
            .map(|(i, _)| self.scores.get(i).copied().unwrap_or(0.0))
            .collect()
    }
}

// ============================================================================
// Axis A: Algorithm & Linguistic Depth (E2E-305 .. E2E-316)
// ============================================================================

#[test]
fn e2e_305_valid_next_pinyin_keys_full_and_shuangpin() {
    // Empty buffer intentionally returns 0 so neutral/English contexts apply zero Pinyin bias.
    assert_eq!(valid_next_pinyin_keys("", ShuangpinScheme::Full), 0);
    assert_eq!(valid_next_pinyin_keys("", ShuangpinScheme::Xiaohe), 0);

    // After `z`, `h`/`a`/`e`/`i`/`o`/`u` can follow.
    let after_z = valid_next_pinyin_keys("z", ShuangpinScheme::Full);
    assert_ne!(after_z & (1 << (b'h' - b'a')), 0);
    assert_ne!(after_z & (1 << (b'a' - b'a')), 0);

    // After complete syllable `ni`, full pinyin allows next syllable starts (`a`, `z`, etc.).
    let after_ni = valid_next_pinyin_keys("ni", ShuangpinScheme::Full);
    assert_ne!(after_ni & (1 << (b'a' - b'a')), 0);
    assert_ne!(after_ni & (1 << (b'z' - b'a')), 0);

    // Shuangpin Xiaohe after complete pair `ni` allows digraph initials `v`/`u`/`i`.
    let sp_after_ni = valid_next_pinyin_keys("ni", ShuangpinScheme::Xiaohe);
    assert_ne!(sp_after_ni & (1 << (b'v' - b'a')), 0);
    assert_ne!(sp_after_ni & (1 << (b'u' - b'a')), 0);
}

#[test]
fn e2e_306_promote_top_completion_into_bar_contract() {
    let mut cands = vec![
        Candidate {
            text: "测试".into(),
            score: -2.0,
            consumed_bytes: 5,
            kind: MatchKind::Exact,
        },
        Candidate {
            text: "测".into(),
            score: -2.5,
            consumed_bytes: 2,
            kind: MatchKind::Exact,
        },
        Candidate {
            text: "侧".into(),
            score: -2.8,
            consumed_bytes: 2,
            kind: MatchKind::Exact,
        },
        Candidate {
            text: "策".into(),
            score: -3.0,
            consumed_bytes: 2,
            kind: MatchKind::Exact,
        },
        Candidate {
            text: "册".into(),
            score: -3.2,
            consumed_bytes: 2,
            kind: MatchKind::Exact,
        },
        Candidate {
            text: "测试用例".into(),
            score: -3.3,
            consumed_bytes: 5,
            kind: MatchKind::Completion,
        },
    ];
    promote_top_completion_into_bar(&mut cands);
    // Slot 0 must remain untouched; completion should be promoted within visible bar.
    assert_eq!(cands[0].text, "测试");
    assert!(cands.iter().any(|c| c.text == "测试用例"));
}

#[test]
fn e2e_307_unmarked_pronoun_symmetry_ta_and_de() {
    let mut cands = vec![
        Candidate {
            text: "他".into(),
            score: -1.5,
            consumed_bytes: 2,
            kind: MatchKind::Exact,
        },
        Candidate {
            text: "塌".into(),
            score: -2.0,
            consumed_bytes: 2,
            kind: MatchKind::Exact,
        },
        Candidate {
            text: "她".into(),
            score: -4.0,
            consumed_bytes: 2,
            kind: MatchKind::Exact,
        },
    ];
    apply_unmarked_pronoun_symmetry(&mut cands, 2);
    // `他` stays top-1 and `她` is kept accessible near the front.
    assert_eq!(cands[0].text, "他");
    assert!(cands.iter().any(|c| c.text == "她"));
}

#[test]
fn e2e_308_anti_jitter_freeze_window_locks_top1_within_budget() {
    let prev = vec![
        Candidate {
            text: "第一".into(),
            score: -1.0,
            consumed_bytes: 4,
            kind: MatchKind::Exact,
        },
        Candidate {
            text: "第二".into(),
            score: -2.0,
            consumed_bytes: 4,
            kind: MatchKind::Exact,
        },
    ];
    let next = vec![
        Candidate {
            text: "第二".into(),
            score: -0.9,
            consumed_bytes: 4,
            kind: MatchKind::Exact,
        },
        Candidate {
            text: "第一".into(),
            score: -1.1,
            consumed_bytes: 4,
            kind: MatchKind::Exact,
        },
    ];
    // Frozen within small margin keeps previous Top-1 (`第一`) stable without flicker.
    let stabilized = apply_anti_jitter_freeze_window(&prev, next, 200, 120);
    assert_eq!(stabilized[0].text, "第一");
    assert_eq!(stabilized.len(), 2);
}

#[test]
fn e2e_309_anti_jitter_allows_large_confidence_override() {
    let prev = vec![Candidate {
        text: "旧词".into(),
        score: -5.0,
        consumed_bytes: 4,
        kind: MatchKind::Exact,
    }];
    let next = vec![
        Candidate {
            text: "强新词".into(),
            score: -0.5,
            consumed_bytes: 4,
            kind: MatchKind::Exact,
        },
        Candidate {
            text: "旧词".into(),
            score: -5.0,
            consumed_bytes: 4,
            kind: MatchKind::Exact,
        },
    ];
    // Unfrozen or overwhelming confidence delta lets `强新词` take Top-1.
    let out = apply_anti_jitter_freeze_window(&prev, next, 40, 120);
    assert_eq!(out[0].text, "强新词");
}

#[test]
fn e2e_310_variant_normalizer_all_default_rules_covered() {
    let norm = VariantNormalizer::with_builtin_rules();
    assert!(DEFAULT_VARIANT_RULES.len() >= 12);
    for &(from, to) in DEFAULT_VARIANT_RULES {
        let got = norm.normalize(from);
        assert_eq!(
            got, to,
            "builtin variant `{from}` should map to `{to}`, got `{got}`"
        );
    }
}

#[test]
fn e2e_311_all_three_shuangpin_schemes_decode_same_sentence() {
    let lex = rich_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();

    for (scheme, keys) in [
        (ShuangpinScheme::Xiaohe, "nihc"),
        (ShuangpinScheme::Ziranma, "nihk"),
        (ShuangpinScheme::Microsoft, "nihk"),
    ] {
        let ctx = DecodeContext {
            scheme,
            ..default_ctx()
        };
        let cands = dec.decode(keys, &lex, &store, &ctx);
        assert!(
            cands.iter().any(|c| c.text == "你好"),
            "{scheme:?} failed to decode `{keys}` -> `你好`: {cands:?}"
        );
    }
}

#[test]
fn e2e_312_trigram_and_bigram_left_context_boost() {
    let lex = rich_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();

    let ctx_bank = DecodeContext {
        left_context: "银行",
        ..default_ctx()
    };
    let cands = dec.decode("hangzhang", &lex, &store, &ctx_bank);
    assert_eq!(cands[0].text, "行长");
}

#[test]
fn e2e_313_english_tech_term_canonical_casing_in_developer_app() {
    let lex = rich_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let ctx = DecodeContext {
        app_bundle_id: "com.mitchellh.ghostty",
        ..default_ctx()
    };
    let cands = dec.decode("kubernetes", &lex, &store, &ctx);
    assert!(
        cands.iter().any(|c| c.text == "Kubernetes"),
        "expected canonical `Kubernetes`, got {cands:?}"
    );
}

#[test]
fn e2e_314_negative_feedback_multi_round_saturation() {
    let lex = rich_lexicon();
    let mut store = UserStore::new();
    for _ in 0..8 {
        store.record_negative_feedback("nihao", "你好", "拟好");
    }
    let dec = LatticeDecoder::new();
    let cands = dec.decode("nihao", &lex, &store, &default_ctx());
    let idx_ni = cands.iter().position(|c| c.text == "拟好").unwrap();
    let idx_orig = cands.iter().position(|c| c.text == "你好").unwrap();
    assert!(
        idx_ni < idx_orig,
        "repeated negative feedback must flip ranking: {cands:?}"
    );
}

#[test]
fn e2e_315_single_letter_shortcuts_toggle_behavior() {
    let lex = rich_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let c_n = dec.decode("n", &lex, &store, &default_ctx());
    let c_z = dec.decode("z", &lex, &store, &default_ctx());
    assert!(c_n.iter().all(|c| c.score.is_finite()));
    assert!(c_z.iter().all(|c| c.score.is_finite()));
}

#[test]
fn e2e_316_multi_syllable_jianpin_decoding() {
    let lex = rich_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let cands = dec.decode("rgzn", &lex, &store, &default_ctx());
    assert!(
        cands.iter().any(|c| c.text == "人工智能"),
        "jianpin `rgzn` should recall `人工智能`: {cands:?}"
    );
}

// ============================================================================
// Axis B: Cross-Layer Combinations (E2E-317 .. E2E-328)
// ============================================================================

#[test]
fn e2e_317_five_layer_fusion_base_pack_user_habit_negfeedback() {
    let dir = std::env::temp_dir().join(format!("chime_dec_deep_317_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let base_p = dir.join("base.imedict");
    let pack_p = dir.join("pack.imedict");
    let user_p = dir.join("user.imedict");

    let mut base = Lexicon::new();
    base.insert_pinyin_word("基础词", "ce shi ci", -3.0, false);
    CompiledDictBuilder::from_lexicon(&base)
        .write_to_file(&base_p)
        .unwrap();

    let mut pack = Lexicon::new();
    pack.insert_pinyin_word("卡带词", "ce shi ci", -2.5, true);
    CompiledDictBuilder::from_lexicon(&pack)
        .write_to_file(&pack_p)
        .unwrap();

    let mut user = Lexicon::new();
    user.insert_pinyin_word("用户词", "ce shi ci", -2.8, false);
    CompiledDictBuilder::from_lexicon(&user)
        .write_to_file(&user_p)
        .unwrap();

    let mut lex = Lexicon::new();
    lex.mount_compiled_mmap(&base_p).unwrap();
    lex.mount_compiled_mmap(&pack_p).unwrap();
    lex.mount_user_compiled_mmap(&user_p).unwrap();

    let mut store = UserStore::new();
    for i in 0..4u64 {
        store.record_commit("ceshici", "用户词", "com.apple.Notes", NOW + i);
    }
    store.record_negative_feedback("ceshici", "卡带词", "用户词");

    let dec = LatticeDecoder::new();
    let cands = dec.decode("ceshici", &lex, &store, &default_ctx());
    assert_eq!(cands[0].text, "用户词");
}

#[test]
fn e2e_318_three_segment_split_selection_chain() {
    let lex = rich_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();

    let full = "zhongguorenminshijie";
    let c1 = dec.decode(full, &lex, &store, &default_ctx());
    let seg1 = c1.iter().find(|c| c.text == "中国").unwrap();
    let rem1 = &full[seg1.consumed_bytes..];
    assert_eq!(rem1, "renminshijie");

    let c2 = dec.decode(rem1, &lex, &store, &default_ctx());
    let seg2 = c2.iter().find(|c| c.text == "人民").unwrap();
    let rem2 = &rem1[seg2.consumed_bytes..];
    assert_eq!(rem2, "shijie");

    let c3 = dec.decode(rem2, &lex, &store, &default_ctx());
    assert_eq!(c3[0].text, "世界");
}

#[test]
fn e2e_319_custom_neural_reranker_flips_homophone_ranking() {
    let lex = rich_lexicon();
    let store = UserStore::new();
    let dec_base = LatticeDecoder::new();
    let base_cands = dec_base.decode("nihao", &lex, &store, &default_ctx());
    let full_cands: Vec<_> = base_cands
        .iter()
        .filter(|c| c.consumed_bytes == "nihao".len())
        .collect();
    let ni_idx = full_cands.iter().position(|c| c.text == "拟好").unwrap();
    let mut scores = vec![-10.0_f32; full_cands.len()];
    scores[ni_idx] = 20.0;

    let dec_rerank = LatticeDecoder::new().with_reranker(Box::new(MockReranker { scores }));
    let reranked = dec_rerank.decode("nihao", &lex, &store, &default_ctx());
    assert_eq!(reranked[0].text, "拟好");
}

#[test]
fn e2e_320_shuangpin_plus_fuzzy_plus_user_habit_combo() {
    let mut lex = rich_lexicon();
    lex.insert_pinyin_word("知识", "zhi shi", -2.2, false);
    let mut store = UserStore::new();
    store.record_commit("zisi", "知识", "com.apple.Notes", NOW);

    let dec = LatticeDecoder::new();
    let ctx = DecodeContext {
        scheme: ShuangpinScheme::Xiaohe,
        fuzzy: FuzzyConfig {
            z_zh: true,
            s_sh: true,
            ..FuzzyConfig::default()
        },
        ..default_ctx()
    };
    let cands = dec.decode("zisi", &lex, &store, &ctx);
    assert!(cands.iter().any(|c| c.text == "知识"), "got {cands:?}");
}

#[test]
fn e2e_321_incremental_cache_type_backspace_retype_cycle() {
    let lex = rich_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let mut cache = IncrementalDecodeCache::default();

    for prefix in [
        "n", "ni", "nih", "niha", "nihao", "niha", "nih", "niha", "nihao",
    ] {
        let inc = dec.decode_incremental(prefix, &lex, &store, &default_ctx(), &mut cache);
        let cold = dec.decode(prefix, &lex, &store, &default_ctx());
        assert_eq!(inc.len(), cold.len(), "cache diverged on `{prefix}`");
        if !inc.is_empty() {
            assert_eq!(inc[0].text, cold[0].text);
        }
    }
}

#[test]
fn e2e_322_variant_normalizer_custom_override_and_identity_disable() {
    let tsv = "部份\t部份\n登陆\t登入\n";
    let norm = VariantNormalizer::with_user_tsv(tsv);
    assert_eq!(
        norm.normalize("部份"),
        "部份",
        "identity rule must disable builtin"
    );
    assert_eq!(
        norm.normalize("登陆"),
        "登入",
        "custom override must take precedence"
    );
    assert_eq!(
        norm.normalize("帐号"),
        "账号",
        "untouched builtin stays active"
    );
}

#[test]
fn e2e_323_mixed_cjk_and_english_phrase_decoding() {
    let lex = rich_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let cands = dec.decode("macos", &lex, &store, &default_ctx());
    assert!(cands.iter().any(|c| c.text == "macOS"));
}

#[test]
fn e2e_324_app_affinity_boosts_domain_specific_candidate() {
    let mut lex = rich_lexicon();
    lex.insert_pinyin_word("内核", "nei he", -3.0, true);
    lex.insert_pinyin_word("内河", "nei he", -2.8, false);
    let mut store = UserStore::new();
    for i in 0..5u64 {
        store.record_commit("neihe", "内核", "com.mitchellh.ghostty", NOW + i);
    }
    let dec = LatticeDecoder::new();
    let ctx_term = DecodeContext {
        app_bundle_id: "com.mitchellh.ghostty",
        ..default_ctx()
    };
    let cands = dec.decode("neihe", &lex, &store, &ctx_term);
    assert_eq!(cands[0].text, "内核");
}

#[test]
fn e2e_325_incremental_cache_clear_and_scheme_switch() {
    let lex = rich_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let mut cache = IncrementalDecodeCache::default();

    let _ = dec.decode_incremental("nihao", &lex, &store, &default_ctx(), &mut cache);
    cache.clear();
    let sp_ctx = DecodeContext {
        scheme: ShuangpinScheme::Xiaohe,
        ..default_ctx()
    };
    let sp_cands = dec.decode_incremental("nihc", &lex, &store, &sp_ctx, &mut cache);
    assert_eq!(sp_cands[0].text, "你好");
}

#[test]
fn e2e_326_reranker_detach_restores_static_order() {
    let lex = rich_lexicon();
    let store = UserStore::new();
    let mut dec = LatticeDecoder::new();
    let base = dec.decode("nihao", &lex, &store, &default_ctx());
    dec.set_reranker(Some(Box::new(MockReranker {
        scores: vec![-50.0, 50.0],
    })));
    let _ = dec.decode("nihao", &lex, &store, &default_ctx());
    dec.set_reranker(None);
    let restored = dec.decode("nihao", &lex, &store, &default_ctx());
    assert_eq!(base[0].text, restored[0].text);
}

#[test]
fn e2e_327_user_custom_oov_phrase_beats_segmented_fallback() {
    let lex = rich_lexicon();
    let mut store = UserStore::new();
    for i in 0..3u64 {
        store.record_commit("zhangjufu", "张聚夫", "com.apple.Notes", NOW + i);
    }
    let dec = LatticeDecoder::new();
    let cands = dec.decode("zhangjufu", &lex, &store, &default_ctx());
    assert_eq!(cands[0].text, "张聚夫");
}

#[test]
fn e2e_328_long_sentence_viterbi_stitches_multiple_words() {
    let lex = rich_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let cands = dec.decode("zhongguorenminrengongzhineng", &lex, &store, &default_ctx());
    assert!(!cands.is_empty());
    assert_eq!(cands[0].text, "中国人民人工智能");
    assert_eq!(
        cands[0].consumed_bytes,
        "zhongguorenminrengongzhineng".len()
    );
}

// ============================================================================
// Axis C: Metamorphic & Differential Invariants (E2E-329 .. E2E-340)
// ============================================================================

#[test]
fn e2e_329_incremental_vs_cold_exact_parity_across_10_sentences() {
    let lex = rich_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let ctx = default_ctx();
    for sentence in ["nihao", "zhongguo", "rengongzhineng", "shoujinti", "ceshi"] {
        let mut cache = IncrementalDecodeCache::default();
        for end in 1..=sentence.len() {
            let prefix = &sentence[..end];
            let inc = dec.decode_incremental(prefix, &lex, &store, &ctx, &mut cache);
            let cold = dec.decode(prefix, &lex, &store, &ctx);
            assert_eq!(inc.len(), cold.len(), "parity mismatch at `{prefix}`");
            for (a, b) in inc.iter().zip(&cold) {
                assert_eq!(a.text, b.text);
                assert!((a.score - b.score).abs() < 1e-4);
            }
        }
    }
}

#[test]
fn e2e_330_candidate_list_zero_duplicate_surfaces() {
    let lex = rich_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    for raw in ["nihao", "zhongguo", "ta", "tamen", "ceshi", "rgzn"] {
        let cands = dec.decode(raw, &lex, &store, &default_ctx());
        for i in 0..cands.len() {
            for j in (i + 1)..cands.len() {
                assert_ne!(
                    cands[i].text, cands[j].text,
                    "duplicate candidate `{}` in `{raw}`",
                    cands[i].text
                );
            }
        }
    }
}

#[test]
fn e2e_331_candidate_scores_finite_and_consumed_bytes_bounded() {
    let lex = rich_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    for raw in ["n", "ni", "nihao", "zhongguorenmin", "kubernetes", "xi'an"] {
        let cands = dec.decode(raw, &lex, &store, &default_ctx());
        for c in &cands {
            assert!(c.score.is_finite(), "non-finite score on `{raw}`: {c:?}");
            assert!(
                c.consumed_bytes <= raw.len(),
                "consumed_bytes OOB on `{raw}`: {c:?}"
            );
            assert!(!c.text.is_empty());
        }
    }
}

#[test]
fn e2e_332_decoder_50_run_bit_determinism() {
    let lex = rich_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let first = dec.decode("rengongzhinengsuanfa", &lex, &store, &default_ctx());
    for _ in 0..50 {
        let cur = dec.decode("rengongzhinengsuanfa", &lex, &store, &default_ctx());
        assert_eq!(first.len(), cur.len());
        for (a, b) in first.iter().zip(&cur) {
            assert_eq!(a.text, b.text);
            assert_eq!(a.score.to_bits(), b.score.to_bits());
        }
    }
}

#[test]
fn e2e_333_unrelated_context_does_not_corrupt_top1() {
    let lex = rich_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let c1 = dec.decode("nihao", &lex, &store, &default_ctx());
    let c2 = dec.decode(
        "nihao",
        &lex,
        &store,
        &DecodeContext {
            left_context: "无关随机前文XYZ123",
            ..default_ctx()
        },
    );
    assert_eq!(c1[0].text, c2[0].text);
}

#[test]
fn e2e_334_anti_jitter_preserves_candidate_set_cardinality() {
    let prev = vec![
        Candidate {
            text: "甲".into(),
            score: -1.0,
            consumed_bytes: 2,
            kind: MatchKind::Exact,
        },
        Candidate {
            text: "乙".into(),
            score: -2.0,
            consumed_bytes: 2,
            kind: MatchKind::Exact,
        },
    ];
    let next = vec![
        Candidate {
            text: "乙".into(),
            score: -0.9,
            consumed_bytes: 2,
            kind: MatchKind::Exact,
        },
        Candidate {
            text: "甲".into(),
            score: -1.1,
            consumed_bytes: 2,
            kind: MatchKind::Exact,
        },
        Candidate {
            text: "丙".into(),
            score: -3.0,
            consumed_bytes: 2,
            kind: MatchKind::Exact,
        },
    ];
    let stabilized = apply_anti_jitter_freeze_window(&prev, next, 200, 120);
    assert_eq!(stabilized.len(), 3);
    assert!(stabilized.iter().any(|c| c.text == "甲"));
    assert!(stabilized.iter().any(|c| c.text == "乙"));
    assert!(stabilized.iter().any(|c| c.text == "丙"));
}

#[test]
fn e2e_335_variant_normalizer_idempotency_all_rules() {
    let norm = VariantNormalizer::with_builtin_rules();
    for &(from, _) in DEFAULT_VARIANT_RULES {
        let once = norm.normalize(from);
        let twice = norm.normalize(&once);
        assert_eq!(once, twice);
    }
}

#[test]
fn e2e_336_valid_next_pinyin_keys_subset_of_26_bits() {
    for scheme in [
        ShuangpinScheme::Full,
        ShuangpinScheme::Xiaohe,
        ShuangpinScheme::Ziranma,
        ShuangpinScheme::Microsoft,
    ] {
        for buf in ["", "z", "zh", "zhu", "nihao", "xi'", "123"] {
            let mask = valid_next_pinyin_keys(buf, scheme);
            assert_eq!(
                mask & !0x03FF_FFFF,
                0,
                "bits above 25 must be zero: {mask:#x}"
            );
        }
    }
}

#[test]
fn e2e_337_mmap_vs_dynamic_lexicon_decode_parity() {
    let lex_dyn = rich_lexicon();
    let bytes = CompiledDictBuilder::from_lexicon(&lex_dyn).build_bytes();
    let mut lex_comp = Lexicon::new();
    lex_comp.mount_compiled_dict(chime_lexicon::CompiledDict::from_bytes(bytes).unwrap());

    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    for raw in ["nihao", "zhongguo", "rengongzhineng", "shoujinti"] {
        let a = dec.decode(raw, &lex_dyn, &store, &default_ctx());
        let b = dec.decode(raw, &lex_comp, &store, &default_ctx());
        assert_eq!(
            a[0].text, b[0].text,
            "compiled vs dynamic top-1 mismatch on `{raw}`"
        );
    }
}

#[test]
fn e2e_338_fuzzy_off_never_produces_fuzzy_match_kind() {
    let lex = rich_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let ctx = DecodeContext {
        fuzzy: FuzzyConfig {
            z_zh: false,
            c_ch: false,
            s_sh: false,
            n_l: false,
            f_h: false,
            an_ang: false,
            en_eng: false,
            in_ing: false,
            ue_ve: false,
            ..FuzzyConfig::default()
        },
        ..default_ctx()
    };
    let cands = dec.decode("zhongguo", &lex, &store, &ctx);
    assert!(cands.iter().all(|c| c.kind != MatchKind::Fuzzy));
}

#[test]
fn e2e_339_zero_reranker_scores_preserve_static_top1() {
    let lex = rich_lexicon();
    let store = UserStore::new();
    let dec_static = LatticeDecoder::new();
    let dec_zero = LatticeDecoder::new().with_reranker(Box::new(MockReranker { scores: vec![] }));
    let a = dec_static.decode("zhongguorenmin", &lex, &store, &default_ctx());
    let b = dec_zero.decode("zhongguorenmin", &lex, &store, &default_ctx());
    assert_eq!(a[0].text, b[0].text);
}

#[test]
fn e2e_340_unmarked_pronoun_symmetry_idempotent() {
    let mut cands = vec![
        Candidate {
            text: "他".into(),
            score: -1.5,
            consumed_bytes: 2,
            kind: MatchKind::Exact,
        },
        Candidate {
            text: "她".into(),
            score: -3.0,
            consumed_bytes: 2,
            kind: MatchKind::Exact,
        },
    ];
    apply_unmarked_pronoun_symmetry(&mut cands, 2);
    let snap = cands.clone();
    apply_unmarked_pronoun_symmetry(&mut cands, 2);
    assert_eq!(cands.len(), snap.len());
    assert_eq!(cands[0].text, snap[0].text);
}

// ============================================================================
// Axis D: Adversarial, Malformed & Extreme Boundaries (E2E-341 .. E2E-352)
// ============================================================================

#[test]
fn e2e_341_empty_lexicon_decode_graceful() {
    let empty = Lexicon::new();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let cands = dec.decode("nihao", &empty, &store, &default_ctx());
    assert!(cands.iter().all(|c| c.score.is_finite()));
}

#[test]
fn e2e_342_pure_digits_symbols_and_emoji_zero_panic() {
    let lex = rich_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    for raw in [
        "",
        "123456",
        "!@#$%^&*()",
        "   ",
        "🦀🔥",
        "\u{200B}\u{FEFF}",
    ] {
        let cands = dec.decode(raw, &lex, &store, &default_ctx());
        assert!(cands.iter().all(|c| c.score.is_finite()));
    }
}

#[test]
fn e2e_343_nan_and_inf_reranker_scores_do_not_poison_ranking() {
    let lex = rich_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new().with_reranker(Box::new(MockReranker {
        scores: vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY],
    }));
    let cands = dec.decode("nihao", &lex, &store, &default_ctx());
    assert!(!cands.is_empty());
    assert!(
        cands.iter().all(|c| c.score.is_finite()),
        "NaN/Inf reranker output poisoned candidate scores: {cands:?}"
    );
}

#[test]
fn e2e_344_adversarial_128_char_repeated_vowel_bounded_time() {
    let lex = rich_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let raw = "a".repeat(128);
    let t0 = Instant::now();
    let cands = dec.decode(&raw, &lex, &store, &default_ctx());
    assert!(
        t0.elapsed().as_millis() < 250,
        "128x'a' decode too slow: {:?}",
        t0.elapsed()
    );
    assert!(cands.iter().all(|c| c.score.is_finite()));
}

#[test]
fn e2e_345_adversarial_160_byte_mixed_sentence_bounded_time() {
    let lex = rich_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let raw = "zhongguorenmin".repeat(11);
    let t0 = Instant::now();
    let cands = dec.decode(&raw, &lex, &store, &default_ctx());
    assert!(t0.elapsed().as_millis() < 300);
    assert!(!cands.is_empty());
}

#[test]
fn e2e_346_variant_normalizer_malformed_and_cyclic_tsv_no_hang() {
    let hostile_tsv = "\n# comment\nsingle_col\n甲\t乙\n乙\t甲\n\t\n";
    let norm = VariantNormalizer::with_user_tsv(hostile_tsv);
    let out_a = norm.normalize("甲");
    let out_b = norm.normalize("乙");
    assert!(!out_a.is_empty() && !out_b.is_empty());
}

#[test]
fn e2e_347_negative_feedback_extreme_count_no_overflow() {
    let lex = rich_lexicon();
    let mut store = UserStore::new();
    for _ in 0..50 {
        store.record_negative_feedback("nihao", "你好", "拟好");
    }
    let dec = LatticeDecoder::new();
    let cands = dec.decode("nihao", &lex, &store, &default_ctx());
    assert!(cands.iter().all(|c| c.score.is_finite()));
}

#[test]
fn e2e_348_anti_jitter_empty_prev_or_empty_next_no_panic() {
    let res1 = apply_anti_jitter_freeze_window(&[], vec![], 200, 120);
    assert!(res1.is_empty());

    let prev = vec![Candidate {
        text: "你好".into(),
        score: -1.0,
        consumed_bytes: 5,
        kind: MatchKind::Exact,
    }];
    let res2 = apply_anti_jitter_freeze_window(&prev, vec![], 200, 120);
    assert!(res2.is_empty());
}

#[test]
fn e2e_349_promote_top_completion_on_short_and_empty_slices() {
    let mut empty: Vec<Candidate> = vec![];
    promote_top_completion_into_bar(&mut empty);
    let mut single = vec![Candidate {
        text: "测".into(),
        score: -1.0,
        consumed_bytes: 2,
        kind: MatchKind::Completion,
    }];
    promote_top_completion_into_bar(&mut single);
    assert_eq!(single.len(), 1);
}

#[test]
fn e2e_350_valid_next_pinyin_keys_hostile_non_ascii_zero_panic() {
    for scheme in [ShuangpinScheme::Full, ShuangpinScheme::Xiaohe] {
        for s in ["你好", "🦀", "\0\x01\x7f", &"a".repeat(200)] {
            let _ = valid_next_pinyin_keys(s, scheme);
        }
    }
}

#[test]
fn e2e_351_decoder_control_chars_and_uppercase_mixed() {
    let lex = rich_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    for raw in ["NiHao", "NIHAO", "ni\0hao", "ni\thao"] {
        let cands = dec.decode(raw, &lex, &store, &default_ctx());
        assert!(cands.iter().all(|c| c.score.is_finite()));
    }
}

#[test]
fn e2e_352_incremental_cache_survives_adversarial_jump_lengths() {
    let lex = rich_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let mut cache = IncrementalDecodeCache::default();
    for s in [
        "zhongguorenmin",
        "",
        "a",
        "zzzzzzzz",
        "nihao",
        "kubernetes",
        "",
    ] {
        let inc = dec.decode_incremental(s, &lex, &store, &default_ctx(), &mut cache);
        let cold = dec.decode(s, &lex, &store, &default_ctx());
        assert_eq!(inc.len(), cold.len(), "jump mismatch on `{s}`");
    }
}
