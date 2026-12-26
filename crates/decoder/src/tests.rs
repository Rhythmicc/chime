use super::*;

#[test]
fn shuangpin_mixes_multiple_omitted_finals_with_complete_pairs() {
    let mut lex = Lexicon::default();
    for (text, pinyin) in [
        ("第一", "di yi"),
        ("个", "ge"),
        ("是", "shi"),
        ("什么", "shen me"),
        ("东西", "dong xi"),
        ("呢", "ne"),
    ] {
        lex.insert_pinyin_word(text, pinyin, -2.0, false);
    }
    let dec = LatticeDecoder::new();
    let store = UserStore::new();
    for scheme in [
        ShuangpinScheme::Xiaohe,
        ShuangpinScheme::Ziranma,
        ShuangpinScheme::Microsoft,
    ] {
        let ctx = DecodeContext {
            scheme,
            ..Default::default()
        };
        for (keys, kind) in [
            ("dyigeuiufmdsxne", MatchKind::Abbreviation),
            ("dyigeuiufmedsxne", MatchKind::Abbreviation),
            ("d'yigeuiufmdsxne", MatchKind::Abbreviation),
            ("diyigeuiufmedsxine", MatchKind::Exact),
        ] {
            let cands = dec.decode(keys, &lex, &store, &ctx);
            assert_eq!(
                (&*cands[0].text, cands[0].kind, cands[0].consumed_bytes),
                ("第一个是什么东西呢", kind, keys.len()),
                "{scheme:?}: {keys}"
            );
        }
    }
}

#[test]
fn shuangpin_trailing_initial_is_selectable_until_the_final_is_typed() {
    let mut lex = Lexicon::default();
    for (text, pinyin) in [
        ("的", "de"),
        ("大", "da"),
        ("时候", "shi hou"),
        ("其他", "qi ta"),
    ] {
        lex.insert_pinyin_word(text, pinyin, -2.0, false);
    }
    let dec = LatticeDecoder::new();
    let store = UserStore::new();
    for scheme in [
        ShuangpinScheme::Xiaohe,
        ShuangpinScheme::Ziranma,
        ShuangpinScheme::Microsoft,
    ] {
        let ctx = DecodeContext {
            scheme,
            ..Default::default()
        };
        for (keys, expected) in [("d", "的"), ("d", "大"), ("uih", "时候"), ("qit", "其他")] {
            let cands = dec.decode(keys, &lex, &store, &ctx);
            assert!(
                cands.iter().take(5).any(|c| c.text == expected
                    && c.consumed_bytes == keys.len()
                    && c.kind == MatchKind::Abbreviation),
                "{scheme:?}: {keys} -> {cands:?}"
            );
        }
        let complete = dec.decode("de", &lex, &store, &ctx);
        assert_eq!(complete[0].text, "的");
        assert_eq!(complete[0].kind, MatchKind::Exact);
        assert!(!complete.iter().any(|c| c.text == "大"));
    }
}

#[test]
fn full_pinyin_single_initial_ranks_by_lexicon_frequency_when_enabled() {
    let mut lex = Lexicon::default();
    // (surface, pinyin, log_prob): `好` is more frequent than `和`, and both beat `还`.
    for (text, pinyin, lp) in [
        ("好", "hao", -2.0),
        ("和", "he", -2.5),
        ("还", "hai", -3.0),
        ("会", "hui", -3.5),
        ("吗", "ma", -2.2),
        ("没", "mei", -2.8),
    ] {
        lex.insert_pinyin_word(text, pinyin, lp, false);
    }
    let dec = LatticeDecoder::new();
    let store = UserStore::new();
    let on = DecodeContext {
        single_initial: true,
        ..Default::default()
    };
    // Order follows the lexicon's word frequency.
    for (keys, expected) in [
        ("h", &["好", "和", "还", "会"][..]),
        ("m", &["吗", "没"][..]),
    ] {
        let cands = dec.decode(keys, &lex, &store, &on);
        let texts: Vec<&str> = cands.iter().map(|c| c.text.as_str()).collect();
        assert_eq!(&texts[..expected.len()], expected, "{keys}: {cands:?}");
        assert!(
            cands
                .iter()
                .take(expected.len())
                .all(|c| c.kind == MatchKind::Abbreviation && c.consumed_bytes == 1),
            "{keys}: {cands:?}"
        );
    }

    // Off (default): a lone consonant stays unresolved, exactly as before.
    let off = DecodeContext::default();
    let cands = dec.decode("h", &lex, &store, &off);
    assert!(
        !cands.iter().any(|c| c.kind == MatchKind::Abbreviation),
        "{cands:?}"
    );
    // A complete syllable is never affected by the flag.
    let cands = dec.decode("he", &lex, &store, &on);
    assert_eq!(cands[0].text, "和");
    assert_eq!(cands[0].kind, MatchKind::Exact);
}

#[test]
fn lone_initial_ignores_per_app_popularity_of_other_readings() {
    let mut lex = Lexicon::default();
    // 和 is the more frequent character, 好 the one the user picks for the key `h`.
    for (text, pinyin, lp) in [("和", "he", -2.5), ("好", "hao", -3.3)] {
        lex.insert_pinyin_word(text, pinyin, lp, false);
    }
    let mut store = UserStore::new();
    let app = "com.mitchellh.ghostty";
    let now = 1_000_000;
    // `和` was typed 7x in this app via the full syllable `he`; `好` was picked 16x for `h`.
    for _ in 0..7 {
        store.record_commit("he", "和", app, now);
    }
    for _ in 0..16 {
        store.record_commit("h", "好", app, now);
    }
    let dec = LatticeDecoder::new();
    let ctx = DecodeContext {
        app_bundle_id: app,
        now_epoch_secs: now,
        single_initial: true,
        ..Default::default()
    };
    let cands = dec.decode("h", &lex, &store, &ctx);
    // Per-app popularity of `和` (any reading) must not cancel the evidence for `h` -> `好`.
    assert_eq!(cands[0].text, "好", "{cands:?}");
}

/// Decodes `keys` with the flag on/off against the same store and returns both results.
fn decode_on_off(
    keys: &str,
    lex: &Lexicon,
    store: &UserStore,
    scheme: ShuangpinScheme,
    app: &str,
    now: u64,
) -> (Vec<Candidate>, Vec<Candidate>) {
    let dec = LatticeDecoder::new();
    let run = |single_initial| {
        let ctx = DecodeContext {
            app_bundle_id: app,
            now_epoch_secs: now,
            scheme,
            single_initial,
            ..Default::default()
        };
        dec.decode(keys, lex, store, &ctx)
    };
    (run(true), run(false))
}

#[test]
fn lone_initial_is_not_hijacked_by_custom_phrases_learned_from_picks() {
    let mut lex = Lexicon::default();
    for (text, pinyin, lp) in [("和", "he", -2.5), ("好", "hao", -3.3)] {
        lex.insert_pinyin_word(text, pinyin, lp, false);
    }
    let (app, now) = ("com.apple.TextEdit", 1_000_000);
    let mut store = UserStore::new();
    // Every commit is also indexed as a custom phrase for its reading. A raw letter committed
    // before the feature was enabled, and a character picked while it was on, must not turn
    // into an `Exact` candidate that outranks the lexicon for the bare key.
    for _ in 0..3 {
        store.record_commit("h", "h", app, now);
    }
    store.record_commit("h", "好", app, now);
    let (on, off) = decode_on_off("h", &lex, &store, ShuangpinScheme::Full, app, now);
    assert!(on.iter().all(|c| c.kind != MatchKind::Exact), "{on:?}");
    assert_eq!(on[0].text, "好", "{on:?}");
    // Turning the feature off must undo it completely.
    assert!(off.iter().all(|c| c.text != "好"), "{off:?}");
    assert!(off.iter().all(|c| c.kind != MatchKind::Exact), "{off:?}");
}

#[test]
fn lone_initial_picks_count_beyond_the_first_one() {
    let mut lex = Lexicon::default();
    for (text, pinyin, lp) in [("和", "he", -2.5), ("好", "hao", -3.3), ("会", "hui", -3.6)] {
        lex.insert_pinyin_word(text, pinyin, lp, false);
    }
    let (app, now) = ("com.apple.TextEdit", 1_000_000);
    let mut store = UserStore::new();
    for _ in 0..37 {
        store.record_commit("h", "好", app, now);
    }
    // A single stray pick of the more frequent character must not tie with 37 picks.
    store.record_commit("h", "和", app, now);
    let (on, _) = decode_on_off("h", &lex, &store, ShuangpinScheme::Full, app, now);
    assert_eq!(on[0].text, "好", "{on:?}");
}

#[test]
fn single_initial_flag_never_changes_complete_syllables_or_shuangpin() {
    let mut lex = Lexicon::default();
    for (text, pinyin, lp) in [
        ("阿", "a", -3.0),
        ("啊", "a", -3.2),
        ("恶", "e", -3.1),
        ("的", "de", -2.0),
        ("得", "de", -2.4),
        ("大", "da", -2.6),
    ] {
        lex.insert_pinyin_word(text, pinyin, lp, false);
    }
    let (app, now) = ("com.mitchellh.ghostty", 1_000_000);
    let mut store = UserStore::new();
    // Per-app affinity for these surfaces under other readings.
    for _ in 0..30 {
        store.record_commit("ah", "阿", app, now);
        store.record_commit("dd", "的", app, now);
    }
    for (keys, scheme) in [
        ("a", ShuangpinScheme::Full),
        ("e", ShuangpinScheme::Full),
        ("de", ShuangpinScheme::Full),
        ("d", ShuangpinScheme::Xiaohe),
        ("de", ShuangpinScheme::Xiaohe),
    ] {
        let (on, off) = decode_on_off(keys, &lex, &store, scheme, app, now);
        assert_eq!(on, off, "{scheme:?} {keys}");
    }
}

#[test]
fn lone_nasal_initials_keep_their_bare_syllable_candidates() {
    let mut lex = Lexicon::default();
    for (text, pinyin, lp) in [
        ("吗", "ma", -2.2),
        ("没", "mei", -2.8),
        ("呣", "m", -5.0),
        ("你", "ni", -2.0),
        ("嗯", "n", -4.0),
    ] {
        lex.insert_pinyin_word(text, pinyin, lp, false);
    }
    let store = UserStore::new();
    for (keys, first, nasal) in [("m", "吗", "呣"), ("n", "你", "嗯")] {
        let (on, off) = decode_on_off(keys, &lex, &store, ShuangpinScheme::Full, "", 0);
        assert_eq!(on[0].text, first, "{on:?}");
        // The interjection is demoted, never dropped.
        assert!(on.iter().any(|c| c.text == nasal), "{keys}: {on:?}");
        // Off: unchanged, the bare syllable stays on top.
        assert_eq!(off[0].text, nasal, "{keys}: {off:?}");
    }
}

#[test]
fn test_should_decode_modeless_chinese_english_mixed_sentence() {
    let lex = Lexicon::with_builtin_seed();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let ctx = DecodeContext::default();

    let cands = dec.decode("woshiyongmacoshegithub", &lex, &store, &ctx);
    assert_eq!(
        cands.first().map(|c| c.text.as_str()),
        Some("我使用 macOS 和 GitHub")
    );
    // Should also expose step-by-step prefix word candidates (`我`).
    assert!(
        cands
            .iter()
            .any(|c| c.text == "我" && c.consumed_bytes < 22)
    );
}

#[test]
fn test_should_auto_correct_transposition_and_neighbor_typos() {
    let lex = Lexicon::with_builtin_seed();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let ctx = DecodeContext::default();

    let cands = dec.decode("shaungpin", &lex, &store, &ctx);
    assert_eq!(cands[0].text, "双拼");
    assert_eq!(cands[0].kind, MatchKind::TypoCorrected);

    let cands2 = dec.decode("nohao", &lex, &store, &ctx);
    assert_eq!(cands2[0].text, "你好");
}

#[test]
fn test_should_freeze_first_candidate_after_anti_jitter_window() {
    let initial = vec![
        Candidate {
            text: "亮化".into(),
            score: -4.0,
            kind: MatchKind::Exact,
            consumed_bytes: 8,
        },
        Candidate {
            text: "量化".into(),
            score: -4.2,
            kind: MatchKind::Exact,
            consumed_bytes: 8,
        },
        Candidate {
            text: "两话".into(),
            score: -4.5,
            kind: MatchKind::Exact,
            consumed_bytes: 8,
        },
    ];
    let late_rerank = vec![
        Candidate {
            text: "两话".into(),
            score: -1.5,
            kind: MatchKind::Exact,
            consumed_bytes: 8,
        },
        Candidate {
            text: "量化".into(),
            score: -2.0,
            kind: MatchKind::Exact,
            consumed_bytes: 8,
        },
        Candidate {
            text: "亮化".into(),
            score: -4.0,
            kind: MatchKind::Exact,
            consumed_bytes: 8,
        },
    ];

    let guarded = apply_anti_jitter_freeze_window(&initial, late_rerank, 75, 60);
    // Freeze ALL visible first-page slots (1..=5) after freeze window so pressing `2` or `3`
    // NEVER commits a silently swapped word!
    assert_eq!(guarded[0].text, "亮化");
    assert_eq!(guarded[1].text, "量化");
    assert_eq!(guarded[2].text, "两话");
}

#[test]
fn test_should_enforce_classifier_syntax_and_prefix_diverse_beam_for_woshiyigebing() {
    let mut lex = Lexicon::with_builtin_seed();
    lex.insert_pinyin_word("卧室", "wo shi", -4.62, false);
    lex.insert_pinyin_word("我试", "wo shi", -4.91, false);
    lex.insert_pinyin_word("我市", "wo shi", -5.17, false);
    lex.insert_pinyin_word("并", "bing", -2.82, false);
    lex.insert_english_term("chile", -5.40, false);

    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let ctx = DecodeContext::default();

    let cands = dec.decode("woshiyigebing", &lex, &store, &ctx);
    assert_eq!(cands[0].text, "我是一个兵");
    // On a 5-char sentence, Slot #2..#5 immediately offer word-by-word prefix candidates
    // (`我是`, ...), while alternative full-sentence beams (`我是一个饼`) remain in the
    // full-span pool for Stage-2 neural reranking & later pages without dangling `并`!
    assert_eq!(cands[1].text, "我是");
    let full_texts: Vec<&str> = cands
        .iter()
        .filter(|c| c.consumed_bytes == "woshiyigebing".len())
        .map(|c| c.text.as_str())
        .collect();
    assert!(
        full_texts.contains(&"我是一个饼"),
        "expected 我是一个饼 in full-span candidate pool, got {full_texts:?}"
    );
    assert!(
        !full_texts.iter().take(6).any(|t| t.ends_with('并')),
        "dangling conjunction 并 after classifier 一个 must not enter top-6 full beams: \
         {full_texts:?}"
    );

    let cands_chile = dec.decode("chilelianggebing", &lex, &store, &ctx);
    assert!(
        !cands_chile[0].text.contains("chile"),
        "embedded /usr/share/dict/words entry chile must not hijack 吃了: {:?}",
        cands_chile[0].text
    );
}

#[test]
fn test_should_auto_correct_english_typos_in_chinese_and_mixed_sentences() {
    let mut lex = Lexicon::with_builtin_seed();
    lex.insert_pinyin_word("这个", "zhe ge", -2.55, false);
    lex.insert_pinyin_word("部署", "bu shu", -3.45, true);
    lex.insert_pinyin_word("到", "dao", -2.65, false);
    lex.insert_pinyin_word("我们", "wo men", -2.20, false);

    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let ctx = DecodeContext::default();

    // 1. Standalone English misspellings in Chinese mode (`reivew`, `definately`, `kubernets`)
    assert_eq!(dec.decode("reivew", &lex, &store, &ctx)[0].text, "review");
    assert_eq!(
        dec.decode("definately", &lex, &store, &ctx)[0].text,
        "definitely"
    );
    assert_eq!(
        dec.decode("kubernets", &lex, &store, &ctx)[0].text,
        "Kubernetes"
    );
    assert_eq!(dec.decode("Teh", &lex, &store, &ctx)[0].text, "The");

    // 2. Mixed Chinese-English sentences with misspelled English spans!
    assert_eq!(
        dec.decode("bangworeivewzhegepr", &lex, &store, &ctx)[0].text,
        "帮我 review 这个 PR"
    );
    assert_eq!(
        dec.decode("bushudaokubernets", &lex, &store, &ctx)[0].text,
        "部署到 Kubernetes"
    );

    // 3. Canonical Chinese Pinyin homographs (`women` -> `我们`) must never be displaced!
    assert_eq!(dec.decode("women", &lex, &store, &ctx)[0].text, "我们");
}

#[test]
fn test_should_prevent_gui_hijack_and_promote_single_chars_on_oov_yuguigou() {
    let mut lex = Lexicon::with_builtin_seed();
    lex.insert_pinyin_word("与", "yu", -2.80, false);
    lex.insert_pinyin_word("于", "yu", -3.35, false);
    lex.insert_pinyin_word("玉", "yu", -4.20, false);
    lex.insert_pinyin_word("鬼", "gui", -4.60, false);
    lex.insert_pinyin_word("桂", "gui", -4.75, false);
    lex.insert_pinyin_word("狗", "gou", -4.30, false);

    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let dev_ctx = DecodeContext {
        app_bundle_id: "com.mitchellh.ghostty",
        ..DecodeContext::default()
    };

    let cands = dec.decode("yuguigou", &lex, &store, &dev_ctx);
    assert!(
        !cands[0].text.contains("GUI"),
        "lowercase Pinyin yuguigou must not be hijacked by GUI: {:?}",
        cands[0].text
    );
    // On OOV fragmented `yuguigou`, leading single chars (`与`, `于`, `玉`) must appear in the
    // very first row (`top 5`) instead of being buried behind 25 Cartesian-product phrases!
    let top5: Vec<&str> = cands.iter().take(5).map(|c| c.text.as_str()).collect();
    assert!(
        top5.contains(&"玉"),
        "expected leading single char 玉 in top-5 on OOV yuguigou, got {top5:?}"
    );

    let gui_cands = dec.decode("gui", &lex, &store, &dev_ctx);
    assert_ne!(
        gui_cands[0].text, "GUI",
        "lowercase standalone gui should put Chinese char above GUI: {:?}",
        gui_cands[0].text
    );
}

#[test]
fn test_should_recover_touch_neighbor_near_miss_with_2d_hints() {
    let mut lex = Lexicon::with_builtin_seed();
    lex.insert_pinyin_word("我的", "wo de", -2.10, false);
    lex.insert_pinyin_word("我大", "wo da", -6.50, false);
    lex.insert_pinyin_word("你好", "ni hao", -2.00, false);

    let store = UserStore::new();
    let dec = LatticeDecoder::new();

    // User tapped `woda` intending `wode`, with thumb landing near the `a`/`e` boundary.
    let mut hints = vec![TouchKeyHint::default(); 4];
    hints[3] = TouchKeyHint {
        neighbors: SmallVec::from_slice(&[chime_phonetics::TouchKeyAlt {
            key: b'e',
            cost: 0.20,
        }]),
    };
    let ctx = DecodeContext {
        touch_hints: &hints,
        ..DecodeContext::default()
    };
    let cands = dec.decode("woda", &lex, &store, &ctx);
    assert!(
        cands.iter().take(3).any(|c| c.text == "我的"),
        "2D touch hints should surface 我的 near top for near-miss woda: {cands:?}"
    );
}

#[test]
fn test_should_not_let_touch_neighbor_hijack_exact_pinyin_word() {
    let mut lex = Lexicon::with_builtin_seed();
    lex.insert_pinyin_word("太忙", "tai mang", -5.64, false);
    lex.insert_pinyin_word("太郎", "tai lang", -4.87, false);
    lex.insert_pinyin_word("太芒", "tai mang", -7.20, false);

    let store = UserStore::new();
    let dec = LatticeDecoder::new();

    // User typed exact `taimang`, with a mild neighbor hint `m -> l` (e.g. from right-edge
    // thumb drift). Because `mang` is already an exact valid syllable, `l` must NOT outrank
    // `太忙`!
    let mut hints = vec![TouchKeyHint::default(); 7];
    hints[3] = TouchKeyHint {
        neighbors: SmallVec::from_slice(&[chime_phonetics::TouchKeyAlt {
            key: b'l',
            cost: 0.15,
        }]),
    };
    let ctx = DecodeContext {
        touch_hints: &hints,
        ..DecodeContext::default()
    };
    let cands = dec.decode("taimang", &lex, &store, &ctx);
    assert_eq!(
        cands.first().map(|c| c.text.as_str()),
        Some("太忙"),
        "exact pinyin 太忙 must outrank touch-neighbor 太郎: {cands:?}"
    );
}

#[test]
fn test_should_decode_mixed_jianpin_quanpin_and_limit_long_sentence_candidates() {
    let mut lex = Lexicon::with_builtin_seed();
    lex.insert_pinyin_word("可以", "ke yi", -2.5, false);
    lex.insert_pinyin_word("愧", "kui", -5.2, false);
    lex.insert_pinyin_word("不是", "bu shi", -2.4, false);
    lex.insert_pinyin_word("怎么", "zen me", -2.6, false);
    lex.insert_pinyin_word("现在", "xian zai", -2.7, false);
    lex.insert_pinyin_word("知道", "zhi dao", -2.5, false);
    lex.insert_pinyin_word("找到", "zhao dao", -3.2, false);
    lex.insert_pinyin_word("你", "ni", -2.1, false);
    lex.insert_pinyin_word("今天", "jin tian", -2.5, false);
    lex.insert_pinyin_word("今天下午", "jin tian xia wu", -3.2, false);
    lex.insert_pinyin_word("我们", "wo men", -2.3, false);
    lex.insert_pinyin_word("一起", "yi qi", -2.6, false);
    lex.insert_pinyin_word("去", "qu", -2.2, false);
    lex.insert_pinyin_word("区", "qu", -3.5, false);
    lex.insert_pinyin_word("取", "qu", -3.6, false);
    lex.insert_pinyin_word("吃饭", "chi fan", -2.8, false);

    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let ctx = DecodeContext::default();

    // 1. Mixed Jianpin + Quanpin (`kyi` -> `可以`, `nikyi` -> `你可以`, `bshi` -> `不是`, `zme` ->
    //    `怎么`, `zhdao` -> `知道`, `xianz` -> `现在`) consumes the FULL byte span!
    let kyi = dec.decode("kyi", &lex, &store, &ctx);
    assert_eq!(kyi[0].text, "可以");
    assert_eq!(kyi[0].consumed_bytes, 3);
    let nikyi = dec.decode("nikyi", &lex, &store, &ctx);
    assert_eq!(nikyi[0].text, "你可以");
    assert_eq!(nikyi[0].consumed_bytes, 5);
    assert_eq!(dec.decode("bshi", &lex, &store, &ctx)[0].text, "不是");
    assert_eq!(dec.decode("zme", &lex, &store, &ctx)[0].text, "怎么");
    assert_eq!(dec.decode("zhdao", &lex, &store, &ctx)[0].text, "知道");
    assert_eq!(dec.decode("xianz", &lex, &store, &ctx)[0].text, "现在");

    // 2. Long sentences (`>= 5` chars) show ONLY #1 full-sentence prediction, immediately followed
    //    by word-by-word prefix candidates (`今天下午`, `今天`, ...) in Slots #2..#5!
    let long_q = "jintianxiawuwomenyiqiquchifan";
    let long_cands = dec.decode(long_q, &lex, &store, &ctx);
    assert_eq!(long_cands[0].text, "今天下午我们一起去吃饭");
    assert_eq!(long_cands[0].consumed_bytes, long_q.len());
    assert!(
        long_cands[1].consumed_bytes < long_q.len(),
        "slot #2 on long sentence must be a prefix word candidate, got {:?}",
        long_cands[1]
    );
    assert_eq!(long_cands[1].text, "今天下午");
    assert_eq!(long_cands[2].text, "今天");
}

#[test]
fn test_single_syllable_exposes_all_homophones_beyond_top_36() {
    let mut lex = Lexicon::new();
    let yan_chars = [
        "言", "演", "烟", "眼", "盐", "严", "沿", "研", "验", "岩", "艳", "颜", "延", "铅", "厌",
        "炎", "彦", "燕", "焉", "宴", "淹", "阎", "腌", "晏", "殷", "阉", "掩", "咽", "谚", "雁",
        "妍", "谳", "衍", "焰", "闫", "俨", "偃", "檐", "砚", "嫣", "兖", "湮", "奄", "魇", "堰",
        "咽", "琰",
    ];
    for (i, &ch) in yan_chars.iter().enumerate() {
        #[allow(clippy::cast_precision_loss)]
        lex.insert_pinyin_word(ch, "yan", -3.0 - (i as f32) * 0.05, false);
    }
    // Also populate 2-syllable completions to ensure they never push out #31+ single chars.
    for (i, &w) in [
        "研究", "严重", "颜色", "眼睛", "延迟", "延续", "严格", "验证",
    ]
    .iter()
    .enumerate()
    {
        #[allow(clippy::cast_precision_loss)]
        lex.insert_pinyin_word(w, "yan jiu", -2.5 - (i as f32) * 0.1, false);
    }

    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let ctx = DecodeContext::default();
    let cands = dec.decode("yan", &lex, &store, &ctx);
    for target in ["言", "妍", "衍", "焰", "闫", "檐", "砚", "嫣", "堰", "琰"] {
        assert!(
            cands.iter().any(|c| c.text == target),
            "expected single-syllable yan to include `{target}`, total={}",
            cands.len()
        );
    }
    // Exhaustive Unicode CJK fallback: characters not even in `lex` (`玙`, `晟`, `晗`, `犇`)
    // remain reachable strictly AFTER corpus-ranked characters!
    let yan_idx_yan = cands.iter().position(|c| c.text == "言").unwrap_or(999);
    let yan_idx_nv = cands.iter().position(|c| c.text == "妍").unwrap_or(999);
    assert!(yan_idx_yan < yan_idx_nv);
    assert!(
        dec.decode("yu", &lex, &store, &ctx)
            .iter()
            .any(|c| c.text == "玙")
    );
    assert!(
        dec.decode("sheng", &lex, &store, &ctx)
            .iter()
            .any(|c| c.text == "晟")
    );
    assert!(
        dec.decode("han", &lex, &store, &ctx)
            .iter()
            .any(|c| c.text == "晗")
    );
    assert!(
        dec.decode("ben", &lex, &store, &ctx)
            .iter()
            .any(|c| c.text == "犇")
    );
}

#[test]
fn test_incremental_decode_cache_with_touch_hints_matches_uncached() {
    let mut lex = Lexicon::with_builtin_seed();
    for (surf, py, lp) in [
        ("今天", "jin tian", -2.40),
        ("今天下午", "jin tian xia wu", -3.00),
        ("我们", "wo men", -2.20),
        ("一起", "yi qi", -2.50),
        ("去", "qu", -2.10),
        ("公园", "gong yuan", -2.90),
        ("散步", "san bu", -3.10),
        ("吃饭", "chi fan", -2.70),
        ("我的", "wo de", -2.05),
        ("我大", "wo da", -6.40),
    ] {
        lex.insert_pinyin_word(surf, py, lp, false);
    }

    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let full_input = "jintianxiawuwomenyiqiqugongyuansanbu";
    let mut hints = vec![TouchKeyHint::default(); full_input.len()];
    // Sprinkle realistic 2D touch-zone neighbors across both early (cached) and late spans.
    hints[2] = TouchKeyHint {
        neighbors: SmallVec::from_slice(&[chime_phonetics::TouchKeyAlt {
            key: b'm',
            cost: 0.35,
        }]),
    };
    hints[10] = TouchKeyHint {
        neighbors: SmallVec::from_slice(&[chime_phonetics::TouchKeyAlt {
            key: b'q',
            cost: 0.40,
        }]),
    };
    hints[22] = TouchKeyHint {
        neighbors: SmallVec::from_slice(&[chime_phonetics::TouchKeyAlt {
            key: b'i',
            cost: 0.30,
        }]),
    };
    hints[30] = TouchKeyHint {
        neighbors: SmallVec::from_slice(&[chime_phonetics::TouchKeyAlt {
            key: b'm',
            cost: 0.25,
        }]),
    };

    let mut cache = IncrementalDecodeCache::default();
    let mut saw_cache_reuse = false;
    for len in 1..=full_input.len() {
        let prefix = &full_input[..len];
        let ctx = DecodeContext {
            touch_hints: &hints[..len],
            ..DecodeContext::default()
        };
        let cached = dec.decode_incremental(prefix, &lex, &store, &ctx, &mut cache);
        let uncached = dec.decode(prefix, &lex, &store, &ctx);
        if cache.last_reuse_until() > 0 {
            saw_cache_reuse = true;
        }
        assert_eq!(
            cached, uncached,
            "cached vs uncached diverged with touch_hints at prefix `{prefix}` (len={len})"
        );
    }
    assert!(
        saw_cache_reuse,
        "expected IncrementalDecodeCache to reuse prefix state with non-empty touch_hints"
    );

    // Mutating an earlier touch hint must invalidate the cache instead of serving stale state.
    let mut mutated_hints = hints.clone();
    mutated_hints[2] = TouchKeyHint {
        neighbors: SmallVec::from_slice(&[chime_phonetics::TouchKeyAlt {
            key: b'b',
            cost: 0.15,
        }]),
    };
    let extended = format!("{full_input}a");
    mutated_hints.push(TouchKeyHint::default());
    let mutated_ctx = DecodeContext {
        touch_hints: &mutated_hints,
        ..DecodeContext::default()
    };
    let cached_after_mutation =
        dec.decode_incremental(&extended, &lex, &store, &mutated_ctx, &mut cache);
    assert_eq!(
        cache.last_reuse_until(),
        0,
        "mutated prefix touch_hints must invalidate cached prefix state"
    );
    let uncached_after_mutation = dec.decode(&extended, &lex, &store, &mutated_ctx);
    assert_eq!(cached_after_mutation, uncached_after_mutation);
}

#[test]
fn test_valid_next_pinyin_keys_full_and_shuangpin() {
    let mask_of = |chars: &str| -> u32 {
        chars
            .bytes()
            .fold(0_u32, |acc, b| acc | (1_u32 << (b - b'a')))
    };

    // Empty and uppercase/English code-switch inputs stay neutral (`0`).
    assert_eq!(valid_next_pinyin_keys("", ShuangpinScheme::Full), 0);
    assert_eq!(valid_next_pinyin_keys("Hello", ShuangpinScheme::Full), 0);
    assert_eq!(valid_next_pinyin_keys("v1.0", ShuangpinScheme::Full), 0);

    // Full Pinyin unfinished partial syllables.
    assert_eq!(
        valid_next_pinyin_keys("zh", ShuangpinScheme::Full),
        mask_of("aeiou")
    );
    assert_eq!(
        valid_next_pinyin_keys("zho", ShuangpinScheme::Full),
        mask_of("nu")
    );
    assert_eq!(
        valid_next_pinyin_keys("zhon", ShuangpinScheme::Full),
        mask_of("g")
    );
    assert_eq!(
        valid_next_pinyin_keys("jintia", ShuangpinScheme::Full),
        mask_of("no")
    );
    assert_eq!(
        valid_next_pinyin_keys("j", ShuangpinScheme::Full),
        mask_of("iu")
    );

    // Complete syllable that cannot extend further (`zhong`) accepts any valid syllable start
    // (every letter except `i`, `u`, `v`).
    let zhong_mask = valid_next_pinyin_keys("zhong", ShuangpinScheme::Full);
    assert_eq!(zhong_mask & mask_of("iuv"), 0);
    assert_eq!(zhong_mask & mask_of("zgbshaoe"), mask_of("zgbshaoe"));

    // Explicit apostrophe boundary starts a fresh syllable.
    assert_eq!(
        valid_next_pinyin_keys("xi'", ShuangpinScheme::Full),
        zhong_mask
    );

    // Typo earlier in buffer still falls back to trailing partial syllable (`zhon` -> `g`).
    assert_eq!(
        valid_next_pinyin_keys("xxzhon", ShuangpinScheme::Full),
        mask_of("g")
    );

    // Xiaohe Shuangpin: after initial `a` (zero-initial lead), only `a/i/n/h/o` are valid.
    assert_eq!(
        valid_next_pinyin_keys("a", ShuangpinScheme::Xiaohe),
        mask_of("ainho")
    );
    // Xiaohe Shuangpin: after initial `u` (`sh`), `l` (`shuang`) is valid while `b` (`in`)
    // and `t` (`ue`) are invalid.
    let xh_u = valid_next_pinyin_keys("u", ShuangpinScheme::Xiaohe);
    assert_ne!(xh_u & mask_of("l"), 0);
    assert_eq!(xh_u & mask_of("bmnpqst"), 0);
    // After a completed Xiaohe pair (`ul` = `shuang`), next key starts a new pair.
    let xh_ul = valid_next_pinyin_keys("ul", ShuangpinScheme::Xiaohe);
    assert_ne!(xh_ul & mask_of("vuiab"), 0);

    // Microsoft Shuangpin: after zero-initial `o`,
    // `a`/`e`/`o`/`r`/`l`/`j`/`h`/`k`/`z`/`f`/`g`/`b` are valid; at even boundary, `a` and `e`
    // cannot start a Microsoft pair.
    let ms_o = valid_next_pinyin_keys("o", ShuangpinScheme::Microsoft);
    assert_eq!(ms_o, mask_of("aeorljhkzfgb"));
    let ms_even = valid_next_pinyin_keys("ud", ShuangpinScheme::Microsoft);
    assert_eq!(ms_even & mask_of("ae"), 0);
    assert_ne!(ms_even & mask_of("ovui"), 0);
}

#[test]
fn test_single_rejection_demotes_without_vanishing_word() {
    let mut lex = Lexicon::new();
    lex.insert_pinyin_word("你好", "ni hao", -2.5, false);
    lex.insert_pinyin_word("你号", "ni hao", -3.8, false);
    lex.insert_pinyin_word("拟好", "ni hao", -4.2, false);
    lex.insert_pinyin_word("你", "ni", -2.0, false);
    lex.insert_pinyin_word("好", "hao", -2.1, false);

    let mut store = UserStore::new();
    // Simulate GitHub #49: user types `nihao` and picks #2 (`你号`) once.
    store.record_negative_feedback("nihao", "你好", "你号");
    store.record_commit("nihao", "你号", "com.apple.Notes", 1_000);

    let dec = LatticeDecoder::new();
    let ctx = DecodeContext {
        now_epoch_secs: 1_010,
        app_bundle_id: "com.apple.Notes",
        ..DecodeContext::default()
    };
    let cands = dec.decode("nihao", &lex, &store, &ctx);
    assert_eq!(cands[0].text, "你号");
    // Rejected word `你好` must remain immediately accessible on Page 1 — never vanished!
    assert!(
        cands.iter().take(5).any(|c| c.text == "你好"),
        "rejected word 你好 vanished from Page 1: {:?}",
        cands.iter().map(|c| (&c.text, c.score)).collect::<Vec<_>>()
    );
}

#[test]
fn test_shuangpin_english_words_never_split_with_spurious_spaces() {
    let mut lex = Lexicon::new();
    // Seed generic + capitalized dictionary words mirroring GitHub #40 (`Ch rome`, `act ion`,
    // `mile stone`, `Ins ights`).
    lex.insert_english_term("Chrome", -4.2, true);
    lex.insert_english_term("Ch", -4.0, false);
    lex.insert_english_term("Rome", -4.5, false);
    lex.insert_english_term("action", -4.4, false);
    lex.insert_english_term("act", -4.0, false);
    lex.insert_english_term("ion", -4.3, false);
    lex.insert_english_term("milestone", -5.0, false);
    lex.insert_english_term("mile", -4.1, false);
    lex.insert_english_term("stone", -4.2, false);
    lex.insert_english_term("insights", -4.8, false);
    lex.insert_english_term("Ins", -4.0, false);

    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let ctx = DecodeContext {
        scheme: ShuangpinScheme::Xiaohe,
        ..DecodeContext::default()
    };

    for (query, expected) in [
        ("chrome", "Chrome"),
        ("action", "action"),
        ("milestone", "milestone"),
        ("insights", "insights"),
    ] {
        let cands = dec.decode(query, &lex, &store, &ctx);
        assert!(
            cands.iter().take(3).any(|c| c.text == expected),
            "expected intact {expected} for Shuangpin `{query}`, got {:?}",
            cands.iter().take(5).map(|c| &c.text).collect::<Vec<_>>()
        );
        assert!(
            !cands.first().is_some_and(|c| c.text.contains(' ')),
            "top candidate for Shuangpin `{query}` split with spurious space: {:?}",
            cands.first()
        );
    }
}

#[test]
fn canonical_exact_pinyin_never_loses_slot_one_to_pack_typo_guess() {
    let mut lex = Lexicon::new();
    lex.insert_pinyin_word("语义", "yu yi", -4.8, false);
    lex.insert_pinyin_word("错误", "cuo wu", -4.6, false);
    // Simulate a 4-char `.imepack` classical poetry entry whose 3rd syllable (`cui`) is a
    // 1-key neighbor typo of `cuo`: single-edge score would naively beat 2-edge `语义 + 错误`.
    lex.insert_pinyin_word("羽衣催舞", "yu yi cui wu", -5.2, false);

    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let ctx = DecodeContext::default();
    let cands = dec.decode("yuyicuowu", &lex, &store, &ctx);

    assert_eq!(
        cands.first().map(|c| (c.text.as_str(), c.kind)),
        Some(("语义错误", MatchKind::Exact)),
        "canonical exact Pinyin must never be overridden by a TypoCorrected pack word in Frame-0: \
         {:?}",
        cands.iter().take(5).collect::<Vec<_>>()
    );
}

#[test]
fn test_issue115_xiaohe_shuangpin_fuzzy_decodes_single_and_multi_syllable_words() {
    let mut lex = Lexicon::new();
    lex.insert_pinyin_word("定", "ding", -3.0, false);
    lex.insert_pinyin_word("双", "shuang", -3.0, false);
    lex.insert_pinyin_word("黄", "huang", -3.0, false);
    lex.insert_pinyin_word("冷", "leng", -3.0, false);
    lex.insert_pinyin_word("定时", "ding shi", -2.5, false);
    lex.insert_pinyin_word("双拼", "shuang pin", -2.5, false);
    lex.insert_pinyin_word("黄河", "huang he", -2.5, false);

    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let ctx_fuzzy = DecodeContext {
        scheme: ShuangpinScheme::Xiaohe,
        fuzzy: chime_phonetics::FuzzyConfig::classic(),
        ..DecodeContext::default()
    };
    let ctx_off = DecodeContext {
        scheme: ShuangpinScheme::Xiaohe,
        fuzzy: chime_phonetics::FuzzyConfig::default(),
        ..DecodeContext::default()
    };

    // 1. Single-syllable & multi-syllable fuzzy pairs whose pre-fuzzy syllables do NOT exist (`db`
    //    -> `din` -> `ding`, `sl` -> `suang` -> `shuang`, `fl` -> `fuang` -> `huang`).
    for (query, expected) in [
        ("db", "定"),
        ("sl", "双"),
        ("fl", "黄"),
        ("lf", "冷"),
        ("dbui", "定时"),
        ("slpb", "双拼"),
        ("flhe", "黄河"),
    ] {
        let on_cands = dec.decode(query, &lex, &store, &ctx_fuzzy);
        assert!(
            on_cands
                .iter()
                .take(3)
                .any(|c| c.text == expected && c.consumed_bytes == query.len()),
            "expected full-span `{expected}` for Xiaohe fuzzy `{query}`, got {:?}",
            on_cands
                .iter()
                .take(5)
                .map(|c| (&c.text, c.consumed_bytes, c.kind))
                .collect::<Vec<_>>()
        );
        let off_cands = dec.decode(query, &lex, &store, &ctx_off);
        assert!(
            !off_cands
                .iter()
                .any(|c| c.text == expected && c.consumed_bytes == query.len()),
            "fuzzy-off must NOT emit full-span `{expected}` for `{query}`: {:?}",
            off_cands
                .iter()
                .take(5)
                .map(|c| (&c.text, c.consumed_bytes, c.kind))
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn lattice_decoder_accepts_custom_habit_memory_port_stub() {
    use chime_lexicon::{HabitMemoryPort, PersonalCandidateAuthority, PersonalRerankerWeights};

    struct StubHabitPort {
        custom: Vec<(String, f32)>,
        reranker: PersonalRerankerWeights,
    }

    impl HabitMemoryPort for StubHabitPort {
        fn record_commit(&mut self, _: &str, _: &str, _: &str, _: u64) {}
        fn revert_commit_for_app(&mut self, _: &str, _: &str, _: &str) {}
        fn record_negative_feedback(&mut self, _: &str, _: &str, _: &str) {}
        fn lookup_custom_phrases(&self, reading: &str) -> &[(String, f32)] {
            if reading == "luomo" {
                &self.custom
            } else {
                &[]
            }
        }
        fn candidate_authority(&self, _: &str, _: &str, _: u64) -> PersonalCandidateAuthority {
            PersonalCandidateAuthority::default()
        }
        fn score_boost(&self, reading: &str, surface: &str, _: &str, _: u64) -> f32 {
            if reading == "luomo" && surface == "落墨" {
                4.0
            } else {
                0.0
            }
        }
        fn app_affinity_count(&self, _: &str, _: &str) -> u32 {
            0
        }
        fn bigram_boost(&self, _: &str, _: &str) -> f32 {
            0.0
        }
        fn personal_reranker(&self) -> &PersonalRerankerWeights {
            &self.reranker
        }
    }

    let lex = Lexicon::with_builtin_seed();
    let stub = StubHabitPort {
        custom: vec![("落墨".to_string(), 3.0)],
        reranker: PersonalRerankerWeights::default(),
    };
    let decoder = LatticeDecoder::new();
    let cands = decoder.decode("luomo", &lex, &stub, &DecodeContext::default());
    assert!(
        cands.iter().any(|c| c.text == "落墨"),
        "custom HabitMemoryPort stub must surface personal phrase without concrete UserStore: \
         {cands:?}"
    );
}

#[test]
fn bound_archaic_polyphone_never_hijacks_multi_syllable_or_oov_single_char_rerank() {
    #[derive(Debug)]
    struct BiasedGeiReranker;
    impl NeuralReranker for BiasedGeiReranker {
        fn score_batch(&self, _: &str, _: &str, cands: &[Candidate]) -> Vec<f32> {
            vec![0.0; cands.len()]
        }
        fn score_contextual_open_batch(&self, _: &str, _: &str, cands: &[Candidate]) -> Vec<f32> {
            // Simulate BI-12L assigning `wǒ gěi` everyday probability (+5.0 nats) to `给`.
            cands
                .iter()
                .map(|c| if c.text == "给" { 5.0 } else { 0.0 })
                .collect()
        }
    }

    let mut lex = Lexicon::new();
    // Exact repro + siblings + multi-char counter-examples.
    for (surf, py, lp) in [
        ("我", "wo", -2.4),
        ("急", "ji", -3.6),
        ("记", "ji", -3.5),
        ("几", "ji", -3.4),
        ("给", "ji", -4.15),
        ("用", "yong", -3.0),
        ("急用", "ji yong", -4.2),
        ("快", "kuai", -3.4),
        ("会", "kuai", -4.25),
        ("来", "lai", -3.0),
        ("睡", "shui", -3.5),
        ("说", "shui", -4.1),
        ("了", "le", -2.2),
        ("给予", "ji yu", -3.4),
        ("供给", "gong ji", -3.4),
        ("自给自足", "zi ji zi zu", -2.1),
        ("会计", "kuai ji", -3.4),
    ] {
        lex.insert_pinyin_word(surf, py, lp, false);
    }
    // Simulate everyday bigram `我 -> 给` (`wǒ gěi`), `我 -> 会` (`wǒ huì`), `我 -> 说` (`wǒ
    // shuō`).
    lex.insert_bigram_boost("我", "给", 2.0);
    lex.insert_bigram_boost("我", "会", 2.0);
    lex.insert_bigram_boost("我", "说", 2.0);

    let store = UserStore::new();
    let decoder = LatticeDecoder::new();
    let ctx = DecodeContext::default();

    // 1) Exact repro: `wojiyong` must rank `我急用` #1 and never promote `我给用`.
    let wojiyong = decoder.decode("wojiyong", &lex, &store, &ctx);
    assert_eq!(wojiyong[0].text, "我急用", "cands={wojiyong:?}");
    let geiyong_pos = wojiyong.iter().position(|c| c.text == "我给用");
    assert!(
        geiyong_pos.is_none_or(|p| p > 0),
        "`我给用` must never beat `我急用`: {wojiyong:?}"
    );

    // 2) Sibling polyphone hijacks: `wokuailai` -> `我快来`, `woshuile` -> `我睡了`.
    let wokuailai = decoder.decode("wokuailai", &lex, &store, &ctx);
    assert_eq!(wokuailai[0].text, "我快来", "cands={wokuailai:?}");
    let woshuile = decoder.decode("woshuile", &lex, &store, &ctx);
    assert_eq!(woshuile[0].text, "我睡了", "cands={woshuile:?}");

    // 3) OOV contextual single-char rerank: even with +5.0 LM bias for `给`, `给` must not outrank
    //    `急`.
    let oov_decoder = LatticeDecoder::new().with_reranker(Box::new(BiasedGeiReranker));
    let ctx_oov = DecodeContext {
        left_context: "本地能不能先把这 10 款字体安装了，我",
        ..DecodeContext::default()
    };
    let jiyong = oov_decoder.decode("jizong", &lex, &store, &ctx_oov);
    let pos_ji = jiyong.iter().position(|c| c.text == "急").unwrap();
    let pos_gei = jiyong.iter().position(|c| c.text == "给");
    assert!(
        pos_gei.is_none_or(|g| g > pos_ji),
        "bound single-char `给` must not outrank `急` under OOV rerank: {jiyong:?}"
    );

    // 4) Counter-examples: legitimate multi-char compounds stay #1; standalone `ji` keeps `给`
    //    reachable.
    for (py, expected) in [
        ("jiyu", "给予"),
        ("gongji", "供给"),
        ("zijizizu", "自给自足"),
        ("kuaiji", "会计"),
    ] {
        let out = decoder.decode(py, &lex, &store, &ctx);
        assert_eq!(out[0].text, expected, "compound `{py}` regressed: {out:?}");
    }
    let single_ji = decoder.decode("ji", &lex, &store, &ctx);
    let gei_idx = single_ji
        .iter()
        .position(|c| c.text == "给")
        .expect("standalone `ji` must still keep `给` reachable");
    assert!(
        gei_idx >= 3,
        "standalone `ji` must rank everyday `几`/`记`/`急` ahead of `给`: {single_ji:?}"
    );
}

#[test]
fn finalize_interleaves_full_span_overflow_before_rare_single_char_tail() {
    let mut lex = Lexicon::new();
    // 20 single-char homophones on leading syllable `ji`.
    let singles = [
        "机", "及", "记", "几", "即", "急", "级", "极", "集", "技", "季", "寄", "际", "济", "纪",
        "继", "既", "寂", "忌", "剂",
    ];
    for (i, ch) in singles.iter().enumerate() {
        #[allow(clippy::cast_precision_loss)]
        lex.insert_pinyin_word(*ch, "ji", -2.5 - (i as f32) * 0.1, false);
    }
    // 8 distinct 4-char full-span phrases (keep_full = 2 -> #3..#8 go into overflow_full).
    for (i, phrase) in [
        "技术架构",
        "即时加购",
        "计时加工",
        "纪实加工",
        "寄时加购",
        "极速架构",
        "级数架构",
        "集市加购",
    ]
    .iter()
    .enumerate()
    {
        #[allow(clippy::cast_precision_loss)]
        lex.insert_pinyin_word(*phrase, "ji shi jia gou", -2.0 - (i as f32) * 0.15, false);
    }
    let store = UserStore::new();
    let decoder = LatticeDecoder::new();
    let out = decoder.decode("jishijiagou", &lex, &store, &DecodeContext::default());

    let overflow_pos = out
        .iter()
        .position(|c| c.text == "计时加工")
        .expect("full-span #3 must be present");
    let rare_single_pos = out
        .iter()
        .position(|c| c.text == "剂")
        .expect("rare single char #20 must remain reachable");
    assert!(
        overflow_pos < rare_single_pos && overflow_pos < 12,
        "full-span #3 (`计时加工` at {overflow_pos}) must land on Page 2 ahead of rare single \
         char tail (`剂` at {rare_single_pos}): {out:?}"
    );
}

#[test]
fn single_accidental_bound_polyphone_habit_does_not_resurface() {
    let mut lex = Lexicon::new();
    lex.insert_pinyin_word("我", "wo", -1.5, false);
    lex.insert_pinyin_word("给", "ji", -4.0, false);
    lex.insert_pinyin_word("给", "gei", -2.0, false);
    lex.insert_pinyin_word("急", "ji", -3.8, false);
    lex.insert_pinyin_word("用", "yong", -2.2, false);
    lex.insert_pinyin_word("急用", "ji yong", -4.5, false);
    lex.insert_pinyin_word("即用", "ji yong", -5.2, false);
    lex.insert_pinyin_word("既用", "ji yong", -5.5, false);
    lex.insert_pinyin_word("机用", "ji yong", -5.8, false);
    lex.insert_pinyin_word("计用", "ji yong", -6.0, false);
    lex.insert_pinyin_word("集用", "ji yong", -6.1, false);
    lex.insert_pinyin_word("我给", "wo gei", -3.0, false);
    lex.insert_pinyin_word("给予", "ji yu", -4.0, false);

    let mut store = UserStore::new();
    // Simulate a single historical accidental Top-1 commit of `wojiyong -> 我给用`.
    store.record_commit("wojiyong", "我给用", "com.mitchellh.ghostty", 1_798_314_857);
    let decoder = LatticeDecoder::new();
    let ctx = DecodeContext {
        now_epoch_secs: 1_798_315_000,
        ..DecodeContext::default()
    };
    let out = decoder.decode("wojiyong", &lex, &store, &ctx);
    assert_eq!(out[0].text, "我急用");
    assert!(
        !out.iter().take(5).any(|c| c.text == "我给用"),
        "single accidental commit of unlexiconed bound polyphone stitch must not resurface into \
         top 5: {out:?}"
    );

    // Counter-example: genuine static compound `给予` (`wojiyu -> 我给予`) is preserved.
    store.record_commit("wojiyu", "我给予", "com.mitchellh.ghostty", 1_798_314_857);
    let out_compound = decoder.decode("wojiyu", &lex, &store, &ctx);
    assert!(
        out_compound.iter().take(3).any(|c| c.text == "我给予"),
        "valid compound `我给予` must remain eligible: {out_compound:?}"
    );
}

#[test]
fn sentence_initial_final_particle_never_hijacks_ba_plus_noun() {
    let mut lex = Lexicon::new();
    lex.insert_pinyin_word("吧", "ba", -2.2, false);
    lex.insert_pinyin_word("把", "ba", -2.4, false);
    lex.insert_pinyin_word("好", "hao", -2.0, false);
    lex.insert_pinyin_word("性能", "xing neng", -3.2, false);
    let store = UserStore::new();
    let decoder = LatticeDecoder::new();

    // Multi-syllable `baxingneng` must prefer `把性能` over sentence-initial `吧性能`.
    let out = decoder.decode("baxingneng", &lex, &store, &DecodeContext::default());
    assert_eq!(out[0].text, "把性能", "unexpected candidates: {out:?}");

    // Counter-examples: 1-syllable `ba` and sentence-final `haoba` keep `吧` intact.
    let out_single = decoder.decode("ba", &lex, &store, &DecodeContext::default());
    assert_eq!(out_single[0].text, "吧");
    let out_final = decoder.decode("haoba", &lex, &store, &DecodeContext::default());
    assert_eq!(out_final[0].text, "好吧");
}
