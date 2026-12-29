use std::collections::HashMap;

use half::f16;

use super::*;

#[test]
fn test_should_load_safetensors_on_native_metal_and_batch_score() {
    if !is_metal_available() {
        return;
    }
    let dir = tempfile::tempdir().unwrap_or_else(|_| std::process::abort());
    TinyModelBuilder::write_demo_bundle(dir.path(), &[("端侧", "量化")])
        .unwrap_or_else(|_| std::process::abort());

    let mut reranker =
        SafetensorsReranker::load_dir(dir.path()).unwrap_or_else(|_| std::process::abort());

    let cands = vec!["量化".to_string(), "亮化".to_string()];
    let scores1 = reranker.score_candidates("端侧模型", &cands);
    let scores2 = reranker.score_candidates("端侧模型", &cands);
    assert_eq!(scores1.len(), 2);
    assert!((scores1[0] - scores2[0]).abs() < 1e-4);
    assert!(
        scores1[0] > scores1[1],
        "trained pair 量化 should outscore 亮化 on Native Metal 3.1: {scores1:?}"
    );
}

#[test]
fn test_should_mount_multi_lora_sidecar_and_shift_scores_with_routing() {
    if !is_metal_available() {
        return;
    }
    let dir = tempfile::tempdir().unwrap_or_else(|_| std::process::abort());
    TinyModelBuilder::write_demo_bundle(dir.path(), &[("端侧", "量化")])
        .unwrap_or_else(|_| std::process::abort());

    let mut base_reranker =
        SafetensorsReranker::load_dir(dir.path()).unwrap_or_else(|_| std::process::abort());
    let d = base_reranker.config().hidden_size;
    let cands = vec!["量化".to_string(), "亮化".to_string()];
    let base_scores = base_reranker.score_candidates_with_app("端侧模型", "md.obsidian", &cands);

    // Synthesize a Rank-4 LoRA adapter across layer 0 `gate_proj`, `up_proj`, and `down_proj`!
    let inter = base_reranker.config().intermediate_size;
    let rank = 4usize;
    let to_f16_bytes = |vals: &[f32]| -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| f16::from_f32(v).to_le_bytes())
            .collect()
    };
    let mlp_in_low = to_f16_bytes(
        &(0..rank * d)
            .map(|i| if i % 2 == 0 { 0.45 } else { -0.25 })
            .collect::<Vec<_>>(),
    );
    let mlp_out_low = to_f16_bytes(
        &(0..inter * rank)
            .map(|i| if i % 3 == 0 { 0.55 } else { 0.15 })
            .collect::<Vec<_>>(),
    );
    let down_in_low = to_f16_bytes(
        &(0..rank * inter)
            .map(|i| if i % 3 == 0 { 0.4 } else { -0.2 })
            .collect::<Vec<_>>(),
    );
    let down_out_low = to_f16_bytes(
        &(0..d * rank)
            .map(|i| if i % 2 == 0 { 0.5 } else { -0.35 })
            .collect::<Vec<_>>(),
    );
    let lora_path = dir.path().join("lora.safetensors");
    let entries = [
        (
            "model.layers.0.mlp.gate_proj.lora_A",
            vec![rank, d],
            &mlp_in_low,
        ),
        (
            "model.layers.0.mlp.gate_proj.lora_B",
            vec![inter, rank],
            &mlp_out_low,
        ),
        (
            "model.layers.0.mlp.up_proj.lora_A",
            vec![rank, d],
            &mlp_in_low,
        ),
        (
            "model.layers.0.mlp.up_proj.lora_B",
            vec![inter, rank],
            &mlp_out_low,
        ),
        (
            "model.layers.0.mlp.down_proj.lora_A",
            vec![rank, inter],
            &down_in_low,
        ),
        (
            "model.layers.0.mlp.down_proj.lora_B",
            vec![d, rank],
            &down_out_low,
        ),
    ];
    let views: Vec<(&str, safetensors::tensor::TensorView<'_>)> = entries
        .iter()
        .map(|(name, shape, bytes)| {
            (
                *name,
                safetensors::tensor::TensorView::new(safetensors::Dtype::F16, shape.clone(), bytes)
                    .unwrap_or_else(|_| std::process::abort()),
            )
        })
        .collect();
    let serialized = safetensors::serialize(views, None).unwrap_or_else(|_| std::process::abort());
    std::fs::write(&lora_path, serialized).unwrap_or_else(|_| std::process::abort());

    let spec = LoraMountSpec {
        id: "dev-test".to_string(),
        path: lora_path,
        scale: 2.0,
        routing: LoraRouting::Developer,
    };
    let mut lora_reranker = SafetensorsReranker::load_dir_with_loras(dir.path(), &[spec])
        .unwrap_or_else(|_| std::process::abort());
    assert_eq!(lora_reranker.lora_count(), 1);

    let prose_scores = lora_reranker.score_candidates_with_app("端侧模型", "md.obsidian", &cands);
    let dev_scores =
        lora_reranker.score_candidates_with_app("端侧模型", "com.mitchellh.ghostty", &cands);
    assert!(
        (dev_scores[0] - base_scores[0]).abs() > 1e-4,
        "mounted LoRA should alter Metal log-probs: base={base_scores:?} dev={dev_scores:?}"
    );
    assert!(
        (dev_scores[0] - prose_scores[0]).abs() > 1e-5,
        "Developer routing should apply stronger weight in Ghostty than Obsidian"
    );
}

#[test]
fn test_batched_candidate_scoring_matches_individual_and_poetic_cadence_routing() {
    if !is_metal_available() {
        return;
    }
    let dir = tempfile::tempdir().unwrap_or_else(|_| std::process::abort());
    TinyModelBuilder::write_demo_bundle(dir.path(), &[("今天", "使用"), ("使用", "模型")])
        .unwrap_or_else(|_| std::process::abort());
    let reranker =
        SafetensorsReranker::load_dir(dir.path()).unwrap_or_else(|_| std::process::abort());
    reranker
        .engine
        .ensure_prefix_cached_with_scales(&[0, 2, 3], &[])
        .unwrap_or_else(|_| std::process::abort());

    let batch = vec![vec![2_u32], vec![2, 3], vec![3, 2, 3, 2]];
    let batched_lps = reranker
        .engine
        .score_candidates_with_closure(&batch, &[], &[], 0.0)
        .unwrap_or_else(|_| std::process::abort());
    for (idx, single) in batch.iter().enumerate() {
        let solo = reranker
            .engine
            .score_candidates_with_closure(std::slice::from_ref(single), &[], &[], 0.0)
            .unwrap_or_else(|_| std::process::abort());
        assert!(
            (batched_lps[idx] - solo[0]).abs() < 5e-3,
            "batched score {} != solo {} at idx {idx}",
            batched_lps[idx],
            solo[0]
        );
    }

    // Verify 5/7-char poetic cadence routing vs colloquial modern Mandarin
    let poem_scale = LoraRouting::Classical.effective_scale(
        1.0,
        "md.obsidian",
        "空山新雨后，",
        &["天气晚来秋".to_string()],
    );
    let colloq_scale = LoraRouting::Classical.effective_scale(
        1.0,
        "md.obsidian",
        "今天吃什么，",
        &["火锅".to_string()],
    );
    assert!(
        poem_scale >= 0.70,
        "expected poetic cadence activation, got {poem_scale}"
    );
    assert!(
        colloq_scale.abs() < 1e-6,
        "expected 0.0 on colloquial prose, got {colloq_scale}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_route_a_constrained_beam_and_incremental_kv_cache() {
    if !is_metal_available() {
        return;
    }
    let dir = tempfile::tempdir().unwrap_or_else(|_| std::process::abort());
    TinyModelBuilder::write_demo_bundle(dir.path(), &[("今天", "使用"), ("使用", "模型")])
        .unwrap_or_else(|_| std::process::abort());

    let vocab_bytes =
        std::fs::read(dir.path().join("vocab.json")).unwrap_or_else(|_| std::process::abort());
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
            [tid_of("模型"), [["mo", "xing"]]],
            [tid_of("端侧"), [["duan", "ce"]]],
            [tid_of("量化"), [["liang", "hua"]]],
            [tid_of("亮化"), [["liang", "hua"]]]
        ],
        "trad": [],
        "en": [],
        "en_multi": []
    });
    std::fs::write(
        dir.path().join("token_pinyin.json"),
        serde_json::to_string(&tp_json).unwrap_or_else(|_| std::process::abort()),
    )
    .unwrap_or_else(|_| std::process::abort());

    let mut slm_fresh =
        SafetensorsReranker::load_dir(dir.path()).unwrap_or_else(|_| std::process::abort());
    assert!(slm_fresh.has_constrained_decoder());

    let fresh = slm_fresh.decode_constrained(
        "",
        "md.obsidian",
        "jintianshiyongmoxing",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        true,
        ScoringMode::ClosedSentence,
        6,
    );
    assert!(
        fresh.first().is_some_and(|c| c.text == "今天使用模型"),
        "Route A should decode trained sequence: {fresh:?}"
    );

    // Incremental keystroke path (`jintianshiyongmo` -> `jintianshiyongmoxing`) must match
    // fresh decode via `RouteABeamCache`!
    let mut slm_inc =
        SafetensorsReranker::load_dir(dir.path()).unwrap_or_else(|_| std::process::abort());
    let _prefix = slm_inc.decode_constrained(
        "",
        "md.obsidian",
        "jintianshiyongmo",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        true,
        ScoringMode::ClosedSentence,
        6,
    );
    let inc = slm_inc.decode_constrained(
        "",
        "md.obsidian",
        "jintianshiyongmoxing",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        true,
        ScoringMode::ClosedSentence,
        6,
    );
    assert_eq!(inc.first().map(|c| c.text.as_str()), Some("今天使用模型"));
    assert!(
        (inc[0].score - fresh[0].score).abs() < 5e-3,
        "incremental RouteABeamCache score {} != fresh {}",
        inc[0].score,
        fresh[0].score
    );

    // Divergent sentence sharing a >6-byte prefix (`jintianshi...`) must never be corrupted by
    // `RouteABeamCache` (regression guard for `feikuaidesudu...` -> `feikuaidipaoxiang...`).
    let diverged = slm_inc.decode_constrained(
        "",
        "md.obsidian",
        "jintianshiyongduance",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        true,
        ScoringMode::ClosedSentence,
        6,
    );
    let diverged_fresh = slm_fresh.decode_constrained(
        "",
        "md.obsidian",
        "jintianshiyongduance",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        true,
        ScoringMode::ClosedSentence,
        6,
    );
    assert_eq!(
        diverged.first().map(|c| c.text.as_str()),
        Some("今天使用端侧"),
        "divergent prefix decode should not lose cross-boundary prefix tokens"
    );
    assert_eq!(
        diverged.first().map(|c| c.text.as_str()),
        diverged_fresh.first().map(|c| c.text.as_str()),
        "divergent prefix decode diverged from fresh decode"
    );
    assert!(
        (diverged[0].score - diverged_fresh[0].score).abs() < 5e-3,
        "divergent prefix score {} != fresh {}",
        diverged[0].score,
        diverged_fresh[0].score
    );
}

#[test]
fn test_smart_punct_and_eagle_ghost_on_real_bundle() {
    if !is_metal_available() {
        return;
    }
    let model_dir =
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../dist/base_neural");
    if !model_dir
        .join("smart_punct_head_fp16.safetensors")
        .is_file()
        || !model_dir.join("eagle_ghost.safetensors").is_file()
    {
        return;
    }
    let slm = SafetensorsReranker::load_dir(&model_dir).unwrap_or_else(|_| std::process::abort());
    assert!(slm.has_smart_punct());
    assert!(slm.has_eagle_ghost());

    // 1. Expressive question mark via SmartPunctHead (`你明天下午有空吗` -> `？`)
    let q = slm.predict_post_commit_ghost("你明天下午有空吗", true, true);
    assert_eq!(
        q.as_deref(),
        Some("？"),
        "expected SmartPunct question mark for interrogative sentence, got {q:?}"
    );

    // 2. Clause pause via SmartPunctHead when EAGLE disabled (`如果明天不下雨的话` -> `，`)
    let comma = slm.predict_post_commit_ghost("如果明天不下雨的话", false, true);
    assert_eq!(
        comma.as_deref(),
        Some("，"),
        "expected SmartPunct comma pause, got {comma:?}"
    );

    // 3. Never double-punctuate when left_context already ends with punctuation
    assert_eq!(
        slm.predict_post_commit_ghost("你明天下午有空吗？", true, true),
        None
    );

    // 4. EAGLE-1L 4-bit draft produces crisp anti-repetition phrase (`周末有空的话我们一起` ->
    //    `出去玩`)
    let draft = slm.predict_post_commit_ghost("周末有空的话我们一起", true, false);
    assert_eq!(
        draft.as_deref(),
        Some("出去玩"),
        "expected clean anti-repetition EAGLE-1L phrase, got {draft:?}"
    );

    // 5. Phase 3A: Learned 257 KB semantic LoRA router replaces hardcoded classical wordlists
    if model_dir
        .join("lora_router_head_fp16.safetensors")
        .is_file()
    {
        assert!(slm.has_lora_router());
        let cls_probs = slm
            .predict_domain_probs("沧海月明珠有泪，蓝田日暖玉生烟")
            .unwrap_or_else(|| std::process::abort());
        let gen_probs = slm
            .predict_domain_probs("今天天气不错，咱们去吃火锅吧")
            .unwrap_or_else(|| std::process::abort());
        let dev_probs = slm
            .predict_domain_probs("帮我 review 一下这个 Rust PR 的内存泄漏")
            .unwrap_or_else(|| std::process::abort());
        assert!(
            cls_probs[1] > 0.80,
            "expected high classical prob for archaic-particle-free Tang poem, got {cls_probs:?}"
        );
        assert!(
            gen_probs[1] < 0.35 && gen_probs[0] > 0.50,
            "expected modern 5/7-char colloquial to stay general, got {gen_probs:?}"
        );
        assert!(
            dev_probs[2] > 0.80,
            "expected high developer prob for bilingual tech prose, got {dev_probs:?}"
        );
    }
}

#[test]
fn test_compact_vocab_canonical_bpe_merge_rank_encoding() {
    let mut pieces = HashMap::new();
    pieces.insert("非".to_string(), 10);
    pieces.insert("常".to_string(), 11);
    pieces.insert("好".to_string(), 403);
    pieces.insert("了".to_string(), 230);
    pieces.insert("非常".to_string(), 1059);
    pieces.insert("好了".to_string(), 5809);
    pieces.insert("非常好".to_string(), 9487);
    let vocab = CompactVocab {
        pieces,
        bos_token: 0,
        unk_token: 1,
    };
    // Canonical BPE merges `非常`(1059) and `好了`(5809) BEFORE `非常好`(9487), avoiding OOD
    // greedy `[非常好, 了]`.
    assert_eq!(vocab.encode("非常好了", false), vec![1059, 5809]);
}

#[test]
fn neural_scoring_port_trait_covers_safetensors_reranker() {
    fn assert_port<P: NeuralScoringPort>(p: &P) -> usize {
        p.lora_count()
    }
    let dir = tempfile::tempdir().unwrap_or_else(|_| std::process::abort());
    TinyModelBuilder::write_demo_bundle(dir.path(), &[("今天", "天气")])
        .unwrap_or_else(|_| std::process::abort());
    let mut rr =
        SafetensorsReranker::load_dir(dir.path()).unwrap_or_else(|_| std::process::abort());
    assert_eq!(assert_port(&rr), 0);
    let scores = NeuralScoringPort::score_batch_with_mode(
        &mut rr,
        "今天",
        "com.apple.Notes",
        &["天气".to_owned(), "天启".to_owned()],
        ScoringMode::ClosedSentence,
    );
    assert_eq!(scores.len(), 2);
    NeuralScoringPort::trim_memory(&mut rr);
}

#[test]
fn reg288_format_lm_left_context_preserves_turn_boundaries_without_smashing_lines() {
    // Trailing newline after Enter (`"好\n"`) must terminate the turn with `'。'` instead of
    // `.trim()` stripping `\n` into `"。好"` (which caused `BI-12L` to hallucinate `"好乘机"` /
    // `"好神机"`).
    assert_eq!(format_lm_left_context("好\n", 96, "。，"), "。好。");
    assert_eq!(
        format_lm_left_context("你看看代码\n第二行\n", 96, "。，"),
        "。你看看代码。第二行。"
    );
    // Existing sentence-ending punctuation must not be doubled.
    assert_eq!(
        format_lm_left_context("已经有句号。\n", 96, "。，"),
        "。已经有句号。"
    );
    // Mid-clause text without newline remains open for seamless continuation.
    assert_eq!(
        format_lm_left_context("查看日志的", 96, "。，"),
        "。查看日志的"
    );
    // Empty / whitespace-only context returns the caller's fallback anchor.
    assert_eq!(format_lm_left_context("   \n ", 96, "。，"), "。，");
}
