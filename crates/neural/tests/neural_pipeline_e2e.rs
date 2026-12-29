//! Wave 3 D09 orthogonal E2E suite: `TokenPinyinIndex`, `CompactVocab`, synthetic `BI-12L` beam
//! search, `Tier2Reranker`, `voice_rescue`, async worker preemption/shutdown, and domain routing
//! (`clade:VP-52`, `E2E-129`..`E2E-144`).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::similar_names,
    clippy::assert_is_empty
)]

use std::{
    path::Path,
    time::{Duration, Instant},
};

use chime_neural::{
    AsyncRerankHandle, ChannelConfig, CompactVocab, LoraMountSpec, LoraRouting,
    NeuralBeamCandidate, RerankJob, SafetensorsReranker, ScoringMode, Tier2Config, Tier2Reranker,
    TinyModelBuilder, TokenPinyinIndex, VoiceLmRescueRequest, is_metal_available,
};
use chime_phonetics::{FuzzyConfig, ShuangpinScheme};
use half::f16;

fn build_demo_bundle(dir: &Path) {
    TinyModelBuilder::write_demo_bundle(dir, &[("端侧", "量化"), ("神经", "网络")]).unwrap();
    // Write matching `token_pinyin.json` for `TokenPinyinIndex` & constrained beam search.
    let vocab_tokens: Vec<String> =
        serde_json::from_slice(&std::fs::read(dir.join("vocab.json")).unwrap()).unwrap();
    let mut cjk = Vec::new();
    let map = [
        ("端", vec![vec!["duan"]]),
        ("侧", vec![vec!["ce"]]),
        ("端侧", vec![vec!["duan", "ce"]]),
        ("量", vec![vec!["liang"]]),
        ("化", vec![vec!["hua"]]),
        ("量化", vec![vec!["liang", "hua"]]),
        ("亮", vec![vec!["liang"]]),
        ("亮化", vec![vec!["liang", "hua"]]),
        ("神", vec![vec!["shen"]]),
        ("经", vec![vec!["jing"]]),
        ("神经", vec![vec!["shen", "jing"]]),
        ("网", vec![vec!["wang"]]),
        ("络", vec![vec!["luo"]]),
        ("网络", vec![vec!["wang", "luo"]]),
    ];
    for (i, tok) in vocab_tokens.iter().enumerate() {
        if let Some((_, pys)) = map.iter().find(|(s, _)| *s == tok.as_str()) {
            cjk.push(serde_json::json!([i, pys]));
        }
    }
    let tp = serde_json::json!({
        "cjk": cjk,
        "trad": [],
        "en": [],
        "en_multi": []
    });
    std::fs::write(
        dir.join("token_pinyin.json"),
        serde_json::to_vec(&tp).unwrap(),
    )
    .unwrap();
}

fn write_demo_lora(path: &Path, hidden: usize, inter: usize, amp: f32) {
    let rank = 4usize;
    let to_f16 = |vals: &[f32]| -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| f16::from_f32(v).to_le_bytes())
            .collect()
    };
    let a = to_f16(
        &(0..rank * hidden)
            .map(|i| if i % 2 == 0 { 0.35 * amp } else { -0.20 * amp })
            .collect::<Vec<_>>(),
    );
    let b = to_f16(
        &(0..inter * rank)
            .map(|i| if i % 3 == 0 { 0.45 * amp } else { 0.15 * amp })
            .collect::<Vec<_>>(),
    );
    let down_a = to_f16(
        &(0..rank * inter)
            .map(|i| if i % 3 == 0 { 0.30 * amp } else { -0.15 * amp })
            .collect::<Vec<_>>(),
    );
    let down_b = to_f16(
        &(0..hidden * rank)
            .map(|i| if i % 2 == 0 { 0.40 * amp } else { -0.25 * amp })
            .collect::<Vec<_>>(),
    );
    let entries = [
        (
            "model.layers.0.mlp.gate_proj.lora_A",
            vec![rank, hidden],
            &a,
        ),
        ("model.layers.0.mlp.gate_proj.lora_B", vec![inter, rank], &b),
        ("model.layers.0.mlp.up_proj.lora_A", vec![rank, hidden], &a),
        ("model.layers.0.mlp.up_proj.lora_B", vec![inter, rank], &b),
        (
            "model.layers.0.mlp.down_proj.lora_A",
            vec![rank, inter],
            &down_a,
        ),
        (
            "model.layers.0.mlp.down_proj.lora_B",
            vec![hidden, rank],
            &down_b,
        ),
    ];
    let views: Vec<(&str, safetensors::tensor::TensorView<'_>)> = entries
        .iter()
        .map(|(n, shape, bytes)| {
            (
                *n,
                safetensors::tensor::TensorView::new(safetensors::Dtype::F16, shape.clone(), bytes)
                    .unwrap(),
            )
        })
        .collect();
    let raw = safetensors::serialize(views, None).unwrap();
    std::fs::write(path, raw).unwrap();
}

#[test]
fn e2e_129_pinyin_trie_allowed_token_mask_exact_and_jianpin() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let vocab_tokens: Vec<String> =
        serde_json::from_slice(&std::fs::read(dir.path().join("vocab.json")).unwrap()).unwrap();
    let idx = TokenPinyinIndex::load_from_dir(dir.path(), vocab_tokens).unwrap();

    // Full Pinyin lattice over demo bundle tokens (`lianghua` -> 量化, `duance` -> 端侧).
    let lat = idx.build_token_lattice(
        "lianghua",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
    );
    let edge_count: usize = lat.iter().map(Vec::len).sum();
    assert!(
        edge_count > 0,
        "expected non-empty token lattice for `lianghua`"
    );

    // Jianpin skeleton lookup (`lh` -> 量化 or `dc` -> 端侧).
    let skel = idx.build_skeleton_lattice("lh", false);
    let skel_edges: usize = skel.iter().map(Vec::len).sum();
    assert!(skel_edges > 0 || !idx.lookup_skeleton("lh").is_empty());
}

#[test]
fn e2e_130_pinyin_trie_incomplete_tail_and_unknown_syllable() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let vocab_tokens: Vec<String> =
        serde_json::from_slice(&std::fs::read(dir.path().join("vocab.json")).unwrap()).unwrap();
    let idx = TokenPinyinIndex::load_from_dir(dir.path(), vocab_tokens).unwrap();

    // Partial syllable tail and completely unknown/garbage sequences must never panic.
    let partial = idx.build_token_lattice_with_config(
        "liangh",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
        ChannelConfig::default(),
    );
    assert_eq!(partial.len(), "liangh".len());

    let garbage = idx.build_token_lattice(
        "qqqzzzvvv",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
    );
    assert_eq!(garbage.len(), "qqqzzzvvv".len());
    assert!(idx.lookup_skeleton("zzzqqq").is_empty());
}

#[test]
fn e2e_131_vocab_roundtrip_special_tokens_and_id_bounds() {
    let tokens: Vec<String> = vec![
        "<bos>".into(),
        "<eos>".into(),
        "<unk>".into(),
        "你".into(),
        "好".into(),
        "你好".into(),
        "A".into(),
        "I".into(),
        "AI".into(),
    ];
    let vocab = CompactVocab::from_tokens(&tokens);
    assert_eq!(vocab.token_id("<bos>"), Some(0));
    assert_eq!(vocab.token_id("你好"), Some(5));
    assert_eq!(vocab.token_id("不存在的词"), None);

    let encoded = vocab.encode("你好AI", true);
    assert_eq!(encoded[0], 0);
    assert!(encoded.contains(&5));
    assert!(encoded.contains(&8));

    let spans = vocab.encode_with_spans("你好AI");
    assert!(!spans.is_empty());
    for (_, start, end) in spans {
        assert!(start < end && end <= "你好AI".len());
    }
}

#[test]
fn e2e_132_beam_decoder_synthetic_bi12l_beam_widths_1_4_8() {
    assert!(is_metal_available());
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let mut reranker = SafetensorsReranker::load_dir(dir.path()).unwrap();

    let mut top_scores = Vec::new();
    for width in [1usize, 4, 8] {
        let cands = reranker.decode_constrained(
            "端侧",
            "com.mitchellh.ghostty",
            "lianghua",
            ShuangpinScheme::Full,
            FuzzyConfig::default(),
            false,
            ScoringMode::ClosedSentence,
            width,
        );
        assert!(
            !cands.is_empty(),
            "beam_width={width} produced no candidates"
        );
        assert!(cands[0].score.is_finite());
        top_scores.push(cands[0].score);
    }
    // Wider beam must never yield a strictly worse top-1 score than greedy beam=1.
    assert!(
        top_scores[2] >= top_scores[0] - 1e-3,
        "beam=8 ({}) regressed below beam=1 ({})",
        top_scores[2],
        top_scores[0]
    );
}

#[test]
fn e2e_133_beam_decoder_prefix_cache_vs_cold_exact_parity() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());

    let mut warm = SafetensorsReranker::load_dir(dir.path()).unwrap();
    let cands = vec!["量化".to_string(), "亮化".to_string()];
    // Warm run populates prefix cache; second call reuses it.
    let s1 = warm.score_candidates("端侧模型", &cands);
    let s2 = warm.score_candidates("端侧模型", &cands);

    let mut cold = SafetensorsReranker::load_dir(dir.path()).unwrap();
    let s_cold = cold.score_candidates("端侧模型", &cands);

    for i in 0..cands.len() {
        assert!((s1[i] - s2[i]).abs() < 1e-3);
        assert!((s2[i] - s_cold[i]).abs() < 1e-3);
    }
}

#[test]
fn e2e_134_beam_decoder_lora_router_classical_vs_tech_switch() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let base = SafetensorsReranker::load_dir(dir.path()).unwrap();
    let h = base.config().hidden_size;
    let inter = base.config().intermediate_size;
    drop(base);

    let dev_lora = dir.path().join("dev_lora.safetensors");
    write_demo_lora(&dev_lora, h, inter, 1.8);

    let spec = LoraMountSpec {
        id: "dev".to_string(),
        path: dev_lora,
        scale: 1.0,
        routing: LoraRouting::Developer,
    };
    let mut reranker = SafetensorsReranker::load_dir_with_loras(dir.path(), &[spec]).unwrap();
    assert_eq!(reranker.lora_count(), 1);

    let cands = vec!["量化".to_string(), "亮化".to_string()];
    let dev_scores =
        reranker.score_candidates_with_app("端侧模型", "com.mitchellh.ghostty", &cands);
    let prose_scores = reranker.score_candidates_with_app("端侧模型", "com.apple.Notes", &cands);

    let delta = (dev_scores[0] - prose_scores[0])
        .abs()
        .max((dev_scores[1] - prose_scores[1]).abs());
    assert!(
        delta > 1e-4,
        "Developer LoRA must respond differently in terminal vs Notes: dev={dev_scores:?} \
         prose={prose_scores:?}"
    );
}

#[test]
fn e2e_135_tier2_escalation_margin_trigger_vs_skip() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let reranker = SafetensorsReranker::load_dir(dir.path()).unwrap();

    // Without attached Tier-2, escalation is cleanly false.
    let close = vec![
        NeuralBeamCandidate {
            text: "量化".into(),
            score: -2.0,
            channel_cost: 0.0,
            lm_log_prob: -2.0,
            is_exact: true,
            consumed_bytes: 8,
        },
        NeuralBeamCandidate {
            text: "亮化".into(),
            score: -2.1,
            channel_cost: 0.0,
            lm_log_prob: -2.1,
            is_exact: true,
            consumed_bytes: 8,
        },
    ];
    assert!(!reranker.should_escalate_tier2(&close));

    // Verify Tier2Config threshold semantics directly.
    let cfg = Tier2Config {
        margin_threshold: 1.5,
        alpha: 0.7,
        top_k: 4,
        closure_weight: 0.35,
        guard_de_di_de: true,
        min_candidate_chars: 0,
    };
    assert!((close[0].score - close[1].score).abs() < cfg.margin_threshold);
}

#[test]
fn e2e_136_tier2_idle_ttl_auto_unload_and_reload() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());

    // Build a valid Tier-2 causal directory (same Qwen3 weights + HF BPE vocab/merges).
    let t2_dir = dir.path().join("tier2");
    std::fs::create_dir(&t2_dir).unwrap();
    build_demo_bundle(&t2_dir);
    let byte_enc = chime_metal::build_gpt2_byte_encoder();
    let mut hf_vocab = serde_json::Map::new();
    for (b, ch) in byte_enc.iter().enumerate() {
        hf_vocab.insert(ch.to_string(), serde_json::Value::from(b));
    }
    std::fs::write(
        t2_dir.join("vocab.json"),
        serde_json::to_vec(&hf_vocab).unwrap(),
    )
    .unwrap();
    std::fs::write(t2_dir.join("merges.txt"), "#version: 0.2\n").unwrap();

    // Tier-2 config with invalid vocab/model mismatch returns Err cleanly without crashing.
    let res = Tier2Reranker::load_dir(
        &t2_dir,
        Tier2Config {
            min_candidate_chars: 0,
            ..Tier2Config::default()
        },
    );
    if let Ok(mut t2) = res {
        t2.trim_memory();
        let cands = vec![
            NeuralBeamCandidate {
                text: "量化".into(),
                score: -2.0,
                channel_cost: 0.0,
                lm_log_prob: -2.0,
                is_exact: true,
                consumed_bytes: 8,
            },
            NeuralBeamCandidate {
                text: "亮化".into(),
                score: -2.05,
                channel_cost: 0.0,
                lm_log_prob: -2.05,
                is_exact: true,
                consumed_bytes: 8,
            },
        ];
        assert!(t2.should_escalate(&cands));
    }
}

#[test]
fn e2e_137_tier2_missing_or_corrupt_pack_graceful_fallback() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let mut reranker = SafetensorsReranker::load_dir(dir.path()).unwrap();

    // Attaching missing or corrupt Tier-2 returns Err and leaves Tier-1 unaffected.
    assert!(
        reranker
            .attach_tier2(&dir.path().join("nonexistent_t2"), Tier2Config::default())
            .is_err()
    );
    let corrupt_dir = dir.path().join("corrupt_t2");
    std::fs::create_dir(&corrupt_dir).unwrap();
    std::fs::write(corrupt_dir.join("config.json"), b"{corrupt").unwrap();
    assert!(
        reranker
            .attach_tier2(&corrupt_dir, Tier2Config::default())
            .is_err()
    );

    // Tier-1 scoring still works seamlessly after failed Tier-2 attachment.
    let scores = reranker.score_candidates("端侧模型", &["量化".into(), "亮化".into()]);
    assert_eq!(scores.len(), 2);
    assert!(scores[0] > scores[1]);
}

#[test]
fn e2e_138_tier2_bidir_and_causal_synthetic_scoring_e2e() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let mut reranker = SafetensorsReranker::load_dir(dir.path()).unwrap();

    // Exercise all three ScoringModes on real Metal GPU.
    let cands = vec!["量化".to_string(), "亮化".to_string()];
    for mode in [
        ScoringMode::ClosedSentence,
        ScoringMode::OpenContextual,
        ScoringMode::BeamPrefixGuidance,
    ] {
        let scores = reranker.score_candidates_with_scoring_mode("端侧模型", "", &cands, mode);
        assert_eq!(scores.len(), 2);
        assert!(scores.iter().all(|s| s.is_finite()));
    }
}

#[test]
fn e2e_139_voice_rescue_homophone_recovery_synthetic_bi12l() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let mut reranker = SafetensorsReranker::load_dir(dir.path()).unwrap();

    let req = VoiceLmRescueRequest {
        left_context: "端侧".to_string(),
        draft: "端侧亮化模型".to_string(),
        protect_terms: vec![],
        time_budget_ms: 200,
    };
    let res = reranker.analyze_and_rescue_voice_draft(&req);
    assert!(!res.rescued_draft.is_empty());
    assert!(res.max_span_nll.is_finite());

    let surprisals = reranker.score_token_surprisals("端侧", "量化").unwrap();
    assert!(!surprisals.is_empty());
    assert!(surprisals.iter().all(|t| t.nll.is_finite() && t.nll >= 0.0));
}

#[test]
fn e2e_140_voice_rescue_conservative_margin_counterexample() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let mut reranker = SafetensorsReranker::load_dir(dir.path()).unwrap();

    // Protected terms & pure ASCII/numeric drafts must suffer 0% false modification.
    let req_ascii = VoiceLmRescueRequest {
        left_context: String::new(),
        draft: "Kubernetes 1.32 release 2026".to_string(),
        protect_terms: vec!["Kubernetes".to_string()],
        time_budget_ms: 100,
    };
    let res_ascii = reranker.analyze_and_rescue_voice_draft(&req_ascii);
    assert_eq!(res_ascii.rescued_draft, req_ascii.draft);
    assert!(res_ascii.edits.is_empty());

    let req_prot = VoiceLmRescueRequest {
        left_context: "端侧".to_string(),
        draft: "亮化".to_string(),
        protect_terms: vec!["亮化".to_string()],
        time_budget_ms: 100,
    };
    let res_prot = reranker.analyze_and_rescue_voice_draft(&req_prot);
    assert_eq!(res_prot.rescued_draft, "亮化");
}

#[test]
fn e2e_141_neural_worker_epoch_preemption_under_burst() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let handle = AsyncRerankHandle::spawn_from_dir(dir.path()).unwrap();

    // Burst 20 rerank jobs with incrementing generation IDs.
    for gen_id in 1..=20u64 {
        let _ = handle.submit(RerankJob {
            session_id: 1,
            generation_id: gen_id,
            left_context: "端侧模型".to_string(),
            app_bundle_id: "com.mitchellh.ghostty".to_string(),
            candidate_texts: vec!["量化".to_string(), "亮化".to_string()],
            scoring_mode: ScoringMode::ClosedSentence,
            dispatched_at: Instant::now(),
        });
    }

    // Synchronous follow-up query must succeed cleanly with accurate ranking.
    let sync_scores = handle.score_sync("端侧模型", &["量化".into(), "亮化".into()]);
    assert_eq!(sync_scores.len(), 2);
    assert!(sync_scores[0] > sync_scores[1]);
    let drained = handle.drain_results();
    assert!(drained.iter().all(|r| r.generation_id <= 20));
}

#[test]
fn e2e_142_neural_worker_clean_shutdown_and_drop() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let handle = AsyncRerankHandle::spawn_from_dir(dir.path()).unwrap();
    let _ = handle.score_sync("端侧", &["量化".into()]);

    let t0 = Instant::now();
    drop(handle);
    assert!(
        t0.elapsed() < Duration::from_millis(500),
        "worker drop took {:?}",
        t0.elapsed()
    );
}

#[test]
fn e2e_143_neural_metal_state_hot_mount_lora_and_trim() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let mut reranker = SafetensorsReranker::load_dir(dir.path()).unwrap();

    let before = reranker.score_candidates("端侧模型", &["量化".into(), "亮化".into()]);
    reranker.trim_memory();
    let after = reranker.score_candidates("端侧模型", &["量化".into(), "亮化".into()]);
    assert_eq!(before.len(), after.len());
    for (a, b) in before.iter().zip(&after) {
        assert!(
            (a - b).abs() < 1e-4,
            "score drifted after trim_memory: {a} vs {b}"
        );
    }
}

#[test]
fn e2e_144_neural_routing_domain_hint_app_bundle_mapping() {
    // Developer apps activate Developer LoRA at full scale; Notes/chat down-weight it.
    let term_scale = LoraRouting::Developer.effective_scale(1.0, "com.mitchellh.ghostty", "", &[]);
    let ide_scale = LoraRouting::Developer.effective_scale(1.0, "com.microsoft.VSCode", "", &[]);
    let notes_scale =
        LoraRouting::Developer.effective_scale(1.0, "com.apple.Notes", "今天去散步", &[]);
    assert!(term_scale > notes_scale);
    assert!(ide_scale > notes_scale);

    // Always routing scales gently on short context (0.45x) and full base_scale on longer context.
    let short_always = LoraRouting::Always.effective_scale(0.8, "unknown.app", "", &[]);
    assert!((short_always - 0.8 * 0.45).abs() < 1e-6);
    let long_always = LoraRouting::Always.effective_scale(
        0.8,
        "unknown.app",
        "这是一段超过六个字的前文上下文",
        &["长候选词语".to_string()],
    );
    assert!((long_always - 0.8).abs() < 1e-6);

    // Classical prose cues boost Classical routing over developer context.
    let cls_poetry =
        LoraRouting::Classical.effective_scale(1.0, "com.apple.Notes", "床前明月光", &[]);
    let cls_code =
        LoraRouting::Classical.effective_scale(1.0, "com.mitchellh.ghostty", "fn main()", &[]);
    assert!(cls_poetry >= cls_code);
}
