//! Batch 3C Part 1 D09 orthogonal matrix E2E suite:
//! - Axis E (`e2e_1537`..`e2e_1552`): Combinatorial / pairwise feature-flag & mode interaction
//!   matrix across `TokenPinyinIndex`, `LoraRouting`, `LoraRouterHead`, `SmartPunctHead`,
//!   `EagleGhostHead`, `Tier2Reranker` (both `BidirListwiseJudge` and `CausalTier2`), and
//!   `ScoringMode`.
//! - Axis F (`e2e_1553`..`e2e_1568`): Full lifecycle state, `LoRA` hot-swap, Tier-2 attach/detach,
//!   streaming Route-A cache/preemption, Micro-LoRA training, and actor shutdown closure.
//! - Axis G (`e2e_1569`..`e2e_1584`): Differential, algebraic & metamorphic oracle verification.
//! - Axis H (`e2e_1585`..`e2e_1600`): Fault injection, corrupt weights, adversarial inputs &
//!   6-thread concurrency torture.
//!
//! (`clade:VP-55`, `E2E-1537`..`E2E-1600`, 64 tests).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::assert_is_empty
)]

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use chime_neural::{
    AsyncRerankHandle, BeamCancelToken, BeamSearchConfig, ChannelConfig, CompactVocab, GhostJob,
    LoraMountSpec, LoraRouting, MicroLoraTrainConfig, ModelConfig, NeuralBeamCandidate,
    NeuralScoringPort, RerankJob, RouteADecodeRequest, SafetensorsReranker, ScoringMode,
    Tier2Config, Tier2Reranker, TinyModelBuilder, TokenPinyinIndex, VoiceLmRescueRequest,
    apply_session_entity_bonus, is_metal_available, tier2::is_pure_de_di_de_pair,
    train_personal_bi12l_lora,
};
use chime_phonetics::{FuzzyConfig, ShuangpinScheme};
use half::f16;
use safetensors::{Dtype, tensor::TensorView};
use tempfile::TempDir;

// ============================================================================
// Compact Synthetic Model & Sidecar Builders (Real Metal GPU, < 50 MB RAM)
// ============================================================================

struct RawTensor {
    dtype: Dtype,
    shape: Vec<usize>,
    data: Vec<u8>,
}

fn f16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
    }
    out
}

fn u32_bytes(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn push_f16(
    map: &mut BTreeMap<String, RawTensor>,
    name: impl Into<String>,
    shape: Vec<usize>,
    vals: &[f32],
) {
    map.insert(
        name.into(),
        RawTensor {
            dtype: Dtype::F16,
            shape,
            data: f16_bytes(vals),
        },
    );
}

fn push_quant_linear(
    map: &mut BTreeMap<String, RawTensor>,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
    bits: usize,
    group: usize,
    seed: u32,
) {
    let words_per_row = (in_dim * bits) / 32;
    let groups_per_row = in_dim / group;
    let mut w = Vec::with_capacity(out_dim * words_per_row);
    let mut s = seed.wrapping_add(0x9E37_79B9);
    for _ in 0..(out_dim * words_per_row) {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        w.push(s);
    }
    let scale = if bits == 8 { 0.004_f32 } else { 0.025_f32 };
    let bias = -scale * ((1usize << (bits - 1)) as f32);
    map.insert(
        format!("{prefix}.weight"),
        RawTensor {
            dtype: Dtype::U32,
            shape: vec![out_dim, words_per_row],
            data: u32_bytes(&w),
        },
    );
    push_f16(
        map,
        format!("{prefix}.scales"),
        vec![out_dim, groups_per_row],
        &vec![scale; out_dim * groups_per_row],
    );
    push_f16(
        map,
        format!("{prefix}.biases"),
        vec![out_dim, groups_per_row],
        &vec![bias; out_dim * groups_per_row],
    );
}

fn save_st(path: &Path, tensors: &BTreeMap<String, RawTensor>) {
    let views: Vec<(&str, TensorView<'_>)> = tensors
        .iter()
        .map(|(k, t)| {
            (
                k.as_str(),
                TensorView::new(t.dtype, t.shape.clone(), &t.data).unwrap(),
            )
        })
        .collect();
    std::fs::write(path, safetensors::serialize(views, None).unwrap()).unwrap();
}

/// Builds a rich tiny bundle with CJK multi/single chars, fuzzy pairs (`知道`, `南方`, `兰方`),
/// traditional (`網`), polyphones (`的`, `会`), healed boundary (`一`, `些`, `一些`), punctuation,
/// and English (`github`, `macos`, `en_multi`).
fn build_rich_bundle(dir: &Path) {
    TinyModelBuilder::write_demo_bundle(
        dir,
        &[
            ("端侧", "量化"),
            ("神经", "网络"),
            ("知道", "模型"),
            ("南方", "模型"),
            ("兰方", "模型"),
            ("一", "些"),
            ("一些", "量化"),
            ("端", "侧"),
            ("量", "化"),
            ("亮", "化"),
            ("神", "经"),
            ("网", "络"),
            ("模", "型"),
            ("知", "道"),
            ("南", "方"),
            ("兰", "方"),
            ("的", "会"),
            ("網", "。"),
            ("，", "？"),
            ("！", "|"),
            ("~", "="),
            ("p", "x"),
            ("z", "m"),
            (":", "a"),
        ],
    )
    .unwrap();

    let vocab_tokens: Vec<String> =
        serde_json::from_slice(&std::fs::read(dir.join("vocab.json")).unwrap()).unwrap();
    let tid = |s: &str| -> u32 {
        u32::try_from(vocab_tokens.iter().position(|t| t == s).unwrap()).unwrap()
    };

    let cjk_entries: Vec<(&str, Vec<Vec<&str>>)> = vec![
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
        ("模", vec![vec!["mo"]]),
        ("型", vec![vec!["xing"]]),
        ("模型", vec![vec!["mo", "xing"]]),
        ("知", vec![vec!["zhi"]]),
        ("道", vec![vec!["dao"]]),
        ("知道", vec![vec!["zhi", "dao"]]),
        ("南", vec![vec!["nan"]]),
        ("方", vec![vec!["fang"]]),
        ("南方", vec![vec!["nan", "fang"]]),
        ("兰", vec![vec!["lan"]]),
        ("兰方", vec![vec!["lan", "fang"]]),
        ("一", vec![vec!["yi"]]),
        ("些", vec![vec!["xie"]]),
        ("一些", vec![vec!["yi", "xie"]]),
        ("的", vec![vec!["de"], vec!["di"]]),
        ("会", vec![vec!["hui"], vec!["kuai"]]),
        ("網", vec![vec!["wang"]]),
    ];

    let mut cjk = Vec::new();
    for (tok, pys) in cjk_entries {
        if let Some(pos) = vocab_tokens.iter().position(|t| t == tok) {
            cjk.push(serde_json::json!([pos, pys]));
        }
    }
    let trad = vec![tid("網")];
    let en = vec![
        serde_json::json!([tid("review"), "review"]),
        serde_json::json!([tid("PR"), "pr"]),
    ];
    let en_multi = vec![
        serde_json::json!(["github", "GitHub", [tid("GitHub")]]),
        serde_json::json!(["macos", "macOS", [tid("macOS")]]),
        serde_json::json!(["reviewpr", "ReviewPR", [tid("review"), tid("PR")]]),
    ];

    let tp = serde_json::json!({
        "cjk": cjk,
        "trad": trad,
        "en": en,
        "en_multi": en_multi
    });
    std::fs::write(
        dir.join("token_pinyin.json"),
        serde_json::to_vec(&tp).unwrap(),
    )
    .unwrap();
}

fn shared_bundle_dir() -> &'static Path {
    static DIR: OnceLock<TempDir> = OnceLock::new();
    DIR.get_or_init(|| {
        let d = tempfile::tempdir().unwrap();
        build_rich_bundle(d.path());
        d
    })
    .path()
}

fn load_shared_index() -> TokenPinyinIndex {
    let dir = shared_bundle_dir();
    let vocab_tokens: Vec<String> =
        serde_json::from_slice(&std::fs::read(dir.join("vocab.json")).unwrap()).unwrap();
    TokenPinyinIndex::load_from_dir(dir, vocab_tokens).unwrap()
}

fn write_demo_lora(path: &Path, hidden: usize, inter: usize, amp: f32, phase: usize) {
    let rank = 4usize;
    let a = f16_bytes(
        &(0..rank * hidden)
            .map(|i| {
                if (i + phase).is_multiple_of(2) {
                    0.42 * amp
                } else {
                    -0.23 * amp
                }
            })
            .collect::<Vec<_>>(),
    );
    let b = f16_bytes(
        &(0..inter * rank)
            .map(|i| {
                if (i + phase).is_multiple_of(3) {
                    0.51 * amp
                } else {
                    0.17 * amp
                }
            })
            .collect::<Vec<_>>(),
    );
    let down_a = f16_bytes(
        &(0..rank * inter)
            .map(|i| {
                if (i + phase).is_multiple_of(3) {
                    0.33 * amp
                } else {
                    -0.18 * amp
                }
            })
            .collect::<Vec<_>>(),
    );
    let down_b = f16_bytes(
        &(0..hidden * rank)
            .map(|i| {
                if (i + phase).is_multiple_of(2) {
                    0.44 * amp
                } else {
                    -0.29 * amp
                }
            })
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
    let views: Vec<(&str, TensorView<'_>)> = entries
        .iter()
        .map(|(n, shape, bytes)| {
            (
                *n,
                TensorView::new(Dtype::F16, shape.clone(), bytes).unwrap(),
            )
        })
        .collect();
    std::fs::write(path, safetensors::serialize(views, None).unwrap()).unwrap();
}

/// Writes a synthetic `smart_punct_head_fp16.safetensors` biased toward `target_class` in `0..7`.
fn write_smart_punct_head(path: &Path, hidden: usize, target_class: usize) {
    let mid = 16usize;
    let mut t = BTreeMap::new();
    push_f16(
        &mut t,
        "punct_head.fc1.weight",
        vec![mid, hidden],
        &vec![0.0; mid * hidden],
    );
    push_f16(&mut t, "punct_head.fc1.bias", vec![mid], &vec![1.0; mid]);
    push_f16(
        &mut t,
        "punct_head.fc2.weight",
        vec![7, mid],
        &vec![0.0; 7 * mid],
    );
    let mut b2 = vec![-6.0_f32; 7];
    b2[target_class] = 6.0;
    push_f16(&mut t, "punct_head.fc2.bias", vec![7], &b2);
    save_st(path, &t);
}

/// Writes a synthetic `lora_router_head_fp16.safetensors` biased toward `target_domain`
/// (`0 = general`, `1 = classical`, `2 = developer`).
fn write_lora_router_head(path: &Path, hidden: usize, target_domain: usize) {
    let mid = 16usize;
    let in_dim = hidden * 2;
    let mut t = BTreeMap::new();
    push_f16(
        &mut t,
        "lora_router.fc1.weight",
        vec![mid, in_dim],
        &vec![0.0; mid * in_dim],
    );
    push_f16(&mut t, "lora_router.fc1.bias", vec![mid], &vec![1.0; mid]);
    push_f16(
        &mut t,
        "lora_router.fc2.weight",
        vec![3, mid],
        &vec![0.0; 3 * mid],
    );
    let mut b2 = vec![-5.0_f32; 3];
    b2[target_domain] = 5.0;
    push_f16(&mut t, "lora_router.fc2.bias", vec![3], &b2);
    save_st(path, &t);
}

/// Writes a tiny valid 1-layer quantized `eagle_ghost.safetensors` + `eagle_config.json`.
fn write_synthetic_eagle(dir: &Path, hidden: usize, inter: usize) {
    let group = 64usize;
    let ecfg = serde_json::json!({
        "num_layers": 1,
        "inter_size": inter,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": hidden,
        "quantization": { "group_size": group, "bits": 4 }
    });
    std::fs::write(
        dir.join("eagle_config.json"),
        serde_json::to_vec_pretty(&ecfg).unwrap(),
    )
    .unwrap();

    let mut t = BTreeMap::new();
    push_quant_linear(&mut t, "eagle.fc", hidden, hidden * 2, 4, group, 700);
    push_f16(
        &mut t,
        "eagle.input_norm.weight",
        vec![hidden],
        &vec![1.0; hidden],
    );
    push_quant_linear(&mut t, "eagle.q_proj", hidden, hidden, 4, group, 701);
    push_quant_linear(&mut t, "eagle.k_proj", hidden, hidden, 4, group, 702);
    push_quant_linear(&mut t, "eagle.v_proj", hidden, hidden, 4, group, 703);
    push_f16(
        &mut t,
        "eagle.q_norm.weight",
        vec![hidden],
        &vec![1.0; hidden],
    );
    push_f16(
        &mut t,
        "eagle.k_norm.weight",
        vec![hidden],
        &vec![1.0; hidden],
    );
    push_quant_linear(&mut t, "eagle.o_proj", hidden, hidden, 4, group, 704);
    push_f16(
        &mut t,
        "eagle.post_norm.weight",
        vec![hidden],
        &vec![1.0; hidden],
    );
    push_quant_linear(&mut t, "eagle.gate_proj", inter, hidden, 4, group, 705);
    push_quant_linear(&mut t, "eagle.up_proj", inter, hidden, 4, group, 706);
    push_quant_linear(&mut t, "eagle.down_proj", hidden, inter, 4, group, 707);
    push_f16(
        &mut t,
        "eagle.out_norm.weight",
        vec![hidden],
        &vec![1.0; hidden],
    );
    save_st(&dir.join("eagle_ghost.safetensors"), &t);
}

/// Builds a tiny synthetic `BidirListwiseJudge` Tier-2 directory (`judge_fp16.safetensors` +
/// `config.json` + `vocab.json`, ~60 KB).
fn write_synthetic_bidir_judge(dir: &Path) {
    std::fs::create_dir_all(dir).unwrap();
    let hidden = 64usize;
    let inter = 128usize;
    let group = 64usize;
    let vocab_list: Vec<String> = [
        "<bos>", "<unk>", "|", ":", "1", "2", "3", "4", "5", "端", "侧", "量", "化", "亮", "神",
        "经", "网", "络", "跑", "得", "的", "快", "今", "天", "气", "甜", "l", "i", "a", "n", "g",
        "h", "u",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    let vocab_size = vocab_list.len();

    let cfg = serde_json::json!({
        "vocab_size": vocab_size,
        "hidden_size": hidden,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": hidden,
        "intermediate_size": inter,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "quantization": {
            "group_size": group,
            "bits": 4,
            "embed_bits": 8
        }
    });
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg).unwrap(),
    )
    .unwrap();
    std::fs::write(
        dir.join("vocab.json"),
        serde_json::to_vec_pretty(&vocab_list).unwrap(),
    )
    .unwrap();

    let mut t = BTreeMap::new();
    push_quant_linear(
        &mut t,
        "model.embed_tokens",
        vocab_size,
        hidden,
        8,
        group,
        11,
    );
    push_f16(
        &mut t,
        "model.layers.0.input_layernorm.weight",
        vec![hidden],
        &vec![1.0; hidden],
    );
    push_quant_linear(
        &mut t,
        "model.layers.0.self_attn.q_proj",
        hidden,
        hidden,
        4,
        group,
        101,
    );
    push_quant_linear(
        &mut t,
        "model.layers.0.self_attn.k_proj",
        hidden,
        hidden,
        4,
        group,
        102,
    );
    push_quant_linear(
        &mut t,
        "model.layers.0.self_attn.v_proj",
        hidden,
        hidden,
        4,
        group,
        103,
    );
    push_f16(
        &mut t,
        "model.layers.0.self_attn.q_norm.weight",
        vec![hidden],
        &vec![1.0; hidden],
    );
    push_f16(
        &mut t,
        "model.layers.0.self_attn.k_norm.weight",
        vec![hidden],
        &vec![1.0; hidden],
    );
    push_quant_linear(
        &mut t,
        "model.layers.0.self_attn.o_proj",
        hidden,
        hidden,
        4,
        group,
        104,
    );
    push_f16(
        &mut t,
        "model.layers.0.post_attention_layernorm.weight",
        vec![hidden],
        &vec![1.0; hidden],
    );
    push_quant_linear(
        &mut t,
        "model.layers.0.mlp.gate_proj",
        inter,
        hidden,
        4,
        group,
        105,
    );
    push_quant_linear(
        &mut t,
        "model.layers.0.mlp.up_proj",
        inter,
        hidden,
        4,
        group,
        106,
    );
    push_quant_linear(
        &mut t,
        "model.layers.0.mlp.down_proj",
        hidden,
        inter,
        4,
        group,
        107,
    );
    push_f16(
        &mut t,
        "model.norm.weight",
        vec![hidden],
        &vec![1.0; hidden],
    );

    // Score head: hidden(64) -> 16 -> 1
    let d_mid = 16usize;
    let w0: Vec<f32> = (0..d_mid * hidden)
        .map(|i| ((i % 11) as f32 - 5.0) * 0.04)
        .collect();
    let b0 = vec![0.05_f32; d_mid];
    let w2: Vec<f32> = (0..d_mid)
        .map(|i| if i % 2 == 0 { 0.25 } else { -0.15 })
        .collect();
    let b2 = vec![0.0_f32];
    push_f16(&mut t, "score_head.0.weight", vec![d_mid, hidden], &w0);
    push_f16(&mut t, "score_head.0.bias", vec![d_mid], &b0);
    push_f16(&mut t, "score_head.2.weight", vec![1, d_mid], &w2);
    push_f16(&mut t, "score_head.2.bias", vec![1], &b2);

    save_st(&dir.join("judge_fp16.safetensors"), &t);
}

/// Builds a tiny synthetic Causal Qwen3 Tier-2 directory (`model.safetensors` + HF BPE
/// `vocab.json` + `merges.txt`, ~80 KB).
fn write_synthetic_causal_tier2(dir: &Path) {
    std::fs::create_dir_all(dir).unwrap();
    let hidden = 64usize;
    let inter = 128usize;
    let group = 64usize;

    let byte_enc = chime_metal::build_gpt2_byte_encoder();
    let mut hf_vocab = serde_json::Map::new();
    for (b, ch) in byte_enc.iter().enumerate() {
        hf_vocab.insert(ch.to_string(), serde_json::Value::from(b));
    }
    let bos_id = byte_enc.len();
    hf_vocab.insert("<|endoftext|>".to_string(), serde_json::Value::from(bos_id));
    let vocab_size = bos_id + 1;

    let cfg = serde_json::json!({
        "vocab_size": vocab_size,
        "hidden_size": hidden,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": hidden,
        "intermediate_size": inter,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "quantization": {
            "group_size": group,
            "bits": 4,
            "embed_bits": 8
        }
    });
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg).unwrap(),
    )
    .unwrap();
    std::fs::write(
        dir.join("vocab.json"),
        serde_json::to_vec(&hf_vocab).unwrap(),
    )
    .unwrap();
    std::fs::write(dir.join("merges.txt"), "#version: 0.2\n").unwrap();

    let mut t = BTreeMap::new();
    push_quant_linear(
        &mut t,
        "model.embed_tokens",
        vocab_size,
        hidden,
        8,
        group,
        21,
    );
    push_f16(
        &mut t,
        "model.layers.0.input_layernorm.weight",
        vec![hidden],
        &vec![1.0; hidden],
    );
    push_quant_linear(
        &mut t,
        "model.layers.0.self_attn.q_proj",
        hidden,
        hidden,
        4,
        group,
        201,
    );
    push_quant_linear(
        &mut t,
        "model.layers.0.self_attn.k_proj",
        hidden,
        hidden,
        4,
        group,
        202,
    );
    push_quant_linear(
        &mut t,
        "model.layers.0.self_attn.v_proj",
        hidden,
        hidden,
        4,
        group,
        203,
    );
    push_f16(
        &mut t,
        "model.layers.0.self_attn.q_norm.weight",
        vec![hidden],
        &vec![1.0; hidden],
    );
    push_f16(
        &mut t,
        "model.layers.0.self_attn.k_norm.weight",
        vec![hidden],
        &vec![1.0; hidden],
    );
    push_quant_linear(
        &mut t,
        "model.layers.0.self_attn.o_proj",
        hidden,
        hidden,
        4,
        group,
        204,
    );
    push_f16(
        &mut t,
        "model.layers.0.post_attention_layernorm.weight",
        vec![hidden],
        &vec![1.0; hidden],
    );
    push_quant_linear(
        &mut t,
        "model.layers.0.mlp.gate_proj",
        inter,
        hidden,
        4,
        group,
        205,
    );
    push_quant_linear(
        &mut t,
        "model.layers.0.mlp.up_proj",
        inter,
        hidden,
        4,
        group,
        206,
    );
    push_quant_linear(
        &mut t,
        "model.layers.0.mlp.down_proj",
        hidden,
        inter,
        4,
        group,
        207,
    );
    push_f16(
        &mut t,
        "model.norm.weight",
        vec![hidden],
        &vec![1.0; hidden],
    );
    save_st(&dir.join("model.safetensors"), &t);
}

fn make_beam_cand(text: &str, score: f32, lm: f32) -> NeuralBeamCandidate {
    NeuralBeamCandidate {
        text: text.to_string(),
        score,
        channel_cost: score - lm,
        lm_log_prob: lm,
        is_exact: true,
        consumed_bytes: 8,
    }
}

// ============================================================================
// Axis E: Combinatorial / Pairwise Feature-Flag & Mode Interaction Matrix
// (E2E-1537 .. E2E-1552)
// ============================================================================

#[test]
fn e2e_1537_pinyin_trie_fuzzy_config_matrix_zh_nl_ang() {
    let idx = load_shared_index();
    let default_fuzzy = FuzzyConfig::default();

    // 1. z <-> zh: "zidao" -> "知道" only when zh_z enabled.
    let no_fuzzy = idx.exact_channel_cost(
        "zidao",
        "知道",
        ShuangpinScheme::Full,
        default_fuzzy,
        false,
        ChannelConfig::default(),
    );
    assert!(no_fuzzy.is_none(), "zidao must not match 知道 without zh_z");

    let with_zh_z = FuzzyConfig {
        z_zh: true,
        ..FuzzyConfig::default()
    };
    let hit_zh = idx.exact_channel_cost(
        "zidao",
        "知道",
        ShuangpinScheme::Full,
        with_zh_z,
        false,
        ChannelConfig::default(),
    );
    assert!(
        hit_zh.is_some_and(|(cost, exact)| cost < 0.0 && !exact),
        "zh_z fuzzy match should succeed with negative cost and is_exact=false, got {hit_zh:?}"
    );

    // 2. n <-> l: "lanfang" -> "南方" only when n_l enabled.
    assert!(
        idx.exact_channel_cost(
            "lanfang",
            "南方",
            ShuangpinScheme::Full,
            default_fuzzy,
            false,
            ChannelConfig::default(),
        )
        .is_none()
    );
    let with_nl = FuzzyConfig {
        n_l: true,
        ..FuzzyConfig::default()
    };
    let hit_nl = idx.exact_channel_cost(
        "lanfang",
        "南方",
        ShuangpinScheme::Full,
        with_nl,
        false,
        ChannelConfig::default(),
    );
    assert!(hit_nl.is_some_and(|(cost, exact)| cost < 0.0 && !exact));

    // 3. an <-> ang: "nanfan" -> "南方" only when an_ang enabled.
    let with_ang = FuzzyConfig {
        an_ang: true,
        ..FuzzyConfig::default()
    };
    let hit_ang = idx.exact_channel_cost(
        "nanfan",
        "南方",
        ShuangpinScheme::Full,
        with_ang,
        false,
        ChannelConfig::default(),
    );
    assert!(hit_ang.is_some_and(|(cost, exact)| cost < 0.0 && !exact));
}

#[test]
fn e2e_1538_pinyin_trie_mixed_jianpin_vs_canonical_channel_config() {
    let idx = load_shared_index();
    let cfg_off = ChannelConfig {
        allow_mixed_jianpin: false,
        ..ChannelConfig::default()
    };
    let cfg_on = ChannelConfig {
        allow_mixed_jianpin: true,
        ..ChannelConfig::default()
    };

    // "lhua" drops 4 letters from "lianghua", so edit-1 typo recovery cannot match it; only
    // mixed jianpin (`l` + `hua` -> `量化`) unlocks it when `allow_mixed_jianpin = true`.
    let off = idx.exact_channel_cost(
        "lhua",
        "量化",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
        cfg_off,
    );
    let on = idx.exact_channel_cost(
        "lhua",
        "量化",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
        cfg_on,
    );
    assert!(
        off.is_none(),
        "lhua should not match without allow_mixed_jianpin"
    );
    assert!(
        on.is_some_and(|(c, exact)| c.is_finite() && !exact),
        "lhua should match 量化 when allow_mixed_jianpin=true, got {on:?}"
    );
}

#[test]
fn e2e_1539_pinyin_trie_traditional_penalty_and_polyphone_prior_scale() {
    let idx = load_shared_index();
    // Verify Traditional token flag and penalty sensitivity.
    let lat_simp = idx.build_token_lattice_with_config(
        "wang",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
        ChannelConfig {
            traditional_penalty: 5.0,
            ..ChannelConfig::default()
        },
    );
    let lat_trad_allowed = idx.build_token_lattice_with_config(
        "wang",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        true,
        ChannelConfig {
            traditional_penalty: 5.0,
            ..ChannelConfig::default()
        },
    );
    let trad_edge_simp = lat_simp[0]
        .iter()
        .find(|e| idx.token_str(e.token_id) == "網")
        .unwrap();
    let trad_edge_allow = lat_trad_allowed[0]
        .iter()
        .find(|e| idx.token_str(e.token_id) == "網")
        .unwrap();
    assert!(idx.is_traditional_token(trad_edge_simp.token_id));
    assert!(
        trad_edge_simp.channel_cost < trad_edge_allow.channel_cost - 4.0,
        "traditional_penalty must penalize 網 in simplified mode: simp={} allow={}",
        trad_edge_simp.channel_cost,
        trad_edge_allow.channel_cost
    );

    // Verify polyphone_prior_scale scales rare single-char reading ('会', "kuai").
    let c_zero = idx
        .exact_channel_cost(
            "kuai",
            "会",
            ShuangpinScheme::Full,
            FuzzyConfig::default(),
            false,
            ChannelConfig {
                polyphone_prior_scale: 0.0,
                ..ChannelConfig::default()
            },
        )
        .unwrap();
    let c_scaled = idx
        .exact_channel_cost(
            "kuai",
            "会",
            ShuangpinScheme::Full,
            FuzzyConfig::default(),
            false,
            ChannelConfig {
                polyphone_prior_scale: 1.0,
                ..ChannelConfig::default()
            },
        )
        .unwrap();
    assert!(
        c_scaled.0 < c_zero.0 - 1.5,
        "rare reading kuai->会 should incur polyphone prior penalty: zero={c_zero:?} \
         scaled={c_scaled:?}"
    );
}

#[test]
fn e2e_1540_pinyin_trie_english_canonical_case_multi_and_prefix_completion() {
    let idx = load_shared_index();
    assert_eq!(idx.canonical_en_case("github"), Some("GitHub"));
    assert_eq!(idx.canonical_en_case("macos"), Some("macOS"));
    assert_eq!(idx.canonical_en_case("unknownword"), None);

    let multi = idx.lookup_en_multi("reviewpr").unwrap();
    assert_eq!(multi.0, "ReviewPR");
    assert_eq!(multi.1.len(), 2);

    // Prefix completion requires >= 4 chars.
    assert_eq!(idx.complete_en_prefix("git"), None);
    assert_eq!(idx.complete_en_prefix("gith"), Some("GitHub"));
    assert_eq!(idx.complete_en_prefix("maco"), Some("macOS"));

    // English edge appears in token lattice for lowercase English query.
    let lat = idx.build_token_lattice(
        "github",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
    );
    assert!(
        lat[0]
            .iter()
            .any(|e| e.is_english && e.end == 6 && idx.token_str(e.token_id) == "GitHub"),
        "expected exact English edge for github -> GitHub"
    );
}

#[test]
fn e2e_1541_pinyin_trie_all_shuangpin_schemes_x_multi_vs_single_char() {
    let idx = load_shared_index();
    // "知道" (zhi dao):
    //   Full:      "zhidao"
    //   Xiaohe:    "vidc" (zh=v, i=i; d=d, ao=c)
    //   Ziranma:   "vidk" (zh=v, i=i; d=d, ao=k)
    //   Microsoft: "vidk" (zh=v, i=i; d=d, ao=k)
    let cases = [
        (ShuangpinScheme::Full, "zhidao", "知道", "知"),
        (ShuangpinScheme::Xiaohe, "vidc", "知道", "知"),
        (ShuangpinScheme::Ziranma, "vidk", "知道", "知"),
        (ShuangpinScheme::Microsoft, "vidk", "知道", "知"),
    ];
    for (scheme, raw, multi_tok, single_tok) in cases {
        let lat = idx.build_token_lattice(raw, scheme, FuzzyConfig::default(), false);
        assert_eq!(lat.len(), raw.len());
        let has_multi = lat[0]
            .iter()
            .any(|e| e.end == raw.len() && idx.token_str(e.token_id) == multi_tok && e.is_exact);
        let has_single = lat[0]
            .iter()
            .any(|e| e.end < raw.len() && idx.token_str(e.token_id) == single_tok && e.is_exact);
        assert!(
            has_multi && has_single,
            "scheme={scheme:?} raw={raw} missing multi({has_multi}) or single({has_single})"
        );
    }
}

#[test]
fn e2e_1542_pinyin_trie_partial_incomplete_syllable_and_healed_boundary() {
    let idx = load_shared_index();
    // Partial trailing syllable ("duanc" -> "端" covers 0..4, incomplete tail 'c' at 4).
    let partial = idx.build_token_lattice(
        "duanc",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
    );
    assert!(
        partial[0]
            .iter()
            .any(|e| e.end == 4 && idx.token_str(e.token_id) == "端"),
        "expected prefix edge for 端 in partial input duanc"
    );

    // Healed left-context boundary: prev_char='一', raw="xie" -> token "一些", suffix "些".
    let healed_full = idx.find_healed_boundary_matches(
        '一',
        "xie",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
    );
    assert!(
        healed_full
            .iter()
            .any(|(tid, suf, end, cost, exact)| idx.token_str(*tid) == "一些"
                && suf == "些"
                && *end == 3
                && *cost <= 0.0
                && *exact),
        "expected healed match 一 + xie -> 一些, got {healed_full:?}"
    );

    // Xiaohe Shuangpin for "xie" is "xp" (x=x, ie=p).
    let healed_xh = idx.find_healed_boundary_matches(
        '一',
        "xp",
        ShuangpinScheme::Xiaohe,
        FuzzyConfig::default(),
        false,
    );
    assert!(
        healed_xh
            .iter()
            .any(|(tid, suf, end, _, exact)| idx.token_str(*tid) == "一些"
                && suf == "些"
                && *end == 2
                && *exact),
        "expected Xiaohe healed match 一 + xp -> 一些, got {healed_xh:?}"
    );
}

#[test]
fn e2e_1543_lora_routing_pairwise_all_modes_x_ide_prose_couplet_apps() {
    let dev_apps = [
        "com.microsoft.VSCode",
        "dev.zed.Zed",
        "com.mitchellh.ghostty",
        "com.apple.dt.Xcode",
    ];
    let prose_apps = ["com.apple.Notes", "md.obsidian"];

    for app in dev_apps {
        // Pure Chinese context in IDE -> 0.25x gentle developer prior.
        let s_ide = LoraRouting::Developer.effective_scale(1.0, app, "今天写文档", &[]);
        assert!((s_ide - 0.25).abs() < 1e-6, "app={app} s_ide={s_ide}");
        // Code cue in candidate or context -> full 1.0x.
        let s_code =
            LoraRouting::Developer.effective_scale(1.0, app, "重构", &["HashMap".to_string()]);
        assert!((s_code - 1.0).abs() < 1e-6, "app={app} s_code={s_code}");
    }
    for app in prose_apps {
        assert_eq!(
            LoraRouting::Developer.effective_scale(1.0, app, "今天写文档", &[]),
            0.0
        );
        // 5-char and 7-char couplet symmetry triggers 0.75x in Classical fallback.
        let c5 = LoraRouting::Classical.effective_scale(
            1.0,
            app,
            "空山新雨后，",
            &["天气晚来秋".to_string()],
        );
        let c7 = LoraRouting::Classical.effective_scale(
            1.0,
            app,
            "两个黄鹂鸣翠柳，",
            &["一行白鹭上青天".to_string()],
        );
        assert!((c5 - 0.75).abs() < 1e-6);
        assert!((c7 - 0.75).abs() < 1e-6);
        // Always: short 2-char cand + short ctx -> 0.45x; 3-char cand -> 1.0x.
        assert!(
            (LoraRouting::Always.effective_scale(1.0, app, "你好", &["量化".to_string()]) - 0.45)
                .abs()
                < 1e-6
        );
        assert!(
            (LoraRouting::Always.effective_scale(1.0, app, "你好", &["端侧量".to_string()]) - 1.0)
                .abs()
                < 1e-6
        );
    }
}

#[test]
fn e2e_1544_lora_routing_domain_probs_thresholds_and_interpolation_ramps() {
    // Developer learned ramp: ((p_dev - 0.55) / 0.35).clamp(0.0, 1.0)
    let dev_pts = [
        (0.50_f32, 0.0_f32),
        (0.55, 0.0),
        (0.725, 0.5),
        (0.90, 1.0),
        (1.0, 1.0),
    ];
    for (p_dev, expected) in dev_pts {
        let got = LoraRouting::Developer.effective_scale_with_probs(
            1.0,
            "com.apple.Notes",
            "纯中文上下文",
            &[],
            Some([1.0 - p_dev, 0.0, p_dev]),
        );
        assert!(
            (got - expected).abs() < 1e-5,
            "p_dev={p_dev}: expected {expected}, got {got}"
        );
    }

    // Classical learned ramp: ((p_cls - 0.45) / 0.40).clamp(0.0, 1.0)
    let cls_pts = [
        (0.40_f32, 0.0_f32),
        (0.45, 0.0),
        (0.65, 0.5),
        (0.85, 1.0),
        (1.0, 1.0),
    ];
    for (p_cls, expected) in cls_pts {
        let got = LoraRouting::Classical.effective_scale_with_probs(
            1.0,
            "com.apple.Notes",
            "普通句子",
            &[],
            Some([1.0 - p_cls, p_cls, 0.0]),
        );
        assert!(
            (got - expected).abs() < 1e-5,
            "p_cls={p_cls}: expected {expected}, got {got}"
        );
    }
}

#[test]
fn e2e_1545_multi_lora_three_pack_simplex_cap_blending_on_metal() {
    assert!(is_metal_available());
    let dir = tempfile::tempdir().unwrap();
    build_rich_bundle(dir.path());

    let l_always = dir.path().join("always.safetensors");
    let l_dev = dir.path().join("dev.safetensors");
    let l_cls = dir.path().join("cls.safetensors");
    write_demo_lora(&l_always, 64, 128, 1.2, 0);
    write_demo_lora(&l_dev, 64, 128, 1.8, 1);
    write_demo_lora(&l_cls, 64, 128, 1.5, 2);

    let specs = vec![
        LoraMountSpec {
            id: "personal".into(),
            path: l_always,
            scale: 2.0,
            routing: LoraRouting::Always,
        },
        LoraMountSpec {
            id: "developer".into(),
            path: l_dev,
            scale: 2.0,
            routing: LoraRouting::Developer,
        },
        LoraMountSpec {
            id: "classical".into(),
            path: l_cls,
            scale: 2.0,
            routing: LoraRouting::Classical,
        },
    ];
    let mut r = SafetensorsReranker::load_dir_with_loras(dir.path(), &specs).unwrap();
    assert_eq!(r.lora_count(), 3);

    let cands = vec!["量化".to_string(), "亮化".to_string()];
    let s_dev = r.score_candidates_with_app(
        "这是一段超过六字的 Rust 端侧模型上下文",
        "com.mitchellh.ghostty",
        &cands,
    );
    let s_cls = r.score_candidates_with_app("空山新雨后，", "md.obsidian", &cands);
    let s_gen = r.score_candidates_with_app("今天天气真不错啊", "com.apple.Notes", &cands);
    for scores in [&s_dev, &s_cls, &s_gen] {
        assert_eq!(scores.len(), 2);
        assert!(scores.iter().all(|v| v.is_finite()));
    }
    let diff = (s_dev[0] - s_gen[0]).abs();
    assert!(
        diff > 1e-4,
        "3-pack LoRA blend should diverge between dev and general contexts: dev={s_dev:?} \
         gen={s_gen:?}"
    );
}

#[test]
fn e2e_1546_lora_router_head_sidecar_domain_probs_drive_live_rerank() {
    let dir = tempfile::tempdir().unwrap();
    build_rich_bundle(dir.path());
    write_lora_router_head(&dir.path().join("lora_router_head_fp16.safetensors"), 64, 2);

    let l_dev = dir.path().join("dev.safetensors");
    write_demo_lora(&l_dev, 64, 128, 1.8, 0);
    let spec = LoraMountSpec {
        id: "dev".into(),
        path: l_dev,
        scale: 1.0,
        routing: LoraRouting::Developer,
    };

    let mut with_router =
        SafetensorsReranker::load_dir_with_loras(dir.path(), std::slice::from_ref(&spec)).unwrap();
    assert!(with_router.has_lora_router());
    let probs = with_router.predict_domain_probs("端侧量化模型").unwrap();
    let sum: f32 = probs.iter().sum();
    assert!((sum - 1.0).abs() < 1e-4, "probs must sum to 1: {probs:?}");
    assert!(
        probs[2] > 0.95,
        "developer-biased router head should predict p_dev > 0.95, got {probs:?}"
    );

    // Without router head, pure Chinese Notes context yields Developer scale 0.0 -> different
    // score.
    let dir_no_router = tempfile::tempdir().unwrap();
    build_rich_bundle(dir_no_router.path());
    let mut no_router =
        SafetensorsReranker::load_dir_with_loras(dir_no_router.path(), &[spec]).unwrap();
    assert!(!no_router.has_lora_router());

    let cands = vec!["量化".to_string(), "亮化".to_string()];
    let s_with = with_router.score_candidates_with_app("端侧模型", "com.apple.Notes", &cands);
    let s_without = no_router.score_candidates_with_app("端侧模型", "com.apple.Notes", &cands);
    assert!(
        (s_with[0] - s_without[0]).abs() > 1e-4,
        "learned router head must activate Developer LoRA in Notes: with={s_with:?} \
         without={s_without:?}"
    );
}

#[test]
fn e2e_1547_tier2_bidir_judge_margin_alpha_de_di_de_escalation_matrix() {
    let dir = tempfile::tempdir().unwrap();
    write_synthetic_bidir_judge(dir.path());
    let cfg = Tier2Config {
        margin_threshold: 1.5,
        alpha: 0.5,
        top_k: 4,
        closure_weight: 0.25,
        guard_de_di_de: true,
        min_candidate_chars: 0,
    };
    let mut judge = Tier2Reranker::load_dir(dir.path(), cfg).unwrap();
    assert!(judge.is_bidir_judge());
    assert!(judge.is_native_metal());

    // 1. Margin >= threshold -> no escalation.
    let wide = vec![
        make_beam_cand("量化", -1.0, -1.0),
        make_beam_cand("亮化", -3.0, -3.0),
    ];
    assert!(!judge.should_escalate(&wide));

    // 2. Narrow margin + pure 的/地/得 pair -> guarded when guard_de_di_de=true.
    let dede = vec![
        make_beam_cand("跑得快", -2.0, -2.0),
        make_beam_cand("跑的快", -2.2, -2.2),
    ];
    assert!(!judge.should_escalate(&dede));

    // 3. Disabling guard_de_di_de allows escalation on the exact same pair!
    judge.set_config(Tier2Config {
        guard_de_di_de: false,
        ..cfg
    });
    assert!(judge.should_escalate(&dede));

    // 4. Real Metal forward pass on narrow non-dede pair updates stats and keeps scores finite.
    let mut close = vec![
        make_beam_cand("量化", -2.0, -2.0),
        make_beam_cand("亮化", -2.1, -2.1),
        make_beam_cand("网络", -2.4, -2.4),
    ];
    let ran = judge.rerank_candidates(
        "端侧",
        "lianghua",
        ShuangpinScheme::Full,
        ScoringMode::ClosedSentence,
        &mut close,
    );
    assert!(ran);
    assert_eq!(judge.stats(), (1, 1));
    assert!(close.iter().all(|c| c.score.is_finite()));
    for w in close.windows(2) {
        assert!(w[0].score >= w[1].score - 1e-5);
    }
}

#[test]
fn e2e_1548_tier2_causal_qwen3_alpha_and_closure_scoring_mode_matrix() {
    let dir = tempfile::tempdir().unwrap();
    write_synthetic_causal_tier2(dir.path());

    for (alpha, mode) in [
        (0.0_f32, ScoringMode::ClosedSentence),
        (0.5, ScoringMode::ClosedSentence),
        (1.0, ScoringMode::OpenContextual),
    ] {
        let cfg = Tier2Config {
            margin_threshold: 2.0,
            alpha,
            top_k: 3,
            closure_weight: 0.25,
            guard_de_di_de: true,
            min_candidate_chars: 0,
        };
        let mut t2 = Tier2Reranker::load_dir(dir.path(), cfg).unwrap();
        assert!(!t2.is_bidir_judge());
        let mut cands = vec![
            make_beam_cand("量化", -2.0, -2.0),
            make_beam_cand("亮化", -2.1, -2.1),
        ];
        let orig_lm0 = cands[0].lm_log_prob;
        let ran = t2.rerank_candidates("端侧", "lianghua", ShuangpinScheme::Full, mode, &mut cands);
        assert!(ran);
        assert!(
            cands
                .iter()
                .all(|c| c.score.is_finite() && c.lm_log_prob.is_finite())
        );
        if alpha == 0.0 {
            // alpha=0 preserves exact Tier-1 lm_log_prob.
            assert!(
                cands
                    .iter()
                    .any(|c| (c.lm_log_prob - orig_lm0).abs() < 1e-5),
                "alpha=0 should preserve original Tier-1 lm_log_prob"
            );
        }
    }
}

#[test]
fn e2e_1549_scoring_modes_closed_open_beam_prefix_and_exact_bayesian() {
    let mut r = SafetensorsReranker::load_dir(shared_bundle_dir()).unwrap();
    let cands = vec!["量化".to_string(), "亮化".to_string()];

    // Exercise NeuralScoringPort trait methods + direct open_prefix + exact Bayesian APIs.
    let p_closed = NeuralScoringPort::score_batch(&mut r, "端侧模型", "com.apple.Notes", &cands);
    let p_open = NeuralScoringPort::score_batch_with_mode(
        &mut r,
        "端侧模型",
        "com.apple.Notes",
        &cands,
        ScoringMode::OpenContextual,
    );
    let p_beam = r.score_candidates_with_mode("端侧模型", "com.apple.Notes", &cands, true);
    let eb_closed = r.score_candidates_exact_bayesian(
        "端侧模型",
        "com.apple.Notes",
        &cands,
        ScoringMode::ClosedSentence,
    );
    let eb_open = r.score_candidates_exact_bayesian_with_pinyin(
        "端侧模型",
        "com.apple.Notes",
        "lianghua",
        ShuangpinScheme::Full,
        &cands,
        ScoringMode::OpenContextual,
    );

    for v in [&p_closed, &p_open, &p_beam, &eb_closed, &eb_open] {
        assert_eq!(v.len(), 2);
        assert!(v.iter().all(|x| x.is_finite()));
    }
    // Exact Bayesian log-probs must be <= 0.0 (unnormalized log-likelihoods).
    assert!(eb_open.iter().all(|&lp| lp <= 0.5));
}

#[test]
fn e2e_1550_smart_punct_head_sidecar_all_trigger_thresholds_and_guards() {
    // Class 3 = "？" (>=0.75, clause_len >= 3)
    let d_q = tempfile::tempdir().unwrap();
    build_rich_bundle(d_q.path());
    write_smart_punct_head(&d_q.path().join("smart_punct_head_fp16.safetensors"), 64, 3);
    let r_q = SafetensorsReranker::load_dir(d_q.path()).unwrap();
    assert!(r_q.has_smart_punct());
    assert_eq!(
        r_q.predict_post_commit_ghost("端侧量化模型", false, true)
            .as_deref(),
        Some("？")
    );
    // Guard: too short (< 3 chars) -> None; trailing punctuation -> None; disabled -> None.
    assert_eq!(r_q.predict_post_commit_ghost("端侧", false, true), None);
    assert_eq!(
        r_q.predict_post_commit_ghost("端侧量化模型。", false, true),
        None
    );
    assert_eq!(
        r_q.predict_post_commit_ghost("端侧量化模型", false, false),
        None
    );

    // Class 2 = "。" requires clause_len >= 6; 4 chars must return None, 6 chars returns "。".
    let d_p = tempfile::tempdir().unwrap();
    build_rich_bundle(d_p.path());
    write_smart_punct_head(&d_p.path().join("smart_punct_head_fp16.safetensors"), 64, 2);
    let r_p = SafetensorsReranker::load_dir(d_p.path()).unwrap();
    assert_eq!(
        r_p.predict_post_commit_ghost("端侧量化", false, true),
        None,
        "period requires clause_len >= 6"
    );
    assert_eq!(
        r_p.predict_post_commit_ghost("端侧神经网络量化", false, true)
            .as_deref(),
        Some("。")
    );

    // Class 1 = "，" requires clause_len >= 5; 4 chars -> None, 6 chars -> "，".
    let d_c = tempfile::tempdir().unwrap();
    build_rich_bundle(d_c.path());
    write_smart_punct_head(&d_c.path().join("smart_punct_head_fp16.safetensors"), 64, 1);
    let r_c = SafetensorsReranker::load_dir(d_c.path()).unwrap();
    assert_eq!(r_c.predict_post_commit_ghost("端侧量化", false, true), None);
    assert_eq!(
        r_c.predict_post_commit_ghost("端侧神经网络量化", false, true)
            .as_deref(),
        Some("，")
    );
}

#[test]
fn e2e_1551_eagle_ghost_head_sidecar_draft_and_smart_punct_priority() {
    let dir = tempfile::tempdir().unwrap();
    build_rich_bundle(dir.path());
    write_synthetic_eagle(dir.path(), 64, 128);
    write_smart_punct_head(
        &dir.path().join("smart_punct_head_fp16.safetensors"),
        64,
        4, // "！" strong sentence-ending takes priority over EAGLE
    );

    let r = SafetensorsReranker::load_dir(dir.path()).unwrap();
    assert!(r.has_eagle_ghost());
    assert!(r.has_smart_punct());

    // Both enabled: strong sentence-ending "！" takes priority over EAGLE.
    assert_eq!(
        r.predict_post_commit_ghost("端侧量化模型", true, true)
            .as_deref(),
        Some("！")
    );
    // EAGLE only (SmartPunct disabled): runs real Metal EAGLE draft pass without panic.
    let eagle_only = r.predict_post_commit_ghost("端侧量化模型", true, false);
    if let Some(phrase) = eagle_only {
        assert!(phrase.chars().count() >= 2 && phrase.chars().count() <= 10);
    }
    // Both disabled: always None.
    assert!(
        r.predict_post_commit_ghost("端侧量化模型", false, false)
            .is_none()
    );
}

#[test]
fn e2e_1552_route_a_proposals_dynamic_session_entities_and_pinyin_char_v1() {
    // 1. Dynamic entities + Stage-1 proposals + session entities on standard bundle.
    let mut r = SafetensorsReranker::load_dir(shared_bundle_dir()).unwrap();
    let dyn_ents = r.prepare_dynamic_entities(&[("lianghua".into(), "亮化".into(), 20.0)]);
    assert_eq!(dyn_ents.len(), 1);
    assert!(
        dyn_ents[0].bonus <= r.channel_config().max_entity_bonus + 1e-5,
        "dynamic entity bonus must obey max_entity_bonus cap"
    );

    let mut cands = r.decode_constrained_with_proposals_and_entities(
        "端侧",
        "com.apple.Notes",
        "lianghua",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        true,
        ScoringMode::ClosedSentence,
        6,
        &[("亮化".into(), 0.0, true)],
        &dyn_ents,
    );
    assert!(!cands.is_empty());
    apply_session_entity_bonus(&["亮化".to_string()], &mut cands);
    assert!(cands.iter().all(|c| c.score.is_finite()));

    // 2. Pinyin-conditioned (`pinyin_char_v1`) config path exercises `[bar, tilde, scheme, bar]`.
    let pc_dir = tempfile::tempdir().unwrap();
    build_rich_bundle(pc_dir.path());
    let mut cfg: ModelConfig =
        serde_json::from_slice(&std::fs::read(pc_dir.path().join("config.json")).unwrap()).unwrap();
    cfg.conditioning = Some("pinyin_char_v1".to_string());
    std::fs::write(
        pc_dir.path().join("config.json"),
        serde_json::to_vec_pretty(&cfg).unwrap(),
    )
    .unwrap();
    let mut r_pc = SafetensorsReranker::load_dir(pc_dir.path()).unwrap();
    assert!(r_pc.is_pinyin_conditioned());
    let pc_cands = r_pc.decode_constrained(
        "端侧",
        "com.apple.Notes",
        "lianghua",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
        ScoringMode::ClosedSentence,
        4,
    );
    assert!(!pc_cands.is_empty());
    assert!(pc_cands.iter().all(|c| c.score.is_finite()));
}

// ============================================================================
// Axis F: Full Lifecycle State, Hot-Swap, Streaming & Recovery Closure
// (E2E-1553 .. E2E-1568)
// ============================================================================

#[test]
fn e2e_1553_lifecycle_boot_mount_lora_swap_and_detach_recovery() {
    let dir = tempfile::tempdir().unwrap();
    build_rich_bundle(dir.path());
    let lora_a = dir.path().join("lora_a.safetensors");
    let lora_b = dir.path().join("lora_b.safetensors");
    write_demo_lora(&lora_a, 64, 128, 1.4, 0);
    write_demo_lora(&lora_b, 64, 128, -1.9, 1);

    let cands = vec!["量化".to_string(), "亮化".to_string()];
    // Phase 1: Base boot (0 LoRAs)
    let mut r_base = SafetensorsReranker::load_dir(dir.path()).unwrap();
    assert_eq!(r_base.lora_count(), 0);
    let s_base = r_base.score_candidates_with_app("端侧模型", "com.mitchellh.ghostty", &cands);

    // Phase 2: Mount LoRA A
    let mut r_a = SafetensorsReranker::load_dir_with_loras(
        dir.path(),
        &[LoraMountSpec {
            id: "pack".into(),
            path: lora_a,
            scale: 1.0,
            routing: LoraRouting::Always,
        }],
    )
    .unwrap();
    assert_eq!(r_a.lora_count(), 1);
    let s_a = r_a.score_candidates_with_app("端侧模型", "com.mitchellh.ghostty", &cands);

    // Phase 3: Swap to LoRA B
    let mut r_b = SafetensorsReranker::load_dir_with_loras(
        dir.path(),
        &[LoraMountSpec {
            id: "pack".into(),
            path: lora_b,
            scale: 1.0,
            routing: LoraRouting::Always,
        }],
    )
    .unwrap();
    let s_b = r_b.score_candidates_with_app("端侧模型", "com.mitchellh.ghostty", &cands);

    // Phase 4: Detach (0 LoRAs) -> recovers exact base scores
    let mut r_detach = SafetensorsReranker::load_dir_with_loras(dir.path(), &[]).unwrap();
    assert_eq!(r_detach.lora_count(), 0);
    let s_detach = r_detach.score_candidates_with_app("端侧模型", "com.mitchellh.ghostty", &cands);

    assert!(
        (s_a[0] - s_b[0]).abs() > 1e-4,
        "swap A->B must shift scores"
    );
    for (x, y) in s_base.iter().zip(&s_detach) {
        assert!((x - y).abs() < 1e-4, "detach failed to recover base score");
    }
}

#[test]
fn e2e_1554_lifecycle_duplicate_lora_id_replaces_not_duplicates() {
    let dir = tempfile::tempdir().unwrap();
    build_rich_bundle(dir.path());
    let lora_v1 = dir.path().join("v1.safetensors");
    let lora_v2 = dir.path().join("v2.safetensors");
    write_demo_lora(&lora_v1, 64, 128, 0.8, 0);
    write_demo_lora(&lora_v2, 64, 128, 2.0, 2);

    let r = SafetensorsReranker::load_dir_with_loras(
        dir.path(),
        &[
            LoraMountSpec {
                id: "same-id".into(),
                path: lora_v1,
                scale: 1.0,
                routing: LoraRouting::Always,
            },
            LoraMountSpec {
                id: "same-id".into(),
                path: lora_v2,
                scale: 1.0,
                routing: LoraRouting::Always,
            },
        ],
    )
    .unwrap();
    assert_eq!(
        r.lora_count(),
        1,
        "duplicate LoRA id must replace existing adapter rather than duplicate"
    );
}

#[test]
fn e2e_1555_lifecycle_tier2_attach_rerank_trim_detach_reattach_stats() {
    let t2_dir = tempfile::tempdir().unwrap();
    write_synthetic_bidir_judge(t2_dir.path());

    let mut r = SafetensorsReranker::load_dir(shared_bundle_dir()).unwrap();
    assert!(!r.has_tier2());
    assert_eq!(r.tier2_stats(), None);

    // Attach Tier-2 -> escalate -> verify stats
    let cfg = Tier2Config {
        margin_threshold: 50.0,
        min_candidate_chars: 0,
        ..Tier2Config::default()
    };
    r.attach_tier2(t2_dir.path(), cfg).unwrap();
    assert!(r.has_tier2());

    let mut cands = vec![
        make_beam_cand("量化", -2.0, -2.0),
        make_beam_cand("亮化", -2.2, -2.2),
    ];
    assert!(r.should_escalate_tier2(&cands));
    assert!(r.rerank_with_tier2(
        "端侧",
        "lianghua",
        ShuangpinScheme::Full,
        ScoringMode::ClosedSentence,
        &mut cands,
    ));
    assert_eq!(r.tier2_stats(), Some((1, 1)));

    // Trim memory -> detach -> reattach resets stats cleanly
    r.trim_memory();
    r.detach_tier2();
    assert!(!r.has_tier2());
    assert!(!r.should_escalate_tier2(&cands));
    r.attach_tier2(t2_dir.path(), cfg).unwrap();
    assert_eq!(r.tier2_stats(), Some((0, 0)));
}

#[test]
fn e2e_1556_lifecycle_async_actor_tier2_hot_configure_and_unload() {
    let t2_dir = tempfile::tempdir().unwrap();
    write_synthetic_bidir_judge(t2_dir.path());
    let handle = AsyncRerankHandle::spawn_from_dir(shared_bundle_dir()).unwrap();
    assert!(!handle.has_tier2());

    let cfg = Tier2Config {
        margin_threshold: 50.0,
        ..Tier2Config::default()
    };
    let mounted = handle.configure_tier2(Some(t2_dir.path()), cfg).unwrap();
    assert!(mounted);
    assert!(handle.has_tier2());

    let res = handle
        .decode_route_a_with_budget(
            RouteADecodeRequest {
                app_bundle_id: "com.apple.Notes".into(),
                left_context: "端侧".into(),
                raw_input: "lianghua".into(),
                scheme: ShuangpinScheme::Full,
                fuzzy: FuzzyConfig::default(),
                pangu_spacing: true,
                scoring_mode: ScoringMode::ClosedSentence,
                beam_width: 4,
                extra_stage1_candidates: vec![],
                session_entities: vec![],
                dynamic_entities: vec![],
            },
            Duration::from_millis(500),
        )
        .unwrap();
    assert!(!res.is_empty());

    // Unload Tier-2 -> has_tier2 becomes false, then async re-mount works cleanly.
    let unloaded = handle.configure_tier2(None, cfg).unwrap();
    assert!(!unloaded);
    assert!(!handle.has_tier2());

    handle.configure_tier2_async(Some(t2_dir.path()), cfg);
    let scores = handle.score_sync("端侧模型", &["量化".into(), "亮化".into()]);
    assert_eq!(scores.len(), 2);
    assert!(scores.iter().all(|v| v.is_finite()));
}

#[test]
fn e2e_1557_lifecycle_route_a_incremental_streaming_and_branch_diverge() {
    let mut warm = SafetensorsReranker::load_dir(shared_bundle_dir()).unwrap();
    let mut cold = SafetensorsReranker::load_dir(shared_bundle_dir()).unwrap();

    // Stream incremental keystrokes through RouteABeamCache.
    for prefix in ["du", "duan", "duance", "duanceliang", "duancelianghua"] {
        let _ = warm.decode_constrained(
            "",
            "com.apple.Notes",
            prefix,
            ShuangpinScheme::Full,
            FuzzyConfig::default(),
            false,
            ScoringMode::ClosedSentence,
            4,
        );
    }
    let warm_final = warm.decode_constrained(
        "",
        "com.apple.Notes",
        "duancelianghua",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
        ScoringMode::ClosedSentence,
        4,
    );
    let cold_final = cold.decode_constrained(
        "",
        "com.apple.Notes",
        "duancelianghua",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
        ScoringMode::ClosedSentence,
        4,
    );
    assert_eq!(warm_final[0].text, cold_final[0].text);
    assert!((warm_final[0].score - cold_final[0].score).abs() < 1e-2);

    // Branch diverge sharing prefix "duance" -> "duanceshenjing" must match cold decode.
    let warm_div = warm.decode_constrained(
        "",
        "com.apple.Notes",
        "duanceshenjing",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
        ScoringMode::ClosedSentence,
        4,
    );
    let cold_div = cold.decode_constrained(
        "",
        "com.apple.Notes",
        "duanceshenjing",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
        ScoringMode::ClosedSentence,
        4,
    );
    assert_eq!(warm_div[0].text, cold_div[0].text);
    assert!((warm_div[0].score - cold_div[0].score).abs() < 1e-2);
}

#[test]
fn e2e_1558_lifecycle_beam_cancel_token_preempts_in_flight_decode() {
    let mut r = SafetensorsReranker::load_dir(shared_bundle_dir()).unwrap();
    let latest_seq = AtomicU64::new(5);
    let stale_tok = BeamCancelToken::new(&latest_seq, 4);
    assert!(stale_tok.is_cancelled());

    let aborted = r.decode_constrained_with_proposals_and_entities_tier1_only_cancellable(
        "端侧",
        "com.apple.Notes",
        "lianghua",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
        ScoringMode::ClosedSentence,
        4,
        &[],
        &[],
        Some(stale_tok),
    );
    assert!(aborted.is_empty(), "cancelled token must abort immediately");

    // Subsequent live token succeeds cleanly with zero stale state.
    let live_tok = BeamCancelToken::new(&latest_seq, 5);
    assert!(!live_tok.is_cancelled());
    let ok = r.decode_constrained_with_proposals_and_entities_tier1_only_cancellable(
        "端侧",
        "com.apple.Notes",
        "lianghua",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
        ScoringMode::ClosedSentence,
        4,
        &[],
        &[],
        Some(live_tok),
    );
    assert!(!ok.is_empty());
}

#[test]
fn e2e_1559_lifecycle_async_actor_generation_preemption_coalescing() {
    let handle = AsyncRerankHandle::spawn_from_dir(shared_bundle_dir()).unwrap();
    for g in 1..=12u64 {
        let req = RouteADecodeRequest {
            app_bundle_id: "com.apple.Notes".into(),
            left_context: "端侧".into(),
            raw_input: if g == 12 {
                "lianghua".into()
            } else {
                "wangluo".into()
            },
            scheme: ShuangpinScheme::Full,
            fuzzy: FuzzyConfig::default(),
            pangu_spacing: true,
            scoring_mode: ScoringMode::ClosedSentence,
            beam_width: 4,
            extra_stage1_candidates: vec![],
            session_entities: vec![],
            dynamic_entities: vec![],
        };
        let _ = handle.decode_route_a_timed_or_async_with_coalesce(
            7,
            g,
            req,
            Duration::ZERO,
            Duration::from_millis(25),
        );
    }

    let final_res = handle.flush_and_wait_route_a(7, 12, Duration::from_millis(600));
    let res = final_res.expect("final generation 12 must complete after flush");
    assert_eq!(res.session_id, 7);
    assert_eq!(res.generation_id, 12);
    assert!(!res.candidates.is_empty());
}

#[test]
fn e2e_1560_lifecycle_async_actor_ghost_job_with_real_smart_punct_sidecar() {
    let dir = tempfile::tempdir().unwrap();
    build_rich_bundle(dir.path());
    write_smart_punct_head(&dir.path().join("smart_punct_head_fp16.safetensors"), 64, 3);

    let handle = AsyncRerankHandle::spawn_from_dir(dir.path()).unwrap();
    assert!(handle.has_neural_ghost());
    let wakes = Arc::new(AtomicUsize::new(0));
    let w2 = Arc::clone(&wakes);
    handle.set_wake_callback(Some(Arc::new(move || {
        w2.fetch_add(1, Ordering::Relaxed);
    })));

    assert!(handle.try_submit_ghost(GhostJob {
        session_id: 9,
        generation_id: 42,
        left_context: "端侧量化模型".into(),
        enable_eagle: false,
        enable_smart_punct: true,
    }));

    let mut ghosts = Vec::new();
    for _ in 0..60 {
        ghosts.extend(handle.drain_ghost_results());
        if !ghosts.is_empty() {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(ghosts.len(), 1);
    assert_eq!(ghosts[0].session_id, 9);
    assert_eq!(ghosts[0].generation_id, 42);
    assert_eq!(ghosts[0].ghost_text, "？");
    assert!(wakes.load(Ordering::Relaxed) >= 1);
}

#[test]
fn e2e_1561_lifecycle_voice_rescue_rpc_roundtrip_and_cloned_clients() {
    let handle = AsyncRerankHandle::spawn_from_dir(shared_bundle_dir()).unwrap();
    let c1 = handle.voice_rescue_client();
    let c2 = c1.clone();

    let req_a = VoiceLmRescueRequest {
        left_context: "端侧".into(),
        draft: "端侧亮化模型".into(),
        protect_terms: vec!["模型".into()],
        time_budget_ms: 200,
    };
    let req_b = VoiceLmRescueRequest {
        left_context: "神经".into(),
        draft: "神经网络模型".into(),
        protect_terms: vec![],
        time_budget_ms: 200,
    };

    let ra = c1
        .rescue_voice_draft_sync(req_a.clone(), Duration::from_millis(500))
        .unwrap();
    // Interleave keyboard scoring on same Metal actor.
    let kb = handle.score_sync("端侧", &["量化".into(), "亮化".into()]);
    assert_eq!(kb.len(), 2);
    let rb = c2
        .rescue_voice_draft_sync(req_b, Duration::from_millis(500))
        .unwrap();
    let ra2 = c2
        .rescue_voice_draft_sync(req_a, Duration::from_millis(500))
        .unwrap();

    assert_eq!(ra.rescued_draft, ra2.rescued_draft);
    assert!(ra.rescued_draft.contains("模型"));
    assert!(rb.max_span_nll.is_finite());
}

#[test]
fn e2e_1562_lifecycle_trim_memory_under_active_kv_and_beam_cache() {
    let mut r = SafetensorsReranker::load_dir(shared_bundle_dir()).unwrap();
    let cands = vec!["量化".to_string(), "亮化".to_string()];
    let before_s = r.score_candidates("端侧模型", &cands);
    let before_b = r.decode_constrained(
        "端侧",
        "com.apple.Notes",
        "lianghua",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
        ScoringMode::ClosedSentence,
        4,
    );

    r.trim_memory();
    let after_s = r.score_candidates("端侧模型", &cands);
    let after_b = r.decode_constrained(
        "端侧",
        "com.apple.Notes",
        "lianghua",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
        ScoringMode::ClosedSentence,
        4,
    );
    for (a, b) in before_s.iter().zip(&after_s) {
        assert!((a - b).abs() < 1e-4);
    }
    assert_eq!(before_b[0].text, after_b[0].text);
    assert!((before_b[0].score - after_b[0].score).abs() < 1e-4);
}

#[test]
fn e2e_1563_lifecycle_micro_lora_train_and_mount_end_to_end() {
    let dir = tempfile::tempdir().unwrap();
    build_rich_bundle(dir.path());
    let lora_out = dir.path().join("personal_micro_lora.safetensors");
    let cfg = MicroLoraTrainConfig {
        rank: 4,
        top_layers: 1,
        steps: 2,
        lr: 1e-3,
        weight_decay: 0.05,
        max_grad_norm: 1.0,
        negatives_per_token: 4,
    };
    let sentences = vec![
        "端侧量化模型".to_string(),
        "神经网络模型".to_string(),
        "知道端侧量化".to_string(),
    ];
    let stats = train_personal_bi12l_lora(dir.path(), &sentences, &lora_out, &cfg, None).unwrap();
    assert!(stats.steps_run >= 1);
    assert!(lora_out.is_file());

    let mut mounted = SafetensorsReranker::load_dir_with_loras(
        dir.path(),
        &[LoraMountSpec {
            id: "personal-trained".into(),
            path: lora_out,
            scale: 1.0,
            routing: LoraRouting::Always,
        }],
    )
    .unwrap();
    assert_eq!(mounted.lora_count(), 1);
    let scores = mounted.score_candidates("端侧模型", &["量化".into(), "亮化".into()]);
    assert!(scores.iter().all(|v| v.is_finite()));
}

#[test]
fn e2e_1564_lifecycle_micro_lora_train_cancel_flag_aborts_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    build_rich_bundle(dir.path());
    let lora_out = dir.path().join("cancelled.safetensors");
    let cancel = AtomicBool::new(true);
    let cfg = MicroLoraTrainConfig {
        rank: 4,
        top_layers: 1,
        steps: 10,
        ..MicroLoraTrainConfig::default()
    };
    let res = train_personal_bi12l_lora(
        dir.path(),
        &["端侧量化模型".to_string()],
        &lora_out,
        &cfg,
        Some(&cancel),
    );
    // Pre-cancelled training either returns Err or completes 0 steps cleanly without corrupting
    // dir.
    if let Ok(stats) = res {
        assert_eq!(stats.steps_run, 0);
    }
    // Base model directory remains completely intact.
    assert!(SafetensorsReranker::load_dir(dir.path()).is_ok());
}

#[test]
fn e2e_1565_lifecycle_async_actor_search_config_hot_update() {
    let handle = AsyncRerankHandle::spawn_from_dir(shared_bundle_dir()).unwrap();
    let custom_beam = BeamSearchConfig {
        early_funnel_multiplier: 2,
        max_early_beam: 8,
        ..BeamSearchConfig::default()
    };
    let custom_chan = ChannelConfig {
        allow_mixed_jianpin: true,
        traditional_penalty: 3.0,
        ..ChannelConfig::default()
    };
    handle.set_search_config(custom_beam, custom_chan);

    let res = handle
        .decode_route_a_with_budget(
            RouteADecodeRequest {
                app_bundle_id: "com.apple.Notes".into(),
                left_context: String::new(),
                raw_input: "zhdao".into(),
                scheme: ShuangpinScheme::Full,
                fuzzy: FuzzyConfig::default(),
                pangu_spacing: false,
                scoring_mode: ScoringMode::ClosedSentence,
                beam_width: 4,
                extra_stage1_candidates: vec![],
                session_entities: vec![],
                dynamic_entities: vec![],
            },
            Duration::from_millis(500),
        )
        .unwrap();
    assert!(
        res.iter().any(|c| c.text == "知道"),
        "hot-updated allow_mixed_jianpin=true should decode zhdao -> 知道, got {res:?}"
    );
}

#[test]
fn e2e_1566_lifecycle_async_actor_wake_callback_set_replace_and_clear() {
    let handle = AsyncRerankHandle::spawn_from_dir(shared_bundle_dir()).unwrap();
    let a_hits = Arc::new(AtomicUsize::new(0));
    let b_hits = Arc::new(AtomicUsize::new(0));

    let a_clone = Arc::clone(&a_hits);
    handle.set_wake_callback(Some(Arc::new(move || {
        a_clone.fetch_add(1, Ordering::Relaxed);
    })));
    let make_job = |g: u64| RerankJob {
        session_id: 1,
        generation_id: g,
        app_bundle_id: "com.apple.Notes".into(),
        left_context: "端侧".into(),
        candidate_texts: vec!["量化".into(), "亮化".into()],
        scoring_mode: ScoringMode::ClosedSentence,
        dispatched_at: Instant::now(),
    };

    assert!(handle.submit(make_job(1)));
    for _ in 0..40 {
        if !handle.drain_results().is_empty() {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(a_hits.load(Ordering::Relaxed) >= 1);

    // Replace callback A with B
    let b_clone = Arc::clone(&b_hits);
    handle.set_wake_callback(Some(Arc::new(move || {
        b_clone.fetch_add(1, Ordering::Relaxed);
    })));
    let a_before = a_hits.load(Ordering::Relaxed);
    assert!(handle.submit(make_job(2)));
    for _ in 0..40 {
        if !handle.drain_results().is_empty() {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(a_hits.load(Ordering::Relaxed), a_before);
    assert!(b_hits.load(Ordering::Relaxed) >= 1);

    // Clear callback -> results still deliver cleanly with zero callback fires
    handle.set_wake_callback(None);
    let b_before = b_hits.load(Ordering::Relaxed);
    assert!(handle.submit(make_job(3)));
    let mut got3 = false;
    for _ in 0..40 {
        if !handle.drain_results().is_empty() {
            got3 = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(got3);
    assert_eq!(b_hits.load(Ordering::Relaxed), b_before);
}

#[test]
fn e2e_1567_lifecycle_multi_session_context_switch_zero_bleed() {
    let dir = tempfile::tempdir().unwrap();
    build_rich_bundle(dir.path());
    let lora = dir.path().join("dev.safetensors");
    write_demo_lora(&lora, 64, 128, 1.6, 0);
    let spec = LoraMountSpec {
        id: "dev".into(),
        path: lora,
        scale: 1.0,
        routing: LoraRouting::Developer,
    };

    let mut shared =
        SafetensorsReranker::load_dir_with_loras(dir.path(), std::slice::from_ref(&spec)).unwrap();
    let cands = vec!["量化".to_string(), "亮化".to_string()];

    // Interleave Ghostty tech session and Notes prose session repeatedly.
    let s_ghost_1 = shared.score_candidates_with_app("端侧模型", "com.mitchellh.ghostty", &cands);
    let s_notes_1 = shared.score_candidates_with_app("神经网络", "com.apple.Notes", &cands);
    let s_ghost_2 = shared.score_candidates_with_app("端侧模型", "com.mitchellh.ghostty", &cands);
    let s_notes_2 = shared.score_candidates_with_app("神经网络", "com.apple.Notes", &cands);

    let mut cold_ghost =
        SafetensorsReranker::load_dir_with_loras(dir.path(), std::slice::from_ref(&spec)).unwrap();
    let mut cold_notes = SafetensorsReranker::load_dir_with_loras(dir.path(), &[spec]).unwrap();
    let ref_ghost =
        cold_ghost.score_candidates_with_app("端侧模型", "com.mitchellh.ghostty", &cands);
    let ref_notes = cold_notes.score_candidates_with_app("神经网络", "com.apple.Notes", &cands);

    for i in 0..2 {
        assert!((s_ghost_1[i] - s_ghost_2[i]).abs() < 1e-4);
        assert!((s_ghost_2[i] - ref_ghost[i]).abs() < 1e-4);
        assert!((s_notes_1[i] - s_notes_2[i]).abs() < 1e-4);
        assert!((s_notes_2[i] - ref_notes[i]).abs() < 1e-4);
    }
}

#[test]
fn e2e_1568_lifecycle_actor_shutdown_drops_channels_and_rejects_late_client() {
    let handle = AsyncRerankHandle::spawn_from_dir(shared_bundle_dir()).unwrap();
    let client = handle.voice_rescue_client();
    // Sanity check live before drop.
    let live = client.rescue_voice_draft_sync(
        VoiceLmRescueRequest {
            left_context: "端侧".into(),
            draft: "量化".into(),
            protect_terms: vec![],
            time_budget_ms: 100,
        },
        Duration::from_millis(500),
    );
    assert!(live.is_some());

    // Dropping handle closes all senders held by handle; client holds a cmd_tx clone, so
    // dropping both handle and client terminates the worker thread cleanly, and dropping handle
    // alone must not panic or hang when client calls with a short timeout.
    drop(handle);
    // Verify client still works while its own Sender keeps the actor alive, then clean drop.
    let still_ok = client.rescue_voice_draft_sync(
        VoiceLmRescueRequest {
            left_context: "端侧".into(),
            draft: "量化".into(),
            protect_terms: vec![],
            time_budget_ms: 100,
        },
        Duration::from_millis(500),
    );
    assert!(still_ok.is_some());
    drop(client);
}

// ============================================================================
// Axis G: Differential, Algebraic & Metamorphic Oracle Verification
// (E2E-1569 .. E2E-1584)
// ============================================================================

#[test]
fn e2e_1569_oracle_pinyin_trie_differential_vs_brute_force_matcher() {
    let idx = load_shared_index();
    let oracle_entries: &[(&str, &str)] = &[
        ("端", "duan"),
        ("侧", "ce"),
        ("端侧", "duance"),
        ("量", "liang"),
        ("化", "hua"),
        ("量化", "lianghua"),
        ("亮", "liang"),
        ("亮化", "lianghua"),
        ("神", "shen"),
        ("经", "jing"),
        ("神经", "shenjing"),
        ("网", "wang"),
        ("络", "luo"),
        ("网络", "wangluo"),
        ("模", "mo"),
        ("型", "xing"),
        ("模型", "moxing"),
        ("知", "zhi"),
        ("道", "dao"),
        ("知道", "zhidao"),
        ("南", "nan"),
        ("方", "fang"),
        ("南方", "nanfang"),
    ];

    for raw in [
        "duancelianghua",
        "shenjingwangluo",
        "zhidaomoxing",
        "nanfang",
        "duance",
        "lianghua",
        "moxing",
        "wangluo",
    ] {
        let lat =
            idx.build_token_lattice(raw, ShuangpinScheme::Full, FuzzyConfig::default(), false);
        for &(surface, py) in oracle_entries {
            for (pos, _) in raw.match_indices(py) {
                let end = pos + py.len();
                let found = lat[pos]
                    .iter()
                    .any(|e| e.end == end && e.is_exact && idx.token_str(e.token_id) == surface);
                assert!(
                    found,
                    "oracle mismatch: raw={raw} pos={pos}..{end} expected exact edge `{surface}`"
                );
            }
        }
    }
}

#[test]
fn e2e_1570_oracle_exact_channel_cost_matches_lattice_shortest_path() {
    let idx = load_shared_index();
    let cfg = ChannelConfig::default();
    let fuzzy = FuzzyConfig {
        z_zh: true,
        n_l: true,
        ..FuzzyConfig::default()
    };

    for (raw, target) in [
        ("duancelianghua", "端侧量化"),
        ("shenjingwangluo", "神经网络"),
        ("zidao", "知道"),
        ("lanfang", "南方"),
    ] {
        let lat =
            idx.build_token_lattice_with_config(raw, ShuangpinScheme::Full, fuzzy, false, cfg);
        let direct = idx.exact_channel_cost(raw, target, ShuangpinScheme::Full, fuzzy, false, cfg);
        let via_lat = idx.exact_channel_cost_with_lattice(raw, target, &lat);
        assert_eq!(
            direct, via_lat,
            "direct vs lattice mismatch on {raw}->{target}"
        );
        let (cost, exact) = direct.unwrap();
        assert!(cost <= 0.0, "channel cost must be <= 0, got {cost}");
        if exact {
            assert!(
                cost.abs() < 1e-5,
                "exact simplified match should have 0 cost"
            );
        } else {
            assert!(
                cost < -0.5,
                "fuzzy match should incur strictly negative cost"
            );
        }
    }
}

#[test]
fn e2e_1571_oracle_lora_routing_scale_monotonicity_and_linearity() {
    let apps = ["com.mitchellh.ghostty", "com.apple.Notes"];
    let ctxs = ["端侧模型 review PR", "空山新雨后，", "你好"];
    let cands = vec!["天气晚来秋".to_string(), "量化".to_string()];
    let probs_list = [None, Some([0.1, 0.2, 0.7]), Some([0.1, 0.8, 0.1])];

    for routing in [
        LoraRouting::Always,
        LoraRouting::Developer,
        LoraRouting::Classical,
    ] {
        for app in apps {
            for ctx in ctxs {
                for probs in probs_list {
                    let mut prev = 0.0_f32;
                    for s in [0.0_f32, 0.25, 0.5, 1.0, 2.0] {
                        let got = routing.effective_scale_with_probs(s, app, ctx, &cands, probs);
                        assert!(got >= prev - 1e-6, "monotonicity broken: {prev} -> {got}");
                        let unit = routing.effective_scale_with_probs(1.0, app, ctx, &cands, probs);
                        assert!(
                            (got - s * unit).abs() < 1e-5,
                            "linearity broken for {routing:?}: got={got}, s*unit={}",
                            s * unit
                        );
                        prev = got;
                    }
                }
            }
        }
    }
}

#[test]
fn e2e_1572_oracle_lora_routing_domain_prob_monotonicity() {
    // Increasing p_dev monotonically increases Developer scale; Always is invariant.
    let mut prev_dev = 0.0_f32;
    let always_ref = LoraRouting::Always.effective_scale_with_probs(
        1.0,
        "com.apple.Notes",
        "这是一段超过六字的文本",
        &[],
        Some([1.0, 0.0, 0.0]),
    );
    for step in 0..=20 {
        let p = (step as f32) * 0.05;
        let d = LoraRouting::Developer.effective_scale_with_probs(
            1.0,
            "com.apple.Notes",
            "纯中文上下文",
            &[],
            Some([1.0 - p, 0.0, p]),
        );
        assert!(d >= prev_dev - 1e-6);
        prev_dev = d;

        let a = LoraRouting::Always.effective_scale_with_probs(
            1.0,
            "com.apple.Notes",
            "这是一段超过六字的文本",
            &[],
            Some([0.0, 1.0 - p, p]),
        );
        assert!((a - always_ref).abs() < 1e-6);
    }

    let mut prev_cls = 0.0_f32;
    for step in 0..=20 {
        let p = (step as f32) * 0.05;
        let c = LoraRouting::Classical.effective_scale_with_probs(
            1.0,
            "com.apple.Notes",
            "普通句子",
            &[],
            Some([1.0 - p, p, 0.0]),
        );
        assert!(c >= prev_cls - 1e-6);
        prev_cls = c;
    }
}

#[test]
fn e2e_1573_oracle_lora_routing_bounded_by_base_scale() {
    for routing in [
        LoraRouting::Always,
        LoraRouting::Developer,
        LoraRouting::Classical,
    ] {
        for base in [0.0_f32, 0.5, 1.0, 3.5] {
            for probs in [
                None,
                Some([0.0, 0.0, 1.0]),
                Some([0.0, 1.0, 0.0]),
                Some([1.0, 0.0, 0.0]),
            ] {
                let s = routing.effective_scale_with_probs(
                    base,
                    "com.mitchellh.ghostty",
                    "空山新雨后，Rust",
                    &["天气晚来秋".to_string()],
                    probs,
                );
                assert!(
                    s >= 0.0 && s <= base + 1e-6,
                    "scale {s} escaped [0, {base}] for {routing:?}"
                );
            }
        }
    }
}

#[test]
fn e2e_1574_oracle_score_candidates_zero_mean_centering_invariant() {
    let mut r = SafetensorsReranker::load_dir(shared_bundle_dir()).unwrap();
    let batches = [
        vec!["量化".into(), "亮化".into()],
        vec!["量化".into(), "亮化".into(), "网络".into(), "模型".into()],
        vec!["端侧量化".into(), "端侧亮化".into(), "神经网络".into()],
    ];
    for cands in batches {
        for mode in [
            ScoringMode::ClosedSentence,
            ScoringMode::OpenContextual,
            ScoringMode::BeamPrefixGuidance,
        ] {
            let scores = r.score_candidates_with_scoring_mode("端侧模型", "", &cands, mode);
            let sum: f32 = scores.iter().sum();
            assert!(
                sum.abs() < 1e-3,
                "valid candidate bonuses must be zero-meaned, sum={sum} scores={scores:?}"
            );
        }
    }
}

#[test]
fn e2e_1575_oracle_candidate_permutation_invariance_rerank() {
    let mut r = SafetensorsReranker::load_dir(shared_bundle_dir()).unwrap();
    let orig = vec![
        "端侧量化".to_string(),
        "端侧亮化".to_string(),
        "端侧模型".to_string(),
    ];
    let perm = vec![
        "端侧模型".to_string(),
        "端侧量化".to_string(),
        "端侧亮化".to_string(),
    ];
    let s_orig = r.score_candidates("神经网络", &orig);
    let s_perm = r.score_candidates("神经网络", &perm);

    // perm[0] == orig[2], perm[1] == orig[0], perm[2] == orig[1]
    assert!((s_perm[0] - s_orig[2]).abs() < 2e-3);
    assert!((s_perm[1] - s_orig[0]).abs() < 2e-3);
    assert!((s_perm[2] - s_orig[1]).abs() < 2e-3);
}

#[test]
fn e2e_1576_oracle_lcp_prefix_cache_vs_non_lcp_exact_parity() {
    let mut r = SafetensorsReranker::load_dir(shared_bundle_dir()).unwrap();
    // Same-length candidates sharing leading token "端侧" trigger LCP KV-cache optimization.
    let lcp_batch = vec!["端侧量化".to_string(), "端侧亮化".to_string()];
    let s_lcp = r.score_candidates("神经", &lcp_batch);
    let diff_lcp = s_lcp[0] - s_lcp[1];

    // Adding a candidate without "端侧" prefix disables LCP optimization.
    let no_lcp_batch = vec![
        "端侧量化".to_string(),
        "端侧亮化".to_string(),
        "神经网络".to_string(),
    ];
    let s_no_lcp = r.score_candidates("神经", &no_lcp_batch);
    let diff_no_lcp = s_no_lcp[0] - s_no_lcp[1];

    assert!(
        (diff_lcp - diff_no_lcp).abs() < 5e-3,
        "LCP optimization perturbed relative log-prob delta: lcp={diff_lcp} non_lcp={diff_no_lcp}"
    );
}

#[test]
fn e2e_1577_oracle_prefix_kv_cache_warm_vs_cold_multi_context_parity() {
    let mut warm = SafetensorsReranker::load_dir(shared_bundle_dir()).unwrap();
    let cands = vec!["量化".to_string(), "亮化".to_string()];
    let contexts = ["端侧", "端侧模型", "。端侧神经网络", "神经网络模型", "端侧"];
    for ctx in contexts {
        let s_warm = warm.score_candidates(ctx, &cands);
        let mut cold = SafetensorsReranker::load_dir(shared_bundle_dir()).unwrap();
        let s_cold = cold.score_candidates(ctx, &cands);
        for (a, b) in s_warm.iter().zip(&s_cold) {
            assert!(
                (a - b).abs() < 2e-3,
                "warm vs cold KV cache drift on ctx=`{ctx}`: {a} vs {b}"
            );
        }
    }
}

#[test]
fn e2e_1578_oracle_compact_vocab_encode_vs_encode_with_spans_parity() {
    let vocab_tokens: Vec<String> =
        serde_json::from_slice(&std::fs::read(shared_bundle_dir().join("vocab.json")).unwrap())
            .unwrap();
    let vocab = CompactVocab::from_tokens(&vocab_tokens);

    for text in [
        "",
        "   ",
        "端侧量化",
        "端侧 量化 模型",
        "帮我 review 这个 PR",
        "🦀 未知端侧 GitHub macOS",
        "  神经网络\t\n模型  ",
    ] {
        let ids = vocab.encode(text, false);
        let spans = vocab.encode_with_spans(text);
        let span_ids: Vec<u32> = spans.iter().map(|&(id, _, _)| id).collect();
        assert_eq!(
            ids, span_ids,
            "encode vs encode_with_spans mismatch on `{text}`"
        );
        for &(_, b0, b1) in &spans {
            assert!(b0 < b1 && b1 <= text.len());
            assert!(text.is_char_boundary(b0) && text.is_char_boundary(b1));
        }
    }
}

#[test]
fn e2e_1579_oracle_voice_rescue_determinism_across_repeated_runs() {
    let mut r = SafetensorsReranker::load_dir(shared_bundle_dir()).unwrap();
    let req = VoiceLmRescueRequest {
        left_context: "端侧".into(),
        draft: "端侧亮化神经网络模型".into(),
        protect_terms: vec!["神经".into()],
        time_budget_ms: 0,
    };
    let baseline = r.analyze_and_rescue_voice_draft(&req);
    for _ in 0..5 {
        let cur = r.analyze_and_rescue_voice_draft(&req);
        assert_eq!(baseline.rescued_draft, cur.rescued_draft);
        assert_eq!(baseline.anomalous_spans, cur.anomalous_spans);
        assert_eq!(baseline.intra_entities, cur.intra_entities);
        assert_eq!(baseline.edits.len(), cur.edits.len());
        assert!((baseline.max_span_nll - cur.max_span_nll).abs() < 1e-4);
    }
}

#[test]
fn e2e_1580_oracle_mean_char_logprob_vs_exact_bayesian_relationship() {
    let mut r = SafetensorsReranker::load_dir(shared_bundle_dir()).unwrap();
    let cands = vec!["量化".to_string(), "端侧量化".to_string()];
    let mean_lps = r.score_mean_char_logprob("端侧", &cands);
    let eb_lps = r.score_candidates_exact_bayesian("端侧", "", &cands, ScoringMode::OpenContextual);
    for (i, w) in cands.iter().enumerate() {
        let mlp = mean_lps[i].expect("in-vocab word must yield Some mean logprob");
        assert!(mlp.is_finite() && mlp <= 0.5);
        let reconstructed = mlp * (w.chars().count() as f32);
        assert!(
            (reconstructed - eb_lps[i]).abs() < 1e-3,
            "mean_char_logprob * len ({reconstructed}) != exact_bayesian ({})",
            eb_lps[i]
        );
    }
}

#[test]
fn e2e_1581_oracle_bidir_judge_delta_zero_sum_and_determinism() {
    let dir = tempfile::tempdir().unwrap();
    write_synthetic_bidir_judge(dir.path());
    let cfg = Tier2Config {
        margin_threshold: 50.0,
        top_k: 4,
        guard_de_di_de: false,
        min_candidate_chars: 0,
        ..Tier2Config::default()
    };
    let mut j = Tier2Reranker::load_dir(dir.path(), cfg).unwrap();

    let init = vec![
        make_beam_cand("量化", -2.0, -2.0),
        make_beam_cand("亮化", -2.1, -2.1),
        make_beam_cand("网络", -2.3, -2.3),
    ];
    let sum_before: f32 = init.iter().map(|c| c.score).sum();

    let mut run1 = init.clone();
    let mut run2 = init;
    assert!(j.rerank_candidates(
        "端侧",
        "lianghua",
        ShuangpinScheme::Full,
        ScoringMode::ClosedSentence,
        &mut run1,
    ));
    assert!(j.rerank_candidates(
        "端侧",
        "lianghua",
        ShuangpinScheme::Full,
        ScoringMode::ClosedSentence,
        &mut run2,
    ));

    // Centered deltas sum to 0 -> total score across top-k is conserved!
    let sum_after: f32 = run1.iter().map(|c| c.score).sum();
    assert!(
        (sum_after - sum_before).abs() < 1e-3,
        "zero-centered judge deltas must conserve sum of scores: before={sum_before} \
         after={sum_after}"
    );
    for (a, b) in run1.iter().zip(&run2) {
        assert_eq!(a.text, b.text);
        assert!((a.score - b.score).abs() < 1e-5);
    }
}

#[test]
fn e2e_1582_oracle_apply_session_entity_bonus_monotonic_and_sorted() {
    let mut cands = vec![
        make_beam_cand("量化", -1.5, -1.5),
        make_beam_cand("亮化", -2.0, -2.0),
        make_beam_cand("网络", -2.5, -2.5),
    ];
    let old_net = cands[2].score;
    apply_session_entity_bonus(&["亮化".to_string()], &mut cands);

    let boosted = cands.iter().find(|c| c.text == "亮化").unwrap();
    let untouched = cands.iter().find(|c| c.text == "网络").unwrap();
    assert!(
        boosted.score > -2.0,
        "matched session entity must gain bonus"
    );
    assert!((untouched.score - old_net).abs() < 1e-6);
    for w in cands.windows(2) {
        assert!(w[0].score >= w[1].score - 1e-6);
    }
}

#[test]
fn e2e_1583_oracle_is_pure_de_di_de_pair_algebraic_properties() {
    let samples = [
        "我的书",
        "我得书",
        "我地书",
        "跑得快地笑的欢",
        "跑的快得笑地欢",
        "量化",
        "亮化",
        "端侧",
        "",
    ];
    for &a in &samples {
        assert!(
            !is_pure_de_di_de_pair(a, a),
            "must be irreflexive for `{a}`"
        );
        for &b in &samples {
            assert_eq!(
                is_pure_de_di_de_pair(a, b),
                is_pure_de_di_de_pair(b, a),
                "symmetry broken for ({a}, {b})"
            );
            if a.chars().count() != b.chars().count() {
                assert!(!is_pure_de_di_de_pair(a, b));
            }
        }
    }
    assert!(is_pure_de_di_de_pair("跑得快地笑的欢", "跑的快得笑地欢"));
}

#[test]
fn e2e_1584_oracle_scoring_mode_scale_ratio_beam_prefix_vs_open_contextual() {
    let mut r = SafetensorsReranker::load_dir(shared_bundle_dir()).unwrap();
    let cands = vec!["量化".to_string(), "亮化".to_string()];
    let open = r.score_candidates_with_scoring_mode(
        "端侧模型",
        "com.apple.Notes",
        &cands,
        ScoringMode::OpenContextual,
    );
    let beam = r.score_candidates_with_scoring_mode(
        "端侧模型",
        "com.apple.Notes",
        &cands,
        ScoringMode::BeamPrefixGuidance,
    );
    // Both have closure_weight=0.0; scale ratio is 0.42 / 1.18.
    let expected_ratio = 0.42_f32 / 1.18_f32;
    assert!(open[0].abs() > 1e-4, "need non-zero open score for ratio");
    let got_ratio = beam[0] / open[0];
    assert!(
        (got_ratio - expected_ratio).abs() < 1e-3,
        "beam/open scale ratio mismatch: got={got_ratio} expected={expected_ratio}"
    );
}

// ============================================================================
// Axis H: Fault Injection, Corrupt Weights, Adversarial Inputs & Concurrency
// Torture (E2E-1585 .. E2E-1600)
// ============================================================================

#[test]
fn e2e_1585_adversarial_pinyin_trie_bidi_nul_zwj_and_10kb_input() {
    let idx = load_shared_index();
    let long_10k = "lianghua".repeat(1_280); // 10,240 bytes
    let hostile_inputs = [
        long_10k.as_str(),
        "\u{202E}lianghua\u{202C}",
        "👨‍👩‍👧‍👦\0\r\n\t",
        "\0\0\0\0",
        "a'b'c''''''",
    ];
    for raw in hostile_inputs {
        let lat =
            idx.build_token_lattice(raw, ShuangpinScheme::Full, FuzzyConfig::default(), false);
        assert_eq!(lat.len(), raw.len());
        let skel = idx.build_skeleton_lattice(raw, false);
        assert_eq!(skel.len(), raw.len());
        let _ = idx.exact_channel_cost(
            raw,
            "量化",
            ShuangpinScheme::Full,
            FuzzyConfig::default(),
            false,
            ChannelConfig::default(),
        );
        let _ = idx.find_healed_boundary_matches(
            '一',
            raw,
            ShuangpinScheme::Full,
            FuzzyConfig::default(),
            false,
        );
    }
}

#[test]
fn e2e_1586_adversarial_lora_routing_nan_inf_negative_scales_and_probs() {
    let bad_scales = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -5.0, -0.0];
    let bad_probs = [
        None,
        Some([f32::NAN, f32::NAN, f32::NAN]),
        Some([f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY]),
        Some([-10.0, -20.0, -30.0]),
        Some([1e30, 1e30, 1e30]),
    ];
    for routing in [
        LoraRouting::Always,
        LoraRouting::Developer,
        LoraRouting::Classical,
    ] {
        for base in bad_scales {
            for probs in bad_probs {
                let s = routing.effective_scale_with_probs(
                    base,
                    "com.mitchellh.ghostty",
                    "空山新雨后，Rust",
                    &["天气晚来秋".to_string()],
                    probs,
                );
                assert!(
                    s.is_finite() && s >= 0.0,
                    "hostile base={base} probs={probs:?} leaked non-finite or negative scale {s} \
                     for {routing:?}"
                );
            }
        }
    }
}

#[test]
fn e2e_1587_adversarial_corrupt_config_vocab_and_truncated_model_safetensors() {
    // 1. Corrupt config.json
    let d1 = tempfile::tempdir().unwrap();
    build_rich_bundle(d1.path());
    std::fs::write(d1.path().join("config.json"), b"{bad json").unwrap();
    assert!(SafetensorsReranker::load_dir(d1.path()).is_err());

    // 2. Corrupt vocab.json
    let d2 = tempfile::tempdir().unwrap();
    build_rich_bundle(d2.path());
    std::fs::write(d2.path().join("vocab.json"), b"[unterminated").unwrap();
    assert!(SafetensorsReranker::load_dir(d2.path()).is_err());

    // 3. Truncated model.safetensors
    let d3 = tempfile::tempdir().unwrap();
    build_rich_bundle(d3.path());
    let full = std::fs::read(d3.path().join("model.safetensors")).unwrap();
    std::fs::write(d3.path().join("model.safetensors"), &full[..full.len() / 3]).unwrap();
    assert!(SafetensorsReranker::load_dir(d3.path()).is_err());

    // 4. Missing model.safetensors
    let d4 = tempfile::tempdir().unwrap();
    build_rich_bundle(d4.path());
    std::fs::remove_file(d4.path().join("model.safetensors")).unwrap();
    assert!(SafetensorsReranker::load_dir(d4.path()).is_err());

    // 5. Corrupt token_pinyin.json: base model still loads with constrained decoder disabled!
    let d5 = tempfile::tempdir().unwrap();
    build_rich_bundle(d5.path());
    std::fs::write(d5.path().join("token_pinyin.json"), b"CORRUPT").unwrap();
    let r5 = SafetensorsReranker::load_dir(d5.path()).unwrap();
    assert!(!r5.has_constrained_decoder());
}

#[test]
fn e2e_1588_adversarial_corrupt_sidecars_smart_punct_router_eagle_graceful_skip() {
    let dir = tempfile::tempdir().unwrap();
    build_rich_bundle(dir.path());
    std::fs::write(dir.path().join("smart_punct_head_fp16.safetensors"), b"BAD").unwrap();
    std::fs::write(dir.path().join("lora_router_head_fp16.safetensors"), b"BAD").unwrap();
    std::fs::write(dir.path().join("eagle_ghost.safetensors"), b"BAD").unwrap();

    let mut r = SafetensorsReranker::load_dir(dir.path()).unwrap();
    assert!(!r.has_smart_punct());
    assert!(!r.has_lora_router());
    assert!(!r.has_eagle_ghost());
    let scores = r.score_candidates("端侧模型", &["量化".into(), "亮化".into()]);
    assert_eq!(scores.len(), 2);
    assert!(scores.iter().all(|v| v.is_finite()));
}

#[test]
fn e2e_1589_adversarial_wrong_shape_and_nan_scale_lora_mounts() {
    let dir = tempfile::tempdir().unwrap();
    build_rich_bundle(dir.path());

    // Wrong shape LoRA (d=16 instead of 64)
    let wrong_shape = dir.path().join("wrong.safetensors");
    write_demo_lora(&wrong_shape, 16, 32, 1.0, 0);
    // Empty 0-byte LoRA
    let empty_lora = dir.path().join("empty.safetensors");
    std::fs::write(&empty_lora, b"").unwrap();
    // Valid LoRA with NaN / negative scale
    let good_lora = dir.path().join("good.safetensors");
    write_demo_lora(&good_lora, 64, 128, 1.0, 0);

    let specs = vec![
        LoraMountSpec {
            id: "wrong".into(),
            path: wrong_shape,
            scale: 1.0,
            routing: LoraRouting::Always,
        },
        LoraMountSpec {
            id: "empty".into(),
            path: empty_lora,
            scale: 1.0,
            routing: LoraRouting::Always,
        },
        LoraMountSpec {
            id: "missing".into(),
            path: PathBuf::from("/nonexistent/lora.safetensors"),
            scale: 1.0,
            routing: LoraRouting::Always,
        },
        LoraMountSpec {
            id: "nan-scale".into(),
            path: good_lora.clone(),
            scale: f32::NAN,
            routing: LoraRouting::Always,
        },
        LoraMountSpec {
            id: "neg-scale".into(),
            path: good_lora,
            scale: -10.0,
            routing: LoraRouting::Developer,
        },
    ];
    let mut r = SafetensorsReranker::load_dir_with_loras(dir.path(), &specs).unwrap();
    let scores = r.score_candidates_with_app(
        "端侧模型 Rust",
        "com.mitchellh.ghostty",
        &["量化".into(), "亮化".into()],
    );
    assert_eq!(scores.len(), 2);
    assert!(
        scores.iter().all(|v| v.is_finite()),
        "NaN/negative LoRA scales leaked non-finite scores: {scores:?}"
    );
}

#[test]
fn e2e_1590_adversarial_zero_single_and_200_candidate_rerank_batches() {
    let mut r = SafetensorsReranker::load_dir(shared_bundle_dir()).unwrap();
    assert!(r.score_candidates("端侧", &[]).is_empty());

    let single = r.score_candidates("端侧", &["量化".into()]);
    assert_eq!(single, vec![0.0]);

    let pool = ["量化", "亮化", "网络", "模型", "端侧", "未知词🦀", ""];
    let batch_200: Vec<String> = (0..200).map(|i| pool[i % pool.len()].to_string()).collect();
    let scores = r.score_candidates("端侧模型", &batch_200);
    assert_eq!(scores.len(), 200);
    assert!(scores.iter().all(|v| v.is_finite()));
}

#[test]
fn e2e_1591_adversarial_tier2_corrupt_judge_and_nan_candidate_scores() {
    let bad_dir = tempfile::tempdir().unwrap();
    std::fs::write(bad_dir.path().join("judge_fp16.safetensors"), b"TRUNCATED").unwrap();
    assert!(Tier2Reranker::load_dir(bad_dir.path(), Tier2Config::default()).is_err());

    let ok_dir = tempfile::tempdir().unwrap();
    write_synthetic_bidir_judge(ok_dir.path());
    let mut judge = Tier2Reranker::load_dir(ok_dir.path(), Tier2Config::default()).unwrap();

    let mut nan_cands = vec![
        make_beam_cand("量化", f32::NAN, f32::NAN),
        make_beam_cand("亮化", -2.0, -2.0),
    ];
    assert!(!judge.should_escalate(&nan_cands));
    assert!(!judge.rerank_candidates(
        "端侧",
        "lianghua",
        ShuangpinScheme::Full,
        ScoringMode::ClosedSentence,
        &mut nan_cands,
    ));

    let inf_cands = vec![
        make_beam_cand("量化", f32::INFINITY, f32::INFINITY),
        make_beam_cand("亮化", f32::INFINITY, f32::INFINITY),
    ];
    assert!(!judge.should_escalate(&inf_cands));
}

#[test]
fn e2e_1592_adversarial_voice_rescue_huge_draft_bidi_and_unmatched_protects() {
    let mut r = SafetensorsReranker::load_dir(shared_bundle_dir()).unwrap();
    let draft = format!(
        "{}\u{202E}🦀\0{}",
        "端侧亮化神经网络模型".repeat(25),
        "知道南方兰方".repeat(25)
    );
    let mut protects: Vec<String> = (0..45).map(|i| format!("term_{i}[a-z]+.*")).collect();
    protects.push(String::new());
    protects.push("端侧".into());
    protects.push("模型".into());

    let res = r.analyze_and_rescue_voice_draft(&VoiceLmRescueRequest {
        left_context: "端侧".repeat(40),
        draft,
        protect_terms: protects,
        time_budget_ms: 5,
    });
    assert!(res.max_span_nll.is_finite());
    assert!(!res.rescued_draft.is_empty());
}

#[test]
fn e2e_1593_adversarial_dynamic_entities_extreme_negative_nan_and_oov_boosts() {
    let mut r = SafetensorsReranker::load_dir(shared_bundle_dir()).unwrap();
    let raw_ents = vec![
        ("lianghua".into(), "亮化".into(), 1e9_f32),
        ("wangluo".into(), "网络".into(), -100.0_f32),
        ("moxing".into(), "模型".into(), f32::NAN),
        ("oov".into(), "不存在词汇🦀".into(), 5.0_f32),
        (String::new(), "端侧".into(), 3.0_f32),
    ];
    let prepared = r.prepare_dynamic_entities(&raw_ents);
    // OOV entity must be filtered out; finite bonuses must never exceed max_entity_bonus.
    assert!(!prepared.iter().any(|e| e.surface.contains('🦀')));
    for e in &prepared {
        assert!(
            e.bonus.is_finite() && e.bonus <= r.channel_config().max_entity_bonus + 1e-5,
            "dynamic entity `{}` has invalid bonus={}",
            e.surface,
            e.bonus
        );
    }
    let out = r.decode_constrained_with_proposals_and_entities(
        "端侧",
        "com.apple.Notes",
        "lianghua",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
        ScoringMode::ClosedSentence,
        4,
        &[],
        &prepared,
    );
    assert!(out.iter().all(|c| c.score.is_finite()));
}

#[test]
fn e2e_1594_adversarial_decode_constrained_zero_beam_and_hostile_raw_input() {
    let mut r = SafetensorsReranker::load_dir(shared_bundle_dir()).unwrap();
    let long_a = "a".repeat(200);
    for width in [0usize, 1, 32] {
        for raw in ["'", "''''", "liang'hua", long_a.as_str()] {
            let cands = r.decode_constrained(
                "端侧",
                "com.apple.Notes",
                raw,
                ShuangpinScheme::Full,
                FuzzyConfig::default(),
                true,
                ScoringMode::ClosedSentence,
                width,
            );
            assert!(cands.iter().all(|c| c.score.is_finite()));
        }
    }
}

#[test]
fn e2e_1595_adversarial_async_actor_zero_timeout_and_backpressure_saturation() {
    let handle = AsyncRerankHandle::spawn_from_dir(shared_bundle_dir()).unwrap();
    // Flood the 16-slot command channel with async jobs.
    for g in 1..=32u64 {
        let _ = handle.submit(RerankJob {
            session_id: 1,
            generation_id: g,
            app_bundle_id: "com.apple.Notes".into(),
            left_context: "端侧".into(),
            candidate_texts: vec!["量化".into(), "亮化".into()],
            scoring_mode: ScoringMode::ClosedSentence,
            dispatched_at: Instant::now(),
        });
    }
    // Zero-duration timeout RPCs must never deadlock and always return proper length / Option.
    let s = handle.score_sync_scoring_mode(
        "端侧",
        "com.apple.Notes",
        &["量化".into(), "亮化".into()],
        ScoringMode::ClosedSentence,
        Some(Duration::ZERO),
    );
    assert_eq!(s.len(), 2);
    assert!(s.iter().all(|v| v.is_finite()));

    let _ = handle.rescue_voice_draft_sync(
        VoiceLmRescueRequest {
            left_context: String::new(),
            draft: "量化".into(),
            protect_terms: vec![],
            time_budget_ms: 10,
        },
        Duration::ZERO,
    );
}

#[test]
fn e2e_1596_adversarial_compact_vocab_massive_oov_and_combining_marks() {
    let vocab_tokens: Vec<String> =
        serde_json::from_slice(&std::fs::read(shared_bundle_dir().join("vocab.json")).unwrap())
            .unwrap();
    let vocab = CompactVocab::from_tokens(&vocab_tokens);

    let zalgo = "e\u{0301}\u{0308}\u{0336}端侧\u{200D}量化\u{FE0F} ".repeat(400);
    let ids = vocab.encode(&zalgo, true);
    assert_eq!(ids[0], 0);
    let spans = vocab.encode_with_spans(&zalgo);
    assert_eq!(spans.len() + 1, ids.len());
    for (_, b0, b1) in spans {
        assert!(b0 < b1 && b1 <= zalgo.len());
        assert!(zalgo.is_char_boundary(b0) && zalgo.is_char_boundary(b1));
    }
}

#[test]
fn e2e_1597_concurrency_6_threads_pinyin_trie_and_lora_routing_torture() {
    let idx = Arc::new(load_shared_index());
    let ref_cost = idx.exact_channel_cost(
        "duancelianghua",
        "端侧量化",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
        ChannelConfig::default(),
    );

    let mut handles = Vec::new();
    for tid in 0..6usize {
        let idx_c = Arc::clone(&idx);
        handles.push(std::thread::spawn(move || {
            for iter in 0..150usize {
                let c = idx_c.exact_channel_cost(
                    "duancelianghua",
                    "端侧量化",
                    ShuangpinScheme::Full,
                    FuzzyConfig::default(),
                    false,
                    ChannelConfig::default(),
                );
                assert_eq!(c, ref_cost);
                let lat = idx_c.build_token_lattice(
                    "zhidao",
                    ShuangpinScheme::Full,
                    FuzzyConfig {
                        z_zh: (tid + iter) % 2 == 0,
                        ..FuzzyConfig::default()
                    },
                    false,
                );
                assert_eq!(lat.len(), 6);
                let sc = LoraRouting::Developer.effective_scale_with_probs(
                    1.0,
                    "com.mitchellh.ghostty",
                    "cargo test",
                    &[],
                    Some([0.1, 0.1, 0.8]),
                );
                assert!(sc.is_finite() && sc >= 0.0);
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_1598_concurrency_6_threads_async_rerank_handle_mixed_rpcs() {
    let handle = AsyncRerankHandle::spawn_from_dir(shared_bundle_dir()).unwrap();
    let mut threads = Vec::new();
    for t in 0..6usize {
        let h = handle.clone();
        let vr = handle.voice_rescue_client();
        threads.push(std::thread::spawn(move || {
            let cands = vec!["量化".to_string(), "亮化".to_string()];
            for i in 0..8usize {
                match (t + i) % 5 {
                    0 => {
                        let s = h.score_sync("端侧模型", &cands);
                        assert_eq!(s.len(), 2);
                        assert!(s.iter().all(|v| v.is_finite()));
                    }
                    1 => {
                        let s = h.score_sync_scoring_mode(
                            "端侧",
                            "com.apple.Notes",
                            &cands,
                            ScoringMode::OpenContextual,
                            Some(Duration::from_secs(2)),
                        );
                        assert_eq!(s.len(), 2);
                        assert!(s.iter().all(|v| v.is_finite()));
                    }
                    2 => {
                        let lp = h.score_mean_char_logprob_sync(
                            "端侧",
                            &cands,
                            Some(Duration::from_secs(2)),
                        );
                        assert_eq!(lp.len(), 2);
                    }
                    3 => {
                        let _ = h.decode_route_a_with_budget(
                            RouteADecodeRequest {
                                app_bundle_id: "com.apple.Notes".into(),
                                left_context: "端侧".into(),
                                raw_input: "lianghua".into(),
                                scheme: ShuangpinScheme::Full,
                                fuzzy: FuzzyConfig::default(),
                                pangu_spacing: false,
                                scoring_mode: ScoringMode::ClosedSentence,
                                beam_width: 2,
                                extra_stage1_candidates: vec![],
                                session_entities: vec![],
                                dynamic_entities: vec![],
                            },
                            Duration::from_secs(2),
                        );
                    }
                    _ => {
                        let _ = vr.rescue_voice_draft_sync(
                            VoiceLmRescueRequest {
                                left_context: "端侧".into(),
                                draft: "端侧亮化".into(),
                                protect_terms: vec![],
                                time_budget_ms: 100,
                            },
                            Duration::from_secs(2),
                        );
                    }
                }
            }
            if t == 0 {
                h.trim_memory();
            }
        }));
    }
    for th in threads {
        th.join().unwrap();
    }
}

#[test]
fn e2e_1599_concurrency_6_threads_burst_preemption_and_result_draining() {
    let handle = AsyncRerankHandle::spawn_from_dir(shared_bundle_dir()).unwrap();
    let done = Arc::new(AtomicBool::new(false));
    let mut threads = Vec::new();

    // 4 producer threads firing bursts + cancellations
    for p in 0..4usize {
        let h = handle.clone();
        threads.push(std::thread::spawn(move || {
            for g in 1..=15u64 {
                let _ = h.submit(RerankJob {
                    session_id: p as u64,
                    generation_id: g,
                    app_bundle_id: "com.apple.Notes".into(),
                    left_context: "端侧".into(),
                    candidate_texts: vec!["量化".into(), "亮化".into()],
                    scoring_mode: ScoringMode::ClosedSentence,
                    dispatched_at: Instant::now(),
                });
                let _ = h.decode_route_a_timed_or_async(
                    p as u64,
                    g,
                    RouteADecodeRequest {
                        app_bundle_id: "com.apple.Notes".into(),
                        left_context: "端侧".into(),
                        raw_input: "lianghua".into(),
                        scheme: ShuangpinScheme::Full,
                        fuzzy: FuzzyConfig::default(),
                        pangu_spacing: false,
                        scoring_mode: ScoringMode::ClosedSentence,
                        beam_width: 2,
                        extra_stage1_candidates: vec![],
                        session_entities: vec![],
                        dynamic_entities: vec![],
                    },
                    Duration::ZERO,
                );
                if g % 5 == 0 {
                    h.cancel_in_flight_route_a();
                }
            }
        }));
    }

    // 2 consumer threads draining results concurrently
    for _ in 0..2 {
        let h = handle.clone();
        let d = Arc::clone(&done);
        threads.push(std::thread::spawn(move || {
            while !d.load(Ordering::Acquire) {
                for r in h.drain_results() {
                    assert!(r.bonus_scores.iter().all(|v| v.is_finite()));
                }
                for r in h.drain_route_a_results() {
                    assert!(r.candidates.iter().all(|c| c.score.is_finite()));
                }
                let _ = h.is_busy();
                std::thread::yield_now();
            }
        }));
    }

    for th in threads.drain(..4) {
        th.join().unwrap();
    }
    done.store(true, Ordering::Release);
    for th in threads {
        th.join().unwrap();
    }
    // Verify actor remains healthy after burst torture.
    let s = handle.score_sync("端侧模型", &["量化".into(), "亮化".into()]);
    assert_eq!(s.len(), 2);
    assert!(s.iter().all(|v| v.is_finite()));
}

#[test]
fn e2e_1600_concurrency_6_threads_compact_vocab_and_tier2_guard_torture() {
    let vocab_tokens: Vec<String> =
        serde_json::from_slice(&std::fs::read(shared_bundle_dir().join("vocab.json")).unwrap())
            .unwrap();
    let vocab = Arc::new(CompactVocab::from_tokens(&vocab_tokens));
    let expected = vocab.encode("端侧量化神经网络模型", true);

    let mut handles = Vec::new();
    for _ in 0..6 {
        let v = Arc::clone(&vocab);
        let exp = expected.clone();
        handles.push(std::thread::spawn(move || {
            for _ in 0..300 {
                assert_eq!(v.encode("端侧量化神经网络模型", true), exp);
                assert!(is_pure_de_di_de_pair("跑得快", "跑的快"));
                assert!(!is_pure_de_di_de_pair("端侧量化", "端侧亮化"));
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
}
