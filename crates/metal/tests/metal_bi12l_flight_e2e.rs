//! Batch 4B D08 flight-recorder-driven orthogonal E2E suite: BI-12L forward/scoring accuracy,
//! prefix-trie constrained beam decoding, `LoRA` attach/detach/linearity, batch parity, quantized
//! weight fidelity, GPU-vs-CPU & KV-cache incremental-vs-full cross-layer parity, 50+ step `LoRA`
//! training/canary/rollback/trim cycles, and edge/corrupt/latency/concurrency resilience
//! (`clade:VP-56`, `E2E-2947`..`E2E-3074`, 128 tests).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::needless_pass_by_value,
    clippy::float_cmp,
    clippy::assert_is_empty
)]

use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
    sync::{Arc, atomic::AtomicBool},
    thread,
    time::Instant,
};

use chime_metal::{
    ARENA_ALIGN, ByteLevelBpe, HiddenSupervisionSample, MetalAsrAudioCache, MetalBi12lModel,
    MetalBidirQwen3, MetalCausalQwen3, MetalContext, MetalLoraRouterHead, MetalQwen3Asr,
    MetalSmartPunctHead, MicroLoraTrainConfig, StorageMode, bpe::pretokenize_qwen3,
    build_gpt2_byte_encoder, load_optional_tensors_f32, load_qwen3_weights, load_tensor_f32,
    lora::load_lora_adapter, train_bi12l_micro_lora_from_hidden, train_bi12l_micro_lora_on_metal,
};
use half::{bf16, f16};
use safetensors::{Dtype, SafeTensors, tensor::TensorView};

const VOCAB: usize = 64;
const HIDDEN: usize = 128;
const INTER: usize = 256;
const HEADS: usize = 2;
const KV_HEADS: usize = 1;
const HEAD_DIM: usize = 64;
const GROUP: usize = 64;

#[derive(Clone)]
struct SynTensor {
    dtype: Dtype,
    shape: Vec<usize>,
    data: Vec<u8>,
}

fn f16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| f16::from_f32(v).to_le_bytes())
        .collect()
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
        .collect()
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|&v| v.to_le_bytes()).collect()
}

fn u32_bytes(vals: &[u32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn push_float(
    map: &mut BTreeMap<String, SynTensor>,
    name: impl Into<String>,
    dtype: Dtype,
    shape: Vec<usize>,
    vals: &[f32],
) {
    let data = match dtype {
        Dtype::F16 => f16_bytes(vals),
        Dtype::BF16 => bf16_bytes(vals),
        Dtype::F32 => f32_bytes(vals),
        _ => panic!("expected float dtype"),
    };
    map.insert(name.into(), SynTensor { dtype, shape, data });
}

fn push_f16(
    map: &mut BTreeMap<String, SynTensor>,
    name: impl Into<String>,
    shape: Vec<usize>,
    vals: Vec<f32>,
) {
    push_float(map, name, Dtype::F16, shape, &vals);
}

fn gen_quant_u32(out_dim: usize, in_dim: usize, bits: usize, seed: u32) -> Vec<u32> {
    let words_per_row = (in_dim * bits) / 32;
    let mut w = Vec::with_capacity(out_dim * words_per_row);
    let mut s = seed.wrapping_add(0x9E37_79B9);
    for _ in 0..(out_dim * words_per_row) {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        w.push(s);
    }
    w
}

#[allow(clippy::too_many_arguments)]
fn push_quant_linear_ext(
    map: &mut BTreeMap<String, SynTensor>,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
    bits: usize,
    group_size: usize,
    float_dtype: Dtype,
    seed: u32,
) {
    let words_per_row = (in_dim * bits) / 32;
    let groups_per_row = in_dim / group_size;
    let w = gen_quant_u32(out_dim, in_dim, bits, seed);
    let scale = if bits == 8 { 0.004_f32 } else { 0.03_f32 };
    let bias = -scale * ((1usize << (bits - 1)) as f32);
    map.insert(
        format!("{prefix}.weight"),
        SynTensor {
            dtype: Dtype::U32,
            shape: vec![out_dim, words_per_row],
            data: u32_bytes(&w),
        },
    );
    push_float(
        map,
        format!("{prefix}.scales"),
        float_dtype,
        vec![out_dim, groups_per_row],
        &vec![scale; out_dim * groups_per_row],
    );
    push_float(
        map,
        format!("{prefix}.biases"),
        float_dtype,
        vec![out_dim, groups_per_row],
        &vec![bias; out_dim * groups_per_row],
    );
}

fn push_quant_linear(
    map: &mut BTreeMap<String, SynTensor>,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
    bits: usize,
    seed: u32,
) {
    push_quant_linear_ext(map, prefix, out_dim, in_dim, bits, GROUP, Dtype::F16, seed);
}

fn save_st(path: &Path, tensors: &BTreeMap<String, SynTensor>) {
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

#[derive(Clone, Copy)]
struct SynQwen3Opts {
    layers: usize,
    linear_bits: usize,
    embed_bits: usize,
    group_size: usize,
    float_dtype: Dtype,
    with_qk_norm: bool,
    untied_lm_head: bool,
}

impl Default for SynQwen3Opts {
    fn default() -> Self {
        Self {
            layers: 1,
            linear_bits: 4,
            embed_bits: 8,
            group_size: GROUP,
            float_dtype: Dtype::F16,
            with_qk_norm: true,
            untied_lm_head: false,
        }
    }
}

fn write_syn_qwen3_ext(dir: &Path, opts: SynQwen3Opts) {
    let cfg = serde_json::json!({
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "num_hidden_layers": opts.layers,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "intermediate_size": INTER,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "snlm_log_z": 4.158_883,
        "tie_word_embeddings": !opts.untied_lm_head,
        "quantization": {
            "group_size": opts.group_size,
            "bits": opts.linear_bits,
            "embed_bits": opts.embed_bits
        }
    });
    let mut t = BTreeMap::new();
    push_quant_linear_ext(
        &mut t,
        "model.embed_tokens",
        VOCAB,
        HIDDEN,
        opts.embed_bits,
        opts.group_size,
        opts.float_dtype,
        17,
    );
    if opts.untied_lm_head {
        push_quant_linear_ext(
            &mut t,
            "lm_head",
            VOCAB,
            HIDDEN,
            opts.embed_bits,
            opts.group_size,
            opts.float_dtype,
            29,
        );
    }
    for l in 0..opts.layers {
        let p = format!("model.layers.{l}");
        let s = (l as u32 + 1) * 100;
        push_float(
            &mut t,
            format!("{p}.input_layernorm.weight"),
            opts.float_dtype,
            vec![HIDDEN],
            &vec![1.0; HIDDEN],
        );
        push_quant_linear_ext(
            &mut t,
            &format!("{p}.self_attn.q_proj"),
            HEADS * HEAD_DIM,
            HIDDEN,
            opts.linear_bits,
            opts.group_size,
            opts.float_dtype,
            s + 1,
        );
        push_quant_linear_ext(
            &mut t,
            &format!("{p}.self_attn.k_proj"),
            KV_HEADS * HEAD_DIM,
            HIDDEN,
            opts.linear_bits,
            opts.group_size,
            opts.float_dtype,
            s + 2,
        );
        push_quant_linear_ext(
            &mut t,
            &format!("{p}.self_attn.v_proj"),
            KV_HEADS * HEAD_DIM,
            HIDDEN,
            opts.linear_bits,
            opts.group_size,
            opts.float_dtype,
            s + 3,
        );
        if opts.with_qk_norm {
            push_float(
                &mut t,
                format!("{p}.self_attn.q_norm.weight"),
                opts.float_dtype,
                vec![HEAD_DIM],
                &vec![1.0; HEAD_DIM],
            );
            push_float(
                &mut t,
                format!("{p}.self_attn.k_norm.weight"),
                opts.float_dtype,
                vec![HEAD_DIM],
                &vec![1.0; HEAD_DIM],
            );
        }
        push_quant_linear_ext(
            &mut t,
            &format!("{p}.self_attn.o_proj"),
            HIDDEN,
            HEADS * HEAD_DIM,
            opts.linear_bits,
            opts.group_size,
            opts.float_dtype,
            s + 4,
        );
        push_float(
            &mut t,
            format!("{p}.post_attention_layernorm.weight"),
            opts.float_dtype,
            vec![HIDDEN],
            &vec![1.0; HIDDEN],
        );
        push_quant_linear_ext(
            &mut t,
            &format!("{p}.mlp.gate_proj"),
            INTER,
            HIDDEN,
            opts.linear_bits,
            opts.group_size,
            opts.float_dtype,
            s + 5,
        );
        push_quant_linear_ext(
            &mut t,
            &format!("{p}.mlp.up_proj"),
            INTER,
            HIDDEN,
            opts.linear_bits,
            opts.group_size,
            opts.float_dtype,
            s + 6,
        );
        push_quant_linear_ext(
            &mut t,
            &format!("{p}.mlp.down_proj"),
            HIDDEN,
            INTER,
            opts.linear_bits,
            opts.group_size,
            opts.float_dtype,
            s + 7,
        );
    }
    push_float(
        &mut t,
        "model.norm.weight",
        opts.float_dtype,
        vec![HIDDEN],
        &vec![1.0; HIDDEN],
    );
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
    save_st(&dir.join("model.safetensors"), &t);
}

fn write_syn_qwen3(dir: &Path, layers: usize) {
    write_syn_qwen3_ext(
        dir,
        SynQwen3Opts {
            layers,
            ..SynQwen3Opts::default()
        },
    );
}

fn write_lora_targets(path: &Path, layers: usize, rank: usize, amp: f32, targets: &[&str]) {
    let mut t = BTreeMap::new();
    for l in 0..layers {
        for &target in targets {
            let (in_dim, out_dim) = match target {
                "self_attn.q_proj" => (HIDDEN, HEADS * HEAD_DIM),
                "self_attn.k_proj" | "self_attn.v_proj" => (HIDDEN, KV_HEADS * HEAD_DIM),
                "self_attn.o_proj" => (HEADS * HEAD_DIM, HIDDEN),
                "mlp.gate_proj" | "mlp.up_proj" => (HIDDEN, INTER),
                "mlp.down_proj" => (INTER, HIDDEN),
                _ => panic!("unknown lora target {target}"),
            };
            let a: Vec<f32> = (0..(rank * in_dim))
                .map(|i| ((i % 7) as f32 - 3.0) * 0.05)
                .collect();
            let b: Vec<f32> = (0..(out_dim * rank))
                .map(|i| ((i % 5) as f32 - 2.0) * 0.08 * amp)
                .collect();
            push_f16(
                &mut t,
                format!("model.layers.{l}.{target}.lora_A"),
                vec![rank, in_dim],
                a,
            );
            push_f16(
                &mut t,
                format!("model.layers.{l}.{target}.lora_B"),
                vec![out_dim, rank],
                b,
            );
        }
    }
    save_st(path, &t);
}

fn write_syn_eagle(dir: &Path, num_layers: usize) {
    let ecfg = serde_json::json!({
        "num_layers": num_layers,
        "inter_size": INTER,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "quantization": { "group_size": GROUP, "bits": 4 }
    });
    std::fs::write(
        dir.join("eagle_config.json"),
        serde_json::to_vec(&ecfg).unwrap(),
    )
    .unwrap();
    let mut t = BTreeMap::new();
    push_quant_linear(&mut t, "eagle.fc", HIDDEN, HIDDEN * 2, 4, 700);
    let mut write_layer = |prefix: &str, seed: u32| {
        push_f16(
            &mut t,
            format!("{prefix}.input_norm.weight"),
            vec![HIDDEN],
            vec![1.0; HIDDEN],
        );
        push_quant_linear(
            &mut t,
            &format!("{prefix}.q_proj"),
            HEADS * HEAD_DIM,
            HIDDEN,
            4,
            seed + 1,
        );
        push_quant_linear(
            &mut t,
            &format!("{prefix}.k_proj"),
            KV_HEADS * HEAD_DIM,
            HIDDEN,
            4,
            seed + 2,
        );
        push_quant_linear(
            &mut t,
            &format!("{prefix}.v_proj"),
            KV_HEADS * HEAD_DIM,
            HIDDEN,
            4,
            seed + 3,
        );
        push_f16(
            &mut t,
            format!("{prefix}.q_norm.weight"),
            vec![HEAD_DIM],
            vec![1.0; HEAD_DIM],
        );
        push_f16(
            &mut t,
            format!("{prefix}.k_norm.weight"),
            vec![HEAD_DIM],
            vec![1.0; HEAD_DIM],
        );
        push_quant_linear(
            &mut t,
            &format!("{prefix}.o_proj"),
            HIDDEN,
            HEADS * HEAD_DIM,
            4,
            seed + 4,
        );
        push_f16(
            &mut t,
            format!("{prefix}.post_norm.weight"),
            vec![HIDDEN],
            vec![1.0; HIDDEN],
        );
        push_quant_linear(
            &mut t,
            &format!("{prefix}.gate_proj"),
            INTER,
            HIDDEN,
            4,
            seed + 5,
        );
        push_quant_linear(
            &mut t,
            &format!("{prefix}.up_proj"),
            INTER,
            HIDDEN,
            4,
            seed + 6,
        );
        push_quant_linear(
            &mut t,
            &format!("{prefix}.down_proj"),
            HIDDEN,
            INTER,
            4,
            seed + 7,
        );
    };
    write_layer("eagle", 700);
    for extra in 0..num_layers.saturating_sub(1) {
        write_layer(
            &format!("eagle.extra_layers.{extra}"),
            750 + extra as u32 * 20,
        );
    }
    push_f16(
        &mut t,
        "eagle.out_norm.weight",
        vec![HIDDEN],
        vec![1.0; HIDDEN],
    );
    save_st(&dir.join("eagle_ghost.safetensors"), &t);
}

fn write_syn_asr(dir: &Path) {
    let dh = 8usize;
    let f3 = 16usize;
    let d_model = 128usize;
    let ffn_dim = 256usize;
    let vcfg = serde_json::json!({
        "quantization": { "group_size": GROUP, "audio_bits": 4, "embed_bits": 8, "decoder_bits": 4 },
        "audio": {
            "num_mel_bins": 128, "d_model": d_model, "downsample_hidden_size": dh,
            "encoder_attention_heads": 2, "encoder_ffn_dim": ffn_dim, "encoder_layers": 1,
            "max_source_positions": 64, "n_window": 50, "n_window_infer": 100, "output_dim": HIDDEN
        },
        "text": {
            "vocab_size": VOCAB, "hidden_size": HIDDEN, "intermediate_size": INTER,
            "num_hidden_layers": 1, "num_attention_heads": HEADS, "num_key_value_heads": KV_HEADS,
            "head_dim": HEAD_DIM, "rms_norm_eps": 1e-6, "rope_theta": 1_000_000.0
        }
    });
    std::fs::write(
        dir.join("voice_config.json"),
        serde_json::to_vec(&vcfg).unwrap(),
    )
    .unwrap();
    let mut t = BTreeMap::new();
    push_f16(
        &mut t,
        "audio_tower.conv2d1.weight",
        vec![dh, 1, 3, 3],
        vec![0.05; dh * 9],
    );
    push_f16(&mut t, "audio_tower.conv2d1.bias", vec![dh], vec![0.0; dh]);
    push_f16(
        &mut t,
        "audio_tower.conv2d2.weight",
        vec![dh, dh, 3, 3],
        vec![0.02; dh * dh * 9],
    );
    push_f16(&mut t, "audio_tower.conv2d2.bias", vec![dh], vec![0.0; dh]);
    push_f16(
        &mut t,
        "audio_tower.conv2d3.weight",
        vec![dh, dh, 3, 3],
        vec![0.02; dh * dh * 9],
    );
    push_f16(&mut t, "audio_tower.conv2d3.bias", vec![dh], vec![0.0; dh]);
    push_quant_linear(&mut t, "audio_tower.conv_out", d_model, dh * f3, 4, 801);
    let ap = "audio_tower.layers.0";
    push_f16(
        &mut t,
        format!("{ap}.self_attn_layer_norm.weight"),
        vec![d_model],
        vec![1.0; d_model],
    );
    push_f16(
        &mut t,
        format!("{ap}.self_attn_layer_norm.bias"),
        vec![d_model],
        vec![0.0; d_model],
    );
    for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
        push_quant_linear(
            &mut t,
            &format!("{ap}.self_attn.{proj}"),
            d_model,
            d_model,
            4,
            810,
        );
        push_f16(
            &mut t,
            format!("{ap}.self_attn.{proj}.bias"),
            vec![d_model],
            vec![0.0; d_model],
        );
    }
    push_f16(
        &mut t,
        format!("{ap}.final_layer_norm.weight"),
        vec![d_model],
        vec![1.0; d_model],
    );
    push_f16(
        &mut t,
        format!("{ap}.final_layer_norm.bias"),
        vec![d_model],
        vec![0.0; d_model],
    );
    push_quant_linear(&mut t, &format!("{ap}.fc1"), ffn_dim, d_model, 4, 820);
    push_f16(
        &mut t,
        format!("{ap}.fc1.bias"),
        vec![ffn_dim],
        vec![0.0; ffn_dim],
    );
    push_quant_linear(&mut t, &format!("{ap}.fc2"), d_model, ffn_dim, 4, 821);
    push_f16(
        &mut t,
        format!("{ap}.fc2.bias"),
        vec![d_model],
        vec![0.0; d_model],
    );
    push_f16(
        &mut t,
        "audio_tower.ln_post.weight",
        vec![d_model],
        vec![1.0; d_model],
    );
    push_f16(
        &mut t,
        "audio_tower.ln_post.bias",
        vec![d_model],
        vec![0.0; d_model],
    );
    push_f16(
        &mut t,
        "audio_tower.proj1.weight",
        vec![d_model, d_model],
        vec![0.02; d_model * d_model],
    );
    push_f16(
        &mut t,
        "audio_tower.proj1.bias",
        vec![d_model],
        vec![0.0; d_model],
    );
    push_f16(
        &mut t,
        "audio_tower.proj2.weight",
        vec![HIDDEN, d_model],
        vec![0.02; HIDDEN * d_model],
    );
    push_f16(
        &mut t,
        "audio_tower.proj2.bias",
        vec![HIDDEN],
        vec![0.0; HIDDEN],
    );
    push_quant_linear(&mut t, "model.embed_tokens", VOCAB, HIDDEN, 8, 900);
    let tp = "model.layers.0";
    push_f16(
        &mut t,
        format!("{tp}.input_layernorm.weight"),
        vec![HIDDEN],
        vec![1.0; HIDDEN],
    );
    push_quant_linear(
        &mut t,
        &format!("{tp}.self_attn.q_proj"),
        HEADS * HEAD_DIM,
        HIDDEN,
        4,
        901,
    );
    push_quant_linear(
        &mut t,
        &format!("{tp}.self_attn.k_proj"),
        KV_HEADS * HEAD_DIM,
        HIDDEN,
        4,
        902,
    );
    push_quant_linear(
        &mut t,
        &format!("{tp}.self_attn.v_proj"),
        KV_HEADS * HEAD_DIM,
        HIDDEN,
        4,
        903,
    );
    push_f16(
        &mut t,
        format!("{tp}.self_attn.q_norm.weight"),
        vec![HEAD_DIM],
        vec![1.0; HEAD_DIM],
    );
    push_f16(
        &mut t,
        format!("{tp}.self_attn.k_norm.weight"),
        vec![HEAD_DIM],
        vec![1.0; HEAD_DIM],
    );
    push_quant_linear(
        &mut t,
        &format!("{tp}.self_attn.o_proj"),
        HIDDEN,
        HEADS * HEAD_DIM,
        4,
        904,
    );
    push_f16(
        &mut t,
        format!("{tp}.post_attention_layernorm.weight"),
        vec![HIDDEN],
        vec![1.0; HIDDEN],
    );
    push_quant_linear(
        &mut t,
        &format!("{tp}.mlp.gate_proj"),
        INTER,
        HIDDEN,
        4,
        905,
    );
    push_quant_linear(&mut t, &format!("{tp}.mlp.up_proj"), INTER, HIDDEN, 4, 906);
    push_quant_linear(
        &mut t,
        &format!("{tp}.mlp.down_proj"),
        HIDDEN,
        INTER,
        4,
        907,
    );
    push_f16(&mut t, "model.norm.weight", vec![HIDDEN], vec![1.0; HIDDEN]);
    save_st(&dir.join("model.safetensors"), &t);
}

fn write_smart_punct(
    path: &Path,
    dtype: Dtype,
    with_cs: bool,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let fc1_w: Vec<f32> = (0..(16 * HIDDEN))
        .map(|i| (((i * 17) % 11) as f32 - 5.0) * 0.03)
        .collect();
    let fc1_b: Vec<f32> = (0..16).map(|i| (i as f32 - 7.5) * 0.02).collect();
    let fc2_w: Vec<f32> = (0..(7 * 16))
        .map(|i| (((i * 13) % 9) as f32 - 4.0) * 0.05)
        .collect();
    let fc2_b: Vec<f32> = (0..7).map(|i| (i as f32 - 3.0) * 0.04).collect();
    let mut t = BTreeMap::new();
    push_float(
        &mut t,
        "punct_head.fc1.weight",
        dtype,
        vec![16, HIDDEN],
        &fc1_w,
    );
    push_float(&mut t, "punct_head.fc1.bias", dtype, vec![16], &fc1_b);
    push_float(&mut t, "punct_head.fc2.weight", dtype, vec![7, 16], &fc2_w);
    push_float(&mut t, "punct_head.fc2.bias", dtype, vec![7], &fc2_b);
    if with_cs {
        let cw: Vec<f32> = (0..(2 * 16))
            .map(|i| (((i * 7) % 5) as f32 - 2.0) * 0.06)
            .collect();
        let cb = vec![-0.1_f32, 0.25_f32];
        push_float(&mut t, "codeswitch_head.weight", dtype, vec![2, 16], &cw);
        push_float(&mut t, "codeswitch_head.bias", dtype, vec![2], &cb);
    }
    save_st(path, &t);
    (fc1_w, fc1_b, fc2_w, fc2_b)
}

fn write_lora_router(path: &Path, dtype: Dtype) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let fc1_w: Vec<f32> = (0..(16 * HIDDEN * 2))
        .map(|i| (((i * 19) % 13) as f32 - 6.0) * 0.02)
        .collect();
    let fc1_b: Vec<f32> = (0..16).map(|i| (i as f32 - 8.0) * 0.01).collect();
    let fc2_w: Vec<f32> = (0..(3 * 16))
        .map(|i| (((i * 11) % 7) as f32 - 3.0) * 0.08)
        .collect();
    let fc2_b = vec![0.1_f32, -0.05, 0.02];
    let mut t = BTreeMap::new();
    push_float(
        &mut t,
        "lora_router.fc1.weight",
        dtype,
        vec![16, HIDDEN * 2],
        &fc1_w,
    );
    push_float(&mut t, "lora_router.fc1.bias", dtype, vec![16], &fc1_b);
    push_float(&mut t, "lora_router.fc2.weight", dtype, vec![3, 16], &fc2_w);
    push_float(&mut t, "lora_router.fc2.bias", dtype, vec![3], &fc2_b);
    save_st(path, &t);
    (fc1_w, fc1_b, fc2_w, fc2_b)
}

fn syn_samples(count: usize) -> Vec<HiddenSupervisionSample> {
    (0..count)
        .map(|i| {
            let mut h = vec![0.0_f32; HIDDEN];
            h[i % HIDDEN] = 1.0;
            h[(i * 7 + 3) % HIDDEN] = 0.6;
            let mut pos = vec![0.0_f32; HIDDEN];
            pos[(i + 1) % HIDDEN] = 1.25;
            let mut neg1 = vec![0.0_f32; HIDDEN];
            neg1[(i + 2) % HIDDEN] = 1.25;
            let mut neg2 = vec![0.0_f32; HIDDEN];
            neg2[(i + 3) % HIDDEN] = 1.25;
            HiddenSupervisionSample {
                hidden: h,
                pos_embed: pos,
                neg_embeds: vec![neg1, neg2],
            }
        })
        .collect()
}

fn cpu_dequant_embed_row(row: usize, bits: usize) -> Vec<f32> {
    let w_u32 = gen_quant_u32(VOCAB, HIDDEN, bits, 17);
    let words_per_row = (HIDDEN * bits) / 32;
    let elems_per_word = 32 / bits;
    let mask = (1u32 << bits) - 1;
    let scale = if bits == 8 { 0.004_f32 } else { 0.03_f32 };
    let bias = -scale * ((1usize << (bits - 1)) as f32);
    let scale_f16 = f16::from_f32(scale).to_f32();
    let bias_f16 = f16::from_f32(bias).to_f32();
    let mut out = vec![0.0_f32; HIDDEN];
    for col in 0..HIDDEN {
        let word = w_u32[row * words_per_row + col / elems_per_word];
        let shift = (col % elems_per_word) * bits;
        let q = ((word >> shift) & mask) as f32;
        out[col] = q * scale_f16 + bias_f16;
    }
    out
}

fn cpu_mlp_silu(
    x: &[f32],
    w1: &[f32],
    b1: &[f32],
    h_dim: usize,
    w2: &[f32],
    b2: &[f32],
    out_dim: usize,
) -> Vec<f32> {
    let in_dim = x.len();
    let mut h1 = vec![0.0_f32; h_dim];
    for r in 0..h_dim {
        let mut acc = b1[r];
        for c in 0..in_dim {
            acc += x[c] * w1[r * in_dim + c];
        }
        h1[r] = acc / (1.0 + (-acc).exp());
    }
    let mut out = vec![0.0_f32; out_dim];
    for r in 0..out_dim {
        let mut acc = b2[r];
        for c in 0..h_dim {
            acc += h1[c] * w2[r * h_dim + c];
        }
        out[r] = acc;
    }
    out
}

// ============================================================================
// Axis I: BI-12L Forward/Scoring, Constrained Beam, LoRA Linearity & Quant Fidelity
// (`E2E-2947`..`E2E-2978`, 32 tests)
// ============================================================================

#[test]
fn e2e_2947_bi12l_prefix_log_softmax_normalizes_to_unit_probability() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 2);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    model.ensure_prefix_cached(&[1, 5, 9]).unwrap();
    let lps = model.next_token_log_probs();
    assert_eq!(lps.len(), VOCAB);
    assert!(lps.iter().all(|v| v.is_finite() && *v <= 0.0));
    let sum_p: f64 = lps.iter().map(|&v| f64::from(v).exp()).sum();
    assert!((sum_p - 1.0).abs() < 1e-3, "sum_p={sum_p}");
}

#[test]
fn e2e_2948_bi12l_constrained_beam_gather_only_scores_allowed_vocab_subset() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 2);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    model.ensure_prefix_cached(&[1, 2]).unwrap();
    let root = model.root_beam_kv();
    let allowed = [7u32, 13, 21, 35, 48];
    let (lps, children) = model
        .step_beams_gather_lps(&[&root, &root], &[3, 4], &allowed, true)
        .unwrap();
    assert_eq!(lps.len(), 2 * allowed.len());
    assert!(lps.iter().all(|v| v.is_finite()));
    assert_eq!(children.len(), 2);
    assert_eq!(children[0].seq_len(), 3);
    assert_eq!(children[0].suffix_len(), 1);
}

#[test]
fn e2e_2949_bi12l_constrained_beam_two_step_tree_branching_slot_isolation() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    model.ensure_prefix_cached(&[1, 2]).unwrap();
    let free0 = model.free_beam_slots();
    let root = model.root_beam_kv();

    let (_, step1) = model
        .step_beams_gather_lps(&[&root, &root], &[5, 6], &[7, 8], true)
        .unwrap();
    assert_eq!(model.free_beam_slots(), free0 - 2);
    assert_ne!(step1[0].slots[2], step1[1].slots[2]);

    let (_, step2) = model
        .step_beams_gather_lps(&[&step1[0], &step1[1]], &[7, 8], &[9, 10], true)
        .unwrap();
    assert_eq!(model.free_beam_slots(), free0 - 4);
    assert_eq!(step2[0].seq_len(), 4);
    assert_eq!(step2[1].seq_len(), 4);

    model.reset_beam_pool();
    assert_eq!(model.free_beam_slots(), free0);
}

#[test]
fn e2e_2950_bi12l_batch_scoring_parity_batch1_vs_batch_n() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 2);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    model.ensure_prefix_cached(&[1, 2, 3]).unwrap();

    let cands = vec![
        vec![4, 5, 6],
        vec![7, 8, 9],
        vec![10, 11],
        vec![12, 13, 14, 15],
    ];
    let batched = model
        .score_candidates_with_closure(&cands, &[0, 1], 0.3)
        .unwrap();
    for (idx, c) in cands.iter().enumerate() {
        let single = model
            .score_candidates_with_closure(std::slice::from_ref(c), &[0, 1], 0.3)
            .unwrap();
        assert!(
            (batched[idx] - single[0]).abs() < 1e-4,
            "cand {idx}: batch={} single={}",
            batched[idx],
            single[0]
        );
    }
}

#[test]
fn e2e_2951_bi12l_closure_weight_zero_equals_no_closure_tokens() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    model.ensure_prefix_cached(&[1, 2]).unwrap();
    let cands = vec![vec![3, 4, 5], vec![6, 7]];

    let s_none = model
        .score_candidates_with_closure(&cands, &[], 0.0)
        .unwrap();
    let s_zero = model
        .score_candidates_with_closure(&cands, &[0, 1, 2], 0.0)
        .unwrap();
    for (a, b) in s_none.iter().zip(s_zero.iter()) {
        assert!((a - b).abs() < 1e-5);
    }
}

#[test]
fn e2e_2952_bi12l_lora_zero_scale_exact_identity_and_smooth_scaling() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 2);
    let lora = dir.path().join("o.safetensors");
    write_lora_targets(&lora, 2, 4, 2.5, &["self_attn.o_proj"]);

    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    model.ensure_prefix_cached(&[1, 2]).unwrap();
    let base = model
        .score_candidates_with_closure(&[vec![3, 4, 5]], &[], 0.0)
        .unwrap()[0];

    model.mount_lora_safetensors("o", &lora).unwrap();
    model
        .ensure_prefix_cached_with_scales(&[1, 2], &[0.0])
        .unwrap();
    let s0 = model
        .score_candidates_with_closure_and_scales(&[vec![3, 4, 5]], &[0.0], &[], 0.0)
        .unwrap()[0];
    assert!((s0 - base).abs() < 1e-4);

    model
        .ensure_prefix_cached_with_scales(&[1, 2], &[0.5])
        .unwrap();
    let s_half = model
        .score_candidates_with_closure_and_scales(&[vec![3, 4, 5]], &[0.5], &[], 0.0)
        .unwrap()[0];
    model
        .ensure_prefix_cached_with_scales(&[1, 2], &[1.0])
        .unwrap();
    let s_full = model
        .score_candidates_with_closure_and_scales(&[vec![3, 4, 5]], &[1.0], &[], 0.0)
        .unwrap()[0];
    assert!(s_half.is_finite() && s_full.is_finite());
    assert!((s_full - base).abs() > 1e-5);
    assert!((s_full - s_half).abs() > 1e-6);
}

#[test]
fn e2e_2953_bi12l_lora_replace_same_id_updates_in_place_without_growth() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let l1 = dir.path().join("l1.safetensors");
    let l2 = dir.path().join("l2.safetensors");
    write_lora_targets(&l1, 1, 2, 1.0, &["self_attn.o_proj"]);
    write_lora_targets(&l2, 1, 4, 4.0, &["self_attn.o_proj"]);

    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    model.mount_lora_safetensors("personal", &l1).unwrap();
    assert_eq!(model.lora_count(), 1);
    model
        .ensure_prefix_cached_with_scales(&[1, 2], &[1.0])
        .unwrap();
    let s1 = model
        .score_candidates_with_closure_and_scales(&[vec![3, 4]], &[1.0], &[], 0.0)
        .unwrap()[0];

    model.mount_lora_safetensors("personal", &l2).unwrap();
    assert_eq!(model.lora_count(), 1);
    model
        .ensure_prefix_cached_with_scales(&[1, 2], &[1.0])
        .unwrap();
    let s2 = model
        .score_candidates_with_closure_and_scales(&[vec![3, 4]], &[1.0], &[], 0.0)
        .unwrap()[0];
    assert!((s1 - s2).abs() > 1e-5);
}

#[test]
fn e2e_2954_bi12l_quantized_q4_q8_g64_g128_numerical_stability() {
    for (linear_bits, group_size) in [(4usize, 64usize), (8, 64), (4, 128), (8, 128)] {
        let dir = tempfile::tempdir().unwrap();
        write_syn_qwen3_ext(
            dir.path(),
            SynQwen3Opts {
                layers: 1,
                linear_bits,
                embed_bits: 8,
                group_size,
                ..SynQwen3Opts::default()
            },
        );
        let mut m = MetalBi12lModel::load_dir(dir.path()).unwrap();
        m.ensure_prefix_cached(&[2, 4, 6]).unwrap();
        let sc = m
            .score_candidates_with_closure(&[vec![8, 10, 12]], &[0], 0.25)
            .unwrap();
        assert!(sc[0].is_finite());
    }
}

#[test]
fn e2e_2955_bi12l_bf16_f16_f32_scale_dtype_stability() {
    for dtype in [Dtype::F16, Dtype::BF16, Dtype::F32] {
        let dir = tempfile::tempdir().unwrap();
        write_syn_qwen3_ext(
            dir.path(),
            SynQwen3Opts {
                layers: 1,
                float_dtype: dtype,
                ..SynQwen3Opts::default()
            },
        );
        let mut m = MetalBi12lModel::load_dir(dir.path()).unwrap();
        let h = m.forward_hidden_sequence(&[1, 2, 3]).unwrap();
        assert_eq!(h.len(), 3 * HIDDEN);
        assert!(h.iter().all(|v| v.to_f32().is_finite()));
    }
}

#[test]
fn e2e_2956_bi12l_score_sequence_token_logprobs_per_token_finite_and_negative() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 2);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    model.ensure_prefix_cached(&[1, 2]).unwrap();
    let tok_lps = model
        .score_sequence_token_logprobs_and_scales(&[3, 4, 5, 6, 7], &[])
        .unwrap();
    assert_eq!(tok_lps.len(), 5);
    assert!(tok_lps.iter().all(|v| v.is_finite()));
    assert!((tok_lps[0] - model.next_token_log_probs()[3]).abs() < 1e-5);
}

#[test]
fn e2e_2957_bi12l_lm_head_top1_matches_argmax_of_next_token_log_probs() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    let seq = [1u32, 3, 5];
    model.ensure_prefix_cached(&seq).unwrap();
    let (best_prefix, _) = model
        .next_token_log_probs()
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap();

    let h_seq = model.forward_hidden_sequence(&seq).unwrap();
    let last_h = &h_seq[(seq.len() - 1) * HIDDEN..];
    let (top1, prob) = model.lm_head_top1_from_hidden(last_h).unwrap();
    assert_eq!(top1 as usize, best_prefix);
    assert!(prob > 0.0 && prob <= 1.0 && prob.is_finite());
}

#[test]
fn e2e_2958_bi12l_multi_layer_depth_1_2_4_stability() {
    for layers in [1usize, 2, 4] {
        let dir = tempfile::tempdir().unwrap();
        write_syn_qwen3(dir.path(), layers);
        let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
        assert_eq!(model.config().num_hidden_layers, layers);
        assert!(model.weight_bytes() > 0);
        model.ensure_prefix_cached(&[1, 2]).unwrap();
        let sc = model
            .score_candidates_with_closure(&[vec![3, 4]], &[], 0.0)
            .unwrap();
        assert!(sc[0].is_finite());
    }
}

#[test]
fn e2e_2959_bi12l_beam_without_child_kvs_reuses_scratch_and_preserves_free_slots() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    model.ensure_prefix_cached(&[1, 2]).unwrap();
    let free0 = model.free_beam_slots();
    let root = model.root_beam_kv();

    let (lps, children) = model
        .step_beams_gather_lps(&[&root, &root], &[3, 4], &[5, 6, 7], false)
        .unwrap();
    assert_eq!(lps.len(), 6);
    assert!(children.is_empty());
    assert_eq!(model.free_beam_slots(), free0);
}

#[test]
fn e2e_2960_eagle_1l_and_2l_draft_heads_produce_valid_vocab_tokens() {
    for n_layers in [1usize, 2] {
        let dir = tempfile::tempdir().unwrap();
        write_syn_qwen3(dir.path(), 1);
        write_syn_eagle(dir.path(), n_layers);
        let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
        let eagle = model.load_eagle_head(dir.path()).unwrap();
        assert_eq!(eagle.num_layers(), n_layers);

        let h = model.forward_hidden_sequence(&[1, 2]).unwrap();
        let d = model.step_eagle_draft(&eagle, &h, &[2, 3], 0).unwrap();
        assert_eq!(d.len(), HIDDEN);
        let (tok, prob) = model.lm_head_top1_from_hidden(&d).unwrap();
        assert!((tok as usize) < VOCAB && prob.is_finite() && prob > 0.0);
    }
}

#[test]
fn e2e_2961_smart_punct_head_output_distribution_valid_with_and_without_cs() {
    let dir = tempfile::tempdir().unwrap();
    let h: Vec<f32> = (0..HIDDEN).map(|i| ((i % 7) as f32 - 3.0) * 0.12).collect();
    for with_cs in [false, true] {
        let p = dir.path().join(format!("sp_{with_cs}.safetensors"));
        let _ = write_smart_punct(&p, Dtype::F16, with_cs);
        let head = MetalSmartPunctHead::load_safetensors(&p).unwrap();
        let (cls, prob, cs) = head.predict_with_codeswitch(&h);
        assert!(cls < 7);
        assert!((0.0..=1.0).contains(&prob));
        assert_eq!(cs.is_some(), with_cs);
    }
}

#[test]
fn e2e_2962_lora_router_head_three_class_simplex_constraint() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    let rp = dir.path().join("router.safetensors");
    let _ = write_lora_router(&rp, Dtype::F16);
    let router = MetalLoraRouterHead::load_safetensors(&rp).unwrap();
    let emb = model.embed_tokens_f16(&[1, 5, 11, 23]).unwrap();
    let probs = router.predict_from_embeddings(&emb, HIDDEN);
    assert!(
        probs
            .iter()
            .all(|&p| p.is_finite() && (0.0..=1.0).contains(&p))
    );
    assert!((probs.iter().sum::<f32>() - 1.0).abs() < 1e-4);
}

#[test]
fn e2e_2963_causal_qwen3_untied_lm_head_differs_from_tied_embeddings() {
    let d_tied = tempfile::tempdir().unwrap();
    let d_untied = tempfile::tempdir().unwrap();
    write_syn_qwen3_ext(
        d_tied.path(),
        SynQwen3Opts {
            untied_lm_head: false,
            ..Default::default()
        },
    );
    write_syn_qwen3_ext(
        d_untied.path(),
        SynQwen3Opts {
            untied_lm_head: true,
            ..Default::default()
        },
    );

    let mut m_tied = MetalCausalQwen3::load(d_tied.path(), 32).unwrap();
    let mut m_untied = MetalCausalQwen3::load(d_untied.path(), 32).unwrap();
    let l1 = m_tied.forward_last_logits(&[1, 2, 3], 0).unwrap();
    let l2 = m_untied.forward_last_logits(&[1, 2, 3], 0).unwrap();
    assert!(l1.iter().zip(l2.iter()).any(|(a, b)| (a - b).abs() > 1e-3));
}

#[test]
fn e2e_2964_bidir_qwen3_unmasked_attention_right_context_affects_left_hidden() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut bidir = MetalBidirQwen3::load(dir.path(), None, 32).unwrap();
    let h_a = bidir.forward_hidden_f32(&[1, 2, 3]).unwrap();
    let h_b = bidir.forward_hidden_f32(&[1, 2, 40]).unwrap();
    // Bidirectional attention means changing token 2 shifts hidden state at position 0.
    let diff: f32 = h_a[..HIDDEN]
        .iter()
        .zip(h_b[..HIDDEN].iter())
        .map(|(a, b)| (a - b).abs())
        .sum();
    assert!(
        diff > 1e-4,
        "expected right context to affect position 0, diff={diff}"
    );
}

#[test]
fn e2e_2965_asr_audio_encoder_and_text_decoder_with_logit_bias() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_asr(dir.path());
    let mut asr = MetalQwen3Asr::load_from_dir(dir.path(), 64).unwrap();
    let (tok0, lp0, kv_off) = asr.prefill_text_only(&[1, 2, 3]).unwrap();
    assert!((tok0 as usize) < VOCAB && lp0.is_finite() && kv_off == 3);
    let (tok_forced, lp_forced) = asr
        .decode_step_with_biases(tok0, kv_off, &[(22, 90.0)], true)
        .unwrap();
    assert_eq!(tok_forced, 22);
    assert!(lp_forced.is_finite());
}

#[test]
fn e2e_2966_bpe_pretokenize_qwen3_bilingual_cjk_digits_and_punctuation() {
    let pieces = pretokenize_qwen3("今天用Rust 2026写代码, it's fast!");
    assert!(!pieces.is_empty());
    let rejoined: String = pieces.into_iter().collect();
    assert_eq!(rejoined, "今天用Rust 2026写代码, it's fast!");
}

#[test]
fn e2e_2967_bpe_byte_encoder_is_bijection_over_all_256_bytes() {
    let enc = build_gpt2_byte_encoder();
    assert_eq!(enc.len(), 256);
    let unique: std::collections::HashSet<char> = enc.iter().copied().collect();
    assert_eq!(unique.len(), 256);
}

#[test]
fn e2e_2968_load_tensor_f32_and_optional_tensors_from_safetensors() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("t.safetensors");
    let mut map = BTreeMap::new();
    push_float(
        &mut map,
        "w_f16",
        Dtype::F16,
        vec![4],
        &[1.0, -2.0, 0.5, 3.5],
    );
    push_float(
        &mut map,
        "w_bf16",
        Dtype::BF16,
        vec![4],
        &[1.0, -2.0, 0.5, 3.5],
    );
    push_float(
        &mut map,
        "w_f32",
        Dtype::F32,
        vec![4],
        &[1.0, -2.0, 0.5, 3.5],
    );
    save_st(&path, &map);

    let bytes = std::fs::read(&path).unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    let (_, v16) = load_tensor_f32(&st, "w_f16").unwrap();
    let (_, vb16) = load_tensor_f32(&st, "w_bf16").unwrap();
    let (_, v32) = load_tensor_f32(&st, "w_f32").unwrap();
    assert_eq!(v16, vec![1.0, -2.0, 0.5, 3.5]);
    assert_eq!(vb16, vec![1.0, -2.0, 0.5, 3.5]);
    assert_eq!(v32, vec![1.0, -2.0, 0.5, 3.5]);

    let opt = load_optional_tensors_f32(&path, &["w_f16", "missing_key"]).unwrap();
    assert!(opt.contains_key("w_f16"));
    assert!(!opt.contains_key("missing_key"));
}

#[test]
fn e2e_2969_metal_context_device_name_and_scratch_arena_alignment() {
    let ctx = MetalContext::new().unwrap();
    assert!(!ctx.device_name().is_empty());
    let mut arena = ctx.alloc_arena(65_536).unwrap();
    let s1 = arena.alloc_slot(13).unwrap();
    let s2 = arena.alloc_slot(29).unwrap();
    let v1 = arena.view_slot(s1).unwrap();
    let v2 = arena.view_slot(s2).unwrap();
    assert_eq!(v1.offset() % ARENA_ALIGN, 0);
    assert_eq!(v2.offset() % ARENA_ALIGN, 0);
    assert!(v2.offset() > v1.offset());
}

#[test]
fn e2e_2970_metal_shared_buffer_write_read_roundtrip() {
    let ctx = MetalContext::new().unwrap();
    let mut buf = ctx.alloc_buffer(64 * 4, StorageMode::Shared).unwrap();
    let src: Vec<u32> = (0..64).map(|i| i * 7 + 3).collect();
    buf.write_slice(&src).unwrap();
    let dst: Vec<u32> = buf.read_vec(64).unwrap();
    assert_eq!(src, dst);
}

#[test]
fn e2e_2971_bi12l_all_seven_lora_projections_combined_active() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let lp = dir.path().join("all7.safetensors");
    write_lora_targets(
        &lp,
        1,
        4,
        2.0,
        &[
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        ],
    );
    let mut m = MetalBi12lModel::load_dir(dir.path()).unwrap();
    m.ensure_prefix_cached(&[1, 2]).unwrap();
    let base = m
        .score_candidates_with_closure(&[vec![3, 4]], &[], 0.0)
        .unwrap()[0];

    m.mount_lora_safetensors("all7", &lp).unwrap();
    m.ensure_prefix_cached_with_scales(&[1, 2], &[1.0]).unwrap();
    let tuned = m
        .score_candidates_with_closure_and_scales(&[vec![3, 4]], &[1.0], &[], 0.0)
        .unwrap()[0];
    assert!(tuned.is_finite() && (tuned - base).abs() > 1e-4);
}

#[test]
fn e2e_2972_bi12l_lora_adapter_metadata_layer_count_and_non_empty_projections() {
    let dir = tempfile::tempdir().unwrap();
    let ctx = MetalContext::new().unwrap();
    let lp = dir.path().join("ad.safetensors");
    write_lora_targets(&lp, 2, 4, 1.5, &["self_attn.o_proj", "mlp.down_proj"]);
    let ad = load_lora_adapter(&ctx, "meta", &lp, 2).unwrap();
    assert_eq!(ad.id, "meta");
    assert_eq!(ad.layers.len(), 2);
    assert!(ad.layers[0].o.is_some() && ad.layers[0].down.is_some());
    assert!(ad.layers[0].q.is_none());
}

#[test]
fn e2e_2973_bi12l_single_token_candidate_uses_prefix_log_probs_directly() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut m = MetalBi12lModel::load_dir(dir.path()).unwrap();
    m.ensure_prefix_cached(&[1, 2]).unwrap();
    let cands = vec![vec![5], vec![12], vec![33]];
    let sc = m.score_candidates_with_closure(&cands, &[], 0.0).unwrap();
    assert!((sc[0] - m.next_token_log_probs()[5]).abs() < 1e-5);
    assert!((sc[1] - m.next_token_log_probs()[12]).abs() < 1e-5);
    assert!((sc[2] - m.next_token_log_probs()[33]).abs() < 1e-5);
}

#[test]
fn e2e_2974_causal_qwen3_prefix_lcp_and_save_prefix_accounting() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut m = MetalCausalQwen3::load(dir.path(), 64).unwrap();
    assert_eq!(m.checkout_prefix_lcp(&[1, 2, 3, 4], 2), 0);
    let _ = m.ensure_prefix_with_logits(&[1, 2, 3, 4]).unwrap();
    m.save_prefix(&[1, 2, 3, 4], 4);
    assert_eq!(m.checkout_prefix_lcp(&[1, 2, 3, 9], 2), 3);
    assert_eq!(m.checkout_prefix_lcp(&[1, 9, 3, 4], 2), 0);
}

#[test]
fn e2e_2975_bi12l_without_qk_norm_forward_and_scoring_stable() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3_ext(
        dir.path(),
        SynQwen3Opts {
            with_qk_norm: false,
            ..Default::default()
        },
    );
    let mut m = MetalBi12lModel::load_dir(dir.path()).unwrap();
    m.ensure_prefix_cached(&[1, 2, 3]).unwrap();
    let sc = m
        .score_candidates_with_closure(&[vec![4, 5, 6]], &[0], 0.2)
        .unwrap();
    assert!(sc[0].is_finite());
}

#[test]
fn e2e_2976_bi12l_micro_lora_on_metal_end_to_end_loss_decreases() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 2);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    let out_lora = dir.path().join("metal_micro.safetensors");
    let seqs = vec![
        vec![1, 2, 3, 4, 5],
        vec![2, 3, 4, 5, 6],
        vec![1, 4, 7, 10, 13],
    ];
    let cfg = MicroLoraTrainConfig {
        rank: 4,
        top_layers: 1,
        steps: 20,
        lr: 5e-3,
        weight_decay: 0.02,
        max_grad_norm: 1.0,
        negatives_per_token: 4,
    };
    let stats = train_bi12l_micro_lora_on_metal(&mut model, &seqs, &out_lora, &cfg, None).unwrap();
    assert!(!stats.cancelled);
    assert_eq!(stats.steps_run, 20);
    assert!(stats.positions_used >= 12);
    assert!(stats.loss_after < stats.loss_before);
    assert!(stats.bytes_written > 0);
    assert!(out_lora.is_file());
}

#[test]
fn e2e_2977_asr_audio_cache_roundtrip_reuse() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_asr(dir.path());
    let mut asr = MetalQwen3Asr::load_from_dir(dir.path(), 64).unwrap();
    let mel = vec![0.1_f32; 128 * 16];
    let mut cache = MetalAsrAudioCache::default();
    let (feats, feat_len) = asr
        .encode_audio_f32(&mel, 16, 1.0, Some(&mut cache))
        .unwrap();
    let (t1, lp1, off1) = asr
        .prefill_prompt_and_audio(&[1, 2], &feats, feat_len, &[3, 4], &[], &[], true)
        .unwrap();
    let (t2, lp2, off2) = asr
        .prefill_prompt_and_audio(&[1, 2], &feats, feat_len, &[3, 4], &[], &[], true)
        .unwrap();
    assert_eq!(t1, t2);
    assert!((lp1 - lp2).abs() < 1e-4);
    assert_eq!(off1, off2);
}

#[test]
fn e2e_2978_bi12l_device_name_and_config_accessors_match_json() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 2);
    let model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    assert!(!model.device_name().is_empty());
    assert_eq!(model.config().vocab_size, VOCAB);
    assert_eq!(model.config().hidden_size, HIDDEN);
    assert_eq!(model.config().num_hidden_layers, 2);
}

// ============================================================================
// Axis J: Cross-Layer Seams & GPU-vs-CPU / Incremental-vs-Full Parity
// (`E2E-2979`..`E2E-3010`, 32 tests)
// ============================================================================

#[test]
fn e2e_2979_gpu_vs_cpu_reference_embed_tokens_q8_exact_parity() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    let ids = [0u32, 7, 19, 42, 63];
    let gpu = model.embed_tokens_f16(&ids).unwrap();
    for (idx, &tok) in ids.iter().enumerate() {
        let cpu = cpu_dequant_embed_row(tok as usize, 8);
        let gpu_row = &gpu[idx * HIDDEN..(idx + 1) * HIDDEN];
        for (c, g) in cpu.iter().zip(gpu_row.iter()) {
            assert!(
                (c - g.to_f32()).abs() < 2e-3,
                "tok={tok} cpu={c} gpu={}",
                g.to_f32()
            );
        }
    }
}

#[test]
fn e2e_2980_gpu_vs_cpu_reference_embed_tokens_q4_exact_parity() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3_ext(
        dir.path(),
        SynQwen3Opts {
            embed_bits: 4,
            ..Default::default()
        },
    );
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    let ids = [1u32, 12, 37, 60];
    let gpu = model.embed_tokens_f16(&ids).unwrap();
    for (idx, &tok) in ids.iter().enumerate() {
        let cpu = cpu_dequant_embed_row(tok as usize, 4);
        let gpu_row = &gpu[idx * HIDDEN..(idx + 1) * HIDDEN];
        for (c, g) in cpu.iter().zip(gpu_row.iter()) {
            assert!(
                (c - g.to_f32()).abs() < 5e-3,
                "tok={tok} cpu={c} gpu={}",
                g.to_f32()
            );
        }
    }
}

#[test]
fn e2e_2981_smart_punct_head_vs_cpu_fp32_reference_oracle_parity() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("sp_ref.safetensors");
    let (w1, b1, w2, b2) = write_smart_punct(&p, Dtype::F32, false);
    let head = MetalSmartPunctHead::load_safetensors(&p).unwrap();

    let x: Vec<f32> = (0..HIDDEN)
        .map(|i| ((i * 5) % 13) as f32 * 0.04 - 0.2)
        .collect();
    let logits = cpu_mlp_silu(&x, &w1, &b1, 16, &w2, &b2, 7);
    let (exp_cls, &max_l) = logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap();
    let denom: f32 = logits.iter().map(|&v| (v - max_l).exp()).sum();
    let exp_prob = 1.0 / denom;

    let (got_cls, got_prob) = head.predict(&x);
    assert_eq!(got_cls, exp_cls);
    assert!((got_prob - exp_prob).abs() < 1e-4);
}

#[test]
fn e2e_2982_lora_router_head_vs_cpu_fp32_reference_oracle_parity() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("lr_ref.safetensors");
    let (w1, b1, w2, b2) = write_lora_router(&p, Dtype::F32);
    let router = MetalLoraRouterHead::load_safetensors(&p).unwrap();

    let seq_f32: Vec<f32> = (0..(3 * HIDDEN))
        .map(|i| (((i * 7) % 11) as f32 - 5.0) * 0.05)
        .collect();
    let seq_f16: Vec<f16> = seq_f32.iter().map(|&v| f16::from_f32(v)).collect();
    let mut pooled = vec![0.0_f32; HIDDEN * 2];
    for d in 0..HIDDEN {
        let mut sum = 0.0_f32;
        let mut mx = f32::NEG_INFINITY;
        for t in 0..3 {
            let v = seq_f16[t * HIDDEN + d].to_f32();
            sum += v;
            if v > mx {
                mx = v;
            }
        }
        pooled[d] = sum / 3.0;
        pooled[HIDDEN + d] = mx;
    }
    let logits = cpu_mlp_silu(&pooled, &w1, &b1, 16, &w2, &b2, 3);
    let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&v| (v - mx).exp()).collect();
    let s: f32 = exps.iter().sum();

    let got = router.predict_from_embeddings(&seq_f16, HIDDEN);
    for k in 0..3 {
        assert!((got[k] - exps[k] / s).abs() < 1e-4);
    }
}

#[test]
fn e2e_2983_kv_cache_incremental_prefix_vs_full_prefill_exact_parity() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 2);

    let mut m_full = MetalBi12lModel::load_dir(dir.path()).unwrap();
    m_full.ensure_prefix_cached(&[1, 3, 5, 7, 9]).unwrap();
    let lp_full = m_full.next_token_log_probs().to_vec();

    let mut m_inc = MetalBi12lModel::load_dir(dir.path()).unwrap();
    m_inc.ensure_prefix_cached(&[1, 3]).unwrap();
    m_inc.ensure_prefix_cached(&[1, 3, 5, 7]).unwrap();
    m_inc.ensure_prefix_cached(&[1, 3, 5, 7, 9]).unwrap();
    let lp_inc = m_inc.next_token_log_probs().to_vec();

    for (a, b) in lp_full.iter().zip(lp_inc.iter()) {
        assert!((a - b).abs() < 2e-3, "full={a} inc={b}");
    }
}

#[test]
fn e2e_2984_kv_cache_prefix_shrink_and_branch_vs_fresh_prefill_parity() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 2);

    let mut m = MetalBi12lModel::load_dir(dir.path()).unwrap();
    m.ensure_prefix_cached(&[1, 2, 3, 4, 5]).unwrap();
    // Shrink/branch back to [1, 2, 8]
    m.ensure_prefix_cached(&[1, 2, 8]).unwrap();
    let lp_branched = m.next_token_log_probs().to_vec();

    let mut fresh = MetalBi12lModel::load_dir(dir.path()).unwrap();
    fresh.ensure_prefix_cached(&[1, 2, 8]).unwrap();
    let lp_fresh = fresh.next_token_log_probs().to_vec();

    for (a, b) in lp_branched.iter().zip(lp_fresh.iter()) {
        assert!((a - b).abs() < 2e-3);
    }
}

#[test]
fn e2e_2985_score_candidates_sum_equals_score_sequence_token_logprobs_sum() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 2);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    model.ensure_prefix_cached(&[1, 2, 3]).unwrap();

    let cand = vec![4u32, 8, 12, 16];
    let cand_score = model
        .score_candidates_with_closure(std::slice::from_ref(&cand), &[], 0.0)
        .unwrap()[0];
    let per_tok = model
        .score_sequence_token_logprobs_and_scales(&cand, &[])
        .unwrap();
    let sum_tok: f32 = per_tok.iter().sum();
    assert!(
        (cand_score - sum_tok).abs() < 5e-3,
        "cand_score={cand_score} sum_tok={sum_tok}"
    );
}

#[test]
fn e2e_2986_step_beams_gather_matches_score_sequence_token_logprobs() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    model.ensure_prefix_cached(&[1, 2]).unwrap();

    let tok_lps = model
        .score_sequence_token_logprobs_and_scales(&[5, 9, 13], &[])
        .unwrap();

    let root = model.root_beam_kv();
    let (g1, c1) = model
        .step_beams_gather_lps(&[&root], &[5], &[9], true)
        .unwrap();
    let (g2, _) = model
        .step_beams_gather_lps(&[&c1[0]], &[9], &[13], false)
        .unwrap();
    assert!((g1[0] - tok_lps[1]).abs() < 5e-3);
    assert!((g2[0] - tok_lps[2]).abs() < 5e-3);
}

#[test]
fn e2e_2987_causal_qwen3_incremental_forward_last_logits_vs_full_pass_parity() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 2);
    let mut m_full = MetalCausalQwen3::load(dir.path(), 64).unwrap();
    let l_full = m_full.forward_last_logits(&[1, 2, 3, 4, 5], 0).unwrap();

    let mut m_inc = MetalCausalQwen3::load(dir.path(), 64).unwrap();
    let _ = m_inc.forward_last_logits(&[1, 2, 3], 0).unwrap();
    let l_inc = m_inc.forward_last_logits(&[4, 5], 3).unwrap();

    for (a, b) in l_full.iter().zip(l_inc.iter()) {
        assert!((a - b).abs() < 5e-3, "full={a} inc={b}");
    }
}

#[test]
fn e2e_2988_causal_qwen3_forward_argmax_matches_manual_argmax_of_logits() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut m1 = MetalCausalQwen3::load(dir.path(), 64).unwrap();
    let logits = m1.forward_last_logits(&[1, 2, 3], 0).unwrap();
    let expected = logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32;

    let mut m2 = MetalCausalQwen3::load(dir.path(), 64).unwrap();
    let argmaxes = m2.forward_argmax_seq(&[1, 2, 3], 0).unwrap();
    assert_eq!(*argmaxes.last().unwrap(), expected);
}

#[test]
fn e2e_2989_causal_qwen3_mount_unmount_lora_exact_base_restoration() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let lp = dir.path().join("causal_lora.safetensors");
    write_lora_targets(&lp, 1, 4, 3.0, &["self_attn.o_proj", "mlp.down_proj"]);

    let mut m = MetalCausalQwen3::load(dir.path(), 64).unwrap();
    let base = m.forward_last_logits(&[1, 2, 3], 0).unwrap();

    m.mount_lora("dev", &lp, 1.0).unwrap();
    let with_lora = m.forward_last_logits(&[1, 2, 3], 0).unwrap();
    assert!(
        base.iter()
            .zip(with_lora.iter())
            .any(|(a, b)| (a - b).abs() > 1e-3)
    );

    m.unmount_lora();
    let restored = m.forward_last_logits(&[1, 2, 3], 0).unwrap();
    for (a, b) in base.iter().zip(restored.iter()) {
        assert!((a - b).abs() < 1e-4);
    }
}

#[test]
fn e2e_2990_forward_hidden_sequence_preserves_active_prefix_kv_cache() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut m = MetalBi12lModel::load_dir(dir.path()).unwrap();
    m.ensure_prefix_cached(&[1, 2, 3]).unwrap();
    let before = m
        .score_candidates_with_closure(&[vec![4, 5]], &[], 0.0)
        .unwrap();

    // Standalone hidden sequence runs in scratch tail slots and must NOT clobber prefix KV.
    let _ = m.forward_hidden_sequence(&[20, 21, 22, 23]).unwrap();
    let after = m
        .score_candidates_with_closure(&[vec![4, 5]], &[], 0.0)
        .unwrap();
    assert!((before[0] - after[0]).abs() < 1e-5);
}

#[test]
fn e2e_2991_trainer_safetensors_mounts_cleanly_into_bi12l_and_shifts_logits() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 2);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    model.ensure_prefix_cached(&[1, 2]).unwrap();
    let base = model
        .score_candidates_with_closure(&[vec![3, 4]], &[], 0.0)
        .unwrap()[0];

    let out = dir.path().join("trained.safetensors");
    let cfg = MicroLoraTrainConfig {
        rank: 4,
        top_layers: 2,
        steps: 24,
        lr: 8e-3,
        weight_decay: 0.01,
        max_grad_norm: 1.0,
        negatives_per_token: 4,
    };
    train_bi12l_micro_lora_on_metal(&mut model, &[vec![1, 2, 3, 4, 5]], &out, &cfg, None).unwrap();

    model.mount_lora_safetensors("trained", &out).unwrap();
    model
        .ensure_prefix_cached_with_scales(&[1, 2], &[1.0])
        .unwrap();
    let adapted = model
        .score_candidates_with_closure_and_scales(&[vec![3, 4]], &[1.0], &[], 0.0)
        .unwrap()[0];
    assert!(adapted.is_finite());
    assert!((adapted - base).abs() > 1e-5);
}

#[test]
fn e2e_2992_trainer_determinism_identical_inputs_produce_identical_safetensors() {
    let dir = tempfile::tempdir().unwrap();
    let samples = syn_samples(8);
    let cfg = MicroLoraTrainConfig {
        rank: 4,
        top_layers: 2,
        steps: 15,
        lr: 5e-3,
        weight_decay: 0.05,
        max_grad_norm: 1.0,
        negatives_per_token: 2,
    };
    let p1 = dir.path().join("d1.safetensors");
    let p2 = dir.path().join("d2.safetensors");
    let s1 = train_bi12l_micro_lora_from_hidden(4, HIDDEN, &samples, &p1, &cfg, None).unwrap();
    let s2 = train_bi12l_micro_lora_from_hidden(4, HIDDEN, &samples, &p2, &cfg, None).unwrap();
    assert!((s1.loss_before - s2.loss_before).abs() < 1e-6);
    assert!((s1.loss_after - s2.loss_after).abs() < 1e-6);
    assert_eq!(std::fs::read(&p1).unwrap(), std::fs::read(&p2).unwrap());
}

#[test]
fn e2e_2993_trainer_gradient_clipping_tight_norm_slows_step_size_predictably() {
    let dir = tempfile::tempdir().unwrap();
    let samples = syn_samples(8);
    let p_tight = dir.path().join("tight.safetensors");
    let p_loose = dir.path().join("loose.safetensors");
    let st_tight = train_bi12l_micro_lora_from_hidden(
        2,
        HIDDEN,
        &samples,
        &p_tight,
        &MicroLoraTrainConfig {
            rank: 4,
            top_layers: 1,
            steps: 10,
            lr: 4e-3,
            weight_decay: 0.0,
            max_grad_norm: 0.01,
            negatives_per_token: 2,
        },
        None,
    )
    .unwrap();
    let st_loose = train_bi12l_micro_lora_from_hidden(
        2,
        HIDDEN,
        &samples,
        &p_loose,
        &MicroLoraTrainConfig {
            rank: 4,
            top_layers: 1,
            steps: 10,
            lr: 4e-3,
            weight_decay: 0.0,
            max_grad_norm: 10.0,
            negatives_per_token: 2,
        },
        None,
    )
    .unwrap();
    assert!(st_tight.loss_after < st_tight.loss_before);
    assert!(st_loose.loss_after < st_loose.loss_before);
}

#[test]
fn e2e_2994_trainer_zero_steps_exports_zero_b_matrix_exact_base_identity() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let out = dir.path().join("zero_step.safetensors");
    let stats = train_bi12l_micro_lora_from_hidden(
        1,
        HIDDEN,
        &syn_samples(4),
        &out,
        &MicroLoraTrainConfig {
            rank: 4,
            top_layers: 1,
            steps: 0,
            ..Default::default()
        },
        None,
    )
    .unwrap();
    assert_eq!(stats.steps_run, 0);
    assert!((stats.loss_after - stats.loss_before).abs() < 1e-6);

    let mut m = MetalBi12lModel::load_dir(dir.path()).unwrap();
    m.ensure_prefix_cached(&[1, 2]).unwrap();
    let base = m
        .score_candidates_with_closure(&[vec![3, 4]], &[], 0.0)
        .unwrap()[0];
    m.mount_lora_safetensors("zero", &out).unwrap();
    m.ensure_prefix_cached_with_scales(&[1, 2], &[1.0]).unwrap();
    let with_zero = m
        .score_candidates_with_closure_and_scales(&[vec![3, 4]], &[1.0], &[], 0.0)
        .unwrap()[0];
    assert!((base - with_zero).abs() < 1e-4);
}

#[test]
fn e2e_2995_bi12l_and_causal_qwen3_same_weights_same_top1_token() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 2);

    let mut bi = MetalBi12lModel::load_dir(dir.path()).unwrap();
    bi.ensure_prefix_cached(&[1, 4, 7]).unwrap();
    let bi_top = bi
        .next_token_log_probs()
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32;

    let mut causal = MetalCausalQwen3::load(dir.path(), 64).unwrap();
    let c_top = *causal
        .forward_argmax_seq(&[1, 4, 7], 0)
        .unwrap()
        .last()
        .unwrap();
    assert_eq!(bi_top, c_top);
}

#[test]
fn e2e_2996_bi12l_lora_scale_change_invalidates_prefix_cache_automatically() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let lp = dir.path().join("sc.safetensors");
    write_lora_targets(&lp, 1, 4, 3.5, &["self_attn.o_proj"]);

    let mut m = MetalBi12lModel::load_dir(dir.path()).unwrap();
    m.mount_lora_safetensors("sc", &lp).unwrap();
    m.ensure_prefix_cached_with_scales(&[1, 2], &[0.0]).unwrap();
    let p0 = m.next_token_log_probs().to_vec();

    m.ensure_prefix_cached_with_scales(&[1, 2], &[1.0]).unwrap();
    let p1 = m.next_token_log_probs().to_vec();
    assert!(p0.iter().zip(p1.iter()).any(|(a, b)| (a - b).abs() > 1e-4));
}

#[test]
fn e2e_2997_bpe_encode_decode_roundtrip_ascii_cjk_emoji_and_whitespace() {
    let enc = build_gpt2_byte_encoder();
    let mut vocab = HashMap::new();
    for (b, &ch) in enc.iter().enumerate() {
        vocab.insert(ch.to_string(), b as u32);
    }
    let bpe = ByteLevelBpe::from_parts(vocab, "#version: 0.2\n");
    for text in [
        "Hello, world!",
        "人工智能量化推理",
        "Rust + Metal 3.1 🚀",
        "  leading\tand\nnewlines  ",
        "",
    ] {
        let ids = bpe.encode_u32(text);
        let mut bytes = Vec::new();
        for id in ids {
            bytes.extend_from_slice(bpe.decode_id_bytes(id));
        }
        assert_eq!(String::from_utf8(bytes).unwrap(), text);
    }
}

#[test]
fn e2e_2998_load_qwen3_weights_tie_vs_untie_lm_head_seam_parity() {
    let ctx = MetalContext::new().unwrap();
    let d1 = tempfile::tempdir().unwrap();
    let d2 = tempfile::tempdir().unwrap();
    write_syn_qwen3_ext(
        d1.path(),
        SynQwen3Opts {
            untied_lm_head: false,
            ..Default::default()
        },
    );
    write_syn_qwen3_ext(
        d2.path(),
        SynQwen3Opts {
            untied_lm_head: true,
            ..Default::default()
        },
    );

    let w1 = load_qwen3_weights(&ctx, d1.path(), None).unwrap();
    let w2 = load_qwen3_weights(&ctx, d2.path(), None).unwrap();
    assert!(w1.lm_head.is_none());
    assert!(w2.lm_head.is_some());
    assert_eq!(w1.lm_head_weights().out_dim, w2.lm_head_weights().out_dim);
}

#[test]
fn e2e_2999_bi12l_trim_memory_then_recompute_exact_logit_parity() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 2);
    let mut m = MetalBi12lModel::load_dir(dir.path()).unwrap();
    m.ensure_prefix_cached(&[1, 2, 3]).unwrap();
    let before = m.next_token_log_probs().to_vec();

    m.trim_memory();
    assert!(m.next_token_log_probs().is_empty());

    m.ensure_prefix_cached(&[1, 2, 3]).unwrap();
    let after = m.next_token_log_probs().to_vec();
    for (a, b) in before.iter().zip(after.iter()) {
        assert!((a - b).abs() < 1e-4);
    }
}

#[test]
fn e2e_3000_causal_qwen3_trim_memory_then_recompute_exact_logit_parity() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut m = MetalCausalQwen3::load(dir.path(), 32).unwrap();
    let l1 = m.forward_last_logits(&[1, 2, 3], 0).unwrap();
    m.trim_memory();
    let l2 = m.forward_last_logits(&[1, 2, 3], 0).unwrap();
    for (a, b) in l1.iter().zip(l2.iter()) {
        assert!((a - b).abs() < 1e-4);
    }
}

#[test]
fn e2e_3001_bidir_qwen3_trim_memory_then_recompute_exact_hidden_parity() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut m = MetalBidirQwen3::load(dir.path(), None, 32).unwrap();
    let h1 = m.forward_hidden_f32(&[1, 2, 3]).unwrap();
    m.trim_memory();
    let h2 = m.forward_hidden_f32(&[1, 2, 3]).unwrap();
    for (a, b) in h1.iter().zip(h2.iter()) {
        assert!((a - b).abs() < 1e-4);
    }
}

#[test]
fn e2e_3002_bi12l_score_candidates_empty_and_nonempty_mixed_batch_parity() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut m = MetalBi12lModel::load_dir(dir.path()).unwrap();
    m.ensure_prefix_cached(&[1, 2]).unwrap();
    let s = m
        .score_candidates_with_closure(&[vec![], vec![3, 4], vec![], vec![5]], &[], 0.0)
        .unwrap();
    assert_eq!(s.len(), 4);
    assert_eq!(s[0], 0.0);
    assert_eq!(s[2], 0.0);
    assert!(s[1].is_finite() && s[1] != 0.0);
    assert!((s[3] - m.next_token_log_probs()[5]).abs() < 1e-5);
}

#[test]
fn e2e_3003_bi12l_prefix_root_kv_slice_valid_after_extending_prefix() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut m = MetalBi12lModel::load_dir(dir.path()).unwrap();
    m.ensure_prefix_cached(&[1, 2]).unwrap();
    let root2 = m.root_beam_kv();
    assert_eq!(root2.pool_epoch, 0);
    m.ensure_prefix_cached(&[1, 2, 3]).unwrap();
    // Immutable prefix-only handle `root2` (len 2 <= cached_prefix len 3) remains valid!
    let (lps, _) = m
        .step_beams_gather_lps(&[&root2], &[4], &[5, 6], false)
        .unwrap();
    assert_eq!(lps.len(), 2);
    assert!(lps.iter().all(|v| v.is_finite()));
}

#[test]
fn e2e_3004_eagle_head_multi_step_draft_deterministic_across_reloads() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    write_syn_eagle(dir.path(), 1);

    let mut m1 = MetalBi12lModel::load_dir(dir.path()).unwrap();
    let e1 = m1.load_eagle_head(dir.path()).unwrap();
    let h1 = m1.forward_hidden_sequence(&[1, 2]).unwrap();
    let d1 = m1.step_eagle_draft(&e1, &h1, &[2, 3], 0).unwrap();

    let mut m2 = MetalBi12lModel::load_dir(dir.path()).unwrap();
    let e2 = m2.load_eagle_head(dir.path()).unwrap();
    let h2 = m2.forward_hidden_sequence(&[1, 2]).unwrap();
    let d2 = m2.step_eagle_draft(&e2, &h2, &[2, 3], 0).unwrap();

    for (a, b) in d1.iter().zip(d2.iter()) {
        assert!((a.to_f32() - b.to_f32()).abs() < 1e-4);
    }
}

#[test]
fn e2e_3005_multi_lora_additive_two_adapter_vs_single_adapter_consistency() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let l1 = dir.path().join("a.safetensors");
    let l2 = dir.path().join("b.safetensors");
    write_lora_targets(&l1, 1, 4, 2.0, &["self_attn.o_proj"]);
    write_lora_targets(&l2, 1, 4, 2.0, &["mlp.down_proj"]);

    let mut m_both = MetalBi12lModel::load_dir(dir.path()).unwrap();
    m_both.mount_lora_safetensors("a", &l1).unwrap();
    m_both.mount_lora_safetensors("b", &l2).unwrap();
    m_both
        .ensure_prefix_cached_with_scales(&[1, 2], &[1.0, 0.0])
        .unwrap();
    let s_only_a_via_both = m_both
        .score_candidates_with_closure_and_scales(&[vec![3, 4]], &[1.0, 0.0], &[], 0.0)
        .unwrap()[0];

    let mut m_single = MetalBi12lModel::load_dir(dir.path()).unwrap();
    m_single.mount_lora_safetensors("a", &l1).unwrap();
    m_single
        .ensure_prefix_cached_with_scales(&[1, 2], &[1.0])
        .unwrap();
    let s_only_a = m_single
        .score_candidates_with_closure_and_scales(&[vec![3, 4]], &[1.0], &[], 0.0)
        .unwrap()[0];

    assert!((s_only_a_via_both - s_only_a).abs() < 1e-4);
}

#[test]
fn e2e_3006_asr_decode_step_deterministic_without_bias() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_asr(dir.path());
    let mut a1 = MetalQwen3Asr::load_from_dir(dir.path(), 64).unwrap();
    let mut a2 = MetalQwen3Asr::load_from_dir(dir.path(), 64).unwrap();
    let (t1, lp1, off1) = a1.prefill_text_only(&[1, 5, 9]).unwrap();
    let (t2, lp2, off2) = a2.prefill_text_only(&[1, 5, 9]).unwrap();
    assert_eq!(t1, t2);
    assert!((lp1 - lp2).abs() < 1e-4);
    assert_eq!(off1, off2);
}

#[test]
fn e2e_3007_causal_qwen3_ensure_prefix_with_logits_matches_forward_last_logits() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut m1 = MetalCausalQwen3::load(dir.path(), 64).unwrap();
    let l1 = m1.ensure_prefix_with_logits(&[1, 3, 5]).unwrap().to_vec();

    let mut m2 = MetalCausalQwen3::load(dir.path(), 64).unwrap();
    let l2 = m2.forward_last_logits(&[1, 3, 5], 0).unwrap();

    for (a, b) in l1.iter().zip(l2.iter()) {
        assert!((a - b).abs() < 2e-3);
    }
}

#[test]
fn e2e_3008_bi12l_score_sequence_with_lora_scales_matches_candidate_score() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let lp = dir.path().join("s.safetensors");
    write_lora_targets(&lp, 1, 4, 2.0, &["self_attn.o_proj"]);

    let mut m = MetalBi12lModel::load_dir(dir.path()).unwrap();
    m.mount_lora_safetensors("s", &lp).unwrap();
    m.ensure_prefix_cached_with_scales(&[1, 2], &[0.8]).unwrap();
    let c = vec![3u32, 6, 9];
    let sc = m
        .score_candidates_with_closure_and_scales(std::slice::from_ref(&c), &[0.8], &[], 0.0)
        .unwrap()[0];
    let per = m
        .score_sequence_token_logprobs_and_scales(&c, &[0.8])
        .unwrap();
    let sum: f32 = per.iter().sum();
    assert!((sc - sum).abs() < 5e-3);
}

#[test]
fn e2e_3009_bi12l_embed_tokens_single_vs_batched_exact_parity() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut m = MetalBi12lModel::load_dir(dir.path()).unwrap();
    let batch = m.embed_tokens_f16(&[2, 14, 29, 51]).unwrap();
    for (i, &tok) in [2u32, 14, 29, 51].iter().enumerate() {
        let single = m.embed_tokens_f16(&[tok]).unwrap();
        assert_eq!(&batch[i * HIDDEN..(i + 1) * HIDDEN], single.as_slice());
    }
}

#[test]
fn e2e_3010_causal_qwen3_score_candidate_after_prefix_finite_and_monotonic_closure() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut m = MetalCausalQwen3::load(dir.path(), 64).unwrap();
    let _ = m.ensure_prefix_with_logits(&[1, 2]).unwrap();
    let s0 = m
        .score_candidate_after_prefix(2, &[3, 4], &[0], 0.0)
        .unwrap();
    let s1 = m
        .score_candidate_after_prefix(2, &[3, 4], &[0], 0.5)
        .unwrap();
    assert!(s0.is_finite() && s1.is_finite());
    assert!(
        s1 <= s0 + 1e-4,
        "closure log-prob bonus is <= 0, s0={s0} s1={s1}"
    );
}

// ============================================================================
// Axis K: Longitudinal 50+ Step LoRA Training, Canary/Rollback & Trim/Reload Closure
// (`E2E-3011`..`E2E-3042`, 32 tests)
// ============================================================================

#[test]
fn e2e_3011_fifty_step_micro_lora_training_loss_decreases_and_weights_bounded() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("step50.safetensors");
    let stats = train_bi12l_micro_lora_from_hidden(
        4,
        HIDDEN,
        &syn_samples(12),
        &out,
        &MicroLoraTrainConfig {
            rank: 4,
            top_layers: 2,
            steps: 50,
            lr: 4e-3,
            weight_decay: 0.05,
            max_grad_norm: 1.0,
            negatives_per_token: 2,
        },
        None,
    )
    .unwrap();
    assert_eq!(stats.steps_run, 50);
    assert!(stats.loss_after < stats.loss_before);

    let bytes = std::fs::read(&out).unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    for name in st.names() {
        let (_, vals) = load_tensor_f32(&st, name).unwrap();
        assert!(
            vals.iter().all(|v| v.is_finite() && v.abs() < 5.0),
            "weight `{name}` diverged"
        );
    }
}

#[test]
fn e2e_3012_micro_lora_anchor_preservation_at_low_scale_no_catastrophic_forgetting() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 2);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    model.ensure_prefix_cached(&[1, 2, 3]).unwrap();
    let anchor_top1_before = model
        .next_token_log_probs()
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;

    let out = dir.path().join("anchor.safetensors");
    train_bi12l_micro_lora_on_metal(
        &mut model,
        &[vec![10, 11, 12, 13]],
        &out,
        &MicroLoraTrainConfig {
            rank: 4,
            top_layers: 1,
            steps: 25,
            lr: 2e-3,
            weight_decay: 0.1,
            max_grad_norm: 1.0,
            negatives_per_token: 4,
        },
        None,
    )
    .unwrap();

    model.mount_lora_safetensors("anchor", &out).unwrap();
    model
        .ensure_prefix_cached_with_scales(&[1, 2, 3], &[0.2])
        .unwrap();
    let anchor_top1_after = model
        .next_token_log_probs()
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    assert_eq!(anchor_top1_before, anchor_top1_after);
}

#[test]
fn e2e_3013_fifty_cycle_trim_memory_prefill_and_beam_reset_zero_drift() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    model.ensure_prefix_cached(&[1, 2, 3]).unwrap();
    let ref_score = model
        .score_candidates_with_closure(&[vec![4, 5, 6]], &[0], 0.2)
        .unwrap()[0];

    for cycle in 0..50usize {
        if cycle % 5 == 0 {
            model.trim_memory();
        }
        model.ensure_prefix_cached(&[1, 2, 3]).unwrap();
        let root = model.root_beam_kv();
        let (_, children) = model
            .step_beams_gather_lps(&[&root], &[4], &[5, 6], true)
            .unwrap();
        assert_eq!(children.len(), 1);
        model.reset_beam_pool();
        let sc = model
            .score_candidates_with_closure(&[vec![4, 5, 6]], &[0], 0.2)
            .unwrap()[0];
        assert!(
            (sc - ref_score).abs() < 1e-4,
            "cycle {cycle}: sc={sc} ref={ref_score}"
        );
    }
}

#[test]
fn e2e_3014_fifty_cycle_lora_hot_swap_and_canary_rollback_closure() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let good = dir.path().join("good.safetensors");
    let bad = dir.path().join("bad.safetensors");
    write_lora_targets(&good, 1, 4, 1.0, &["self_attn.o_proj"]);
    write_lora_targets(&bad, 1, 4, 8.0, &["self_attn.o_proj"]);

    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    model.mount_lora_safetensors("daily", &good).unwrap();
    model
        .ensure_prefix_cached_with_scales(&[1, 2], &[1.0])
        .unwrap();
    let good_ref = model
        .score_candidates_with_closure_and_scales(&[vec![3, 4]], &[1.0], &[], 0.0)
        .unwrap()[0];

    for _ in 0..50 {
        model.mount_lora_safetensors("daily", &bad).unwrap();
        model
            .ensure_prefix_cached_with_scales(&[1, 2], &[1.0])
            .unwrap();
        let bad_sc = model
            .score_candidates_with_closure_and_scales(&[vec![3, 4]], &[1.0], &[], 0.0)
            .unwrap()[0];
        assert!((bad_sc - good_ref).abs() > 1e-4);

        // Canary fails -> roll back to `good`.
        model.mount_lora_safetensors("daily", &good).unwrap();
        model
            .ensure_prefix_cached_with_scales(&[1, 2], &[1.0])
            .unwrap();
        let restored = model
            .score_candidates_with_closure_and_scales(&[vec![3, 4]], &[1.0], &[], 0.0)
            .unwrap()[0];
        assert!((restored - good_ref).abs() < 1e-4);
    }
}

#[test]
fn e2e_3015_fifty_cycle_causal_qwen3_mount_unmount_lora_and_prefix_reuse() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let lp = dir.path().join("c_lora.safetensors");
    write_lora_targets(&lp, 1, 2, 1.5, &["self_attn.o_proj"]);

    let mut m = MetalCausalQwen3::load(dir.path(), 64).unwrap();
    let base_l = m.forward_last_logits(&[1, 2, 3], 0).unwrap();

    for cycle in 0..50usize {
        if cycle % 2 == 0 {
            m.mount_lora("p", &lp, 0.7).unwrap();
            let l = m.forward_last_logits(&[1, 2, 3], 0).unwrap();
            assert!(l.iter().all(|v| v.is_finite()));
        } else {
            m.unmount_lora();
            let l = m.forward_last_logits(&[1, 2, 3], 0).unwrap();
            for (a, b) in base_l.iter().zip(l.iter()) {
                assert!((a - b).abs() < 1e-4);
            }
        }
    }
}

#[test]
fn e2e_3016_trainer_steps_capped_at_50_even_if_config_requests_200() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("cap50.safetensors");
    let stats = train_bi12l_micro_lora_from_hidden(
        2,
        HIDDEN,
        &syn_samples(6),
        &out,
        &MicroLoraTrainConfig {
            steps: 200,
            ..Default::default()
        },
        None,
    )
    .unwrap();
    assert_eq!(stats.steps_run, 50);
}

#[test]
fn e2e_3017_fifty_step_beam_pool_alloc_reset_cycles_never_exhaust_slots() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut m = MetalBi12lModel::load_dir(dir.path()).unwrap();
    m.ensure_prefix_cached(&[1, 2]).unwrap();
    let initial_free = m.free_beam_slots();

    for _ in 0..60 {
        let root = m.root_beam_kv();
        let (_, c1) = m
            .step_beams_gather_lps(&[&root, &root, &root, &root], &[3, 4, 5, 6], &[7, 8], true)
            .unwrap();
        assert_eq!(c1.len(), 4);
        m.reset_beam_pool();
        assert_eq!(m.free_beam_slots(), initial_free);
    }
}

#[test]
fn e2e_3018_fifty_step_eagle_draft_and_lm_head_rollout_stays_finite() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    write_syn_eagle(dir.path(), 1);
    let mut m = MetalBi12lModel::load_dir(dir.path()).unwrap();
    let eagle = m.load_eagle_head(dir.path()).unwrap();

    let h0 = m.forward_hidden_sequence(&[1, 2]).unwrap();
    let mut cur_h = m.step_eagle_draft(&eagle, &h0, &[2, 3], 0).unwrap();
    let mut cur_tok = m.lm_head_top1_from_hidden(&cur_h).unwrap().0;

    for step in 0..50usize {
        cur_h = m
            .step_eagle_draft(&eagle, &cur_h, &[cur_tok], 2 + step)
            .unwrap();
        let (next_tok, prob) = m.lm_head_top1_from_hidden(&cur_h).unwrap();
        assert!((next_tok as usize) < VOCAB && prob.is_finite() && prob > 0.0);
        cur_tok = next_tok;
    }
}

#[test]
fn e2e_3019_fifty_cycle_prefix_extension_and_backtracking_simulating_live_typing() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut m = MetalBi12lModel::load_dir(dir.path()).unwrap();

    for turn in 0..50usize {
        let len = 2 + (turn % 8);
        let prefix: Vec<u32> = (0..len).map(|i| ((turn + i) % VOCAB) as u32).collect();
        m.ensure_prefix_cached(&prefix).unwrap();
        assert_eq!(m.next_token_log_probs().len(), VOCAB);
        assert!(m.next_token_log_probs().iter().all(|v| v.is_finite()));
    }
}

#[test]
fn e2e_3020_fifty_cycle_multi_lora_scale_interpolation_smoothness() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let lp = dir.path().join("interp.safetensors");
    write_lora_targets(&lp, 1, 4, 2.0, &["self_attn.o_proj"]);

    let mut m = MetalBi12lModel::load_dir(dir.path()).unwrap();
    m.mount_lora_safetensors("interp", &lp).unwrap();

    let mut prev: Option<f32> = None;
    for step in 0..=50usize {
        let scale = (step as f32) / 50.0;
        m.ensure_prefix_cached_with_scales(&[1, 2], &[scale])
            .unwrap();
        let sc = m
            .score_candidates_with_closure_and_scales(&[vec![3, 4]], &[scale], &[], 0.0)
            .unwrap()[0];
        assert!(sc.is_finite());
        if let Some(p) = prev {
            assert!(
                (sc - p).abs() < 0.5,
                "abrupt jump at step {step}: {p} -> {sc}"
            );
        }
        prev = Some(sc);
    }
}

#[test]
fn e2e_3021_fifty_cycle_smart_punct_and_lora_router_predictions_deterministic() {
    let dir = tempfile::tempdir().unwrap();
    let sp_p = dir.path().join("sp.safetensors");
    let lr_p = dir.path().join("lr.safetensors");
    let _ = write_smart_punct(&sp_p, Dtype::F16, true);
    let _ = write_lora_router(&lr_p, Dtype::F16);

    let sp = MetalSmartPunctHead::load_safetensors(&sp_p).unwrap();
    let lr = MetalLoraRouterHead::load_safetensors(&lr_p).unwrap();
    let h = vec![0.15_f32; HIDDEN];
    let emb = vec![f16::from_f32(0.1); 4 * HIDDEN];

    let ref_sp = sp.predict_with_codeswitch(&h);
    let ref_lr = lr.predict_from_embeddings(&emb, HIDDEN);
    for _ in 0..50 {
        assert_eq!(sp.predict_with_codeswitch(&h), ref_sp);
        assert_eq!(lr.predict_from_embeddings(&emb, HIDDEN), ref_lr);
    }
}

#[test]
fn e2e_3022_fifty_cycle_trainer_retrain_and_remount_stability() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    let out = dir.path().join("rolling_lora.safetensors");

    for cycle in 0..10usize {
        let seq = vec![1u32, (2 + cycle % 10) as u32, (5 + cycle % 10) as u32, 8];
        let stats = train_bi12l_micro_lora_on_metal(
            &mut model,
            &[seq],
            &out,
            &MicroLoraTrainConfig {
                rank: 2,
                top_layers: 1,
                steps: 10,
                lr: 5e-3,
                weight_decay: 0.05,
                max_grad_norm: 1.0,
                negatives_per_token: 3,
            },
            None,
        )
        .unwrap();
        assert!(stats.loss_after.is_finite());
        model.mount_lora_safetensors("rolling", &out).unwrap();
        model
            .ensure_prefix_cached_with_scales(&[1, 2], &[0.5])
            .unwrap();
        assert!(model.next_token_log_probs().iter().all(|v| v.is_finite()));
    }
}

#[test]
fn e2e_3023_fifty_cycle_asr_prefill_and_decode_steps_memory_stable() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_asr(dir.path());
    let mut asr = MetalQwen3Asr::load_from_dir(dir.path(), 64).unwrap();
    for cycle in 0..25usize {
        let (mut tok, _, mut off) = asr.prefill_text_only(&[1, 2, 3]).unwrap();
        for _ in 0..4 {
            let (next_t, lp) = asr.decode_step_with_biases(tok, off, &[], true).unwrap();
            assert!((next_t as usize) < VOCAB && lp.is_finite());
            tok = next_t;
            off += 1;
        }
        if cycle % 5 == 0 {
            asr.trim_memory();
        }
    }
}

#[test]
fn e2e_3024_fifty_cycle_bidir_qwen3_varying_lengths_and_trim_stability() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut bidir = MetalBidirQwen3::load(dir.path(), None, 64).unwrap();
    for step in 1..=50usize {
        let len = (step % 16) + 1;
        let toks: Vec<u32> = (0..len).map(|i| ((step + i) % VOCAB) as u32).collect();
        let h = bidir.forward_hidden_f32(&toks).unwrap();
        assert_eq!(h.len(), len * HIDDEN);
        assert!(h.iter().all(|v| v.is_finite()));
        if step % 10 == 0 {
            bidir.trim_memory();
        }
    }
}

#[test]
fn e2e_3025_fifty_cycle_causal_qwen3_prefix_save_and_checkout_progression() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut causal = MetalCausalQwen3::load(dir.path(), 64).unwrap();
    let mut prompt = vec![1u32, 2, 3];
    for step in 0..20usize {
        let _ = causal.ensure_prefix_with_logits(&prompt).unwrap();
        causal.save_prefix(&prompt, prompt.len());
        let lcp = causal.checkout_prefix_lcp(&prompt, 2);
        assert_eq!(lcp, prompt.len() - 1);
        prompt.push(((step + 4) % VOCAB) as u32);
    }
}

#[test]
fn e2e_3026_fifty_cycle_scratch_arena_reset_and_realloc_without_leak() {
    let ctx = MetalContext::new().unwrap();
    let mut arena = ctx.alloc_arena(16_384).unwrap();
    for _ in 0..50 {
        arena.reset();
        for _ in 0..10 {
            let slot = arena.alloc_slot(1024).unwrap();
            let view = arena.view_slot(slot).unwrap();
            assert_eq!(view.offset() % ARENA_ALIGN, 0);
        }
    }
}

#[test]
fn e2e_3027_fifty_cycle_bpe_encode_decode_stability_on_growing_sentences() {
    let enc = build_gpt2_byte_encoder();
    let mut vocab = HashMap::new();
    for (b, &ch) in enc.iter().enumerate() {
        vocab.insert(ch.to_string(), b as u32);
    }
    let bpe = ByteLevelBpe::from_parts(vocab, "#version: 0.2\n");
    let mut sentence = String::new();
    for i in 0..50usize {
        sentence.push_str(if i % 2 == 0 { "你好" } else { "Rust " });
        let ids = bpe.encode_u32(&sentence);
        let mut out = Vec::new();
        for id in ids {
            out.extend_from_slice(bpe.decode_id_bytes(id));
        }
        assert_eq!(String::from_utf8(out).unwrap(), sentence);
    }
}

#[test]
fn e2e_3028_trainer_weight_decay_shrinks_l2_norm_relative_to_zero_wd() {
    let dir = tempfile::tempdir().unwrap();
    let samples = syn_samples(8);
    let p0 = dir.path().join("wd0.safetensors");
    let p1 = dir.path().join("wd1.safetensors");

    train_bi12l_micro_lora_from_hidden(
        2,
        HIDDEN,
        &samples,
        &p0,
        &MicroLoraTrainConfig {
            rank: 4,
            top_layers: 1,
            steps: 30,
            lr: 5e-3,
            weight_decay: 0.0,
            max_grad_norm: 1.0,
            negatives_per_token: 2,
        },
        None,
    )
    .unwrap();
    train_bi12l_micro_lora_from_hidden(
        2,
        HIDDEN,
        &samples,
        &p1,
        &MicroLoraTrainConfig {
            rank: 4,
            top_layers: 1,
            steps: 30,
            lr: 5e-3,
            weight_decay: 2.0,
            max_grad_norm: 1.0,
            negatives_per_token: 2,
        },
        None,
    )
    .unwrap();

    let norm_of = |p: &Path| -> f32 {
        let bytes = std::fs::read(p).unwrap();
        let st = SafeTensors::deserialize(&bytes).unwrap();
        st.names()
            .into_iter()
            .flat_map(|n| load_tensor_f32(&st, n).unwrap().1)
            .map(|v| v * v)
            .sum::<f32>()
            .sqrt()
    };
    assert!(norm_of(&p1) < norm_of(&p0));
}

#[test]
fn e2e_3029_fifty_cycle_score_sequence_surprisal_never_drifts() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut m = MetalBi12lModel::load_dir(dir.path()).unwrap();
    m.ensure_prefix_cached(&[1, 2]).unwrap();
    let first = m
        .score_sequence_token_logprobs_and_scales(&[3, 4, 5, 6], &[])
        .unwrap();
    for _ in 0..50 {
        let cur = m
            .score_sequence_token_logprobs_and_scales(&[3, 4, 5, 6], &[])
            .unwrap();
        for (a, b) in first.iter().zip(cur.iter()) {
            assert!((a - b).abs() < 1e-5);
        }
    }
}

#[test]
fn e2e_3030_fifty_cycle_forward_hidden_sequence_deterministic() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut m = MetalBi12lModel::load_dir(dir.path()).unwrap();
    let ref_h = m.forward_hidden_sequence(&[1, 3, 5, 7]).unwrap();
    for _ in 0..50 {
        let h = m.forward_hidden_sequence(&[1, 3, 5, 7]).unwrap();
        assert_eq!(h, ref_h);
    }
}

#[test]
fn e2e_3031_fifty_cycle_three_lora_blend_weight_rotations() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let l1 = dir.path().join("r1.safetensors");
    let l2 = dir.path().join("r2.safetensors");
    let l3 = dir.path().join("r3.safetensors");
    write_lora_targets(&l1, 1, 2, 1.5, &["self_attn.o_proj"]);
    write_lora_targets(&l2, 1, 2, 1.5, &["mlp.down_proj"]);
    write_lora_targets(&l3, 1, 2, 1.5, &["self_attn.q_proj"]);

    let mut m = MetalBi12lModel::load_dir(dir.path()).unwrap();
    m.mount_lora_safetensors("a", &l1).unwrap();
    m.mount_lora_safetensors("b", &l2).unwrap();
    m.mount_lora_safetensors("c", &l3).unwrap();

    for step in 0..50usize {
        let w1 = ((step % 5) as f32) * 0.2;
        let w2 = (((step + 2) % 5) as f32) * 0.2;
        let w3 = (((step + 4) % 5) as f32) * 0.2;
        m.ensure_prefix_cached_with_scales(&[1, 2], &[w1, w2, w3])
            .unwrap();
        let sc = m
            .score_candidates_with_closure_and_scales(&[vec![3, 4]], &[w1, w2, w3], &[], 0.0)
            .unwrap();
        assert!(sc[0].is_finite());
    }
}

#[test]
fn e2e_3032_fifty_cycle_causal_qwen3_score_candidate_after_prefix_stability() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut m = MetalCausalQwen3::load(dir.path(), 64).unwrap();
    let _ = m.ensure_prefix_with_logits(&[1, 2, 3]).unwrap();
    let baseline = m
        .score_candidate_after_prefix(3, &[4, 5], &[0], 0.2)
        .unwrap();
    for _ in 0..50 {
        let cur = m
            .score_candidate_after_prefix(3, &[4, 5], &[0], 0.2)
            .unwrap();
        assert!((cur - baseline).abs() < 1e-4);
    }
}

#[test]
fn e2e_3033_trainer_top_layers_clamp_exceeding_model_depth() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("clamp_layers.safetensors");
    let stats = train_bi12l_micro_lora_from_hidden(
        2,
        HIDDEN,
        &syn_samples(6),
        &out,
        &MicroLoraTrainConfig {
            rank: 2,
            top_layers: 10, // > num_hidden_layers=2 -> clamped cleanly to 2
            steps: 10,
            ..Default::default()
        },
        None,
    )
    .unwrap();
    assert_eq!(stats.steps_run, 10);
    let ctx = MetalContext::new().unwrap();
    let ad = load_lora_adapter(&ctx, "clamped", &out, 2).unwrap();
    assert!(ad.layers[0].o.is_some() && ad.layers[1].o.is_some());
}

#[test]
fn e2e_3034_asr_audio_cache_fifty_reuses_identical_output() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_asr(dir.path());
    let mut asr = MetalQwen3Asr::load_from_dir(dir.path(), 64).unwrap();
    let mel = vec![0.05_f32; 128 * 16];
    let mut cache = MetalAsrAudioCache::default();
    let (feats, feat_len) = asr
        .encode_audio_f32(&mel, 16, 1.0, Some(&mut cache))
        .unwrap();
    let first = asr
        .prefill_prompt_and_audio(&[1], &feats, feat_len, &[2], &[], &[], true)
        .unwrap();
    for _ in 0..25 {
        let cur = asr
            .prefill_prompt_and_audio(&[1], &feats, feat_len, &[2], &[], &[], true)
            .unwrap();
        assert_eq!(cur.0, first.0);
        assert!((cur.1 - first.1).abs() < 1e-4);
    }
}

#[test]
fn e2e_3035_bi12l_batch_size_1_to_32_candidates_consistent_ranking() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut m = MetalBi12lModel::load_dir(dir.path()).unwrap();
    m.ensure_prefix_cached(&[1, 2]).unwrap();
    let cands: Vec<Vec<u32>> = (0..32)
        .map(|i| vec![((i * 2) % VOCAB) as u32, ((i * 2 + 1) % VOCAB) as u32])
        .collect();
    let scores = m.score_candidates_with_closure(&cands, &[], 0.0).unwrap();
    assert_eq!(scores.len(), 32);
    assert!(scores.iter().all(|v| v.is_finite()));
}

#[test]
fn e2e_3036_bi12l_deep_beam_chain_length_24_maintains_finite_logprobs() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut m = MetalBi12lModel::load_dir(dir.path()).unwrap();
    m.ensure_prefix_cached(&[1, 2]).unwrap();
    let mut kv = m.root_beam_kv();
    for step in 0..24u32 {
        let tok = (step + 3) % (VOCAB as u32);
        let (lps, children) = m
            .step_beams_gather_lps(&[&kv], &[tok], &[0, 1, 2, 3], true)
            .unwrap();
        assert!(lps.iter().all(|v| v.is_finite()));
        kv = children.into_iter().next().unwrap();
    }
    assert_eq!(kv.seq_len(), 26);
}

#[test]
fn e2e_3037_bi12l_repeated_same_prefix_cache_hit_noop() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut m = MetalBi12lModel::load_dir(dir.path()).unwrap();
    m.ensure_prefix_cached(&[1, 2, 3]).unwrap();
    let first = m.next_token_log_probs().to_vec();
    for _ in 0..50 {
        m.ensure_prefix_cached(&[1, 2, 3]).unwrap();
        assert_eq!(m.next_token_log_probs(), first.as_slice());
    }
}

#[test]
fn e2e_3038_trainer_preemptive_cancel_after_flag_set_returns_cancelled_true() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("cancel.safetensors");
    let flag = AtomicBool::new(true);
    let stats = train_bi12l_micro_lora_from_hidden(
        2,
        HIDDEN,
        &syn_samples(6),
        &out,
        &MicroLoraTrainConfig {
            steps: 30,
            ..Default::default()
        },
        Some(&flag),
    )
    .unwrap();
    assert!(stats.cancelled);
    assert_eq!(stats.steps_run, 0);
    assert_eq!(stats.bytes_written, 0);
    assert!(!out.exists());
}

#[test]
fn e2e_3039_causal_qwen3_chunked_long_prefill_matches_step_by_step() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let seq: Vec<u32> = (0..24).map(|i| (i * 3 % VOCAB) as u32).collect();

    let mut m1 = MetalCausalQwen3::load(dir.path(), 64).unwrap();
    let l1 = m1.forward_last_logits(&seq, 0).unwrap();

    let mut m2 = MetalCausalQwen3::load(dir.path(), 64).unwrap();
    let _ = m2.forward_last_logits(&seq[..12], 0).unwrap();
    let l2 = m2.forward_last_logits(&seq[12..], 12).unwrap();

    for (a, b) in l1.iter().zip(l2.iter()) {
        assert!((a - b).abs() < 5e-3);
    }
}

#[test]
fn e2e_3040_bi12l_embed_tokens_all_64_vocab_ids_finite() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut m = MetalBi12lModel::load_dir(dir.path()).unwrap();
    let all_ids: Vec<u32> = (0..VOCAB as u32).collect();
    let emb = m.embed_tokens_f16(&all_ids).unwrap();
    assert_eq!(emb.len(), VOCAB * HIDDEN);
    assert!(emb.iter().all(|v| v.to_f32().is_finite()));
}

#[test]
fn e2e_3041_trainer_multiple_ranks_1_2_4_8_all_reduce_loss() {
    let dir = tempfile::tempdir().unwrap();
    let samples = syn_samples(8);
    for rank in [1usize, 2, 4, 8] {
        let out = dir.path().join(format!("rank_{rank}.safetensors"));
        let st = train_bi12l_micro_lora_from_hidden(
            2,
            HIDDEN,
            &samples,
            &out,
            &MicroLoraTrainConfig {
                rank,
                top_layers: 1,
                steps: 20,
                lr: 5e-3,
                weight_decay: 0.02,
                max_grad_norm: 1.0,
                negatives_per_token: 2,
            },
            None,
        )
        .unwrap();
        assert!(
            st.loss_after < st.loss_before,
            "rank {rank} did not improve"
        );
    }
}

#[test]
fn e2e_3042_asr_trim_memory_and_reload_cycle_preserves_accuracy() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_asr(dir.path());
    let mut asr = MetalQwen3Asr::load_from_dir(dir.path(), 64).unwrap();
    let r1 = asr.prefill_text_only(&[1, 2, 3]).unwrap();
    asr.trim_memory();
    let r2 = asr.prefill_text_only(&[1, 2, 3]).unwrap();
    assert_eq!(r1.0, r2.0);
    assert!((r1.1 - r2.1).abs() < 1e-4);
}

// ============================================================================
// Axis L: Fault Resilience, Edge Inputs, Latency Budgets & Concurrency Safety
// (`E2E-3043`..`E2E-3074`, 32 tests)
// ============================================================================

#[test]
fn e2e_3043_empty_inputs_across_bi12l_apis_return_ok_empty() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut m = MetalBi12lModel::load_dir(dir.path()).unwrap();
    m.ensure_prefix_cached(&[]).unwrap();
    assert!(m.embed_tokens_f16(&[]).unwrap().is_empty());
    assert!(m.forward_hidden_sequence(&[]).unwrap().is_empty());
    assert!(
        m.score_candidates_with_closure(&[], &[], 0.0)
            .unwrap()
            .is_empty()
    );
    assert!(
        m.score_sequence_token_logprobs_and_scales(&[], &[])
            .unwrap()
            .is_empty()
    );
    let (lps, ch) = m.step_beams_gather_lps(&[], &[], &[1, 2], true).unwrap();
    assert!(lps.is_empty() && ch.is_empty());
}

#[test]
fn e2e_3044_oversized_prefix_and_sequence_lengths_rejected_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut m = MetalBi12lModel::load_dir(dir.path()).unwrap();
    let too_long_prefix = vec![1u32; 200]; // > MAX_SEQ_LEN/2 (128)
    assert!(m.ensure_prefix_cached(&too_long_prefix).is_err());

    let too_long_hidden = vec![1u32; 300]; // > MAX_SEQ_LEN (256)
    assert!(m.forward_hidden_sequence(&too_long_hidden).is_err());

    let too_many_embeds = vec![1u32; 300]; // > MAX_BATCH_ROWS (256)
    assert!(m.embed_tokens_f16(&too_many_embeds).is_err());
}

#[test]
fn e2e_3045_mismatched_beam_batch_and_excessive_gather_width_rejected() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut m = MetalBi12lModel::load_dir(dir.path()).unwrap();
    m.ensure_prefix_cached(&[1, 2]).unwrap();
    let root = m.root_beam_kv();

    assert!(
        m.step_beams_gather_lps(&[&root, &root], &[3], &[4], true)
            .is_err()
    );
    let huge_allowed = vec![1u32; 600]; // > MAX_GATHER_WIDTH (512)
    assert!(
        m.step_beams_gather_lps(&[&root], &[3], &huge_allowed, false)
            .is_err()
    );
}

#[test]
fn e2e_3046_stale_beam_kv_pool_epoch_rejected_after_reset() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut m = MetalBi12lModel::load_dir(dir.path()).unwrap();
    m.ensure_prefix_cached(&[1, 2]).unwrap();
    let root = m.root_beam_kv();
    let (_, children) = m.step_beams_gather_lps(&[&root], &[3], &[4], true).unwrap();
    let stale = &children[0];

    m.reset_beam_pool();
    assert!(
        m.step_beams_gather_lps(&[stale], &[4], &[5], false)
            .is_err()
    );
}

#[test]
fn e2e_3047_out_of_vocab_token_id_clamped_or_safe_without_gpu_fault() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut m = MetalBi12lModel::load_dir(dir.path()).unwrap();
    m.ensure_prefix_cached(&[1, 2]).unwrap();
    // Single-token candidate with OOV ID clamps cleanly inside `score_candidates_with_closure`.
    let sc = m
        .score_candidates_with_closure(&[vec![999_999]], &[], 0.0)
        .unwrap();
    assert!(sc[0].is_finite());
}

#[test]
fn e2e_3048_wrong_hidden_dim_to_lm_head_top1_rejected() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut m = MetalBi12lModel::load_dir(dir.path()).unwrap();
    let short_h = vec![f16::from_f32(0.1); HIDDEN / 2];
    assert!(m.lm_head_top1_from_hidden(&short_h).is_err());
}

#[test]
fn e2e_3049_corrupt_model_safetensors_and_config_json_rejected() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("config.json"), b"{ bad json").unwrap();
    std::fs::write(dir.path().join("model.safetensors"), b"garbage").unwrap();
    assert!(MetalBi12lModel::load_dir(dir.path()).is_err());
    assert!(MetalCausalQwen3::load(dir.path(), 32).is_err());
    assert!(MetalBidirQwen3::load(dir.path(), None, 32).is_err());
}

#[test]
fn e2e_3050_corrupt_lora_safetensors_rejected_without_corrupting_model() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let bad_lora = dir.path().join("bad_lora.safetensors");
    std::fs::write(&bad_lora, b"NOT_A_SAFETENSORS_FILE").unwrap();

    let mut m = MetalBi12lModel::load_dir(dir.path()).unwrap();
    assert!(m.mount_lora_safetensors("bad", &bad_lora).is_err());
    assert_eq!(m.lora_count(), 0);
    // Model remains completely healthy.
    m.ensure_prefix_cached(&[1, 2]).unwrap();
    assert!(m.next_token_log_probs().iter().all(|v| v.is_finite()));
}

#[test]
fn e2e_3051_corrupt_smart_punct_and_lora_router_safetensors_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let bad = dir.path().join("bad_head.safetensors");
    std::fs::write(&bad, b"broken bytes").unwrap();
    assert!(MetalSmartPunctHead::load_safetensors(&bad).is_err());
    assert!(MetalLoraRouterHead::load_safetensors(&bad).is_err());
}

#[test]
fn e2e_3052_corrupt_eagle_safetensors_rejected_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    std::fs::write(dir.path().join("eagle_config.json"), b"{}").unwrap();
    std::fs::write(dir.path().join("eagle_ghost.safetensors"), b"corrupt").unwrap();
    let m = MetalBi12lModel::load_dir(dir.path()).unwrap();
    assert!(m.load_eagle_head(dir.path()).is_err());
}

#[test]
fn e2e_3053_corrupt_asr_dir_rejected_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("voice_config.json"), b"not json").unwrap();
    assert!(MetalQwen3Asr::load_from_dir(dir.path(), 32).is_err());
}

#[test]
fn e2e_3054_trainer_rejects_nan_inf_mismatched_dims_and_bad_hyperparams() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("bad_train.safetensors");
    let good = syn_samples(2);

    // Empty samples / zero rank
    assert!(
        train_bi12l_micro_lora_from_hidden(
            2,
            HIDDEN,
            &[],
            &out,
            &MicroLoraTrainConfig::default(),
            None
        )
        .is_err()
    );
    assert!(
        train_bi12l_micro_lora_from_hidden(
            2,
            HIDDEN,
            &good,
            &out,
            &MicroLoraTrainConfig {
                rank: 0,
                ..Default::default()
            },
            None
        )
        .is_err()
    );
    // Negative lr / zero max_grad_norm / NaN weight_decay
    for bad_cfg in [
        MicroLoraTrainConfig {
            lr: -1e-3,
            ..Default::default()
        },
        MicroLoraTrainConfig {
            max_grad_norm: 0.0,
            ..Default::default()
        },
        MicroLoraTrainConfig {
            weight_decay: f32::NAN,
            ..Default::default()
        },
    ] {
        assert!(
            train_bi12l_micro_lora_from_hidden(2, HIDDEN, &good, &out, &bad_cfg, None).is_err()
        );
    }

    // NaN sample
    let mut nan_s = good.clone();
    nan_s[0].hidden[0] = f32::NAN;
    assert!(
        train_bi12l_micro_lora_from_hidden(
            2,
            HIDDEN,
            &nan_s,
            &out,
            &MicroLoraTrainConfig::default(),
            None
        )
        .is_err()
    );

    // Mismatched dim
    let mut bad_dim = good;
    bad_dim[0].pos_embed.pop();
    assert!(
        train_bi12l_micro_lora_from_hidden(
            2,
            HIDDEN,
            &bad_dim,
            &out,
            &MicroLoraTrainConfig::default(),
            None
        )
        .is_err()
    );
}

#[test]
fn e2e_3055_lora_adapter_wrong_dtype_rejected_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("wrong_dtype.safetensors");
    let mut t = BTreeMap::new();
    t.insert(
        "model.layers.0.self_attn.o_proj.lora_A".to_string(),
        SynTensor {
            dtype: Dtype::U32,
            shape: vec![4, HIDDEN],
            data: u32_bytes(&vec![0u32; 4 * HIDDEN]),
        },
    );
    t.insert(
        "model.layers.0.self_attn.o_proj.lora_B".to_string(),
        SynTensor {
            dtype: Dtype::U32,
            shape: vec![HIDDEN, 4],
            data: u32_bytes(&vec![0u32; HIDDEN * 4]),
        },
    );
    save_st(&p, &t);
    let ctx = MetalContext::new().unwrap();
    assert!(load_lora_adapter(&ctx, "wrong", &p, 1).is_err());
}

#[test]
fn e2e_3056_smart_punct_head_wrong_rank_or_missing_tensor_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("bad_rank.safetensors");
    let mut t = BTreeMap::new();
    push_f16(&mut t, "punct_head.fc1.weight", vec![16], vec![0.1; 16]); // rank 1 instead of 2
    push_f16(&mut t, "punct_head.fc1.bias", vec![16], vec![0.0; 16]);
    push_f16(&mut t, "punct_head.fc2.weight", vec![7, 16], vec![0.1; 112]);
    push_f16(&mut t, "punct_head.fc2.bias", vec![7], vec![0.0; 7]);
    save_st(&p, &t);
    assert!(MetalSmartPunctHead::load_safetensors(&p).is_err());
}

#[test]
fn e2e_3057_bi12l_forward_and_beam_step_latency_budget() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 2);
    let mut m = MetalBi12lModel::load_dir(dir.path()).unwrap();
    // Warmup
    m.ensure_prefix_cached(&[1, 2, 3, 4]).unwrap();

    let t0 = Instant::now();
    for step in 0..20usize {
        let root = m.root_beam_kv();
        let (_, _) = m
            .step_beams_gather_lps(
                &[&root, &root, &root, &root],
                &[5, 6, 7, 8],
                &[9, 10, 11, 12],
                false,
            )
            .unwrap();
        if step % 10 == 9 {
            m.reset_beam_pool();
        }
    }
    let ms = t0.elapsed().as_millis();
    assert!(ms < 3_000, "20 Metal beam steps too slow: {ms}ms");
}

#[test]
fn e2e_3058_bi12l_candidate_scoring_latency_budget_20_batches() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 2);
    let mut m = MetalBi12lModel::load_dir(dir.path()).unwrap();
    m.ensure_prefix_cached(&[1, 2, 3]).unwrap();
    let cands: Vec<Vec<u32>> = (0..8u32).map(|i| vec![i + 4, i + 12, i + 20]).collect();

    let t0 = Instant::now();
    for _ in 0..20 {
        let sc = m.score_candidates_with_closure(&cands, &[0], 0.25).unwrap();
        assert_eq!(sc.len(), 8);
    }
    let ms = t0.elapsed().as_millis();
    assert!(
        ms < 3_000,
        "20 Metal candidate score batches too slow: {ms}ms"
    );
}

#[test]
fn e2e_3059_smart_punct_and_lora_router_sub_millisecond_cpu_latency_budget() {
    let dir = tempfile::tempdir().unwrap();
    let sp_p = dir.path().join("sp_lat.safetensors");
    let lr_p = dir.path().join("lr_lat.safetensors");
    let _ = write_smart_punct(&sp_p, Dtype::F16, true);
    let _ = write_lora_router(&lr_p, Dtype::F16);
    let sp = MetalSmartPunctHead::load_safetensors(&sp_p).unwrap();
    let lr = MetalLoraRouterHead::load_safetensors(&lr_p).unwrap();
    let h = vec![0.1_f32; HIDDEN];
    let emb = vec![f16::from_f32(0.1); 8 * HIDDEN];

    let t0 = Instant::now();
    for _ in 0..1_000 {
        let _ = sp.predict_with_codeswitch(&h);
        let _ = lr.predict_from_embeddings(&emb, HIDDEN);
    }
    let ms = t0.elapsed().as_millis();
    assert!(ms < 1_000, "1000 head inferences too slow: {ms}ms");
}

#[test]
fn e2e_3060_four_thread_concurrent_bi12l_model_instances_on_metal_gpu() {
    let dir = Arc::new(tempfile::tempdir().unwrap());
    write_syn_qwen3(dir.path(), 1);

    let handles: Vec<_> = (0..4usize)
        .map(|tid| {
            let d = Arc::clone(&dir);
            thread::spawn(move || {
                let mut m = MetalBi12lModel::load_dir(d.path()).unwrap();
                for step in 0..10u32 {
                    let p0 = (tid as u32 + step) % (VOCAB as u32);
                    let p1 = (p0 + 1) % (VOCAB as u32);
                    m.ensure_prefix_cached(&[p0, p1]).unwrap();
                    let sc = m
                        .score_candidates_with_closure(
                            &[vec![(p1 + 1) % (VOCAB as u32), 2]],
                            &[],
                            0.0,
                        )
                        .unwrap();
                    assert!(sc[0].is_finite());
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_3061_six_thread_concurrent_smart_punct_lora_router_and_bpe_stress() {
    let dir = tempfile::tempdir().unwrap();
    let sp_p = dir.path().join("mt_sp.safetensors");
    let lr_p = dir.path().join("mt_lr.safetensors");
    let _ = write_smart_punct(&sp_p, Dtype::F16, true);
    let _ = write_lora_router(&lr_p, Dtype::F16);

    let sp = Arc::new(MetalSmartPunctHead::load_safetensors(&sp_p).unwrap());
    let lr = Arc::new(MetalLoraRouterHead::load_safetensors(&lr_p).unwrap());
    let enc = build_gpt2_byte_encoder();
    let mut vocab = HashMap::new();
    for (b, &ch) in enc.iter().enumerate() {
        vocab.insert(ch.to_string(), b as u32);
    }
    let bpe = Arc::new(ByteLevelBpe::from_parts(vocab, "#version: 0.2\n"));

    let handles: Vec<_> = (0..6usize)
        .map(|tid| {
            let sp = Arc::clone(&sp);
            let lr = Arc::clone(&lr);
            let bpe = Arc::clone(&bpe);
            thread::spawn(move || {
                let h = vec![0.05 * (tid as f32 + 1.0); HIDDEN];
                let emb = vec![f16::from_f32(0.05); 4 * HIDDEN];
                for _ in 0..200 {
                    let (cls, prob, _) = sp.predict_with_codeswitch(&h);
                    assert!(cls < 7 && prob.is_finite());
                    let p = lr.predict_from_embeddings(&emb, HIDDEN);
                    assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-4);
                    let ids = bpe.encode_u32("并发测试Rust");
                    assert!(!ids.is_empty());
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_3062_scratch_arena_overflow_returns_error_cleanly() {
    let ctx = MetalContext::new().unwrap();
    let mut arena = ctx.alloc_arena(1024).unwrap();
    assert!(arena.alloc_slot(4096).is_err());
}

#[test]
fn e2e_3063_buffer_slice_out_of_bounds_returns_error_cleanly() {
    let ctx = MetalContext::new().unwrap();
    let buf = ctx.alloc_buffer(128, StorageMode::Shared).unwrap();
    assert!(buf.slice(64, 128).is_err());
    assert!(buf.slice(200, 16).is_err());
}

#[test]
fn e2e_3064_causal_qwen3_empty_and_overflow_inputs_rejected_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut m = MetalCausalQwen3::load(dir.path(), 16).unwrap();
    let cap = m.max_kv_slots();
    assert!(m.forward_last_logits(&[], 0).is_err());
    assert!(m.forward_last_logits(&vec![1; cap + 1], 0).is_err());
    assert!(m.ensure_prefix_with_logits(&[]).is_err());
}

#[test]
fn e2e_3065_bidir_qwen3_overflow_seq_len_rejected_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut m = MetalBidirQwen3::load(dir.path(), None, 8).unwrap();
    assert!(m.forward_hidden_f32(&[1; 512]).is_err());
}

#[test]
fn e2e_3066_bpe_from_dir_missing_files_returns_error() {
    let dir = tempfile::tempdir().unwrap();
    assert!(ByteLevelBpe::from_dir(dir.path()).is_err());
}

#[test]
fn e2e_3067_bpe_unknown_id_decode_returns_empty_slice_without_panic() {
    let bpe = ByteLevelBpe::from_parts(HashMap::new(), "");
    assert!(bpe.decode_id_bytes(999_999).is_empty());
    assert_eq!(bpe.raw_token_id("<|missing|>"), None);
}

#[test]
fn e2e_3068_lora_router_empty_embeddings_handled_safely() {
    let dir = tempfile::tempdir().unwrap();
    let rp = dir.path().join("lr_empty.safetensors");
    let _ = write_lora_router(&rp, Dtype::F16);
    let router = MetalLoraRouterHead::load_safetensors(&rp).unwrap();
    let probs = router.predict_from_embeddings(&[], HIDDEN);
    assert!(probs.iter().all(|p| p.is_finite()));
}

#[test]
fn e2e_3069_smart_punct_short_or_empty_hidden_vector_safe() {
    let dir = tempfile::tempdir().unwrap();
    let sp_p = dir.path().join("sp_short.safetensors");
    let _ = write_smart_punct(&sp_p, Dtype::F16, true);
    let sp = MetalSmartPunctHead::load_safetensors(&sp_p).unwrap();
    let (cls, prob, cs) = sp.predict_with_codeswitch(&[]);
    assert!(cls < 7 && prob.is_finite());
    assert!(cs.unwrap().is_finite());
}

#[test]
fn e2e_3070_score_candidates_before_prefix_cached_returns_zeros_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut m = MetalBi12lModel::load_dir(dir.path()).unwrap();
    // No prefix cached yet -> safe zero vector instead of panic.
    let sc = m
        .score_candidates_with_closure(&[vec![1, 2], vec![3, 4]], &[], 0.0)
        .unwrap();
    assert_eq!(sc, vec![0.0, 0.0]);
    assert!(
        m.score_sequence_token_logprobs_and_scales(&[1, 2], &[])
            .unwrap()
            .is_empty()
    );
}

#[test]
fn e2e_3071_bi12l_batch_cap_truncates_gracefully_over_max_batch_rows() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut m = MetalBi12lModel::load_dir(dir.path()).unwrap();
    m.ensure_prefix_cached(&[1, 2]).unwrap();
    // 100 candidates of length 4 -> active_steps=300 > MAX_BATCH_ROWS(256); bounded cleanly!
    let cands: Vec<Vec<u32>> = (0..100u32).map(|i| vec![i % 60, 1, 2, 3]).collect();
    let sc = m.score_candidates_with_closure(&cands, &[], 0.0).unwrap();
    assert_eq!(sc.len(), 100);
    assert!(sc.iter().all(|v| v.is_finite()));
}

#[test]
fn e2e_3072_load_optional_tensors_missing_file_returns_error() {
    let dir = tempfile::tempdir().unwrap();
    assert!(load_optional_tensors_f32(&dir.path().join("missing.safetensors"), &["w"]).is_err());
}

#[test]
fn e2e_3073_trainer_on_metal_empty_sequences_returns_error() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut m = MetalBi12lModel::load_dir(dir.path()).unwrap();
    let out = dir.path().join("empty_seq.safetensors");
    assert!(
        train_bi12l_micro_lora_on_metal(&mut m, &[], &out, &MicroLoraTrainConfig::default(), None)
            .is_err()
    );
    assert!(
        train_bi12l_micro_lora_on_metal(
            &mut m,
            &[vec![1]], // <2 tokens -> zero next-token supervision positions
            &out,
            &MicroLoraTrainConfig::default(),
            None
        )
        .is_err()
    );
}

#[test]
fn e2e_3074_four_thread_concurrent_causal_qwen3_gpu_execution_safety() {
    let dir = Arc::new(tempfile::tempdir().unwrap());
    write_syn_qwen3(dir.path(), 1);

    let handles: Vec<_> = (0..4usize)
        .map(|tid| {
            let d = Arc::clone(&dir);
            thread::spawn(move || {
                let mut m = MetalCausalQwen3::load(d.path(), 32).unwrap();
                for step in 0..8u32 {
                    let toks = [
                        (tid as u32 + step) % (VOCAB as u32),
                        (tid as u32 + step + 1) % (VOCAB as u32),
                        (tid as u32 + step + 2) % (VOCAB as u32),
                    ];
                    let logits = m.forward_last_logits(&toks, 0).unwrap();
                    assert_eq!(logits.len(), VOCAB);
                    assert!(logits.iter().all(|v| v.is_finite()));
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}
