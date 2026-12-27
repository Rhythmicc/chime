//! Batch 4C D09 flight-recorder orthogonal E2E suite for `chime-neural` (`clade:VP-56`,
//! `E2E-3075`..`E2E-3202`, 128 tests: 32 Axis I, 32 Axis J, 32 Axis K, 32 Axis L).
//!
//! - Axis I (`e2e_3075`..`e2e_3106`): Flight-recorder sanitized failure taxonomy & dense oracles
//!   (all 16 bound/archaic polyphone suppressions vs. valid multi-char compounds, 60+ homophone
//!   dense trie expansion, neural router domain routing, smart punctuation, Stage-2 guided rescore,
//!   and Route-A beam pruning without garbage prefix leakage).
//! - Axis J (`e2e_3107`..`e2e_3138`): Cross-layer seams & multi-stage parity (`pinyin_trie` <->
//!   `routing` <-> `smart_punct` <-> `pipeline` <-> `beam_decoder` <-> `tier2` <-> `worker`).
//! - Axis K (`e2e_3139`..`e2e_3170`): Longitudinal 50–200 turn continuous neural sessions, dynamic
//!   context shifts, `LoRA` hot-swap/rollback, `Micro-LoRA` evolution, and zero state drift.
//! - Axis L (`e2e_3171`..`e2e_3202`): Hostile UTF-8/emoji/empty/max-len inputs, fault injection,
//!   microsecond latency budgets, and multi-thread concurrency safety.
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
    thread,
    time::{Duration, Instant},
};

use chime_neural::{
    AsyncRerankHandle, BeamCancelToken, ChannelConfig, CompactVocab, GhostJob, LoraMountSpec,
    LoraRouting, MicroLoraTrainConfig, ModelConfig, NeuralBeamCandidate, RerankJob,
    RouteADecodeRequest, SafetensorsReranker, ScoringMode, Tier2Config, Tier2Reranker,
    TinyModelBuilder, TokenPinyinIndex, VoiceLmRescueRequest, apply_session_entity_bonus,
    is_metal_available, routing::SMART_PUNCT_LABELS, tier2::is_pure_de_di_de_pair,
    train_personal_bi12l_lora,
};
use chime_phonetics::{
    FuzzyConfig, ShuangpinScheme, is_bound_archaic_polyphone_reading, is_obvious_traditional_char,
};
use half::f16;
use safetensors::{Dtype, tensor::TensorView};
use tempfile::TempDir;

// ============================================================================
// Synthetic Compact Neural Fixtures (< 10 MB RAM, Real Metal GPU + Dense Trie)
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

fn mk_cand(text: &str, score: f32, consumed_bytes: usize) -> NeuralBeamCandidate {
    NeuralBeamCandidate {
        text: text.to_string(),
        score,
        lm_log_prob: score,
        channel_cost: 0.0,
        is_exact: true,
        consumed_bytes,
    }
}

fn chan_cost(
    idx: &TokenPinyinIndex,
    raw: &str,
    target: &str,
    scheme: ShuangpinScheme,
    fuzzy: FuzzyConfig,
    allow_trad: bool,
) -> Option<f32> {
    idx.exact_channel_cost(
        raw,
        target,
        scheme,
        fuzzy,
        allow_trad,
        ChannelConfig::default(),
    )
    .map(|(c, _)| c)
}

fn decode_simple(
    r: &mut SafetensorsReranker,
    raw_input: &str,
    left_context: &str,
    beam_width: usize,
) -> Vec<NeuralBeamCandidate> {
    r.decode_constrained(
        left_context,
        "",
        raw_input,
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
        ScoringMode::ClosedSentence,
        beam_width,
    )
}

const DENSE_JI_CHARS: &[&str] = &[
    "机", "计", "记", "急", "极", "级", "既", "即", "基", "技", "纪", "几", "及", "集", "季", "寄",
    "际", "济", "继", "寂", "忌", "剂", "积", "击", "激", "肌", "鸡", "绩", "迹", "籍", "挤", "脊",
    "己", "饥", "讥", "缉", "稽", "畸", "箕", "叽", "唧", "跻", "吉", "疾", "嫉", "棘", "辑", "汲",
    "岌", "笈", "戟", "伎", "祭", "冀", "骥", "暨", "悸", "蓟", "霁", "鲫", "髻", "给", "奇", "其",
];

const DENSE_YI_CHARS: &[&str] = &[
    "一", "以", "已", "意", "义", "议", "易", "艺", "亿", "异", "益", "翼", "译", "移", "遗", "疑",
    "仪", "宜", "夷", "姨", "胰", "椅", "倚", "乙", "蚁", "矣", "医", "依", "衣", "伊", "揖", "壹",
    "抑", "亦", "邑", "役", "疫", "毅", "逸", "溢", "谊", "屹", "弈", "奕", "诣", "驿", "曳", "腋",
    "液", "熠", "臆", "翌", "刈", "艾", "颐", "怡", "贻", "沂", "迤", "漪", "铱",
];

fn build_flight_bundle(dir: &Path) {
    let mut pairs: Vec<(&str, &str)> = vec![
        ("端侧", "量化"),
        ("神经", "网络"),
        ("知道", "模型"),
        ("南方", "兰方"),
        ("可以", "现在"),
        ("一", "些"),
        ("一些", "亮化"),
        ("端", "侧"),
        ("量", "化"),
        ("亮", "化"),
        ("神", "经"),
        ("网", "络"),
        ("模", "型"),
        ("知", "道"),
        ("南", "方"),
        ("兰", "方"),
        ("可", "现"),
        ("在", "技术"),
        ("意见", "系统"),
        ("代码", "测试"),
        ("春风", "明月"),
        // Bound archaic polyphone singles & compounds
        ("给", "供给"),
        ("会", "会计"),
        ("的", "的确"),
        ("说", "说服"),
        ("大", "大夫"),
        ("奇", "奇数"),
        ("其", "其实"),
        ("数", "数见"),
        ("度", "揣度"),
        ("省", "反省"),
        ("石", "石担"),
        ("秘", "秘鲁"),
        ("吓", "恐吓"),
        ("埋", "埋怨"),
        ("脉", "脉脉"),
        ("差", "参差"),
        ("谷", "吐谷浑"),
        // Soft polyphones & modern peers
        ("和", "没"),
        ("着", "了"),
        ("得", "行"),
        ("还", "快"),
        ("地", "水"),
        ("带", "多"),
        ("星", "单"),
        ("闭", "喝"),
        ("满", "莫"),
        ("次", "育"),
        ("术", "见"),
        // Traditional-only chars
        ("網", "這"),
        ("個", "說"),
        ("會", "時"),
        // Punctuation & delimiters
        ("。", "，"),
        ("？", "！"),
        ("、", "；"),
        ("|", ":"),
        ("~", "="),
        ("p", "x"),
        ("z", "m"),
    ];
    for chunk in DENSE_JI_CHARS.chunks(2) {
        pairs.push((chunk[0], chunk.get(1).copied().unwrap_or("机")));
    }
    for chunk in DENSE_YI_CHARS.chunks(2) {
        pairs.push((chunk[0], chunk.get(1).copied().unwrap_or("一")));
    }

    TinyModelBuilder::write_demo_bundle(dir, &pairs).unwrap();

    let vocab_tokens: Vec<String> =
        serde_json::from_slice(&std::fs::read(dir.join("vocab.json")).unwrap()).unwrap();
    let tid = |s: &str| -> u32 {
        u32::try_from(vocab_tokens.iter().position(|t| t == s).unwrap()).unwrap()
    };

    let mut cjk_entries: Vec<(&str, Vec<Vec<&str>>)> = vec![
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
        ("可", vec![vec!["ke"]]),
        ("可以", vec![vec!["ke", "yi"]]),
        ("现", vec![vec!["xian"]]),
        ("在", vec![vec!["zai"]]),
        ("现在", vec![vec!["xian", "zai"]]),
        ("些", vec![vec!["xie"]]),
        ("一些", vec![vec!["yi", "xie"]]),
        ("术", vec![vec!["shu"]]),
        ("技术", vec![vec!["ji", "shu"]]),
        ("见", vec![vec!["jian"]]),
        ("意见", vec![vec!["yi", "jian"]]),
        ("系统", vec![vec!["xi", "tong"]]),
        ("代码", vec![vec!["dai", "ma"]]),
        ("测试", vec![vec!["ce", "shi"]]),
        ("春风", vec![vec!["chun", "feng"]]),
        ("明月", vec![vec!["ming", "yue"]]),
        // 16 bound archaic polyphone singles (both modern + archaic readings) + valid compounds
        ("给", vec![vec!["gei"], vec!["ji"]]),
        ("供给", vec![vec!["gong", "ji"]]),
        ("会", vec![vec!["hui"], vec!["kuai"]]),
        ("会计", vec![vec!["kuai", "ji"]]),
        ("的", vec![vec!["de"], vec!["di"]]),
        ("的确", vec![vec!["di", "que"]]),
        ("说", vec![vec!["shuo"], vec!["shui"]]),
        ("说服", vec![vec!["shui", "fu"]]),
        ("大", vec![vec!["da"], vec!["dai"]]),
        ("大夫", vec![vec!["dai", "fu"]]),
        ("奇", vec![vec!["qi"], vec!["ji"]]),
        ("奇数", vec![vec!["ji", "shu"]]),
        ("其", vec![vec!["qi"], vec!["ji"]]),
        ("其实", vec![vec!["qi", "shi"]]),
        ("数", vec![vec!["shu"], vec!["shuo"]]),
        ("数见", vec![vec!["shuo", "jian"]]),
        ("度", vec![vec!["du"], vec!["duo"]]),
        ("揣度", vec![vec!["chuai", "duo"]]),
        ("省", vec![vec!["sheng"], vec!["xing"]]),
        ("反省", vec![vec!["fan", "xing"]]),
        ("石", vec![vec!["shi"], vec!["dan"]]),
        ("石担", vec![vec!["dan", "dan"]]),
        ("秘", vec![vec!["mi"], vec!["bi"]]),
        ("秘鲁", vec![vec!["bi", "lu"]]),
        ("吓", vec![vec!["xia"], vec!["he"]]),
        ("恐吓", vec![vec!["kong", "he"]]),
        ("埋", vec![vec!["mai"], vec!["man"]]),
        ("埋怨", vec![vec!["man", "yuan"]]),
        ("脉", vec![vec!["mai"], vec!["mo"]]),
        ("脉脉", vec![vec!["mo", "mo"]]),
        ("差", vec![vec!["cha"], vec!["ci"], vec!["chai"]]),
        ("参差", vec![vec!["cen", "ci"]]),
        ("谷", vec![vec!["gu"], vec!["yu"]]),
        ("吐谷浑", vec![vec!["tu", "yu", "hun"]]),
        // Soft-tier polyphones & common peers
        ("和", vec![vec!["he"], vec!["huo"]]),
        ("没", vec![vec!["mei"], vec!["mo"]]),
        ("着", vec![vec!["zhe"], vec!["zhuo"], vec!["zhao"]]),
        ("了", vec![vec!["le"], vec!["liao"]]),
        ("得", vec![vec!["de"], vec!["dei"]]),
        ("行", vec![vec!["xing"], vec!["hang"]]),
        ("还", vec![vec!["hai"], vec!["huan"]]),
        ("快", vec![vec!["kuai"]]),
        ("地", vec![vec!["di"], vec!["de"]]),
        ("水", vec![vec!["shui"]]),
        ("带", vec![vec!["dai"]]),
        ("多", vec![vec!["duo"]]),
        ("星", vec![vec!["xing"]]),
        ("单", vec![vec!["dan"]]),
        ("闭", vec![vec!["bi"]]),
        ("喝", vec![vec!["he"]]),
        ("满", vec![vec!["man"]]),
        ("莫", vec![vec!["mo"]]),
        ("次", vec![vec!["ci"]]),
        ("育", vec![vec!["yu"]]),
        // Traditional-only entries
        ("網", vec![vec!["wang"]]),
        ("這", vec![vec!["zhe"]]),
        ("個", vec![vec!["ge"]]),
        ("說", vec![vec!["shuo"]]),
        ("會", vec![vec!["hui"]]),
        ("時", vec![vec!["shi"]]),
    ];

    for &ch in DENSE_JI_CHARS {
        if !matches!(ch, "给" | "奇" | "其") {
            cjk_entries.push((ch, vec![vec!["ji"]]));
        }
    }
    for &ch in DENSE_YI_CHARS {
        cjk_entries.push((ch, vec![vec!["yi"]]));
    }

    let mut cjk = Vec::new();
    let mut seen_ids = std::collections::HashSet::new();
    for (tok, pys) in cjk_entries {
        if let Some(pos) = vocab_tokens.iter().position(|t| t == tok)
            && seen_ids.insert(pos)
        {
            cjk.push(serde_json::json!([pos, pys]));
        }
    }
    let trad: Vec<u32> = ["網", "這", "個", "說", "會", "時"]
        .into_iter()
        .map(tid)
        .collect();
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

fn shared_flight_dir() -> &'static Path {
    static DIR: OnceLock<TempDir> = OnceLock::new();
    DIR.get_or_init(|| {
        let d = tempfile::tempdir().unwrap();
        build_flight_bundle(d.path());
        d
    })
    .path()
}

fn shared_flight_index() -> &'static Arc<TokenPinyinIndex> {
    static IDX: OnceLock<Arc<TokenPinyinIndex>> = OnceLock::new();
    IDX.get_or_init(|| {
        let dir = shared_flight_dir();
        let vocab_tokens: Vec<String> =
            serde_json::from_slice(&std::fs::read(dir.join("vocab.json")).unwrap()).unwrap();
        Arc::new(TokenPinyinIndex::load_from_dir(dir, vocab_tokens).unwrap())
    })
}

fn write_demo_lora(path: &Path, hidden: usize, inter: usize, amp: f32, phase: usize) {
    let rank = 4usize;
    let a = f16_bytes(
        &(0..rank * hidden)
            .map(|i| {
                if (i + phase).is_multiple_of(2) {
                    0.38 * amp
                } else {
                    -0.21 * amp
                }
            })
            .collect::<Vec<_>>(),
    );
    let b = f16_bytes(
        &(0..inter * rank)
            .map(|i| {
                if (i + phase).is_multiple_of(3) {
                    0.47 * amp
                } else {
                    0.15 * amp
                }
            })
            .collect::<Vec<_>>(),
    );
    let down_a = f16_bytes(
        &(0..rank * inter)
            .map(|i| {
                if (i + phase).is_multiple_of(3) {
                    0.31 * amp
                } else {
                    -0.16 * amp
                }
            })
            .collect::<Vec<_>>(),
    );
    let down_b = f16_bytes(
        &(0..hidden * rank)
            .map(|i| {
                if (i + phase).is_multiple_of(2) {
                    0.41 * amp
                } else {
                    -0.27 * amp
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

fn write_synthetic_bidir_judge(dir: &Path) {
    std::fs::create_dir_all(dir).unwrap();
    let hidden = 64usize;
    let inter = 128usize;
    let group = 64usize;
    let vocab_list: Vec<String> = [
        "<bos>", "<unk>", "|", ":", "1", "2", "3", "4", "5", "端", "侧", "量", "化", "亮", "神",
        "经", "网", "络", "知", "道", "模", "型", "的", "得", "地", "南", "方", "兰", "l", "i",
        "a", "n", "g",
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
        "quantization": { "group_size": group, "bits": 4, "embed_bits": 8 }
    });
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg).unwrap(),
    )
    .unwrap();
    let vocab_map: serde_json::Map<String, serde_json::Value> = vocab_list
        .iter()
        .enumerate()
        .map(|(i, tok)| (tok.clone(), serde_json::Value::from(i)))
        .collect();
    std::fs::write(
        dir.join("vocab.json"),
        serde_json::to_vec_pretty(&vocab_map).unwrap(),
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
        901,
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
        902,
    );
    push_quant_linear(
        &mut t,
        "model.layers.0.self_attn.k_proj",
        hidden,
        hidden,
        4,
        group,
        903,
    );
    push_quant_linear(
        &mut t,
        "model.layers.0.self_attn.v_proj",
        hidden,
        hidden,
        4,
        group,
        904,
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
        905,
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
        906,
    );
    push_quant_linear(
        &mut t,
        "model.layers.0.mlp.up_proj",
        inter,
        hidden,
        4,
        group,
        907,
    );
    push_quant_linear(
        &mut t,
        "model.layers.0.mlp.down_proj",
        hidden,
        inter,
        4,
        group,
        908,
    );
    push_f16(
        &mut t,
        "model.norm.weight",
        vec![hidden],
        &vec![1.0; hidden],
    );
    let d_mid = 16usize;
    let w0: Vec<f32> = (0..d_mid * hidden)
        .map(|i| ((i % 11) as f32 - 5.0) * 0.04)
        .collect();
    let w2: Vec<f32> = (0..d_mid)
        .map(|i| if i % 2 == 0 { 0.25 } else { -0.15 })
        .collect();
    push_f16(&mut t, "score_head.0.weight", vec![d_mid, hidden], &w0);
    push_f16(&mut t, "score_head.0.bias", vec![d_mid], &[0.05; 16]);
    push_f16(&mut t, "score_head.2.weight", vec![1, d_mid], &w2);
    push_f16(&mut t, "score_head.2.bias", vec![1], &[0.0]);
    save_st(&dir.join("judge_fp16.safetensors"), &t);
}

fn load_model_cfg(dir: &Path) -> ModelConfig {
    serde_json::from_slice(&std::fs::read(dir.join("config.json")).unwrap()).unwrap()
}

fn copy_dir_files(src: &Path, dst: &Path) {
    std::fs::create_dir_all(dst).unwrap();
    for entry in std::fs::read_dir(src).unwrap() {
        let entry = entry.unwrap();
        let path = entry.path();
        if path.is_file() {
            std::fs::copy(&path, dst.join(entry.file_name())).unwrap();
        }
    }
}

fn assert_bound_archaic_polyphone_vs_compound(
    ch: char,
    archaic_syl: &str,
    peer_char: &str,
    compound_py: &str,
    compound_surface: &str,
) {
    assert!(
        is_bound_archaic_polyphone_reading(ch, archaic_syl),
        "({ch}, {archaic_syl}) must be classified as bound archaic"
    );
    let idx = shared_flight_index();
    let cfg = ChannelConfig::default();
    let expected_penalty = -10.0 * cfg.polyphone_prior_scale;

    let archaic_str = ch.to_string();
    let archaic_cost = chan_cost(
        idx,
        archaic_syl,
        &archaic_str,
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
    )
    .expect("archaic single char must remain reachable in trie");
    assert!(
        (archaic_cost - expected_penalty).abs() < 1e-4,
        "({ch}/{archaic_syl}): cost={archaic_cost} expected={expected_penalty}"
    );

    let peer_cost = chan_cost(
        idx,
        archaic_syl,
        peer_char,
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
    )
    .expect("modern peer must be reachable");
    assert!(
        peer_cost.abs() < 1e-4,
        "modern peer ({peer_char}/{archaic_syl}) should have 0.0 cost, got {peer_cost}"
    );
    assert!(
        peer_cost > archaic_cost + 4.0,
        "modern peer {peer_char} ({peer_cost}) must strictly beat archaic {ch} ({archaic_cost})"
    );

    let comp_cost = chan_cost(
        idx,
        compound_py,
        compound_surface,
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
    )
    .expect("multi-char compound must remain reachable");
    assert!(
        comp_cost.abs() < 1e-4,
        "valid compound {compound_surface} ({compound_py}) must have 0.0 cost, got {comp_cost}"
    );
}

// ============================================================================
// Axis I: Flight-Recorder Sanitized Failure Taxonomy & Dense Oracles
// (E2E-3075 .. E2E-3106, 32 tests)
// ============================================================================

#[test]
fn e2e_3075_bound_polyphone_gei_ji_suppressed_while_gongji_valid() {
    assert_bound_archaic_polyphone_vs_compound('给', "ji", "机", "gongji", "供给");
}

#[test]
fn e2e_3076_bound_polyphone_hui_kuai_suppressed_while_kuaiji_valid() {
    assert_bound_archaic_polyphone_vs_compound('会', "kuai", "快", "kuaiji", "会计");
}

#[test]
fn e2e_3077_bound_polyphone_de_di_suppressed_while_dique_valid() {
    assert_bound_archaic_polyphone_vs_compound('的', "di", "地", "dique", "的确");
}

#[test]
fn e2e_3078_bound_polyphone_shuo_shui_suppressed_while_shuifu_valid() {
    assert_bound_archaic_polyphone_vs_compound('说', "shui", "水", "shuifu", "说服");
}

#[test]
fn e2e_3079_bound_polyphone_da_dai_suppressed_while_daifu_valid() {
    assert_bound_archaic_polyphone_vs_compound('大', "dai", "带", "daifu", "大夫");
}

#[test]
fn e2e_3080_bound_polyphone_qi_ji_suppressed_while_jishu_valid() {
    assert_bound_archaic_polyphone_vs_compound('奇', "ji", "计", "jishu", "奇数");
}

#[test]
fn e2e_3081_bound_polyphone_qi_pronoun_ji_suppressed_while_qishi_valid() {
    assert_bound_archaic_polyphone_vs_compound('其', "ji", "记", "qishi", "其实");
}

#[test]
fn e2e_3082_bound_polyphone_shu_shuo_suppressed_while_shuojian_valid() {
    assert_bound_archaic_polyphone_vs_compound('数', "shuo", "说", "shuojian", "数见");
}

#[test]
fn e2e_3083_bound_polyphone_du_duo_suppressed_while_chuaiduo_valid() {
    assert_bound_archaic_polyphone_vs_compound('度', "duo", "多", "chuaiduo", "揣度");
}

#[test]
fn e2e_3084_bound_polyphone_sheng_xing_suppressed_while_fanxing_valid() {
    assert_bound_archaic_polyphone_vs_compound('省', "xing", "星", "fanxing", "反省");
}

#[test]
fn e2e_3085_bound_polyphone_shi_dan_suppressed_while_dandan_valid() {
    assert_bound_archaic_polyphone_vs_compound('石', "dan", "单", "dandan", "石担");
}

#[test]
fn e2e_3086_bound_polyphone_mi_bi_suppressed_while_bilu_valid() {
    assert_bound_archaic_polyphone_vs_compound('秘', "bi", "闭", "bilu", "秘鲁");
}

#[test]
fn e2e_3087_bound_polyphone_xia_he_suppressed_while_konghe_valid() {
    assert_bound_archaic_polyphone_vs_compound('吓', "he", "喝", "konghe", "恐吓");
}

#[test]
fn e2e_3088_bound_polyphone_mai_man_suppressed_while_manyuan_valid() {
    assert_bound_archaic_polyphone_vs_compound('埋', "man", "满", "manyuan", "埋怨");
}

#[test]
fn e2e_3089_bound_polyphone_mai_mo_suppressed_while_momo_valid() {
    assert_bound_archaic_polyphone_vs_compound('脉', "mo", "莫", "momo", "脉脉");
}

#[test]
fn e2e_3090_bound_polyphone_cha_ci_and_gu_yu_suppressed_while_compounds_valid() {
    assert_bound_archaic_polyphone_vs_compound('差', "ci", "次", "cenci", "参差");
    assert_bound_archaic_polyphone_vs_compound('谷', "yu", "育", "tuyuhun", "吐谷浑");
}

#[test]
fn e2e_3091_dense_64_homophone_trie_expansion_for_ji() {
    let idx = shared_flight_index();
    let lat = idx.build_token_lattice("ji", ShuangpinScheme::Full, FuzzyConfig::default(), false);
    assert!(
        lat[0].len() >= 60,
        "expected >= 60 dense homophones for `ji`, got {}",
        lat[0].len()
    );
    let mut normal_zero = 0usize;
    let mut archaic_penalized = 0usize;
    for edge in &lat[0] {
        assert_eq!(edge.end, 2);
        let tok = idx.token_str(edge.token_id);
        if matches!(tok, "给" | "奇" | "其") {
            assert!(edge.channel_cost <= -4.4);
            archaic_penalized += 1;
        } else if edge.channel_cost.abs() < 1e-4 {
            normal_zero += 1;
        }
    }
    assert!(normal_zero >= 58);
    assert_eq!(archaic_penalized, 3);
}

#[test]
fn e2e_3092_dense_60_homophone_trie_expansion_for_yi_and_compounds() {
    let idx = shared_flight_index();
    let lat = idx.build_token_lattice("yi", ShuangpinScheme::Full, FuzzyConfig::default(), false);
    assert!(
        lat[0].len() >= 55,
        "expected >= 55 dense homophones for `yi`, got {}",
        lat[0].len()
    );
    let comp_lat = idx.build_token_lattice(
        "yijian",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
    );
    assert!(
        comp_lat[0]
            .iter()
            .any(|e| e.end == 6 && idx.token_str(e.token_id) == "意见")
    );
}

#[test]
fn e2e_3093_soft_polyphone_prior_tiers_strictly_ordered_above_archaic() {
    let idx = shared_flight_index();
    let cfg = ChannelConfig::default();
    let scale = cfg.polyphone_prior_scale;
    let cost = |py: &str, ch: &str| {
        chan_cost(
            idx,
            py,
            ch,
            ShuangpinScheme::Full,
            FuzzyConfig::default(),
            false,
        )
        .unwrap()
    };
    let c_archaic = cost("di", "的"); // -10.0 * scale
    let c_tier1 = cost("huo", "和"); // -1.7 * scale
    let c_tier2 = cost("liao", "了"); // -1.2 * scale
    let c_tier3 = cost("hang", "行"); // -0.7 * scale
    let c_common = cost("de", "的"); // 0.0

    assert!((c_archaic - (-10.0 * scale)).abs() < 1e-4);
    assert!((c_tier1 - (-1.7 * scale)).abs() < 1e-4);
    assert!((c_tier2 - (-1.2 * scale)).abs() < 1e-4);
    assert!((c_tier3 - (-0.7 * scale)).abs() < 1e-4);
    assert!(c_common.abs() < 1e-4);
    assert!(c_archaic < c_tier1 && c_tier1 < c_tier2 && c_tier2 < c_tier3 && c_tier3 < c_common);
}

#[test]
fn e2e_3094_v0454_rebalanced_fuzzy_extra_cost_and_dialect_lattice() {
    let cfg = ChannelConfig::default();
    assert!(
        (cfg.fuzzy_extra_cost - 0.35).abs() < 1e-5,
        "v0.45.4 rebalanced fuzzy_extra_cost should be 0.35, got {}",
        cfg.fuzzy_extra_cost
    );
    let idx = shared_flight_index();
    let fuzzy = FuzzyConfig {
        n_l: true,
        z_zh: true,
        ..Default::default()
    };
    let exact_cost =
        chan_cost(idx, "nanfang", "南方", ShuangpinScheme::Full, fuzzy, false).unwrap();
    let fuzzy_cost =
        chan_cost(idx, "lanfang", "南方", ShuangpinScheme::Full, fuzzy, false).unwrap();
    assert!(exact_cost.abs() < 1e-4);
    assert!(
        fuzzy_cost < 0.0 && fuzzy_cost > -2.0,
        "fuzzy cost should stay moderate under rebalanced 0.35 extra cost: {fuzzy_cost}"
    );
}

#[test]
fn e2e_3095_traditional_char_suppression_in_simplified_vs_traditional_context() {
    for c in ['網', '這', '個', '說', '會', '時'] {
        assert!(is_obvious_traditional_char(c), "{c} must be traditional");
    }
    for c in ['网', '这', '个', '说', '会', '时'] {
        assert!(!is_obvious_traditional_char(c), "{c} must be simplified");
    }
    let idx = shared_flight_index();
    let simp_cost = chan_cost(
        idx,
        "wang",
        "網",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
    )
    .unwrap();
    let trad_cost = chan_cost(
        idx,
        "wang",
        "網",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        true,
    )
    .unwrap();
    assert!(
        simp_cost <= -4.5,
        "simplified mode must heavily penalize 網: {simp_cost}"
    );
    assert!(
        trad_cost.abs() < 1e-4,
        "traditional mode must keep 網 at 0.0: {trad_cost}"
    );
}

#[test]
fn e2e_3096_lora_routing_domain_thresholds_and_bundle_detection() {
    let base = 1.4_f32;
    let cands_short = vec!["量化".to_string()];
    let cands_long = vec!["端侧量化推理".to_string()];

    let s_short =
        LoraRouting::Always.effective_scale(base, "com.apple.Notes", "现在", &cands_short);
    let s_long = LoraRouting::Always.effective_scale(
        base,
        "com.apple.Notes",
        "这是一段较长的技术写作上下文",
        &cands_long,
    );
    assert!((s_short - base * 0.45).abs() < 1e-4);
    assert!((s_long - base).abs() < 1e-4);

    assert!(
        LoraRouting::Developer
            .effective_scale(base, "com.apple.Notes", "今天天气", &cands_short)
            .abs()
            < 1e-6
    );
    assert!(
        (LoraRouting::Developer.effective_scale(
            base,
            "com.mitchellh.ghostty",
            "今天天气",
            &cands_short
        ) - base * 0.25)
            .abs()
            < 1e-4
    );
    assert!(
        (LoraRouting::Developer.effective_scale(
            base,
            "com.apple.Notes",
            "commit PR ",
            &cands_short
        ) - base)
            .abs()
            < 1e-4
    );

    assert!(
        LoraRouting::Developer
            .effective_scale_with_probs(
                base,
                "com.apple.Notes",
                "中文",
                &cands_short,
                Some([0.50, 0.0, 0.50])
            )
            .abs()
            < 1e-6
    );
    assert!(
        (LoraRouting::Developer.effective_scale_with_probs(
            base,
            "com.apple.Notes",
            "中文",
            &cands_short,
            Some([0.05, 0.05, 0.90])
        ) - base)
            .abs()
            < 1e-4
    );
    assert!(
        LoraRouting::Classical
            .effective_scale_with_probs(
                base,
                "com.apple.Notes",
                "中文",
                &cands_short,
                Some([0.60, 0.40, 0.0])
            )
            .abs()
            < 1e-6
    );
    assert!(
        (LoraRouting::Classical.effective_scale_with_probs(
            base,
            "com.apple.Notes",
            "中文",
            &cands_short,
            Some([0.10, 0.85, 0.05])
        ) - base)
            .abs()
            < 1e-4
    );
}

#[test]
fn e2e_3097_metal_lora_router_head_domain_simplex_probs() {
    if !is_metal_available() {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    copy_dir_files(shared_flight_dir(), tmp.path());
    let cfg = load_model_cfg(tmp.path());
    write_lora_router_head(
        &tmp.path().join("lora_router_head_fp16.safetensors"),
        cfg.hidden_size,
        2,
    );
    let reranker = SafetensorsReranker::load_dir(tmp.path()).unwrap();
    let probs = reranker
        .predict_domain_probs("端侧量化 review PR")
        .expect("router head sidecar must return domain probabilities");
    let sum: f32 = probs.iter().sum();
    assert!((sum - 1.0).abs() < 1e-3, "simplex sum={sum}");
    assert!(
        probs[2] > 0.95 && probs[2] > probs[0] && probs[2] > probs[1],
        "expected developer peak, got {probs:?}"
    );
}

#[test]
fn e2e_3098_smart_punct_head_zh_en_mixed_contexts() {
    if !is_metal_available() {
        return;
    }
    assert_eq!(SMART_PUNCT_LABELS, ["", "，", "。", "？", "！", "、", "；"]);
    let tmp = tempfile::tempdir().unwrap();
    copy_dir_files(shared_flight_dir(), tmp.path());
    let cfg = load_model_cfg(tmp.path());
    write_smart_punct_head(
        &tmp.path().join("smart_punct_head_fp16.safetensors"),
        cfg.hidden_size,
        3, // '？'
    );
    let reranker = SafetensorsReranker::load_dir(tmp.path()).unwrap();
    // CJK-ending clause triggers smart punctuation '？', whereas ASCII-ending skips cleanly.
    assert_eq!(
        reranker
            .predict_post_commit_ghost("端侧量化模型", false, true)
            .as_deref(),
        Some("？")
    );
    assert!(
        reranker
            .predict_post_commit_ghost("review PR", false, true)
            .is_none()
    );
    assert_eq!(
        reranker
            .predict_post_commit_ghost("端侧 GitHub 模型", false, true)
            .as_deref(),
        Some("？")
    );
}

#[test]
fn e2e_3099_eagle_ghost_head_filters_punctuation_cleanly() {
    if !is_metal_available() {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    copy_dir_files(shared_flight_dir(), tmp.path());
    let cfg = load_model_cfg(tmp.path());
    write_synthetic_eagle(tmp.path(), cfg.hidden_size, cfg.intermediate_size);
    let reranker = SafetensorsReranker::load_dir(tmp.path()).unwrap();
    if let Some(g) = reranker.predict_post_commit_ghost("端侧量化模型", true, false) {
        assert!(!g.trim().is_empty());
        assert!(
            !g.chars()
                .any(|c| matches!(c, '，' | '。' | '？' | '！' | ',' | '.' | '?' | '!')),
            "EAGLE ghost must never emit stray punctuation: `{g}`"
        );
    }
}

#[test]
fn e2e_3100_route_a_constrained_beam_zero_garbage_prefix_leakage() {
    if !is_metal_available() {
        return;
    }
    let mut reranker = SafetensorsReranker::load_dir(shared_flight_dir()).unwrap();
    let cands = decode_simple(&mut reranker, "duancelianghua", "", 8);
    assert!(!cands.is_empty(), "Route-A must produce candidates");
    for c in &cands {
        assert!(c.score.is_finite());
        assert!(
            !c.text
                .chars()
                .any(|ch| ch.is_control() || matches!(ch, '|' | '~' | '=')),
            "garbage delimiter leaked into beam candidate: `{}`",
            c.text
        );
        assert_eq!(
            c.text.chars().count(),
            4,
            "full 4-syllable span must yield 4 CJK chars, got `{}`",
            c.text
        );
    }
}

#[test]
fn e2e_3101_stage2_bidir_listwise_judge_guided_rescore() {
    if !is_metal_available() {
        return;
    }
    let judge_dir = tempfile::tempdir().unwrap();
    write_synthetic_bidir_judge(judge_dir.path());

    let mut reranker = SafetensorsReranker::load_dir(shared_flight_dir()).unwrap();
    reranker
        .attach_tier2(judge_dir.path(), Tier2Config::default())
        .unwrap();
    let cands = vec![mk_cand("端侧量化", -2.0, 14), mk_cand("端侧亮化", -2.1, 14)];
    assert!(reranker.should_escalate_tier2(&cands));
    let mut rescored = cands;
    assert!(reranker.rerank_with_tier2(
        "神经网络",
        "duancelianghua",
        ShuangpinScheme::Full,
        ScoringMode::ClosedSentence,
        &mut rescored
    ));
    assert_eq!(rescored.len(), 2);
    assert!(rescored.iter().all(|c| c.score.is_finite()));
    let (calls, _) = reranker.tier2_stats().unwrap();
    assert_eq!(calls, 1);
}

#[test]
fn e2e_3102_de_di_de_escalation_and_tier2_margin_gate() {
    assert!(is_pure_de_di_de_pair("跑得快", "跑的快"));
    assert!(is_pure_de_di_de_pair("慢慢地走", "慢慢的走"));
    assert!(!is_pure_de_di_de_pair("端侧量化", "端侧亮化"));
    assert!(!is_pure_de_di_de_pair("跑得快", "跑得快"));

    if !is_metal_available() {
        return;
    }
    let judge_dir = tempfile::tempdir().unwrap();
    write_synthetic_bidir_judge(judge_dir.path());
    let mut reranker = SafetensorsReranker::load_dir(shared_flight_dir()).unwrap();
    reranker
        .attach_tier2(judge_dir.path(), Tier2Config::default())
        .unwrap();

    let clear_winner = vec![
        mk_cand("端侧量化", -1.0, 14),
        mk_cand("端侧亮化", -12.0, 14),
    ];
    assert!(
        !reranker.should_escalate_tier2(&clear_winner),
        "wide-margin non-de/di/de winner must skip Tier-2"
    );

    let de_pair = vec![mk_cand("跑得快", -1.0, 9), mk_cand("跑的快", -3.5, 9)];
    let judge = Tier2Reranker::load_dir(judge_dir.path(), Tier2Config::default()).unwrap();
    let _ = judge.should_escalate(&de_pair);
}

#[test]
fn e2e_3103_mixed_jianpin_lattice_isolated_from_canonical_quanpin() {
    let idx = shared_flight_index();
    let default_lat = idx.build_token_lattice_with_config(
        "kyi",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
        ChannelConfig {
            allow_mixed_jianpin: false,
            ..ChannelConfig::default()
        },
    );
    let mixed_lat = idx.build_token_lattice_with_config(
        "kyi",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
        ChannelConfig {
            allow_mixed_jianpin: true,
            ..ChannelConfig::default()
        },
    );
    assert!(
        !default_lat[0]
            .iter()
            .any(|e| e.end == 3 && idx.token_str(e.token_id) == "可以")
    );
    assert!(
        mixed_lat[0]
            .iter()
            .any(|e| e.end == 3 && idx.token_str(e.token_id) == "可以"),
        "mixed Jianpin must recover `可以` from `kyi`"
    );
}

#[test]
fn e2e_3104_canonical_neighbor_typo_window_localization() {
    let idx = shared_flight_index();
    let base_lat = idx.build_token_lattice_with_config(
        "duance",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
        ChannelConfig {
            enable_canonical_neighbor_typos: false,
            ..ChannelConfig::default()
        },
    );
    let win_lat = idx.build_token_lattice_with_config(
        "duance",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
        ChannelConfig {
            enable_canonical_neighbor_typos: true,
            canonical_neighbor_window: Some((0, 4)),
            ..ChannelConfig::default()
        },
    );
    assert!(win_lat[0].len() >= base_lat[0].len());
    assert_eq!(win_lat[4].len(), base_lat[4].len());
}

#[test]
fn e2e_3105_bayesian_left_boundary_token_healing() {
    let idx = shared_flight_index();
    let healed = idx.find_healed_boundary_matches(
        '一',
        "xie",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
    );
    assert!(
        healed.iter().any(|h| h.1 == "些"),
        "left-boundary healing on `一` + `xie` must find `一些` -> `些`: {healed:?}"
    );
}

#[test]
fn e2e_3106_voice_lm_rescue_preserves_protected_terms_and_never_deletes() {
    if !is_metal_available() {
        return;
    }
    let mut reranker = SafetensorsReranker::load_dir(shared_flight_dir()).unwrap();
    let req = VoiceLmRescueRequest {
        left_context: "神经网络".into(),
        draft: "端侧量化模型测试".into(),
        protect_terms: vec!["端侧量化".into(), "模型".into()],
        time_budget_ms: 0,
    };
    let surp = reranker
        .score_token_surprisals(&req.left_context, &req.draft)
        .unwrap();
    assert!(!surp.is_empty());
    assert!(surp.iter().all(|s| s.nll.is_finite() && s.nll >= 0.0));

    let res = reranker.analyze_and_rescue_voice_draft(&req);
    assert!(res.rescued_draft.contains("端侧量化"));
    assert!(res.rescued_draft.contains("模型"));
    assert_eq!(
        res.rescued_draft.chars().count(),
        req.draft.chars().count(),
        "voice rescue must obey zero-deletion invariant"
    );
}

// ============================================================================
// Axis J: Cross-Layer Seams & Multi-Stage Parity
// (E2E-3107 .. E2E-3138, 32 tests)
// ============================================================================

#[test]
fn e2e_3107_exact_channel_cost_matches_lattice_oracle_exact_cjk() {
    let idx = shared_flight_index();
    let cfg = ChannelConfig::default();
    for (py, target) in [
        ("duance", "端侧"),
        ("lianghua", "量化"),
        ("shenjingwangluo", "神经网络"),
        ("zhidao", "知道"),
        ("yixie", "一些"),
    ] {
        let lat = idx.build_token_lattice(py, ShuangpinScheme::Full, FuzzyConfig::default(), false);
        let c1 = idx.exact_channel_cost_with_lattice(py, target, &lat);
        let c2 = idx.exact_channel_cost(
            py,
            target,
            ShuangpinScheme::Full,
            FuzzyConfig::default(),
            false,
            cfg,
        );
        assert_eq!(c1, c2, "parity mismatch on {py}->{target}");
        assert!(c1.unwrap().0.abs() < 1e-5);
    }
}

#[test]
fn e2e_3108_exact_channel_cost_matches_lattice_oracle_fuzzy_and_polyphone() {
    let idx = shared_flight_index();
    let fuzzy = FuzzyConfig::classic();
    let cfg = ChannelConfig::default();
    for (py, target) in [
        ("lanfang", "南方"),
        ("kuaiji", "会计"),
        ("shuifu", "说服"),
        ("bilu", "秘鲁"),
        ("ji", "给"),
    ] {
        let lat = idx.build_token_lattice(py, ShuangpinScheme::Full, fuzzy, false);
        let c1 = idx.exact_channel_cost_with_lattice(py, target, &lat);
        let c2 = idx.exact_channel_cost(py, target, ShuangpinScheme::Full, fuzzy, false, cfg);
        assert_eq!(c1, c2, "fuzzy/polyphone parity mismatch on {py}->{target}");
    }
}

#[test]
fn e2e_3109_shuangpin_xiaohe_ziranma_lattice_and_cost_parity() {
    let idx = shared_flight_index();
    let cfg = ChannelConfig::default();
    for (scheme, raw, target) in [
        (ShuangpinScheme::Xiaohe, "vidc", "知道"),
        (ShuangpinScheme::Ziranma, "vidk", "知道"),
        (ShuangpinScheme::Xiaohe, "nj", "南"),
        (ShuangpinScheme::Xiaohe, "fh", "方"),
    ] {
        let lat = idx.build_token_lattice(raw, scheme, FuzzyConfig::default(), false);
        let c1 = idx.exact_channel_cost_with_lattice(raw, target, &lat);
        let c2 = idx.exact_channel_cost(raw, target, scheme, FuzzyConfig::default(), false, cfg);
        assert_eq!(c1, c2, "shuangpin parity mismatch for {scheme:?} {raw}");
    }
}

#[test]
fn e2e_3110_english_canonical_case_and_en_multi_seam_parity() {
    let idx = shared_flight_index();
    assert_eq!(idx.canonical_en_case("github"), Some("GitHub"));
    assert_eq!(idx.canonical_en_case("macos"), Some("macOS"));
    assert!(idx.lookup_en_multi("reviewpr").is_some());
    assert_eq!(idx.complete_en_prefix("gith"), Some("GitHub"));
    assert_eq!(idx.complete_en_prefix("maco"), Some("macOS"));
    let lat = idx.build_token_lattice(
        "github",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
    );
    assert!(lat[0].iter().any(|e| e.is_english && e.end == 6));
}

#[test]
fn e2e_3111_skeleton_lookup_and_skeleton_lattice_parity() {
    let idx = shared_flight_index();
    let sk = idx.lookup_skeleton("dc");
    assert!(
        sk.iter().any(|&id| idx.token_str(id) == "端侧"),
        "skeleton `dc` must index `端侧`"
    );
    let slat = idx.build_skeleton_lattice("dclh", false);
    assert!(
        slat[0]
            .iter()
            .any(|e| e.end == 2 && idx.token_str(e.token_id) == "端侧"),
        "skeleton lattice `dclh` must start with `端侧`"
    );
    assert!(
        slat[2]
            .iter()
            .any(|e| e.end == 4 && idx.token_str(e.token_id) == "量化"),
        "skeleton lattice `dclh` must continue with `量化`"
    );
}

#[test]
fn e2e_3112_is_target_in_lattice_matches_decode_reachability() {
    if !is_metal_available() {
        return;
    }
    let reranker = SafetensorsReranker::load_dir(shared_flight_dir()).unwrap();
    assert!(reranker.is_target_in_lattice(
        "duancelianghua",
        "端侧量化",
        ShuangpinScheme::Full,
        FuzzyConfig::default()
    ));
    assert!(reranker.is_target_in_lattice(
        "zhdao",
        "知道",
        ShuangpinScheme::Full,
        FuzzyConfig::default()
    ));
    assert!(!reranker.is_target_in_lattice(
        "duancelianghua",
        "神经网络",
        ShuangpinScheme::Full,
        FuzzyConfig::default()
    ));
}

#[test]
fn e2e_3113_scoring_modes_all_finite_and_open_matches_zero_closure() {
    if !is_metal_available() {
        return;
    }
    let mut reranker = SafetensorsReranker::load_dir(shared_flight_dir()).unwrap();
    let cands = vec!["端侧量化".into(), "端侧亮化".into(), "神经网络".into()];
    let s_closed = reranker.score_candidates_with_scoring_mode(
        "测试",
        "com.apple.Notes",
        &cands,
        ScoringMode::ClosedSentence,
    );
    let s_open = reranker.score_candidates_with_scoring_mode(
        "测试",
        "com.apple.Notes",
        &cands,
        ScoringMode::OpenContextual,
    );
    let s_prefix = reranker.score_candidates_with_scoring_mode(
        "测试",
        "com.apple.Notes",
        &cands,
        ScoringMode::BeamPrefixGuidance,
    );
    assert_eq!(s_closed.len(), 3);
    assert_eq!(s_open.len(), 3);
    assert_eq!(s_prefix.len(), 3);
    for scores in [&s_closed, &s_open, &s_prefix] {
        assert!(scores.iter().all(|v| v.is_finite()));
    }
    for (o, p) in s_open.iter().zip(&s_prefix) {
        assert!(p.abs() <= o.abs() + 1e-3);
    }
}

#[test]
fn e2e_3114_score_candidates_app_and_mode_wrappers_parity_no_lora() {
    if !is_metal_available() {
        return;
    }
    let mut reranker = SafetensorsReranker::load_dir(shared_flight_dir()).unwrap();
    let cands = vec!["端侧量化".into(), "神经网络".into()];
    let s0 = reranker.score_candidates("系统", &cands);
    let s1 = reranker.score_candidates_with_app("系统", "com.microsoft.VSCode", &cands);
    let s2 = reranker.score_candidates_with_mode("系统", "com.apple.Notes", &cands, false);
    let s3 = reranker.score_candidates_with_scoring_mode(
        "系统",
        "com.apple.Notes",
        &cands,
        ScoringMode::ClosedSentence,
    );
    for (a, b) in s0.iter().zip(&s1) {
        assert!((a - b).abs() < 1e-4);
    }
    for (a, b) in s0.iter().zip(&s2) {
        assert!((a - b).abs() < 1e-4);
    }
    for (a, b) in s0.iter().zip(&s3) {
        assert!((a - b).abs() < 1e-4);
    }
}

#[test]
fn e2e_3115_exact_bayesian_with_and_without_pinyin_seam_parity() {
    if !is_metal_available() {
        return;
    }
    let mut reranker = SafetensorsReranker::load_dir(shared_flight_dir()).unwrap();
    let cands = vec!["端侧量化".into(), "端侧亮化".into()];
    let b1 =
        reranker.score_candidates_exact_bayesian("系统", "", &cands, ScoringMode::ClosedSentence);
    let b2 = reranker.score_candidates_exact_bayesian_with_pinyin(
        "系统",
        "",
        "duancelianghua",
        ShuangpinScheme::Full,
        &cands,
        ScoringMode::ClosedSentence,
    );
    assert_eq!(b1.len(), 2);
    assert_eq!(b2.len(), 2);
    assert!(b1.iter().all(|v| v.is_finite()));
    assert!(b2.iter().all(|v| v.is_finite()));
    if !reranker.is_pinyin_conditioned() {
        for (x, y) in b1.iter().zip(&b2) {
            assert!((x - y).abs() < 1e-4);
        }
    }
}

#[test]
fn e2e_3116_apply_session_entity_bonus_monotonic_and_capped() {
    let mut cands = vec![mk_cand("端侧量化", -5.0, 14), mk_cand("端侧亮化", -4.9, 14)];
    let entities = vec!["端侧量化".to_string(), "端侧量化".to_string()];
    apply_session_entity_bonus(&entities, &mut cands);
    let boosted = cands.iter().find(|c| c.text == "端侧量化").unwrap();
    let untouched = cands.iter().find(|c| c.text == "端侧亮化").unwrap();
    assert!(boosted.score > -5.0, "matched entity must receive bonus");
    assert!(
        boosted.score - (-5.0) <= 5.0,
        "entity bonus must remain bounded"
    );
    assert!((untouched.score - (-4.9)).abs() < 1e-6);
}

#[test]
fn e2e_3117_prepare_dynamic_entities_and_decode_seam() {
    if !is_metal_available() {
        return;
    }
    let mut reranker = SafetensorsReranker::load_dir(shared_flight_dir()).unwrap();
    let entities = reranker.prepare_dynamic_entities(&[
        ("duancelianghua".into(), "端侧量化".into(), 2.5),
        ("shenjingwangluo".into(), "神经网络".into(), 1.8),
    ]);
    let proposals = vec![
        ("端侧量化".into(), 0.0, true),
        ("端侧亮化".into(), 0.0, true),
    ];
    let cands = reranker.decode_constrained_with_proposals_and_entities(
        "",
        "",
        "duancelianghua",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
        ScoringMode::ClosedSentence,
        8,
        &proposals,
        &entities,
    );
    assert!(!cands.is_empty());
    assert!(cands.iter().any(|c| c.text == "端侧量化"));
}

#[test]
fn e2e_3118_tier1_only_decode_equals_full_decode_when_no_tier2_attached() {
    if !is_metal_available() {
        return;
    }
    let mut reranker = SafetensorsReranker::load_dir(shared_flight_dir()).unwrap();
    assert!(reranker.tier2_stats().is_none());
    let proposals = vec![
        ("端侧量化".into(), 0.0, true),
        ("端侧亮化".into(), 0.0, true),
    ];
    let full = reranker.decode_constrained_with_proposals(
        "系统",
        "",
        "duancelianghua",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
        ScoringMode::ClosedSentence,
        6,
        &proposals,
    );
    reranker.trim_memory();
    let t1 = reranker.decode_constrained_with_proposals_tier1_only(
        "系统",
        "",
        "duancelianghua",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
        ScoringMode::ClosedSentence,
        6,
        &proposals,
    );
    assert_eq!(full.len(), t1.len());
    for (a, b) in full.iter().zip(&t1) {
        assert_eq!(a.text, b.text);
        assert!((a.score - b.score).abs() < 1e-3);
    }
}

#[test]
fn e2e_3119_beam_cancel_token_pre_cancelled_leaves_cache_clean() {
    if !is_metal_available() {
        return;
    }
    let mut reranker = SafetensorsReranker::load_dir(shared_flight_dir()).unwrap();
    let gen_counter = AtomicU64::new(5);
    let stale_tok = BeamCancelToken::new(&gen_counter, 4);
    assert!(stale_tok.is_cancelled());

    let cancelled = reranker.decode_constrained_with_proposals_and_entities_tier1_only_cancellable(
        "",
        "",
        "duancelianghua",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
        ScoringMode::ClosedSentence,
        6,
        &[],
        &[],
        Some(stale_tok),
    );
    assert!(
        cancelled.is_empty(),
        "pre-cancelled beam must abort cleanly"
    );

    let live_tok = BeamCancelToken::new(&gen_counter, 5);
    assert!(!live_tok.is_cancelled());
    let live = reranker.decode_constrained_with_proposals_and_entities_tier1_only_cancellable(
        "",
        "",
        "duancelianghua",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
        ScoringMode::ClosedSentence,
        6,
        &[],
        &[],
        Some(live_tok),
    );
    assert!(!live.is_empty(), "subsequent live decode must succeed");
}

#[test]
fn e2e_3120_incremental_beam_cache_equals_cold_decode_zero_bleed() {
    if !is_metal_available() {
        return;
    }
    let mut reranker = SafetensorsReranker::load_dir(shared_flight_dir()).unwrap();
    for prefix in ["duan", "duance", "duanceliang", "duancelianghua"] {
        let _ = decode_simple(&mut reranker, prefix, "系统", 6);
    }
    let warm = decode_simple(&mut reranker, "duancelianghua", "系统", 6);
    reranker.trim_memory();
    let cold = decode_simple(&mut reranker, "duancelianghua", "系统", 6);
    assert_eq!(warm.len(), cold.len());
    assert_eq!(warm[0].text, cold[0].text);
    assert!((warm[0].score - cold[0].score).abs() < 1e-2);
}

#[test]
fn e2e_3121_beam_cache_isolated_across_different_left_contexts() {
    if !is_metal_available() {
        return;
    }
    let mut reranker = SafetensorsReranker::load_dir(shared_flight_dir()).unwrap();
    let a1 = decode_simple(&mut reranker, "lianghua", "端侧", 6);
    let _b = decode_simple(&mut reranker, "lianghua", "春风", 6);
    let a2 = decode_simple(&mut reranker, "lianghua", "端侧", 6);
    assert_eq!(a1.len(), a2.len());
    for (x, y) in a1.iter().zip(&a2) {
        assert_eq!(x.text, y.text);
        assert!((x.score - y.score).abs() < 1e-3);
    }
}

#[test]
fn e2e_3122_lora_routing_effective_scale_equals_none_probs_identity() {
    let policies = [
        LoraRouting::Always,
        LoraRouting::Developer,
        LoraRouting::Classical,
    ];
    let apps = [
        "com.apple.Notes",
        "com.microsoft.VSCode",
        "com.mitchellh.ghostty",
        "com.apple.dt.Xcode",
    ];
    let contexts = ["", "端侧", "明月照大江，", "git commit -m "];
    let cands = vec!["春风吹又生".to_string()];
    for policy in policies {
        for app in apps {
            for ctx in contexts {
                let s1 = policy.effective_scale(1.5, app, ctx, &cands);
                let s2 = policy.effective_scale_with_probs(1.5, app, ctx, &cands, None);
                assert_eq!(s1.to_bits(), s2.to_bits());
            }
        }
    }
}

#[test]
fn e2e_3123_classical_structural_couplet_fallback_5_and_7_char_only() {
    let base = 1.2_f32;
    let c5 = vec!["明月照松间".to_string()];
    let c7 = vec!["恰似一江春水向".to_string()];
    let c4 = vec!["端侧量化".to_string()];

    let s5 = LoraRouting::Classical.effective_scale(base, "com.apple.Notes", "空山新雨后，", &c5);
    assert!((s5 - base * 0.75).abs() < 1e-5);

    let s7 =
        LoraRouting::Classical.effective_scale(base, "com.apple.Notes", "问君能有几多愁，", &c7);
    assert!((s7 - base * 0.75).abs() < 1e-5);

    let s4 = LoraRouting::Classical.effective_scale(base, "com.apple.Notes", "端侧量化，", &c4);
    assert!(s4.abs() < 1e-6);
}

#[test]
fn e2e_3124_compact_vocab_encode_deterministic_and_bos_consistent() {
    let dir = shared_flight_dir();
    let vocab_tokens: Vec<String> =
        serde_json::from_slice(&std::fs::read(dir.join("vocab.json")).unwrap()).unwrap();
    let vocab = CompactVocab::from_tokens(&vocab_tokens);
    let with_bos = vocab.encode("端侧量化", true);
    let no_bos = vocab.encode("端侧量化", false);
    assert_eq!(with_bos.len(), no_bos.len() + 1);
    assert_eq!(&with_bos[1..], &no_bos[..]);
    assert!(vocab.encode("", false).is_empty());
    assert_eq!(vocab.encode("", true).len(), 1);
}

#[test]
fn e2e_3125_tier2_attach_detach_reattach_stats_closure() {
    if !is_metal_available() {
        return;
    }
    let judge_dir = tempfile::tempdir().unwrap();
    write_synthetic_bidir_judge(judge_dir.path());
    let mut reranker = SafetensorsReranker::load_dir(shared_flight_dir()).unwrap();
    assert!(reranker.tier2_stats().is_none());
    reranker
        .attach_tier2(judge_dir.path(), Tier2Config::default())
        .unwrap();
    assert_eq!(reranker.tier2_stats(), Some((0, 0)));
    reranker.detach_tier2();
    assert!(reranker.tier2_stats().is_none());
    reranker
        .attach_tier2(judge_dir.path(), Tier2Config::default())
        .unwrap();
    assert_eq!(reranker.tier2_stats(), Some((0, 0)));
}

#[test]
fn e2e_3126_async_rerank_handle_matches_sync_reranker() {
    if !is_metal_available() {
        return;
    }
    let mut sync_r = SafetensorsReranker::load_dir(shared_flight_dir()).unwrap();
    let handle = AsyncRerankHandle::spawn_from_dir(shared_flight_dir()).unwrap();
    let cands = vec!["端侧量化".into(), "端侧亮化".into()];
    let sync_scores = sync_r.score_candidates("系统", &cands);
    let async_scores = handle.score_sync("系统", &cands);

    assert_eq!(async_scores.len(), sync_scores.len());
    for (a, b) in async_scores.iter().zip(&sync_scores) {
        assert!((a - b).abs() < 1e-3);
    }
}

#[test]
fn e2e_3127_async_route_a_decode_matches_sync_decode() {
    if !is_metal_available() {
        return;
    }
    let mut sync_r = SafetensorsReranker::load_dir(shared_flight_dir()).unwrap();
    let handle = AsyncRerankHandle::spawn_from_dir(shared_flight_dir()).unwrap();
    let sync_cands = decode_simple(&mut sync_r, "duancelianghua", "系统", 6);

    let async_cands = handle
        .decode_route_a_with_budget(
            RouteADecodeRequest {
                app_bundle_id: String::new(),
                left_context: "系统".into(),
                raw_input: "duancelianghua".into(),
                scheme: ShuangpinScheme::Full,
                fuzzy: FuzzyConfig::default(),
                pangu_spacing: false,
                scoring_mode: ScoringMode::ClosedSentence,
                beam_width: 6,
                extra_stage1_candidates: Vec::new(),
                session_entities: Vec::new(),
                dynamic_entities: Vec::new(),
            },
            Duration::from_secs(5),
        )
        .unwrap();
    assert_eq!(async_cands.len(), sync_cands.len());
    assert_eq!(async_cands[0].text, sync_cands[0].text);
}

#[test]
fn e2e_3128_async_ghost_and_voice_rescue_seam_parity() {
    if !is_metal_available() {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    copy_dir_files(shared_flight_dir(), tmp.path());
    let cfg = load_model_cfg(tmp.path());
    write_smart_punct_head(
        &tmp.path().join("smart_punct_head_fp16.safetensors"),
        cfg.hidden_size,
        3,
    );
    let handle = AsyncRerankHandle::spawn_from_dir(tmp.path()).unwrap();
    assert!(handle.has_neural_ghost());
    assert!(handle.try_submit_ghost(GhostJob {
        session_id: 1,
        generation_id: 3,
        left_context: "端侧量化模型".into(),
        enable_eagle: false,
        enable_smart_punct: true,
    }));
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut ghost_hit = None;
    while Instant::now() < deadline && ghost_hit.is_none() {
        if let Some(g) = handle.drain_ghost_results().into_iter().next() {
            ghost_hit = Some(g);
        } else {
            thread::sleep(Duration::from_millis(5));
        }
    }
    let gres = ghost_hit.unwrap();
    assert_eq!(gres.generation_id, 3);
    assert_eq!(gres.ghost_text, "？");

    let rescue_client = handle.voice_rescue_client();
    let vres = rescue_client
        .rescue_voice_draft_sync(
            VoiceLmRescueRequest {
                left_context: "系统".into(),
                draft: "端侧量化模型".into(),
                protect_terms: vec!["端侧量化".into()],
                time_budget_ms: 0,
            },
            Duration::from_secs(5),
        )
        .unwrap();
    assert_eq!(vres.rescued_draft.chars().count(), 6);
}

#[test]
fn e2e_3129_channel_config_and_beam_config_roundtrip_on_reranker() {
    if !is_metal_available() {
        return;
    }
    let mut reranker = SafetensorsReranker::load_dir(shared_flight_dir()).unwrap();
    let mut ch = reranker.channel_config();
    ch.polyphone_prior_scale = 0.60;
    ch.allow_mixed_jianpin = true;
    reranker.set_channel_config(ch);
    assert!((reranker.channel_config().polyphone_prior_scale - 0.60).abs() < 1e-6);
    assert!(reranker.channel_config().allow_mixed_jianpin);

    let mut bm = reranker.beam_config();
    bm.max_early_beam = 24;
    reranker.set_beam_config(bm);
    assert_eq!(reranker.beam_config().max_early_beam, 24);
}

#[test]
fn e2e_3130_score_mean_char_logprob_bounds_and_determinism() {
    if !is_metal_available() {
        return;
    }
    let mut reranker = SafetensorsReranker::load_dir(shared_flight_dir()).unwrap();
    let cands = vec!["端侧量化".to_string()];
    let m1 = reranker.score_mean_char_logprob("系统", &cands)[0].unwrap();
    let m2 = reranker.score_mean_char_logprob("系统", &cands)[0].unwrap();
    assert!(m1.is_finite() && m1 <= 0.0);
    assert!((m1 - m2).abs() < 1e-5);
}

#[test]
fn e2e_3131_lora_mount_changes_scores_deterministically_by_app_routing() {
    if !is_metal_available() {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    copy_dir_files(shared_flight_dir(), tmp.path());
    let cfg = load_model_cfg(tmp.path());
    let lora_path = tmp.path().join("dev_lora.safetensors");
    write_demo_lora(&lora_path, cfg.hidden_size, cfg.intermediate_size, 1.8, 1);

    let mut base_r = SafetensorsReranker::load_dir(tmp.path()).unwrap();
    let mut lora_r = SafetensorsReranker::load_dir_with_loras(
        tmp.path(),
        &[LoraMountSpec {
            id: "dev".into(),
            path: lora_path,
            scale: 1.5,
            routing: LoraRouting::Developer,
        }],
    )
    .unwrap();
    assert_eq!(base_r.lora_count(), 0);
    assert_eq!(lora_r.lora_count(), 1);

    let cands = vec!["端侧量化".into(), "神经网络".into()];
    let base_prose = base_r.score_candidates_with_app("今天", "com.apple.Notes", &cands);
    let lora_prose = lora_r.score_candidates_with_app("今天", "com.apple.Notes", &cands);
    for (a, b) in base_prose.iter().zip(&lora_prose) {
        assert!((a - b).abs() < 1e-3, "inactive dev LoRA must match base");
    }

    let lora_ide = lora_r.score_candidates_with_app("review PR ", "com.microsoft.VSCode", &cands);
    assert!(lora_ide.iter().all(|v| v.is_finite()));
}

#[test]
fn e2e_3132_dual_lora_simplex_mounting_and_count_seam() {
    if !is_metal_available() {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    copy_dir_files(shared_flight_dir(), tmp.path());
    let cfg = load_model_cfg(tmp.path());
    let dev_p = tmp.path().join("dev.safetensors");
    let cls_p = tmp.path().join("cls.safetensors");
    write_demo_lora(&dev_p, cfg.hidden_size, cfg.intermediate_size, 1.0, 1);
    write_demo_lora(&cls_p, cfg.hidden_size, cfg.intermediate_size, 1.0, 2);

    let mut r = SafetensorsReranker::load_dir_native_metal_with_loras(
        tmp.path(),
        &[
            LoraMountSpec {
                id: "dev".into(),
                path: dev_p,
                scale: 1.2,
                routing: LoraRouting::Developer,
            },
            LoraMountSpec {
                id: "cls".into(),
                path: cls_p,
                scale: 1.2,
                routing: LoraRouting::Classical,
            },
        ],
    )
    .unwrap();
    assert!(r.is_native_metal());
    assert_eq!(r.lora_count(), 2);
    let s = r.score_candidates_with_app(
        "明月照大江，",
        "com.apple.Notes",
        &["春风吹又生".into(), "端侧量化".into()],
    );
    assert!(s.iter().all(|v| v.is_finite()));
}

#[test]
fn e2e_3133_polyphone_prior_scale_zero_disables_archaic_penalty_cleanly() {
    let idx = shared_flight_index();
    let zero_cfg = ChannelConfig {
        polyphone_prior_scale: 0.0,
        ..ChannelConfig::default()
    };
    let lat = idx.build_token_lattice_with_config(
        "ji",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
        zero_cfg,
    );
    let gei_edge = lat[0]
        .iter()
        .find(|e| idx.token_str(e.token_id) == "给")
        .unwrap();
    assert!(gei_edge.channel_cost.abs() < 1e-6);
}

#[test]
fn e2e_3134_polyphone_prior_scale_linear_proportionality_oracle() {
    let idx = shared_flight_index();
    for scale in [0.25_f32, 0.45, 0.80, 1.0] {
        let lat = idx.build_token_lattice_with_config(
            "kuai",
            ShuangpinScheme::Full,
            FuzzyConfig::default(),
            false,
            ChannelConfig {
                polyphone_prior_scale: scale,
                ..ChannelConfig::default()
            },
        );
        let hui_edge = lat[0]
            .iter()
            .find(|e| idx.token_str(e.token_id) == "会")
            .unwrap();
        assert!(
            (hui_edge.channel_cost - (-10.0 * scale)).abs() < 1e-4,
            "scale={scale}: got {}",
            hui_edge.channel_cost
        );
    }
}

#[test]
fn e2e_3135_english_split_penalty_seam_between_lattice_and_cost() {
    let idx = shared_flight_index();
    let cfg = ChannelConfig::default();
    let lat = idx.build_token_lattice_with_config(
        "reviewpr",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
        cfg,
    );
    assert!(
        lat[0].iter().any(|e| e.is_english && e.end == 6),
        "review token must span 0..6"
    );
    assert!(
        lat[6].iter().any(|e| e.is_english && e.end == 8),
        "pr token must span 6..8"
    );
}

#[test]
fn e2e_3136_trim_memory_idempotent_and_preserves_scores() {
    if !is_metal_available() {
        return;
    }
    let mut r = SafetensorsReranker::load_dir(shared_flight_dir()).unwrap();
    let cands = vec!["端侧量化".into(), "神经网络".into()];
    let before = r.score_candidates("系统", &cands);
    r.trim_memory();
    r.trim_memory();
    let after = r.score_candidates("系统", &cands);
    for (a, b) in before.iter().zip(&after) {
        assert!((a - b).abs() < 1e-4);
    }
}

#[test]
fn e2e_3137_voice_surprisal_spans_cover_utf8_char_indices_monotonically() {
    if !is_metal_available() {
        return;
    }
    let mut r = SafetensorsReranker::load_dir(shared_flight_dir()).unwrap();
    let draft = "端侧量化神经网络模型";
    let surp = r.score_token_surprisals("测试", draft).unwrap();
    let mut prev_end = 0usize;
    for tok in &surp {
        assert!(tok.char_start >= prev_end);
        assert!(tok.char_end > tok.char_start);
        assert!(tok.char_end <= draft.chars().count());
        assert!(tok.nll.is_finite() && tok.nll >= 0.0);
        prev_end = tok.char_end;
    }
    assert_eq!(prev_end, draft.chars().count());
}

#[test]
fn e2e_3138_decode_deterministic_tie_breaking_across_repeated_calls() {
    if !is_metal_available() {
        return;
    }
    let mut r = SafetensorsReranker::load_dir(shared_flight_dir()).unwrap();
    let first = decode_simple(&mut r, "shenjingwangluo", "", 6);
    for _ in 0..5 {
        r.trim_memory();
        let next = decode_simple(&mut r, "shenjingwangluo", "", 6);
        assert_eq!(first.len(), next.len());
        for (a, b) in first.iter().zip(&next) {
            assert_eq!(a.text, b.text);
            assert!((a.score - b.score).abs() < 1e-4);
        }
    }
}

// ============================================================================
// Axis K: Longitudinal 50–200 Turn Sessions, Evolution & Anti-Poisoning Closure
// (E2E-3139 .. E2E-3170, 32 tests)
// ============================================================================

#[test]
fn e2e_3139_120_turn_continuous_score_candidates_zero_state_drift() {
    if !is_metal_available() {
        return;
    }
    let mut r = SafetensorsReranker::load_dir(shared_flight_dir()).unwrap();
    let cands = vec!["端侧量化".into(), "端侧亮化".into(), "神经网络".into()];
    let baseline = r.score_candidates("系统测试", &cands);
    let contexts = [
        "系统测试",
        "神经网络",
        "明月照大江，",
        "review PR ",
        "端侧模型",
    ];
    for turn in 0..120 {
        let ctx = contexts[turn % contexts.len()];
        let sc = r.score_candidates(ctx, &cands);
        assert_eq!(sc.len(), 3);
        assert!(sc.iter().all(|v| v.is_finite()));
        if turn % contexts.len() == 0 {
            for (a, b) in sc.iter().zip(&baseline) {
                assert!((a - b).abs() < 1e-3, "drift at turn {turn}");
            }
        }
    }
}

#[test]
fn e2e_3140_100_turn_incremental_preedit_and_backspace_zero_cache_bleed() {
    if !is_metal_available() {
        return;
    }
    let mut r = SafetensorsReranker::load_dir(shared_flight_dir()).unwrap();
    let words = ["duance", "lianghua", "shenjing", "wangluo", "zhidao"];
    let baseline: Vec<String> = words
        .iter()
        .map(|w| {
            r.trim_memory();
            decode_simple(&mut r, w, "", 4)[0].text.clone()
        })
        .collect();

    for turn in 0..100 {
        let idx = turn % words.len();
        let w = words[idx];
        for len in 2..=w.len() {
            let _ = decode_simple(&mut r, &w[..len], "", 4);
        }
        let final_cands = decode_simple(&mut r, w, "", 4);
        assert_eq!(
            final_cands[0].text, baseline[idx],
            "cache bleed at turn {turn} word {w}"
        );
    }
}

#[test]
fn e2e_3141_200_turn_lora_routing_dynamic_context_shift_stability() {
    let apps = [
        "com.apple.Notes",
        "com.microsoft.VSCode",
        "com.mitchellh.ghostty",
        "com.apple.TextEdit",
    ];
    let ctxs = [
        ("今天测试", vec!["量化".into()]),
        ("review PR ", vec!["GitHub".into()]),
        ("空山新雨后，", vec!["天气晚来秋".into()]),
        ("系统架构优化方案", vec!["端侧量化推理".into()]),
    ];
    for turn in 0..200 {
        let app = apps[turn % apps.len()];
        let (ctx, cands) = &ctxs[(turn / 2) % ctxs.len()];
        let p_dev = ((turn % 10) as f32) / 10.0;
        let p_cls = (((turn + 3) % 10) as f32) / 10.0;
        let p_gen = (1.0 - p_dev - p_cls).max(0.0);
        for policy in [
            LoraRouting::Always,
            LoraRouting::Developer,
            LoraRouting::Classical,
        ] {
            let s = policy.effective_scale_with_probs(
                1.5,
                app,
                ctx,
                cands,
                Some([p_gen, p_cls, p_dev]),
            );
            assert!(s.is_finite() && (0.0..=1.5001).contains(&s));
        }
    }
}

#[test]
fn e2e_3142_80_turn_smart_punct_and_ghost_streaming_closure() {
    if !is_metal_available() {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    copy_dir_files(shared_flight_dir(), tmp.path());
    let cfg = load_model_cfg(tmp.path());
    write_smart_punct_head(
        &tmp.path().join("smart_punct_head_fp16.safetensors"),
        cfg.hidden_size,
        3,
    );
    write_synthetic_eagle(tmp.path(), cfg.hidden_size, cfg.intermediate_size);
    let r = SafetensorsReranker::load_dir(tmp.path()).unwrap();

    let ctxs = ["端侧量化模型", "神经网络系统", "知道一些方法", "review PR"];
    for turn in 0..80 {
        let g = r.predict_post_commit_ghost(ctxs[turn % ctxs.len()], true, true);
        if turn % 4 == 3 {
            assert!(g.is_none());
        } else {
            assert_eq!(g.as_deref(), Some("？"));
        }
    }
}

#[test]
fn e2e_3143_lora_hot_swap_and_exact_rollback_to_base() {
    if !is_metal_available() {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    copy_dir_files(shared_flight_dir(), tmp.path());
    let cfg = load_model_cfg(tmp.path());
    let lora_a = tmp.path().join("a.safetensors");
    let lora_b = tmp.path().join("b.safetensors");
    write_demo_lora(&lora_a, cfg.hidden_size, cfg.intermediate_size, 1.5, 1);
    write_demo_lora(&lora_b, cfg.hidden_size, cfg.intermediate_size, 2.0, 2);

    let cands = vec!["端侧量化".into(), "端侧亮化".into()];
    let base_scores = SafetensorsReranker::load_dir(tmp.path())
        .unwrap()
        .score_candidates("系统", &cands);

    for cycle in 0..3 {
        let spec = LoraMountSpec {
            id: format!("cycle-{cycle}"),
            path: if cycle % 2 == 0 {
                lora_a.clone()
            } else {
                lora_b.clone()
            },
            scale: 1.4,
            routing: LoraRouting::Always,
        };
        let mut mounted = SafetensorsReranker::load_dir_with_loras(tmp.path(), &[spec]).unwrap();
        let ms = mounted.score_candidates("系统", &cands);
        assert!(ms.iter().all(|v| v.is_finite()));
    }

    let rolled_back = SafetensorsReranker::load_dir(tmp.path())
        .unwrap()
        .score_candidates("系统", &cands);
    for (a, b) in base_scores.iter().zip(&rolled_back) {
        assert!((a - b).abs() < 1e-4);
    }
}

#[test]
fn e2e_3144_micro_lora_evolution_train_mount_and_rollback() {
    if !is_metal_available() {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    copy_dir_files(shared_flight_dir(), tmp.path());
    let out_lora = tmp.path().join("personal_bi12l.safetensors");
    let sentences: Vec<String> = (0..12)
        .map(|i| {
            if i % 2 == 0 {
                "端侧量化神经网络模型".to_string()
            } else {
                "知道系统代码测试".to_string()
            }
        })
        .collect();
    let cfg = MicroLoraTrainConfig {
        steps: 2,
        ..MicroLoraTrainConfig::default()
    };
    let stats = train_personal_bi12l_lora(tmp.path(), &sentences, &out_lora, &cfg, None).unwrap();
    assert!(stats.steps_run >= 1);
    assert!(out_lora.is_file());

    let mut r = SafetensorsReranker::load_dir_with_loras(
        tmp.path(),
        &[LoraMountSpec {
            id: "personal".into(),
            path: out_lora,
            scale: 1.0,
            routing: LoraRouting::Always,
        }],
    )
    .unwrap();
    let sc = r.score_candidates("端侧", &["量化".into(), "亮化".into()]);
    assert!(sc.iter().all(|v| v.is_finite()));
}

#[test]
fn e2e_3145_micro_lora_training_immediate_cancel_flag_honored() {
    if !is_metal_available() {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    copy_dir_files(shared_flight_dir(), tmp.path());
    let out_lora = tmp.path().join("cancelled_lora.safetensors");
    let sentences = vec!["端侧量化神经网络".to_string(), "知道模型测试".to_string()];
    let cancel = AtomicBool::new(true);
    let cfg = MicroLoraTrainConfig {
        steps: 5,
        ..MicroLoraTrainConfig::default()
    };
    let res = train_personal_bi12l_lora(tmp.path(), &sentences, &out_lora, &cfg, Some(&cancel));
    if let Ok(stats) = res {
        assert!(stats.cancelled || stats.steps_run == 0);
    }
}

#[test]
fn e2e_3146_60_turn_tier2_rerank_and_periodic_trim_memory() {
    if !is_metal_available() {
        return;
    }
    let judge_dir = tempfile::tempdir().unwrap();
    write_synthetic_bidir_judge(judge_dir.path());
    let mut r = SafetensorsReranker::load_dir(shared_flight_dir()).unwrap();
    r.attach_tier2(judge_dir.path(), Tier2Config::default())
        .unwrap();

    for turn in 0..60 {
        let mut cands = vec![
            mk_cand("端侧量化", -2.0, 14),
            mk_cand("端侧亮化", -2.05, 14),
        ];
        r.rerank_with_tier2(
            "神经网络",
            "duancelianghua",
            ShuangpinScheme::Full,
            ScoringMode::ClosedSentence,
            &mut cands,
        );
        assert!(cands.iter().all(|c| c.score.is_finite()));
        if turn % 15 == 14 {
            r.trim_memory();
        }
    }
    let (calls, _) = r.tier2_stats().unwrap();
    assert_eq!(calls, 60);
}

#[test]
fn e2e_3147_150_turn_session_entity_bonus_rotation_anti_poisoning() {
    let mut rotating: Vec<String> = Vec::new();
    for turn in 0..150 {
        if turn % 3 == 0 {
            rotating.push("端侧量化".to_string());
        } else {
            rotating.push(format!("实体{turn}"));
        }
        if rotating.len() > 32 {
            rotating.remove(0);
        }
        let mut cands = vec![mk_cand("端侧量化", -4.0, 14), mk_cand("端侧亮化", -4.0, 14)];
        apply_session_entity_bonus(&rotating, &mut cands);
        let q = cands.iter().find(|c| c.text == "端侧量化").unwrap();
        let l = cands.iter().find(|c| c.text == "端侧亮化").unwrap();
        assert!(
            q.score - (-4.0) <= 5.0,
            "turn {turn}: bonus overflow {}",
            q.score - (-4.0)
        );
        assert!((l.score - (-4.0)).abs() < 1e-6);
    }
}

#[test]
fn e2e_3148_80_turn_voice_lm_rescue_zero_cross_turn_bleed() {
    if !is_metal_available() {
        return;
    }
    let mut r = SafetensorsReranker::load_dir(shared_flight_dir()).unwrap();
    let drafts = [
        ("端侧", "量化模型测试", vec!["量化".into()]),
        ("神经", "网络系统代码", vec!["网络".into()]),
        ("知道", "一些简单方法", vec!["一些".into()]),
        ("南方", "兰方端侧量化", vec!["兰方".into()]),
    ];
    for turn in 0..80 {
        let (ctx, draft, prot) = &drafts[turn % drafts.len()];
        let res = r.analyze_and_rescue_voice_draft(&VoiceLmRescueRequest {
            left_context: (*ctx).to_string(),
            draft: (*draft).to_string(),
            protect_terms: prot.clone(),
            time_budget_ms: 0,
        });
        assert_eq!(res.rescued_draft.chars().count(), draft.chars().count());
        assert!(res.rescued_draft.contains(&prot[0]));
        assert!(res.max_span_nll.is_finite());
    }
}

#[test]
fn e2e_3149_200_turn_trie_polyphone_vs_compound_interleaving_invariants() {
    let idx = shared_flight_index();
    let cases = [
        ("ji", "给", false),
        ("gongji", "供给", true),
        ("kuai", "会", false),
        ("kuaiji", "会计", true),
        ("di", "的", false),
        ("dique", "的确", true),
        ("shui", "说", false),
        ("shuifu", "说服", true),
        ("bi", "秘", false),
        ("bilu", "秘鲁", true),
    ];
    for turn in 0..200 {
        let (py, surface, is_compound) = cases[turn % cases.len()];
        let cost = chan_cost(
            idx,
            py,
            surface,
            ShuangpinScheme::Full,
            FuzzyConfig::default(),
            false,
        )
        .unwrap();
        if is_compound {
            assert!(cost.abs() < 1e-5, "turn {turn} compound {surface}: {cost}");
        } else {
            assert!(cost <= -4.4, "turn {turn} archaic {surface}: {cost}");
        }
    }
}

#[test]
fn e2e_3150_60_turn_async_worker_superseding_generations_and_shutdown() {
    if !is_metal_available() {
        return;
    }
    let handle = AsyncRerankHandle::spawn_from_dir(shared_flight_dir()).unwrap();
    for gen_id in 1..=60u64 {
        let _ = handle.submit(RerankJob {
            session_id: 1,
            generation_id: gen_id,
            app_bundle_id: String::new(),
            left_context: "系统".into(),
            candidate_texts: vec!["端侧".into(), "神经".into()],
            scoring_mode: ScoringMode::ClosedSentence,
            dispatched_at: Instant::now(),
        });
    }
    let sc = handle.score_sync("系统", &["端侧".into(), "神经".into()]);
    assert!(sc.iter().all(|v| v.is_finite()));
    let _ = handle.drain_results();
    drop(handle);
}

#[test]
fn e2e_3151_100_turn_fuzzy_toggle_on_off_zero_sticky_state() {
    let idx = shared_flight_index();
    let off = FuzzyConfig::default();
    let on = FuzzyConfig::classic();
    for turn in 0..100 {
        if turn % 2 == 0 {
            assert!(chan_cost(idx, "lanfang", "南方", ShuangpinScheme::Full, off, false).is_none());
        } else {
            let c = chan_cost(idx, "lanfang", "南方", ShuangpinScheme::Full, on, false).unwrap();
            assert!(c < 0.0 && c > -2.0);
        }
    }
}

#[test]
fn e2e_3152_100_turn_traditional_toggle_on_off_zero_bleed() {
    let idx = shared_flight_index();
    for turn in 0..100 {
        let is_trad = turn % 2 == 1;
        let c = chan_cost(
            idx,
            "wang",
            "網",
            ShuangpinScheme::Full,
            FuzzyConfig::default(),
            is_trad,
        )
        .unwrap();
        if is_trad {
            assert!(c.abs() < 1e-5);
        } else {
            assert!(c <= -4.5);
        }
    }
}

#[test]
fn e2e_3153_80_turn_mixed_jianpin_toggle_zero_bleed() {
    let idx = shared_flight_index();
    for turn in 0..80 {
        let allow = turn % 2 == 1;
        let lat = idx.build_token_lattice_with_config(
            "kyi",
            ShuangpinScheme::Full,
            FuzzyConfig::default(),
            false,
            ChannelConfig {
                allow_mixed_jianpin: allow,
                ..ChannelConfig::default()
            },
        );
        let has_keyi = lat[0]
            .iter()
            .any(|e| e.end == 3 && idx.token_str(e.token_id) == "可以");
        assert_eq!(has_keyi, allow, "turn {turn}");
    }
}

#[test]
fn e2e_3154_60_turn_scoring_mode_cycling_without_closure_bleed() {
    if !is_metal_available() {
        return;
    }
    let mut r = SafetensorsReranker::load_dir(shared_flight_dir()).unwrap();
    let cands = vec!["端侧量化".into(), "端侧亮化".into()];
    let ref_closed =
        r.score_candidates_with_scoring_mode("测试", "", &cands, ScoringMode::ClosedSentence);
    let ref_open =
        r.score_candidates_with_scoring_mode("测试", "", &cands, ScoringMode::OpenContextual);
    let modes = [
        ScoringMode::ClosedSentence,
        ScoringMode::OpenContextual,
        ScoringMode::BeamPrefixGuidance,
    ];
    for turn in 0..60 {
        let mode = modes[turn % 3];
        let sc = r.score_candidates_with_scoring_mode("测试", "", &cands, mode);
        if mode == ScoringMode::ClosedSentence {
            assert!((sc[0] - ref_closed[0]).abs() < 1e-3);
        } else if mode == ScoringMode::OpenContextual {
            assert!((sc[0] - ref_open[0]).abs() < 1e-3);
        }
    }
}

#[test]
fn e2e_3155_100_turn_healed_boundary_context_switching() {
    let idx = shared_flight_index();
    for turn in 0..100 {
        if turn % 2 == 0 {
            let h = idx.find_healed_boundary_matches(
                '一',
                "xie",
                ShuangpinScheme::Full,
                FuzzyConfig::default(),
                false,
            );
            assert!(h.iter().any(|x| x.1 == "些"));
        } else {
            let h = idx.find_healed_boundary_matches(
                '端',
                "xie",
                ShuangpinScheme::Full,
                FuzzyConfig::default(),
                false,
            );
            assert!(h.is_empty());
        }
    }
}

#[test]
fn e2e_3156_50_turn_dynamic_entity_decode_with_evolving_scores() {
    if !is_metal_available() {
        return;
    }
    let mut r = SafetensorsReranker::load_dir(shared_flight_dir()).unwrap();
    let proposals = vec![
        ("端侧量化".into(), 0.0, true),
        ("端侧亮化".into(), 0.0, true),
    ];
    for turn in 0..50 {
        let boost = ((turn % 5) as f32) * 0.5;
        let ents =
            r.prepare_dynamic_entities(&[("duancelianghua".into(), "端侧量化".into(), boost)]);
        let cands = r.decode_constrained_with_proposals_and_entities(
            "",
            "",
            "duancelianghua",
            ShuangpinScheme::Full,
            FuzzyConfig::default(),
            false,
            ScoringMode::ClosedSentence,
            6,
            &proposals,
            &ents,
        );
        assert!(!cands.is_empty());
        assert!(cands.iter().all(|c| c.score.is_finite()));
    }
}

#[test]
fn e2e_3157_80_turn_router_head_domain_switching_stability() {
    if !is_metal_available() {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    copy_dir_files(shared_flight_dir(), tmp.path());
    let cfg = load_model_cfg(tmp.path());
    write_lora_router_head(
        &tmp.path().join("lora_router_head_fp16.safetensors"),
        cfg.hidden_size,
        1,
    );
    let r = SafetensorsReranker::load_dir(tmp.path()).unwrap();
    let inputs = ["明月春风", "端侧量化", "review PR", "系统测试"];
    for turn in 0..80 {
        let p = r.predict_domain_probs(inputs[turn % inputs.len()]).unwrap();
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-3);
        assert!(p[1] > 0.90);
    }
}

#[test]
fn e2e_3158_100_turn_beam_cancel_and_resume_lifecycle() {
    if !is_metal_available() {
        return;
    }
    let mut r = SafetensorsReranker::load_dir(shared_flight_dir()).unwrap();
    let gen_counter = AtomicU64::new(0);
    for turn in 1..=100u64 {
        gen_counter.store(turn, Ordering::SeqCst);
        let tok = if turn.is_multiple_of(3) {
            BeamCancelToken::new(&gen_counter, turn - 1)
        } else {
            BeamCancelToken::new(&gen_counter, turn)
        };
        let out = r.decode_constrained_with_proposals_and_entities_tier1_only_cancellable(
            "",
            "",
            "duance",
            ShuangpinScheme::Full,
            FuzzyConfig::default(),
            false,
            ScoringMode::ClosedSentence,
            4,
            &[],
            &[],
            Some(tok),
        );
        if turn.is_multiple_of(3) {
            assert!(out.is_empty());
        } else {
            assert!(!out.is_empty());
        }
    }
}

#[test]
fn e2e_3159_50_turn_async_route_a_stream_with_trim_memory() {
    if !is_metal_available() {
        return;
    }
    let handle = AsyncRerankHandle::spawn_from_dir(shared_flight_dir()).unwrap();
    for turn in 1..=50u64 {
        let cands = handle
            .decode_route_a_with_budget(
                RouteADecodeRequest {
                    app_bundle_id: String::new(),
                    left_context: "系统".into(),
                    raw_input: if turn.is_multiple_of(2) {
                        "duance".into()
                    } else {
                        "lianghua".into()
                    },
                    scheme: ShuangpinScheme::Full,
                    fuzzy: FuzzyConfig::default(),
                    pangu_spacing: false,
                    scoring_mode: ScoringMode::ClosedSentence,
                    beam_width: 4,
                    extra_stage1_candidates: Vec::new(),
                    session_entities: Vec::new(),
                    dynamic_entities: Vec::new(),
                },
                Duration::from_secs(5),
            )
            .unwrap();
        assert!(!cands.is_empty());
        if turn.is_multiple_of(10) {
            handle.trim_memory();
        }
    }
}

#[test]
fn e2e_3160_100_turn_compact_vocab_encode_memory_stability() {
    let dir = shared_flight_dir();
    let vocab_tokens: Vec<String> =
        serde_json::from_slice(&std::fs::read(dir.join("vocab.json")).unwrap()).unwrap();
    let vocab = CompactVocab::from_tokens(&vocab_tokens);
    let samples = ["端侧量化", "神经网络模型", "GitHub macOS", "会计说服秘鲁"];
    let baseline: Vec<Vec<u32>> = samples.iter().map(|s| vocab.encode(s, true)).collect();
    for turn in 0..100 {
        let i = turn % samples.len();
        assert_eq!(vocab.encode(samples[i], true), baseline[i]);
    }
}

#[test]
fn e2e_3161_60_turn_tier2_attach_detach_cycle_with_decode() {
    if !is_metal_available() {
        return;
    }
    let judge_dir = tempfile::tempdir().unwrap();
    write_synthetic_bidir_judge(judge_dir.path());
    let mut r = SafetensorsReranker::load_dir(shared_flight_dir()).unwrap();
    for turn in 0..60 {
        if turn % 10 == 0 {
            r.attach_tier2(judge_dir.path(), Tier2Config::default())
                .unwrap();
        } else if turn % 10 == 5 {
            r.detach_tier2();
        }
        let c = decode_simple(&mut r, "duance", "系统", 4);
        assert!(!c.is_empty());
    }
}

#[test]
fn e2e_3162_100_turn_channel_config_mutation_and_restore() {
    if !is_metal_available() {
        return;
    }
    let mut r = SafetensorsReranker::load_dir(shared_flight_dir()).unwrap();
    let orig = r.channel_config();
    for turn in 0..100 {
        let mut cfg = orig;
        cfg.allow_mixed_jianpin = turn % 2 == 0;
        cfg.enable_canonical_neighbor_typos = turn % 3 == 0;
        r.set_channel_config(cfg);
        assert_eq!(r.channel_config().allow_mixed_jianpin, turn % 2 == 0);
    }
    r.set_channel_config(orig);
    assert_eq!(r.channel_config(), orig);
}

#[test]
fn e2e_3163_100_turn_english_multi_and_prefix_completion_stability() {
    let idx = shared_flight_index();
    let prefixes = [
        ("gith", Some("GitHub")),
        ("maco", Some("macOS")),
        ("zzz", None),
    ];
    for turn in 0..100 {
        let (p, expected) = prefixes[turn % prefixes.len()];
        assert_eq!(idx.complete_en_prefix(p), expected);
    }
}

#[test]
fn e2e_3164_60_turn_exact_bayesian_with_rotating_context_lengths() {
    if !is_metal_available() {
        return;
    }
    let mut r = SafetensorsReranker::load_dir(shared_flight_dir()).unwrap();
    let cands = vec!["端侧量化".into(), "神经网络".into()];
    let mut ctx = String::new();
    for turn in 0..60 {
        if turn % 10 == 0 {
            ctx.clear();
        } else {
            ctx.push_str("端侧量化");
        }
        let sc = r.score_candidates_exact_bayesian(&ctx, "", &cands, ScoringMode::ClosedSentence);
        assert_eq!(sc.len(), 2);
        assert!(sc.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn e2e_3165_80_turn_skeleton_lattice_continuous_abbreviations() {
    let idx = shared_flight_index();
    let abbrevs = ["dc", "lh", "sj", "wl", "dclh", "sjwl"];
    for turn in 0..80 {
        let ab = abbrevs[turn % abbrevs.len()];
        let lat = idx.build_skeleton_lattice(ab, false);
        assert_eq!(lat.len(), ab.len());
        assert!(!lat[0].is_empty(), "turn {turn} abbrev `{ab}` empty");
    }
}

#[test]
fn e2e_3166_50_turn_voice_surprisal_sliding_context_window() {
    if !is_metal_available() {
        return;
    }
    let mut r = SafetensorsReranker::load_dir(shared_flight_dir()).unwrap();
    let mut history = String::new();
    for turn in 0..50 {
        let draft = if turn % 2 == 0 {
            "端侧量化模型"
        } else {
            "神经网络系统"
        };
        let surp = r.score_token_surprisals(&history, draft).unwrap();
        assert!(!surp.is_empty());
        assert!(surp.iter().all(|t| t.nll.is_finite() && t.nll >= 0.0));
        history.push_str(draft);
        if history.chars().count() > 40 {
            history = history.chars().skip(20).collect();
        }
    }
}

#[test]
fn e2e_3167_100_turn_bound_polyphone_lookup_with_mixed_schemes() {
    let idx = shared_flight_index();
    for turn in 0..100 {
        let scheme = match turn % 3 {
            0 => ShuangpinScheme::Full,
            1 => ShuangpinScheme::Xiaohe,
            _ => ShuangpinScheme::Ziranma,
        };
        let lat = idx.build_token_lattice("ji", scheme, FuzzyConfig::default(), false);
        assert!(!lat.is_empty());
        for edge in &lat[0] {
            if idx.token_str(edge.token_id) == "给" && scheme == ShuangpinScheme::Full {
                assert!(edge.channel_cost <= -4.4);
            }
        }
    }
}

#[test]
fn e2e_3168_50_turn_proposal_guided_decode_no_proposal_poisoning() {
    if !is_metal_available() {
        return;
    }
    let mut r = SafetensorsReranker::load_dir(shared_flight_dir()).unwrap();
    for turn in 0..50 {
        let proposals = if turn % 2 == 0 {
            vec![
                ("端侧量化".into(), 0.0, true),
                ("不存在词".into(), -5.0, false),
            ]
        } else {
            vec![
                ("端侧亮化".into(), 0.0, true),
                ("垃圾###".into(), -5.0, false),
            ]
        };
        let out = r.decode_constrained_with_proposals(
            "系统",
            "",
            "duancelianghua",
            ShuangpinScheme::Full,
            FuzzyConfig::default(),
            false,
            ScoringMode::ClosedSentence,
            6,
            &proposals,
        );
        assert!(!out.is_empty());
        assert!(!out.iter().any(|c| c.text.contains('#')));
    }
}

#[test]
fn e2e_3169_50_turn_lora_developer_vs_prose_alternation_zero_bleed() {
    if !is_metal_available() {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    copy_dir_files(shared_flight_dir(), tmp.path());
    let cfg = load_model_cfg(tmp.path());
    let dev_p = tmp.path().join("dev.safetensors");
    write_demo_lora(&dev_p, cfg.hidden_size, cfg.intermediate_size, 1.3, 1);

    let mut r = SafetensorsReranker::load_dir_with_loras(
        tmp.path(),
        &[LoraMountSpec {
            id: "dev".into(),
            path: dev_p,
            scale: 1.5,
            routing: LoraRouting::Developer,
        }],
    )
    .unwrap();
    let cands = vec!["端侧量化".into(), "端侧亮化".into()];
    let prose_ref = r.score_candidates_with_app("今天", "com.apple.Notes", &cands);
    for turn in 0..50 {
        if turn % 2 == 0 {
            let _ = r.score_candidates_with_app("git PR ", "com.microsoft.VSCode", &cands);
        } else {
            let p = r.score_candidates_with_app("今天", "com.apple.Notes", &cands);
            assert!((p[0] - prose_ref[0]).abs() < 1e-3);
        }
    }
}

#[test]
fn e2e_3170_60_turn_wake_callback_async_rerank_lifecycle() {
    if !is_metal_available() {
        return;
    }
    let wakes = Arc::new(AtomicUsize::new(0));
    let wakes_cb = Arc::clone(&wakes);
    let handle = AsyncRerankHandle::spawn_from_dir(shared_flight_dir()).unwrap();
    handle.set_wake_callback(Some(Arc::new(move || {
        wakes_cb.fetch_add(1, Ordering::Relaxed);
    })));

    for gen_id in 1..=20u64 {
        let _ = handle.submit(RerankJob {
            session_id: 1,
            generation_id: gen_id,
            app_bundle_id: String::new(),
            left_context: "端侧".into(),
            candidate_texts: vec!["量化".into(), "亮化".into()],
            scoring_mode: ScoringMode::ClosedSentence,
            dispatched_at: Instant::now(),
        });
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline && handle.drain_results().is_empty() {
            thread::sleep(Duration::from_millis(3));
        }
    }
    assert!(wakes.load(Ordering::Relaxed) >= 1);
}

// ============================================================================
// Axis L: Real-World Ergonomics, Latency/Thermal Budgets & Concurrency/Fault
// Resilience (E2E-3171 .. E2E-3202, 32 tests)
// ============================================================================

#[test]
fn e2e_3171_hostile_utf8_emoji_zwj_in_token_lattice_zero_panic() {
    let idx = shared_flight_index();
    for hostile in [
        "",
        "🚀🔥🎉",
        "👨‍👩‍👧‍👦",
        "duan\0ce",
        "duan\u{200b}ce",
        "e\u{0301}duan",
        "\u{202e}duance",
        "𠀀𠀁𠀂",
        "'''",
        "   ",
    ] {
        let lat = idx.build_token_lattice(
            hostile,
            ShuangpinScheme::Full,
            FuzzyConfig::default(),
            false,
        );
        assert_eq!(lat.len(), hostile.len());
    }
}

#[test]
fn e2e_3172_hostile_utf8_in_exact_channel_cost_and_healed_matches() {
    let idx = shared_flight_index();
    for hostile in ["", "🚀", "a\0b", "𠀀", "\u{feff}duan", "   \n\t  "] {
        let _ = chan_cost(
            idx,
            hostile,
            "端侧",
            ShuangpinScheme::Full,
            FuzzyConfig::default(),
            false,
        );
        let _ = idx.find_healed_boundary_matches(
            hostile.chars().next().unwrap_or(' '),
            hostile,
            ShuangpinScheme::Full,
            FuzzyConfig::default(),
            false,
        );
    }
}

#[test]
fn e2e_3173_hostile_inputs_in_score_candidates_and_decode_zero_nan() {
    if !is_metal_available() {
        return;
    }
    let mut r = SafetensorsReranker::load_dir(shared_flight_dir()).unwrap();
    let cands = vec![
        String::new(),
        "🚀🔥".into(),
        "端侧量化".into(),
        "\0\x07\u{200d}".into(),
        "𠀀".into(),
    ];
    let scores = r.score_candidates("👨‍👩‍👧‍👦\u{202e}测试", &cands);
    assert_eq!(scores.len(), cands.len());
    assert!(scores.iter().all(|v| v.is_finite()));

    let dec = decode_simple(&mut r, "🚀🔥", "测试", 4);
    assert!(dec.is_empty());
}

#[test]
fn e2e_3174_hostile_max_length_1024_byte_pinyin_and_context_bounded() {
    let idx = shared_flight_index();
    let huge_py = "duance".repeat(180);
    let t0 = Instant::now();
    let lat = idx.build_token_lattice(
        &huge_py,
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
    );
    assert_eq!(lat.len(), huge_py.len());
    assert!(
        t0.elapsed() < Duration::from_secs(2),
        "1080-byte lattice took too long: {:?}",
        t0.elapsed()
    );

    if is_metal_available() {
        let mut r = SafetensorsReranker::load_dir(shared_flight_dir()).unwrap();
        let huge_ctx = "端侧量化神经网络".repeat(120);
        let sc = r.score_candidates(&huge_ctx, &["端侧量化".into(), "端侧亮化".into()]);
        assert!(sc.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn e2e_3175_nan_inf_negative_scales_and_probs_in_lora_routing() {
    let cands = vec!["端侧量化".into()];
    for bad_scale in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0, 0.0] {
        for policy in [
            LoraRouting::Always,
            LoraRouting::Developer,
            LoraRouting::Classical,
        ] {
            let s = policy.effective_scale_with_probs(
                bad_scale,
                "com.microsoft.VSCode",
                "git PR ",
                &cands,
                Some([0.0, 0.0, 1.0]),
            );
            assert!(
                s.abs() < 1e-6,
                "bad base_scale {bad_scale} must clamp to 0.0"
            );
        }
    }
    for bad_probs in [
        [f32::NAN, f32::NAN, f32::NAN],
        [0.0, f32::INFINITY, f32::NEG_INFINITY],
    ] {
        for policy in [LoraRouting::Developer, LoraRouting::Classical] {
            let s = policy.effective_scale_with_probs(
                1.5,
                "com.apple.Notes",
                "中文",
                &cands,
                Some(bad_probs),
            );
            assert!(s.is_finite() && s >= 0.0);
        }
    }
}

#[test]
fn e2e_3176_corrupt_truncated_model_dir_rejected_cleanly() {
    let tmp = tempfile::tempdir().unwrap();
    std::fs::write(tmp.path().join("config.json"), b"{invalid json").unwrap();
    std::fs::write(tmp.path().join("vocab.json"), b"[]").unwrap();
    std::fs::write(tmp.path().join("model.safetensors"), b"corrupt").unwrap();
    assert!(SafetensorsReranker::load_dir(tmp.path()).is_err());
}

#[test]
fn e2e_3177_missing_token_pinyin_json_rejected_cleanly() {
    let tmp = tempfile::tempdir().unwrap();
    assert!(TokenPinyinIndex::load_from_dir(tmp.path(), vec!["端".into()]).is_err());
}

#[test]
fn e2e_3178_corrupt_token_pinyin_json_rejected_cleanly() {
    let tmp = tempfile::tempdir().unwrap();
    std::fs::write(tmp.path().join("token_pinyin.json"), b"{bad").unwrap();
    assert!(TokenPinyinIndex::load_from_dir(tmp.path(), vec!["端".into()]).is_err());
}

#[test]
fn e2e_3179_corrupt_lora_file_skipped_gracefully_leaving_base_intact() {
    if !is_metal_available() {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    copy_dir_files(shared_flight_dir(), tmp.path());
    let bad_lora = tmp.path().join("bad_lora.safetensors");
    std::fs::write(&bad_lora, b"not a valid safetensors file").unwrap();
    let mut r = SafetensorsReranker::load_dir_with_loras(
        tmp.path(),
        &[LoraMountSpec {
            id: "bad".into(),
            path: bad_lora,
            scale: 1.0,
            routing: LoraRouting::Always,
        }],
    )
    .unwrap();
    assert_eq!(r.lora_count(), 0, "corrupt LoRA must be skipped cleanly");
    let sc = r.score_candidates("系统", &["端侧量化".into()]);
    assert!(sc[0].is_finite());
}

#[test]
fn e2e_3180_corrupt_tier2_attach_rejected_leaving_tier1_intact() {
    if !is_metal_available() {
        return;
    }
    let bad_dir = tempfile::tempdir().unwrap();
    std::fs::write(bad_dir.path().join("config.json"), b"not json").unwrap();
    let mut r = SafetensorsReranker::load_dir(shared_flight_dir()).unwrap();
    assert!(
        r.attach_tier2(bad_dir.path(), Tier2Config::default())
            .is_err()
    );
    assert!(r.tier2_stats().is_none());
    let sc = r.score_candidates("系统", &["端侧量化".into()]);
    assert!(sc[0].is_finite());
}

#[test]
fn e2e_3181_missing_sidecars_handled_gracefully_with_none() {
    if !is_metal_available() {
        return;
    }
    let r = SafetensorsReranker::load_dir(shared_flight_dir()).unwrap();
    assert!(r.predict_domain_probs("端侧量化").is_none());
    assert!(
        r.predict_post_commit_ghost("端侧量化模型", true, true)
            .is_none()
    );
}

#[test]
fn e2e_3182_empty_candidates_slice_returns_empty_scores() {
    if !is_metal_available() {
        return;
    }
    let mut r = SafetensorsReranker::load_dir(shared_flight_dir()).unwrap();
    assert!(r.score_candidates("系统", &[]).is_empty());
    assert!(
        r.score_candidates_exact_bayesian("系统", "", &[], ScoringMode::ClosedSentence)
            .is_empty()
    );
}

#[test]
fn e2e_3183_voice_rescue_empty_and_punctuation_only_drafts_safe() {
    if !is_metal_available() {
        return;
    }
    let mut r = SafetensorsReranker::load_dir(shared_flight_dir()).unwrap();
    for draft in ["", "   ", "。。。！？", "🚀🔥"] {
        let res = r.analyze_and_rescue_voice_draft(&VoiceLmRescueRequest {
            left_context: "系统".into(),
            draft: draft.into(),
            protect_terms: Vec::new(),
            time_budget_ms: 0,
        });
        assert_eq!(res.rescued_draft, draft.trim());
        assert!(res.edits.is_empty());
    }
}

#[test]
fn e2e_3184_voice_rescue_tight_1ms_time_budget_exits_cleanly() {
    if !is_metal_available() {
        return;
    }
    let mut r = SafetensorsReranker::load_dir(shared_flight_dir()).unwrap();
    let draft = "端侧量化神经网络知道南方兰方模型测试";
    let res = r.analyze_and_rescue_voice_draft(&VoiceLmRescueRequest {
        left_context: "系统".into(),
        draft: draft.into(),
        protect_terms: Vec::new(),
        time_budget_ms: 1,
    });
    assert_eq!(res.rescued_draft.chars().count(), draft.chars().count());
}

#[test]
fn e2e_3185_latency_budget_100x_token_lattice_under_500ms() {
    let idx = shared_flight_index();
    let t0 = Instant::now();
    for _ in 0..100 {
        let lat = idx.build_token_lattice(
            "duancelianghuashenjingwangluo",
            ShuangpinScheme::Full,
            FuzzyConfig::default(),
            false,
        );
        assert!(!lat[0].is_empty());
    }
    assert!(
        t0.elapsed() < Duration::from_millis(500),
        "100x lattice exceeded budget: {:?}",
        t0.elapsed()
    );
}

#[test]
fn e2e_3186_latency_budget_10000x_lora_router_under_200ms() {
    let cands = vec!["端侧量化".to_string()];
    let t0 = Instant::now();
    let mut acc = 0.0_f32;
    for i in 0..10_000 {
        let policy = match i % 3 {
            0 => LoraRouting::Always,
            1 => LoraRouting::Developer,
            _ => LoraRouting::Classical,
        };
        acc += policy.effective_scale_with_probs(
            1.2,
            "com.microsoft.VSCode",
            "review PR ",
            &cands,
            Some([0.1, 0.1, 0.8]),
        );
    }
    assert!(acc > 0.0);
    assert!(
        t0.elapsed() < Duration::from_millis(200),
        "10k router calls exceeded budget: {:?}",
        t0.elapsed()
    );
}

#[test]
fn e2e_3187_latency_budget_100x_exact_channel_cost_under_200ms() {
    let idx = shared_flight_index();
    let t0 = Instant::now();
    for _ in 0..100 {
        let c = chan_cost(
            idx,
            "duancelianghua",
            "端侧量化",
            ShuangpinScheme::Full,
            FuzzyConfig::default(),
            false,
        )
        .unwrap();
        assert!(c.abs() < 1e-5);
    }
    assert!(
        t0.elapsed() < Duration::from_millis(200),
        "100x exact_channel_cost exceeded budget: {:?}",
        t0.elapsed()
    );
}

#[test]
fn e2e_3188_latency_budget_dense_64_homophone_ji_lattice_microseconds() {
    let idx = shared_flight_index();
    let t0 = Instant::now();
    for _ in 0..200 {
        let lat =
            idx.build_token_lattice("ji", ShuangpinScheme::Full, FuzzyConfig::default(), false);
        assert!(lat[0].len() >= 60);
    }
    assert!(t0.elapsed() < Duration::from_millis(200));
}

#[test]
fn e2e_3189_concurrent_8_thread_token_pinyin_index_lattice_safety() {
    let idx = Arc::clone(shared_flight_index());
    let mut handles = Vec::new();
    for tid in 0..8usize {
        let idx = Arc::clone(&idx);
        handles.push(thread::spawn(move || {
            let queries = [
                "duancelianghua",
                "ji",
                "kuaiji",
                "lanfang",
                "github",
                "yixie",
            ];
            for step in 0..100 {
                let q = queries[(tid + step) % queries.len()];
                let fuzzy = if step % 2 == 0 {
                    FuzzyConfig::default()
                } else {
                    FuzzyConfig::classic()
                };
                let lat = idx.build_token_lattice(q, ShuangpinScheme::Full, fuzzy, step % 3 == 0);
                assert_eq!(lat.len(), q.len());
                assert!(!lat[0].is_empty());
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_3190_concurrent_8_thread_polyphone_channel_cost_determinism() {
    let idx = Arc::clone(shared_flight_index());
    let mut handles = Vec::new();
    for tid in 0..8usize {
        let idx = Arc::clone(&idx);
        handles.push(thread::spawn(move || {
            for step in 0..80 {
                let c_arch = chan_cost(
                    &idx,
                    "ji",
                    "给",
                    ShuangpinScheme::Full,
                    FuzzyConfig::default(),
                    false,
                )
                .unwrap();
                let c_comp = chan_cost(
                    &idx,
                    "gongji",
                    "供给",
                    ShuangpinScheme::Full,
                    FuzzyConfig::default(),
                    false,
                )
                .unwrap();
                assert!(c_arch <= -4.4, "tid={tid} step={step}");
                assert!(c_comp.abs() < 1e-5, "tid={tid} step={step}");
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_3191_concurrent_6_thread_async_rerank_handle_isolation() {
    if !is_metal_available() {
        return;
    }
    let handle = Arc::new(AsyncRerankHandle::spawn_from_dir(shared_flight_dir()).unwrap());
    let mut threads = Vec::new();
    for _ in 0..6u64 {
        let h = Arc::clone(&handle);
        threads.push(thread::spawn(move || {
            for _ in 0..10u64 {
                let scores = h.score_sync("系统", &["端侧".into(), "量化".into()]);
                assert_eq!(scores.len(), 2);
                assert!(scores.iter().all(|v| v.is_finite()));
            }
        }));
    }
    for t in threads {
        t.join().unwrap();
    }
}

#[test]
fn e2e_3192_concurrent_6_thread_async_route_a_and_voice_rescue() {
    if !is_metal_available() {
        return;
    }
    let handle = Arc::new(AsyncRerankHandle::spawn_from_dir(shared_flight_dir()).unwrap());
    let ok_count = Arc::new(AtomicUsize::new(0));
    let mut threads = Vec::new();
    for tid in 0..6u64 {
        let h = Arc::clone(&handle);
        let ok = Arc::clone(&ok_count);
        threads.push(thread::spawn(move || {
            if tid.is_multiple_of(2) {
                for _ in 0..6u64 {
                    if let Some(cands) = h.decode_route_a_with_budget(
                        RouteADecodeRequest {
                            app_bundle_id: String::new(),
                            left_context: String::new(),
                            raw_input: "duance".into(),
                            scheme: ShuangpinScheme::Full,
                            fuzzy: FuzzyConfig::default(),
                            pangu_spacing: false,
                            scoring_mode: ScoringMode::ClosedSentence,
                            beam_width: 4,
                            extra_stage1_candidates: Vec::new(),
                            session_entities: Vec::new(),
                            dynamic_entities: Vec::new(),
                        },
                        Duration::from_secs(10),
                    ) {
                        assert!(!cands.is_empty());
                        ok.fetch_add(1, Ordering::Relaxed);
                    }
                }
            } else {
                let vc = h.voice_rescue_client();
                for _ in 0..6 {
                    if let Some(res) = vc.rescue_voice_draft_sync(
                        VoiceLmRescueRequest {
                            left_context: "系统".into(),
                            draft: "端侧量化".into(),
                            protect_terms: vec!["端侧".into()],
                            time_budget_ms: 0,
                        },
                        Duration::from_secs(10),
                    ) {
                        assert_eq!(res.rescued_draft.chars().count(), 4);
                        ok.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }));
    }
    for t in threads {
        t.join().unwrap();
    }
    assert!(ok_count.load(Ordering::Relaxed) >= 6);
}

#[test]
fn e2e_3193_concurrent_6_thread_lora_routing_and_vocab_encode() {
    let dir = shared_flight_dir();
    let vocab_tokens: Vec<String> =
        serde_json::from_slice(&std::fs::read(dir.join("vocab.json")).unwrap()).unwrap();
    let vocab = Arc::new(CompactVocab::from_tokens(&vocab_tokens));
    let mut threads = Vec::new();
    for tid in 0..6usize {
        let v = Arc::clone(&vocab);
        threads.push(thread::spawn(move || {
            let cands = vec!["端侧量化".to_string()];
            for step in 0..200 {
                let ids = v.encode("端侧量化神经网络", step % 2 == 0);
                assert!(!ids.is_empty());
                let s = LoraRouting::Developer.effective_scale(
                    1.0,
                    if (tid + step).is_multiple_of(2) {
                        "com.microsoft.VSCode"
                    } else {
                        "com.apple.Notes"
                    },
                    "端侧",
                    &cands,
                );
                assert!(s.is_finite());
            }
        }));
    }
    for t in threads {
        t.join().unwrap();
    }
}

#[test]
fn e2e_3194_extreme_beam_width_values_never_panic() {
    if !is_metal_available() {
        return;
    }
    let mut r = SafetensorsReranker::load_dir(shared_flight_dir()).unwrap();
    let out1 = decode_simple(&mut r, "duance", "", 1);
    assert!(!out1.is_empty());
    let out0 = decode_simple(&mut r, "duance", "", 0);
    assert!(out0.is_empty());
}

#[test]
fn e2e_3195_extreme_channel_config_penalties_never_produce_nan() {
    let idx = shared_flight_index();
    let cfg = ChannelConfig {
        fuzzy_extra_cost: 0.0,
        traditional_penalty: 0.0,
        polyphone_prior_scale: 2.5,
        ..ChannelConfig::default()
    };
    let lat = idx.build_token_lattice_with_config(
        "duance",
        ShuangpinScheme::Full,
        FuzzyConfig::classic(),
        false,
        cfg,
    );
    for edges in &lat {
        for e in edges {
            assert!(e.channel_cost.is_finite());
        }
    }
}

#[test]
fn e2e_3196_apply_session_entity_bonus_empty_and_malformed_entities() {
    let mut cands = vec![mk_cand("端侧量化", -3.0, 14)];
    apply_session_entity_bonus(&[String::new(), "🚀".into(), "x".into()], &mut cands);
    assert!((cands[0].score - (-3.0)).abs() < 1e-6);

    let mut empty_cands: Vec<NeuralBeamCandidate> = Vec::new();
    apply_session_entity_bonus(&["端侧量化".into()], &mut empty_cands);
    assert!(empty_cands.is_empty());
}

#[test]
fn e2e_3197_async_worker_timeout_and_cancel_in_flight_does_not_crash_actor() {
    if !is_metal_available() {
        return;
    }
    let handle = AsyncRerankHandle::spawn_from_dir(shared_flight_dir()).unwrap();
    handle.cancel_in_flight_route_a();
    let _ = handle.score_sync_scoring_mode(
        "系统",
        "",
        &["端侧".into()],
        ScoringMode::ClosedSentence,
        Some(Duration::from_nanos(1)),
    );
    let scores = handle.score_sync("系统", &["端侧".into()]);
    assert_eq!(scores.len(), 1);
    assert!(scores[0].is_finite());
}

#[test]
fn e2e_3198_corrupt_smart_punct_and_router_sidecars_fallback_gracefully() {
    if !is_metal_available() {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    copy_dir_files(shared_flight_dir(), tmp.path());
    std::fs::write(tmp.path().join("smart_punct_head_fp16.safetensors"), b"bad").unwrap();
    std::fs::write(tmp.path().join("lora_router_head_fp16.safetensors"), b"bad").unwrap();
    let mut r = SafetensorsReranker::load_dir(tmp.path()).unwrap();
    assert!(r.predict_domain_probs("端侧").is_none());
    let sc = r.score_candidates("系统", &["端侧量化".into()]);
    assert!(sc[0].is_finite());
}

#[test]
fn e2e_3199_wrong_shape_lora_skipped_gracefully_leaving_base_intact() {
    if !is_metal_available() {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    copy_dir_files(shared_flight_dir(), tmp.path());

    // 1. Rank-mismatched LoRA (`lora_A [4, 64]` vs `lora_B [128, 8]`) is rejected at mount time.
    let rank_bad = tmp.path().join("wrong_rank.safetensors");
    let mut t = BTreeMap::new();
    push_f16(
        &mut t,
        "model.layers.0.mlp.gate_proj.lora_A",
        vec![4, 64],
        &vec![0.1; 4 * 64],
    );
    push_f16(
        &mut t,
        "model.layers.0.mlp.gate_proj.lora_B",
        vec![128, 8],
        &vec![0.1; 128 * 8],
    );
    save_st(&rank_bad, &t);
    let mut r1 = SafetensorsReranker::load_dir_with_loras(
        tmp.path(),
        &[LoraMountSpec {
            id: "wrong-rank".into(),
            path: rank_bad,
            scale: 1.0,
            routing: LoraRouting::Always,
        }],
    )
    .unwrap();
    assert_eq!(
        r1.lora_count(),
        0,
        "rank-mismatched LoRA must be rejected at mount time"
    );
    assert!(r1.score_candidates("系统", &["端侧量化".into()])[0].is_finite());

    // 2. Hidden/inter dim-mismatched LoRA must be rejected at mount time leaving base intact.
    let dim_bad = tmp.path().join("wrong_dim.safetensors");
    write_demo_lora(&dim_bad, 16, 32, 1.0, 1);
    let mut r2 = SafetensorsReranker::load_dir_with_loras(
        tmp.path(),
        &[LoraMountSpec {
            id: "wrong-dim".into(),
            path: dim_bad,
            scale: 1.0,
            routing: LoraRouting::Always,
        }],
    )
    .unwrap();
    assert_eq!(
        r2.lora_count(),
        0,
        "hidden/inter dim-mismatched LoRA must be rejected at mount time"
    );
    let sc = r2.score_candidates("系统", &["端侧量化".into()]);
    assert!(sc[0].is_finite());
}

#[test]
fn e2e_3200_nonexistent_model_dir_rejected_with_io_error() {
    let missing = PathBuf::from("/nonexistent_chime_flight_dir_3200");
    assert!(SafetensorsReranker::load_dir(&missing).is_err());
    assert!(AsyncRerankHandle::spawn_from_dir(&missing).is_err());
}

#[test]
fn e2e_3201_all_16_bound_archaic_polyphones_exhaustive_oracle_table() {
    let expected_archaic = [
        ('的', "di"),
        ('会', "kuai"),
        ('给', "ji"),
        ('奇', "ji"),
        ('其', "ji"),
        ('说', "shui"),
        ('大', "dai"),
        ('数', "shuo"),
        ('度', "duo"),
        ('省', "xing"),
        ('石', "dan"),
        ('秘', "bi"),
        ('吓', "he"),
        ('埋', "man"),
        ('脉', "mo"),
        ('差', "ci"),
        ('谷', "yu"),
    ];
    for (ch, syl) in expected_archaic {
        assert!(
            is_bound_archaic_polyphone_reading(ch, syl),
            "missing bound archaic pair ({ch}, {syl})"
        );
    }
    let modern_readings = [
        ('的', "de"),
        ('会', "hui"),
        ('给', "gei"),
        ('奇', "qi"),
        ('其', "qi"),
        ('说', "shuo"),
        ('大', "da"),
        ('数', "shu"),
        ('度', "du"),
        ('省', "sheng"),
        ('石', "shi"),
        ('秘', "mi"),
        ('吓', "xia"),
        ('埋', "mai"),
        ('脉', "mai"),
        ('差', "cha"),
        ('谷', "gu"),
    ];
    for (ch, syl) in modern_readings {
        assert!(
            !is_bound_archaic_polyphone_reading(ch, syl),
            "modern reading ({ch}, {syl}) falsely flagged as archaic"
        );
    }
}

#[test]
fn e2e_3202_token_pinyin_index_token_str_out_of_bounds_safe() {
    let idx = shared_flight_index();
    assert_eq!(idx.token_str(u32::MAX), "");
    assert!(!idx.is_traditional_token(u32::MAX));
    assert!(idx.lookup_skeleton("nonexistent_skeleton").is_empty());
    assert!(idx.lookup_en_multi("nonexistent_en").is_none());
    assert!(idx.canonical_en_case("nonexistent_en").is_none());
}
