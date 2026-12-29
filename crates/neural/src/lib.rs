//! On-device Causal Small Language Model (SLM) reranker powered by zero-MLX native Apple Metal 3.1
//! (`chime-metal`) with persistent Prefix KV-Cache and actor-isolated background worker for sub-5ms
//! rescoring.

#![forbid(unsafe_code)]

pub mod beam_decoder;
mod metal_state;
pub mod pinyin_trie;
pub mod routing;
#[cfg(test)]
mod tests;
pub mod tier2;
pub mod transformer;
mod vocab;
pub mod voice_rescue;
pub mod worker;

use std::{cell::RefCell, path::Path};

use chime_metal::{MetalBi12lModel, MetalLoraRouterHead, MetalSmartPunctHead};
pub use chime_metal::{MicroLoraTrainConfig, MicroLoraTrainStats};
use chime_phonetics::{FuzzyConfig, ShuangpinScheme};
use thiserror::Error;

use crate::{beam_decoder::decode_constrained_beam_with_backend, metal_state::MetalEngineState};
pub use crate::{
    beam_decoder::{
        BeamCancelToken, BeamSearchConfig, DynamicEntity, NeuralBeamCandidate, RouteABeamCache,
        apply_session_entity_bonus,
    },
    pinyin_trie::{ChannelConfig, TokenEdge, TokenPinyinIndex},
    routing::{LoraMountSpec, LoraRouting, SMART_PUNCT_LABELS},
    tier2::{HfBpeTokenizer, Tier2Config, Tier2Reranker},
    transformer::{ModelConfig, QuantizationConfig, TinyModelBuilder},
    vocab::CompactVocab,
    voice_rescue::{TokenSurprisal, VoiceLmRescueRequest, VoiceLmRescueResult, VoiceRescueEdit},
    worker::{
        AsyncRerankHandle, AsyncWakeCallback, GhostJob, GhostResult, RerankJob, RerankResult,
        RouteADecodeRequest, RouteAResult, VoiceLmRescueClient,
    },
};

/// Returns `true` when an Apple Metal GPU device is available on this host.
#[must_use]
pub fn is_metal_available() -> bool {
    chime_metal::MetalContext::is_available()
}

/// Trains a pure-Rust + Native Metal `BI-12L` top-4-layer `r=4` personal Micro-LoRA adapter from
/// sanitized `(personal + 50% general replay)` sentences and writes FP16 `lora.safetensors`
/// atomically to `out_path` (`clade:RFC-121` §3.2 Step 2).
///
/// # Errors
///
/// Returns [`NeuralError`] if `vocab.json`, `BI-12L` weights, or Metal training fails.
pub fn train_personal_bi12l_lora(
    model_dir: &Path,
    sentences: &[String],
    out_path: &Path,
    cfg: &MicroLoraTrainConfig,
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> Result<MicroLoraTrainStats, NeuralError> {
    let vocab_bytes = std::fs::read(model_dir.join("vocab.json"))?;
    let tokens: Vec<String> = serde_json::from_slice(&vocab_bytes)?;
    let vocab = CompactVocab::from_tokens(&tokens);
    let sequences: Vec<Vec<u32>> = sentences
        .iter()
        .map(|s| vocab.encode(s, true))
        .filter(|ids| ids.len() >= 2)
        .collect();
    if sequences.is_empty() {
        return Err(NeuralError::Safetensors(
            "no valid tokenized sentences for BI-12L Micro-LoRA training".to_owned(),
        ));
    }
    let mut metal_model = MetalBi12lModel::load_dir(model_dir)?;
    Ok(chime_metal::train_bi12l_micro_lora_on_metal(
        &mut metal_model,
        &sequences,
        out_path,
        cfg,
        cancel,
    )?)
}

/// Scoring mode controlling right-boundary punctuation closure and logit calibration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScoringMode {
    /// Complete candidate phrase or sentence: applies right-boundary punctuation closure.
    #[default]
    ClosedSentence,
    /// Mid-sentence single-syllable or OOV stepwise continuation: disables right-boundary
    /// punctuation closure (`closure_weight = 0.0`) while retaining full contextual scale (`1.18`)
    /// so verbs, copulas (`是`, `有`, `在`), and cross-boundary characters (`玉` + `桂`) are never
    /// penalized for not ending a clause.
    OpenContextual,
    /// Lightweight mid-beam prefix guidance (`closure_weight = 0.0`, `scale = 0.42`).
    BeamPrefixGuidance,
}

/// Errors raised when loading or running a `.safetensors` neural reranker bundle.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum NeuralError {
    /// Failed to read model files from disk.
    #[error("neural model I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// Invalid `config.json` or `vocab.json`.
    #[error("invalid neural config/vocab JSON: {0}")]
    Json(#[from] serde_json::Error),
    /// Invalid or missing tensor in `model.safetensors` or Metal runtime failure.
    #[error("safetensors / Metal error: {0}")]
    Safetensors(String),
}

impl From<chime_metal::MetalError> for NeuralError {
    fn from(err: chime_metal::MetalError) -> Self {
        Self::Safetensors(err.to_string())
    }
}

/// Thread-confined native Apple Metal 3.1 Qwen3 reranker owned exclusively by the worker actor.
#[derive(Debug)]
pub struct SafetensorsReranker {
    config: ModelConfig,
    engine: Box<MetalEngineState>,
    vocab: CompactVocab,
    vocab_tokens: Vec<String>,
    beam_cache: RouteABeamCache,
    pinyin_index: Option<TokenPinyinIndex>,
    tier2: Option<Tier2Reranker>,
    closure_token_ids: Vec<u32>,
    closure_weight: f32,
    weight_scale: f32,
    beam_cfg: BeamSearchConfig,
    channel_cfg: ChannelConfig,
}

impl SafetensorsReranker {
    /// Returns the active Route A [`BeamSearchConfig`].
    #[must_use]
    pub const fn beam_config(&self) -> BeamSearchConfig {
        self.beam_cfg
    }

    /// Overrides the active Route A [`BeamSearchConfig`] (e.g. from a TOML tuning file).
    pub fn set_beam_config(&mut self, cfg: BeamSearchConfig) {
        self.beam_cfg = cfg;
    }

    /// Returns the active Route A [`ChannelConfig`].
    #[must_use]
    pub const fn channel_config(&self) -> ChannelConfig {
        self.channel_cfg
    }

    /// Overrides the active Route A [`ChannelConfig`] (e.g. from a TOML tuning file).
    pub fn set_channel_config(&mut self, cfg: ChannelConfig) {
        self.channel_cfg = cfg;
    }

    /// Checks whether `target` is reachable in the Route A token lattice for `raw_input` (under
    /// primary, mixed-jianpin, or canonical-neighbor expansion), used for per-case loss
    /// attribution (`RFC-64 M0.2`).
    #[must_use]
    pub fn is_target_in_lattice(
        &self,
        raw_input: &str,
        target: &str,
        scheme: ShuangpinScheme,
        fuzzy: FuzzyConfig,
    ) -> bool {
        let Some(idx) = self.pinyin_index.as_ref() else {
            return false;
        };
        let prim =
            idx.build_token_lattice_with_config(raw_input, scheme, fuzzy, false, self.channel_cfg);
        if idx
            .exact_channel_cost_with_lattice(raw_input, target, &prim)
            .is_some()
        {
            return true;
        }
        let is_canon = chime_phonetics::can_segment_exact(&raw_input.to_ascii_lowercase());
        if scheme == ShuangpinScheme::Full && !is_canon {
            let jp = idx.build_token_lattice_with_config(
                raw_input,
                scheme,
                fuzzy,
                false,
                ChannelConfig {
                    allow_mixed_jianpin: true,
                    ..self.channel_cfg
                },
            );
            if idx
                .exact_channel_cost_with_lattice(raw_input, target, &jp)
                .is_some()
            {
                return true;
            }
        }
        let nb = idx.build_token_lattice_with_config(
            raw_input,
            scheme,
            fuzzy,
            false,
            ChannelConfig {
                enable_canonical_neighbor_typos: true,
                ..self.channel_cfg
            },
        );
        idx.exact_channel_cost_with_lattice(raw_input, target, &nb)
            .is_some()
    }
    /// Drops transient prefix/beam KV-cache snapshots and releases cached GPU buffers back to
    /// macOS unified memory (called on idle timeout and OS memory pressure).
    pub fn trim_memory(&mut self) {
        self.beam_cache = RouteABeamCache::default();
        self.engine.model.borrow_mut().trim_memory();
    }

    /// Returns `true` (reranker always runs on the zero-MLX native Apple Metal engine).
    #[must_use]
    pub const fn is_native_metal(&self) -> bool {
        true
    }

    /// Returns the active Apple Metal backend tier label (`metal4.1`, `metal4`, `metal3`).
    #[must_use]
    pub fn metal_tier_label(&self) -> &'static str {
        self.engine.model.borrow().metal_tier_label()
    }

    /// Loads a `Chime` neural reranker directory (`config.json`, `vocab.json`, `model.safetensors`)
    /// onto Apple Silicon Metal unified memory (auto-selecting native Metal 3.1 for quantized SNLM
    /// Loads a quantized Qwen3 neural bundle on the zero-MLX native Metal 3.1 runtime.
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError`] if any required file or tensor is missing or malformed.
    pub fn load_dir(model_dir: &Path) -> Result<Self, NeuralError> {
        Self::load_dir_with_loras(model_dir, &[])
    }

    /// Loads a BI-12L reranker bundle onto the zero-MLX native Apple Metal 3.1 engine
    /// Loads a quantized Qwen3 neural bundle on the zero-MLX native Metal 3.1 runtime
    /// (`clade:RFC-66`).
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError`] if config/vocab/weights or native Metal initialization fails.
    pub fn load_dir_native_metal(model_dir: &Path) -> Result<Self, NeuralError> {
        Self::load_dir_native_metal_with_loras(model_dir, &[])
    }

    /// Loads a BI-12L reranker bundle + Multi-LoRA sidecars + `SmartPunctHead` + `LoraRouterHead`
    /// + `EagleGhostHead` onto the zero-MLX native Apple Metal 3.1 engine (`clade:RFC-66` Stage 2).
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError`] if config/vocab/weights or native Metal initialization fails.
    pub fn load_dir_native_metal_with_loras(
        model_dir: &Path,
        loras: &[LoraMountSpec],
    ) -> Result<Self, NeuralError> {
        let cfg_bytes = std::fs::read(model_dir.join("config.json"))?;
        let config: ModelConfig = serde_json::from_slice(&cfg_bytes)?;

        let vocab_bytes = std::fs::read(model_dir.join("vocab.json"))?;
        let tokens: Vec<String> = serde_json::from_slice(&vocab_bytes)?;
        let vocab = CompactVocab::from_tokens(&tokens);
        let vocab_tokens = tokens.clone();
        let pinyin_index = if model_dir.join("token_pinyin.json").is_file() {
            TokenPinyinIndex::load_from_dir(model_dir, tokens).ok()
        } else {
            None
        };
        let closure_token_ids: Vec<u32> = ["。", "，", "？", "！"]
            .into_iter()
            .filter_map(|p| vocab.token_id(p))
            .collect();
        let closure_weight = 1.05_f32;

        let mut metal_model = MetalBi12lModel::load_dir(model_dir)?;
        let mut lora_meta = Vec::new();
        for spec in loras {
            if spec.path.exists()
                && metal_model
                    .mount_lora_safetensors(&spec.id, &spec.path)
                    .is_ok()
            {
                lora_meta.retain(|(id, _, _): &(String, f32, LoraRouting)| id != &spec.id);
                lora_meta.push((spec.id.clone(), spec.scale, spec.routing));
            }
        }
        let smart_punct_path = model_dir.join("smart_punct_head_fp16.safetensors");
        let smart_punct = if smart_punct_path.is_file() {
            MetalSmartPunctHead::load_safetensors(&smart_punct_path).ok()
        } else {
            None
        };
        let lora_router_path = model_dir.join("lora_router_head_fp16.safetensors");
        let lora_router = if lora_router_path.is_file() {
            MetalLoraRouterHead::load_safetensors(&lora_router_path).ok()
        } else {
            None
        };
        let eagle_ghost = if model_dir.join("eagle_ghost.safetensors").is_file() {
            metal_model.load_eagle_head(model_dir).ok()
        } else {
            None
        };

        Ok(Self {
            config,
            engine: Box::new(MetalEngineState {
                model: RefCell::new(metal_model),
                lora_meta,
                smart_punct,
                lora_router,
                eagle_ghost,
            }),
            vocab,
            vocab_tokens,
            beam_cache: RouteABeamCache::default(),
            pinyin_index,
            tier2: None,
            closure_token_ids,
            closure_weight,
            weight_scale: 1.02,
            beam_cfg: BeamSearchConfig::default(),
            channel_cfg: ChannelConfig::default(),
        })
    }

    /// Loads the frozen base neural reranker directory and mounts zero or more `Multi-LoRA` sidecar
    /// adapters (`lora.safetensors`) directly on the zero-MLX native Metal 3.1 engine.
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError`] if loading the base model fails. Corrupt optional `LoRAs` are
    /// skipped.
    pub fn load_dir_with_loras(
        model_dir: &Path,
        loras: &[LoraMountSpec],
    ) -> Result<Self, NeuralError> {
        Self::load_dir_native_metal_with_loras(model_dir, loras)
    }

    /// Returns `true` when the optional `SmartPunctHead` (`~1.06 MB`) sidecar is loaded.
    #[must_use]
    pub const fn has_smart_punct(&self) -> bool {
        self.engine.smart_punct.is_some()
    }

    /// Returns `true` when the optional `LoraRouterHead` (`~257 KB` FP16) semantic domain router
    /// sidecar is loaded.
    #[must_use]
    pub const fn has_lora_router(&self) -> bool {
        self.engine.lora_router.is_some()
    }

    /// Predicts `[p_general, p_classical, p_developer]` for `text` using the resident `BI-12L`
    /// embedding table + `MetalLoraRouterHead` (`< 0.05 ms`).
    #[must_use]
    pub fn predict_domain_probs(&self, text: &str) -> Option<[f32; 3]> {
        let mut ids = self.vocab.encode(text, false);
        ids.retain(|&id| id != self.vocab.unk_token);
        if ids.is_empty() {
            return None;
        }
        // Cap to the most recent 48 tokens so long left context stays O(1).
        let start = ids.len().saturating_sub(48);
        let router = self.engine.lora_router.as_ref()?;
        let mut model = self.engine.model.borrow_mut();
        let hidden_size = model.config().hidden_size;
        let emb = model.embed_tokens_f16(&ids[start..]).ok()?;
        Some(router.predict_from_embeddings(&emb, hidden_size))
    }

    fn compute_active_lora_scales(
        &self,
        app_bundle_id: &str,
        left_context: &str,
        candidate_texts: &[String],
    ) -> Vec<f32> {
        if self.engine.lora_count() == 0 {
            return Vec::new();
        }
        let domain_probs = if self.has_lora_router() {
            let mut probe = String::new();
            let tail_start = left_context
                .char_indices()
                .rev()
                .nth(31)
                .map_or(0, |(idx, _)| idx);
            probe.push_str(&left_context[tail_start..]);
            if let Some(top) = candidate_texts.first() {
                probe.push_str(top);
            }
            if probe.trim().is_empty() {
                None
            } else {
                self.predict_domain_probs(&probe)
            }
        } else {
            None
        };
        self.engine.compute_lora_scales_with_probs(
            app_bundle_id,
            left_context,
            candidate_texts,
            domain_probs,
        )
    }

    /// Returns `true` when the optional `MetalEagleHead` (`~8.27 MB` 4-bit) sidecar is loaded.
    #[must_use]
    pub const fn has_eagle_ghost(&self) -> bool {
        self.engine.eagle_ghost.is_some()
    }

    /// Runs a single shared Tier-1 backbone forward pass over `left_context` and evaluates both
    /// `MetalSmartPunctHead` (`< 0.2 ms`) and `MetalEagleHead` (`~1.5 ms`) with strict confidence
    /// gating so post-commit `⇥ Tab` suggestions are always high-signal and never noisy.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn predict_post_commit_ghost(
        &self,
        left_context: &str,
        enable_eagle: bool,
        enable_smart_punct: bool,
    ) -> Option<String> {
        let want_punct = enable_smart_punct && self.has_smart_punct();
        let want_eagle = enable_eagle && self.has_eagle_ghost();
        if !want_punct && !want_eagle {
            return None;
        }
        let trimmed = left_context.trim_end();
        let last_ch = trimmed.chars().next_back()?;
        // Only trigger after a non-punctuation CJK character (never double-punctuate!).
        if !('\u{4e00}'..='\u{9fff}').contains(&last_ch) {
            return None;
        }
        let clause_len = trimmed
            .rsplit(['，', '。', '？', '！', '；', '：', '\n', ',', '.', '?', '!'])
            .next()
            .unwrap_or(trimmed)
            .chars()
            .count();
        if clause_len < 3 {
            return None;
        }
        // Keep the trailing ~40 characters for fast ~3 ms 12L forward pass.
        let tail: String = trimmed
            .chars()
            .rev()
            .take(40)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        let prompt_ids = self.vocab.encode(&tail, true);
        if prompt_ids.len() < 2 {
            return None;
        }

        let state = &self.engine;
        let h_seq = state
            .model
            .borrow_mut()
            .forward_hidden_sequence(&prompt_ids)
            .ok()?;
        let d = self.config.hidden_size;
        let seq_len = h_seq.len() / d.max(1);
        if seq_len == 0 {
            return None;
        }
        let h_last_f32: Vec<f32> = h_seq[(seq_len - 1) * d..seq_len * d]
            .iter()
            .map(|h| h.to_f32())
            .collect();
        let punct_pred = if want_punct {
            state
                .smart_punct
                .as_ref()
                .map(|head| head.predict(&h_last_f32))
        } else {
            None
        };

        // 1. Expressive sentence-ending smart punctuation (`？`, `！`, or high-certainty `。`)
        if let Some((cls, prob)) = punct_pred {
            let strong_end = match cls {
                3 => prob >= 0.75,                    // ？
                4 => prob >= 0.72,                    // ！
                2 => prob >= 0.84 && clause_len >= 6, // 。
                _ => false,
            };
            if strong_end {
                return Some(SMART_PUNCT_LABELS[cls].to_string());
            }
        }

        // 2. High-confidence anti-repetition native Metal EAGLE-1L/2L phrase continuation
        if want_eagle
            && let Some(phrase) = state.draft_eagle_phrase(&prompt_ids, &h_seq, &self.vocab_tokens)
        {
            return Some(phrase);
        }

        // 3. Clause pause smart punctuation (`，` or `、`) when no phrase continuation fired
        if let Some((cls, prob)) = punct_pred {
            let strong_pause = match cls {
                1 => prob >= 0.80 && clause_len >= 5, // ，
                5 => prob >= 0.78,                    // 、
                _ => false,
            };
            if strong_pause {
                return Some(SMART_PUNCT_LABELS[cls].to_string());
            }
        }
        None
    }

    /// Mounts an optional local Tier-2 MLX reranker (`Qwen3-1.7B/4B-Base` 4-bit) for
    /// confidence-gated Top-K rescoring.
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError`] if loading the Tier-2 bundle fails.
    pub fn attach_tier2(&mut self, model_dir: &Path, cfg: Tier2Config) -> Result<(), NeuralError> {
        let t2 = Tier2Reranker::load_dir(model_dir, cfg)?;
        self.tier2 = Some(t2);
        Ok(())
    }

    /// Unloads any currently mounted Tier-2 reranker and releases its unified memory.
    pub fn detach_tier2(&mut self) {
        self.tier2 = None;
    }

    /// Returns `true` when an optional Tier-2 local reranker is mounted.
    #[must_use]
    pub const fn has_tier2(&self) -> bool {
        self.tier2.is_some()
    }

    /// Returns `(escalations, total_queries)` for the mounted Tier-2 reranker, if any.
    #[must_use]
    pub fn tier2_stats(&self) -> Option<(u64, u64)> {
        self.tier2.as_ref().map(Tier2Reranker::stats)
    }

    /// Returns true if `token_pinyin.json` was loaded and Route A constrained neural beam
    /// decoding is available.
    #[must_use]
    pub const fn has_constrained_decoder(&self) -> bool {
        self.pinyin_index.is_some()
    }

    /// Returns true if the loaded model bundle uses full-sentence Pinyin lookahead conditioning
    /// (`pinyin_char_v1`).
    #[must_use]
    pub fn is_pinyin_conditioned(&self) -> bool {
        self.config.is_pinyin_conditioned()
    }
}

/// Formats rolling/surrounding `left_context` for causal `BI-12L` conditioning while preserving
/// turn boundaries (`\n` after Enter) as Chinese sentence terminators (`。`).
///
/// Crucially, calling `.trim()` blindly on `"好\n"` would strip the newline and smash the new
/// line's first phrase directly onto `"好"` (`"好乘机"` / `"好神机"`). Preserving turn boundaries
/// as `'。'` keeps the prior topic/conversation in KV-cache while signaling a fresh sentence.
#[must_use]
pub(crate) fn format_lm_left_context(
    left_context: &str,
    max_chars: usize,
    empty_fallback: &str,
) -> String {
    let trimmed = left_context.trim();
    if trimmed.is_empty() {
        return empty_fallback.to_string();
    }
    let ended_with_newline = left_context
        .trim_end_matches([' ', '\t', '\r'])
        .ends_with('\n');
    let is_turn_punct = |c: char| {
        matches!(
            c,
            '。' | '！' | '？' | '.' | '!' | '?' | '；' | ';' | '：' | ':'
        )
    };
    let mut normalized = String::with_capacity(trimmed.len() + 6);
    let mut pending_break = false;
    for ch in trimmed.chars() {
        if ch == '\n' || ch == '\r' {
            pending_break = true;
            continue;
        }
        if pending_break {
            if let Some(last) = normalized.chars().last()
                && !is_turn_punct(last)
            {
                normalized.push('。');
            }
            pending_break = false;
        }
        normalized.push(ch);
    }
    if ended_with_newline
        && let Some(last) = normalized.chars().last()
        && !is_turn_punct(last)
    {
        normalized.push('。');
    }

    let chars: Vec<char> = normalized.chars().collect();
    let start = chars.len().saturating_sub(max_chars);
    let slice: String = chars[start..].iter().collect();
    if slice.starts_with('。') {
        slice
    } else {
        format!("。{slice}")
    }
}

impl SafetensorsReranker {
    fn build_route_a_prefix_ids(
        &self,
        left_context: &str,
        raw_input: &str,
        scheme: ShuangpinScheme,
    ) -> Vec<u32> {
        let trimmed_ctx = left_context.trim();
        let unk = self.vocab.unk_token;
        if self.is_pinyin_conditioned() {
            // Exact `pinyin_char_v1` contract:
            // `[0] + ctx_ids + [51('|'), 52('~'), scheme_tid, 51('|')] + char_ids(X) + [52('~'),
            // 50('=')]`
            let mut prefix_ids = Vec::with_capacity(raw_input.len() + 48);
            prefix_ids.push(self.vocab.bos_token);
            if !trimmed_ctx.is_empty() {
                let formatted = format_lm_left_context(left_context, 88, "");
                let mut c_ids = self.vocab.encode(&formatted, false);
                c_ids.retain(|&id| id != unk);
                if c_ids.len() > 96 {
                    let drop = c_ids.len() - 96;
                    c_ids.drain(..drop);
                }
                prefix_ids.extend_from_slice(&c_ids);
            }
            let bar = self.vocab.token_id("|").unwrap_or(51);
            let tilde = self.vocab.token_id("~").unwrap_or(52);
            let eq = self.vocab.token_id("=").unwrap_or(50);
            let scheme_str = match scheme {
                ShuangpinScheme::Full => "p",
                ShuangpinScheme::Xiaohe => "x",
                ShuangpinScheme::Ziranma => "z",
                ShuangpinScheme::Microsoft => "m",
            };
            let scheme_tid = self
                .vocab
                .token_id(scheme_str)
                .unwrap_or(self.vocab.bos_token);
            prefix_ids.extend_from_slice(&[bar, tilde, scheme_tid, bar]);
            let mut char_buf = [0u8; 4];
            for ch in raw_input.to_ascii_lowercase().chars() {
                let s = ch.encode_utf8(&mut char_buf);
                if let Some(tid) = self.vocab.token_id(s) {
                    prefix_ids.push(tid);
                } else if ch == ';'
                    && let Some(tid) = self.vocab.token_id(":")
                {
                    prefix_ids.push(tid);
                }
            }
            prefix_ids.extend_from_slice(&[tilde, eq]);
            return prefix_ids;
        }

        let bounded_ctx = format_lm_left_context(left_context, 96, "。，");
        let mut prefix_ids = self.vocab.encode(&bounded_ctx, false);
        prefix_ids.retain(|&id| id != unk);
        if prefix_ids.is_empty() {
            prefix_ids.push(self.vocab.bos_token);
        }
        prefix_ids
    }

    /// Runs Route A (First-Principles Pinyin-Constrained Autoregressive Neural Beam Search)
    /// directly inside the on-device MLX Transformer + Multi-LoRA, optionally refined by Tier-2.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_constrained(
        &mut self,
        left_context: &str,
        app_bundle_id: &str,
        raw_input: &str,
        scheme: ShuangpinScheme,
        fuzzy: FuzzyConfig,
        pangu_spacing: bool,
        mode: ScoringMode,
        beam_width: usize,
    ) -> Vec<NeuralBeamCandidate> {
        let mut cands = self.decode_constrained_inner(
            left_context,
            app_bundle_id,
            raw_input,
            scheme,
            fuzzy,
            pangu_spacing,
            mode,
            beam_width,
            &[],
            None,
        );
        if let Some(t2) = &mut self.tier2 {
            t2.rerank_candidates(left_context, raw_input, scheme, mode, &mut cands);
        }
        cands
    }

    /// Pre-tokenizes personal/session entity pairs `(compact_pinyin, surface, boost)` into
    /// [`DynamicEntity`] entries ready for direct Route A beam injection.
    #[must_use]
    pub fn prepare_dynamic_entities(&self, raw: &[(String, String, f32)]) -> Vec<DynamicEntity> {
        let cap = self.channel_cfg.max_entity_bonus.clamp(0.5, 9.5);
        let unk = self.vocab.unk_token;
        raw.iter()
            .filter_map(|(py, surf, boost)| {
                let ids = self.vocab.encode(surf, false);
                if ids.is_empty() || ids.contains(&unk) {
                    return None;
                }
                #[allow(clippy::cast_precision_loss)]
                let scaled_bonus = (*boost * (ids.len().max(1) as f32)).min(cap);
                Some(DynamicEntity {
                    pinyin: py.to_ascii_lowercase(),
                    surface: surf.clone(),
                    token_ids: ids,
                    bonus: scaled_bonus,
                    is_ascii: surf.is_ascii(),
                })
            })
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_constrained_inner(
        &mut self,
        left_context: &str,
        app_bundle_id: &str,
        raw_input: &str,
        scheme: ShuangpinScheme,
        fuzzy: FuzzyConfig,
        pangu_spacing: bool,
        mode: ScoringMode,
        beam_width: usize,
        dynamic_entities: &[DynamicEntity],
        cancel: Option<BeamCancelToken<'_>>,
    ) -> Vec<NeuralBeamCandidate> {
        let Some(pinyin_index) = &self.pinyin_index else {
            return Vec::new();
        };
        if cancel.is_some_and(BeamCancelToken::is_cancelled) {
            return Vec::new();
        }
        let is_pc = self.is_pinyin_conditioned();
        let prefix_ids = self.build_route_a_prefix_ids(left_context, raw_input, scheme);
        let lora_scales = self.compute_active_lora_scales(app_bundle_id, left_context, &[]);

        let eos_slice = [self.vocab.bos_token];
        let (eff_closure_ids, eff_closure_w): (&[u32], f32) = if is_pc {
            (&eos_slice, 1.0)
        } else {
            (&self.closure_token_ids, self.closure_weight)
        };
        let cache_opt = if is_pc {
            None
        } else {
            Some(&mut self.beam_cache)
        };

        decode_constrained_beam_with_backend(
            self.engine.beam_backend(),
            pinyin_index,
            left_context,
            app_bundle_id,
            &prefix_ids,
            &lora_scales,
            eff_closure_ids,
            eff_closure_w,
            raw_input,
            scheme,
            fuzzy,
            pangu_spacing,
            mode,
            beam_width,
            is_pc,
            cache_opt,
            dynamic_entities,
            cancel,
            self.beam_cfg,
            self.channel_cfg,
        )
    }

    /// Dual-Proposal Exact Bayesian Decoding: combines Route A autoregressive BPE neural beam
    /// search with complementary Stage-1 word-level Viterbi proposals (`Exact`, `Fuzzy`,
    /// `TypoCorrected`), scoring every novel proposal under the exact same Bayesian objective
    /// `log P_LM(Y | C) + closure + exact_channel_cost(X | Y)`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn decode_constrained_with_proposals(
        &mut self,
        left_context: &str,
        app_bundle_id: &str,
        raw_input: &str,
        scheme: ShuangpinScheme,
        fuzzy: FuzzyConfig,
        pangu_spacing: bool,
        mode: ScoringMode,
        beam_width: usize,
        extra_stage1_candidates: &[(String, f32, bool)],
    ) -> Vec<NeuralBeamCandidate> {
        self.decode_constrained_with_proposals_and_entities(
            left_context,
            app_bundle_id,
            raw_input,
            scheme,
            fuzzy,
            pangu_spacing,
            mode,
            beam_width,
            extra_stage1_candidates,
            &[],
        )
    }

    /// Dual-Proposal Route A decoding with dynamically injected personal/session entities.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn decode_constrained_with_proposals_and_entities(
        &mut self,
        left_context: &str,
        app_bundle_id: &str,
        raw_input: &str,
        scheme: ShuangpinScheme,
        fuzzy: FuzzyConfig,
        pangu_spacing: bool,
        mode: ScoringMode,
        beam_width: usize,
        extra_stage1_candidates: &[(String, f32, bool)],
        dynamic_entities: &[DynamicEntity],
    ) -> Vec<NeuralBeamCandidate> {
        let mut ncands = self.decode_constrained_with_proposals_and_entities_tier1_only(
            left_context,
            app_bundle_id,
            raw_input,
            scheme,
            fuzzy,
            pangu_spacing,
            mode,
            beam_width,
            extra_stage1_candidates,
            dynamic_entities,
        );
        self.rerank_with_tier2(left_context, raw_input, scheme, mode, &mut ncands);
        ncands
    }

    /// Runs Tier-1 Route A + Stage-1 proposal fusion WITHOUT invoking optional Tier-2 reranking,
    /// enabling the live async worker to emit fast Tier-1 candidates immediately and defer Tier-2
    /// until a brief typing pause.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn decode_constrained_with_proposals_tier1_only(
        &mut self,
        left_context: &str,
        app_bundle_id: &str,
        raw_input: &str,
        scheme: ShuangpinScheme,
        fuzzy: chime_phonetics::FuzzyConfig,
        pangu_spacing: bool,
        mode: ScoringMode,
        beam_width: usize,
        extra_stage1_candidates: &[(String, f32, bool)],
    ) -> Vec<NeuralBeamCandidate> {
        self.decode_constrained_with_proposals_and_entities_tier1_only(
            left_context,
            app_bundle_id,
            raw_input,
            scheme,
            fuzzy,
            pangu_spacing,
            mode,
            beam_width,
            extra_stage1_candidates,
            &[],
        )
    }

    /// Tier-1-only Route A + Stage-1 proposal fusion with dynamically injected personal/session
    /// entities.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn decode_constrained_with_proposals_and_entities_tier1_only(
        &mut self,
        left_context: &str,
        app_bundle_id: &str,
        raw_input: &str,
        scheme: ShuangpinScheme,
        fuzzy: chime_phonetics::FuzzyConfig,
        pangu_spacing: bool,
        mode: ScoringMode,
        beam_width: usize,
        extra_stage1_candidates: &[(String, f32, bool)],
        dynamic_entities: &[DynamicEntity],
    ) -> Vec<NeuralBeamCandidate> {
        self.decode_constrained_with_proposals_and_entities_tier1_only_cancellable(
            left_context,
            app_bundle_id,
            raw_input,
            scheme,
            fuzzy,
            pangu_spacing,
            mode,
            beam_width,
            extra_stage1_candidates,
            dynamic_entities,
            None,
        )
    }

    /// Cancellable Tier-1-only Route A + Stage-1 proposal fusion with cooperative mid-beam
    /// preemption for fast burst typing.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn decode_constrained_with_proposals_and_entities_tier1_only_cancellable(
        &mut self,
        left_context: &str,
        app_bundle_id: &str,
        raw_input: &str,
        scheme: ShuangpinScheme,
        fuzzy: chime_phonetics::FuzzyConfig,
        pangu_spacing: bool,
        mode: ScoringMode,
        beam_width: usize,
        extra_stage1_candidates: &[(String, f32, bool)],
        dynamic_entities: &[DynamicEntity],
        cancel: Option<BeamCancelToken<'_>>,
    ) -> Vec<NeuralBeamCandidate> {
        let mut ncands = self.decode_constrained_inner(
            left_context,
            app_bundle_id,
            raw_input,
            scheme,
            fuzzy,
            pangu_spacing,
            mode,
            beam_width,
            dynamic_entities,
            cancel,
        );
        if extra_stage1_candidates.is_empty() || cancel.is_some_and(BeamCancelToken::is_cancelled) {
            return ncands;
        }

        let mut to_score: Vec<(String, f32, bool)> = Vec::new();
        let ch_cfg = self.channel_cfg;
        let mut primary_lattice: Option<Vec<Vec<pinyin_trie::TokenEdge>>> = None;
        let mut neighbor_lattice: Option<Vec<Vec<pinyin_trie::TokenEdge>>> = None;
        let mut mixed_jp_lattice: Option<Vec<Vec<pinyin_trie::TokenEdge>>> = None;
        let is_canonical_raw = chime_phonetics::can_segment_exact(&raw_input.to_ascii_lowercase());
        let has_vowel_pinyin = raw_input.bytes().any(|b| {
            matches!(
                b.to_ascii_lowercase(),
                b'a' | b'e' | b'i' | b'o' | b'u' | b'v'
            )
        });
        let unk = self.vocab.unk_token;
        for (txt, fallback_chan, fallback_exact) in extra_stage1_candidates {
            if ncands.iter().any(|c| c.text == *txt)
                || to_score.iter().any(|(existing, _, _)| existing == txt)
            {
                continue;
            }
            let aligned = self.pinyin_index.as_ref().and_then(|idx| {
                let prim = primary_lattice.get_or_insert_with(|| {
                    idx.build_token_lattice_with_config(raw_input, scheme, fuzzy, false, ch_cfg)
                });
                if let Some(res) = idx.exact_channel_cost_with_lattice(raw_input, txt, prim) {
                    return Some(res);
                }
                if scheme == ShuangpinScheme::Full && !is_canonical_raw {
                    let jp = mixed_jp_lattice.get_or_insert_with(|| {
                        idx.build_token_lattice_with_config(
                            raw_input,
                            scheme,
                            fuzzy,
                            false,
                            pinyin_trie::ChannelConfig {
                                allow_mixed_jianpin: true,
                                ..ch_cfg
                            },
                        )
                    });
                    if let Some(res) = idx.exact_channel_cost_with_lattice(raw_input, txt, jp) {
                        return Some(res);
                    }
                }
                if scheme == ShuangpinScheme::Full {
                    let neigh = neighbor_lattice.get_or_insert_with(|| {
                        idx.build_token_lattice_with_config(
                            raw_input,
                            scheme,
                            fuzzy,
                            false,
                            pinyin_trie::ChannelConfig {
                                enable_canonical_neighbor_typos: true,
                                canonical_neighbor_window: None,
                                ..ch_cfg
                            },
                        )
                    });
                    return idx.exact_channel_cost_with_lattice(raw_input, txt, neigh);
                }
                None
            });
            let (chan_cost, is_exact) = if let Some(res) = aligned {
                res
            } else {
                // Skip unaligned non-exact Stage-1 proposals (`Fuzzy`/`TypoCorrected` like
                // `nanning -> 南京`) that neither `primary_lattice` nor `neighbor_lattice`
                // accepted, as well as standalone single-char archaic/bound ghost readings from
                // `core.imedict` (`kuai -> 会`, `ji -> 给`) that `token_pinyin.json` excluded,
                // while keeping multi-char Stage-1 exact compounds (`会计`, `便宜`, `给予`) intact!
                let is_single_cjk = txt.chars().count() == 1
                    && txt.chars().all(|c| ('\u{4E00}'..='\u{9FA5}').contains(&c));
                let all_in_vocab = !self.vocab.encode(txt, false).contains(&unk);
                if !ncands.is_empty()
                    && all_in_vocab
                    && (!*fallback_exact || (has_vowel_pinyin && is_single_cjk))
                {
                    continue;
                }
                (*fallback_chan, *fallback_exact)
            };
            to_score.push((txt.clone(), chan_cost, is_exact));
        }

        if !to_score.is_empty() {
            let bcfg = self.beam_cfg;
            let lower_raw = raw_input.to_ascii_lowercase();
            let is_single_syl = scheme == ShuangpinScheme::Full
                && !raw_input.contains('\'')
                && chime_phonetics::is_valid_syllable(&lower_raw);
            let eff_mode = if is_single_syl
                || (!left_context.trim().is_empty()
                    && raw_input.len() <= bcfg.contextual_short_phrase_max_bytes)
            {
                ScoringMode::OpenContextual
            } else {
                mode
            };
            let texts: Vec<String> = to_score.iter().map(|(t, _, _)| t.clone()).collect();
            let lps = self.score_candidates_exact_bayesian_with_pinyin(
                left_context,
                app_bundle_id,
                raw_input,
                scheme,
                &texts,
                eff_mode,
            );
            let mut extra_scored: Vec<NeuralBeamCandidate> = Vec::new();
            for ((txt, chan_cost, is_exact), lp) in to_score.into_iter().zip(lps) {
                if lp.is_finite() {
                    extra_scored.push(NeuralBeamCandidate {
                        text: txt,
                        score: lp + chan_cost,
                        lm_log_prob: lp,
                        channel_cost: chan_cost,
                        is_exact,
                        consumed_bytes: raw_input.len(),
                    });
                }
            }
            if !extra_scored.is_empty() {
                // Apply the same Cache-LM left-context repetition prior to Stage-1 proposals so
                // Route A and Stage-1 candidates compete on an identical Bayesian manifold!
                beam_decoder::apply_left_context_cache_bonus(left_context, &mut extra_scored);
                ncands.extend(extra_scored);
                ncands.sort_by(|a, b| b.score.total_cmp(&a.score));
                beam_decoder::apply_pronoun_symmetry(left_context, &mut ncands);
            }
        }
        ncands
    }

    /// Returns `true` if a mounted Tier-2 reranker would escalate for `cands` (zero GPU work).
    #[must_use]
    pub fn should_escalate_tier2(&self, cands: &[NeuralBeamCandidate]) -> bool {
        self.tier2
            .as_ref()
            .is_some_and(|t2| t2.should_escalate(cands))
    }

    /// Runs mounted Tier-2 reranking in place on `cands`. Returns `true` if Tier-2 ran.
    pub fn rerank_with_tier2(
        &mut self,
        left_context: &str,
        raw_input: &str,
        scheme: ShuangpinScheme,
        mode: ScoringMode,
        cands: &mut [NeuralBeamCandidate],
    ) -> bool {
        self.tier2
            .as_mut()
            .is_some_and(|t2| t2.rerank_candidates(left_context, raw_input, scheme, mode, cands))
    }

    /// Computes exact unnormalized Bayesian log-likelihoods `log P_LM(Y | C) (+ closure)` on the
    /// exact same `"。，"` / `left_context` manifold as [`Self::decode_constrained`], used to score
    /// exact-pinyin multi-character lexicon / `.imepack` / custom phrase hypotheses without any
    /// static unigram or bigram bias!
    pub fn score_candidates_exact_bayesian(
        &mut self,
        left_context: &str,
        app_bundle_id: &str,
        candidate_texts: &[String],
        mode: ScoringMode,
    ) -> Vec<f32> {
        self.score_candidates_exact_bayesian_with_pinyin(
            left_context,
            app_bundle_id,
            "",
            ShuangpinScheme::Full,
            candidate_texts,
            mode,
        )
    }

    /// Computes exact unnormalized Bayesian log-likelihoods `log P(Y | C, X) (+ closure)` matching
    /// both legacy text-LM and `pinyin_char_v1` Pinyin-conditioned bundles.
    pub fn score_candidates_exact_bayesian_with_pinyin(
        &mut self,
        left_context: &str,
        app_bundle_id: &str,
        raw_input: &str,
        scheme: ShuangpinScheme,
        candidate_texts: &[String],
        mode: ScoringMode,
    ) -> Vec<f32> {
        if candidate_texts.is_empty() {
            return Vec::new();
        }
        let is_pc = self.is_pinyin_conditioned();
        let unk = self.vocab.unk_token;
        let prefix_ids = self.build_route_a_prefix_ids(left_context, raw_input, scheme);

        let lora_scales =
            self.compute_active_lora_scales(app_bundle_id, left_context, candidate_texts);

        if self
            .engine
            .ensure_prefix_cached_with_scales(&prefix_ids, &lora_scales)
            .is_err()
        {
            return vec![f32::NEG_INFINITY; candidate_texts.len()];
        }

        let mut valid_mask = Vec::with_capacity(candidate_texts.len());
        let mut encoded = Vec::with_capacity(candidate_texts.len());
        for text in candidate_texts {
            let ids = self.vocab.encode(text, false);
            let valid = !ids.is_empty() && !ids.contains(&unk);
            valid_mask.push(valid);
            encoded.push(if valid { ids } else { Vec::new() });
        }

        let eos_slice = [self.vocab.bos_token];
        let (eff_closure_ids, eff_closure_weight): (&[u32], f32) = if is_pc {
            (&eos_slice, 1.0)
        } else {
            let w = match mode {
                ScoringMode::ClosedSentence => self.closure_weight,
                ScoringMode::OpenContextual | ScoringMode::BeamPrefixGuidance => 0.0,
            };
            (&self.closure_token_ids, w)
        };
        let Ok(joint_lps) = self.engine.score_candidates_with_closure(
            &encoded,
            &lora_scales,
            eff_closure_ids,
            eff_closure_weight,
        ) else {
            return vec![f32::NEG_INFINITY; candidate_texts.len()];
        };

        joint_lps
            .into_iter()
            .zip(valid_mask)
            .map(|(lp, ok)| if ok { lp } else { f32::NEG_INFINITY })
            .collect()
    }

    /// Number of mounted `Multi-LoRA` sidecar adapters.
    #[must_use]
    pub fn lora_count(&self) -> usize {
        self.engine.lora_count()
    }

    /// Computes zero-meaned conditional log-likelihood bonuses `log P(cand | left_context)` on
    /// Metal GPU while mutating the owned `MlxPrefixCache` in place (zero locks!).
    pub fn score_candidates(&mut self, left_context: &str, candidate_texts: &[String]) -> Vec<f32> {
        self.score_candidates_with_app(left_context, "", candidate_texts)
    }

    /// Computes zero-meaned conditional log-likelihood bonuses with dynamic `Multi-LoRA` routing
    /// conditioned on `(app_bundle_id, left_context, candidate_texts)`.
    pub fn score_candidates_with_app(
        &mut self,
        left_context: &str,
        app_bundle_id: &str,
        candidate_texts: &[String],
    ) -> Vec<f32> {
        self.score_candidates_with_mode(left_context, app_bundle_id, candidate_texts, false)
    }

    /// Computes zero-meaned conditional log-likelihood bonuses, optionally disabling right-boundary
    /// punctuation closure when `open_prefix` is true (used for mid-sentence beam guidance).
    pub fn score_candidates_with_mode(
        &mut self,
        left_context: &str,
        app_bundle_id: &str,
        candidate_texts: &[String],
        open_prefix: bool,
    ) -> Vec<f32> {
        let mode = if open_prefix {
            ScoringMode::BeamPrefixGuidance
        } else {
            ScoringMode::ClosedSentence
        };
        self.score_candidates_with_scoring_mode(left_context, app_bundle_id, candidate_texts, mode)
    }

    /// Computes zero-meaned conditional log-likelihood bonuses under an explicit [`ScoringMode`].
    #[allow(clippy::too_many_lines)]
    pub fn score_candidates_with_scoring_mode(
        &mut self,
        left_context: &str,
        app_bundle_id: &str,
        candidate_texts: &[String],
        mode: ScoringMode,
    ) -> Vec<f32> {
        if candidate_texts.is_empty() {
            return Vec::new();
        }
        let trimmed_ctx = left_context.trim();
        let has_left_ctx = !trimmed_ctx.is_empty();
        let unk = self.vocab.unk_token;

        let mut valid_mask = Vec::with_capacity(candidate_texts.len());
        let mut char_lens = Vec::with_capacity(candidate_texts.len());
        let mut encoded = Vec::with_capacity(candidate_texts.len());
        let mut max_char_len = 0usize;
        for text in candidate_texts {
            let ids = self.vocab.encode(text, false);
            let c_len = text.chars().filter(|c| !c.is_whitespace()).count().max(1);
            let valid = !ids.is_empty() && !ids.contains(&unk);
            if valid && text.chars().any(|c| ('\u{4E00}'..='\u{9FA5}').contains(&c)) {
                max_char_len = max_char_len.max(c_len);
            }
            valid_mask.push(valid);
            char_lens.push(c_len);
            if valid {
                encoded.push(ids);
            } else {
                encoded.push(Vec::new());
            }
        }

        // For short 1-3 character standalone words with no left context (`zidao`, `gen`, `sihu`),
        // Stage-1 `core.imedict` already holds calibrated multi-corpus + 28-layer Qwen3 priors!
        let valid_count = valid_mask.iter().filter(|&&v| v).count();
        if valid_count < 2 || (!has_left_ctx && max_char_len <= 3) {
            return vec![0.0; candidate_texts.len()];
        }

        // Bound sliding context window to the trailing 96 characters and always anchor RoPE
        // position 0 with `"。"` while preserving `\n` turn boundaries as `'。'`.
        let bounded_ctx = format_lm_left_context(left_context, 96, "。");

        let mut prefix_ids = self.vocab.encode(&bounded_ctx, false);
        prefix_ids.retain(|&id| id != unk);
        if prefix_ids.is_empty() {
            prefix_ids.push(self.vocab.bos_token);
        }

        let lora_scales =
            self.compute_active_lora_scales(app_bundle_id, left_context, candidate_texts);

        // Candidate Longest Common Prefix (LCP) KV-Cache reuse: when all valid candidates share
        // the same character length and at least 1 common leading token (typical for long-sentence
        // homophone beams where only the last 2-3 chars diverge), prefill `left_context + LCP`
        // once at batch=1 and score only the diverging suffixes! Mathematically 100% exact.
        let (min_valid_clen, max_valid_clen, min_tok_len) = encoded
            .iter()
            .zip(char_lens.iter())
            .zip(valid_mask.iter())
            .filter(|&((_, _), &v)| v)
            .fold(
                (usize::MAX, 0usize, usize::MAX),
                |(min_c, max_c, min_t), ((ids, &clen), _)| {
                    (min_c.min(clen), max_c.max(clen), min_t.min(ids.len()))
                },
            );
        let lcp_len = if min_valid_clen == max_valid_clen && min_tok_len >= 2 {
            let max_lcp = min_tok_len - 1;
            let mut valid_iter = encoded
                .iter()
                .zip(valid_mask.iter())
                .filter_map(|(ids, &v)| v.then_some(ids.as_slice()));
            if let Some(first) = valid_iter.next() {
                let mut common = max_lcp;
                for other in valid_iter {
                    common = first[..common]
                        .iter()
                        .zip(other.iter())
                        .take_while(|(a, b)| a == b)
                        .count();
                    if common == 0 {
                        break;
                    }
                }
                common
            } else {
                0
            }
        } else {
            0
        };

        let (effective_prefix, scoring_encoded): (Vec<u32>, Vec<Vec<u32>>) = if lcp_len > 0 {
            let first_valid = encoded
                .iter()
                .zip(valid_mask.iter())
                .find_map(|(ids, &v)| v.then_some(ids.as_slice()))
                .unwrap_or(&[]);
            let mut ext_prefix = Vec::with_capacity(prefix_ids.len() + lcp_len);
            ext_prefix.extend_from_slice(&prefix_ids);
            ext_prefix.extend_from_slice(&first_valid[..lcp_len]);
            let suffixes = encoded
                .iter()
                .zip(valid_mask.iter())
                .map(|(ids, &v)| {
                    if v {
                        ids[lcp_len..].to_vec()
                    } else {
                        Vec::new()
                    }
                })
                .collect();
            (ext_prefix, suffixes)
        } else {
            (prefix_ids, encoded.clone())
        };

        if self
            .engine
            .ensure_prefix_cached_with_scales(&effective_prefix, &lora_scales)
            .is_err()
        {
            return vec![0.0; candidate_texts.len()];
        }

        let eff_closure_weight = match mode {
            ScoringMode::ClosedSentence => self.closure_weight,
            ScoringMode::OpenContextual | ScoringMode::BeamPrefixGuidance => 0.0,
        };
        let Ok(joint_lps) = self.engine.score_candidates_with_closure(
            &scoring_encoded,
            &lora_scales,
            &self.closure_token_ids,
            eff_closure_weight,
        ) else {
            return vec![0.0; candidate_texts.len()];
        };

        // Lossless-CJK vocabularies (`>= 32K`, retaining 100% of all Qwen3 CJK BPE tokens) have
        // no pruned-word subword-split inflation, so `split_pen = 0.0`; compact pruned `< 32K`
        // vocabularies retain the `1.85` subword-compression compensation.
        let split_pen = if self.config.vocab_size >= 32_768 {
            0.0
        } else {
            1.85
        };
        let (norm_scores, mean_lp) = Self::normalize_with_bpe_compression_prior(
            joint_lps,
            &char_lens,
            &encoded,
            &valid_mask,
            valid_count,
            split_pen,
        );

        let eff_scale = match mode {
            ScoringMode::BeamPrefixGuidance => 0.42,
            ScoringMode::OpenContextual => 1.18,
            ScoringMode::ClosedSentence => {
                if has_left_ctx {
                    1.18
                } else {
                    self.weight_scale
                }
            }
        };

        norm_scores
            .into_iter()
            .zip(valid_mask)
            .map(|(lp, valid)| {
                if valid {
                    (lp - mean_lp) * eff_scale
                } else {
                    0.0
                }
            })
            .collect()
    }

    /// Computes exact length-normalized per-character mean log-probability
    /// (`log P(text | left_context) / char_len`) for variable-length candidate comparisons (e.g.
    /// perplexity-gated voice filler pruning). Returns `None` for empty or OOV candidates.
    pub fn score_mean_char_logprob(
        &mut self,
        left_context: &str,
        candidate_texts: &[String],
    ) -> Vec<Option<f32>> {
        if candidate_texts.is_empty() {
            return Vec::new();
        }
        let unk = self.vocab.unk_token;
        let bounded_ctx = format_lm_left_context(left_context, 96, "。");

        let mut prefix_ids = self.vocab.encode(&bounded_ctx, false);
        prefix_ids.retain(|&id| id != unk);
        if prefix_ids.is_empty() {
            prefix_ids.push(self.vocab.bos_token);
        }

        let mut valid_mask = Vec::with_capacity(candidate_texts.len());
        let mut char_lens = Vec::with_capacity(candidate_texts.len());
        let mut encoded = Vec::with_capacity(candidate_texts.len());
        for text in candidate_texts {
            let ids = self.vocab.encode(text, false);
            let c_len = text.chars().filter(|c| !c.is_whitespace()).count().max(1);
            let valid = !ids.is_empty() && !ids.contains(&unk);
            valid_mask.push(valid);
            char_lens.push(c_len);
            encoded.push(if valid { ids } else { Vec::new() });
        }

        if !valid_mask.iter().any(|&v| v) {
            return vec![None; candidate_texts.len()];
        }

        let lora_scales = self.compute_active_lora_scales("", left_context, candidate_texts);
        if self
            .engine
            .ensure_prefix_cached_with_scales(&prefix_ids, &lora_scales)
            .is_err()
        {
            return vec![None; candidate_texts.len()];
        }

        let Ok(joint_lps) = self.engine.score_candidates_with_closure(
            &encoded,
            &lora_scales,
            &self.closure_token_ids,
            0.0,
        ) else {
            return vec![None; candidate_texts.len()];
        };

        joint_lps
            .into_iter()
            .zip(char_lens)
            .zip(valid_mask)
            .map(|((lp, c_len), valid)| {
                #[allow(clippy::cast_precision_loss)]
                if valid && lp.is_finite() {
                    Some(lp / (c_len as f32))
                } else {
                    None
                }
            })
            .collect()
    }

    fn normalize_with_bpe_compression_prior(
        joint_lps: Vec<f32>,
        char_lens: &[usize],
        encoded: &[Vec<u32>],
        valid_mask: &[bool],
        valid_count: usize,
        split_pen: f32,
    ) -> (Vec<f32>, f32) {
        #[allow(clippy::cast_precision_loss)]
        let mean_clen: f32 = char_lens
            .iter()
            .zip(valid_mask.iter())
            .filter_map(|(&c, &v)| v.then_some(c as f32))
            .sum::<f32>()
            / (valid_count as f32);
        #[allow(clippy::cast_precision_loss)]
        let min_tok_per_char: f32 = encoded
            .iter()
            .zip(char_lens.iter())
            .zip(valid_mask.iter())
            .filter_map(|((ids, &clen), &v)| {
                (v && clen >= 2).then_some((ids.len() as f32) / (clen as f32))
            })
            .fold(1.0_f32, f32::min);
        let norm_scores: Vec<f32> = joint_lps
            .into_iter()
            .zip(char_lens.iter())
            .zip(encoded.iter())
            .map(|((lp, &clen), ids)| {
                #[allow(clippy::cast_precision_loss)]
                let rel_denom = ((clen as f32) / mean_clen.max(1.0)).powf(0.42);
                #[allow(clippy::cast_precision_loss)]
                let extra_splits = if clen >= 2 {
                    ((ids.len() as f32) - min_tok_per_char * (clen as f32)).max(0.0)
                } else {
                    0.0
                };
                (lp - split_pen * extra_splits) / rel_denom
            })
            .collect();
        #[allow(clippy::cast_precision_loss)]
        let mean_lp: f32 = norm_scores
            .iter()
            .zip(valid_mask.iter())
            .filter_map(|(&s, &v)| v.then_some(s))
            .sum::<f32>()
            / (valid_count as f32);
        (norm_scores, mean_lp)
    }

    /// Returns the loaded model configuration.
    #[must_use]
    pub const fn config(&self) -> &ModelConfig {
        &self.config
    }
}

/// Synchronous neural language-model scoring port decoupling callers and tests from concrete
/// `SafetensorsReranker` / Metal engine internals.
pub trait NeuralScoringPort {
    /// Scores candidate surface strings under `ScoringMode::ClosedSentence`.
    fn score_batch(
        &mut self,
        left_context: &str,
        app_bundle_id: &str,
        candidates: &[String],
    ) -> Vec<f32> {
        self.score_batch_with_mode(
            left_context,
            app_bundle_id,
            candidates,
            ScoringMode::ClosedSentence,
        )
    }

    /// Scores candidate surface strings under the requested [`ScoringMode`].
    fn score_batch_with_mode(
        &mut self,
        left_context: &str,
        app_bundle_id: &str,
        candidates: &[String],
        mode: ScoringMode,
    ) -> Vec<f32>;

    /// Returns the number of mounted runtime `LoRA` adapters.
    fn lora_count(&self) -> usize;

    /// Trims transient KV caches and GPU memory pools under OS memory pressure.
    fn trim_memory(&mut self);
}

impl NeuralScoringPort for SafetensorsReranker {
    #[inline]
    fn score_batch_with_mode(
        &mut self,
        left_context: &str,
        app_bundle_id: &str,
        candidates: &[String],
        mode: ScoringMode,
    ) -> Vec<f32> {
        Self::score_candidates_with_scoring_mode(
            self,
            left_context,
            app_bundle_id,
            candidates,
            mode,
        )
    }

    #[inline]
    fn lora_count(&self) -> usize {
        Self::lora_count(self)
    }

    #[inline]
    fn trim_memory(&mut self) {
        Self::trim_memory(self);
    }
}
