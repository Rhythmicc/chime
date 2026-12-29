//! Chime IME core session state machine, bounded LRU session pool, smart Chinese punctuation,
//! step-by-step partial selection, candidate paging, `Tab` typo rollback, and Stage-2 async
//! reranking.

#![forbid(unsafe_code)]

mod assets;
mod async_poll;
mod commit;
pub mod config;
mod context_bus;
pub mod datetime;
pub mod domain;
pub mod emoji;
pub mod evolution;
mod inline_english;
pub mod key;
mod key_dispatch;
pub mod metrics;
pub mod personalize;
pub mod punctuation;
#[cfg(feature = "neural-mlx")]
mod route_a;
pub mod sanitize;
mod session;
mod session_api;
pub mod tuning;
mod voice_bridge;

#[cfg(feature = "neural-mlx")]
use std::{
    collections::HashMap,
    time::{Duration, Instant},
};
use std::{collections::VecDeque, path::PathBuf};

pub use chime_decoder::{Candidate, NeuralReranker};
use chime_decoder::{LatticeDecoder, MatchKind};
pub use chime_lexicon::{
    HabitMemoryPort, StaticLexiconLookup, UserSyncImportReport, UserSyncSnapshot,
};
use chime_lexicon::{Lexicon, UserStore, VariantNormalizer};
#[cfg(feature = "neural-mlx")]
use chime_neural::AsyncRerankHandle;
#[cfg(feature = "neural-mlx")]
pub use chime_neural::{
    AsyncWakeCallback, VoiceLmRescueClient, VoiceLmRescueRequest, VoiceLmRescueResult,
};
use chime_phonetics::{ShuangpinScheme, format_segmented_preedit};
pub use chime_phonetics::{TouchKeyAlt, TouchKeyHint};
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use crate::{
    config::{
        CandidateLayout, CandidateMaterial, CandidateTheme, ChimeConfig, ConfigError,
        EnglishToggleKey, ShiftCommitMode, VoiceConfig,
    },
    domain::{EntityScope, GenerationId, KeyStrokeBuffer, RollingContext, SessionId},
    key::{KeyEvent, VirtualKey},
    metrics::{RuntimeCounters, RuntimeCountersSnapshot},
    personalize::{
        ImePackManifest, InstalledImePack, PackBuildOptions, PersonalizeError, TrainingRecord,
        build_colab_training_jsonl, build_imepack_dir, build_imepack_v2, discover_installed_packs,
        install_imepack_dir,
    },
    punctuation::PunctuationState,
    sanitize::{SanitizeReport, sanitize_corpus_text},
    tuning::{
        EntityTuningConfig, FusionWeightsConfig, MergeTuningConfig, TimingBudgetConfig,
        TuningConfig,
    },
};
use crate::{context_bus::EntityContextBus, session::InputSession};

/// Maximum concurrent sessions retained in Rust regardless of leaked `IMKInputController` shells.
pub const MAX_ACTIVE_SESSIONS: usize = 32;

/// Errors raised when importing external dictionaries/packs or reloading `ChimeEngine`.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum EngineError {
    /// Configuration error.
    #[error(transparent)]
    Config(#[from] ConfigError),
    /// Lexicon / `SQLite` / `mmap` error.
    #[error(transparent)]
    Lexicon(#[from] chime_lexicon::LexiconError),
    /// Neural model load error.
    #[cfg(feature = "neural-mlx")]
    #[error(transparent)]
    Neural(#[from] chime_neural::NeuralError),
    /// Personalization pack error.
    #[error(transparent)]
    Personalize(#[from] PersonalizeError),
    /// I/O error.
    #[error("engine I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Snapshot returned synchronously (<2ms) to the Swift UI on every keystroke or navigation action.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[allow(clippy::struct_excessive_bools)]
pub struct EngineResponse {
    /// True if the IME consumed the keystroke; false if `macOS` should pass it to the client app.
    pub handled: bool,
    /// Text to commit immediately to `NSTextInputClient.insertText`.
    pub committed_text: String,
    /// Formatted inline marked preedit text (`今天 wo'men` or `ni'hao`).
    pub preedit_text: String,
    /// Current page of ranked candidates for the non-activating `NSPanel`.
    pub candidates: Vec<Candidate>,
    /// Highlighted candidate index (`0..candidates.len()`) within the current page.
    pub highlighted_index: usize,
    /// Current 0-based page index.
    pub page_index: usize,
    /// Total number of candidate pages available.
    pub total_pages: usize,
    /// Total number of ranked candidates available across all pages (`0` when not composing).
    #[serde(default)]
    pub total_candidates: usize,
    /// Per-candidate 4-bit Mandarin tone mask for the candidate's leading CJK character
    /// (`bit 0` = tone 1 .. `bit 3` = tone 4; `0` for non-CJK/neutral), aligned 1:1 with
    /// `candidates`.
    #[serde(default)]
    pub candidate_tones: Vec<u8>,
    /// True when inline English pass-through mode is toggled on.
    pub inline_english_mode: bool,
    /// True when Chinese full-width smart punctuation (`。，`) is active (`false` = ASCII `.,`).
    pub chinese_punctuation: bool,
    /// True when the candidate panel is expanded into the `5x5` 2D grid (`↓` key).
    pub grid_expanded: bool,
    /// Next-clause contextual auto-completion preview (`⇥ ，千金散尽还复来`) ready for `Tab`.
    pub ghost_text: String,
    /// Candidate window layout orientation (`horizontal` or `vertical`).
    pub candidate_layout: CandidateLayout,
    /// Candidate font size in points (`13..=20`).
    pub candidate_font_size: u32,
    /// Whether to display a brief HUD badge near the cursor on mode/punctuation switch.
    pub show_status_toast: bool,
    /// Number of characters immediately preceding the cursor to replace when committing an inline
    /// `En`-mode spelling correction or `Backspace` undo (`0` for normal insertion).
    #[serde(default)]
    pub replace_prev_chars: usize,
    /// Optional custom status toast text (e.g. `"teh → the"` or `"已撤回 → teh"`).
    #[serde(default)]
    pub toast_override: String,
    /// Monotonic keystroke generation ID for anti-jitter async rerank validation.
    pub generation_id: u64,
}

/// Lazy slice of ranked candidates returned for continuous mobile scrolling without serializing
/// hundreds of rare characters on every keystroke.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CandidateSliceResponse {
    /// Starting 0-based global candidate index of `candidates`.
    pub offset: usize,
    /// Total number of ranked candidates currently available in the active session.
    pub total_candidates: usize,
    /// Ranked candidate slice covering `offset..offset + candidates.len()`.
    pub candidates: Vec<Candidate>,
    /// Per-candidate 4-bit Mandarin tone mask (`bit 0` = tone 1 .. `bit 3` = tone 4; `0` for
    /// non-CJK/neutral), aligned 1:1 with `candidates`.
    #[serde(default)]
    pub candidate_tones: Vec<u8>,
}

/// Summary of a single mounted `.imepack` cartridge reported to the `macOS` Preferences window.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstalledPackSummary {
    /// Canonical cartridge slug (`"classics-poetry"`, `"tech-developer"`, …).
    pub id: String,
    /// Human-readable display name.
    pub name: String,
    /// Installed cartridge version string.
    pub version: String,
    /// True if this cartridge mounts a `LoRA` adapter onto Metal GPU.
    pub has_lora: bool,
}

/// Runtime status summary displayed in the `macOS` Preferences window.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineStatus {
    /// Active keyboard scheme name.
    pub scheme: ShuangpinScheme,
    /// Total indexed Pinyin reading groups across static + user layers.
    pub pinyin_keys: usize,
    /// Total word entries across static + user layers.
    pub word_entries: usize,
    /// Learned user habits in `SQLite` WAL store.
    pub learned_habits: usize,
    /// True if a Stage-2 `Safetensors` neural reranker is active.
    pub neural_loaded: bool,
    /// True if an optional local Tier-2 MLX reranker (`Qwen3-1.7B/4B-Base` 4-bit) is mounted.
    #[serde(default)]
    pub tier2_loaded: bool,
    /// Resolved path of the mounted or detected local Tier-2 model directory, if any.
    #[serde(default)]
    pub tier2_model_dir: String,
    /// Number of installed `.imepack` cartridges mounted from `packs/`.
    #[serde(default)]
    pub installed_packs: usize,
    /// Number of active `Multi-LoRA` sidecar adapters mounted on Metal GPU.
    #[serde(default)]
    pub active_loras: usize,
    /// Detailed metadata for each mounted `.imepack` cartridge.
    #[serde(default)]
    pub pack_details: Vec<InstalledPackSummary>,
}

#[cfg(feature = "neural-mlx")]
#[derive(Default)]
struct AsyncWakeSlot(Option<AsyncWakeCallback>);

#[cfg(feature = "neural-mlx")]
impl std::fmt::Debug for AsyncWakeSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("AsyncWakeSlot")
            .field(&self.0.is_some())
            .finish()
    }
}

/// Core IME engine managing layered `mmap` lexicons, `SQLite` WAL user store, Stage-2 worker, and
/// LRU sessions.
#[derive(Debug)]
pub struct ChimeEngine {
    app_support_dir: Option<PathBuf>,
    bundle_resources_dir: Option<PathBuf>,
    config: ChimeConfig,
    lexicon: Lexicon,
    user_store: UserStore,
    variant_normalizer: VariantNormalizer,
    decoder: LatticeDecoder,
    #[cfg(feature = "neural-mlx")]
    async_reranker: Option<AsyncRerankHandle>,
    #[cfg(feature = "neural-mlx")]
    async_wake_cb: AsyncWakeSlot,
    installed_packs_count: usize,
    installed_packs_meta: Vec<InstalledPackSummary>,
    inline_english_mode: bool,
    sessions: VecDeque<InputSession>,
    next_session_id: u64,
    /// Unified RAM-only cross-window/cross-modal entity & per-app sliding context bus.
    entity_bus: EntityContextBus,
    /// Strongly-typed tuning hyperparameters (loadable from TOML via `CHIME_TUNING_CONFIG` or
    /// [`ChimeEngine::set_tuning_config`], `clade:RFC-64` M5.2).
    tuning: TuningConfig,
    /// Lock-free runtime diagnostic counters (`clade:RFC-64` M0.7).
    counters: RuntimeCounters,
}

impl Default for ChimeEngine {
    fn default() -> Self {
        Self::new(ChimeConfig::default())
    }
}

impl ChimeEngine {
    /// Initializes an in-memory engine with built-in seed vocabulary (ideal for unit tests &
    /// stateless CLI).
    #[must_use]
    pub fn new(config: ChimeConfig) -> Self {
        Self {
            app_support_dir: None,
            bundle_resources_dir: None,
            config,
            lexicon: Lexicon::with_builtin_seed(),
            user_store: UserStore::new(),
            variant_normalizer: VariantNormalizer::with_builtin_rules(),
            decoder: LatticeDecoder::new(),
            #[cfg(feature = "neural-mlx")]
            async_reranker: None,
            #[cfg(feature = "neural-mlx")]
            async_wake_cb: AsyncWakeSlot::default(),
            installed_packs_count: 0,
            installed_packs_meta: Vec::new(),
            inline_english_mode: false,
            sessions: VecDeque::with_capacity(MAX_ACTIVE_SESSIONS),
            next_session_id: 1,
            entity_bus: EntityContextBus::new(),
            tuning: TuningConfig::load_from_env(),
            counters: RuntimeCounters::default(),
        }
    }

    /// Initializes an engine with pre-mounted [`Lexicon`], [`UserStore`], and optional MLX GPU
    /// worker (used by engine-level timing benchmarks and integration tests).
    #[cfg(feature = "neural-mlx")]
    #[must_use]
    pub fn with_custom_assets(
        config: ChimeConfig,
        lexicon: Lexicon,
        user_store: UserStore,
        async_reranker: Option<AsyncRerankHandle>,
        tuning: TuningConfig,
    ) -> Self {
        if let Some(worker) = async_reranker.as_ref() {
            worker.set_search_config(tuning.beam, tuning.channel);
        }
        Self {
            app_support_dir: None,
            bundle_resources_dir: None,
            config,
            lexicon,
            user_store,
            variant_normalizer: VariantNormalizer::with_builtin_rules(),
            decoder: LatticeDecoder::new(),
            async_reranker,
            async_wake_cb: AsyncWakeSlot::default(),
            installed_packs_count: 0,
            installed_packs_meta: Vec::new(),
            inline_english_mode: false,
            sessions: VecDeque::with_capacity(MAX_ACTIVE_SESSIONS),
            next_session_id: 1,
            entity_bus: EntityContextBus::new(),
            tuning,
            counters: RuntimeCounters::default(),
        }
    }

    /// Returns the active [`TuningConfig`].
    #[must_use]
    pub const fn tuning_config(&self) -> TuningConfig {
        self.tuning
    }

    /// Registers a push-notification callback fired by the background Metal GPU worker immediately
    /// after emitting an async Route-A, rerank, or ghost result (`clade:RFC-64` M4.2).
    #[cfg(feature = "neural-mlx")]
    pub fn set_async_wake_callback(&mut self, cb: Option<AsyncWakeCallback>) {
        self.async_wake_cb.0.clone_from(&cb);
        if let Some(worker) = self.async_reranker.as_ref() {
            worker.set_wake_callback(cb);
        }
    }

    /// Replaces the active [`TuningConfig`] and pushes updated beam/channel parameters to the
    /// background MLX worker when attached.
    pub fn set_tuning_config(&mut self, tuning: TuningConfig) {
        self.tuning = tuning;
        #[cfg(feature = "neural-mlx")]
        if let Some(worker) = self.async_reranker.as_ref() {
            worker.set_search_config(tuning.beam, tuning.channel);
        }
    }

    /// Returns a point-in-time snapshot of [`RuntimeCountersSnapshot`].
    #[must_use]
    pub fn runtime_counters(&self) -> RuntimeCountersSnapshot {
        #[cfg(feature = "neural-mlx")]
        let tier2_changed = self
            .async_reranker
            .as_ref()
            .map_or(0, AsyncRerankHandle::tier2_changed_top1_count);
        #[cfg(not(feature = "neural-mlx"))]
        let tier2_changed = 0;
        self.counters.snapshot(tier2_changed)
    }

    /// Resets all runtime diagnostic counters (including the worker's Tier-2 counter).
    pub fn reset_runtime_counters(&self) {
        self.counters.reset();
        #[cfg(feature = "neural-mlx")]
        if let Some(worker) = self.async_reranker.as_ref() {
            worker.reset_tier2_counters();
        }
    }

    pub(crate) fn record_app_rolling_context(&mut self, app_bundle_id: &str, text: &str) {
        self.entity_bus
            .record_app_rolling_context(app_bundle_id, text);
    }

    pub(crate) fn record_app_discourse_history(&mut self, app_bundle_id: &str, text: &str) {
        self.entity_bus
            .record_app_discourse_history(app_bundle_id, text);
    }

    /// Returns the active per-app block-sliding cross-modal discourse history (`[HISTORY]`) if
    /// fresh within the 20-minute session window.
    #[must_use]
    pub fn active_discourse_history(&self, app_bundle_id: &str) -> Option<&str> {
        self.entity_bus.active_discourse_history(app_bundle_id)
    }

    fn effective_page_size(&self, idx: usize) -> usize {
        if self.sessions[idx].composing.grid_expanded {
            25
        } else {
            self.config.page_size.max(1)
        }
    }

    #[cfg(feature = "neural-mlx")]
    fn active_dynamic_entities(
        &self,
        lower_raw: &str,
        app_bundle_id: &str,
        now_epoch_secs: u64,
    ) -> Vec<(String, String, f32)> {
        let raw_clean: String = lower_raw.chars().filter(|&c| c != '\'').collect();
        if raw_clean.len() < 2 {
            return Vec::new();
        }
        let mut out: Vec<(String, String, f32)> = Vec::new();
        let now = Instant::now();
        // 1. Live screen/window/clipboard & 1-correction entities (highest priority, both ASCII &
        //    CJK, 10-min TTL, RAM-only).
        let ent_cfg = self.tuning.entity;
        for entry in self.entity_bus.live_entities_rev() {
            if now.saturating_duration_since(entry.last_seen) >= Duration::from_mins(10) {
                continue;
            }
            let surf = &entry.surface;
            let key = &entry.compact_key;
            let min_len = if entry.is_ascii { 2 } else { 4 };
            if key.len() >= min_len
                && raw_clean.contains(key.as_str())
                && !out.iter().any(|(_, s, _)| s == surf)
            {
                out.push((key.clone(), surf.clone(), ent_cfg.live_session_boost));
                if out.len() >= 16 {
                    break;
                }
            }
        }
        // 2. Persistent SQLite personal entities (`user_store`): calibrate CJK boosts against
        //    static dictionary frequency so OOV names/jargon (`陈晓岚`, `落墨`, `瘦金体`) keep full
        //    protection while everyday common words (`升级`, `试试`, `同意`) never override
        //    `BI-12L` contextual disambiguation or enabled fuzzy Pinyin inside longer sentences.
        if raw_clean.len() >= 4 {
            for (py, surf, raw_boost) in
                self.user_store
                    .matching_personal_entities(&raw_clean, now_epoch_secs, 32)
            {
                if let Some(boost) = chime_lexicon::calibrate_cjk_dynamic_entity_boost(
                    &self.lexicon,
                    &surf,
                    raw_boost,
                ) && !out.iter().any(|(_, s, _)| s == &surf)
                {
                    out.push((py, surf, boost));
                }
            }
        }
        // 3. Recent cross-window committed entities (30-min TTL): same OOV/rare-term calibration
        //    for CJK phrases while keeping recent ASCII/tech terms (`Clade`, `Rustack`) intact.
        let overrides: HashMap<&str, &str> = HashMap::new();
        for ent in self.entity_bus.active_recent_entities() {
            if out.iter().any(|(_, s, _)| s == &ent) {
                continue;
            }
            if ent.is_ascii() {
                let compact: String = ent
                    .bytes()
                    .filter(u8::is_ascii_alphabetic)
                    .map(|b| char::from(b.to_ascii_lowercase()))
                    .collect();
                if compact.len() >= 3 && raw_clean.contains(&compact) {
                    out.push((compact, ent, ent_cfg.ascii_entity_boost));
                }
            } else if raw_clean.len() >= 4
                && let Some(boost) = chime_lexicon::calibrate_cjk_dynamic_entity_boost(
                    &self.lexicon,
                    &ent,
                    ent_cfg.cjk_entity_boost,
                )
                && let Some(py_spaced) = chime_lexicon::annotate_chinese_word(&ent, &overrides)
            {
                let compact: String = py_spaced.chars().filter(|c| !c.is_whitespace()).collect();
                if compact.len() >= 4 && raw_clean.contains(&compact) {
                    out.push((compact, ent, boost));
                }
            }
        }
        // 4. Curated Lexicon tech English & modern domain terminology bridge.
        if raw_clean.len() >= 4 {
            let is_dev_app = UserStore::is_developer_app(app_bundle_id);
            for item in self
                .lexicon
                .matching_route_a_domain_hints(&raw_clean, is_dev_app, 10)
            {
                if !out.iter().any(|(_, s, _)| s == &item.1) {
                    out.push(item);
                }
            }
        }
        out
    }

    fn compute_ghost_for_session(&self, idx: usize) -> Option<String> {
        let left = self.sessions[idx].context.left();
        if let Some(couplet_next) = self.lexicon.next_clause_completion(left) {
            return Some(couplet_next);
        }
        self.user_store.predict_next_phrase(left)
    }

    /// Fires a non-blocking, lowest-priority post-commit neural ghost suggestion job (`EAGLE-1L`
    /// and `SmartPunctHead`) on the Metal GPU worker whenever no deterministic couplet/bigram ghost
    /// is already queued.
    #[cfg(not(feature = "neural-mlx"))]
    #[allow(clippy::unused_self)]
    const fn maybe_dispatch_neural_ghost(&mut self, _idx: usize) {}

    /// Fires a non-blocking, lowest-priority post-commit neural ghost suggestion job (`EAGLE-1L`
    /// and `SmartPunctHead`) on the Metal GPU worker whenever no deterministic couplet/bigram ghost
    /// is already queued.
    #[cfg(feature = "neural-mlx")]
    fn maybe_dispatch_neural_ghost(&mut self, idx: usize) {
        let enable_eagle = self.config.neural_ghost_tab;
        let enable_smart_punct = self.config.smart_punct_ghost && self.config.chinese_punctuation;
        if !enable_eagle && !enable_smart_punct {
            return;
        }
        let Some(worker) = self.async_reranker.as_ref() else {
            return;
        };
        if !worker.has_neural_ghost() {
            return;
        }
        let sess = &mut self.sessions[idx];
        if sess.is_composing() || sess.ghost.suggestion.is_some() || sess.inline_english_mode {
            return;
        }
        sess.ghost.dismissed = false;
        let gen_id = sess.composing.generation.bump();
        let _ = worker.try_submit_ghost(chime_neural::GhostJob {
            session_id: sess.id.raw(),
            generation_id: gen_id.raw(),
            left_context: sess.context.left().to_string(),
            enable_eagle,
            enable_smart_punct,
        });
    }

    fn build_snapshot(&self, idx: usize, handled: bool, committed_text: String) -> EngineResponse {
        let sess = &self.sessions[idx];
        let page_size = self.effective_page_size(idx);
        let total = sess.composing.all_candidates.len();
        let total_pages = if total == 0 {
            0
        } else {
            total.div_ceil(page_size)
        };
        let sel = sess
            .composing
            .selected_global_idx
            .min(total.saturating_sub(1));
        let page_index = if total == 0 { 0 } else { sel / page_size };
        let page_start = page_index * page_size;
        let page_end = (page_start + page_size).min(total);
        let page_slice = if total == 0 {
            Vec::new()
        } else {
            sess.composing.all_candidates[page_start..page_end].to_vec()
        };
        let highlighted_index = sel.saturating_sub(page_start);

        let raw_str = sess.composing.keys.as_str();
        let segmented_raw = format_segmented_preedit(raw_str, self.config.scheme);
        let preedit_text = if sess.composing.partial_prefix.is_empty() {
            segmented_raw
        } else if segmented_raw.is_empty() {
            sess.composing.partial_prefix.clone()
        } else {
            format!("{} {}", sess.composing.partial_prefix, segmented_raw)
        };

        let first_syl = Self::first_syllable_hint(raw_str, self.config.scheme);
        let candidate_tones = Self::compute_candidate_tones(&page_slice, &first_syl);

        EngineResponse {
            handled,
            committed_text,
            preedit_text,
            candidates: page_slice,
            highlighted_index,
            page_index,
            total_pages,
            total_candidates: total,
            candidate_tones,
            inline_english_mode: sess.inline_english_mode,
            chinese_punctuation: self.config.chinese_punctuation,
            grid_expanded: sess.composing.grid_expanded,
            ghost_text: sess.ghost.text_or_empty(),
            candidate_layout: self.config.candidate_layout,
            candidate_font_size: self.config.candidate_font_size,
            show_status_toast: self.config.show_status_toast,
            replace_prev_chars: 0,
            toast_override: String::new(),
            generation_id: sess.composing.generation.raw(),
        }
    }

    fn touch_session(&mut self, session_id: u64) -> Option<usize> {
        let sid = SessionId(session_id);
        let pos = self.sessions.iter().position(|s| s.id == sid)?;
        if pos + 1 != self.sessions.len()
            && let Some(sess) = self.sessions.remove(pos)
        {
            self.sessions.push_back(sess);
            return Some(self.sessions.len() - 1);
        }
        Some(pos)
    }
}

pub(crate) fn is_cjk_hanzi(c: char) -> bool {
    ('\u{4E00}'..='\u{9FA5}').contains(&c)
}

/// Returns `true` when `lower_raw` ends with an incomplete `1..=5` letter Pinyin syllable prefix
/// (such as `"zho"`, `"zhon"`, `"jintia"`, `"zhongg"`, `"xua"`, `"qion"`, `"nia"`) immediately
/// following either the start of input or a canonically segmentable prefix.
#[cfg(any(feature = "neural-mlx", test))]
pub(crate) fn has_incomplete_syllable_tail(lower_raw: &str) -> bool {
    let n = lower_raw.len();
    if n == 0 || !lower_raw.bytes().all(|b| b.is_ascii_lowercase()) {
        return false;
    }
    let max_tail = n.min(5);
    for tail_len in 1..=max_tail {
        let split = n - tail_len;
        let tail = &lower_raw[split..];
        if !chime_phonetics::is_proper_syllable_prefix(tail) {
            continue;
        }
        if split == 0 || chime_phonetics::can_segment_exact(&lower_raw[..split]) {
            return true;
        }
    }
    false
}

pub(crate) fn is_terminal_app(app_bundle_id: &str) -> bool {
    let lower = app_bundle_id.to_ascii_lowercase();
    [
        "ghostty",
        "terminal",
        "iterm",
        "warp",
        "alacritty",
        "kitty",
        "wezterm",
        "hyper",
    ]
    .iter()
    .any(|pat| lower.contains(pat))
}

#[cfg(feature = "neural-mlx")]
enum RouteADispatch {
    Sync(Vec<Candidate>),
    PendingAsync,
    SkipMidSyllable,
    NotEligible,
}

pub(crate) fn apply_boundary_pangu_spacing(
    left_context: &str,
    committed: &str,
    enabled: bool,
) -> String {
    if !enabled || left_context.is_empty() || committed.is_empty() {
        return committed.to_string();
    }
    let Some(prev_ch) = left_context.chars().last() else {
        return committed.to_string();
    };
    let Some(first_ch) = committed.chars().next() else {
        return committed.to_string();
    };
    let needs_space = (is_cjk_hanzi(prev_ch) && first_ch.is_ascii_alphanumeric())
        || (prev_ch.is_ascii_alphanumeric() && is_cjk_hanzi(first_ch));
    if needs_space {
        let mut out = String::with_capacity(committed.len() + 1);
        out.push(' ');
        out.push_str(committed);
        out
    } else {
        committed.to_string()
    }
}

/// Removes every `MatchKind::Completion` (untyped future characters) from `cands` and returns the
/// highest-scoring completion (if any) for exclusive `Tab`-key triggering.
pub(crate) fn extract_tab_only_completion(cands: &mut Vec<Candidate>) -> Option<Candidate> {
    let mut best: Option<Candidate> = None;
    let mut i = 0;
    while i < cands.len() {
        if cands[i].kind == MatchKind::Completion {
            let comp = cands.remove(i);
            if best.as_ref().is_none_or(|b| comp.score > b.score) {
                best = Some(comp);
            }
        } else {
            i += 1;
        }
    }
    best
}

#[cfg(test)]
mod tests;
