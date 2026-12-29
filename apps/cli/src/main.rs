//! Chime CLI: dictionary compiler (`build-base`, `compile`, `inspect`), personal Colab `LoRA`
//! corpus synthesizer (`corpus-export`), `.imepack` manager, neural model bootstrapper, and 25-case
//! benchmark.

#![forbid(unsafe_code)]

mod bench_extra;
mod eval;
mod replay_gate;

use std::{
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
    time::Instant,
};

use anyhow::{Context, Result};
use chime_core::{
    PackBuildOptions, build_colab_training_jsonl, build_imepack_v2, discover_installed_packs,
    install_imepack_dir,
};
use chime_decoder::{Candidate, DecodeContext, LatticeDecoder, NeuralReranker};
use chime_lexicon::{
    CompiledDict, CompiledDictBuilder, Lexicon, build_comprehensive_lexicon,
    decode_dict_text_bytes, parse_bdict_bytes, parse_rime_dict_yaml, parse_scel_bytes,
    parse_tsv_dict,
};
use chime_neural::{AsyncRerankHandle, LoraMountSpec, LoraRouting, TinyModelBuilder};
use chime_phonetics::ShuangpinScheme;
use clap::{Parser, Subcommand, ValueEnum};

#[derive(Debug, Parser)]
#[command(
    name = "chime",
    version,
    about = "Chime macOS 15+ IME toolkit & evaluation CLI"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum SchemeArg {
    Full,
    Xiaohe,
    Ziranma,
    Microsoft,
}

impl From<SchemeArg> for ShuangpinScheme {
    fn from(val: SchemeArg) -> Self {
        match val {
            SchemeArg::Full => Self::Full,
            SchemeArg::Xiaohe => Self::Xiaohe,
            SchemeArg::Ziranma => Self::Ziranma,
            SchemeArg::Microsoft => Self::Microsoft,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum RoutingArg {
    Always,
    Developer,
    Classical,
}

impl From<RoutingArg> for LoraRouting {
    fn from(val: RoutingArg) -> Self {
        match val {
            RoutingArg::Always => Self::Always,
            RoutingArg::Developer => Self::Developer,
            RoutingArg::Classical => Self::Classical,
        }
    }
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Decode a raw keystroke sequence and print ranked candidates.
    Decode {
        /// Raw input keys (e.g. `woshiyongmacoshegithub`, `shaungpin`).
        input: String,
        /// Keyboard scheme.
        #[arg(short, long, value_enum, default_value_t = SchemeArg::Full)]
        scheme: SchemeArg,
        /// Optional left context before the cursor.
        #[arg(short, long, default_value = "")]
        context: String,
        /// Simulated host App bundle ID.
        #[arg(short, long, default_value = "md.obsidian")]
        app: String,
        /// Optional compiled `.imedict` path to mount.
        #[arg(long)]
        dict: Option<PathBuf>,
        /// Optional `.imepack` cartridge directories to mount (`.imedict` + `lora.safetensors`).
        #[arg(long)]
        pack: Vec<PathBuf>,
        /// Optional neural reranker directory (`dist/base_neural`) for Stage-2 Metal GPU scoring.
        #[arg(long)]
        neural: Option<PathBuf>,
        /// Optional local Tier-2 4-bit Qwen3-Base directory (`Qwen3-1.7B/4B-Base`) for
        /// confidence-gated Top-K reranking.
        #[arg(long)]
        tier2: Option<PathBuf>,
        /// Confidence margin threshold for escalating to Tier-2 (`score[0] - score[1] < margin`).
        #[arg(long, default_value_t = 2.2)]
        tier2_margin: f32,
        /// Tier-2 LM interpolation weight (`0.45` => `0.55 * Tier1 + 0.45 * Tier2`).
        #[arg(long, default_value_t = 0.45)]
        tier2_alpha: f32,
        /// Minimum top-candidate character count required to escalate to Tier-2 (`0` disables
        /// length gating).
        #[arg(long, default_value_t = 4)]
        tier2_min_chars: usize,
        /// Use Route A (first-principles Pinyin-constrained autoregressive neural beam search).
        #[arg(long, default_value_t = false)]
        route_a: bool,
        /// Use zero-MLX native Apple Metal 3.1 engine (`clade:RFC-66`, always enabled).
        #[arg(long, default_value_t = false)]
        native_metal: bool,
        /// Beam width for Route A neural beam search.
        #[arg(long, default_value_t = 8)]
        beam_width: usize,
    },
    /// Build the comprehensive permissive base `.imedict` binary lexicon.
    DictBuildBase {
        /// Output `.imedict` path (e.g. `dist/core.imedict`).
        #[arg(short, long)]
        output: PathBuf,
        /// Optional Jieba-format `word freq [tag]` corpus list (`MIT` license).
        #[arg(long)]
        jieba_dict: Option<PathBuf>,
        /// Optional newline-separated English wordlist (defaults to `/usr/share/dict/words` if
        /// present).
        #[arg(long)]
        english_words: Option<PathBuf>,
        /// Optional teacher-scored Bigram/Trigram TSV (`dist/ngrams.tsv`).
        #[arg(long)]
        ngrams: Option<PathBuf>,
        /// Optional multi-corpus distilled lexicon TSV (`surface\tpinyin\tlog_prob`).
        #[arg(long)]
        extra_tsv: Option<PathBuf>,
        /// Optional `Tab` continuations TSV (`trigger\tnext_clause`).
        #[arg(long)]
        continuations: Option<PathBuf>,
        /// Minimum frequency filter for multi-character Jieba words.
        #[arg(long, default_value_t = 25)]
        min_freq: u64,
    },
    /// Compile a third-party dictionary (`.scel`, `.bdict`, `.dict.yaml`, `.tsv`) into `.imedict`.
    DictCompile {
        /// Source dictionary path.
        input: PathBuf,
        /// Output `.imedict` binary path.
        #[arg(short, long)]
        output: PathBuf,
    },
    /// Inspect a `.imedict` or third-party dictionary file.
    DictInspect {
        /// Path to `.imedict`, `.scel`, `.bdict`, `.dict.yaml`, or `.tsv`.
        path: PathBuf,
    },
    /// Sanitize personal notes/commits & synthesize noisy reverse-G2P JSONL pairs for Colab `LoRA`
    /// training.
    CorpusExport {
        /// Input Markdown/text files to scrub and convert.
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
        /// Output JSONL path (`personal_corpus.jsonl`).
        #[arg(short, long)]
        output: PathBuf,
    },
    /// Package, install, or list `.imepack` v2 `Multi-LoRA` + `.imedict` cartridges.
    Pack {
        /// `build`, `install`, or `list`.
        action: String,
        /// `.imepack` directory or `.imepack.zip` path (optional for `list`).
        pack_dir: Option<PathBuf>,
        /// Cartridge ID slug (when `action == "build"`).
        #[arg(long, default_value = "personal-brain")]
        id: String,
        /// Human-readable display name (when `action == "build"`).
        #[arg(long, default_value = "Personal Brain")]
        name: String,
        /// Cartridge description (when `action == "build"`).
        #[arg(long, default_value = "")]
        description: String,
        /// Independent cartridge semantic version (defaults to the CLI package version).
        #[arg(long)]
        pack_version: Option<String>,
        /// Dynamic `LoRA` routing mode (`always`, `developer`, `classical`).
        #[arg(long, value_enum, default_value_t = RoutingArg::Always)]
        routing: RoutingArg,
        /// Base `LoRA` scaling factor (`alpha / rank`).
        #[arg(long, default_value_t = 1.0)]
        lora_scale: f32,
        /// Optional lexical TSV path (when `action == "build"`).
        #[arg(long)]
        tsv: Option<PathBuf>,
        /// Optional `Tab` continuations TSV path (when `action == "build"`).
        #[arg(long)]
        continuations: Option<PathBuf>,
        /// Optional N-gram boosts TSV path (when `action == "build"`).
        #[arg(long)]
        ngrams: Option<PathBuf>,
        /// Optional `lora.safetensors` low-rank adapter file (when `action == "build"`).
        #[arg(long)]
        lora: Option<PathBuf>,
        /// Optional legacy neural directory (when `action == "build"`).
        #[arg(long)]
        neural_dir: Option<PathBuf>,
        /// Mark cartridge as strictly private to local machine (never share/upload).
        #[arg(long)]
        private: bool,
        /// Target Application Support directory (when `action == "install"` or `"list"`).
        #[arg(long)]
        app_support: Option<PathBuf>,
    },
    /// Initialize a valid Qwen2.5-arch `.safetensors` neural reranker bundle in `out_dir`.
    ModelInitDemo {
        /// Output neural model directory.
        out_dir: PathBuf,
    },
    /// Run the comprehensive accuracy, classical poetry, polyphone, neural, `Multi-LoRA`, and
    /// latency benchmark suite.
    Eval {
        /// Optional compiled `core.imedict` to mount during evaluation.
        #[arg(long)]
        dict: Option<PathBuf>,
        /// Optional `.imepack` cartridge directories to mount during evaluation.
        #[arg(long)]
        pack: Vec<PathBuf>,
        /// Optional neural reranker directory (`dist/base_neural`) to evaluate real Qwen3 Metal
        /// SLM.
        #[arg(long)]
        neural: Option<PathBuf>,
    },
    /// Run a large-scale TSV benchmark (`category\tscheme\tapp\tleft_ctx\tkeys\texpected`) with a
    /// warm persistent lexicon + Native Metal 3.1 SLM and report `Acc@1`, `Hit@3`, `Hit@5`, `MRR`,
    /// and per-category error diagnostics.
    Bench {
        /// Input benchmark TSV file (optional when `--replay` is enabled).
        tsv: Option<PathBuf>,
        /// Optional compiled `core.imedict` to mount.
        #[arg(long)]
        dict: Option<PathBuf>,
        /// Optional `.imepack` cartridge directories to mount.
        #[arg(long)]
        pack: Vec<PathBuf>,
        /// Optional neural reranker directory (`dist/base_neural`).
        #[arg(long)]
        neural: Option<PathBuf>,
        /// Optional local Tier-2 4-bit Qwen3-Base directory (`Qwen3-1.7B/4B-Base`) for
        /// confidence-gated Top-K reranking.
        #[arg(long)]
        tier2: Option<PathBuf>,
        /// Confidence margin threshold for escalating to Tier-2 (`score[0] - score[1] < margin`).
        #[arg(long, default_value_t = 2.2)]
        tier2_margin: f32,
        /// Tier-2 LM interpolation weight (`0.45` => `0.55 * Tier1 + 0.45 * Tier2`).
        #[arg(long, default_value_t = 0.45)]
        tier2_alpha: f32,
        /// Minimum top-candidate character count required to escalate to Tier-2 (`0` disables
        /// length gating).
        #[arg(long, default_value_t = 4)]
        tier2_min_chars: usize,
        /// Disable the `{的, 地, 得}` grammatical guard on Tier-2 (for ablation).
        #[arg(long, default_value_t = false)]
        tier2_no_dedide_guard: bool,
        /// Optional path to write detailed failure rows TSV.
        #[arg(long)]
        failures_out: Option<PathBuf>,
        /// Optional path to write per-query Top-5 candidate JSONL (Route A diagnostics / reranker
        /// eval).
        #[arg(long)]
        dump_cands: Option<PathBuf>,
        /// Optional TSV of personal/session entities (`pinyin\tsurface[\tboost]`) injected into
        /// Route A.
        #[arg(long)]
        entities: Option<PathBuf>,
        /// Optional JSONL ledger path (`benchmarks/history.jsonl`) to append continuous tracking
        /// scores.
        #[arg(long)]
        record: Option<PathBuf>,
        /// Optional run tag recorded in `--record` JSONL (e.g. `v0.8.0-dev` or `v0.8.0-holdout`).
        #[arg(long, default_value = "manual")]
        tag: String,
        /// Use Route A (first-principles Pinyin-constrained autoregressive neural beam search).
        #[arg(long, default_value_t = false)]
        route_a: bool,
        /// Use zero-MLX native Apple Metal 3.1 engine (`clade:RFC-66`, always enabled).
        #[arg(long, default_value_t = false)]
        native_metal: bool,
        /// Beam width for Route A neural beam search.
        #[arg(long, default_value_t = 8)]
        beam_width: usize,
        /// Simulate keystroke-by-keystroke incremental typing (`RouteABeamCache` warm per key)
        /// and report realistic per-keystroke `p50/p95/p99` latency alongside final accuracy.
        #[arg(long, default_value_t = false)]
        incremental: bool,
        /// Optional external NDJSON stdio reranker command (e.g. `CoreML` ANE server for iOS
        /// mid-sentence beam guidance + final rerank evaluation).
        #[arg(long)]
        external_reranker: Option<String>,
        /// Optional TOML tuning config file (`RFC-64` M5.2) overriding beam/channel/merge/timing
        /// hyperparameters without recompiling.
        #[arg(long)]
        tuning: Option<PathBuf>,
        /// Optional path to write per-case attribution TSV (`Recall` / `Ranking` / `Post-Process`)
        /// (`RFC-64` M0.2).
        #[arg(long)]
        attribution: Option<PathBuf>,
        /// Chronological online personal replay over local `user_store.db` `typing_samples`
        /// (`RFC-64` M0.1). Detailed outputs stay strictly in local temp dirs.
        #[arg(long, default_value_t = false)]
        replay: bool,
        /// Path to local read-only `user_store.db` for `--replay` (defaults to
        /// `~/Library/Application Support/Chime/user_store.db`).
        #[arg(long)]
        replay_db: Option<PathBuf>,
        /// Number of most recent chronological samples evaluated in `--replay` after warming up on
        /// all earlier commits (`0` evaluates the entire timeline online).
        #[arg(long, default_value_t = 1000)]
        replay_eval_tail: usize,
        /// Engine-level timing simulation driving real `ChimeEngine::process_key` + Space commit
        /// under realistic keystroke intervals (`RFC-64` M0.5).
        #[arg(long, default_value_t = false)]
        engine_timing: bool,
        /// Simulated inter-keystroke interval in milliseconds for `--engine-timing`.
        #[arg(long, default_value_t = 85)]
        key_interval_ms: u64,
        /// Simulated delay (ms) between the last letter and Space commit for `--engine-timing`.
        #[arg(long, default_value_t = 120)]
        space_delay_ms: u64,
        /// Maximum number of cases evaluated in `--engine-timing` (0 = all).
        #[arg(long, default_value_t = 120)]
        max_cases: usize,
        /// In `--engine-timing`, continue polling after the first non-empty async result
        /// (simulates fixed Tier-2 Swift polling vs legacy stop-on-first-poll).
        #[arg(long, default_value_t = false)]
        swift_continue_poll: bool,
        /// Optional path (in local temp dir) to dump strictly numerical candidate features from
        /// the earlier training split of `--replay` for offline listwise fusion weight fitting
        /// (`RFC-64` M2.3).
        #[arg(long)]
        dump_train_features: Option<PathBuf>,
    },
    /// Runs local daily proper-noun consolidation on a `user_store.db` database and prints the top
    /// distilled personal entities (`clade:RFC-119`).
    ConsolidateEntities {
        /// Path to `user_store.db` (defaults to `~/Library/Application
        /// Support/Chime/user_store.db`).
        #[arg(long)]
        db: Option<PathBuf>,
        /// Number of top distilled entities to print.
        #[arg(long, default_value_t = 40)]
        top: usize,
        /// Force re-consolidation even if already run within the past 24 hours.
        #[arg(long, default_value_t = false)]
        force: bool,
    },
    /// Runs the `RFC-121` Nightly Personalization Flywheel (implicit edit mining, personal
    /// confusion graph, keyboard reranker head, BI-12L Micro-LoRA, and 60-case canary dual-gate).
    Evolve {
        /// Path to `user_store.db` (defaults to `~/Library/Application
        /// Support/Chime/user_store.db`).
        #[arg(long)]
        db: Option<PathBuf>,
        /// Force running even if already executed within the past 24 hours.
        #[arg(long, default_value_t = false)]
        force: bool,
        /// Run shadow gates and report without mutating active state.
        #[arg(long, default_value_t = false)]
        dry_run: bool,
        /// Skip `BI-12L` Metal Micro-LoRA training (run Stage 0 + Confusion Graph + Reranker
        /// only).
        #[arg(long, default_value_t = false)]
        skip_lora: bool,
    },
    /// Inspects recent `RFC-121` daily evolution reports and active personal confusion mappings.
    EvolutionStatus {
        /// Path to `user_store.db`.
        #[arg(long)]
        db: Option<PathBuf>,
        /// Maximum number of recent reports to display.
        #[arg(long, default_value_t = 5)]
        reports: usize,
    },
    /// Manages personal acoustic/spelling confusion mappings (`slip -> canonical`,
    /// `clade:RFC-121`).
    Confusion {
        /// Action: `list`, `add`, `enable`, `disable`, `delete`.
        action: String,
        /// Spoken/input slip string (required for `add`/`enable`/`disable`/`delete`).
        slip: Option<String>,
        /// Verified canonical target string (required for `add`).
        canonical: Option<String>,
        /// Confirmation count for `add` (`1` = soft RAG bias, `>= 2` = direct OOV/phrase repair).
        #[arg(long, default_value_t = 2)]
        confirm: u32,
        /// Path to `user_store.db`.
        #[arg(long)]
        db: Option<PathBuf>,
    },
    /// Rolls back the previous nightly personalization snapshot (`personal_confusion_map`,
    /// `personal_reranker_state`, and `personal-daily.imepack`).
    EvolutionRollback {
        /// Path to `user_store.db`.
        #[arg(long)]
        db: Option<PathBuf>,
    },
    /// Resets all `RFC-121` personal evolution artifacts back to clean defaults.
    EvolutionReset {
        /// Path to `user_store.db`.
        #[arg(long)]
        db: Option<PathBuf>,
    },
    /// Runs the 4-dimensional real-history voice regression gate (`clade:PM-33` P0 #1).
    ReplayGate {
        /// Curated 100-case real-history voice regression JSON suite.
        #[arg(long, default_value = "benchmarks/voice_replay_gate_100.json")]
        suite: PathBuf,
        /// Optional compiled `.imedict` for English dictionary protection.
        #[arg(long)]
        en_dict: Option<PathBuf>,
        /// Optional `tech-developer.imepack` directory for domain OOV & anti-hijack probes.
        #[arg(long)]
        tech_pack: Option<PathBuf>,
        /// Optional `user_store.db` path for read-only Dimension-4 miner Precision & live log
        /// stats.
        #[arg(long)]
        db: Option<PathBuf>,
        /// Optional directory of real `.wav` debug recordings for Dimension-3 warm latency
        /// redlines.
        #[arg(long)]
        wav_dir: Option<PathBuf>,
        /// Optional local voice ASR model directory used together with `--wav-dir`.
        #[arg(long)]
        voice_model: Option<PathBuf>,
        /// Maximum number of `.wav` files to benchmark when `--wav-dir` is set.
        #[arg(long, default_value_t = 12)]
        max_wavs: usize,
        /// Optional output path for the structured JSON gate report.
        #[arg(long)]
        report_out: Option<PathBuf>,
        /// Optional previous JSON gate report; any PASS->FAIL case fails the gate.
        #[arg(long)]
        baseline: Option<PathBuf>,
        /// Warm overall WAV latency P50 redline in milliseconds.
        #[arg(long, default_value_t = 200)]
        max_p50_ms: u64,
        /// Warm long-utterance (`>= 8s`) WAV latency P95 redline in milliseconds.
        #[arg(long, default_value_t = 500)]
        max_long_p95_ms: u64,
        /// Minimum offline implicit-edit miner precision percentage.
        #[arg(long, default_value_t = 98.0)]
        min_miner_precision_pct: f64,
        /// Minimum 100-case pass rate percentage.
        #[arg(long, default_value_t = 100.0)]
        min_pass_rate_pct: f64,
    },
}

#[derive(Debug)]
pub(crate) struct SyncNeuralAdapter {
    inner: AsyncRerankHandle,
}

impl NeuralReranker for SyncNeuralAdapter {
    fn score_batch(
        &self,
        left_context: &str,
        app_bundle_id: &str,
        candidates: &[Candidate],
    ) -> Vec<f32> {
        let texts: Vec<String> = candidates.iter().map(|c| c.text.clone()).collect();
        self.inner
            .score_sync_with_app(left_context, app_bundle_id, &texts)
    }

    fn score_open_prefix_batch(
        &self,
        left_context: &str,
        app_bundle_id: &str,
        candidates: &[Candidate],
    ) -> Vec<f32> {
        let texts: Vec<String> = candidates.iter().map(|c| c.text.clone()).collect();
        self.inner
            .score_sync_mode_with_timeout(left_context, app_bundle_id, &texts, true, None)
    }

    fn score_contextual_open_batch(
        &self,
        left_context: &str,
        app_bundle_id: &str,
        candidates: &[Candidate],
    ) -> Vec<f32> {
        let texts: Vec<String> = candidates.iter().map(|c| c.text.clone()).collect();
        self.inner.score_sync_scoring_mode(
            left_context,
            app_bundle_id,
            &texts,
            chime_neural::ScoringMode::OpenContextual,
            None,
        )
    }
}

#[allow(clippy::too_many_lines)]
fn main() -> Result<()> {
    let cli = Cli::parse();
    let mut stdout = io::stdout().lock();

    match cli.command {
        Commands::Decode {
            input,
            scheme,
            context,
            app,
            dict,
            pack,
            neural,
            tier2,
            tier2_margin,
            tier2_alpha,
            tier2_min_chars,
            route_a,
            native_metal: _native_metal,
            beam_width,
        } => {
            let mut lex = if dict.is_some() {
                Lexicon::with_core_grammar()
            } else {
                Lexicon::with_builtin_seed()
            };
            if let Some(d_path) = dict {
                lex.mount_compiled_mmap(&d_path)?;
            }
            let lora_specs = mount_cli_packs(&pack, &mut lex)?;
            if route_a {
                let np = neural
                    .as_deref()
                    .context("--route-a requires --neural <model_dir>")?;
                let mut slm =
                    chime_neural::SafetensorsReranker::load_dir_with_loras(np, &lora_specs)?;
                if let Some(t2_dir) = tier2.as_deref() {
                    slm.attach_tier2(
                        t2_dir,
                        chime_neural::Tier2Config {
                            margin_threshold: tier2_margin,
                            alpha: tier2_alpha,
                            min_candidate_chars: tier2_min_chars,
                            ..chime_neural::Tier2Config::default()
                        },
                    )?;
                }
                let sch: ShuangpinScheme = scheme.into();
                let is_single_syl_ctx = !context.trim().is_empty()
                    && sch == ShuangpinScheme::Full
                    && !input.contains('\'')
                    && chime_phonetics::is_valid_syllable(&input.to_ascii_lowercase());
                let mode = if is_single_syl_ctx {
                    chime_neural::ScoringMode::OpenContextual
                } else {
                    chime_neural::ScoringMode::ClosedSentence
                };
                let t0 = Instant::now();
                let cands = slm.decode_constrained(
                    &context,
                    &app,
                    &input,
                    sch,
                    chime_phonetics::FuzzyConfig::default(),
                    true,
                    mode,
                    beam_width,
                );
                let elapsed_us = t0.elapsed().as_micros();
                writeln!(
                    stdout,
                    "Input: {input}  [Route-A beam={beam_width}] (decoded in {elapsed_us} us)"
                )?;
                for (idx, cand) in cands.iter().take(9).enumerate() {
                    writeln!(
                        stdout,
                        "  {}. {}  [score={:.2}, lm={:.2}, chan={:.2}, exact={}]",
                        idx + 1,
                        cand.text,
                        cand.score,
                        cand.lm_log_prob,
                        cand.channel_cost,
                        cand.is_exact,
                    )?;
                }
            } else {
                let mut decoder = LatticeDecoder::new();
                if let Some(np) = neural
                    && np.join("model.safetensors").exists()
                {
                    let slm = AsyncRerankHandle::spawn_from_dir_with_loras(&np, lora_specs)?;
                    decoder = decoder.with_reranker(Box::new(SyncNeuralAdapter { inner: slm }));
                }
                let user_store = chime_lexicon::UserStore::new();
                let ctx = DecodeContext {
                    left_context: &context,
                    app_bundle_id: &app,
                    scheme: scheme.into(),
                    fuzzy: chime_phonetics::FuzzyConfig::default(),
                    pangu_spacing: true,
                    uppercase_triggers_english: true,
                    english_auto_correct: true,
                    now_epoch_secs: 1_000,
                    touch_hints: &[],
                    single_initial: false,
                };
                let t0 = Instant::now();
                let cands = decoder.decode(&input, &lex, &user_store, &ctx);
                let elapsed_us = t0.elapsed().as_micros();

                writeln!(stdout, "Input: {input}  (decoded in {elapsed_us} us)")?;
                for (idx, cand) in cands.iter().take(9).enumerate() {
                    writeln!(
                        stdout,
                        "  {}. {}  [score={:.2}, kind={:?}, bytes={}]",
                        idx + 1,
                        cand.text,
                        cand.score,
                        cand.kind,
                        cand.consumed_bytes
                    )?;
                }
            }
        }
        Commands::DictBuildBase {
            output,
            jieba_dict,
            english_words,
            ngrams,
            extra_tsv,
            continuations,
            min_freq,
        } => {
            let jieba_text = if let Some(p) = jieba_dict {
                fs::read_to_string(&p).with_context(|| format!("failed to read {}", p.display()))?
            } else {
                String::new()
            };
            let eng_ref = english_words.as_deref();

            let t0 = Instant::now();
            let mut lex = build_comprehensive_lexicon(&jieba_text, eng_ref, min_freq);
            if let Some(ext_path) = extra_tsv
                && ext_path.exists()
            {
                let ext_text = fs::read_to_string(&ext_path)?;
                for raw_line in ext_text.lines() {
                    let cols: Vec<&str> = raw_line.split('\t').collect();
                    match cols.as_slice() {
                        ["EN", surface, lp_s, tech_s] => {
                            if let Ok(lp) = lp_s.parse::<f32>() {
                                lex.upsert_calibrated_english(surface, lp, *tech_s == "1");
                            }
                        }
                        [w, py, lp_s, ..] => {
                            if let Ok(lp) = lp_s.parse::<f32>() {
                                let _ = lex.insert_pinyin_word(*w, py, lp, false);
                            }
                        }
                        _ => {}
                    }
                }
            }
            if let Some(cont_path) = continuations
                && cont_path.exists()
            {
                let cont_text = fs::read_to_string(&cont_path)?;
                let _ = lex.load_continuations_tsv(&cont_text);
            }
            if let Some(ng_path) = ngrams
                && ng_path.exists()
            {
                let ng_text = fs::read_to_string(&ng_path)?;
                let _ = lex.load_ngram_tsv(&ng_text);
            }
            if let Some(parent) = output.parent() {
                fs::create_dir_all(parent)?;
            }
            let builder = CompiledDictBuilder::from_lexicon(&lex);
            builder.write_to_file(&output)?;
            let mapped = CompiledDict::open_mmap(&output)?;
            writeln!(
                stdout,
                "Built {} in {} ms: pinyin_groups={}, word_records={}, english_terms={}, \
                 ngrams={}, continuations={}, size={} KB",
                output.display(),
                t0.elapsed().as_millis(),
                mapped.pinyin_group_count(),
                mapped.word_record_count(),
                mapped.english_count(),
                mapped.ngram_count(),
                mapped.continuation_count(),
                fs::metadata(&output)?.len() / 1024
            )?;
        }
        Commands::DictCompile { input, output } => {
            let lex = load_third_party_to_lexicon(&input)?;
            if let Some(parent) = output.parent() {
                fs::create_dir_all(parent)?;
            }
            CompiledDictBuilder::from_lexicon(&lex).write_to_file(&output)?;
            let mapped = CompiledDict::open_mmap(&output)?;
            writeln!(
                stdout,
                "Compiled {} -> {}: pinyin_groups={}, word_records={}",
                input.display(),
                output.display(),
                mapped.pinyin_group_count(),
                mapped.word_record_count()
            )?;
        }
        Commands::DictInspect { path } => {
            if path.extension().and_then(|s| s.to_str()) == Some("imedict") {
                let mapped = CompiledDict::open_mmap(&path)?;
                writeln!(
                    stdout,
                    "Compiled .imedict {}: pinyin_groups={}, word_records={}, english_terms={}, \
                     ngrams={}, continuations={}",
                    path.display(),
                    mapped.pinyin_group_count(),
                    mapped.word_record_count(),
                    mapped.english_count(),
                    mapped.ngram_count(),
                    mapped.continuation_count()
                )?;
            } else {
                let lex = load_third_party_to_lexicon(&path)?;
                writeln!(
                    stdout,
                    "Parsed {}: distinct_pinyin_keys={}, total_words={}",
                    path.display(),
                    lex.pinyin_key_count(),
                    lex.total_word_entries()
                )?;
            }
        }
        Commands::CorpusExport { inputs, output } => {
            let mut combined = String::new();
            for p in &inputs {
                let content = fs::read_to_string(p)
                    .with_context(|| format!("failed to read {}", p.display()))?;
                combined.push_str(&content);
                combined.push('\n');
            }
            let (jsonl, report, pair_count) = build_colab_training_jsonl(&combined, &[]);
            if let Some(parent) = output.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(&output, jsonl)?;
            writeln!(
                stdout,
                "Exported {} noisy reverse-G2P training pairs to {} (inspected_lines={}, \
                 redacted_secrets={})",
                pair_count,
                output.display(),
                report.total_lines,
                report.redacted_items
            )?;
        }
        Commands::Pack {
            action,
            pack_dir,
            id,
            name,
            description,
            pack_version,
            routing,
            lora_scale,
            tsv,
            continuations,
            ngrams,
            lora,
            neural_dir,
            private,
            app_support,
        } => {
            if action == "list" {
                let target = app_support.unwrap_or_else(default_app_support_dir);
                let packs = discover_installed_packs(&target);
                writeln!(
                    stdout,
                    "Installed .imepack cartridges in {} ({}):",
                    target.display(),
                    packs.len()
                )?;
                for p in packs {
                    writeln!(
                        stdout,
                        "  - {} ({}) [routing={:?}, dict={}, lora={}, private={}]",
                        p.manifest.effective_id(),
                        p.manifest.name,
                        p.manifest.routing,
                        p.dict_path.is_some(),
                        p.lora_path.is_some(),
                        p.manifest.private_pack
                    )?;
                }
            } else if action == "build" {
                let out_dir =
                    pack_dir.context("pack_dir argument is required for `chime pack build`")?;
                let effective_version =
                    pack_version.as_deref().unwrap_or(env!("CARGO_PKG_VERSION"));
                let manifest = build_imepack_v2(
                    &PackBuildOptions {
                        id: &id,
                        name: &name,
                        description: &description,
                        version: effective_version,
                        routing: routing.into(),
                        lora_scale,
                        lexicon_tsv: tsv.as_deref(),
                        continuations_tsv: continuations.as_deref(),
                        ngrams_tsv: ngrams.as_deref(),
                        lora_safetensors: lora.as_deref(),
                        neural_dir: neural_dir.as_deref(),
                        private_pack: private,
                    },
                    &out_dir,
                )?;
                writeln!(
                    stdout,
                    "Built .imepack v2 at {}: {manifest:?}",
                    out_dir.display()
                )?;
            } else {
                let src_path =
                    pack_dir.context("pack_dir argument is required for `chime pack install`")?;
                let target = app_support.unwrap_or_else(default_app_support_dir);
                let manifest = install_imepack_dir(&src_path, &target)?;
                writeln!(
                    stdout,
                    "Installed .imepack into {}: {manifest:?}",
                    target.display()
                )?;
            }
        }
        Commands::ModelInitDemo { out_dir } => {
            TinyModelBuilder::write_demo_bundle(
                &out_dir,
                &[("端侧", "量化"), ("提交", "PR"), ("使用", "macOS")],
            )?;
            writeln!(
                stdout,
                "Initialized Qwen2.5-arch Safetensors reranker bundle at {}",
                out_dir.display()
            )?;
        }
        Commands::Eval { dict, pack, neural } => {
            eval::run_golden_eval(&mut stdout, dict.as_deref(), &pack, neural.as_deref())?;
        }
        Commands::ConsolidateEntities { db, top, force } => {
            let db_path = db.unwrap_or_else(|| {
                let home = std::env::var("HOME").unwrap_or_default();
                PathBuf::from(home).join("Library/Application Support/Chime/user_store.db")
            });
            let t0 = Instant::now();
            let mut store = chime_lexicon::UserStore::open_sqlite(&db_path)
                .with_context(|| format!("failed to open {}", db_path.display()))?;
            let mut lex = Lexicon::new();
            let core_dict_candidates = [
                PathBuf::from("dist/Chime.app/Contents/Resources/core.imedict"),
                PathBuf::from(std::env::var("HOME").unwrap_or_default())
                    .join("Library/Input Methods/Chime.app/Contents/Resources/core.imedict"),
            ];
            let mut has_lex = false;
            for cand in &core_dict_candidates {
                if cand.is_file()
                    && let Ok(d) = CompiledDict::open_mmap(cand)
                {
                    lex.mount_compiled_dict(d);
                    has_lex = true;
                    break;
                }
            }
            let now_secs = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_secs());
            let rep =
                store.consolidate_entities_with_lexicon(has_lex.then_some(&lex), now_secs, force);
            writeln!(
                stdout,
                "Consolidated {} in {:.1} ms (ran={}, active={}, suppressed={}, filtered_noise={})",
                db_path.display(),
                t0.elapsed().as_secs_f64() * 1000.0,
                rep.ran,
                rep.active_entities,
                rep.suppressed_entities,
                rep.filtered_noise
            )?;
            for (idx, ent) in store.consolidated_entities().iter().take(top).enumerate() {
                writeln!(
                    stdout,
                    "  {:>3}. {:<20} kind={:<5} conf={:>5.2} ev={:<4} sess={:<3} src=0x{:02x}",
                    idx + 1,
                    ent.canonical,
                    ent.entity_kind,
                    ent.confidence,
                    ent.evidence_count,
                    ent.session_count,
                    ent.source_mask
                )?;
            }
        }
        Commands::Evolve {
            db,
            force,
            dry_run,
            skip_lora,
        } => {
            let app_support = PathBuf::from(std::env::var("HOME").unwrap_or_default())
                .join("Library/Application Support/Chime");
            let db_path = db.unwrap_or_else(|| app_support.join("user_store.db"));
            let t0 = Instant::now();
            let mut store = chime_lexicon::UserStore::open_sqlite(&db_path)
                .with_context(|| format!("failed to open {}", db_path.display()))?;
            let mut lex = Lexicon::new();
            for cand in [
                PathBuf::from("dist/Chime.app/Contents/Resources/core.imedict"),
                PathBuf::from(std::env::var("HOME").unwrap_or_default())
                    .join("Library/Input Methods/Chime.app/Contents/Resources/core.imedict"),
            ] {
                if cand.is_file()
                    && let Ok(d) = CompiledDict::open_mmap(&cand)
                {
                    lex.mount_compiled_dict(d);
                    break;
                }
            }
            let opts = chime_core::evolution::NightlyEvolutionOptions {
                force,
                dry_run,
                enable_lora: !skip_lora,
                enable_resident_llm_review: true,
                now_secs: 0,
            };
            let rep = chime_core::evolution::run_nightly_evolution(
                &mut store,
                &lex,
                Some(&app_support),
                &opts,
                None,
            );
            writeln!(
                stdout,
                "Nightly Evolution [{}] finished in {:.1} ms (promoted={}, canary={}, \
                 gain={:+.1}%)",
                rep.day_key,
                t0.elapsed().as_secs_f64() * 1000.0,
                rep.promoted,
                rep.canary_score,
                rep.personal_gain * 100.0
            )?;
            if let Some(reason) = &rep.rejection_reason {
                writeln!(stdout, "  REJECTED: {reason}")?;
            }
            for h in &rep.highlights {
                writeln!(stdout, "  - {h}")?;
            }
        }
        Commands::EvolutionStatus { db, reports } => {
            let db_path = db.unwrap_or_else(|| {
                PathBuf::from(std::env::var("HOME").unwrap_or_default())
                    .join("Library/Application Support/Chime/user_store.db")
            });
            let store = chime_lexicon::UserStore::open_sqlite(&db_path)
                .with_context(|| format!("failed to open {}", db_path.display()))?;
            writeln!(
                stdout,
                "Personal Confusion Graph: {} entries (active={}), Reranker train_pairs={}",
                store.personal_confusions().len(),
                store.active_personal_confusions().len(),
                store.personal_reranker().train_pairs
            )?;
            for c in store.personal_confusions().iter().take(20) {
                writeln!(
                    stdout,
                    "  [{}] {:<16} => {:<16} confirm={} conf={:.2} src={}",
                    if c.enabled { "ON " } else { "OFF" },
                    c.slip_raw,
                    c.canonical,
                    c.confirm_count,
                    c.confidence,
                    c.source
                )?;
            }
            writeln!(stdout, "\nRecent Evolution Reports:")?;
            for rep in store.recent_evolution_reports(reports) {
                writeln!(
                    stdout,
                    "  {} promoted={} canary={} mined={} conf(+{}/~{}) rr={} lora={}({})",
                    rep.day_key,
                    rep.promoted,
                    rep.canary_score,
                    rep.mined_edits,
                    rep.confusion_added,
                    rep.confusion_confirmed,
                    rep.reranker_trained,
                    rep.lora_trained,
                    rep.lora_steps
                )?;
                for h in &rep.highlights {
                    writeln!(stdout, "      * {h}")?;
                }
            }
        }
        Commands::Confusion {
            action,
            slip,
            canonical,
            confirm,
            db,
        } => {
            let db_path = db.unwrap_or_else(|| {
                PathBuf::from(std::env::var("HOME").unwrap_or_default())
                    .join("Library/Application Support/Chime/user_store.db")
            });
            let mut store = chime_lexicon::UserStore::open_sqlite(&db_path)
                .with_context(|| format!("failed to open {}", db_path.display()))?;
            let now_secs = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_secs());
            match action.as_str() {
                "list" => {
                    for c in store.personal_confusions() {
                        writeln!(
                            stdout,
                            "[{}] {:<16} => {:<16} confirm={} conf={:.2} src={}",
                            if c.enabled { "ON " } else { "OFF" },
                            c.slip_raw,
                            c.canonical,
                            c.confirm_count,
                            c.confidence,
                            c.source
                        )?;
                    }
                }
                "add" => {
                    let s = slip.context("missing <slip>")?;
                    let t = canonical.context("missing <canonical>")?;
                    let is_new = store
                        .upsert_personal_confusion(&s, &t, "manual", "manual", now_secs, confirm);
                    writeln!(
                        stdout,
                        "{} confusion mapping: {s} => {t} (confirm+={confirm})",
                        if is_new { "Added" } else { "Updated" }
                    )?;
                }
                "enable" => {
                    let s = slip.context("missing <slip>")?;
                    let ok = store.set_personal_confusion_enabled(&s, true);
                    writeln!(stdout, "enable `{s}` => {ok}")?;
                }
                "disable" => {
                    let s = slip.context("missing <slip>")?;
                    let ok = store.set_personal_confusion_enabled(&s, false);
                    writeln!(stdout, "disable `{s}` => {ok}")?;
                }
                "delete" => {
                    let s = slip.context("missing <slip>")?;
                    let ok = store.delete_personal_confusion(&s);
                    writeln!(stdout, "delete `{s}` => {ok}")?;
                }
                other => anyhow::bail!(
                    "unknown confusion action `{other}` (expected list|add|enable|disable|delete)"
                ),
            }
        }
        Commands::EvolutionRollback { db } => {
            let app_support = PathBuf::from(std::env::var("HOME").unwrap_or_default())
                .join("Library/Application Support/Chime");
            let db_path = db.unwrap_or_else(|| app_support.join("user_store.db"));
            let mut store = chime_lexicon::UserStore::open_sqlite(&db_path)
                .with_context(|| format!("failed to open {}", db_path.display()))?;
            let db_ok = store.rollback_personalization_snapshot();
            let pack_ok = chime_core::evolution::rollback_personal_daily_pack(Some(&app_support));
            writeln!(stdout, "Rollback complete (db={db_ok}, pack={pack_ok})")?;
        }
        Commands::EvolutionReset { db } => {
            let app_support = PathBuf::from(std::env::var("HOME").unwrap_or_default())
                .join("Library/Application Support/Chime");
            let db_path = db.unwrap_or_else(|| app_support.join("user_store.db"));
            let mut store = chime_lexicon::UserStore::open_sqlite(&db_path)
                .with_context(|| format!("failed to open {}", db_path.display()))?;
            store.reset_personalization();
            chime_core::evolution::remove_personal_daily_pack(Some(&app_support));
            writeln!(stdout, "Reset all RFC-121 personalization state.")?;
        }
        Commands::ReplayGate {
            suite,
            en_dict,
            tech_pack,
            db,
            wav_dir,
            voice_model,
            max_wavs,
            report_out,
            baseline,
            max_p50_ms,
            max_long_p95_ms,
            min_miner_precision_pct,
            min_pass_rate_pct,
        } => {
            replay_gate::run_replay_gate(&replay_gate::ReplayGateOptions {
                suite_path: suite,
                en_dict_path: en_dict,
                tech_pack_path: tech_pack,
                db_path: db,
                wav_dir,
                voice_model_dir: voice_model,
                max_wavs,
                report_out,
                baseline_path: baseline,
                max_p50_ms,
                max_long_p95_ms,
                min_miner_precision_pct,
                min_pass_rate_pct,
            })?;
        }
        Commands::Bench {
            tsv,
            dict,
            pack,
            neural,
            tier2,
            tier2_margin,
            tier2_alpha,
            tier2_min_chars,
            tier2_no_dedide_guard,
            failures_out,
            dump_cands,
            entities,
            record,
            tag,
            route_a,
            native_metal: _native_metal,
            beam_width,
            incremental,
            external_reranker,
            tuning,
            attribution,
            replay,
            replay_db,
            replay_eval_tail,
            engine_timing,
            key_interval_ms,
            space_delay_ms,
            max_cases,
            swift_continue_poll,
            dump_train_features,
        } => {
            let tuning_cfg = if let Some(tp) = tuning.as_deref() {
                chime_core::TuningConfig::load_from_path(tp)?
            } else {
                chime_core::TuningConfig::load_from_env()
            };
            let tier2_opt = tier2.as_deref().map(|dir| {
                (
                    dir,
                    chime_neural::Tier2Config {
                        margin_threshold: tier2_margin,
                        alpha: tier2_alpha,
                        guard_de_di_de: !tier2_no_dedide_guard,
                        min_candidate_chars: tier2_min_chars,
                        ..chime_neural::Tier2Config::default()
                    },
                )
            });
            if engine_timing {
                let mut base_lex = if let Some(dp) = dict.as_deref() {
                    let mut lex = Lexicon::with_core_grammar();
                    lex.mount_compiled_mmap(dp)?;
                    lex
                } else {
                    build_comprehensive_lexicon("", None, 25)
                };
                let lora_specs = mount_cli_packs(&pack, &mut base_lex)?;
                let mut cases: Vec<bench_extra::TimingCase> = Vec::new();
                if replay {
                    let db_path = replay_db
                        .unwrap_or_else(|| default_app_support_dir().join("user_store.db"));
                    let samples = bench_extra::load_sanitized_replay_samples(&db_path)?;
                    let start = if replay_eval_tail == 0 || replay_eval_tail >= samples.len() {
                        0
                    } else {
                        samples.len() - replay_eval_tail
                    };
                    for (s, _) in &samples[start..] {
                        cases.push(bench_extra::TimingCase {
                            app_bundle_id: s.app_bundle_id.clone(),
                            left_context: s.left_context.clone(),
                            keys: s.raw_keys.clone(),
                            expected_alts: vec![s.committed_surface.clone()],
                        });
                    }
                } else {
                    let tsv_path = tsv
                        .as_deref()
                        .context("benchmark TSV path is required unless `--replay` is specified")?;
                    let raw_tsv = fs::read_to_string(tsv_path)?;
                    for raw_line in raw_tsv.lines() {
                        let line = raw_line.trim_end_matches('\r');
                        if line.is_empty()
                            || line.starts_with('#')
                            || line.starts_with("category\t")
                        {
                            continue;
                        }
                        let cols: Vec<&str> = line.split('\t').collect();
                        if cols.len() >= 6 && cols[1].trim() == "full" {
                            cases.push(bench_extra::TimingCase {
                                app_bundle_id: cols[2].trim().to_string(),
                                left_context: cols[3].trim().to_string(),
                                keys: cols[4].trim().to_string(),
                                expected_alts: cols[5]
                                    .split('|')
                                    .map(|s| s.trim().to_string())
                                    .collect(),
                            });
                        }
                    }
                }
                if max_cases > 0 && cases.len() > max_cases {
                    cases.truncate(max_cases);
                }
                bench_extra::run_engine_timing_bench(
                    &mut stdout,
                    &cases,
                    base_lex,
                    lora_specs,
                    neural.as_deref(),
                    tier2_opt,
                    &tuning_cfg,
                    key_interval_ms,
                    space_delay_ms,
                    !swift_continue_poll,
                )?;
            } else if replay {
                let db_path =
                    replay_db.unwrap_or_else(|| default_app_support_dir().join("user_store.db"));
                let mut base_lex = if let Some(dp) = dict.as_deref() {
                    let mut lex = Lexicon::with_core_grammar();
                    lex.mount_compiled_mmap(dp)?;
                    lex
                } else {
                    build_comprehensive_lexicon("", None, 25)
                };
                let lora_specs = mount_cli_packs(&pack, &mut base_lex)?;
                bench_extra::run_personal_replay(
                    &mut stdout,
                    &db_path,
                    replay_eval_tail,
                    &base_lex,
                    &lora_specs,
                    neural.as_deref(),
                    tier2_opt,
                    route_a,
                    beam_width,
                    &tuning_cfg,
                    attribution.as_deref(),
                    dump_train_features.as_deref(),
                    record.as_deref(),
                    &tag,
                )?;
            } else {
                let tsv_path = tsv
                    .as_deref()
                    .context("benchmark TSV path is required unless `--replay` is specified")?;
                eval::run_large_bench(
                    &mut stdout,
                    tsv_path,
                    dict.as_deref(),
                    &pack,
                    neural.as_deref(),
                    tier2_opt,
                    failures_out.as_deref(),
                    dump_cands.as_deref(),
                    attribution.as_deref(),
                    entities.as_deref(),
                    record.as_deref(),
                    &tag,
                    route_a,
                    beam_width,
                    incremental,
                    external_reranker.as_deref(),
                    &tuning_cfg,
                )?;
            }
        }
    }
    Ok(())
}

fn load_third_party_to_lexicon(path: &Path) -> Result<Lexicon> {
    let mut lex = Lexicon::new();
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "scel" {
        parse_scel_bytes(&fs::read(path)?, &mut lex)?;
    } else if ext == "bdict" {
        parse_bdict_bytes(&fs::read(path)?, &mut lex)?;
    } else {
        let bytes = fs::read(path)?;
        let text = decode_dict_text_bytes(&bytes);
        if path.to_string_lossy().ends_with(".dict.yaml") {
            let _ = parse_rime_dict_yaml(&text, &mut lex);
        } else {
            let _ = parse_tsv_dict(&text, &mut lex);
        }
    }
    Ok(lex)
}

fn default_app_support_dir() -> PathBuf {
    std::env::var_os("HOME").map_or_else(
        || PathBuf::from("/tmp/Chime"),
        |h| PathBuf::from(h).join("Library/Application Support/Chime"),
    )
}

pub(crate) fn mount_cli_packs(
    pack_dirs: &[PathBuf],
    lex: &mut Lexicon,
) -> Result<Vec<LoraMountSpec>> {
    let mut specs = Vec::new();
    for p in pack_dirs {
        let manifest_path = p.join("manifest.json");
        let manifest = if manifest_path.exists() {
            chime_core::ImePackManifest::load_file(&manifest_path)?
        } else {
            continue;
        };
        for d_name in ["pack.imedict", "personal.imedict"] {
            let dp = p.join(d_name);
            if dp.exists() {
                lex.mount_compiled_mmap(&dp)?;
                break;
            }
        }
        let lp = p.join("lora.safetensors");
        if lp.exists() {
            specs.push(LoraMountSpec {
                id: manifest.effective_id(),
                path: lp,
                scale: manifest.lora_scale,
                routing: manifest.routing,
            });
        }
    }
    Ok(specs)
}
