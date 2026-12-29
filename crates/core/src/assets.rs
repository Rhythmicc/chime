//! Production asset loading, hot-reload, dictionary/pack imports, `.chimesync` snapshots,
//! memory pressure handling, and `RFC-119`/`RFC-121` personalization lifecycle APIs.

use std::{
    collections::VecDeque,
    path::{Path, PathBuf},
};

use chime_decoder::LatticeDecoder;
use chime_lexicon::{
    CompiledDictBuilder, Lexicon, UserStore, UserSyncImportReport, UserSyncSnapshot,
    VariantNormalizer, decode_dict_text_bytes, import_macos_text_replacements, parse_bdict_bytes,
    parse_rime_dict_yaml, parse_scel_bytes, parse_tsv_dict,
};
#[cfg(feature = "neural-mlx")]
use chime_neural::{AsyncRerankHandle, LoraMountSpec, Tier2Config};

#[cfg(feature = "neural-mlx")]
use crate::AsyncWakeSlot;
use crate::{
    ChimeConfig, ChimeEngine, EngineError, EngineStatus, InstalledPackSummary, MAX_ACTIVE_SESSIONS,
    RuntimeCounters, TuningConfig,
    context_bus::EntityContextBus,
    evolution,
    personalize::{discover_installed_packs, install_imepack_dir},
};

impl ChimeEngine {
    /// Initializes a full production engine backed by `app_support_dir` (`config.toml`,
    /// `user_store.db`, `dicts/*.imedict`, `packs/*.imepack`, `neural/`) and optional
    /// `bundle_resources_dir/core.imedict`.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] if creating `app_support_dir` fails. Individual corrupt optional
    /// assets degrade gracefully without crashing the IME.
    pub fn with_data_dir(
        app_support_dir: &Path,
        bundle_resources_dir: Option<&Path>,
    ) -> Result<Self, EngineError> {
        std::fs::create_dir_all(app_support_dir)?;
        std::fs::create_dir_all(app_support_dir.join("dicts"))?;
        std::fs::create_dir_all(app_support_dir.join("packs"))?;

        let config =
            ChimeConfig::load_or_init(&app_support_dir.join("config.toml")).unwrap_or_default();
        let user_store =
            UserStore::open_sqlite(&app_support_dir.join("user_store.db")).unwrap_or_default();

        let mut engine = Self {
            app_support_dir: Some(app_support_dir.to_path_buf()),
            bundle_resources_dir: bundle_resources_dir.map(Path::to_path_buf),
            config,
            lexicon: Lexicon::with_builtin_seed(),
            user_store,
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
        };
        engine.reload_assets();
        let now_secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let _ = engine.consolidate_personal_entities(now_secs, false);
        Ok(engine)
    }

    /// Hot-reloads `config.toml`, mounted `.imedict` dictionaries, `.imepack` cartridges,
    /// `macOS` text replacements, and Stage-2 neural model + `Multi-LoRA` sidecar adapters.
    pub fn reload_assets(&mut self) {
        if let Some(dir) = &self.app_support_dir
            && let Ok(cfg) = ChimeConfig::load_or_init(&dir.join("config.toml"))
        {
            self.config = cfg;
        }

        let core_dict_path = self
            .bundle_resources_dir
            .as_ref()
            .map(|r| r.join("core.imedict"))
            .filter(|p| p.exists());
        let mut lex = if core_dict_path.is_some() {
            Lexicon::with_core_grammar()
        } else {
            Lexicon::with_builtin_seed()
        };
        if let Some(core_path) = core_dict_path {
            let _ = lex.mount_compiled_mmap(&core_path);
        }

        self.installed_packs_count = 0;
        self.installed_packs_meta.clear();

        if let Some(dir) = self.app_support_dir.clone() {
            self.variant_normalizer =
                VariantNormalizer::load_with_user_file(Some(&dir.join("variants.tsv")));
            Self::mount_user_dicts(&dir, &mut lex);
            #[cfg(feature = "neural-mlx")]
            let lora_specs = self.mount_installed_packs(&dir, &mut lex);
            #[cfg(not(feature = "neural-mlx"))]
            self.mount_installed_packs(&dir, &mut lex);

            // Opportunistically import macOS System Text Replacements if readable.
            if let Some(home) = std::env::var_os("HOME") {
                let tr_db =
                    PathBuf::from(home).join("Library/KeyboardServices/TextReplacements.db");
                if tr_db.exists() {
                    let _ = import_macos_text_replacements(&tr_db, &mut lex);
                }
            }

            #[cfg(feature = "neural-mlx")]
            self.reload_neural_worker(&dir, lora_specs);
            #[cfg(not(feature = "neural-mlx"))]
            self.decoder.set_reranker(None);
        }
        self.lexicon = lex;
    }

    fn mount_user_dicts(dir: &Path, lex: &mut Lexicon) {
        let dicts_dir = dir.join("dicts");
        let Ok(entries) = std::fs::read_dir(&dicts_dir) else {
            return;
        };
        let mut paths: Vec<PathBuf> = entries
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("imedict"))
            .collect();
        paths.sort();
        for path in paths {
            let _ = lex.mount_user_compiled_mmap(&path);
        }
    }

    #[cfg(feature = "neural-mlx")]
    fn mount_installed_packs(&mut self, dir: &Path, lex: &mut Lexicon) -> Vec<LoraMountSpec> {
        let mut lora_specs = Vec::new();
        let packs = discover_installed_packs(dir);
        self.installed_packs_count = packs.len();
        for pack in packs {
            let eff_id = pack.manifest.effective_id();
            self.installed_packs_meta.push(InstalledPackSummary {
                id: eff_id.clone(),
                name: pack.manifest.name.clone(),
                version: pack.manifest.version.clone(),
                has_lora: pack.lora_path.is_some(),
            });
            if let Some(dp) = pack.dict_path {
                let _ = lex.mount_compiled_mmap(&dp);
            }
            if let Some(lp) = pack.lora_path {
                lora_specs.push(LoraMountSpec {
                    id: eff_id,
                    path: lp,
                    scale: pack.manifest.lora_scale,
                    routing: pack.manifest.routing,
                });
            }
        }
        lora_specs
    }

    #[cfg(not(feature = "neural-mlx"))]
    fn mount_installed_packs(&mut self, dir: &Path, lex: &mut Lexicon) {
        let packs = discover_installed_packs(dir);
        self.installed_packs_count = packs.len();
        for pack in packs {
            let eff_id = pack.manifest.effective_id();
            self.installed_packs_meta.push(InstalledPackSummary {
                id: eff_id,
                name: pack.manifest.name.clone(),
                version: pack.manifest.version.clone(),
                has_lora: pack.lora_path.is_some(),
            });
            if let Some(dp) = pack.dict_path {
                let _ = lex.mount_compiled_mmap(&dp);
            }
        }
    }

    #[cfg(feature = "neural-mlx")]
    fn reload_neural_worker(&mut self, dir: &Path, lora_specs: Vec<LoraMountSpec>) {
        let user_neural_dir = dir.join("neural");
        let bundle_neural_dir = self.bundle_resources_dir.as_ref().map(|r| r.join("neural"));
        let chosen_neural =
            select_preferred_neural_dir(&user_neural_dir, bundle_neural_dir.as_deref());
        // Drop the previous Metal GPU worker BEFORE loading the replacement so peak RSS during
        // asset hot-reload never holds two resident model copies (`clade:RFC-64` M4.5).
        self.decoder.set_reranker(None);
        self.async_reranker = None;
        if let Some(n_dir) = chosen_neural
            && let Ok(worker) = AsyncRerankHandle::spawn_from_dir_with_loras(&n_dir, lora_specs)
        {
            worker.set_search_config(self.tuning.beam, self.tuning.channel);
            worker.set_wake_callback(self.async_wake_cb.0.clone());
            // When Route A constrained autoregressive beam decoding is available, Stage-1 stays
            // 100% pure CPU (<0.3ms) instead of firing a redundant synchronous 12-layer midpoint
            // MLX forward pass right before Route A.
            if worker.has_constrained_decoder() {
                self.decoder.set_reranker(None);
            } else {
                self.decoder
                    .set_reranker(Some(Box::new(MidpointPrefixAdapter {
                        worker: worker.clone(),
                    })));
            }
            self.async_reranker = Some(worker);
            self.sync_tier2_worker();
        }
    }

    fn resolve_tier2_dir(&self, cfg: &ChimeConfig) -> Option<PathBuf> {
        let configured = cfg.tier2_model_dir.trim();
        let candidate = if configured.is_empty() {
            self.app_support_dir
                .as_ref()
                .map(|d| d.join("models/tier2"))
        } else if let Some(rest) = configured.strip_prefix("~/") {
            std::env::var_os("HOME")
                .map(PathBuf::from)
                .map(|h| h.join(rest))
        } else {
            Some(PathBuf::from(configured))
        }?;
        if candidate.join("config.json").is_file()
            && candidate.join("vocab.json").is_file()
            && candidate.join("merges.txt").is_file()
        {
            Some(candidate)
        } else {
            None
        }
    }

    #[cfg(feature = "neural-mlx")]
    fn sync_tier2_worker(&self) {
        let Some(worker) = &self.async_reranker else {
            return;
        };
        let t2_cfg = Tier2Config {
            margin_threshold: self.config.tier2_margin_threshold,
            alpha: self.config.tier2_alpha,
            ..Tier2Config::default()
        };
        let target_dir = if self.config.tier2_enabled {
            self.resolve_tier2_dir(&self.config)
        } else {
            None
        };
        worker.configure_tier2_async(target_dir.as_deref(), t2_cfg);
    }

    #[cfg(not(feature = "neural-mlx"))]
    #[allow(clippy::unused_self)]
    const fn sync_tier2_worker(&self) {}

    /// Updates the runtime configuration and persists it if `app_support_dir` is configured.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::Config`] if saving `config.toml` fails.
    #[allow(clippy::needless_pass_by_value)]
    pub fn update_config(&mut self, config: ChimeConfig) -> Result<(), EngineError> {
        let config = config.normalized();
        let tier2_changed = self.config.tier2_enabled != config.tier2_enabled
            || self.config.tier2_model_dir != config.tier2_model_dir
            || (self.config.tier2_margin_threshold - config.tier2_margin_threshold).abs() > 1e-4
            || (self.config.tier2_alpha - config.tier2_alpha).abs() > 1e-4;
        if let Some(dir) = &self.app_support_dir {
            config.save(&dir.join("config.toml"))?;
        }
        self.config = config;
        if tier2_changed {
            self.sync_tier2_worker();
        }
        Ok(())
    }

    /// Borrows the current [`ChimeConfig`].
    #[must_use]
    pub const fn config(&self) -> &ChimeConfig {
        &self.config
    }

    /// Returns a live status snapshot for UI diagnostics.
    #[must_use]
    pub fn status(&self) -> EngineStatus {
        let detected_t2 = self
            .resolve_tier2_dir(&self.config)
            .map_or_default(|p| p.display().to_string());
        #[cfg(feature = "neural-mlx")]
        let (neural_loaded, tier2_loaded, active_loras) = (
            self.async_reranker.is_some(),
            self.async_reranker
                .as_ref()
                .is_some_and(AsyncRerankHandle::has_tier2),
            self.async_reranker
                .as_ref()
                .map_or(0, AsyncRerankHandle::lora_count),
        );
        #[cfg(not(feature = "neural-mlx"))]
        let (neural_loaded, tier2_loaded, active_loras) = (false, false, 0);

        EngineStatus {
            scheme: self.config.scheme,
            pinyin_keys: self.lexicon.pinyin_key_count(),
            word_entries: self.lexicon.total_word_entries(),
            learned_habits: self.user_store.habit_count(),
            neural_loaded,
            tier2_loaded,
            tier2_model_dir: detected_t2,
            installed_packs: self.installed_packs_count,
            active_loras,
            pack_details: self.installed_packs_meta.clone(),
        }
    }

    /// Flushes transient caches, shrinks inactive session buffers, and trims `SQLite` page caches
    /// in response to OS memory pressure (essential for iOS keyboard extension Jetsam headroom).
    pub fn handle_memory_warning(&mut self) {
        while self.sessions.len() > 2 {
            self.sessions.pop_front();
        }
        for sess in &mut self.sessions {
            sess.composing.trim_memory();
            sess.english.trim_memory();
        }
        self.entity_bus.trim_memory();
        self.user_store.trim_memory();
        #[cfg(feature = "neural-mlx")]
        if let Some(worker) = &self.async_reranker {
            worker.trim_memory();
        }
    }

    /// Removes an installed `.imepack` cartridge directory by slug (`packs/<slug>.imepack`) and
    /// hot-reloads active lexicons and `LoRA` adapters.
    pub fn remove_installed_pack(&mut self, pack_id: &str) -> bool {
        let slug = pack_id.trim();
        if slug.is_empty()
            || !slug
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        {
            return false;
        }
        let Some(dir) = &self.app_support_dir else {
            return false;
        };
        let target = dir.join("packs").join(format!("{slug}.imepack"));
        if !target.exists() {
            return false;
        }
        if std::fs::remove_dir_all(&target).is_ok() {
            self.reload_assets();
            true
        } else {
            false
        }
    }

    /// Imports a user-selected file (`.scel`, `.bdict`, `.dict.yaml`, `.tsv`, `.imedict`,
    /// `.imepack` dir, or `.imepack.zip` archive), compiles/extracts it into `app_support_dir`, and
    /// hot-mounts immediately.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] if parsing or writing the imported asset fails.
    pub fn import_external_asset(&mut self, path: &Path) -> Result<usize, EngineError> {
        let support_dir = self
            .app_support_dir
            .clone()
            .unwrap_or_else(std::env::temp_dir);
        let dicts_dir = support_dir.join("dicts");
        std::fs::create_dir_all(&dicts_dir)?;

        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        if (path.is_dir() && path.join("manifest.json").exists()) || ext == "zip" {
            let manifest = install_imepack_dir(path, &support_dir)?;
            self.reload_assets();
            return Ok(usize::from(manifest.has_dictionary)
                + usize::from(manifest.has_lora)
                + usize::from(manifest.has_safetensors));
        }
        if ext == "imedict" {
            let stem = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("custom.imedict");
            let dst = dicts_dir.join(stem);
            if path != dst {
                std::fs::copy(path, &dst)?;
            }
            self.lexicon.mount_user_compiled_mmap(&dst)?;
            return Ok(1);
        }
        if ext == "chimesync" {
            let raw = std::fs::read(path)?;
            let text = decode_dict_text_bytes(&raw);
            let snapshot: UserSyncSnapshot = serde_json::from_str(&text).map_err(|e| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("invalid .chimesync snapshot: {e}"),
                )
            })?;
            let report = self.import_user_sync_snapshot(snapshot).map_err(|e| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("failed to merge .chimesync snapshot: {e}"),
                )
            })?;
            return Ok(report.habits_merged
                + report.bigrams_merged
                + report.app_affinity_merged
                + report.negative_feedback_merged);
        }

        let mut imported_lex = Lexicon::new();
        let stats = if ext == "scel" {
            parse_scel_bytes(&std::fs::read(path)?, &mut imported_lex)?
        } else if ext == "bdict" {
            parse_bdict_bytes(&std::fs::read(path)?, &mut imported_lex)?
        } else {
            let bytes = std::fs::read(path)?;
            let text = decode_dict_text_bytes(&bytes);
            let lower_path = path.to_string_lossy().to_ascii_lowercase();
            let looks_like_rime_yaml = ext == "yaml"
                || ext == "yml"
                || lower_path.ends_with(".dict.yaml")
                || text
                    .lines()
                    .map(|l| l.trim_start_matches('\u{FEFF}').trim())
                    .find(|l| !l.is_empty() && !l.starts_with('#'))
                    .is_some_and(|first| first == "---");
            if looks_like_rime_yaml {
                parse_rime_dict_yaml(&text, &mut imported_lex)
            } else {
                parse_tsv_dict(&text, &mut imported_lex)
            }
        };

        if stats.imported_entries > 0 {
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("imported")
                .trim_end_matches(".dict");
            let out_path = dicts_dir.join(format!("{stem}.imedict"));
            let builder = CompiledDictBuilder::from_lexicon(&imported_lex);
            builder.write_to_file(&out_path)?;
            self.lexicon.mount_user_compiled_mmap(&out_path)?;
        }
        Ok(stats.imported_entries)
    }

    /// Borrows the underlying [`Lexicon`] mutably.
    pub fn lexicon_mut(&mut self) -> &mut Lexicon {
        &mut self.lexicon
    }

    /// Borrows the underlying [`Lexicon`].
    #[must_use]
    pub const fn lexicon(&self) -> &Lexicon {
        &self.lexicon
    }

    /// Borrows the underlying [`UserStore`].
    #[must_use]
    pub const fn user_store(&self) -> &UserStore {
        &self.user_store
    }

    /// Clears all learned personal word habits and negative feedback overrides from RAM and
    /// `SQLite`.
    pub fn clear_user_habits(&mut self) {
        self.user_store.clear_all();
    }

    /// Exports a portable, privacy-safe `.chimesync` snapshot of personal word habits, bigrams,
    /// app affinities, and negative overrides.
    #[must_use]
    pub fn export_user_sync_snapshot(&self) -> UserSyncSnapshot {
        self.user_store.export_sync_snapshot()
    }

    /// Performs an idempotent incremental merge of a `.chimesync` snapshot into both RAM and
    /// `SQLite` WAL storage.
    ///
    /// # Errors
    ///
    /// Returns an error message string if the `SQLite` merge transaction fails.
    pub fn import_user_sync_snapshot(
        &mut self,
        snapshot: UserSyncSnapshot,
    ) -> Result<UserSyncImportReport, String> {
        self.user_store
            .import_sync_snapshot(snapshot)
            .map_err(|e| e.to_string())
    }

    /// Reloads personal language habits from `SQLite` (used on iOS when `Chime.app` imports a
    /// `.chimesync` snapshot into the shared App Group DB while `ChimeKeyboard.appex` is live).
    ///
    /// # Errors
    ///
    /// Returns an error message string if reloading from `SQLite` fails.
    pub fn reload_user_habits(&mut self) -> Result<(), String> {
        self.user_store.reload_from_db().map_err(|e| e.to_string())
    }

    /// Runs local daily proper-noun consolidation across verified personal habits, manual repairs,
    /// negative feedback, and cross-app affinity (`clade:RFC-119`), persisting into
    /// `consolidated_entities` and refreshing RAM caches (`< 30 ms`).
    pub fn consolidate_personal_entities(
        &mut self,
        now_secs: u64,
        force: bool,
    ) -> chime_lexicon::EntityConsolidationReport {
        self.user_store
            .consolidate_entities_with_lexicon(Some(&self.lexicon), now_secs, force)
    }

    /// Runs the full `RFC-121` Nightly Personalization Flywheel (Stage 0 implicit edit mining +
    /// optional resident 1.7B review -> Stage 1 personal confusion graph, L2-anchored keyboard
    /// reranker head, and pure-Metal `BI-12L` Micro-LoRA -> Stage 3 60-case canary + personal
    /// holdout dual-gate -> atomic promotion).
    pub fn run_nightly_evolution(
        &mut self,
        opts: &evolution::NightlyEvolutionOptions,
    ) -> chime_lexicon::DailyEvolutionReport {
        let app_dir = self.app_support_dir.clone();
        let report = evolution::run_nightly_evolution(
            &mut self.user_store,
            &self.lexicon,
            app_dir.as_deref(),
            opts,
            None,
        );
        if report.promoted && report.lora_trained {
            self.reload_assets();
        }
        report
    }

    /// Returns the most recent `limit` local daily evolution reports (newest first).
    #[must_use]
    pub fn recent_evolution_reports(
        &self,
        limit: usize,
    ) -> Vec<chime_lexicon::DailyEvolutionReport> {
        self.user_store.recent_evolution_reports(limit)
    }

    /// Returns all persisted personal acoustic/spelling confusion mappings (`clade:RFC-121`).
    #[must_use]
    pub fn personal_confusions(&self) -> &[chime_lexicon::PersonalConfusionEntry] {
        self.user_store.personal_confusions()
    }

    /// Manually adds or strengthens a personal acoustic confusion mapping (`slip -> canonical`).
    pub fn upsert_personal_confusion(
        &mut self,
        slip: &str,
        canonical: &str,
        confirm_count: u32,
        now_secs: u64,
    ) -> bool {
        self.user_store.upsert_personal_confusion(
            slip,
            canonical,
            "manual",
            "manual",
            now_secs,
            confirm_count,
        )
    }

    /// Enables or disables one personal confusion mapping without deleting it.
    pub fn set_personal_confusion_enabled(&mut self, slip: &str, enabled: bool) -> bool {
        self.user_store
            .set_personal_confusion_enabled(slip, enabled)
    }

    /// Permanently deletes one personal confusion mapping.
    pub fn delete_personal_confusion(&mut self, slip: &str) -> bool {
        self.user_store.delete_personal_confusion(slip)
    }

    /// Atomically rolls back the last nightly personalization promotion (confusion map, personal
    /// reranker head, and `personal-daily.imepack`).
    pub fn rollback_personalization(&mut self) -> bool {
        let db_ok = self.user_store.rollback_personalization_snapshot();
        let pack_ok = evolution::rollback_personal_daily_pack(self.app_support_dir.as_deref());
        if pack_ok {
            self.reload_assets();
        }
        db_ok || pack_ok
    }

    /// Resets all `RFC-121` personal evolution artifacts (confusion map, personal reranker head,
    /// daily evolution reports, and `personal-daily.imepack`).
    pub fn reset_personalization(&mut self) {
        self.user_store.reset_personalization();
        evolution::remove_personal_daily_pack(self.app_support_dir.as_deref());
        self.reload_assets();
    }
}

#[cfg(feature = "neural-mlx")]
#[derive(Debug)]
struct MidpointPrefixAdapter {
    worker: AsyncRerankHandle,
}

#[cfg(feature = "neural-mlx")]
impl chime_decoder::NeuralReranker for MidpointPrefixAdapter {
    fn supports_final_rerank(&self) -> bool {
        false
    }

    fn score_batch(
        &self,
        _left_context: &str,
        _app_bundle_id: &str,
        candidates: &[crate::Candidate],
    ) -> Vec<f32> {
        vec![0.0; candidates.len()]
    }

    fn score_open_prefix_batch(
        &self,
        left_context: &str,
        app_bundle_id: &str,
        candidates: &[crate::Candidate],
    ) -> Vec<f32> {
        // Never stall Stage-1 on the UI thread when the dedicated Metal GPU worker is already
        // executing a previous Route-A beam search or rerank.
        if self.worker.is_busy() {
            return vec![0.0; candidates.len()];
        }
        let texts: Vec<String> = candidates.iter().map(|c| c.text.clone()).collect();
        self.worker.score_sync_mode_with_timeout(
            left_context,
            app_bundle_id,
            &texts,
            true,
            Some(std::time::Duration::from_millis(5)),
        )
    }
}

#[cfg(any(feature = "neural-mlx", test))]
fn parse_semver_tuple(raw: &str) -> Option<(u64, u64, u64)> {
    let trimmed = raw.trim().trim_start_matches(['v', 'V']);
    let core = trimmed.split(['-', '+']).next()?;
    let mut parts = core.split('.');
    let major = parts.next()?.parse::<u64>().ok()?;
    let minor = parts.next().unwrap_or("0").parse::<u64>().ok()?;
    let patch = parts.next().unwrap_or("0").parse::<u64>().ok()?;
    Some((major, minor, patch))
}

#[cfg(any(feature = "neural-mlx", test))]
fn read_neural_model_version(dir: &Path) -> Option<(u64, u64, u64)> {
    let raw = std::fs::read_to_string(dir.join("version.json")).ok()?;
    let parsed: serde_json::Value = serde_json::from_str(&raw).ok()?;
    parse_semver_tuple(parsed.get("version")?.as_str()?)
}

/// Chooses between the user-writable `~/Library/Application Support/Chime/neural` directory and
/// the app-bundled `Contents/Resources/neural` directory.
///
/// Prefers `bundle_dir` whenever BOTH exist and `bundle_dir/version.json` carries a strictly newer
/// semantic version than `user_dir/version.json` (so full `.pkg`/`.zip` upgrades immediately load
/// their newer base model instead of being shadowed by a stale copy in Application Support), while
/// preserving user-side hot-updates (`user >= bundle`) and custom developer drop-ins without a
/// `version.json` manifest.
#[cfg(any(feature = "neural-mlx", test))]
pub(crate) fn select_preferred_neural_dir(
    user_dir: &Path,
    bundle_dir: Option<&Path>,
) -> Option<PathBuf> {
    let user_ok = user_dir.join("model.safetensors").exists();
    let bundle_ok = bundle_dir.is_some_and(|b| b.join("model.safetensors").exists());
    match (user_ok, bundle_ok) {
        (true, true) => {
            let b_dir = bundle_dir?;
            if let (Some(u_ver), Some(b_ver)) = (
                read_neural_model_version(user_dir),
                read_neural_model_version(b_dir),
            ) && b_ver > u_ver
            {
                return Some(b_dir.to_path_buf());
            }
            Some(user_dir.to_path_buf())
        }
        (true, false) => Some(user_dir.to_path_buf()),
        (false, true) => bundle_dir.map(Path::to_path_buf),
        (false, false) => None,
    }
}

#[cfg(test)]
mod neural_dir_selection_tests {
    use super::*;

    fn write_fake_neural(dir: &Path, version: Option<&str>) {
        std::fs::create_dir_all(dir).expect("mkdir");
        std::fs::write(dir.join("model.safetensors"), b"fake").expect("write model");
        if let Some(v) = version {
            std::fs::write(dir.join("version.json"), format!(r#"{{"version":"{v}"}}"#))
                .expect("write version");
        }
    }

    #[test]
    fn prefers_strictly_newer_bundle_over_stale_user_neural() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let user = tmp.path().join("user_neural");
        let bundle = tmp.path().join("bundle_neural");
        write_fake_neural(&user, Some("0.30.0"));
        write_fake_neural(&bundle, Some("0.46.0"));
        assert_eq!(
            select_preferred_neural_dir(&user, Some(&bundle)).as_deref(),
            Some(bundle.as_path())
        );
    }

    #[test]
    fn preserves_newer_or_equal_user_hot_update_and_unversioned_custom_dropin() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let user = tmp.path().join("user_neural");
        let bundle = tmp.path().join("bundle_neural");
        write_fake_neural(&user, Some("0.47.0"));
        write_fake_neural(&bundle, Some("0.46.0"));
        assert_eq!(
            select_preferred_neural_dir(&user, Some(&bundle)).as_deref(),
            Some(user.as_path())
        );

        // Equal versions keep user dir.
        write_fake_neural(&user, Some("0.46.0"));
        assert_eq!(
            select_preferred_neural_dir(&user, Some(&bundle)).as_deref(),
            Some(user.as_path())
        );

        // Unversioned developer drop-in in user dir is never silently overridden.
        std::fs::remove_file(user.join("version.json")).expect("rm version");
        assert_eq!(
            select_preferred_neural_dir(&user, Some(&bundle)).as_deref(),
            Some(user.as_path())
        );
    }
}
