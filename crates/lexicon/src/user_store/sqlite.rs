//! `SQLite` WAL persistence, schema creation, silent migrations, table loading, batch
//! transactions, memory trimming, and telemetry logging for [`super::UserStore`].

use std::path::Path;

use cedarwood::Cedar;
use rusqlite::{Connection, params};

use super::{
    ConsolidatedEntity, ENTITY_CONSOLIDATION_INTERVAL_SECS, ENTITY_CONSOLIDATION_VERSION,
    TypingSample, UserHabit, UserStore, consolidation::normalize_entity_key,
};
use crate::{
    LexiconError, PairKey,
    evolution::{PERSONALIZATION_SCHEMA_VERSION, PersonalConfusionEntry, PersonalRerankerWeights},
};

const USER_STORE_SCHEMA_SQL: &str = "PRAGMA journal_mode = WAL;
     PRAGMA synchronous = NORMAL;
     CREATE TABLE IF NOT EXISTS user_habits (
         reading TEXT NOT NULL,
         surface TEXT NOT NULL,
         weight REAL NOT NULL,
         last_used_secs INTEGER NOT NULL,
         commit_count INTEGER NOT NULL DEFAULT 1,
         PRIMARY KEY (reading, surface)
     );
     CREATE TABLE IF NOT EXISTS negative_feedback (
         reading TEXT NOT NULL,
         rejected_surface TEXT NOT NULL,
         preferred_surface TEXT NOT NULL,
         count INTEGER NOT NULL,
         PRIMARY KEY (reading, rejected_surface, preferred_surface)
     );
     CREATE TABLE IF NOT EXISTS app_affinity (
         app_bundle_id TEXT NOT NULL,
         surface TEXT NOT NULL,
         count INTEGER NOT NULL,
         PRIMARY KEY (app_bundle_id, surface)
     );
     CREATE TABLE IF NOT EXISTS user_bigrams (
         prev_surface TEXT NOT NULL,
         next_surface TEXT NOT NULL,
         count INTEGER NOT NULL DEFAULT 1,
         last_used_secs INTEGER NOT NULL DEFAULT 0,
         PRIMARY KEY (prev_surface, next_surface)
     );
     CREATE TABLE IF NOT EXISTS typing_samples (
         id INTEGER PRIMARY KEY AUTOINCREMENT,
         left_context TEXT NOT NULL,
         raw_keys TEXT NOT NULL,
         committed_surface TEXT NOT NULL,
         app_bundle_id TEXT NOT NULL,
         created_secs INTEGER NOT NULL
     );
     CREATE TABLE IF NOT EXISTS voice_debug_log (
         id INTEGER PRIMARY KEY AUTOINCREMENT,
         created_ms INTEGER NOT NULL,
         app_bundle_id TEXT NOT NULL,
         stop_reason TEXT NOT NULL,
         audio_ms INTEGER NOT NULL,
         pass1_ms INTEGER NOT NULL,
         pass2_ms INTEGER NOT NULL,
         pass1_draft TEXT NOT NULL,
         rag_terms TEXT NOT NULL,
         prev_commit TEXT NOT NULL,
         pass2_raw TEXT NOT NULL,
         final_text TEXT NOT NULL,
         noop_guarded INTEGER NOT NULL DEFAULT 0,
         wav_path TEXT NOT NULL DEFAULT '',
         app_version TEXT NOT NULL DEFAULT '',
         model_version TEXT NOT NULL DEFAULT '',
         stage_trace TEXT NOT NULL DEFAULT ''
     );
     CREATE TABLE IF NOT EXISTS input_timeline (
         id INTEGER PRIMARY KEY AUTOINCREMENT,
         created_ms INTEGER NOT NULL,
         modality TEXT NOT NULL,
         app_bundle_id TEXT NOT NULL,
         text TEXT NOT NULL,
         diff_old TEXT NOT NULL DEFAULT '',
         diff_new TEXT NOT NULL DEFAULT '',
         voice_log_id INTEGER NOT NULL DEFAULT 0
     );
     CREATE TABLE IF NOT EXISTS sync_meta (
         key TEXT PRIMARY KEY,
         value TEXT NOT NULL
     );
     CREATE TABLE IF NOT EXISTS consolidated_entities (
         canonical TEXT PRIMARY KEY,
         entity_kind TEXT NOT NULL,
         reading TEXT NOT NULL DEFAULT '',
         confidence REAL NOT NULL,
         evidence_count INTEGER NOT NULL DEFAULT 1,
         session_count INTEGER NOT NULL DEFAULT 1,
         source_mask INTEGER NOT NULL DEFAULT 0,
         last_seen_secs INTEGER NOT NULL,
         updated_secs INTEGER NOT NULL,
         suppressed INTEGER NOT NULL DEFAULT 0
     );
     CREATE TABLE IF NOT EXISTS personal_confusion_map (
         slip_norm TEXT PRIMARY KEY,
         slip_raw TEXT NOT NULL,
         canonical TEXT NOT NULL,
         context_tags TEXT NOT NULL DEFAULT '',
         confirm_count INTEGER NOT NULL DEFAULT 1,
         confidence REAL NOT NULL DEFAULT 0.6,
         source TEXT NOT NULL DEFAULT 'implicit_edit',
         last_seen_secs INTEGER NOT NULL DEFAULT 0,
         enabled INTEGER NOT NULL DEFAULT 1
     );
     CREATE TABLE IF NOT EXISTS daily_evolution_reports (
         id INTEGER PRIMARY KEY AUTOINCREMENT,
         created_secs INTEGER NOT NULL,
         day_key TEXT NOT NULL,
         mined_edits INTEGER NOT NULL DEFAULT 0,
         new_entities INTEGER NOT NULL DEFAULT 0,
         confusion_added INTEGER NOT NULL DEFAULT 0,
         confusion_confirmed INTEGER NOT NULL DEFAULT 0,
         reranker_trained INTEGER NOT NULL DEFAULT 0,
         lora_trained INTEGER NOT NULL DEFAULT 0,
         canary_passed INTEGER NOT NULL DEFAULT 0,
         personal_gain REAL NOT NULL DEFAULT 0.0,
         summary_json TEXT NOT NULL
     );
     CREATE TABLE IF NOT EXISTS personal_reranker_state (
         key TEXT PRIMARY KEY,
         value_json TEXT NOT NULL,
         updated_secs INTEGER NOT NULL DEFAULT 0
     );";

impl UserStore {
    /// Opens or creates a persistent `SQLite` `WAL` user database at `db_path` and warms the RAM
    /// cache.
    ///
    /// # Errors
    ///
    /// Returns [`LexiconError::Sqlite`] if initialization or schema migration fails.
    pub fn open_sqlite(db_path: &Path) -> Result<Self, LexiconError> {
        if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(db_path)?;
        conn.execute_batch(USER_STORE_SCHEMA_SQL)?;
        // Non-destructive schema migration for existing `voice_debug_log` databases.
        for col in [
            "ALTER TABLE voice_debug_log ADD COLUMN app_version TEXT NOT NULL DEFAULT ''",
            "ALTER TABLE voice_debug_log ADD COLUMN model_version TEXT NOT NULL DEFAULT ''",
            "ALTER TABLE voice_debug_log ADD COLUMN stage_trace TEXT NOT NULL DEFAULT ''",
        ] {
            let _ = conn.execute(col, []);
        }

        let mut store = Self::new();
        Self::migrate_pingpong_overrides_once(&conn);
        store.load_tables_from_conn(&conn)?;
        store.conn = Some(conn);
        store.migrate_cycle_and_reranker_hygiene_once();

        // Automatic, idempotent silent migration & daily refresh (`clade:RFC-119`):
        // if an existing user database has not yet migrated to the current consolidation schema
        // version (or is overdue by >= 24h), distill historical habits/repairs immediately (< 30
        // ms).
        let now_secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        if store.consolidation_schema_ver < ENTITY_CONSOLIDATION_VERSION
            || (!store.habits.is_empty()
                && now_secs.saturating_sub(store.last_consolidation_secs)
                    >= ENTITY_CONSOLIDATION_INTERVAL_SECS)
        {
            let _ = store.consolidate_entities_at(now_secs, true);
        }
        // Automatic, idempotent silent migration for `RFC-121` personalization tables:
        // mine historical timeline repairs & negative feedback into `personal_confusion_map`
        // once on upgrade (< 20 ms) without requiring any manual migration step.
        if store.personalization_schema_ver < PERSONALIZATION_SCHEMA_VERSION {
            let _ = store.migrate_personalization_silent(now_secs);
        }
        Ok(store)
    }

    /// One-time automatic silent migration (`pingpong_cleanup_v1`) that neutralizes historical
    /// bidirectional ping-pong pairs in `negative_feedback` (`同意 ⇄ 统一`, `上线 ⇄ 上限`,
    /// `回复 ⇄ 恢复`, `消费 ⇄ 小费`, `清晰 ⇄ 清洗`) and purges mutual opposite or truncated ASCII
    /// fragment rows in `personal_confusion_map` (`问题 ⇄ 文体`, `上线 ⇄ 上限`, `fly -> fl`).
    fn migrate_pingpong_overrides_once(conn: &Connection) {
        let already_done: bool = conn
            .query_row(
                "SELECT value FROM sync_meta WHERE key = 'pingpong_cleanup_v1'",
                [],
                |row| row.get::<_, String>(0),
            )
            .is_ok_and(|v| v == "1");
        if already_done {
            return;
        }

        // 1. Cancel mutual opposite entries in `negative_feedback`.
        let mut neg_rows: Vec<(String, String, String, u32)> = Vec::new();
        if let Ok(mut stmt) = conn.prepare(
            "SELECT reading, rejected_surface, preferred_surface, count FROM negative_feedback",
        ) && let Ok(mut rows) = stmt.query([])
        {
            while let Ok(Some(row)) = rows.next() {
                if let (Ok(r), Ok(rej), Ok(pref), Ok(c)) = (
                    row.get::<_, String>(0),
                    row.get::<_, String>(1),
                    row.get::<_, String>(2),
                    row.get::<_, u32>(3),
                ) {
                    neg_rows.push((r, rej, pref, c));
                }
            }
        }
        let mut canceled_pairs: std::collections::HashSet<(String, String)> =
            std::collections::HashSet::new();
        for (i, (r1, a1, b1, c1)) in neg_rows.iter().enumerate() {
            for (r2, a2, b2, c2) in &neg_rows[(i + 1)..] {
                if r1 == r2 && a1 == b2 && b1 == a2 {
                    canceled_pairs.insert((a1.clone(), b1.clone()));
                    canceled_pairs.insert((b1.clone(), a1.clone()));
                    let cancel = (*c1).min(*c2);
                    let rem1 = c1.saturating_sub(cancel);
                    let rem2 = c2.saturating_sub(cancel);
                    for (rej, pref, rem) in [(a1, b1, rem1), (a2, b2, rem2)] {
                        if rem == 0 {
                            let _ = conn.execute(
                                "DELETE FROM negative_feedback
                                 WHERE reading = ?1 AND rejected_surface = ?2
                                   AND preferred_surface = ?3",
                                params![r1, rej, pref],
                            );
                        } else {
                            let _ = conn.execute(
                                "UPDATE negative_feedback SET count = ?4
                                 WHERE reading = ?1 AND rejected_surface = ?2
                                   AND preferred_surface = ?3",
                                params![r1, rej, pref, rem],
                            );
                        }
                    }
                }
            }
        }

        // 2. Purge mutual opposite pairs and truncated 2-letter lowercase ASCII fragments from
        //    `personal_confusion_map`.
        let mut conf_rows: Vec<(String, String, String)> = Vec::new();
        if let Ok(mut stmt) =
            conn.prepare("SELECT slip_norm, canonical, source FROM personal_confusion_map")
            && let Ok(mut rows) = stmt.query([])
        {
            while let Ok(Some(row)) = rows.next() {
                if let (Ok(s), Ok(c), Ok(src)) = (
                    row.get::<_, String>(0),
                    row.get::<_, String>(1),
                    row.get::<_, String>(2),
                ) {
                    conf_rows.push((s, c, src));
                }
            }
        }
        let mut to_delete: std::collections::HashSet<String> = std::collections::HashSet::new();
        for (slip, canon, src) in &conf_rows {
            let canon_norm = crate::normalize_confusion_slip(canon);
            let has_reverse = conf_rows.iter().any(|(s2, c2, _)| {
                *s2 == canon_norm && crate::normalize_confusion_slip(c2) == *slip
            });
            let is_canceled_neg = src == "negative_feedback"
                && canceled_pairs.contains(&(slip.clone(), canon.clone()));
            let is_truncated_ascii = canon.len() <= 2
                && canon.bytes().all(|b| b.is_ascii_lowercase())
                && slip.len() >= 3
                && slip.bytes().all(|b| b.is_ascii_lowercase());
            if has_reverse || is_canceled_neg || is_truncated_ascii {
                to_delete.insert(slip.clone());
            }
        }
        for slip in to_delete {
            let _ = conn.execute(
                "DELETE FROM personal_confusion_map WHERE slip_norm = ?1",
                params![slip],
            );
        }

        let _ = conn.execute(
            "INSERT INTO sync_meta (key, value) VALUES ('pingpong_cleanup_v1', '1')
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            [],
        );
    }

    /// One-time automatic silent migration (`cycle_cleanup_v2`) that:
    /// 1. Neutralizes historical multi-hop cycles in `negative_feedback` (e.g. `部署 -> 步数 ->
    ///    部属 -> 部署`) that could not be cleared by 2-cycle ping-pong cleanup.
    /// 2. Scrubs stale negative `reading_surface_bias` weights in `personal_reranker_state` when
    ///    they penalize an established high-frequency personal habit (`commit_count >= 5`) that
    ///    lacks overwhelming rejection evidence (`net_rej < 3`).
    fn migrate_cycle_and_reranker_hygiene_once(&mut self) {
        let already_done = self
            .conn
            .as_ref()
            .and_then(|conn| {
                conn.query_row(
                    "SELECT value FROM sync_meta WHERE key = 'cycle_cleanup_v2'",
                    [],
                    |row| row.get::<_, String>(0),
                )
                .ok()
            })
            .is_some_and(|v| v == "1");
        if already_done {
            return;
        }

        // 1. Neutralize any pre-existing cycles per reading in `negative_overrides`.
        let readings: Vec<String> = self.negative_overrides.keys().cloned().collect();
        for reading in readings {
            let mut guard_iters = 0usize;
            while guard_iters < 32 {
                guard_iters += 1;
                let edges: Vec<(String, String, u32)> = self
                    .negative_overrides
                    .get(&reading)
                    .cloned()
                    .unwrap_or_default();
                let mut found_cycle: Option<Vec<(String, String)>> = None;
                for (rej, pref, cnt) in &edges {
                    if *cnt == 0 {
                        continue;
                    }
                    if let Some(mut path) = self.find_negative_feedback_cycle(&reading, pref, rej) {
                        path.push((rej.clone(), pref.clone()));
                        found_cycle = Some(path);
                        break;
                    }
                }
                let Some(cycle) = found_cycle else {
                    break;
                };
                for (edge_rej, edge_pref) in cycle {
                    self.decrement_negative_feedback_edge(&reading, &edge_rej, &edge_pref);
                }
            }
        }

        // 2. Scrub poisoned negative `reading_surface_bias` entries against established habits.
        let mut scrubbed = false;
        let mut cleaned_rr = self.personal_reranker.clone();
        cleaned_rr.reading_surface_bias.retain(|key, bias| {
            if *bias >= -0.05 {
                return true;
            }
            let Some((reading, surface)) = key.split_once('\t') else {
                return true;
            };
            let auth = self.candidate_authority(reading, surface, 0);
            let net_rej = auth.neg_rej_count.saturating_sub(auth.neg_pref_count);
            if auth.commit_count >= 5 && net_rej < 3 {
                scrubbed = true;
                false
            } else {
                true
            }
        });
        if scrubbed {
            let updated_secs = cleaned_rr.updated_secs;
            self.save_personal_reranker(cleaned_rr, updated_secs);
        }

        if let Some(conn) = &self.conn {
            let _ = conn.execute(
                "INSERT INTO sync_meta (key, value) VALUES ('cycle_cleanup_v2', '1')
                 ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                [],
            );
        }
    }

    pub(super) fn load_tables_from_conn(&mut self, conn: &Connection) -> rusqlite::Result<()> {
        self.reset_in_memory_state();
        self.load_sync_meta(conn)?;
        self.load_habits_and_overrides(conn)?;
        self.load_consolidated_and_personalization(conn)?;
        self.boost_keyboard_from_consolidated_ram();
        Ok(())
    }

    fn reset_in_memory_state(&mut self) {
        self.habits.clear();
        self.custom_words.clear();
        self.custom_abbrevs.clear();
        self.reading_trie = Cedar::new();
        self.negative_overrides.clear();
        self.app_affinity.clear();
        self.user_bigrams.clear();
        self.cleared_before_epoch = 0;
        self.consolidated_entities.clear();
        self.suppressed_surfaces.clear();
        self.last_consolidation_secs = 0;
        self.consolidation_schema_ver = 0;
        self.personal_confusions.clear();
        self.personal_reranker = PersonalRerankerWeights::default();
        self.last_evolution_secs = 0;
        self.personalization_schema_ver = 0;
    }

    fn load_sync_meta(&mut self, conn: &Connection) -> rusqlite::Result<()> {
        let mut stmt = conn.prepare("SELECT key, value FROM sync_meta")?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            let key: String = row.get(0)?;
            let raw: String = row.get(1)?;
            match key.as_str() {
                "cleared_before_epoch" => {
                    self.cleared_before_epoch = raw.parse::<u64>().unwrap_or(0);
                }
                "last_entity_consolidation_secs" => {
                    self.last_consolidation_secs = raw.parse::<u64>().unwrap_or(0);
                }
                "entity_consolidation_version" => {
                    self.consolidation_schema_ver = raw.parse::<u32>().unwrap_or(0);
                }
                "last_nightly_evolution_secs" => {
                    self.last_evolution_secs = raw.parse::<u64>().unwrap_or(0);
                }
                "personalization_schema_version" => {
                    self.personalization_schema_ver = raw.parse::<u32>().unwrap_or(0);
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn load_habits_and_overrides(&mut self, conn: &Connection) -> rusqlite::Result<()> {
        {
            let mut stmt = conn.prepare(
                "SELECT reading, surface, weight, last_used_secs, commit_count FROM user_habits",
            )?;
            let mut rows = stmt.query([])?;
            while let Some(row) = rows.next()? {
                let reading: String = row.get(0)?;
                let surface: String = row.get(1)?;
                let weight: f32 = row.get(2)?;
                let last_used: i64 = row.get(3)?;
                let count: i64 = row.get(4)?;
                let habit = UserHabit {
                    weight,
                    last_used_epoch_secs: u64::try_from(last_used).unwrap_or(0),
                    commit_count: u64::try_from(count).unwrap_or(1),
                };
                self.index_custom_phrase(&reading, &surface, weight);
                self.habits.insert(PairKey(reading, surface), habit);
            }
        }
        {
            let mut stmt = conn.prepare(
                "SELECT reading, rejected_surface, preferred_surface, count FROM negative_feedback",
            )?;
            let mut rows = stmt.query([])?;
            while let Some(row) = rows.next()? {
                let r: String = row.get(0)?;
                let rej: String = row.get(1)?;
                let pref: String = row.get(2)?;
                let c: u32 = row.get(3)?;
                self.upsert_negative_override_ram(&r, &rej, &pref, c, false);
            }
        }
        {
            let mut stmt =
                conn.prepare("SELECT app_bundle_id, surface, count FROM app_affinity")?;
            let mut rows = stmt.query([])?;
            while let Some(row) = rows.next()? {
                let app: String = row.get(0)?;
                let surf: String = row.get(1)?;
                let c: u32 = row.get(2)?;
                self.app_affinity.insert(PairKey(app, surf), c);
            }
        }
        {
            let mut stmt = conn.prepare(
                "SELECT prev_surface, next_surface, count, last_used_secs FROM user_bigrams",
            )?;
            let mut rows = stmt.query([])?;
            while let Some(row) = rows.next()? {
                let prev: String = row.get(0)?;
                let next: String = row.get(1)?;
                let c: u32 = row.get(2)?;
                let ts: i64 = row.get(3)?;
                self.user_bigrams.entry(prev).or_default().push((
                    next,
                    c,
                    u64::try_from(ts).unwrap_or(0),
                ));
            }
            for list in self.user_bigrams.values_mut() {
                list.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.2.cmp(&a.2)));
            }
        }
        Ok(())
    }

    fn load_consolidated_and_personalization(&mut self, conn: &Connection) -> rusqlite::Result<()> {
        {
            let mut stmt = conn.prepare(
                "SELECT canonical, entity_kind, reading, confidence, evidence_count,
                        session_count, source_mask, last_seen_secs, suppressed
                 FROM consolidated_entities
                 ORDER BY confidence DESC, canonical ASC",
            )?;
            let mut rows = stmt.query([])?;
            while let Some(row) = rows.next()? {
                let canonical: String = row.get(0)?;
                let entity_kind: String = row.get(1)?;
                let reading: String = row.get(2)?;
                let confidence: f32 = row.get(3)?;
                let evidence_count: u32 = row.get(4)?;
                let session_count: u32 = row.get(5)?;
                let source_mask: u32 = row.get(6)?;
                let last_seen_i64: i64 = row.get(7)?;
                let suppressed_i64: i64 = row.get(8)?;
                if suppressed_i64 != 0 {
                    self.suppressed_surfaces
                        .insert(normalize_entity_key(&canonical));
                } else {
                    self.consolidated_entities.push(ConsolidatedEntity {
                        canonical,
                        entity_kind,
                        reading,
                        confidence,
                        evidence_count,
                        session_count,
                        source_mask,
                        last_seen_secs: u64::try_from(last_seen_i64).unwrap_or(0),
                        suppressed: false,
                    });
                }
            }
        }
        {
            let mut stmt = conn.prepare(
                "SELECT slip_norm, slip_raw, canonical, context_tags, confirm_count,
                        confidence, source, last_seen_secs, enabled
                 FROM personal_confusion_map
                 ORDER BY confirm_count DESC, confidence DESC, slip_norm ASC",
            )?;
            let mut rows = stmt.query([])?;
            while let Some(row) = rows.next()? {
                let slip_norm: String = row.get(0)?;
                let slip_raw: String = row.get(1)?;
                let canonical: String = row.get(2)?;
                let context_tags: String = row.get(3)?;
                let confirm_count: u32 = row.get(4)?;
                let confidence: f32 = row.get(5)?;
                let source: String = row.get(6)?;
                let last_seen_i64: i64 = row.get(7)?;
                let enabled_i64: i64 = row.get(8)?;
                self.personal_confusions.push(PersonalConfusionEntry {
                    slip_norm,
                    slip_raw,
                    canonical,
                    context_tags,
                    confirm_count,
                    confidence,
                    source,
                    last_seen_secs: u64::try_from(last_seen_i64).unwrap_or(0),
                    enabled: enabled_i64 != 0,
                });
            }
        }
        {
            let mut stmt = conn.prepare(
                "SELECT value_json FROM personal_reranker_state WHERE key = 'reranker_active'",
            )?;
            let mut rows = stmt.query([])?;
            if let Some(row) = rows.next()? {
                let raw: String = row.get(0)?;
                if let Ok(weights) = serde_json::from_str::<PersonalRerankerWeights>(&raw) {
                    self.personal_reranker = weights;
                }
            }
        }
        Ok(())
    }

    /// Executes `f` inside a single `BEGIN IMMEDIATE ... COMMIT` SQLite transaction when a WAL
    /// connection is open, collapsing multi-statement commit persistence (`record_commit`,
    /// `record_bigram`, `record_typing_sample`, `record_timeline_event`, etc.) into ONE atomic
    /// WAL sync (`clade:RFC-64` M4.5).
    pub fn with_batch_transaction<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R {
        let begun = self
            .conn
            .as_ref()
            .is_some_and(|c| c.execute_batch("BEGIN IMMEDIATE").is_ok());
        let out = f(self);
        if begun
            && let Some(conn) = &self.conn
            && conn.execute_batch("COMMIT").is_err()
        {
            let _ = conn.execute_batch("ROLLBACK");
        }
        out
    }

    /// Appends an opt-in local typing sample (never called during `secure_input`) for Colab
    /// training.
    pub fn record_typing_sample(&self, sample: &TypingSample, now_secs: u64) {
        if let Some(conn) = &self.conn
            && let Ok(mut stmt) = conn.prepare_cached(
                "INSERT INTO typing_samples (left_context, raw_keys, committed_surface, \
                 app_bundle_id, created_secs)
                 VALUES (?1, ?2, ?3, ?4, ?5)",
            )
        {
            let _ = stmt.execute(params![
                sample.left_context,
                sample.raw_keys,
                sample.committed_surface,
                sample.app_bundle_id,
                i64::try_from(now_secs).unwrap_or(0)
            ]);
        }
    }

    /// Exports all locally stored typing samples for Colab `LoRA` training.
    ///
    /// # Errors
    ///
    /// Returns [`LexiconError::Sqlite`] if querying `typing_samples` fails.
    pub fn export_typing_samples(&self) -> Result<Vec<TypingSample>, LexiconError> {
        let Some(conn) = &self.conn else {
            return Ok(Vec::new());
        };
        let mut stmt = conn.prepare(
            "SELECT left_context, raw_keys, committed_surface, app_bundle_id
             FROM typing_samples ORDER BY id ASC",
        )?;
        let mut rows = stmt.query([])?;
        let mut out = Vec::new();
        while let Some(row) = rows.next()? {
            out.push(TypingSample {
                left_context: row.get(0)?,
                raw_keys: row.get(1)?,
                committed_surface: row.get(2)?,
                app_bundle_id: row.get(3)?,
            });
        }
        Ok(out)
    }

    /// Reads chronological `(TypingSample, created_secs)` rows directly from a local `SQLite`
    /// database in strict read-only mode so live WAL writers are never disturbed.
    ///
    /// # Errors
    ///
    /// Returns [`LexiconError::Sqlite`] if opening or querying the database fails.
    pub fn export_typing_samples_readonly(
        db_path: &Path,
    ) -> Result<Vec<(TypingSample, u64)>, LexiconError> {
        let conn = Connection::open_with_flags(
            db_path,
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        let mut stmt = conn.prepare(
            "SELECT left_context, raw_keys, committed_surface, app_bundle_id, created_secs
             FROM typing_samples ORDER BY created_secs ASC, id ASC",
        )?;
        let mut rows = stmt.query([])?;
        let mut out = Vec::new();
        while let Some(row) = rows.next()? {
            let created_raw: i64 = row.get(4)?;
            out.push((
                TypingSample {
                    left_context: row.get(0)?,
                    raw_keys: row.get(1)?,
                    committed_surface: row.get(2)?,
                    app_bundle_id: row.get(3)?,
                },
                u64::try_from(created_raw).unwrap_or(0),
            ));
        }
        Ok(out)
    }

    /// Persists a voice flight-recorder debug row into `voice_debug_log` (auto-pruned to latest
    /// `2,000` rows) and returns the inserted `row_id`.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_wrap)]
    pub fn record_voice_debug_event(
        &self,
        created_ms: u64,
        app_bundle_id: &str,
        stop_reason: &str,
        audio_ms: u64,
        pass1_ms: u64,
        pass2_ms: u64,
        pass1_draft: &str,
        rag_terms: &str,
        prev_commit: &str,
        pass2_raw: &str,
        final_text: &str,
        noop_guarded: bool,
        wav_path: &str,
        app_version: &str,
        model_version: &str,
        stage_trace: &str,
    ) -> i64 {
        let Some(conn) = &self.conn else {
            return 0;
        };
        let res = conn.execute(
            "INSERT INTO voice_debug_log (
                 created_ms, app_bundle_id, stop_reason, audio_ms, pass1_ms, pass2_ms,
                 pass1_draft, rag_terms, prev_commit, pass2_raw, final_text, noop_guarded,
                 wav_path, app_version, model_version, stage_trace
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16)",
            params![
                created_ms as i64,
                app_bundle_id,
                stop_reason,
                audio_ms as i64,
                pass1_ms as i64,
                pass2_ms as i64,
                pass1_draft,
                rag_terms,
                prev_commit,
                pass2_raw,
                final_text,
                i64::from(noop_guarded),
                wav_path,
                app_version,
                model_version,
                stage_trace,
            ],
        );
        if res.is_err() {
            return 0;
        }
        let row_id = conn.last_insert_rowid();
        if row_id % 128 == 0 {
            let _ = conn.execute(
                "DELETE FROM voice_debug_log WHERE id <= (SELECT MAX(id) - 2000 FROM \
                 voice_debug_log)",
                [],
            );
        }
        row_id
    }

    /// Appends a unified millisecond-precision input timeline event (`keyboard`, `voice`,
    /// `keyboard_repair`, `voice_repair`) to `input_timeline` (auto-pruned to latest `10,000` rows)
    /// for offline quality scoring and cross-modal edit-feedback summarization.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_wrap)]
    pub fn record_timeline_event(
        &self,
        created_ms: u64,
        modality: &str,
        app_bundle_id: &str,
        text: &str,
        diff_old: &str,
        diff_new: &str,
        voice_log_id: i64,
    ) {
        let Some(conn) = &self.conn else {
            return;
        };
        if let Ok(mut stmt) = conn.prepare_cached(
            "INSERT INTO input_timeline (
                 created_ms, modality, app_bundle_id, text, diff_old, diff_new, voice_log_id
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
        ) && stmt
            .execute(params![
                created_ms as i64,
                modality,
                app_bundle_id,
                text,
                diff_old,
                diff_new,
                voice_log_id,
            ])
            .is_ok()
            && conn.last_insert_rowid() % 128 == 0
        {
            let _ = conn.execute(
                "DELETE FROM input_timeline WHERE id <= (SELECT MAX(id) - 10000 FROM \
                 input_timeline)",
                [],
            );
        }
    }

    /// Releases SQLite page cache and runs a passive WAL checkpoint to stay within iOS keyboard
    /// extension Jetsam memory limits.
    pub fn trim_memory(&self) {
        if let Some(conn) = &self.conn {
            let _ = conn.execute_batch(
                "PRAGMA cache_size = -1024;
                 PRAGMA shrink_memory;
                 PRAGMA wal_checkpoint(PASSIVE);",
            );
        }
    }

    /// Clears all learned personal word habits, negative feedback overrides, per-app affinities,
    /// and user bigrams from both RAM and `SQLite` WAL storage, stamping `cleared_before_epoch`
    /// with the current Unix epoch so older peer snapshots never resurrect cleared items.
    pub fn clear_all(&mut self) {
        let now_secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        self.clear_all_at(now_secs);
    }

    /// Clears all learned personal word habits, negative feedback overrides, per-app affinities,
    /// and user bigrams while stamping `cleared_before_epoch` to at least `clear_epoch_secs`.
    pub fn clear_all_at(&mut self, clear_epoch_secs: u64) {
        self.habits.clear();
        self.custom_words.clear();
        self.custom_abbrevs.clear();
        self.reading_trie = Cedar::new();
        self.negative_overrides.clear();
        self.app_affinity.clear();
        self.user_bigrams.clear();
        self.consolidated_entities.clear();
        self.suppressed_surfaces.clear();
        self.last_consolidation_secs = 0;
        self.personal_confusions.clear();
        self.personal_reranker = PersonalRerankerWeights::default();
        self.last_evolution_secs = 0;
        self.cleared_before_epoch = self.cleared_before_epoch.max(clear_epoch_secs);
        if let Some(conn) = &self.conn {
            let _ = conn.execute_batch(
                "DELETE FROM user_habits;
                 DELETE FROM negative_feedback;
                 DELETE FROM app_affinity;
                 DELETE FROM user_bigrams;
                 DELETE FROM consolidated_entities;
                 DELETE FROM personal_confusion_map;
                 DELETE FROM personal_reranker_state;
                 DELETE FROM daily_evolution_reports;",
            );
            let _ = Self::persist_cleared_before(conn, self.cleared_before_epoch);
        }
    }

    pub(super) fn persist_cleared_before(
        conn: &Connection,
        epoch_secs: u64,
    ) -> rusqlite::Result<()> {
        conn.prepare_cached(
            "INSERT INTO sync_meta (key, value) VALUES ('cleared_before_epoch', ?1)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        )?
        .execute(params![epoch_secs.to_string()])?;
        Ok(())
    }

    /// Reloads personal language habits, bigrams, app affinities, and negative overrides from
    /// the backing `SQLite` database into RAM (used when another process such as `Chime.app`
    /// completes a `.chimesync` import into the shared App Group DB).
    ///
    /// # Errors
    ///
    /// Returns a [`rusqlite::Error`] if querying the backing `SQLite` database fails.
    pub fn reload_from_db(&mut self) -> rusqlite::Result<()> {
        let Some(conn) = self.conn.take() else {
            return Ok(());
        };
        let reload_res = self.load_tables_from_conn(&conn);
        self.conn = Some(conn);
        reload_res
    }
}
