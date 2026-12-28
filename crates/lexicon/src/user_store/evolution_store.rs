//! `RFC-121` nightly personalization storage, silent migration, personal confusion CRUD,
//! atomic snapshot rollback, timeline queries, and reranker training-pair construction.

use rusqlite::params;

use super::UserStore;
use crate::evolution::{
    DailyEvolutionReport, MinedImplicitEdit, PERSONALIZATION_SCHEMA_VERSION,
    PersonalConfusionEntry, PersonalRerankerWeights, RerankerTrainingPair, TimelineEventRecord,
    is_safe_confusion_pair, mine_implicit_edits, normalize_confusion_slip,
};

impl UserStore {
    /// implicit edits into `personal_confusion_map` once when upgrading an existing
    /// `user_store.db`.
    pub(super) fn migrate_personalization_silent(&mut self, now_secs: u64) -> usize {
        // Re-mine auto-discovered entries cleanly when upgrading schema version while preserving
        // any user-added `manual` mappings.
        if self.personalization_schema_ver > 0
            && self.personalization_schema_ver < PERSONALIZATION_SCHEMA_VERSION
        {
            self.personal_confusions.retain(|e| e.source == "manual");
            if let Some(conn) = &self.conn {
                let _ = conn.execute(
                    "DELETE FROM personal_confusion_map WHERE source != 'manual'",
                    [],
                );
            }
        }
        let events = self.timeline_events_since(0, 8_000);
        let negs = self.negative_feedback_entries();
        let mined = mine_implicit_edits(&events, &negs);
        let mut added = 0usize;
        for edit in mined {
            let ts = if edit.timestamp_secs > 0 {
                edit.timestamp_secs
            } else {
                now_secs
            };
            if self.upsert_personal_confusion(
                &edit.slip,
                &edit.canonical,
                &edit.app_bundle_id,
                &edit.source,
                ts,
                edit.confirm_weight,
            ) {
                added += 1;
            }
        }
        self.personalization_schema_ver = PERSONALIZATION_SCHEMA_VERSION;
        if let Some(conn) = &self.conn {
            let _ = conn.execute(
                "INSERT INTO sync_meta (key, value) VALUES ('personalization_schema_version', ?1)
                 ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                params![PERSONALIZATION_SCHEMA_VERSION.to_string()],
            );
        }
        added
    }

    /// Returns all persisted personal acoustic/spelling confusion entries (enabled & disabled).
    #[must_use]
    pub fn personal_confusions(&self) -> &[PersonalConfusionEntry] {
        &self.personal_confusions
    }

    /// Returns only currently enabled personal confusion entries sorted by confirmation &
    /// confidence.
    #[must_use]
    pub fn active_personal_confusions(&self) -> Vec<PersonalConfusionEntry> {
        self.personal_confusions
            .iter()
            .filter(|e| e.enabled)
            .cloned()
            .collect()
    }

    /// Returns the active lightweight personal keyboard reranker weights (`< 50 KB`).
    #[must_use]
    pub const fn personal_reranker(&self) -> &PersonalRerankerWeights {
        &self.personal_reranker
    }

    /// Returns the Unix timestamp (seconds) of the last nightly personalization evolution pass.
    #[must_use]
    pub const fn last_evolution_secs(&self) -> u64 {
        self.last_evolution_secs
    }

    /// Inserts or increments confirmation count for a personal confusion mapping
    /// (`slip_raw -> canonical`). Returns `true` when a **new** mapping was inserted (`false` if
    /// rejected or an existing entry was incremented).
    #[allow(clippy::cast_precision_loss)]
    pub fn upsert_personal_confusion(
        &mut self,
        slip_raw: &str,
        canonical: &str,
        context_tag: &str,
        source: &str,
        now_secs: u64,
        delta_confirm: u32,
    ) -> bool {
        if !is_safe_confusion_pair(slip_raw, canonical) {
            return false;
        }
        let slip_norm = normalize_confusion_slip(slip_raw);
        let canon = canonical.trim().to_string();
        let delta = delta_confirm.max(1);

        let is_new;
        let updated_entry = if let Some(existing) = self
            .personal_confusions
            .iter_mut()
            .find(|e| e.slip_norm == slip_norm)
        {
            is_new = false;
            if existing.canonical == canon {
                existing.confirm_count = existing.confirm_count.saturating_add(delta);
            } else {
                // User explicitly changed the canonical target for this slip: reset to new target.
                existing.canonical.clone_from(&canon);
                existing.confirm_count = delta;
            }
            existing.slip_raw = slip_raw.trim().to_string();
            existing.confidence = (0.55 + 0.15 * (existing.confirm_count as f32)).min(0.99);
            existing.last_seen_secs = existing.last_seen_secs.max(now_secs);
            if !context_tag.is_empty() && !existing.context_tags.contains(context_tag) {
                if !existing.context_tags.is_empty() {
                    existing.context_tags.push(',');
                }
                existing.context_tags.push_str(context_tag);
            }
            if !source.is_empty() {
                existing.source = source.to_string();
            }
            existing.clone()
        } else {
            is_new = true;
            let entry = PersonalConfusionEntry {
                slip_norm: slip_norm.clone(),
                slip_raw: slip_raw.trim().to_string(),
                canonical: canon,
                context_tags: context_tag.to_string(),
                confirm_count: delta,
                confidence: (0.55 + 0.15 * (delta as f32)).min(0.99),
                source: source.to_string(),
                last_seen_secs: now_secs,
                enabled: true,
            };
            self.personal_confusions.push(entry.clone());
            entry
        };

        self.personal_confusions.sort_by(|a, b| {
            b.confirm_count
                .cmp(&a.confirm_count)
                .then_with(|| b.confidence.total_cmp(&a.confidence))
                .then_with(|| a.slip_norm.cmp(&b.slip_norm))
        });

        if let Some(conn) = &self.conn {
            let _ = conn.execute(
                "INSERT INTO personal_confusion_map (
                     slip_norm, slip_raw, canonical, context_tags, confirm_count,
                     confidence, source, last_seen_secs, enabled
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
                 ON CONFLICT(slip_norm) DO UPDATE SET
                     slip_raw = excluded.slip_raw,
                     canonical = excluded.canonical,
                     context_tags = excluded.context_tags,
                     confirm_count = excluded.confirm_count,
                     confidence = excluded.confidence,
                     source = excluded.source,
                     last_seen_secs = excluded.last_seen_secs,
                     enabled = excluded.enabled",
                params![
                    updated_entry.slip_norm,
                    updated_entry.slip_raw,
                    updated_entry.canonical,
                    updated_entry.context_tags,
                    updated_entry.confirm_count,
                    updated_entry.confidence,
                    updated_entry.source,
                    i64::try_from(updated_entry.last_seen_secs).unwrap_or(i64::MAX),
                    i64::from(updated_entry.enabled),
                ],
            );
        }
        is_new
    }

    /// Enables or disables one personal confusion entry by normalized or raw slip string.
    pub fn set_personal_confusion_enabled(&mut self, slip: &str, enabled: bool) -> bool {
        let key = normalize_confusion_slip(slip);
        let Some(entry) = self
            .personal_confusions
            .iter_mut()
            .find(|e| e.slip_norm == key)
        else {
            return false;
        };
        entry.enabled = enabled;
        if let Some(conn) = &self.conn {
            let _ = conn.execute(
                "UPDATE personal_confusion_map SET enabled = ?1 WHERE slip_norm = ?2",
                params![i64::from(enabled), key],
            );
        }
        true
    }

    /// Permanently deletes one personal confusion entry by normalized or raw slip string.
    pub fn delete_personal_confusion(&mut self, slip: &str) -> bool {
        let key = normalize_confusion_slip(slip);
        let before = self.personal_confusions.len();
        self.personal_confusions.retain(|e| e.slip_norm != key);
        if self.personal_confusions.len() == before {
            return false;
        }
        if let Some(conn) = &self.conn {
            let _ = conn.execute(
                "DELETE FROM personal_confusion_map WHERE slip_norm = ?1",
                params![key],
            );
        }
        true
    }

    /// Persists a pre-promotion snapshot of the current confusion map & reranker weights so the
    /// user can roll back the most recent nightly evolution in one click.
    pub fn snapshot_personalization_before_promotion(&self, now_secs: u64) {
        let Some(conn) = &self.conn else {
            return;
        };
        let ts = i64::try_from(now_secs).unwrap_or(i64::MAX);
        if let Ok(conf_json) = serde_json::to_string(&self.personal_confusions) {
            let _ = conn.execute(
                "INSERT INTO personal_reranker_state (key, value_json, updated_secs)
                 VALUES ('confusions_prev', ?1, ?2)
                 ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_secs = \
                 excluded.updated_secs",
                params![conf_json, ts],
            );
        }
        if let Ok(rr_json) = serde_json::to_string(&self.personal_reranker) {
            let _ = conn.execute(
                "INSERT INTO personal_reranker_state (key, value_json, updated_secs)
                 VALUES ('reranker_prev', ?1, ?2)
                 ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_secs = \
                 excluded.updated_secs",
                params![rr_json, ts],
            );
        }
    }

    /// Atomically promotes a new [`PersonalRerankerWeights`] as active after backing up the prior
    /// active weights into `reranker_prev`.
    pub fn save_personal_reranker(&mut self, weights: PersonalRerankerWeights, now_secs: u64) {
        let ts = i64::try_from(now_secs).unwrap_or(i64::MAX);
        if let Some(conn) = &self.conn {
            if let Ok(prev_json) = serde_json::to_string(&self.personal_reranker) {
                let _ = conn.execute(
                    "INSERT INTO personal_reranker_state (key, value_json, updated_secs)
                     VALUES ('reranker_prev', ?1, ?2)
                     ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_secs \
                     = excluded.updated_secs",
                    params![prev_json, ts],
                );
            }
            if let Ok(active_json) = serde_json::to_string(&weights) {
                let _ = conn.execute(
                    "INSERT INTO personal_reranker_state (key, value_json, updated_secs)
                     VALUES ('reranker_active', ?1, ?2)
                     ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_secs \
                     = excluded.updated_secs",
                    params![active_json, ts],
                );
            }
        }
        self.personal_reranker = weights;
    }

    /// Rolls back `personal_confusion_map` and `personal_reranker` to the previous pre-promotion
    /// snapshot (`confusions_prev` / `reranker_prev`). Returns `true` if a snapshot existed.
    pub fn rollback_personalization_snapshot(&mut self) -> bool {
        let Some(conn) = &self.conn else {
            return false;
        };
        let mut restored = false;

        if let Ok(raw) = conn.query_row(
            "SELECT value_json FROM personal_reranker_state WHERE key = 'reranker_prev'",
            [],
            |r| r.get::<_, String>(0),
        ) && let Ok(prev_rr) = serde_json::from_str::<PersonalRerankerWeights>(&raw)
        {
            self.personal_reranker = prev_rr;
            let _ = conn.execute(
                "INSERT INTO personal_reranker_state (key, value_json, updated_secs)
                 VALUES ('reranker_active', ?1, 0)
                 ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json",
                params![raw],
            );
            restored = true;
        }

        if let Ok(raw) = conn.query_row(
            "SELECT value_json FROM personal_reranker_state WHERE key = 'confusions_prev'",
            [],
            |r| r.get::<_, String>(0),
        ) && let Ok(prev_confs) = serde_json::from_str::<Vec<PersonalConfusionEntry>>(&raw)
        {
            let _ = conn.execute("DELETE FROM personal_confusion_map", []);
            for entry in &prev_confs {
                let _ = conn.execute(
                    "INSERT OR REPLACE INTO personal_confusion_map (
                         slip_norm, slip_raw, canonical, context_tags, confirm_count,
                         confidence, source, last_seen_secs, enabled
                     ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                    params![
                        entry.slip_norm,
                        entry.slip_raw,
                        entry.canonical,
                        entry.context_tags,
                        entry.confirm_count,
                        entry.confidence,
                        entry.source,
                        i64::try_from(entry.last_seen_secs).unwrap_or(i64::MAX),
                        i64::from(entry.enabled),
                    ],
                );
            }
            self.personal_confusions = prev_confs;
            restored = true;
        }
        restored
    }

    /// Resets all `RFC-121` personal evolution artifacts (confusion map, personal reranker head,
    /// daily evolution reports) without wiping basic keyboard typing habits.
    pub fn reset_personalization(&mut self) {
        self.personal_confusions.clear();
        self.personal_reranker = PersonalRerankerWeights::default();
        self.last_evolution_secs = 0;
        if let Some(conn) = &self.conn {
            let _ = conn.execute_batch(
                "DELETE FROM personal_confusion_map;
                 DELETE FROM personal_reranker_state;
                 DELETE FROM daily_evolution_reports;
                 DELETE FROM sync_meta WHERE key = 'last_nightly_evolution_secs';",
            );
        }
    }

    /// Records a completed [`DailyEvolutionReport`] into `daily_evolution_reports` and updates
    /// `last_nightly_evolution_secs` in `sync_meta`.
    pub fn record_daily_evolution_report(&mut self, report: &DailyEvolutionReport) {
        self.last_evolution_secs = report.created_secs;
        let Some(conn) = &self.conn else {
            return;
        };
        if let Ok(json) = serde_json::to_string(report) {
            let _ = conn.execute(
                "INSERT INTO daily_evolution_reports (
                     created_secs, day_key, mined_edits, new_entities, confusion_added,
                     confusion_confirmed, reranker_trained, lora_trained, canary_passed,
                     personal_gain, summary_json
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
                params![
                    i64::try_from(report.created_secs).unwrap_or(i64::MAX),
                    report.day_key,
                    i64::try_from(report.mined_edits).unwrap_or(i64::MAX),
                    i64::try_from(report.new_entities).unwrap_or(i64::MAX),
                    i64::try_from(report.confusion_added).unwrap_or(i64::MAX),
                    i64::try_from(report.confusion_confirmed).unwrap_or(i64::MAX),
                    i64::from(report.reranker_trained),
                    i64::from(report.lora_trained),
                    i64::from(report.canary_passed),
                    report.personal_gain,
                    json,
                ],
            );
        }
        let _ = conn.execute(
            "INSERT INTO sync_meta (key, value) VALUES ('last_nightly_evolution_secs', ?1)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![report.created_secs.to_string()],
        );
    }

    /// Returns the most recent `limit` [`DailyEvolutionReport`] entries (newest first).
    #[must_use]
    pub fn recent_evolution_reports(&self, limit: usize) -> Vec<DailyEvolutionReport> {
        let Some(conn) = &self.conn else {
            return Vec::new();
        };
        let lim = i64::try_from(limit.clamp(1, 90)).unwrap_or(14);
        let mut out = Vec::new();
        if let Ok(mut stmt) = conn.prepare(
            "SELECT summary_json FROM daily_evolution_reports ORDER BY created_secs DESC, id DESC \
             LIMIT ?1",
        ) && let Ok(mut rows) = stmt.query(params![lim])
        {
            while let Ok(Some(row)) = rows.next() {
                if let Ok(raw) = row.get::<_, String>(0)
                    && let Ok(rep) = serde_json::from_str::<DailyEvolutionReport>(&raw)
                {
                    out.push(rep);
                }
            }
        }
        out
    }

    /// Reads chronological `input_timeline` rows since `since_ms` (ascending order for cross-modal
    /// sliding-window alignment).
    #[must_use]
    pub fn timeline_events_since(&self, since_ms: i64, limit: usize) -> Vec<TimelineEventRecord> {
        let Some(conn) = &self.conn else {
            return Vec::new();
        };
        let lim = i64::try_from(limit.clamp(1, 20_000)).unwrap_or(4_000);
        let mut out = Vec::new();
        if let Ok(mut stmt) = conn.prepare(
            "SELECT id, created_ms, modality, app_bundle_id, text, diff_old, diff_new, \
             voice_log_id
             FROM input_timeline
             WHERE created_ms >= ?1
             ORDER BY created_ms ASC, id ASC
             LIMIT ?2",
        ) && let Ok(mut rows) = stmt.query(params![since_ms, lim])
        {
            while let Ok(Some(row)) = rows.next() {
                if let (
                    Ok(id),
                    Ok(created_ms),
                    Ok(modality),
                    Ok(app_bundle_id),
                    Ok(text),
                    Ok(diff_old),
                    Ok(diff_new),
                    Ok(voice_log_id),
                ) = (
                    row.get(0),
                    row.get(1),
                    row.get(2),
                    row.get(3),
                    row.get(4),
                    row.get(5),
                    row.get(6),
                    row.get(7),
                ) {
                    out.push(TimelineEventRecord {
                        id,
                        created_ms,
                        modality,
                        app_bundle_id,
                        text,
                        diff_old,
                        diff_new,
                        voice_log_id,
                    });
                }
            }
        }
        out
    }

    /// Exports `(reading, rejected_surface, preferred_surface, count)` from in-memory negative
    /// overrides for offline implicit edit mining and reranker training.
    #[must_use]
    pub fn negative_feedback_entries(&self) -> Vec<(String, String, String, u32)> {
        let mut out = Vec::new();
        for (reading, entries) in &self.negative_overrides {
            for (rej, pref, count) in entries {
                out.push((reading.clone(), rej.clone(), pref.clone(), *count));
            }
        }
        out
    }

    /// Mines implicit edits from `input_timeline` (since `since_ms`) and `negative_feedback`.
    #[must_use]
    pub fn mine_implicit_edits_since(&self, since_ms: i64, limit: usize) -> Vec<MinedImplicitEdit> {
        let events = self.timeline_events_since(since_ms, limit);
        let negs = self.negative_feedback_entries();
        mine_implicit_edits(&events, &negs)
    }

    /// Builds pairwise keyboard reranker training samples from `negative_feedback` and recent
    /// `typing_samples`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn build_reranker_training_pairs(&self, max_samples: usize) -> Vec<RerankerTrainingPair> {
        let mut pairs = Vec::new();
        for (reading, rej, pref, count) in self.negative_feedback_entries() {
            // Skip low-count isolated contextual rejections when the rejected surface is an
            // established high-frequency personal habit (e.g. `部署` 30 commits vs 1 contextual
            // pick of `步数`), so the linear reranker never learns a permanent negative reading
            // bias against everyday words.
            let rej_commits = self
                .habits
                .get(&(reading.as_str(), rej.as_str()) as &dyn crate::user_store::PairKeyRef)
                .map_or(0, |h| h.commit_count);
            let pref_commits = self
                .habits
                .get(&(reading.as_str(), pref.as_str()) as &dyn crate::user_store::PairKeyRef)
                .map_or(0, |h| h.commit_count);
            if count < 3 && rej_commits >= 5 && rej_commits > pref_commits.saturating_mul(2) {
                continue;
            }
            pairs.push(RerankerTrainingPair {
                reading,
                app_bundle_id: String::new(),
                chosen_surface: pref,
                rejected_surface: rej,
                weight: (count as f32).clamp(1.0, 4.0),
            });
        }
        if let Ok(samples) = self.export_typing_samples() {
            for s in samples.into_iter().rev().take(max_samples) {
                if !s.raw_keys.is_empty() && !s.committed_surface.is_empty() {
                    pairs.push(RerankerTrainingPair {
                        reading: s.raw_keys.to_ascii_lowercase(),
                        app_bundle_id: s.app_bundle_id,
                        chosen_surface: s.committed_surface,
                        rejected_surface: String::new(),
                        weight: 1.0,
                    });
                }
            }
        }
        pairs
    }
}
