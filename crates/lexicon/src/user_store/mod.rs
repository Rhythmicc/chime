//! Adaptive user lexicon backed by an in-memory fast cache (`Cedar` prefix trie + hash maps)
//! and durable `SQLite` (`WAL` mode) persistence for habits, per-App affinity, and negative
//! feedback.

mod consolidation;
mod evolution_store;
mod sqlite;
mod sync;
#[cfg(test)]
mod tests;
mod types;

use std::collections::{HashMap, HashSet};

use cedarwood::Cedar;
use pinyin::ToPinyinMulti;
use rusqlite::{Connection, params};
use smallvec::SmallVec;

pub use self::types::{
    ConsolidatedEntity, ENTITY_CONSOLIDATION_INTERVAL_SECS, ENTITY_CONSOLIDATION_VERSION,
    EntityConsolidationReport, PersonalCandidateAuthority, TypingSample, UserHabit,
    UserSyncAppAffinity, UserSyncBigram, UserSyncHabit, UserSyncImportReport,
    UserSyncNegativeFeedback, UserSyncSnapshot, is_personal_entity_particle,
};
use crate::{
    PairKey, PairKeyRef,
    evolution::{PersonalConfusionEntry, PersonalRerankerWeights},
};

/// Online user adaptation store with zero-blocking RAM reads and `SQLite` WAL write-through.
pub struct UserStore {
    /// `(normalized_reading, surface) -> UserHabit` (zero-allocation borrowed lookups).
    habits: HashMap<PairKey, UserHabit>,
    /// Fast dynamic prefix Double-Array Trie (`cedarwood`) of custom user readings.
    custom_words: HashMap<String, Vec<(String, f32)>>,
    /// Derived in-memory initialism (`简拼`) index over learned CJK habits (`skeleton ->
    /// Vec<(source_reading, surface, weight)>`, e.g. `"lyd"`, `"zxs"`, `"zhxs"`).
    custom_abbrevs: HashMap<String, Vec<(String, String, f32)>>,
    reading_trie: Cedar,
    /// Backspace negative feedback indexed by `normalized_reading` for O(1) lookup in
    /// [`Self::score_boost`]: `reading -> Vec<(rejected_surface, preferred_surface, count)>`.
    negative_overrides: HashMap<String, Vec<(String, String, u32)>>,
    /// Per-App word affinity: `(app_bundle_id, surface) -> count` (zero-allocation borrowed
    /// lookups).
    app_affinity: HashMap<PairKey, u32>,
    /// Online user contextual transitions: `prev_surface -> Vec<(next_surface, count,
    /// last_used_secs)>`.
    user_bigrams: HashMap<String, Vec<(String, u32, u64)>>,
    /// Tombstone watermark (Unix epoch seconds) from the latest clear or peer sync.
    cleared_before_epoch: u64,
    /// Verified personal entities distilled by daily local consolidation (`clade:RFC-119`),
    /// sorted by descending `confidence` (active entries only).
    consolidated_entities: Vec<ConsolidatedEntity>,
    /// Lowercase / exact surfaces explicitly rejected by `negative_feedback` or manual repairs.
    suppressed_surfaces: HashSet<String>,
    /// Unix epoch seconds of the most recent local entity consolidation pass.
    last_consolidation_secs: u64,
    /// Persisted entity consolidation migration version (`sync_meta`).
    consolidation_schema_ver: u32,
    /// Verified personal acoustic/spelling confusion mappings (`clade:RFC-121`).
    personal_confusions: Vec<PersonalConfusionEntry>,
    /// Compact L2-anchored personal keyboard reranker weights (`clade:RFC-121`).
    personal_reranker: PersonalRerankerWeights,
    /// Unix epoch seconds of the most recent nightly personalization evolution run.
    last_evolution_secs: u64,
    /// Persisted `RFC-121` personalization schema migration version (`sync_meta`).
    personalization_schema_ver: u32,
    /// Optional durable `SQLite` WAL connection.
    conn: Option<Connection>,
}

impl std::fmt::Debug for UserStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UserStore")
            .field("habits_len", &self.habits.len())
            .field("negative_overrides_len", &self.negative_overrides.len())
            .field("app_affinity_len", &self.app_affinity.len())
            .field(
                "consolidated_entities_len",
                &self.consolidated_entities.len(),
            )
            .field("suppressed_surfaces_len", &self.suppressed_surfaces.len())
            .field("personal_confusions_len", &self.personal_confusions.len())
            .field(
                "personal_reranker_pairs",
                &self.personal_reranker.train_pairs,
            )
            .field("cleared_before_epoch", &self.cleared_before_epoch)
            .field("persistent", &self.conn.is_some())
            .finish_non_exhaustive()
    }
}

impl Default for UserStore {
    fn default() -> Self {
        Self::new()
    }
}

impl UserStore {
    /// Creates an in-memory user adaptation store.
    #[must_use]
    pub fn new() -> Self {
        Self {
            habits: HashMap::new(),
            custom_words: HashMap::new(),
            custom_abbrevs: HashMap::new(),
            reading_trie: Cedar::new(),
            negative_overrides: HashMap::new(),
            app_affinity: HashMap::new(),
            user_bigrams: HashMap::new(),
            cleared_before_epoch: 0,
            consolidated_entities: Vec::new(),
            suppressed_surfaces: HashSet::new(),
            last_consolidation_secs: 0,
            consolidation_schema_ver: 0,
            personal_confusions: Vec::new(),
            personal_reranker: PersonalRerankerWeights::default(),
            last_evolution_secs: 0,
            personalization_schema_ver: 0,
            conn: None,
        }
    }

    pub(super) fn upsert_negative_override_ram(
        &mut self,
        reading: &str,
        rejected: &str,
        preferred: &str,
        value: u32,
        increment: bool,
    ) -> u32 {
        let bucket = self
            .negative_overrides
            .entry(reading.to_string())
            .or_default();
        if let Some(existing) = bucket
            .iter_mut()
            .find(|(rej, pref, _)| rej == rejected && pref == preferred)
        {
            if increment {
                existing.2 = existing.2.saturating_add(value);
            } else {
                existing.2 = existing.2.max(value);
            }
            existing.2
        } else {
            bucket.push((rejected.to_string(), preferred.to_string(), value));
            value
        }
    }

    /// Records a positive commit (including custom user-composed phrases!) and persists to `SQLite`
    /// WAL.
    pub fn record_commit(
        &mut self,
        reading: &str,
        surface: &str,
        app_bundle_id: &str,
        now_secs: u64,
    ) {
        if reading.is_empty() || surface.is_empty() {
            return;
        }
        let (new_weight, new_count) = if let Some(entry) =
            self.habits.get_mut(&(reading, surface) as &dyn PairKeyRef)
        {
            let decayed = Self::decay_weight(entry.weight, entry.last_used_epoch_secs, now_secs);
            entry.weight = decayed + 1.0;
            entry.last_used_epoch_secs = now_secs;
            entry.commit_count = entry.commit_count.saturating_add(1);
            (entry.weight, entry.commit_count)
        } else {
            self.habits.insert(
                PairKey(reading.to_string(), surface.to_string()),
                UserHabit {
                    weight: 1.0,
                    last_used_epoch_secs: now_secs,
                    commit_count: 1,
                },
            );
            (1.0, 1)
        };

        self.index_custom_phrase(reading, surface, new_weight);

        let app_count = if app_bundle_id.is_empty() {
            0
        } else if let Some(c) = self
            .app_affinity
            .get_mut(&(app_bundle_id, surface) as &dyn PairKeyRef)
        {
            *c = c.saturating_add(1);
            *c
        } else {
            self.app_affinity
                .insert(PairKey(app_bundle_id.to_string(), surface.to_string()), 1);
            1
        };

        if let Some(conn) = &self.conn {
            if let Ok(mut stmt) = conn.prepare_cached(
                "INSERT INTO user_habits (reading, surface, weight, last_used_secs, commit_count)
                 VALUES (?1, ?2, ?3, ?4, ?5)
                 ON CONFLICT(reading, surface) DO UPDATE SET
                   weight = excluded.weight,
                   last_used_secs = excluded.last_used_secs,
                   commit_count = excluded.commit_count",
            ) {
                let _ = stmt.execute(params![
                    reading,
                    surface,
                    new_weight,
                    i64::try_from(now_secs).unwrap_or(0),
                    i64::try_from(new_count).unwrap_or(1)
                ]);
            }
            if app_count > 0
                && let Ok(mut stmt) = conn.prepare_cached(
                    "INSERT INTO app_affinity (app_bundle_id, surface, count)
                     VALUES (?1, ?2, ?3)
                     ON CONFLICT(app_bundle_id, surface) DO UPDATE SET count = excluded.count",
                )
            {
                let _ = stmt.execute(params![app_bundle_id, surface, app_count]);
            }
        }
    }

    /// Reverts an accidental auto-commit when the user immediately presses Backspace after Space,
    /// preventing mis-segmented Top-1 commits (`过成中`, `最和是`) from polluting `user_habits`!
    pub fn revert_commit(&mut self, reading: &str, surface: &str) {
        self.revert_commit_for_app(reading, surface, "");
    }

    /// Full lifecycle-symmetric revert of a commit across `user_habits`, `custom_words`, and
    /// `app_affinity` (both RAM caches and `SQLite` WAL), leaving zero ghost entries.
    pub fn revert_commit_for_app(&mut self, reading: &str, surface: &str, app_bundle_id: &str) {
        if reading.is_empty() || surface.is_empty() {
            return;
        }
        let mut should_remove = false;
        let mut updated_weight = 0.0_f32;
        let mut updated_count = 0_u64;

        if let Some(entry) = self.habits.get_mut(&(reading, surface) as &dyn PairKeyRef) {
            entry.commit_count = entry.commit_count.saturating_sub(1);
            entry.weight = (entry.weight - 1.0).max(0.0);
            if entry.commit_count == 0 || entry.weight <= 0.05 {
                should_remove = true;
            } else {
                updated_weight = entry.weight;
                updated_count = entry.commit_count;
            }
        } else {
            return;
        }

        if should_remove {
            self.habits.remove(&(reading, surface) as &dyn PairKeyRef);
            if let Some(list) = self.custom_words.get_mut(reading) {
                list.retain(|(s, _)| s != surface);
            }
            self.remove_custom_abbrev(reading, surface);
            if let Some(conn) = &self.conn
                && let Ok(mut stmt) = conn
                    .prepare_cached("DELETE FROM user_habits WHERE reading = ?1 AND surface = ?2")
            {
                let _ = stmt.execute(params![reading, surface]);
            }
        } else {
            self.index_custom_phrase(reading, surface, updated_weight);
            if let Some(conn) = &self.conn
                && let Ok(mut stmt) = conn.prepare_cached(
                    "UPDATE user_habits SET weight = ?3, commit_count = ?4
                     WHERE reading = ?1 AND surface = ?2",
                )
            {
                let _ = stmt.execute(params![
                    reading,
                    surface,
                    updated_weight,
                    i64::try_from(updated_count).unwrap_or(1)
                ]);
            }
        }

        if !app_bundle_id.is_empty() {
            let mut remove_affinity = false;
            let mut new_app_cnt = 0_u32;
            if let Some(c) = self
                .app_affinity
                .get_mut(&(app_bundle_id, surface) as &dyn PairKeyRef)
            {
                *c = c.saturating_sub(1);
                if *c == 0 {
                    remove_affinity = true;
                } else {
                    new_app_cnt = *c;
                }
            }
            if remove_affinity {
                self.app_affinity
                    .remove(&(app_bundle_id, surface) as &dyn PairKeyRef);
                if let Some(conn) = &self.conn
                    && let Ok(mut stmt) = conn.prepare_cached(
                        "DELETE FROM app_affinity WHERE app_bundle_id = ?1 AND surface = ?2",
                    )
                {
                    let _ = stmt.execute(params![app_bundle_id, surface]);
                }
            } else if new_app_cnt > 0
                && let Some(conn) = &self.conn
                && let Ok(mut stmt) = conn.prepare_cached(
                    "UPDATE app_affinity SET count = ?3 WHERE app_bundle_id = ?1 AND surface = ?2",
                )
            {
                let _ = stmt.execute(params![app_bundle_id, surface, new_app_cnt]);
            }
        }
    }

    /// Demotes or purges a misrecognized surface from `user_habits` when the user explicitly
    /// corrects it (`old_span -> new_span`), preventing ASR hallucinations or typos from
    /// self-poisoning future Pinyin or Voice context biasing.
    ///
    /// Symmetrically cleans `app_affinity` (in RAM and SQLite) alongside `user_habits` and
    /// `custom_words` so purged or demoted surfaces leave zero ghost affinity shards.
    pub fn demote_or_purge_misrecognition(&mut self, reading: &str, surface: &str) {
        if reading.is_empty() || surface.is_empty() {
            return;
        }
        let should_purge = self
            .habits
            .get(&(reading, surface) as &dyn PairKeyRef)
            .is_some_and(|h| h.commit_count <= 3 || h.weight <= 3.5);
        if should_purge {
            self.habits.remove(&(reading, surface) as &dyn PairKeyRef);
            if let Some(list) = self.custom_words.get_mut(reading) {
                list.retain(|(s, _)| s != surface);
            }
            self.remove_custom_abbrev(reading, surface);
            self.app_affinity.retain(|k, _| k.1 != surface);
            if let Some(bucket) = self.negative_overrides.get_mut(reading) {
                bucket.retain(|(_, pref, _)| pref != surface);
                if bucket.is_empty() {
                    self.negative_overrides.remove(reading);
                }
            }
            for list in self.user_bigrams.values_mut() {
                list.retain(|(next, _, _)| next != surface);
            }
            self.user_bigrams.retain(|_, list| !list.is_empty());
            if let Some(conn) = &self.conn {
                if let Ok(mut stmt) = conn
                    .prepare_cached("DELETE FROM user_habits WHERE reading = ?1 AND surface = ?2")
                {
                    let _ = stmt.execute(params![reading, surface]);
                }
                if let Ok(mut stmt) =
                    conn.prepare_cached("DELETE FROM app_affinity WHERE surface = ?1")
                {
                    let _ = stmt.execute(params![surface]);
                }
                if let Ok(mut stmt) = conn.prepare_cached(
                    "DELETE FROM negative_feedback WHERE reading = ?1 AND preferred_surface = ?2",
                ) {
                    let _ = stmt.execute(params![reading, surface]);
                }
                if let Ok(mut stmt) =
                    conn.prepare_cached("DELETE FROM user_bigrams WHERE next_surface = ?1")
                {
                    let _ = stmt.execute(params![surface]);
                }
            }
        } else {
            self.revert_commit(reading, surface);
            let mut updated_apps: Vec<(String, u32)> = Vec::new();
            let mut removed_apps: Vec<String> = Vec::new();
            for (k, count) in &mut self.app_affinity {
                if k.1 == surface {
                    *count = count.saturating_sub(1);
                    if *count == 0 {
                        removed_apps.push(k.0.clone());
                    } else {
                        updated_apps.push((k.0.clone(), *count));
                    }
                }
            }
            if !removed_apps.is_empty() {
                self.app_affinity.retain(|_, count| *count > 0);
            }
            if let Some(conn) = &self.conn {
                if !removed_apps.is_empty()
                    && let Ok(mut stmt) = conn.prepare_cached(
                        "DELETE FROM app_affinity WHERE app_bundle_id = ?1 AND surface = ?2",
                    )
                {
                    for app in &removed_apps {
                        let _ = stmt.execute(params![app, surface]);
                    }
                }
                if !updated_apps.is_empty()
                    && let Ok(mut stmt) = conn.prepare_cached(
                        "UPDATE app_affinity SET count = ?3 WHERE app_bundle_id = ?1 AND surface \
                         = ?2",
                    )
                {
                    for (app, cnt) in &updated_apps {
                        let _ = stmt.execute(params![app, surface, cnt]);
                    }
                }
            }
        }
    }

    /// Returns the observed commit count for `surface` inside `app_bundle_id` (`L2` scene memory).
    #[must_use]
    pub fn app_affinity_count(&self, app_bundle_id: &str, surface: &str) -> u32 {
        if app_bundle_id.is_empty() || surface.is_empty() {
            return 0;
        }
        self.app_affinity
            .get(&(app_bundle_id, surface) as &dyn PairKeyRef)
            .copied()
            .unwrap_or(0)
    }

    /// Records that the user rejected `rejected` and chose `preferred` for `reading`.
    ///
    /// Symmetric ping-pong neutralization: if the opposite direction `(preferred -> rejected)`
    /// already exists for `reading` (e.g. context-dependent peers like `同意 ⇄ 统一` or `上线 ⇄
    /// 上限`), cancel 1 count from the reverse entry instead of accumulating contradictory
    /// static overrides that fight neural contextual disambiguation.
    pub fn record_negative_feedback(&mut self, reading: &str, rejected: &str, preferred: &str) {
        if rejected == preferred || reading.is_empty() {
            return;
        }
        // Never permanently penalize single-character homophones (`写`/`些`, `的`/`地`, `是`/`时`,
        // `不`/`补`/`步`, `他`/`她`/`它`): choosing one over another is contextual, not a
        // lexicon error, and suppressing a common single char poisons future sentences.
        if rejected.chars().count() <= 1 && preferred.chars().count() <= 1 {
            return;
        }
        // Neutralize direct 2-cycles (`A -> B` vs `B -> A`) AND multi-hop cycles
        // (`部署 -> 步数 -> 部属 -> 部署`) symmetrically so contradictory contextual edits never
        // lock a reading into a permanent negative-feedback loop.
        if let Some(cycle_edges) = self.find_negative_feedback_cycle(reading, preferred, rejected) {
            for (edge_rej, edge_pref) in cycle_edges {
                self.decrement_negative_feedback_edge(reading, &edge_rej, &edge_pref);
            }
            return;
        }
        let updated = self.upsert_negative_override_ram(reading, rejected, preferred, 1, true);

        if let Some(conn) = &self.conn
            && let Ok(mut stmt) = conn.prepare_cached(
                "INSERT INTO negative_feedback (reading, rejected_surface, preferred_surface, \
                 count)
                 VALUES (?1, ?2, ?3, ?4)
                 ON CONFLICT(reading, rejected_surface, preferred_surface)
                 DO UPDATE SET count = excluded.count",
            )
        {
            let _ = stmt.execute(params![reading, rejected, preferred, updated]);
        }
    }

    /// Finds a shortest existing directed path `start ->* target` in `negative_overrides[reading]`
    /// (length `>= 1`, bounded to 4 hops). A non-empty result means adding `target -> start` would
    /// form a preference cycle (`A -> B -> A` or `A -> B -> C -> A`).
    fn find_negative_feedback_cycle(
        &self,
        reading: &str,
        start: &str,
        target: &str,
    ) -> Option<Vec<(String, String)>> {
        let bucket = self.negative_overrides.get(reading)?;
        if bucket.is_empty() {
            return None;
        }
        // Fast path: direct 2-cycle `(start -> target)`.
        if bucket
            .iter()
            .any(|(rej, pref, cnt)| *cnt > 0 && rej == start && pref == target)
        {
            return Some(vec![(start.to_string(), target.to_string())]);
        }
        // Bounded BFS (max 4 hops) for 3-cycles / 4-cycles such as `部署 -> 步数 -> 部属 -> 部署`.
        let mut queue: std::collections::VecDeque<(&str, Vec<(String, String)>)> =
            std::collections::VecDeque::new();
        let mut visited: std::collections::HashSet<&str> = std::collections::HashSet::new();
        visited.insert(start);
        queue.push_back((start, Vec::new()));
        while let Some((cur, path)) = queue.pop_front() {
            if path.len() >= 4 {
                continue;
            }
            for (rej, pref, cnt) in bucket {
                if *cnt == 0 || rej != cur {
                    continue;
                }
                let mut next_path = path.clone();
                next_path.push((rej.clone(), pref.clone()));
                if pref == target {
                    return Some(next_path);
                }
                if visited.insert(pref.as_str()) {
                    queue.push_back((pref.as_str(), next_path));
                }
            }
        }
        None
    }

    fn decrement_negative_feedback_edge(&mut self, reading: &str, rejected: &str, preferred: &str) {
        let Some(bucket) = self.negative_overrides.get_mut(reading) else {
            return;
        };
        let Some(pos) = bucket
            .iter()
            .position(|(rej, pref, _)| rej == rejected && pref == preferred)
        else {
            return;
        };
        let remaining = bucket[pos].2.saturating_sub(1);
        if remaining == 0 {
            bucket.remove(pos);
            if bucket.is_empty() {
                self.negative_overrides.remove(reading);
            }
            if let Some(conn) = &self.conn
                && let Ok(mut stmt) = conn.prepare_cached(
                    "DELETE FROM negative_feedback
                     WHERE reading = ?1 AND rejected_surface = ?2 AND preferred_surface = ?3",
                )
            {
                let _ = stmt.execute(params![reading, rejected, preferred]);
            }
        } else {
            bucket[pos].2 = remaining;
            if let Some(conn) = &self.conn
                && let Ok(mut stmt) = conn.prepare_cached(
                    "UPDATE negative_feedback SET count = ?4
                     WHERE reading = ?1 AND rejected_surface = ?2 AND preferred_surface = ?3",
                )
            {
                let _ = stmt.execute(params![reading, rejected, preferred, remaining]);
            }
        }
    }

    /// Looks up custom user-coined phrases matching exact `reading` via the `Cedar` trie.
    #[must_use]
    pub fn lookup_custom_phrases(&self, reading: &str) -> &[(String, f32)] {
        if self.reading_trie.exact_match_search(reading).is_some()
            && let Some(list) = self.custom_words.get(reading)
        {
            return list.as_slice();
        }
        &[]
    }

    /// Looks up user-learned CJK phrases whose derived initialism (`简拼`) matches `skeleton`,
    /// returning `(source_reading, surface, weight)` sorted by descending weight.
    #[must_use]
    pub fn lookup_custom_abbrevs(&self, skeleton: &str) -> &[(String, String, f32)] {
        self.custom_abbrevs.get(skeleton).map_or(&[], Vec::as_slice)
    }

    /// Records an online user transition `(prev_surface -> next_surface)` into RAM and `SQLite`
    /// WAL so personal collocations boost future decoding AND trigger `Tab` ghost completions!
    pub fn record_bigram(&mut self, prev_surface: &str, next_surface: &str, now_secs: u64) {
        let prev = prev_surface.trim();
        let next = next_surface.trim();
        if prev.is_empty() || next.is_empty() || prev.chars().count() > 16 {
            return;
        }
        let list = self.user_bigrams.entry(prev.to_string()).or_default();
        let updated_count = if let Some(existing) = list.iter_mut().find(|(n, _, _)| n == next) {
            existing.1 = existing.1.saturating_add(1);
            existing.2 = now_secs;
            existing.1
        } else {
            list.push((next.to_string(), 1, now_secs));
            1
        };
        list.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.2.cmp(&a.2)));

        if let Some(conn) = &self.conn
            && let Ok(mut stmt) = conn.prepare_cached(
                "INSERT INTO user_bigrams (prev_surface, next_surface, count, last_used_secs)
                 VALUES (?1, ?2, ?3, ?4)
                 ON CONFLICT(prev_surface, next_surface) DO UPDATE SET
                   count = excluded.count,
                   last_used_secs = excluded.last_used_secs",
            )
        {
            let _ = stmt.execute(params![
                prev,
                next,
                updated_count,
                i64::try_from(now_secs).unwrap_or(0)
            ]);
        }
    }

    /// Returns a contextual transition score boost learned from the user's own typing history.
    #[must_use]
    pub fn bigram_boost(&self, prev_surface: &str, next_surface: &str) -> f32 {
        let Some(list) = self.user_bigrams.get(prev_surface) else {
            return 0.0;
        };
        if let Some(&(_, count, _)) = list.iter().find(|(n, _, _)| n == next_surface) {
            #[allow(clippy::cast_precision_loss)]
            return 1.15 + (count as f32).ln() * 0.95;
        }
        0.0
    }

    /// Predicts a habitual next phrase for `Tab` ghost auto-completion once the user has typed
    /// `(prev -> next)` at least twice!
    #[must_use]
    pub fn predict_next_phrase(&self, left_context: &str) -> Option<String> {
        let trimmed = left_context.trim_end_matches(|c: char| {
            c.is_whitespace() || matches!(c, '，' | '。' | '！' | '？' | ',' | '.')
        });
        if trimmed.is_empty() {
            return None;
        }
        let mut tail_starts: SmallVec<[usize; 8]> = SmallVec::new();
        for (byte_idx, _) in trimmed.char_indices().rev().take(8) {
            tail_starts.push(byte_idx);
        }
        for &byte_idx in tail_starts.iter().skip(1).rev() {
            if let Some(list) = self.user_bigrams.get(&trimmed[byte_idx..])
                && let Some((next, count, _)) = list.first()
                && *count >= 2
                && next.chars().count() >= 2
            {
                return Some(next.clone());
            }
        }
        None
    }

    /// Returns personal authority signals for `(reading, surface)` at `now_secs` so Route A merge
    /// can protect confirmed personal names, explicit corrections, and custom phrases.
    #[must_use]
    pub fn candidate_authority(
        &self,
        reading: &str,
        surface: &str,
        now_secs: u64,
    ) -> PersonalCandidateAuthority {
        let mut auth = PersonalCandidateAuthority::default();
        if let Some(habit) = self.habits.get(&(reading, surface) as &dyn PairKeyRef) {
            auth.commit_count = habit.commit_count;
            auth.decayed_weight =
                Self::decay_weight(habit.weight, habit.last_used_epoch_secs, now_secs);
        } else if let Some(list) = self.custom_abbrevs.get(reading) {
            for (src_reading, surf, _) in list {
                if surf != surface {
                    continue;
                }
                if let Some(habit) = self
                    .habits
                    .get(&(src_reading.as_str(), surface) as &dyn PairKeyRef)
                {
                    let dw = Self::decay_weight(habit.weight, habit.last_used_epoch_secs, now_secs);
                    if !auth.is_derived_abbrev || dw > auth.decayed_weight {
                        auth.commit_count = habit.commit_count;
                        auth.decayed_weight = dw;
                        auth.is_derived_abbrev = true;
                    }
                }
            }
        }
        if let Some(entries) = self.negative_overrides.get(reading) {
            for (rej, pref, count) in entries {
                if !(rej.chars().count() <= 1 && pref.chars().count() <= 1) {
                    if surface == pref {
                        auth.neg_pref_count = auth.neg_pref_count.saturating_add(*count);
                    } else if surface == rej {
                        auth.neg_rej_count = auth.neg_rej_count.saturating_add(*count);
                    }
                }
            }
        }
        auth.is_custom_phrase = self
            .lookup_custom_phrases(reading)
            .iter()
            .any(|(s, _)| s == surface);
        auth.is_consolidated = self
            .consolidated_entities
            .iter()
            .any(|e| !e.suppressed && e.canonical == surface);
        auth
    }

    /// Computes the dynamic score delta for `(reading, surface)` in `app_bundle_id` at `now_secs`.
    #[must_use]
    pub fn score_boost(
        &self,
        reading: &str,
        surface: &str,
        app_bundle_id: &str,
        now_secs: u64,
    ) -> f32 {
        let mut delta = 0.0;
        if !self.habits.is_empty()
            && let Some(habit) = self.habits.get(&(reading, surface) as &dyn PairKeyRef)
        {
            let w = Self::decay_weight(habit.weight, habit.last_used_epoch_secs, now_secs);
            if w > 0.05 {
                // Strong immediate promotion so picking a word once lifts it straight to #1 next
                // time!
                delta += 1.75 + (1.0 + w).ln() * 1.35;
            }
        }

        if !app_bundle_id.is_empty()
            && !self.app_affinity.is_empty()
            && let Some(&app_cnt) = self
                .app_affinity
                .get(&(app_bundle_id, surface) as &dyn PairKeyRef)
        {
            #[allow(clippy::cast_precision_loss)]
            let app_bonus = ((1.0 + app_cnt as f32).ln() * 0.85).min(3.4);
            delta += app_bonus;
        }

        if let Some(entries) = self.negative_overrides.get(reading) {
            for (rej, pref, count) in entries {
                if !(rej.chars().count() <= 1 && pref.chars().count() <= 1) {
                    // L2 Scene Memory isolation: if the user strongly prefers `rej` inside the
                    // current app (e.g. `问题` 50x in Ghostty vs `文体` 0x in Ghostty), dampen
                    // cross-app negative feedback recorded in another app (e.g. Chrome) so domain
                    // vocabularies never fight across apps.
                    let scene_scale = if app_bundle_id.is_empty() {
                        1.0_f32
                    } else {
                        let rej_app = self.app_affinity_count(app_bundle_id, rej);
                        let pref_app = self.app_affinity_count(app_bundle_id, pref);
                        if rej_app >= 3 && rej_app >= pref_app.saturating_mul(3) {
                            0.25_f32
                        } else {
                            1.0_f32
                        }
                    };
                    #[allow(clippy::cast_precision_loss)]
                    let pref_bonus = (1.45 + ((*count).min(6) as f32) * 0.75) * scene_scale;
                    // Keep the negative penalty bounded so a single rejection demotes the
                    // rejected word below the preferred choice without banishing it off every
                    // candidate page (GitHub #49).
                    #[allow(clippy::cast_precision_loss)]
                    let rej_penalty =
                        (0.75 + ((*count).min(4) as f32) * 0.35).min(2.15) * scene_scale;
                    if surface == pref {
                        delta += pref_bonus;
                    } else if surface == rej {
                        delta -= rej_penalty;
                    }
                }
            }
        }
        delta
    }

    /// Returns top recently used or user-coined personal entities `(compact_pinyin, surface,
    /// log_prob_boost)` suitable for direct injection into Route A neural beam search so rare
    /// names, internal project codenames, and repeated multi-character terms survive early
    /// beam pruning inside long sentences.
    #[must_use]
    pub fn active_personal_entities(
        &self,
        now_secs: u64,
        limit: usize,
    ) -> Vec<(String, String, f32)> {
        self.matching_personal_entities("", now_secs, limit)
    }

    /// Substring-filtered variant of [`Self::active_personal_entities`]: when `raw_clean` is
    /// non-empty, only evaluates habits whose compact Pinyin actually appears inside `raw_clean`,
    /// avoiding per-keystroke allocations and BPE tokenization of unrelated personal entities.
    #[must_use]
    pub fn matching_personal_entities(
        &self,
        raw_clean: &str,
        now_secs: u64,
        limit: usize,
    ) -> Vec<(String, String, f32)> {
        if limit == 0 || self.habits.is_empty() || (!raw_clean.is_empty() && raw_clean.len() < 4) {
            return Vec::new();
        }
        let mut ranked: Vec<(f32, String, String, f32)> = Vec::new();
        for (PairKey(reading, surface), habit) in &self.habits {
            let char_cnt = surface.chars().count();
            if !(2..=6).contains(&char_cnt)
                || reading.len() < 4
                || (!raw_clean.is_empty() && !raw_clean.contains(reading.as_str()))
                || !reading.bytes().all(|b| b.is_ascii_lowercase())
            {
                continue;
            }
            let all_cjk = surface
                .chars()
                .all(|c| ('\u{4E00}'..='\u{9FA5}').contains(&c));
            if !all_cjk {
                continue;
            }
            if surface.chars().any(is_personal_entity_particle) {
                continue;
            }
            let w = Self::decay_weight(habit.weight, habit.last_used_epoch_secs, now_secs);
            if w <= 0.15 {
                continue;
            }
            let boost = (2.10 + (1.0 + w).ln() * 0.90).min(4.20);
            ranked.push((w, reading.clone(), surface.clone(), boost));
        }
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
        ranked.truncate(limit);
        ranked
            .into_iter()
            .map(|(_, py, surf, boost)| (py, surf, boost))
            .collect()
    }

    /// Returns active personal entities (both CJK and ASCII/bilingual such as `基座`, `瘦金体`,
    /// `Fn`, `Chime`, `MLX`) aggregated by `surface` across all Pinyin readings and ranked by
    /// recency-decayed habit weight for voice ASR context biasing.
    #[must_use]
    pub fn active_voice_bias_entities_scored(
        &self,
        now_secs: u64,
        limit: usize,
    ) -> Vec<(String, f32)> {
        if limit == 0 || self.habits.is_empty() {
            return Vec::new();
        }
        let mut by_surface: HashMap<&str, f32> = HashMap::new();
        for (PairKey(_reading, surface), habit) in &self.habits {
            let char_cnt = surface.chars().count();
            if !(2..=24).contains(&char_cnt) {
                continue;
            }
            let w = Self::decay_weight(habit.weight, habit.last_used_epoch_secs, now_secs);
            if w <= 0.15 {
                continue;
            }
            *by_surface.entry(surface.as_str()).or_insert(0.0) += w;
        }
        let mut ranked: Vec<(f32, String)> = by_surface
            .into_iter()
            .map(|(surf, w)| (w, surf.to_string()))
            .collect();
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        ranked.truncate(limit);
        ranked.into_iter().map(|(w, surf)| (surf, w)).collect()
    }

    /// Returns the top active personal entity surfaces ranked by aggregated recency-decayed weight.
    #[must_use]
    pub fn active_voice_bias_entities(&self, now_secs: u64, limit: usize) -> Vec<String> {
        self.active_voice_bias_entities_scored(now_secs, limit)
            .into_iter()
            .map(|(surf, _)| surf)
            .collect()
    }

    /// Returns lifetime personal entities across ALL stored typing habits and custom words (with
    /// NO recency decay cutoff) aggregated by `surface`, enabling long-distance phonetic recall
    /// (`受精体 -> 瘦金体`, `圣下门 -> 上下文`) even for terms typed or spoken months earlier.
    #[must_use]
    pub fn all_lifetime_personal_entities(&self, limit: usize) -> Vec<(String, f32)> {
        if limit == 0 {
            return Vec::new();
        }
        let mut by_surface: HashMap<&str, f32> = HashMap::new();
        for (PairKey(_reading, surface), habit) in &self.habits {
            let char_cnt = surface.chars().count();
            if !(2..=12).contains(&char_cnt) {
                continue;
            }
            // Combine historical weight and commit count so terms typed many times weeks/months
            // ago never vanish from phonetic recall.
            #[allow(clippy::cast_precision_loss)]
            let lifetime_score = habit.weight.max(habit.commit_count as f32);
            *by_surface.entry(surface.as_str()).or_insert(0.0) += lifetime_score;
        }
        for entries in self.custom_words.values() {
            for (surface, weight) in entries {
                let char_cnt = surface.chars().count();
                if !(2..=12).contains(&char_cnt) {
                    continue;
                }
                let entry = by_surface.entry(surface.as_str()).or_insert(0.0);
                if *entry < *weight {
                    *entry = *weight;
                }
            }
        }
        let mut ranked: Vec<(f32, String)> = by_surface
            .into_iter()
            .map(|(surf, w)| (w, surf.to_string()))
            .collect();
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        ranked.truncate(limit);
        ranked.into_iter().map(|(w, surf)| (surf, w)).collect()
    }

    /// Persists a voice flight-recorder debug row into `voice_debug_log` (auto-pruned to latest
    /// `2,000` rows) and returns the inserted `row_id`.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_wrap)]
    #[must_use]
    pub fn habit_count(&self) -> usize {
        self.habits.len()
    }

    /// Returns the tombstone watermark (Unix epoch seconds) before which cleared habits and
    /// bigrams are suppressed during cross-device `.chimesync` merges.
    #[must_use]
    pub const fn cleared_before_epoch(&self) -> u64 {
        self.cleared_before_epoch
    }

    pub(super) fn rebuild_custom_phrase_index(&mut self) {
        self.custom_words.clear();
        self.custom_abbrevs.clear();
        self.reading_trie = Cedar::new();
        let entries: Vec<(String, String, f32)> = self
            .habits
            .iter()
            .map(|(PairKey(r, s), h)| (r.clone(), s.clone(), h.weight))
            .collect();
        for (reading, surface, weight) in entries {
            self.index_custom_phrase(&reading, &surface, weight);
        }
    }

    /// Returns whether `app_bundle_id` belongs to a developer / technical host application.
    #[must_use]
    pub fn is_developer_app(app_bundle_id: &str) -> bool {
        let lower = app_bundle_id.to_ascii_lowercase();
        [
            "vscode",
            "ghostty",
            "terminal",
            "iterm",
            "xcode",
            "jetbrains",
            "cursor",
            "zed",
            "warp",
            "alacritty",
            "kitty",
        ]
        .iter()
        .any(|pat| lower.contains(pat))
    }

    pub(super) fn index_custom_phrase(&mut self, reading: &str, surface: &str, weight: f32) {
        let _ = self.reading_trie.update(reading, 1);
        let list = self.custom_words.entry(reading.to_string()).or_default();
        if let Some(existing) = list.iter_mut().find(|(s, _)| s == surface) {
            existing.1 = weight;
        } else {
            list.push((surface.to_string(), weight));
        }
        list.sort_by(|a, b| b.1.total_cmp(&a.1));

        for skel in derive_cjk_initialism_keys(reading, surface) {
            let bucket = self.custom_abbrevs.entry(skel).or_default();
            if let Some(existing) = bucket
                .iter_mut()
                .find(|(r, s, _)| r == reading && s == surface)
            {
                existing.2 = weight;
            } else {
                bucket.push((reading.to_string(), surface.to_string(), weight));
            }
            bucket.sort_by(|a, b| b.2.total_cmp(&a.2));
        }
    }

    fn remove_custom_abbrev(&mut self, reading: &str, surface: &str) {
        for skel in derive_cjk_initialism_keys(reading, surface) {
            let mut empty = false;
            if let Some(bucket) = self.custom_abbrevs.get_mut(&skel) {
                bucket.retain(|(r, s, _)| !(r == reading && s == surface));
                empty = bucket.is_empty();
            }
            if empty {
                self.custom_abbrevs.remove(&skel);
            }
        }
    }

    fn decay_weight(weight: f32, last_secs: u64, now_secs: u64) -> f32 {
        let elapsed_days =
            f64::from(u32::try_from(now_secs.saturating_sub(last_secs)).unwrap_or(u32::MAX))
                / 86_400.0;
        #[allow(clippy::cast_possible_truncation)]
        let factor = (-0.0495 * elapsed_days).exp() as f32;
        weight * factor
    }
}

/// Derives Full-Pinyin initialism (`简拼`) keys for a pure-CJK `2..=6`-character habit (e.g.
/// `("liyida", "李易达") -> ["lyd"]`, `("zhangxiaosan", "张小三") -> ["zxs", "zhxs"]`).
///
/// Uses character-reading-guided segmentation so ambiguous splits like `changan + 长安` resolve
/// cleanly to `["chang", "an"]` rather than `["chan", "gan"]`.
fn derive_cjk_initialism_keys(reading: &str, surface: &str) -> SmallVec<[String; 2]> {
    let mut out = SmallVec::new();
    let mut chars: SmallVec<[char; 6]> = SmallVec::new();
    for ch in surface.chars() {
        if !('\u{4E00}'..='\u{9FA5}').contains(&ch) || chars.len() >= 6 {
            return out;
        }
        chars.push(ch);
    }
    let char_cnt = chars.len();
    if char_cnt < 2 {
        return out;
    }
    if reading.is_empty()
        || !reading
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b == b'\'')
    {
        return out;
    }
    let chunks: SmallVec<[&str; 6]> = reading.split('\'').filter(|s| !s.is_empty()).collect();
    let stripped_len: usize = chunks.iter().map(|c| c.len()).sum();
    if chunks.is_empty()
        || chunks.len() > char_cnt
        || stripped_len <= char_cnt
        || stripped_len > char_cnt * 6
    {
        return out;
    }

    let mut cur_syls = SmallVec::new();
    let mut best_score = None;
    let mut best_syls = SmallVec::new();
    segment_cjk_reading_dfs(
        &chunks,
        0,
        0,
        &chars,
        0,
        0,
        &mut cur_syls,
        &mut best_score,
        &mut best_syls,
    );

    let min_score = u32::try_from(char_cnt).unwrap_or(2);
    if best_syls.len() != char_cnt || best_score.unwrap_or(0) < min_score {
        return out;
    }

    let mut compact = String::with_capacity(char_cnt);
    let mut retro = String::with_capacity(char_cnt * 2);
    for syl in &best_syls {
        if let Some(first) = syl.chars().next() {
            compact.push(first);
        }
        retro.push_str(chime_phonetics::extract_initial_head(syl));
    }
    if compact.len() == char_cnt && compact != reading {
        out.push(compact.clone());
    }
    if !retro.is_empty() && retro != compact && retro != reading {
        out.push(retro);
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn segment_cjk_reading_dfs<'a>(
    chunks: &[&'a str],
    chunk_idx: usize,
    byte_off: usize,
    chars: &[char],
    char_idx: usize,
    cur_score: u32,
    cur_syls: &mut SmallVec<[&'a str; 6]>,
    best_score: &mut Option<u32>,
    best_syls: &mut SmallVec<[&'a str; 6]>,
) {
    if char_idx == chars.len() {
        if chunk_idx == chunks.len() && best_score.is_none_or(|b| cur_score > b) {
            *best_score = Some(cur_score);
            best_syls.clear();
            best_syls.extend_from_slice(cur_syls);
        }
        return;
    }
    if chunk_idx >= chunks.len() || (chars.len() - char_idx) < (chunks.len() - chunk_idx) {
        return;
    }
    let chunk = chunks[chunk_idx];
    let rem = chunk.len() - byte_off;
    for len in 1..=rem.min(6) {
        let sub = &chunk[byte_off..byte_off + len];
        if !(chime_phonetics::is_valid_syllable(sub) || matches!(sub, "lue" | "nue")) {
            continue;
        }
        let match_score = syllable_char_match_score(chars[char_idx], sub);
        let (next_chunk, next_off) = if byte_off + len == chunk.len() {
            (chunk_idx + 1, 0)
        } else {
            (chunk_idx, byte_off + len)
        };
        cur_syls.push(sub);
        segment_cjk_reading_dfs(
            chunks,
            next_chunk,
            next_off,
            chars,
            char_idx + 1,
            cur_score + match_score,
            cur_syls,
            best_score,
            best_syls,
        );
        cur_syls.pop();
    }
}

fn syllable_char_match_score(ch: char, sub: &str) -> u32 {
    let Some(multi) = ch.to_pinyin_multi() else {
        return 0;
    };
    let norm_sub = chime_phonetics::syllables::normalize_pinyin_syllable(sub);
    let sub_head = norm_sub.as_bytes().first().copied();
    let mut best = 0_u32;
    for py in multi {
        let norm_py = chime_phonetics::syllables::normalize_pinyin_syllable(py.plain());
        if norm_py == norm_sub {
            return 2;
        }
        if sub_head.is_some() && norm_py.as_bytes().first().copied() == sub_head {
            best = best.max(1);
        }
    }
    best
}
