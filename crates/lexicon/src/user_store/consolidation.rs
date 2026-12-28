//! Daily local proper-noun consolidation, Shannon surprisal filtering, and anti-self-poisoning
//! hygiene gates (`clade:RFC-119`).

use std::collections::{HashMap, HashSet};

use rusqlite::params;

use super::{
    ConsolidatedEntity, ENTITY_CONSOLIDATION_INTERVAL_SECS, ENTITY_CONSOLIDATION_VERSION,
    EntityConsolidationReport, UserStore,
};
use crate::PairKey;

impl UserStore {
    /// Returns the number of active verified personal entities cached from daily consolidation.
    #[must_use]
    pub const fn consolidated_entity_count(&self) -> usize {
        self.consolidated_entities.len()
    }

    /// Returns all active consolidated personal entities sorted by descending `confidence`.
    #[must_use]
    pub fn consolidated_entities(&self) -> &[ConsolidatedEntity] {
        &self.consolidated_entities
    }

    /// Returns the top `limit` consolidated personal entities as `(canonical_surface, confidence)`.
    #[must_use]
    pub fn top_consolidated_entities(&self, limit: usize) -> Vec<(String, f32)> {
        self.consolidated_entities
            .iter()
            .take(limit)
            .map(|e| (e.canonical.clone(), e.confidence))
            .collect()
    }

    /// Returns `true` when `surface` was explicitly rejected/corrected away (via
    /// `negative_feedback` or `keyboard_repair`/`voice_repair` `diff_old`) and must be suppressed
    /// from voice RAG and hotword injection (`clade:RFC-119`).
    #[must_use]
    pub fn is_suppressed_entity(&self, surface: &str) -> bool {
        let key = normalize_entity_key(surface);
        !key.is_empty() && self.suppressed_surfaces.contains(&key)
    }

    /// Runs daily local proper-noun consolidation when at least 24 hours have elapsed (or when
    /// schema migration is pending). Safe, idempotent, `< 30 ms` on 16k-row personal databases.
    pub fn consolidate_entities_if_due(&mut self, now_secs: u64) -> EntityConsolidationReport {
        self.consolidate_entities_at(now_secs, false)
    }

    /// Distills verified, canonically-cased personal proper nouns from `user_habits`,
    /// `negative_feedback`, `app_affinity`, and verified keyboard/repair rows of `input_timeline`
    /// (`clade:RFC-119`), explicitly excluding unverified raw `voice` rows so ASR hallucinations
    /// (`Rapel`) can never self-poison personal memory.
    pub fn consolidate_entities_at(
        &mut self,
        now_secs: u64,
        force: bool,
    ) -> EntityConsolidationReport {
        self.consolidate_entities_with_lexicon(None, now_secs, force)
    }

    /// Runs daily local proper-noun consolidation with optional [`crate::Lexicon`] Shannon
    /// surprisal filtering (`clade:RFC-119`), eliminating everyday high-frequency Chinese/English
    /// prose words (`可以`, `然后`, `如果`, `现在`) so every slot in `consolidated_entities` holds
    /// genuine high-information personal entities (`瘦金体`, `落墨`, `程序君`, `屏显`, `Mailflow`,
    /// `Clade`, `PyTorch`).
    #[allow(
        clippy::too_many_lines,
        clippy::cast_possible_wrap,
        clippy::cast_precision_loss
    )]
    pub fn consolidate_entities_with_lexicon(
        &mut self,
        lexicon: Option<&crate::Lexicon>,
        now_secs: u64,
        force: bool,
    ) -> EntityConsolidationReport {
        #[derive(Default)]
        struct CandidateAcc {
            canonical: String,
            reading: String,
            raw_weight: f32,
            evidence_count: u32,
            repair_hits: u32,
            neg_pref_hits: u32,
            apps: HashSet<String>,
            days: HashSet<u64>,
            source_mask: u32,
            last_seen_secs: u64,
        }

        const SRC_HABIT: u32 = 1 << 0;
        const SRC_REPAIR: u32 = 1 << 1;
        const SRC_NEG_FB: u32 = 1 << 2;
        const SRC_MULTI_APP: u32 = 1 << 3;
        const SRC_KEYBOARD_TIMELINE: u32 = 1 << 4;
        const MAX_ACTIVE_ENTITIES: usize = 600;

        let target_ver = if lexicon.is_some() {
            ENTITY_CONSOLIDATION_VERSION
        } else {
            1
        };
        if !force
            && self.consolidation_schema_ver >= target_ver
            && now_secs.saturating_sub(self.last_consolidation_secs)
                < ENTITY_CONSOLIDATION_INTERVAL_SECS
        {
            return EntityConsolidationReport {
                ran: false,
                active_entities: self.consolidated_entities.len(),
                suppressed_entities: self.suppressed_surfaces.len(),
                filtered_noise: 0,
            };
        }

        let mut acc_by_key: HashMap<String, CandidateAcc> = HashMap::new();
        let mut rejected_counts: HashMap<String, (String, u32)> = HashMap::new();
        let mut preferred_counts: HashMap<String, u32> = HashMap::new();

        let record_candidate = |map: &mut HashMap<String, CandidateAcc>,
                                surface: &str,
                                reading: &str,
                                weight_add: f32,
                                ev_add: u32,
                                src_bit: u32,
                                ts_secs: u64,
                                app: Option<&str>| {
            let trimmed = surface.trim();
            let key = normalize_entity_key(trimmed);
            if key.is_empty() {
                return;
            }
            let entry = map.entry(key).or_default();
            if entry.canonical.is_empty()
                || (trimmed.is_ascii()
                    && entity_casing_rank(trimmed) > entity_casing_rank(&entry.canonical))
            {
                entry.canonical = trimmed.to_string();
            }
            if entry.reading.is_empty() && !reading.is_empty() {
                entry.reading = reading.to_string();
            }
            entry.raw_weight += weight_add;
            entry.evidence_count = entry.evidence_count.saturating_add(ev_add);
            entry.source_mask |= src_bit;
            if ts_secs > entry.last_seen_secs {
                entry.last_seen_secs = ts_secs;
            }
            if ts_secs > 0 {
                entry.days.insert(ts_secs / 86_400);
            }
            if let Some(a) = app
                && !a.is_empty()
            {
                entry.apps.insert(a.to_string());
            }
        };

        // 1. Collect explicit negative feedback (`preferred_surface` wins, `rejected_surface` is
        //    marked for suppression unless strongly preferred elsewhere).
        for (reading, pairs) in &self.negative_overrides {
            for (rejected, preferred, count) in pairs {
                let rej_key = normalize_entity_key(rejected);
                if !rej_key.is_empty() && rejected != preferred {
                    let e = rejected_counts
                        .entry(rej_key)
                        .or_insert_with(|| (rejected.trim().to_string(), 0));
                    e.1 = e.1.saturating_add(*count);
                }
                let pref_key = normalize_entity_key(preferred);
                if !pref_key.is_empty() {
                    *preferred_counts.entry(pref_key).or_insert(0) += *count;
                }
                record_candidate(
                    &mut acc_by_key,
                    preferred,
                    reading,
                    4.0 * (*count as f32),
                    *count,
                    SRC_NEG_FB,
                    now_secs,
                    None,
                );
                if let Some(c) = acc_by_key.get_mut(&normalize_entity_key(preferred)) {
                    c.neg_pref_hits = c.neg_pref_hits.saturating_add(*count);
                }
            }
        }

        // 2. Aggregate learned personal habits (`user_habits`).
        for (PairKey(reading, surface), habit) in &self.habits {
            let commits = u32::try_from(habit.commit_count).unwrap_or(u32::MAX);
            record_candidate(
                &mut acc_by_key,
                surface,
                reading,
                habit.weight.max(commits as f32),
                commits,
                SRC_HABIT,
                habit.last_used_epoch_secs,
                None,
            );
        }

        // 3. Corroborate cross-app usage from `app_affinity`.
        for (PairKey(app, surface), &count) in &self.app_affinity {
            let key = normalize_entity_key(surface);
            if let Some(entry) = acc_by_key.get_mut(&key) {
                entry.apps.insert(app.clone());
                entry.evidence_count = entry.evidence_count.saturating_add(count.min(10));
            }
        }

        // 4. Scan verified `input_timeline` rows ONLY (`keyboard`, `keyboard_repair`,
        //    `voice_repair`) — NEVER raw unverified `voice` rows!
        if let Some(conn) = &self.conn
            && let Ok(mut stmt) = conn.prepare(
                "SELECT created_ms, modality, app_bundle_id, text, diff_old, diff_new
                 FROM input_timeline
                 WHERE modality IN ('keyboard', 'keyboard_repair', 'voice_repair')",
            )
            && let Ok(mut rows) = stmt.query([])
        {
            while let Ok(Some(row)) = rows.next() {
                let created_ms: i64 = row.get(0).unwrap_or(0);
                let modality: String = row.get(1).unwrap_or_default();
                let app_id: String = row.get(2).unwrap_or_default();
                let text: String = row.get(3).unwrap_or_default();
                let diff_old: String = row.get(4).unwrap_or_default();
                let diff_new: String = row.get(5).unwrap_or_default();
                let ts_secs = u64::try_from(created_ms).unwrap_or(0) / 1000;

                if modality == "keyboard_repair" || modality == "voice_repair" {
                    let old_t = diff_old.trim();
                    let new_t = diff_new.trim();
                    if !old_t.is_empty() && old_t != new_t && old_t.chars().count() <= 12 {
                        let rk = normalize_entity_key(old_t);
                        let e = rejected_counts
                            .entry(rk)
                            .or_insert_with(|| (old_t.to_string(), 0));
                        e.1 = e.1.saturating_add(2);
                    }
                    if !new_t.is_empty() && (2..=16).contains(&new_t.chars().count()) {
                        let pk = normalize_entity_key(new_t);
                        *preferred_counts.entry(pk).or_insert(0) += 2;
                        let derived_read = derive_basic_reading(new_t);
                        record_candidate(
                            &mut acc_by_key,
                            new_t,
                            &derived_read,
                            6.0,
                            2,
                            SRC_REPAIR,
                            ts_secs,
                            Some(&app_id),
                        );
                        if let Some(c) = acc_by_key.get_mut(&normalize_entity_key(new_t)) {
                            c.repair_hits = c.repair_hits.saturating_add(1);
                        }
                    }
                } else if modality == "keyboard" {
                    // Extract explicitly keyboard-typed ASCII/mixed entities (`Mailflow`,
                    // `PyTorch`, `vLLM`, `Clade`, `AceMusic`) to corroborate casing & provenance.
                    for tok in extract_keyboard_ascii_entities(&text) {
                        record_candidate(
                            &mut acc_by_key,
                            &tok,
                            &tok.to_ascii_lowercase(),
                            1.5,
                            1,
                            SRC_KEYBOARD_TIMELINE,
                            ts_secs,
                            Some(&app_id),
                        );
                    }
                }
            }
        }

        // 5. Build suppression set (terms explicitly corrected away more often than preferred).
        // Never suppress genuine everyday dictionary words (`log_prob >= -5.2`, e.g. `部署`,
        // `问题`, `使用`) or terms the user has repeatedly committed via keyboard
        // (`habit_commits >= 5` and `habit_commits > rej_cnt * 2`): isolated contextual homophone
        // edits mean both words are valid in different contexts, NOT that the rejected word is a
        // misrecognition slip (`受精体`, `陈旭军`, `BadIme`).
        let mut suppressed_map: HashMap<String, String> = HashMap::new();
        for (rk, (surf, rej_cnt)) in rejected_counts {
            let pref_cnt = preferred_counts.get(&rk).copied().unwrap_or(0);
            if rej_cnt <= pref_cnt {
                continue;
            }
            let habit_commits = acc_by_key
                .get(&rk)
                .filter(|a| (a.source_mask & SRC_HABIT) != 0)
                .map_or(0, |a| a.evidence_count);
            let is_established_habit =
                habit_commits >= 5 && habit_commits > rej_cnt.saturating_mul(2);
            let is_common_lexicon_word = lexicon.is_some_and(|lex| {
                lex.lookup_cjk_static_log_prob(&surf)
                    .is_some_and(|lp| lp >= -5.2)
            });
            if is_established_habit || (is_common_lexicon_word && rej_cnt < 4) {
                continue;
            }
            suppressed_map.insert(rk, surf);
        }

        // 6. Score, filter noise, and guard against unverified ASR self-poisoning.
        let mut active: Vec<ConsolidatedEntity> = Vec::new();
        let mut filtered_noise = 0usize;
        for (key, mut acc) in acc_by_key {
            if suppressed_map.contains_key(&key) {
                continue;
            }
            let surf = acc.canonical.trim();
            let Some(kind) = classify_and_validate_entity(surf) else {
                filtered_noise += 1;
                continue;
            };
            if acc.apps.len() >= 2 {
                acc.source_mask |= SRC_MULTI_APP;
            }
            let explicitly_verified = (acc.source_mask
                & (SRC_REPAIR | SRC_NEG_FB | SRC_KEYBOARD_TIMELINE | SRC_MULTI_APP))
                != 0;
            // Anti-self-poisoning gate: low-evidence ASCII tokens lacking keyboard/repair/multi-app
            // confirmation (e.g. legacy ASR hallucination `Rapel`) are excluded.
            if kind != "cjk" && !explicitly_verified && acc.evidence_count <= 2 {
                filtered_noise += 1;
                continue;
            }
            // Information-theoretic Shannon surprisal filter when `core.imedict` is available:
            // reject everyday high-frequency CJK/English prose (`可以`, `然后`, `如果`, `现在`)
            // unless explicitly targeted by a manual repair or negative-feedback preference.
            // OOV CJK personal names made of common characters (e.g. `张聚夫`, `王晓峰`, `邱睿欣`)
            // are preserved whenever backed by explicit negative feedback or repeated habit commits
            // (`evidence_count >= 3`, GitHub #100).
            let explicitly_preferred = acc.repair_hits > 0 || acc.neg_pref_hits > 0;
            let repeated_oov_habit = (acc.source_mask & SRC_HABIT) != 0 && acc.evidence_count >= 3;
            let surprisal_boost = if let Some(lex) = lexicon {
                let Some(s) = lexicon_entity_surprisal(
                    lex,
                    surf,
                    kind,
                    explicitly_preferred,
                    repeated_oov_habit,
                ) else {
                    filtered_noise += 1;
                    continue;
                };
                s
            } else {
                match kind {
                    "ascii" | "mixed" => {
                        if entity_casing_rank(surf) >= 3 {
                            2.6
                        } else if entity_casing_rank(surf) == 2 {
                            2.3
                        } else {
                            1.8
                        }
                    }
                    _ => {
                        let chars = surf.chars().count();
                        if chars >= 3 { 2.5 } else { 2.0 }
                    }
                }
            };
            let age_days = if now_secs > acc.last_seen_secs && acc.last_seen_secs > 0 {
                f64::from(
                    u32::try_from(now_secs.saturating_sub(acc.last_seen_secs)).unwrap_or(u32::MAX),
                ) / 86_400.0
            } else {
                0.0
            };
            #[allow(clippy::cast_possible_truncation)]
            let recency_factor = (0.55 + 0.45 * (-age_days / 90.0).exp()) as f32;
            let source_mult = 1.0
                + if acc.repair_hits > 0 { 0.45 } else { 0.0 }
                + if acc.neg_pref_hits > 0 { 0.30 } else { 0.0 }
                + if (acc.source_mask & SRC_MULTI_APP) != 0 {
                    0.25
                } else {
                    0.0
                }
                + if (acc.source_mask & SRC_KEYBOARD_TIMELINE) != 0 {
                    0.20
                } else {
                    0.0
                };
            let confidence = surprisal_boost
                * (1.0 + acc.raw_weight.max(1.0)).ln().max(0.5)
                * source_mult
                * recency_factor;
            let session_count =
                u32::try_from(acc.days.len().max(acc.apps.len()).max(1)).unwrap_or(u32::MAX);
            active.push(ConsolidatedEntity {
                canonical: surf.to_string(),
                entity_kind: kind.to_string(),
                reading: if acc.reading.is_empty() {
                    derive_basic_reading(surf)
                } else {
                    acc.reading
                },
                confidence,
                evidence_count: acc.evidence_count.max(1),
                session_count,
                source_mask: acc.source_mask,
                last_seen_secs: if acc.last_seen_secs > 0 {
                    acc.last_seen_secs
                } else {
                    now_secs
                },
                suppressed: false,
            });
        }

        active.sort_by(|a, b| {
            b.confidence
                .total_cmp(&a.confidence)
                .then_with(|| a.canonical.cmp(&b.canonical))
        });
        active.truncate(MAX_ACTIVE_ENTITIES);

        let suppressed_list: Vec<ConsolidatedEntity> = suppressed_map
            .into_values()
            .map(|surf| ConsolidatedEntity {
                entity_kind: if surf.is_ascii() {
                    "ascii".to_string()
                } else {
                    "cjk".to_string()
                },
                reading: derive_basic_reading(&surf),
                canonical: surf,
                confidence: 0.0,
                evidence_count: 1,
                session_count: 1,
                source_mask: SRC_NEG_FB,
                last_seen_secs: now_secs,
                suppressed: true,
            })
            .collect();

        // 7. Atomically persist to `consolidated_entities` & `sync_meta`.
        if let Some(conn) = &self.conn
            && conn.execute_batch("BEGIN IMMEDIATE;").is_ok()
        {
            let mut ok = conn
                .execute("DELETE FROM consolidated_entities", [])
                .is_ok();
            if ok
                && let Ok(mut ins) = conn.prepare_cached(
                    "INSERT OR REPLACE INTO consolidated_entities (
                         canonical, entity_kind, reading, confidence, evidence_count,
                         session_count, source_mask, last_seen_secs, updated_secs, suppressed
                     ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
                )
            {
                for ent in active.iter().chain(suppressed_list.iter()) {
                    if ins
                        .execute(params![
                            ent.canonical,
                            ent.entity_kind,
                            ent.reading,
                            ent.confidence,
                            ent.evidence_count,
                            ent.session_count,
                            ent.source_mask,
                            ent.last_seen_secs as i64,
                            now_secs as i64,
                            i64::from(ent.suppressed),
                        ])
                        .is_err()
                    {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                ok = conn
                    .execute(
                        "INSERT INTO sync_meta (key, value) VALUES \
                         ('last_entity_consolidation_secs', ?1)
                         ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                        params![now_secs.to_string()],
                    )
                    .is_ok()
                    && conn
                        .execute(
                            "INSERT INTO sync_meta (key, value) VALUES \
                             ('entity_consolidation_version', ?1)
                             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                            params![target_ver.to_string()],
                        )
                        .is_ok();
            }
            if ok {
                let _ = conn.execute_batch("COMMIT;");
            } else {
                let _ = conn.execute_batch("ROLLBACK;");
            }
        }

        let suppressed_count = suppressed_list.len();
        self.suppressed_surfaces = suppressed_list
            .into_iter()
            .map(|e| normalize_entity_key(&e.canonical))
            .collect();
        self.consolidated_entities = active;
        self.last_consolidation_secs = now_secs;
        self.consolidation_schema_ver = target_ver;
        self.boost_keyboard_from_consolidated_ram();

        EntityConsolidationReport {
            ran: true,
            active_entities: self.consolidated_entities.len(),
            suppressed_entities: suppressed_count,
            filtered_noise,
        }
    }

    /// Gently reinforces high-confidence consolidated CJK personal entities into the in-memory
    /// keyboard custom-phrase trie so keyboard Pinyin decoding immediately benefits from repairs
    /// and cross-modal habits (`clade:RFC-119`).
    pub(super) fn boost_keyboard_from_consolidated_ram(&mut self) {
        let to_boost: Vec<(String, String, f32)> = self
            .consolidated_entities
            .iter()
            .filter(|e| {
                !e.suppressed
                    && e.entity_kind == "cjk"
                    && !e.reading.is_empty()
                    && e.reading.bytes().all(|b| b.is_ascii_lowercase())
                    && e.confidence >= 3.5
            })
            .take(200)
            .map(|e| {
                let floor_w = (e.confidence * 0.4).clamp(1.5, 4.0);
                (e.reading.clone(), e.canonical.clone(), floor_w)
            })
            .collect();
        for (reading, surface, floor_w) in to_boost {
            let cur_max = self
                .custom_words
                .get(&reading)
                .and_then(|v| v.iter().find(|(s, _)| s == &surface))
                .map_or(0.0, |(_, w)| *w);
            if floor_w > cur_max {
                self.index_custom_phrase(&reading, &surface, floor_w);
            }
        }
    }

    // -------------------------------------------------------------------------
    // RFC-121: Nightly Personalization Flywheel storage, mining & rollback APIs
    // -------------------------------------------------------------------------
}

pub(super) fn normalize_entity_key(surface: &str) -> String {
    let trimmed = surface.trim();
    if trimmed.is_ascii() {
        trimmed.to_ascii_lowercase()
    } else {
        trimmed.to_string()
    }
}

fn entity_casing_rank(surface: &str) -> u8 {
    let mut upper = 0usize;
    let mut lower = 0usize;
    let mut internal_upper = false;
    for (idx, b) in surface.bytes().enumerate() {
        if b.is_ascii_uppercase() {
            upper += 1;
            if idx > 0 {
                internal_upper = true;
            }
        } else if b.is_ascii_lowercase() {
            lower += 1;
        }
    }
    if upper == 0 {
        1
    } else if internal_upper || (upper >= 2 && lower == 0) {
        3
    } else {
        2
    }
}

fn derive_basic_reading(surface: &str) -> String {
    let trimmed = surface.trim();
    if trimmed.is_ascii() {
        return trimmed.to_ascii_lowercase();
    }
    if trimmed
        .chars()
        .all(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c))
        && let Some(py) = crate::annotate_chinese_word(trimmed, &HashMap::new())
    {
        return py.split_whitespace().collect::<String>();
    }
    String::new()
}

fn extract_keyboard_ascii_entities(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars().chain(std::iter::once(' ')) {
        if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.') {
            cur.push(ch);
        } else if !cur.is_empty() {
            let tok = cur.trim_matches(|c| matches!(c, '-' | '_' | '.'));
            let len = tok.len();
            let has_alpha = tok.bytes().any(|b| b.is_ascii_alphabetic());
            let has_upper_or_digit = tok
                .bytes()
                .any(|b| b.is_ascii_uppercase() || b.is_ascii_digit());
            if (3..=24).contains(&len)
                && has_alpha
                && has_upper_or_digit
                && classify_and_validate_entity(tok).is_some()
                && !out.iter().any(|e: &String| e.eq_ignore_ascii_case(tok))
            {
                out.push(tok.to_string());
            }
            cur.clear();
        }
    }
    out
}

#[allow(clippy::too_many_lines)]
fn classify_and_validate_entity(surface: &str) -> Option<&'static str> {
    let trimmed = surface.trim();
    let char_cnt = trimmed.chars().count();
    if !(2..=24).contains(&char_cnt) {
        return None;
    }
    let has_cjk = trimmed
        .chars()
        .any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c));
    let has_ascii_alnum = trimmed.chars().any(|c| c.is_ascii_alphanumeric());

    if has_cjk && !has_ascii_alnum {
        if char_cnt > 6
            || !trimmed
                .chars()
                .all(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c))
        {
            return None;
        }
        if is_consolidated_cjk_stopword(trimmed) {
            return None;
        }
        return Some("cjk");
    }
    if !has_ascii_alnum || trimmed.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    if trimmed.is_ascii() {
        let lower = trimmed.to_ascii_lowercase();
        for prefix in ["ttys", "tty", "pts"] {
            if let Some(rest) = lower.strip_prefix(prefix)
                && !rest.is_empty()
                && rest.bytes().all(|b| b.is_ascii_digit())
            {
                return None;
            }
        }
        let hex_body: String = trimmed.chars().filter(|&c| c != '-').collect();
        if hex_body.len() >= 7
            && hex_body
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            && hex_body.bytes().any(|b| b.is_ascii_digit())
            && hex_body.bytes().any(|b| (b'a'..=b'f').contains(&b))
        {
            return None;
        }
        if matches!(
            lower.as_str(),
            "esc"
                | "ctrl"
                | "cmd"
                | "alt"
                | "shift"
                | "tab"
                | "enter"
                | "stdin"
                | "stdout"
                | "stderr"
                | "usr"
                | "var"
                | "tmp"
                | "etc"
                | "opt"
                | "bin"
                | "sbin"
                | "jan"
                | "feb"
                | "mar"
                | "apr"
                | "may"
                | "jun"
                | "jul"
                | "aug"
                | "sep"
                | "oct"
                | "nov"
                | "dec"
                | "mon"
                | "tue"
                | "wed"
                | "thu"
                | "fri"
                | "sat"
                | "sun"
                | "mycode"
                | "projects"
                | "users"
                | "library"
                | "permissions"
                | "out-root"
                | "localhost"
                | "http"
                | "https"
                | "null"
                | "true"
                | "false"
                | "none"
                | "undefined"
                | "tchen"
        ) {
            return None;
        }
        return Some("ascii");
    }
    Some("mixed")
}

fn lexicon_entity_surprisal(
    lexicon: &crate::Lexicon,
    surface: &str,
    kind: &str,
    explicitly_preferred: bool,
    repeated_oov_habit: bool,
) -> Option<f32> {
    if kind != "cjk" {
        if surface.bytes().all(|b| b.is_ascii_alphabetic()) {
            let upper_cnt = surface.bytes().filter(u8::is_ascii_uppercase).count();
            let has_internal_upper = surface.bytes().skip(1).any(|b| b.is_ascii_uppercase());
            if upper_cnt < 2 && !has_internal_upper {
                let lower = surface.to_ascii_lowercase();
                if let Some(entry) = lexicon.lookup_english(&lower)
                    && !entry.is_tech_term
                    && entry.log_prob > -9.5
                {
                    return None;
                }
            }
        }
        return Some(if entity_casing_rank(surface) >= 3 {
            3.2
        } else {
            2.7
        });
    }

    let char_cnt = surface.chars().count();
    let empty_ov = HashMap::new();
    let lp_opt = crate::annotate_chinese_word(surface, &empty_ov).and_then(|py| {
        let syls: Vec<chime_phonetics::SyllableId> = py
            .split_whitespace()
            .filter_map(chime_phonetics::lookup_syllable)
            .collect();
        if syls.len() != char_cnt {
            return None;
        }
        lexicon
            .lookup_exact(&syls)
            .into_iter()
            .find(|e| e.surface == surface)
            .map(|e| e.log_prob)
    });

    if let Some(lp) = lp_opt {
        let threshold = match char_cnt {
            2 => -4.25,
            3 => -5.10,
            _ => -5.50,
        };
        if !explicitly_preferred && lp >= threshold {
            return None;
        }
        Some(((-lp) * 0.45).clamp(1.8, 4.2))
    } else {
        // OOV CJK phrase (e.g. `瘦金体`, `程序君`, `张聚夫`, `王晓峰`): reject common-char
        // combinations ONLY when they lack both explicit repair/negative-feedback preference AND
        // repeated user commitment (`evidence_count >= 3`).
        if !explicitly_preferred && !repeated_oov_habit && char_cnt <= 3 {
            let mut min_char_lp = f32::INFINITY;
            let mut buf = [0u8; 4];
            for ch in surface.chars() {
                let s: &str = ch.encode_utf8(&mut buf);
                let clp = crate::annotate_chinese_word(s, &empty_ov)
                    .and_then(|py| chime_phonetics::lookup_syllable(py.trim()))
                    .and_then(|sid| {
                        lexicon
                            .lookup_exact(&[sid])
                            .into_iter()
                            .find(|e| e.surface == s)
                            .map(|e| e.log_prob)
                    })
                    .unwrap_or(-9.5);
                min_char_lp = min_char_lp.min(clp);
            }
            if min_char_lp >= -5.45 {
                return None;
            }
        }
        Some(3.6)
    }
}

fn is_consolidated_cjk_stopword(s: &str) -> bool {
    if matches!(
        s,
        "是要"
            | "是不是"
            | "有没有"
            | "不知道"
            | "为什么"
            | "怎么样"
            | "的时候"
            | "就可以"
            | "你看看"
            | "你觉得"
            | "我觉得"
            | "的角度"
            | "更多的"
            | "相关的"
            | "改过来"
            | "试一下"
            | "看一下"
            | "这一版"
            | "上一版"
    ) {
        return true;
    }
    let chars: Vec<char> = s.chars().collect();
    if chars.first().is_some_and(|c| {
        matches!(
            c,
            '你' | '我' | '他' | '她' | '这' | '那' | '的' | '了' | '是' | '不' | '没'
        )
    }) {
        return true;
    }
    chars
        .last()
        .is_some_and(|c| matches!(c, '的' | '了' | '呢' | '吗' | '么' | '吧' | '啊' | '呀'))
}
