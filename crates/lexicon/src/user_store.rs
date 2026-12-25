//! Adaptive user lexicon backed by an in-memory fast cache (`Cedar` prefix trie + hash maps)
//! and durable `SQLite` (`WAL` mode) persistence for habits, per-App affinity, and negative
//! feedback.

use std::{
    collections::{HashMap, HashSet},
    path::Path,
};

use cedarwood::Cedar;
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;

use crate::{
    LexiconError, PairKey, PairKeyRef,
    evolution::{
        DailyEvolutionReport, MinedImplicitEdit, PERSONALIZATION_SCHEMA_VERSION,
        PersonalConfusionEntry, PersonalRerankerWeights, RerankerTrainingPair, TimelineEventRecord,
        is_safe_confusion_pair, mine_implicit_edits, normalize_confusion_slip,
    },
};

/// Grammatical particles and pronouns excluded from personal-entity promotion and OOV personal
/// phrase protection. Intentionally permits real personal-name characters such as `'一'`, `'可'`,
/// `'以'`, `'来'`, and `'小'` (`张一鸣`, `王一博`, `陈可欣`, `高以翔`, `王小明`).
#[must_use]
pub const fn is_personal_entity_particle(c: char) -> bool {
    matches!(
        c,
        '的' | '了'
            | '是'
            | '在'
            | '我'
            | '你'
            | '他'
            | '她'
            | '它'
            | '这'
            | '那'
            | '就'
            | '都'
            | '也'
            | '很'
            | '不'
            | '有'
            | '没'
            | '和'
            | '把'
            | '被'
            | '吗'
            | '呢'
            | '吧'
            | '啊'
    )
}

/// Per-word dynamic statistics learned from user commits.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UserHabit {
    /// Decayed selection weight.
    pub weight: f32,
    /// Last commit timestamp in seconds.
    pub last_used_epoch_secs: u64,
    /// Total lifetime commits.
    pub commit_count: u64,
}

/// Portable, privacy-safe snapshot of learned personal language habits exported/imported as a
/// `.chimesync` file (e.g., via `AirDrop` between macOS and iOS).
///
/// Strictly excludes raw keystrokes (`typing_samples`), voice audio/debug logs
/// (`voice_debug_log`), and timeline history (`input_timeline`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct UserSyncSnapshot {
    /// Snapshot schema version (`1`).
    pub version: u32,
    /// Unix timestamp (seconds) when this snapshot was exported.
    pub exported_at_secs: u64,
    /// Tombstone watermark (Unix epoch seconds): habits and bigrams last used strictly before
    /// this timestamp were explicitly cleared on a device and must not resurrect during sync.
    #[serde(default)]
    pub cleared_before_epoch: u64,
    /// Personal learned words & phrases.
    #[serde(default)]
    pub habits: Vec<UserSyncHabit>,
    /// Context bigram co-occurrence records.
    #[serde(default)]
    pub user_bigrams: Vec<UserSyncBigram>,
    /// Per-application word affinity counts.
    #[serde(default)]
    pub app_affinity: Vec<UserSyncAppAffinity>,
    /// Explicit negative-feedback correction pairs.
    #[serde(default)]
    pub negative_feedback: Vec<UserSyncNegativeFeedback>,
}

/// Exported personal word-habit row.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct UserSyncHabit {
    /// Normalized Pinyin / Shuangpin reading.
    pub reading: String,
    /// Committed Chinese / mixed surface text.
    pub surface: String,
    /// Learned selection weight.
    pub weight: f32,
    /// Last commit timestamp in epoch seconds.
    pub last_used_secs: u64,
    /// Total lifetime commit count.
    pub commit_count: u64,
}

/// Exported context bigram row.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct UserSyncBigram {
    /// Preceding committed phrase.
    pub prev_surface: String,
    /// Following committed phrase.
    pub next_surface: String,
    /// Observed transition count.
    pub count: u32,
    /// Last observation timestamp in epoch seconds.
    pub last_used_secs: u64,
}

/// Exported per-app affinity row.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct UserSyncAppAffinity {
    /// Host application bundle identifier.
    pub app_bundle_id: String,
    /// Preferred surface word in that app.
    pub surface: String,
    /// Commit count inside that app.
    pub count: u32,
}

/// Exported negative feedback preference row.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct UserSyncNegativeFeedback {
    /// Reading where the correction occurred.
    pub reading: String,
    /// Candidate surface rejected via Backspace.
    pub rejected_surface: String,
    /// Replacement surface chosen instead.
    pub preferred_surface: String,
    /// Observed override count.
    pub count: u32,
}

/// Summary returned after an idempotent `.chimesync` merge into [`UserStore`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct UserSyncImportReport {
    /// Number of personal habit entries merged.
    pub habits_merged: usize,
    /// Number of context bigram entries merged.
    pub bigrams_merged: usize,
    /// Number of per-app affinity entries merged.
    pub app_affinity_merged: usize,
    /// Number of negative feedback entries merged.
    pub negative_feedback_merged: usize,
    /// Total personal habits now stored in the local database.
    pub total_habits: usize,
}

/// Schema/algorithm version for automatic silent migration of `consolidated_entities`
/// (`clade:RFC-119`: v2 adds lexicon Shannon-surprisal filtering; v3 preserves OOV personal names
/// with repeated habits or explicit negative feedback even when their individual characters are
/// common, fixing GitHub #100).
pub const ENTITY_CONSOLIDATION_VERSION: u32 = 3;

/// Default cadence (24 hours) for automatic daily local proper-noun consolidation.
pub const ENTITY_CONSOLIDATION_INTERVAL_SECS: u64 = 86_400;

/// A verified, canonically-cased personal proper noun distilled from historical typing,
/// explicit keyboard/voice repairs, negative feedback, and cross-app affinity (`clade:RFC-119`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ConsolidatedEntity {
    /// Canonical surface form (e.g. `Mailflow`, `Chime`, `PyTorch`, `瘦金体`, `程序君`).
    pub canonical: String,
    /// Entity script class: `"cjk"`, `"ascii"`, or `"mixed"`.
    pub entity_kind: String,
    /// Normalized Pinyin or lowercase lookup key for keyboard/voice cross-modal boosting.
    pub reading: String,
    /// Composite confidence score combining surprisal, evidence volume, source trust, and gentle
    /// recency decay.
    pub confidence: f32,
    /// Aggregated verified evidence count across habits, repairs, and keyboard commits.
    pub evidence_count: u32,
    /// Distinct app/session corroboration count.
    pub session_count: u32,
    /// Bitmask of corroborating sources: `bit0=habit`, `bit1=repair`, `bit2=neg_feedback`,
    /// `bit3=multi_app`, `bit4=keyboard_timeline`.
    pub source_mask: u32,
    /// Most recent observed Unix timestamp (seconds).
    pub last_seen_secs: u64,
    /// When `true`, this surface was explicitly rejected/corrected away (e.g. `受精体`, `Rapel`)
    /// and must be suppressed from RAG & hotword injection.
    pub suppressed: bool,
}

/// Summary returned after running daily local entity consolidation (`clade:RFC-119`).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct EntityConsolidationReport {
    /// Whether consolidation executed (vs. skipped because the 24h interval had not elapsed).
    pub ran: bool,
    /// Number of active verified personal entities persisted in `consolidated_entities`.
    pub active_entities: usize,
    /// Number of explicitly rejected/misrecognized entities marked suppressed.
    pub suppressed_entities: usize,
    /// Number of candidate terms filtered out by hygiene / anti-self-poisoning gates.
    pub filtered_noise: usize,
}

/// Recorded local training sample for optional Colab `LoRA` personalization export.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TypingSample {
    /// Preceding context before cursor (up to 64 chars).
    pub left_context: String,
    /// Raw ASCII keys typed by user.
    pub raw_keys: String,
    /// Final surface text committed by user.
    pub committed_surface: String,
    /// Active `macOS` host app bundle ID.
    pub app_bundle_id: String,
}

/// Online user adaptation store with zero-blocking RAM reads and `SQLite` WAL write-through.
pub struct UserStore {
    /// `(normalized_reading, surface) -> UserHabit` (zero-allocation borrowed lookups).
    habits: HashMap<PairKey, UserHabit>,
    /// Fast dynamic prefix Double-Array Trie (`cedarwood`) of custom user readings.
    custom_words: HashMap<String, Vec<(String, f32)>>,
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

/// Personal authority metadata for a `(reading, surface)` candidate used during Route A merge
/// to protect high-frequency personal habits, explicit negative-feedback preferences, and
/// consolidated personal entities from being overridden by generic LM priors (GitHub #100/#63/#31).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PersonalCandidateAuthority {
    /// Total committed count for `(reading, surface)` in `user_habits`.
    pub commit_count: u64,
    /// Time-decayed habit weight for `(reading, surface)`.
    pub decayed_weight: f32,
    /// Total explicit negative-feedback preference count where `surface` was chosen over a rival.
    pub neg_pref_count: u32,
    /// Total explicit negative-feedback rejection count where `surface` was rejected for a rival.
    pub neg_rej_count: u32,
    /// Whether `surface` is indexed in the user's runtime custom-phrase trie for `reading`.
    pub is_custom_phrase: bool,
    /// Whether `surface` is an active (non-suppressed) consolidated personal entity.
    pub is_consolidated: bool,
}

impl UserStore {
    /// Creates an in-memory user adaptation store.
    #[must_use]
    pub fn new() -> Self {
        Self {
            habits: HashMap::new(),
            custom_words: HashMap::new(),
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

    /// Opens or creates a persistent `SQLite` `WAL` user database at `db_path` and warms the RAM
    /// cache.
    ///
    /// # Errors
    ///
    /// Returns [`LexiconError::Sqlite`] if initialization or schema migration fails.
    #[allow(clippy::too_many_lines)]
    pub fn open_sqlite(db_path: &Path) -> Result<Self, LexiconError> {
        if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(db_path)?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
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
             );",
        )?;
        // Non-destructive schema migration for existing `voice_debug_log` databases.
        for col in [
            "ALTER TABLE voice_debug_log ADD COLUMN app_version TEXT NOT NULL DEFAULT ''",
            "ALTER TABLE voice_debug_log ADD COLUMN model_version TEXT NOT NULL DEFAULT ''",
            "ALTER TABLE voice_debug_log ADD COLUMN stage_trace TEXT NOT NULL DEFAULT ''",
        ] {
            let _ = conn.execute(col, []);
        }

        let mut store = Self::new();
        store.load_tables_from_conn(&conn)?;
        store.conn = Some(conn);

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

    #[allow(clippy::too_many_lines)]
    fn load_tables_from_conn(&mut self, conn: &Connection) -> rusqlite::Result<()> {
        self.habits.clear();
        self.custom_words.clear();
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

        {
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
        }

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
                let suppressed = suppressed_i64 != 0;
                if suppressed {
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
        self.boost_keyboard_from_consolidated_ram();
        Ok(())
    }

    fn upsert_negative_override_ram(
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
    }

    /// Demotes or purges a misrecognized surface from `user_habits` when the user explicitly
    /// corrects it (`old_span -> new_span`), preventing ASR hallucinations or typos from
    /// self-poisoning future Pinyin or Voice context biasing.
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
            if let Some(conn) = &self.conn
                && let Ok(mut stmt) = conn
                    .prepare_cached("DELETE FROM user_habits WHERE reading = ?1 AND surface = ?2")
            {
                let _ = stmt.execute(params![reading, surface]);
            }
        } else {
            self.revert_commit(reading, surface);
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

    /// Returns the number of learned `(reading, surface)` habits in RAM.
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

    fn persist_cleared_before(conn: &Connection, epoch_secs: u64) -> rusqlite::Result<()> {
        conn.prepare_cached(
            "INSERT INTO sync_meta (key, value) VALUES ('cleared_before_epoch', ?1)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        )?
        .execute(params![epoch_secs.to_string()])?;
        Ok(())
    }

    fn rebuild_custom_phrase_index(&mut self) {
        self.custom_words.clear();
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

    /// Exports a portable, privacy-safe [`UserSyncSnapshot`] containing only learned language
    /// habits, bigrams, app affinities, and negative overrides (never raw logs or audio).
    #[must_use]
    pub fn export_sync_snapshot(&self) -> UserSyncSnapshot {
        let mut habits: Vec<UserSyncHabit> = self
            .habits
            .iter()
            .map(|(PairKey(reading, surface), h)| UserSyncHabit {
                reading: reading.clone(),
                surface: surface.clone(),
                weight: h.weight,
                last_used_secs: h.last_used_epoch_secs,
                commit_count: h.commit_count,
            })
            .collect();
        habits.sort_by(|a, b| {
            a.reading
                .cmp(&b.reading)
                .then_with(|| a.surface.cmp(&b.surface))
        });

        let mut user_bigrams: Vec<UserSyncBigram> = self
            .user_bigrams
            .iter()
            .flat_map(|(prev, nexts)| {
                nexts.iter().map(move |(next, count, ts)| UserSyncBigram {
                    prev_surface: prev.clone(),
                    next_surface: next.clone(),
                    count: *count,
                    last_used_secs: *ts,
                })
            })
            .collect();
        user_bigrams.sort_by(|a, b| {
            a.prev_surface
                .cmp(&b.prev_surface)
                .then_with(|| a.next_surface.cmp(&b.next_surface))
        });

        let mut app_affinity: Vec<UserSyncAppAffinity> = self
            .app_affinity
            .iter()
            .map(|(PairKey(app, surface), count)| UserSyncAppAffinity {
                app_bundle_id: app.clone(),
                surface: surface.clone(),
                count: *count,
            })
            .collect();
        app_affinity.sort_by(|a, b| {
            a.app_bundle_id
                .cmp(&b.app_bundle_id)
                .then_with(|| a.surface.cmp(&b.surface))
        });

        let mut negative_feedback: Vec<UserSyncNegativeFeedback> = self
            .negative_overrides
            .iter()
            .flat_map(|(r, list)| {
                list.iter()
                    .map(move |(rej, pref, count)| UserSyncNegativeFeedback {
                        reading: r.clone(),
                        rejected_surface: rej.clone(),
                        preferred_surface: pref.clone(),
                        count: *count,
                    })
            })
            .collect();
        negative_feedback.sort_by(|a, b| {
            a.reading
                .cmp(&b.reading)
                .then_with(|| a.rejected_surface.cmp(&b.rejected_surface))
                .then_with(|| a.preferred_surface.cmp(&b.preferred_surface))
        });

        let exported_at_secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());

        UserSyncSnapshot {
            version: 1,
            exported_at_secs,
            cleared_before_epoch: self.cleared_before_epoch,
            habits,
            user_bigrams,
            app_affinity,
            negative_feedback,
        }
    }

    /// Performs an idempotent, lossless incremental merge of a `.chimesync` [`UserSyncSnapshot`]
    /// into both RAM indexes and `SQLite` WAL storage using element-wise `max` semantics so
    /// repeated `AirDrop` or iCloud syncs between Mac and iPhone never double-count frequencies
    /// and never resurrect habits cleared before `cleared_before_epoch`.
    ///
    /// # Errors
    ///
    /// Returns a [`rusqlite::Error`] if the backing `SQLite` transaction fails.
    #[allow(clippy::too_many_lines)]
    pub fn import_sync_snapshot(
        &mut self,
        snapshot: UserSyncSnapshot,
    ) -> rusqlite::Result<UserSyncImportReport> {
        let mut habits_merged = 0usize;
        let mut bigrams_merged = 0usize;
        let mut app_affinity_merged = 0usize;
        let mut negative_feedback_merged = 0usize;

        let local_cleared_before = self.cleared_before_epoch;
        let effective_clear = local_cleared_before.max(snapshot.cleared_before_epoch);

        if let Some(conn) = &self.conn {
            conn.execute_batch("BEGIN IMMEDIATE;")?;
        }

        let merge_result: rusqlite::Result<()> = (|| {
            if effective_clear > local_cleared_before {
                self.cleared_before_epoch = effective_clear;
                let before_len = self.habits.len();
                self.habits
                    .retain(|_, habit| habit.last_used_epoch_secs >= effective_clear);
                if self.habits.len() != before_len {
                    self.rebuild_custom_phrase_index();
                }
                self.user_bigrams.retain(|_, list| {
                    list.retain(|(_, _, ts)| *ts >= effective_clear);
                    !list.is_empty()
                });
                if let Some(conn) = &self.conn {
                    Self::persist_cleared_before(conn, effective_clear)?;
                    let cutoff = i64::try_from(effective_clear).unwrap_or(i64::MAX);
                    conn.prepare_cached("DELETE FROM user_habits WHERE last_used_secs < ?1")?
                        .execute(params![cutoff])?;
                    conn.prepare_cached("DELETE FROM user_bigrams WHERE last_used_secs < ?1")?
                        .execute(params![cutoff])?;
                }
            }

            for h in snapshot.habits {
                if h.reading.is_empty()
                    || h.surface.is_empty()
                    || !h.weight.is_finite()
                    || h.last_used_secs < effective_clear
                {
                    continue;
                }
                let weight = h.weight.clamp(0.0, 20.0);
                let count = h.commit_count.max(1);
                let key = PairKey(h.reading.clone(), h.surface.clone());
                let merged = match self.habits.get(&key) {
                    Some(existing) => UserHabit {
                        weight: existing.weight.max(weight),
                        last_used_epoch_secs: existing.last_used_epoch_secs.max(h.last_used_secs),
                        commit_count: existing.commit_count.max(count),
                    },
                    None => UserHabit {
                        weight,
                        last_used_epoch_secs: h.last_used_secs,
                        commit_count: count,
                    },
                };
                self.index_custom_phrase(&h.reading, &h.surface, merged.weight);
                self.habits.insert(key, merged.clone());
                if let Some(conn) = &self.conn {
                    conn.prepare_cached(
                        "INSERT INTO user_habits (reading, surface, weight, last_used_secs, \
                         commit_count)
                         VALUES (?1, ?2, ?3, ?4, ?5)
                         ON CONFLICT(reading, surface) DO UPDATE SET
                           weight = MAX(weight, excluded.weight),
                           last_used_secs = MAX(last_used_secs, excluded.last_used_secs),
                           commit_count = MAX(commit_count, excluded.commit_count)",
                    )?
                    .execute(params![
                        h.reading,
                        h.surface,
                        merged.weight,
                        merged.last_used_epoch_secs.cast_signed(),
                        merged.commit_count.cast_signed(),
                    ])?;
                }
                habits_merged += 1;
            }

            for b in snapshot.user_bigrams {
                if b.prev_surface.is_empty()
                    || b.next_surface.is_empty()
                    || b.count == 0
                    || b.last_used_secs < effective_clear
                {
                    continue;
                }
                let list = self.user_bigrams.entry(b.prev_surface.clone()).or_default();
                let (merged_count, merged_ts) = if let Some(existing) =
                    list.iter_mut().find(|(n, _, _)| *n == b.next_surface)
                {
                    existing.1 = existing.1.max(b.count);
                    existing.2 = existing.2.max(b.last_used_secs);
                    (existing.1, existing.2)
                } else {
                    list.push((b.next_surface.clone(), b.count, b.last_used_secs));
                    (b.count, b.last_used_secs)
                };
                if let Some(conn) = &self.conn {
                    conn.prepare_cached(
                        "INSERT INTO user_bigrams (prev_surface, next_surface, count, \
                         last_used_secs)
                         VALUES (?1, ?2, ?3, ?4)
                         ON CONFLICT(prev_surface, next_surface) DO UPDATE SET
                           count = MAX(count, excluded.count),
                           last_used_secs = MAX(last_used_secs, excluded.last_used_secs)",
                    )?
                    .execute(params![
                        b.prev_surface,
                        b.next_surface,
                        merged_count,
                        merged_ts.cast_signed()
                    ])?;
                }
                bigrams_merged += 1;
            }
            for list in self.user_bigrams.values_mut() {
                list.sort_by(|x, y| y.1.cmp(&x.1).then_with(|| y.2.cmp(&x.2)));
            }

            for a in snapshot.app_affinity {
                if a.app_bundle_id.is_empty() || a.surface.is_empty() || a.count == 0 {
                    continue;
                }
                let key = PairKey(a.app_bundle_id.clone(), a.surface.clone());
                let entry = self.app_affinity.entry(key).or_insert(0);
                *entry = (*entry).max(a.count);
                let merged_count = *entry;
                if let Some(conn) = &self.conn {
                    conn.prepare_cached(
                        "INSERT INTO app_affinity (app_bundle_id, surface, count)
                         VALUES (?1, ?2, ?3)
                         ON CONFLICT(app_bundle_id, surface) DO UPDATE SET
                           count = MAX(count, excluded.count)",
                    )?
                    .execute(params![
                        a.app_bundle_id,
                        a.surface,
                        merged_count
                    ])?;
                }
                app_affinity_merged += 1;
            }

            for nf in snapshot.negative_feedback {
                if nf.reading.is_empty()
                    || nf.rejected_surface.is_empty()
                    || nf.preferred_surface.is_empty()
                    || nf.count == 0
                {
                    continue;
                }
                let merged_count = self.upsert_negative_override_ram(
                    &nf.reading,
                    &nf.rejected_surface,
                    &nf.preferred_surface,
                    nf.count,
                    false,
                );
                if let Some(conn) = &self.conn {
                    conn.prepare_cached(
                        "INSERT INTO negative_feedback (reading, rejected_surface, \
                         preferred_surface, count)
                         VALUES (?1, ?2, ?3, ?4)
                         ON CONFLICT(reading, rejected_surface, preferred_surface) DO UPDATE SET
                           count = MAX(count, excluded.count)",
                    )?
                    .execute(params![
                        nf.reading,
                        nf.rejected_surface,
                        nf.preferred_surface,
                        merged_count,
                    ])?;
                }
                negative_feedback_merged += 1;
            }

            Ok(())
        })();

        if let Some(conn) = &self.conn {
            if merge_result.is_ok() {
                conn.execute_batch("COMMIT;")?;
            } else {
                let _ = conn.execute_batch("ROLLBACK;");
                // Re-sync RAM from SQLite so partial failure never leaves RAM ahead of disk.
                let _ = self.reload_from_db();
            }
        }
        merge_result?;

        Ok(UserSyncImportReport {
            habits_merged,
            bigrams_merged,
            app_affinity_merged,
            negative_feedback_merged,
            total_habits: self.habits.len(),
        })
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

    fn index_custom_phrase(&mut self, reading: &str, surface: &str, weight: f32) {
        let _ = self.reading_trie.update(reading, 1);
        let list = self.custom_words.entry(reading.to_string()).or_default();
        if let Some(existing) = list.iter_mut().find(|(s, _)| s == surface) {
            existing.1 = weight;
        } else {
            list.push((surface.to_string(), weight));
        }
        list.sort_by(|a, b| b.1.total_cmp(&a.1));
    }

    fn decay_weight(weight: f32, last_secs: u64, now_secs: u64) -> f32 {
        let elapsed_days =
            f64::from(u32::try_from(now_secs.saturating_sub(last_secs)).unwrap_or(u32::MAX))
                / 86_400.0;
        #[allow(clippy::cast_possible_truncation)]
        let factor = (-0.0495 * elapsed_days).exp() as f32;
        weight * factor
    }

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
        let mut suppressed_map: HashMap<String, String> = HashMap::new();
        for (rk, (surf, rej_cnt)) in rejected_counts {
            let pref_cnt = preferred_counts.get(&rk).copied().unwrap_or(0);
            if rej_cnt > pref_cnt {
                suppressed_map.insert(rk, surf);
            }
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
    fn boost_keyboard_from_consolidated_ram(&mut self) {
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

    /// Runs automatic, idempotent silent schema migration for `RFC-121`, mining historical
    /// implicit edits into `personal_confusion_map` once when upgrading an existing
    /// `user_store.db`.
    fn migrate_personalization_silent(&mut self, now_secs: u64) -> usize {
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

fn normalize_entity_key(surface: &str) -> String {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_persist_habits_and_negative_feedback_in_sqlite_wal() {
        let dir = tempfile::tempdir().unwrap_or_else(|_| std::process::abort());
        let db_path = dir.path().join("user_store.db");

        {
            let mut store =
                UserStore::open_sqlite(&db_path).unwrap_or_else(|_| std::process::abort());
            store.record_commit("wsm", "为什么呢", "com.tencent.xinWeChat", 1_000);
            store.record_negative_feedback("shishi", "事实", "试试");
            store.record_negative_feedback("shishi", "事实", "试试");
        }

        let reloaded = UserStore::open_sqlite(&db_path).unwrap_or_else(|_| std::process::abort());
        assert_eq!(reloaded.habit_count(), 1);
        assert_eq!(reloaded.lookup_custom_phrases("wsm")[0].0, "为什么呢");

        let preferred_boost =
            reloaded.score_boost("shishi", "试试", "com.tencent.xinWeChat", 1_050);
        let rejected_boost = reloaded.score_boost("shishi", "事实", "com.tencent.xinWeChat", 1_050);
        assert!(preferred_boost - rejected_boost > 3.0);
    }

    #[test]
    fn test_should_export_and_idempotently_merge_user_sync_snapshot() {
        let dir = tempfile::tempdir().unwrap_or_else(|_| std::process::abort());
        let mac_db = dir.path().join("mac.db");
        let ios_db = dir.path().join("ios.db");

        let snapshot = {
            let mut mac = UserStore::open_sqlite(&mac_db).unwrap_or_else(|_| std::process::abort());
            mac.record_commit("shoujinti", "瘦金体", "com.tencent.xinWeChat", 2_000);
            mac.record_bigram("宋徽宗", "瘦金体", 2_000);
            mac.record_negative_feedback("yuankai", "圆凯", "颜楷");
            mac.export_sync_snapshot()
        };
        assert_eq!(snapshot.version, 1);
        assert_eq!(snapshot.habits.len(), 1);
        assert_eq!(snapshot.user_bigrams.len(), 1);
        assert_eq!(snapshot.negative_feedback.len(), 1);

        let mut ios = UserStore::open_sqlite(&ios_db).unwrap_or_else(|_| std::process::abort());
        ios.record_commit("lanling", "兰亭行楷", "ios.keyboard", 1_500);

        let report1 = ios
            .import_sync_snapshot(snapshot.clone())
            .unwrap_or_else(|_| std::process::abort());
        assert_eq!(report1.habits_merged, 1);
        assert_eq!(report1.bigrams_merged, 1);
        assert_eq!(report1.total_habits, 2);

        // Idempotent re-import must not inflate counts or duplicate rows.
        let report2 = ios
            .import_sync_snapshot(snapshot)
            .unwrap_or_else(|_| std::process::abort());
        assert_eq!(report2.total_habits, 2);

        // Second handle simulating live keyboard extension picks up synced habits via
        // reload_from_db.
        let mut live_kbd =
            UserStore::open_sqlite(&ios_db).unwrap_or_else(|_| std::process::abort());
        live_kbd
            .reload_from_db()
            .unwrap_or_else(|_| std::process::abort());
        assert_eq!(live_kbd.habit_count(), 2);
        assert_eq!(live_kbd.lookup_custom_phrases("shoujinti")[0].0, "瘦金体");
    }

    #[test]
    fn test_should_suppress_cleared_habits_and_bigrams_across_sync() {
        let dir = tempfile::tempdir().unwrap_or_else(|_| std::process::abort());
        let mac_db = dir.path().join("mac_tombstone.db");
        let ios_db = dir.path().join("ios_tombstone.db");

        // 1. Both devices start with old habits/bigrams from t = 1_000.
        let mut mac = UserStore::open_sqlite(&mac_db).unwrap_or_else(|_| std::process::abort());
        mac.record_commit("jiuci", "旧词", "com.apple.Notes", 1_000);
        mac.record_bigram("昨天", "旧词", 1_000);
        let stale_mac_snapshot = mac.export_sync_snapshot();

        let mut ios = UserStore::open_sqlite(&ios_db).unwrap_or_else(|_| std::process::abort());
        ios.record_commit("jiuci", "旧词", "ios.keyboard", 1_000);
        ios.record_bigram("昨天", "旧词", 1_000);
        ios.record_commit("xinci", "新词", "ios.keyboard", 3_000);
        ios.record_bigram("明天", "新词", 3_000);

        // 2. Mac clears all habits at t = 2_000, then learns a post-clear habit at t = 2_500.
        mac.clear_all_at(2_000);
        assert_eq!(mac.cleared_before_epoch(), 2_000);
        assert_eq!(mac.habit_count(), 0);
        mac.record_commit("houxu", "后续词", "com.apple.Notes", 2_500);
        let cleared_mac_snapshot = mac.export_sync_snapshot();
        assert_eq!(cleared_mac_snapshot.cleared_before_epoch, 2_000);

        // 3. Re-importing stale snapshot into Mac must NOT resurrect pre-clear items.
        let stale_res = mac
            .import_sync_snapshot(stale_mac_snapshot.clone())
            .unwrap_or_else(|_| std::process::abort());
        assert_eq!(stale_res.habits_merged, 0);
        assert_eq!(stale_res.bigrams_merged, 0);
        assert_eq!(mac.habit_count(), 1);
        assert_eq!(mac.lookup_custom_phrases("jiuci"), []);
        assert_eq!(mac.bigram_boost("昨天", "旧词"), 0.0);

        // 4. iPhone imports Mac's post-clear snapshot: local items < 2_000 are pruned, items >=
        //    2_000 survive, and Mac's new item at 2_500 merges cleanly.
        let ios_res = ios
            .import_sync_snapshot(cleared_mac_snapshot)
            .unwrap_or_else(|_| std::process::abort());
        assert_eq!(ios_res.habits_merged, 1);
        assert_eq!(ios.cleared_before_epoch(), 2_000);
        assert_eq!(ios.habit_count(), 2);
        assert_eq!(ios.lookup_custom_phrases("jiuci"), []);
        assert_eq!(ios.lookup_custom_phrases("xinci")[0].0, "新词");
        assert_eq!(ios.lookup_custom_phrases("houxu")[0].0, "后续词");
        assert_eq!(ios.bigram_boost("昨天", "旧词"), 0.0);
        assert!(ios.bigram_boost("明天", "新词") > 0.0);

        // 5. Reopening SQLite preserves `cleared_before_epoch` and pruned rows durably.
        drop(ios);
        let mut reopened_ios =
            UserStore::open_sqlite(&ios_db).unwrap_or_else(|_| std::process::abort());
        assert_eq!(reopened_ios.cleared_before_epoch(), 2_000);
        assert_eq!(reopened_ios.habit_count(), 2);
        let after_reopen = reopened_ios
            .import_sync_snapshot(stale_mac_snapshot)
            .unwrap_or_else(|_| std::process::abort());
        assert_eq!(after_reopen.habits_merged, 0);
        assert_eq!(after_reopen.bigrams_merged, 0);
        assert_eq!(reopened_ios.lookup_custom_phrases("jiuci"), []);
    }

    #[test]
    fn test_should_deserialize_v1_sync_payload_without_cleared_before_epoch() {
        use serde::{
            Deserialize as _,
            de::{
                DeserializeSeed, MapAccess,
                value::{Error as DeError, MapAccessDeserializer},
            },
        };

        struct LegacyV1Map {
            step: u8,
        }

        impl<'de> MapAccess<'de> for LegacyV1Map {
            type Error = DeError;

            fn next_key_seed<K>(&mut self, seed: K) -> Result<Option<K::Value>, Self::Error>
            where
                K: DeserializeSeed<'de>,
            {
                let key = match self.step {
                    0 => "version",
                    1 => "exported_at_secs",
                    _ => return Ok(None),
                };
                self.step += 1;
                seed.deserialize(serde::de::value::StrDeserializer::new(key))
                    .map(Some)
            }

            fn next_value_seed<V>(&mut self, seed: V) -> Result<V::Value, Self::Error>
            where
                V: DeserializeSeed<'de>,
            {
                match self.step {
                    1 => seed.deserialize(serde::de::value::U32Deserializer::new(1)),
                    2 => seed.deserialize(serde::de::value::U64Deserializer::new(1_700_000_000)),
                    _ => Err(serde::de::Error::custom("unexpected step")),
                }
            }
        }

        let mut snapshot =
            UserSyncSnapshot::deserialize(MapAccessDeserializer::new(LegacyV1Map { step: 0 }))
                .unwrap_or_else(|_| std::process::abort());
        assert_eq!(snapshot.version, 1);
        assert_eq!(snapshot.exported_at_secs, 1_700_000_000);
        assert_eq!(snapshot.cleared_before_epoch, 0);
        assert_eq!(snapshot.habits.len(), 0);

        snapshot.habits.push(UserSyncHabit {
            reading: "chime".to_string(),
            surface: "清鸣".to_string(),
            weight: 2.5,
            last_used_secs: 1_699_999_900,
            commit_count: 3,
        });

        let mut store = UserStore::new();
        let report = store
            .import_sync_snapshot(snapshot)
            .unwrap_or_else(|_| std::process::abort());
        assert_eq!(report.habits_merged, 1);
        assert_eq!(store.lookup_custom_phrases("chime")[0].0, "清鸣");

        // `clear_all()` stamps a non-zero current epoch watermark.
        store.clear_all();
        assert!(store.cleared_before_epoch() > 0);
        assert_eq!(store.habit_count(), 0);
    }

    #[test]
    fn rfc119_daily_consolidation_auto_migrates_filters_noise_and_blocks_self_poisoning() {
        let dir = tempfile::tempdir().unwrap_or_else(|_| std::process::abort());
        let db_path = dir.path().join("legacy_user_store.db");

        // 1. Seed a legacy SQLite DB (without `consolidated_entities`) containing real habits,
        //    terminal noise, an unverified ASR hallucination (`Rapel`), keyboard repairs, and
        //    negative feedback.
        {
            let conn = Connection::open(&db_path).unwrap_or_else(|_| std::process::abort());
            conn.execute_batch(
                "CREATE TABLE user_habits (
                     reading TEXT NOT NULL, surface TEXT NOT NULL, weight REAL NOT NULL,
                     last_used_secs INTEGER NOT NULL, commit_count INTEGER NOT NULL DEFAULT 1,
                     PRIMARY KEY (reading, surface)
                 );
                 CREATE TABLE negative_feedback (
                     reading TEXT NOT NULL, rejected_surface TEXT NOT NULL,
                     preferred_surface TEXT NOT NULL, count INTEGER NOT NULL,
                     PRIMARY KEY (reading, rejected_surface, preferred_surface)
                 );
                 CREATE TABLE app_affinity (
                     app_bundle_id TEXT NOT NULL, surface TEXT NOT NULL, count INTEGER NOT NULL,
                     PRIMARY KEY (app_bundle_id, surface)
                 );
                 CREATE TABLE user_bigrams (
                     prev_surface TEXT NOT NULL, next_surface TEXT NOT NULL,
                     count INTEGER NOT NULL DEFAULT 1, last_used_secs INTEGER NOT NULL DEFAULT 0,
                     PRIMARY KEY (prev_surface, next_surface)
                 );
                 CREATE TABLE typing_samples (
                     id INTEGER PRIMARY KEY AUTOINCREMENT, left_context TEXT NOT NULL,
                     raw_keys TEXT NOT NULL, committed_surface TEXT NOT NULL,
                     app_bundle_id TEXT NOT NULL, created_secs INTEGER NOT NULL
                 );
                 CREATE TABLE voice_debug_log (
                     id INTEGER PRIMARY KEY AUTOINCREMENT, created_ms INTEGER NOT NULL,
                     app_bundle_id TEXT NOT NULL, stop_reason TEXT NOT NULL, audio_ms INTEGER NOT \
                 NULL,
                     pass1_ms INTEGER NOT NULL, pass2_ms INTEGER NOT NULL, pass1_draft TEXT NOT \
                 NULL,
                     rag_terms TEXT NOT NULL, prev_commit TEXT NOT NULL, pass2_raw TEXT NOT NULL,
                     final_text TEXT NOT NULL, noop_guarded INTEGER NOT NULL DEFAULT 0,
                     wav_path TEXT NOT NULL DEFAULT ''
                 );
                 CREATE TABLE input_timeline (
                     id INTEGER PRIMARY KEY AUTOINCREMENT, created_ms INTEGER NOT NULL,
                     modality TEXT NOT NULL, app_bundle_id TEXT NOT NULL, text TEXT NOT NULL,
                     diff_old TEXT NOT NULL DEFAULT '', diff_new TEXT NOT NULL DEFAULT '',
                     voice_log_id INTEGER NOT NULL DEFAULT 0
                 );
                 CREATE TABLE sync_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                 INSERT INTO user_habits VALUES ('mailflow', 'mailflow', 2.0, 1700000000, 2);
                 INSERT INTO user_habits VALUES ('mailflow', 'Mailflow', 4.0, 1700000100, 4);
                 INSERT INTO user_habits VALUES ('rapel', 'Rapel', 1.0, 1700000000, 1);
                 INSERT INTO user_habits VALUES ('ttys', 'ttys017', 3.0, 1700000000, 3);
                 INSERT INTO user_habits VALUES ('hash', 'e2cfe1790', 3.0, 1700000000, 3);
                 INSERT INTO user_habits VALUES ('shiyao', '是要', 5.0, 1700000000, 5);
                 INSERT INTO negative_feedback VALUES ('shoujinti', '受精体', '瘦金体', 3);
                 INSERT INTO app_affinity VALUES ('com.mitchellh.ghostty', 'Mailflow', 3);
                 INSERT INTO app_affinity VALUES ('com.google.Chrome', 'Mailflow', 2);
                 INSERT INTO input_timeline (created_ms, modality, app_bundle_id, text, diff_old, \
                 diff_new)
                 VALUES
                   (1700000200000, 'keyboard_repair', 'com.apple.Notes', '程序君', '陈旭军', \
                 '程序君'),
                   (1700000300000, 'keyboard', 'com.mitchellh.ghostty', 'testing PyTorch and \
                 AceMusic today', '', ''),
                   (1700000400000, 'voice', 'com.mitchellh.ghostty', 'BogusAsrHallucination should \
                 never enter', '', '');",
            )
            .unwrap_or_else(|_| std::process::abort());
        }

        // 2. Opening the legacy DB triggers automatic silent migration + consolidation.
        let store = UserStore::open_sqlite(&db_path).unwrap_or_else(|_| std::process::abort());
        let top: Vec<String> = store
            .top_consolidated_entities(50)
            .into_iter()
            .map(|(s, _)| s)
            .collect();

        // Verified canonical entities promoted (with canonical casing `Mailflow` beating
        // `mailflow`).
        for expected in ["Mailflow", "瘦金体", "程序君", "PyTorch", "AceMusic"] {
            assert!(
                top.iter().any(|t| t == expected),
                "expected verified entity `{expected}` in {top:?}"
            );
        }
        // Noise, stopwords, legacy unverified ASR OOV (`Rapel`), and raw `voice` hallucinations
        // blocked.
        for bad in [
            "mailflow",
            "Rapel",
            "ttys017",
            "e2cfe1790",
            "是要",
            "受精体",
            "陈旭军",
            "BogusAsrHallucination",
        ] {
            assert!(
                !top.iter().any(|t| t == bad),
                "unexpected noise/suppressed term `{bad}` in {top:?}"
            );
        }
        // Explicitly corrected-away slips are marked suppressed.
        assert!(store.is_suppressed_entity("受精体"));
        assert!(store.is_suppressed_entity("陈旭军"));
        // Keyboard custom phrase index automatically gets high-confidence CJK personal entities.
        assert!(
            store
                .lookup_custom_phrases("chengxujun")
                .iter()
                .any(|(s, _)| s == "程序君")
        );
    }

    #[test]
    fn rfc121_silent_migration_confusion_crud_and_snapshot_rollback() {
        let dir = tempfile::tempdir().unwrap_or_else(|_| std::process::abort());
        let db_path = dir.path().join("rfc121_store.db");

        // Seed a legacy DB with a cross-modal voice -> keyboard correction (`哭得 -> CUDA`).
        {
            let legacy = UserStore::open_sqlite(&db_path).unwrap_or_else(|_| std::process::abort());
            legacy.record_timeline_event(
                1_700_000_000_000,
                "voice",
                "com.mitchellh.ghostty",
                "哭得。",
                "",
                "",
                99,
            );
            legacy.record_timeline_event(
                1_700_000_005_000,
                "keyboard",
                "com.mitchellh.ghostty",
                "CUDA",
                "",
                "",
                0,
            );
            // Simulate pre-RFC-121 DB by resetting schema version key.
            if let Some(conn) = &legacy.conn {
                let _ = conn.execute(
                    "DELETE FROM sync_meta WHERE key = 'personalization_schema_version'",
                    [],
                );
                let _ = conn.execute("DELETE FROM personal_confusion_map", []);
            }
        }

        // Re-opening automatically runs silent migration & populates `personal_confusion_map`.
        let mut store = UserStore::open_sqlite(&db_path).unwrap_or_else(|_| std::process::abort());
        assert!(
            store
                .personal_confusions()
                .iter()
                .any(|e| e.slip_norm == "哭得" && e.canonical == "CUDA"),
            "confusions={:?}",
            store.personal_confusions()
        );

        // Snapshot -> add another mapping -> rollback restores previous state cleanly.
        store.snapshot_personalization_before_promotion(1_700_000_000);
        assert!(store.upsert_personal_confusion(
            "F C",
            "RFC",
            "com.mitchellh.ghostty",
            "manual",
            1_700_000_001,
            2,
        ));
        assert!(
            store
                .active_personal_confusions()
                .iter()
                .any(|e| e.slip_norm == "f c" && e.confirm_count == 2)
        );
        assert!(store.set_personal_confusion_enabled("F C", false));
        assert!(
            !store
                .active_personal_confusions()
                .iter()
                .any(|e| e.slip_norm == "f c")
        );
        assert!(store.rollback_personalization_snapshot());
        assert!(
            !store
                .personal_confusions()
                .iter()
                .any(|e| e.slip_norm == "f c")
        );
        assert!(store.delete_personal_confusion("哭得"));
        assert!(store.personal_confusions().is_empty());
    }

    #[test]
    fn issue100_consolidate_preserves_common_char_oov_personal_names() {
        let mut lex = crate::Lexicon::with_builtin_seed();
        // Make individual characters of `张聚夫` and `王晓峰` ultra-frequent (`>= -5.45`)
        // while the 3-char personal names themselves are OOV in the base lexicon.
        for (surf, py) in [
            ("张", "zhang"),
            ("聚", "ju"),
            ("夫", "fu"),
            ("王", "wang"),
            ("晓", "xiao"),
            ("峰", "feng"),
            ("可", "ke"),
            ("以", "yi"),
        ] {
            lex.insert_pinyin_word(surf, py, -3.5, false);
        }
        // Everyday 2-char word already in core lexicon should still be filtered.
        lex.insert_pinyin_word("可以", "ke yi", -2.5, false);

        let mut store = UserStore::new();
        let now = 1_700_100_000;
        // Repeated commits of common-char OOV personal name `王晓峰` (no repair_hits).
        for i in 0..5 {
            store.record_commit("whxnfg", "王晓峰", "com.tencent.xinWeChat", now + i);
        }
        // Negative-feedback + habit for `张聚夫`.
        for i in 0..4 {
            store.record_commit("vhjufu", "张聚夫", "com.tencent.xinWeChat", now + i);
        }
        store.record_negative_feedback("vhjufu", "长居府", "张聚夫");
        // Everyday prose word should remain filtered out.
        for i in 0..10 {
            store.record_commit("keyi", "可以", "com.apple.Notes", now + i);
        }

        let rep = store.consolidate_entities_with_lexicon(Some(&lex), now + 100, true);
        assert!(rep.ran);
        let names: Vec<&str> = store
            .consolidated_entities()
            .iter()
            .map(|e| e.canonical.as_str())
            .collect();
        assert!(
            names.contains(&"张聚夫"),
            "negative-feedback OOV name must survive consolidation: {names:?}"
        );
        assert!(
            names.contains(&"王晓峰"),
            "repeated-habit OOV name must survive consolidation: {names:?}"
        );
        assert!(
            !names.contains(&"可以"),
            "everyday high-freq prose word must still be filtered: {names:?}"
        );
    }
}
