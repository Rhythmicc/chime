//! Public data transfer objects, sync snapshot schema, and entity consolidation types for
//! [`super::UserStore`].

use serde::{Deserialize, Serialize};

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

/// Summary returned after an idempotent `.chimesync` merge into [`super::UserStore`].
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
/// common, fixing GitHub #100; v4 prevents everyday dictionary words and established keyboard
/// habits from being falsely marked `suppressed = 1` after isolated contextual homophone edits).
pub const ENTITY_CONSOLIDATION_VERSION: u32 = 4;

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
    /// Whether `commit_count`/`decayed_weight` were resolved via a derived initialism (`lyd` ->
    /// `liyida` -> `李易达`) rather than a direct commit under `reading`.
    pub is_derived_abbrev: bool,
    /// Whether `surface` is an active (non-suppressed) consolidated personal entity.
    pub is_consolidated: bool,
}
