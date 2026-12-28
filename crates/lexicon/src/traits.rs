//! Read-only lexicon query and adaptive habit-memory traits decoupling decoders, neural merge
//! policies, and voice/entity classifiers from concrete `Lexicon` and `UserStore` storage
//! internals.

use chime_phonetics::{ShuangpinScheme, SyllableId};

use crate::{Lexicon, PersonalCandidateAuthority, PersonalRerankerWeights, UserStore, WordEntry};

/// Read-only lookup contract over layered static `.imedict` packs and dynamic overlay entries.
///
/// Consumed generically (`<L: StaticLexiconLookup + ?Sized>`) on hot paths so Rust monomorphizes
/// calls with zero dynamic dispatch overhead while allowing lightweight stub implementations in
/// unit tests.
pub trait StaticLexiconLookup {
    /// Queries exact `syllables` across static layers and dynamic overlay.
    fn lookup_exact(&self, syllables: &[SyllableId]) -> Vec<WordEntry>;

    /// Zero-allocation exact lookup of `surface` under `syllables` across static layers
    /// (excluding user-imported dictionary packs).
    fn lookup_exact_static_surface_log_prob(
        &self,
        syllables: &[SyllableId],
        surface: &str,
    ) -> Option<f32>;

    /// Zero-allocation heteronym-aware lookup of a pure-CJK `surface` (`1..=6` chars) across
    /// static layers (excluding user-imported dictionary packs).
    fn lookup_cjk_static_log_prob(&self, surface: &str) -> Option<f32>;

    /// Returns whether `(raw_lower, surface)` matches any user-imported `.imedict` pack under
    /// `scheme`.
    fn is_user_dict_match(&self, raw_lower: &str, surface: &str, scheme: ShuangpinScheme) -> bool;

    /// Returns bigram co-occurrence bonus for `(prev, next)`.
    fn bigram_bonus(&self, prev: &str, next: &str) -> f32;
}

impl StaticLexiconLookup for Lexicon {
    #[inline]
    fn lookup_exact(&self, syllables: &[SyllableId]) -> Vec<WordEntry> {
        Self::lookup_exact(self, syllables)
    }

    #[inline]
    fn lookup_exact_static_surface_log_prob(
        &self,
        syllables: &[SyllableId],
        surface: &str,
    ) -> Option<f32> {
        Self::lookup_exact_static_surface_log_prob(self, syllables, surface)
    }

    #[inline]
    fn lookup_cjk_static_log_prob(&self, surface: &str) -> Option<f32> {
        Self::lookup_cjk_static_log_prob(self, surface)
    }

    #[inline]
    fn is_user_dict_match(&self, raw_lower: &str, surface: &str, scheme: ShuangpinScheme) -> bool {
        Self::is_user_dict_match(self, raw_lower, surface, scheme)
    }

    #[inline]
    fn bigram_bonus(&self, prev: &str, next: &str) -> f32 {
        Self::bigram_bonus(self, prev, next)
    }
}

/// Returns `true` when a multi-character pure-CJK candidate (`2..=4` chars, or an exact static
/// dictionary phrase/idiom of any length) is backed by real static dictionary words rather than an
/// unlexiconed character-by-character stitch (`中果`, `我急拥`, `输入发`, `握喜欢`).
///
/// Used by Stage-1 (`finalize.rs`) so unguided Viterbi single-char perturbations on `5+` char
/// sentences yield Slot #2 immediately to prefix words.
pub fn is_lexically_grounded_cjk<L: StaticLexiconLookup + ?Sized>(lexicon: &L, text: &str) -> bool {
    let chars: Vec<char> = text.chars().collect();
    let len = chars.len();
    if len < 2 || !chars.iter().all(|c| ('\u{4E00}'..='\u{9FA5}').contains(c)) {
        return false;
    }
    if lexicon.lookup_cjk_static_log_prob(text).is_some() {
        return true;
    }
    if len == 3 {
        let head2: String = chars[..2].iter().collect();
        let tail2: String = chars[1..].iter().collect();
        return lexicon
            .lookup_cjk_static_log_prob(&head2)
            .is_some_and(|lp| lp >= -5.60)
            || lexicon
                .lookup_cjk_static_log_prob(&tail2)
                .is_some_and(|lp| lp >= -5.60);
    }
    if len == 4 {
        let head2: String = chars[..2].iter().collect();
        let tail2: String = chars[2..].iter().collect();
        let head3: String = chars[..3].iter().collect();
        let tail3: String = chars[1..].iter().collect();
        return (lexicon
            .lookup_cjk_static_log_prob(&head2)
            .is_some_and(|lp| lp >= -5.80)
            && lexicon
                .lookup_cjk_static_log_prob(&tail2)
                .is_some_and(|lp| lp >= -5.80))
            || lexicon
                .lookup_cjk_static_log_prob(&head3)
                .is_some_and(|lp| lp >= -5.60)
            || lexicon
                .lookup_cjk_static_log_prob(&tail3)
                .is_some_and(|lp| lp >= -5.60);
    }
    false
}

/// Extends [`is_lexically_grounded_cjk`] to multi-word CJK sentences (`len >= 5`) for neural
/// Route-A candidate gating (`route_a.rs`): uses word-coverage DP over `2..=4` char static
/// dictionary words (`lp >= -6.20`, capped at 24 chars) so valid fuzzy/exact sentences
/// (`审计结果如何` -> `审计+结果+如何`) stay grounded on Page 1 while forced-beam gibberish
/// (`中果人明很号`) is rejected.
pub fn is_lexically_grounded_cjk_sentence<L: StaticLexiconLookup + ?Sized>(
    lexicon: &L,
    text: &str,
) -> bool {
    if is_lexically_grounded_cjk(lexicon, text) {
        return true;
    }
    let chars: Vec<char> = text.chars().collect();
    let len = chars.len();
    if len < 5 || !chars.iter().all(|c| ('\u{4E00}'..='\u{9FA5}').contains(c)) {
        return false;
    }
    let capped = len.min(24);
    let mut dp = [0usize; 25];
    for i in 1..=capped {
        dp[i] = dp[i - 1];
        let max_w = 4.min(i);
        for w in 2..=max_w {
            let span: String = chars[(i - w)..i].iter().collect();
            if lexicon
                .lookup_cjk_static_log_prob(&span)
                .is_some_and(|lp| lp >= -6.20)
            {
                dp[i] = dp[i].max(dp[i - w] + w);
            }
        }
    }
    dp[capped] * 3 >= capped * 2
}

/// Calibrates a Route-A `DynamicEntity` span prior boost against static dictionary frequency.
///
/// Route-A dynamic entity spans inject an unconditional log-prob boost directly inside neural beam
/// search. OOV personal names and domain jargon (`陈晓岚`, `落墨`, `瘦金体`) genuinely need that
/// prior to survive early-beam pruning, and rare specialized words (`lp < -5.20`) benefit from a
/// bounded nudge (`<= 1.20 nats`). Everyday common dictionary words (`升级`, `试试`, `同意`,
/// `结果`), however, already carry high native LM probability: injecting `+2.1..+4.2 nats` into
/// every longer sentence overrides `BI-12L` contextual semantics and suppresses enabled fuzzy
/// Pinyin (`shengjijieguoruhe` -> `审计结果如何`). Returns `None` for everyday common dictionary
/// words so they decode purely via neural LM + calibrated post-beam habit fusion.
pub fn calibrate_cjk_dynamic_entity_boost<L: StaticLexiconLookup + ?Sized>(
    lexicon: &L,
    surface: &str,
    raw_boost: f32,
) -> Option<f32> {
    const COMMON_WORD_LOG_PROB: f32 = -5.20;
    if !surface
        .chars()
        .all(|c| ('\u{4E00}'..='\u{9FA5}').contains(&c))
    {
        return Some(raw_boost);
    }
    match lexicon.lookup_cjk_static_log_prob(surface) {
        None => Some(raw_boost),
        Some(lp) if lp < COMMON_WORD_LOG_PROB => Some((raw_boost * 0.35).min(1.20)),
        Some(_) => None,
    }
}

/// Lifecycle-symmetric personal habit memory boundary decoupling decoders, merge policies, and
/// session commit/undo paths from `SQLite` WAL + `Cedar` trie internals.
///
/// Every write (`record_commit`) has an explicit symmetric undo (`revert_commit_for_app`) and
/// clean query surface (`lookup_custom_phrases`, `candidate_authority`, `score_boost`,
/// `app_affinity_count`). Hot paths consume `<H: HabitMemoryPort + ?Sized>` so calls remain
/// statically dispatched with zero heap allocation.
pub trait HabitMemoryPort {
    /// Records a positive commit for `(reading, surface)` in `app_bundle_id` at `now_secs`.
    fn record_commit(&mut self, reading: &str, surface: &str, app_bundle_id: &str, now_secs: u64);

    /// Symmetrically reverts a commit across habits, custom phrase indexes, and per-app affinity.
    fn revert_commit_for_app(&mut self, reading: &str, surface: &str, app_bundle_id: &str);

    /// Records explicit negative feedback (`rejected` -> `preferred`) for `reading`.
    fn record_negative_feedback(&mut self, reading: &str, rejected: &str, preferred: &str);

    /// Returns custom user-coined phrases indexed under exact `reading`.
    fn lookup_custom_phrases(&self, reading: &str) -> &[(String, f32)];

    /// Returns user-learned phrases whose derived initialism (`简拼`) matches `skeleton`
    /// (`(source_reading, surface, weight)`, sorted by descending weight).
    fn lookup_custom_abbrevs(&self, _skeleton: &str) -> &[(String, String, f32)] {
        &[]
    }

    /// Returns personal authority signals for `(reading, surface)` at `now_secs`.
    fn candidate_authority(
        &self,
        reading: &str,
        surface: &str,
        now_secs: u64,
    ) -> PersonalCandidateAuthority;

    /// Returns the dynamic score delta for `(reading, surface)` in `app_bundle_id` at `now_secs`.
    fn score_boost(&self, reading: &str, surface: &str, app_bundle_id: &str, now_secs: u64) -> f32;

    /// Returns the observed commit count for `surface` inside `app_bundle_id`.
    fn app_affinity_count(&self, app_bundle_id: &str, surface: &str) -> u32;

    /// Returns the dynamic user bigram transition bonus for `(prev_surface -> next_surface)`.
    fn bigram_boost(&self, prev_surface: &str, next_surface: &str) -> f32;

    /// Returns the active L2-anchored personal keyboard reranker weights (`clade:RFC-121`).
    fn personal_reranker(&self) -> &PersonalRerankerWeights;
}

impl HabitMemoryPort for UserStore {
    #[inline]
    fn record_commit(&mut self, reading: &str, surface: &str, app_bundle_id: &str, now_secs: u64) {
        Self::record_commit(self, reading, surface, app_bundle_id, now_secs);
    }

    #[inline]
    fn revert_commit_for_app(&mut self, reading: &str, surface: &str, app_bundle_id: &str) {
        Self::revert_commit_for_app(self, reading, surface, app_bundle_id);
    }

    #[inline]
    fn record_negative_feedback(&mut self, reading: &str, rejected: &str, preferred: &str) {
        Self::record_negative_feedback(self, reading, rejected, preferred);
    }

    #[inline]
    fn lookup_custom_phrases(&self, reading: &str) -> &[(String, f32)] {
        Self::lookup_custom_phrases(self, reading)
    }

    #[inline]
    fn lookup_custom_abbrevs(&self, skeleton: &str) -> &[(String, String, f32)] {
        Self::lookup_custom_abbrevs(self, skeleton)
    }

    #[inline]
    fn candidate_authority(
        &self,
        reading: &str,
        surface: &str,
        now_secs: u64,
    ) -> PersonalCandidateAuthority {
        Self::candidate_authority(self, reading, surface, now_secs)
    }

    #[inline]
    fn score_boost(&self, reading: &str, surface: &str, app_bundle_id: &str, now_secs: u64) -> f32 {
        Self::score_boost(self, reading, surface, app_bundle_id, now_secs)
    }

    #[inline]
    fn app_affinity_count(&self, app_bundle_id: &str, surface: &str) -> u32 {
        Self::app_affinity_count(self, app_bundle_id, surface)
    }

    #[inline]
    fn bigram_boost(&self, prev_surface: &str, next_surface: &str) -> f32 {
        Self::bigram_boost(self, prev_surface, next_surface)
    }

    #[inline]
    fn personal_reranker(&self) -> &PersonalRerankerWeights {
        Self::personal_reranker(self)
    }
}
