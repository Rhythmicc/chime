//! Route A neural constrained beam dispatch, Bayesian fusion merge, and Stage-2 budget reranking
//! extracted from `crates/core/src/lib.rs` (`clade:RFC-64` M5.4).

use std::{
    collections::HashMap,
    time::{Duration, Instant},
};

use chime_decoder::{Candidate, MatchKind};
use chime_neural::{AsyncRerankHandle, RerankJob, RouteADecodeRequest, ScoringMode};
use chime_phonetics::{ShuangpinScheme, shuangpin::shuangpin_initial_mask};

use crate::{ChimeEngine, RouteADispatch, TimingBudgetConfig, has_incomplete_syllable_tail};

/// Interleaves multi-syllable partial prefix words, the top 6 everyday single chars of syllable #1,
/// remaining full-span `overflow` alternatives (`#2..#12`), and the rare Unihan single-character
/// tail (`#7..#180`) so desired full-span words always land on Page 1–2 instead of Page 8+, while
/// preserving every rare character for paging and 5×5 grid expansion.
fn interleave_partial_and_overflow(
    mut lead_full: Vec<Candidate>,
    middle_partial: Vec<Candidate>,
    overflow: Vec<Candidate>,
    raw_fallback: Vec<Candidate>,
) -> Vec<Candidate> {
    const FRONT_SINGLE_CHAR_CAP: usize = 6;
    let mut front_partial: Vec<Candidate> = Vec::with_capacity(middle_partial.len().min(16));
    let mut rare_single_tail: Vec<Candidate> = Vec::new();
    let mut single_seen = 0usize;
    for cand in middle_partial {
        if cand.text.chars().count() == 1 {
            if single_seen < FRONT_SINGLE_CHAR_CAP {
                front_partial.push(cand);
                single_seen += 1;
            } else {
                rare_single_tail.push(cand);
            }
        } else {
            front_partial.push(cand);
        }
    }
    lead_full.extend(front_partial);
    lead_full.extend(overflow);
    lead_full.extend(rare_single_tail);
    lead_full.extend(raw_fallback);
    lead_full
}

impl ChimeEngine {
    #[cfg(feature = "neural-mlx")]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(crate) fn dispatch_route_a(
        &self,
        worker: &AsyncRerankHandle,
        session_id: u64,
        generation_id: u64,
        app_bundle_id: &str,
        effective_left: &str,
        has_right_ctx: bool,
        raw_clone: &str,
        now_epoch_secs: u64,
        burst_coalesce_ms: u64,
        need_cache_checkpoint: bool,
        stage1_cands: &[Candidate],
    ) -> RouteADispatch {
        if !worker.has_constrained_decoder() || raw_clone.is_empty() {
            return RouteADispatch::NotEligible;
        }
        if (self.config.uppercase_triggers_english
            && raw_clone.bytes().any(|b| b.is_ascii_uppercase()))
            || raw_clone
                .bytes()
                .any(|b| b.is_ascii_digit() || matches!(b, b'.' | b'/' | b'_' | b'-'))
        {
            return RouteADispatch::NotEligible;
        }

        let lower_raw = raw_clone.to_ascii_lowercase();
        let has_left_ctx = !effective_left.trim().is_empty();
        let is_single_syl = self.config.scheme == ShuangpinScheme::Full
            && !raw_clone.contains('\'')
            && chime_phonetics::is_valid_syllable(&lower_raw);
        let is_single_syl_ctx = has_left_ctx && is_single_syl;

        // A lone consonant letter (`w`, `n`, `j`, `s`, ...) cannot form a valid Chinese syllable;
        // Stage-1 serves instant 1-letter candidates in <0.3ms with zero MLX CPU/GPU work.
        if raw_clone.len() == 1 && !is_single_syl {
            worker.cancel_in_flight_route_a();
            return RouteADispatch::SkipMidSyllable;
        }

        let mut extra_stage1_candidates: Vec<(String, f32, bool)> = Vec::new();
        let mut has_stage1_exact = false;
        let bm_cfg = self.tuning.beam;
        let ch_cfg = self.tuning.channel;
        for lc in stage1_cands {
            if lc.consumed_bytes == raw_clone.len()
                && matches!(
                    lc.kind,
                    MatchKind::Exact
                        | MatchKind::Fuzzy
                        | MatchKind::TypoCorrected
                        | MatchKind::Abbreviation
                )
            {
                let (chan_cost, is_exact) = match lc.kind {
                    MatchKind::Exact => {
                        has_stage1_exact = true;
                        (0.0, true)
                    }
                    MatchKind::Fuzzy => (
                        -(self.config.fuzzy.fuzzy_penalty + ch_cfg.fuzzy_extra_cost),
                        false,
                    ),
                    MatchKind::Abbreviation => (-1.35, false),
                    _ => (bm_cfg.swap_channel_cost, false),
                };
                if raw_clone.len() >= 2
                    && !is_single_syl
                    && extra_stage1_candidates.len() < 12
                    && !extra_stage1_candidates
                        .iter()
                        .any(|(t, _, _)| t == &lc.text)
                {
                    extra_stage1_candidates.push((lc.text.clone(), chan_cost, is_exact));
                }
            }
        }

        // While the user is mid-syllable (`zhejiged`, `zhongg`, `shangyib`, `wozijix`), the
        // trailing lone consonant (including `n`/`g`/`r` when it cannot extend the preceding
        // syllable) cannot finish a syllable and will be superseded in ~40ms by the next vowel.
        // Skipping doomed GPU dispatch keeps Stage-1 at < 0.3ms, prevents wasting Metal GPU/CPU
        // cycles on bogus multi-pass typo rescues, and preserves `RouteABeamCache` hot!
        let last_b = lower_raw.as_bytes().last().copied().unwrap_or(0);
        let is_exact_canonical = chime_phonetics::can_segment_exact(&lower_raw);
        let is_known_en = self.lexicon.is_known_valid_english(&lower_raw);
        let is_mid_syllable_partial = self.config.scheme == ShuangpinScheme::Full
            && raw_clone.len() >= 4
            && !has_stage1_exact
            && !is_exact_canonical
            && !is_known_en
            && !matches!(last_b, b'a' | b'e' | b'i' | b'o' | b'u' | b'v');
        let prev_is_canonical = is_mid_syllable_partial
            && (chime_phonetics::can_segment_exact(&lower_raw[..lower_raw.len() - 1])
                || (lower_raw.len() >= 5
                    && matches!(&lower_raw[lower_raw.len() - 2..], "zh" | "ch" | "sh")
                    && chime_phonetics::can_segment_exact(&lower_raw[..lower_raw.len() - 2])));
        if prev_is_canonical {
            worker.cancel_in_flight_route_a();
            return RouteADispatch::SkipMidSyllable;
        }

        // Incomplete multi-letter syllable prefix (`zho`, `zhon`, `jintia`, `xua`, `qion`, `nia`)
        // that is NOT a pure consonant abbreviation (`wsm`, `srf`) and NOT a known English word:
        // defer with a 110 ms coalesce window instead of launching immediate multi-pass swap/typo
        // rescues! During continuous typing the next key supersedes it with ZERO CPU/GPU work,
        // while pausing on a genuine typo or half-jianpin still receives full Route A rescue.
        let is_pure_consonant_skel = (2..=6).contains(&lower_raw.len())
            && lower_raw
                .bytes()
                .all(|b| b.is_ascii_lowercase() && !matches!(b, b'a' | b'e' | b'i' | b'o' | b'u'));
        let is_incomplete_tail = self.config.scheme == ShuangpinScheme::Full
            && !has_stage1_exact
            && !is_exact_canonical
            && !is_known_en
            && !is_pure_consonant_skel
            && has_incomplete_syllable_tail(&lower_raw);

        // Never block the main thread waiting on an already-busy Metal GPU worker or during
        // continuous typing; adapt the coalesce window to the user's measured typing cadence
        // (`1.30 * ema_key_gap_ms`, clamped to `95..=215 ms`) so both fast (~105 ms/key) and
        // medium (~165 ms/key) typists on fanless M1/M2 Airs incur ZERO wasted MLX/GPU passes
        // mid-sentence, while a ~22-byte canonical checkpoint keeps `RouteABeamCache` hot!
        let (sync_budget, coalesce) = if is_incomplete_tail {
            (
                Duration::ZERO,
                Duration::from_millis(burst_coalesce_ms.max(150)),
            )
        } else if need_cache_checkpoint && !worker.is_busy() {
            (Duration::ZERO, Duration::ZERO)
        } else if is_mid_syllable_partial || burst_coalesce_ms > 0 || worker.is_busy() {
            let ms = if burst_coalesce_ms > 0 {
                burst_coalesce_ms
            } else if raw_clone.len() >= 10 {
                120
            } else {
                65
            };
            (Duration::ZERO, Duration::from_millis(ms))
        } else if raw_clone.len() >= 6 {
            (Duration::from_millis(5), Duration::ZERO)
        } else {
            (Duration::from_millis(10), Duration::ZERO)
        };

        let req = RouteADecodeRequest {
            app_bundle_id: app_bundle_id.to_string(),
            left_context: effective_left.to_string(),
            raw_input: raw_clone.to_string(),
            scheme: self.config.scheme,
            fuzzy: self.config.fuzzy,
            pangu_spacing: self.config.pangu_spacing,
            scoring_mode: if is_single_syl_ctx || has_right_ctx {
                ScoringMode::OpenContextual
            } else {
                ScoringMode::ClosedSentence
            },
            beam_width: if worker.config().num_hidden_layers >= 20 || raw_clone.len() > 32 {
                4
            } else {
                6
            },
            extra_stage1_candidates,
            session_entities: self.entity_bus.active_recent_entities(),
            dynamic_entities: self.active_dynamic_entities(
                &lower_raw,
                app_bundle_id,
                now_epoch_secs,
            ),
        };
        let Some(ncands) = worker.decode_route_a_timed_or_async_with_coalesce(
            session_id,
            generation_id,
            req,
            sync_budget,
            coalesce,
        ) else {
            return RouteADispatch::PendingAsync;
        };
        if ncands.is_empty() {
            return RouteADispatch::NotEligible;
        }
        RouteADispatch::Sync(self.merge_route_a_candidates(
            app_bundle_id,
            effective_left,
            raw_clone,
            now_epoch_secs,
            stage1_cands,
            ncands,
        ))
    }

    #[cfg(feature = "neural-mlx")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn is_single_syllable_query(&self, lower_raw: &str) -> bool {
        if lower_raw.contains('\'') {
            return false;
        }
        if self.config.scheme == ShuangpinScheme::Full {
            self.config.fuzzy.lookup_exact(lower_raw).is_some()
        } else {
            lower_raw.len() == 2
                && !chime_phonetics::expand_shuangpin_pair(
                    self.config.scheme,
                    lower_raw.as_bytes()[0],
                    lower_raw.as_bytes()[1],
                )
                .is_empty()
        }
    }

    #[cfg(feature = "neural-mlx")]
    #[allow(clippy::too_many_lines)]
    pub(crate) fn merge_route_a_candidates(
        &self,
        app_bundle_id: &str,
        effective_left: &str,
        raw_clone: &str,
        now_epoch_secs: u64,
        stage1_cands: &[Candidate],
        ncands: Vec<chime_neural::NeuralBeamCandidate>,
    ) -> Vec<Candidate> {
        let lower_raw = raw_clone.to_ascii_lowercase();
        let lookup_raw: String = if self.user_store.lookup_custom_phrases(&lower_raw).is_empty()
            && let Some(folded) =
                chime_phonetics::fold_oov_apostrophes(&lower_raw, self.config.scheme)
        {
            folded
        } else if self.config.scheme == ShuangpinScheme::Full
            && lower_raw.contains('\'')
            && !chime_phonetics::can_segment_strict_orthography(&lower_raw)
        {
            lower_raw.replace('\'', "")
        } else {
            lower_raw.clone()
        };
        let is_single_syl_ctx = !effective_left.trim().is_empty()
            && self.config.scheme == ShuangpinScheme::Full
            && !raw_clone.contains('\'')
            && chime_phonetics::is_valid_syllable(&lower_raw);

        let lead_full_count = stage1_cands
            .iter()
            .take_while(|c| {
                c.consumed_bytes == raw_clone.len()
                    && !(c.kind == MatchKind::CodeSwitch && c.text == raw_clone)
            })
            .count();

        let is_raw_pinyin = raw_clone.len() >= 2
            && raw_clone.bytes().all(|b| b.is_ascii_lowercase())
            && chime_phonetics::can_segment_exact(raw_clone)
            && !self.lexicon.is_known_valid_english(raw_clone);
        let mut stage1_full: Vec<Candidate> = Vec::new();
        let mut stage1_exact_texts: std::collections::HashSet<String> =
            std::collections::HashSet::new();
        let mut stage1_fuzzy_texts: std::collections::HashSet<String> =
            std::collections::HashSet::new();
        let mut stage1_completions: Vec<Candidate> = Vec::new();
        let mut middle_partial: Vec<Candidate> = Vec::new();
        let mut raw_fallback: Vec<Candidate> = Vec::new();
        for cand in stage1_cands {
            if cand.consumed_bytes == raw_clone.len() {
                if is_raw_pinyin && cand.text.eq_ignore_ascii_case(raw_clone) {
                    continue;
                }
                if cand.kind == MatchKind::CodeSwitch && cand.text == raw_clone {
                    raw_fallback.push(cand.clone());
                } else if cand.kind == MatchKind::Completion {
                    stage1_completions.push(cand.clone());
                } else {
                    if cand.kind == MatchKind::Exact {
                        stage1_exact_texts.insert(cand.text.clone());
                    } else if cand.kind == MatchKind::Fuzzy {
                        stage1_fuzzy_texts.insert(cand.text.clone());
                    }
                    stage1_full.push(cand.clone());
                }
            } else {
                middle_partial.push(cand.clone());
            }
        }
        let fuzzy_cfg = self.config.fuzzy;
        let has_fuzzy_rules = fuzzy_cfg.z_zh
            || fuzzy_cfg.c_ch
            || fuzzy_cfg.s_sh
            || fuzzy_cfg.n_l
            || fuzzy_cfg.f_h
            || fuzzy_cfg.r_l
            || fuzzy_cfg.an_ang
            || fuzzy_cfg.en_eng
            || fuzzy_cfg.in_ing
            || fuzzy_cfg.ian_iang
            || fuzzy_cfg.uan_uang;
        let has_grounded_exact_stage1 = stage1_exact_texts.iter().any(|t| {
            let cnt = t.chars().count();
            (2..=3).contains(&cnt)
                && t.chars().all(|ch| ('\u{4E00}'..='\u{9FA5}').contains(&ch))
                && chime_lexicon::is_lexically_grounded_cjk(&self.lexicon, t)
        });

        let mut merged_full: Vec<Candidate> = Vec::with_capacity(ncands.len() + stage1_full.len());
        let mut min_neural_score = f32::INFINITY;
        // An omitted final (including inside the sentence) is not a spelling correction.
        let abbreviated = self.config.scheme != ShuangpinScheme::Full
            && shuangpin_initial_mask(self.config.scheme, lower_raw.as_bytes()).contains(&true);
        let merge_cfg = self.tuning.merge;
        let fusion_cfg = self.tuning.fusion;
        let has_left_ctx = !effective_left.trim().is_empty();
        let ended_with_turn_break = effective_left
            .trim_end_matches([' ', '\t', '\r'])
            .ends_with('\n');
        // Extract trailing 1..2 char token from the CURRENT line of `effective_left` for personal
        // bigram lookup (never bridge personal bigrams across an Enter turn boundary).
        let (prev_tail_2, prev_tail_1) = if ended_with_turn_break {
            (String::new(), String::new())
        } else {
            let t2: String = effective_left
                .trim_end()
                .chars()
                .rev()
                .take(2)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
            let t1: String = effective_left
                .trim_end()
                .chars()
                .last()
                .map_or_default(|c| c.to_string());
            (t2, t1)
        };
        let mut polyphone_violations: std::collections::HashSet<String> =
            std::collections::HashSet::new();
        let stage1_top_score = stage1_full.first().map_or(0.0_f32, |c| c.score);
        let stage1_score_map: HashMap<&str, f32> = stage1_full
            .iter()
            .map(|c| {
                (
                    c.text.as_str(),
                    (c.score - stage1_top_score).clamp(-12.0, 0.0),
                )
            })
            .collect();

        for nc in ncands {
            if is_raw_pinyin && nc.text.eq_ignore_ascii_case(raw_clone) {
                continue;
            }
            let cand_kind = if nc.is_exact {
                MatchKind::Exact
            } else if abbreviated {
                MatchKind::Abbreviation
            } else if stage1_fuzzy_texts.contains(&nc.text)
                || (has_fuzzy_rules && nc.channel_cost > -2.05)
            {
                MatchKind::Fuzzy
            } else {
                MatchKind::TypoCorrected
            };
            let char_cnt = nc.text.chars().count();
            let lex_rel = stage1_score_map
                .get(nc.text.as_str())
                .copied()
                .unwrap_or(-6.0);
            let final_score = if fusion_cfg.enabled {
                let is_no_ctx_short = !has_left_ctx && char_cnt <= 2;
                let user_habit = if nc.is_exact || abbreviated || cand_kind == MatchKind::Fuzzy {
                    self.user_store.score_boost(
                        &lookup_raw,
                        &nc.text,
                        app_bundle_id,
                        now_epoch_secs,
                    )
                } else {
                    0.0
                };
                let user_bigram = if prev_tail_2.is_empty() {
                    0.0
                } else {
                    self.user_store
                        .bigram_boost(&prev_tail_2, &nc.text)
                        .max(self.user_store.bigram_boost(&prev_tail_1, &nc.text))
                };
                // Preserve any closure delta baked into `nc.score - (nc.lm_log_prob +
                // nc.channel_cost)`
                let closure_delta = nc.score - (nc.lm_log_prob + nc.channel_cost);
                fusion_cfg.score(
                    nc.lm_log_prob + closure_delta,
                    nc.channel_cost,
                    lex_rel,
                    is_no_ctx_short,
                    user_habit,
                    user_bigram,
                    nc.is_exact,
                )
            } else {
                let habit_bonus = if (nc.is_exact || abbreviated || cand_kind == MatchKind::Fuzzy)
                    && char_cnt >= 2
                {
                    (self.user_store.score_boost(
                        &lookup_raw,
                        &nc.text,
                        app_bundle_id,
                        now_epoch_secs,
                    ) * merge_cfg.habit_scale)
                        .clamp(merge_cfg.habit_min_clamp, merge_cfg.habit_max_clamp)
                } else {
                    0.0
                };
                let short_lex_bonus =
                    if !has_left_ctx && char_cnt <= 2 && merge_cfg.short_no_ctx_lex_alpha > 0.0 {
                        merge_cfg.short_no_ctx_lex_alpha * lex_rel
                    } else {
                        0.0
                    };
                nc.score + habit_bonus + short_lex_bonus
            };
            // Protect lexically grounded 2-3 char dictionary words (`致谢`, `苛刻`, `审计`, `显存`,
            // `流式`, `墨迹`) against ungrounded split-token non-words (`值写`, `值解`, `磕磕`,
            // `没祭`) AND break near-ties between common vs rare 2-char lexicon peers (`审计` vs
            // `神机`) when `left_context` is active and `w_lex_prior == 0.0`.
            let is_pure_cjk_nc = nc
                .text
                .chars()
                .all(|ch| ('\u{4E00}'..='\u{9FA5}').contains(&ch));
            let is_grounded_nc = !is_pure_cjk_nc
                || chime_lexicon::is_lexically_grounded_cjk(&self.lexicon, &nc.text);
            let nc_committed = self
                .user_store
                .candidate_authority(&lookup_raw, &nc.text, now_epoch_secs)
                .commit_count
                > 0;
            let nc_user_dict =
                self.lexicon
                    .is_user_dict_match(&lookup_raw, &nc.text, self.config.scheme);
            // First-principles word-level Mandarin polyphone grounding (Rules A & B):
            // veto contradictory dictionary word readings (`shengji -> 乘机`, `huiji -> 会计`,
            // `yinxing -> 银行`, `yinle -> 音乐`, `moyou -> 没有`) and unlicensed secondary
            // polyphone stitches (`moji -> 没记`, `zhixie -> 值解`, `shenji -> 参集/参记`) across
            // all Mandarin polyphones, while exempting single chars and user-committed personal
            // names (`解敏`, `单伟`, `曾强`).
            let polyphone_verdict = if is_pure_cjk_nc
                && char_cnt >= 2
                && !nc_committed
                && !nc_user_dict
                && !abbreviated
            {
                chime_lexicon::evaluate_word_polyphone_grounding(
                    &self.lexicon,
                    raw_clone,
                    &nc.text,
                    self.config.scheme,
                    self.config.fuzzy,
                )
            } else {
                chime_lexicon::PolyphoneVerdict::clean()
            };
            if polyphone_verdict.exclude_from_front {
                polyphone_violations.insert(nc.text.clone());
            }
            let ctx_short_lex_adj = if has_left_ctx && is_pure_cjk_nc && (2..=3).contains(&char_cnt)
            {
                if !is_grounded_nc && nc.is_exact && has_grounded_exact_stage1 && !nc_committed {
                    if char_cnt == 2 { -2.0 } else { -1.25 }
                } else if is_grounded_nc && char_cnt == 2 && !polyphone_verdict.is_violation() {
                    0.20 * lex_rel
                } else {
                    0.0
                }
            } else {
                0.0
            };
            let final_score = final_score + ctx_short_lex_adj + polyphone_verdict.penalty;
            min_neural_score = min_neural_score.min(final_score);
            merged_full.push(Candidate {
                text: nc.text,
                score: final_score,
                consumed_bytes: raw_clone.len(),
                kind: cand_kind,
            });
        }
        merged_full.sort_by(|a, b| b.score.total_cmp(&a.score));

        // Personal-authority protection (GitHub #100/#63/#31):
        // High-frequency personal habits, explicit negative-feedback preferences, consolidated
        // personal entities, and user-imported custom dictionaries (`dicts/*.imedict`, including
        // Jianpin such as `xjw -> 肖军伟`) must never be overwritten or banished to `tail_base`
        // when `BI-12L` assigns an OOV penalty to a rare name or omits a Jianpin candidate.
        let best_neural_score = merged_full.first().map_or(0.0_f32, |c| c.score);
        let best_neural_text = merged_full
            .first()
            .map_or("", |c| c.text.as_str())
            .to_string();
        let best_neural_is_fuzzy = merged_full
            .first()
            .is_some_and(|c| c.kind == MatchKind::Fuzzy);
        let best_neural_lp = self.lexicon.lookup_cjk_static_log_prob(&best_neural_text);
        let best_neural_in_dict = best_neural_lp.is_some();
        let best_is_common_word = best_neural_lp.is_some_and(|lp| lp >= -4.85);
        let best_is_everyday_abbrev = best_neural_lp.is_some_and(|lp| lp >= -3.85);
        let allow_derived_abbrev = self.config.scheme == ShuangpinScheme::Full
            && (2..=6).contains(&lookup_raw.len())
            && lookup_raw.bytes().all(|b| b.is_ascii_lowercase())
            && !chime_phonetics::is_valid_syllable(&lookup_raw)
            && !chime_phonetics::can_segment_strict_orthography(&lower_raw);
        let personal_protection = |text: &str, kind: MatchKind| -> (Option<f32>, f32, f32, bool) {
            if text.chars().count() < 2
                || matches!(
                    kind,
                    MatchKind::CodeSwitch | MatchKind::Completion | MatchKind::Emoji
                )
            {
                return (None, 0.0, 0.0, false);
            }
            let auth = self
                .user_store
                .candidate_authority(&lookup_raw, text, now_epoch_secs);
            let is_user_dict =
                self.lexicon
                    .is_user_dict_match(&lookup_raw, text, self.config.scheme);
            let net_rej = auth.neg_rej_count.saturating_sub(auth.neg_pref_count);
            let net_pref = auth.neg_pref_count.saturating_sub(auth.neg_rej_count);
            // If the user has overwhelmingly committed this word historically (e.g. `部署` 30x vs
            // 1 contextual pick of `步数`), a rare contextual rejection must NOT strip its
            // protection or banish it from candidate pages.
            let habit_overwhelms_rej =
                auth.commit_count >= 5 && auth.commit_count >= u64::from(net_rej).saturating_mul(4);
            if net_rej > 0 && !habit_overwhelms_rej {
                let text_is_common = self
                    .lexicon
                    .lookup_cjk_static_log_prob(text)
                    .is_some_and(|lp| lp >= -4.85);
                // Keep peer homophones (`同意`/`统一`, `上线`/`上限`, `部署`/`步数`) contestable
                // by context instead of permanently burying one after a single contextual edit.
                let scale = if (text_is_common || best_is_common_word) && net_rej < 4 {
                    0.30
                } else {
                    0.80
                };
                #[allow(clippy::cast_precision_loss)]
                let penalty = scale * (net_rej.min(4) as f32);
                return (None, penalty, 0.0, false);
            }
            let text_lp = self.lexicon.lookup_cjk_static_log_prob(text);
            let in_dictionary = text_lp.is_some();
            let text_is_common = text_lp.is_some_and(|lp| lp >= -4.85);
            let weight_bonus = (1.0 + auth.decayed_weight.max(0.0)).ln();
            if net_pref >= 1 {
                // Context-dependent dictionary homophone peers where an established common word
                // competes (`同意 ⇄ 统一`, `上线 ⇄ 上限`, `回复 ⇄ 恢复`, `部署 ⇄ 步数`) receive a
                // gentle tie-breaking nudge rather than a context-blind hard floor unless
                // preference is overwhelming (`net_pref >= 4`) or the current leader is a fuzzy
                // match (`shenji -> 审计` must beat fuzzy `升级` once preferred).
                if in_dictionary
                    && (text_is_common || best_is_common_word)
                    && net_pref < 4
                    && !is_user_dict
                    && !(best_neural_is_fuzzy && kind == MatchKind::Exact)
                {
                    #[allow(clippy::cast_precision_loss)]
                    let gentle_nudge = 0.25 + 0.10 * (net_pref.min(3) as f32);
                    return (None, 0.0, gentle_nudge, true);
                }
                #[allow(clippy::cast_precision_loss)]
                let floor = best_neural_score
                    + 0.50
                    + 0.25 * (net_pref.min(6) as f32)
                    + weight_bonus * 0.20;
                return (Some(floor), 0.0, 0.0, true);
            }
            if auth.is_derived_abbrev {
                if allow_derived_abbrev && auth.commit_count >= 1 && auth.decayed_weight >= 0.65 {
                    let is_rare_or_oov = text_lp.is_none_or(|lp| lp < -5.25);
                    if is_rare_or_oov {
                        if best_is_everyday_abbrev {
                            let floor = best_neural_score - 0.10;
                            return (Some(floor), 0.0, 0.0, true);
                        }
                        let floor = best_neural_score + 0.35 + weight_bonus * 0.15;
                        return (Some(floor), 0.0, 0.0, true);
                    }
                    if auth.commit_count >= 3
                        && auth.decayed_weight >= 1.2
                        && !best_is_everyday_abbrev
                    {
                        let floor = best_neural_score + 0.15 + weight_bonus * 0.15;
                        return (Some(floor), 0.0, 0.0, true);
                    }
                }
                return (None, 0.0, 0.0, false);
            }
            // Newly coined OOV personal phrases (e.g. a personal name absent from `core.imedict`):
            // `BI-12L` naturally penalizes unseen character combinations, so 1 recent commit
            // (`decayed_weight >= 0.65`, ~8.7 days) lifts the OOV phrase without altering
            // contextual disambiguation for in-dictionary homophones.
            if auth.is_custom_phrase
                && auth.commit_count >= 1
                && auth.decayed_weight >= 0.65
                && crate::voice_bridge::is_oov_personal_cjk_phrase(&self.lexicon, text)
            {
                let floor = best_neural_score + 0.35 + weight_bonus * 0.15;
                return (Some(floor), 0.0, 0.0, true);
            }
            if (auth.commit_count >= 5 && auth.decayed_weight >= 2.0)
                || (auth.commit_count >= 3
                    && auth.decayed_weight >= 1.2
                    && (is_user_dict || auth.is_custom_phrase || auth.is_consolidated))
            {
                // When left context is active and `BI-12L` already selected another established
                // exact dictionary word (`查看日志的 实时` vs historical habit `试试`, `触发` vs
                // `出发`), apply a bounded contextual nudge and keep the habit visible on Page 1
                // instead of blindly locking #1 against a strong contextual signal.
                if has_left_ctx
                    && !best_neural_is_fuzzy
                    && text != best_neural_text
                    && in_dictionary
                    && best_neural_in_dict
                    && !is_user_dict
                {
                    let contextual_nudge = (0.35 + weight_bonus * 0.25).min(1.25);
                    return (None, 0.0, contextual_nudge, true);
                }
                let floor = best_neural_score + 0.25 + weight_bonus * 0.25;
                return (Some(floor), 0.0, 0.0, true);
            }
            if is_user_dict {
                let floor = best_neural_score + 0.15 + weight_bonus * 0.15;
                return (Some(floor), 0.0, 0.0, true);
            }
            if (auth.commit_count >= 2 && auth.decayed_weight >= 1.2)
                || (auth.is_custom_phrase && auth.is_consolidated)
            {
                let floor = best_neural_score - 0.15 + weight_bonus * 0.10;
                return (Some(floor), 0.0, 0.0, true);
            }
            (None, 0.0, 0.0, false)
        };

        let mut protected_texts: std::collections::HashSet<String> =
            std::collections::HashSet::new();
        for cand in &mut merged_full {
            let (floor_opt, rej_penalty, gentle_nudge, keep_visible) =
                personal_protection(&cand.text, cand.kind);
            if keep_visible {
                protected_texts.insert(cand.text.clone());
            }
            if rej_penalty > 0.0 {
                cand.score -= rej_penalty;
            } else if let Some(floor) = floor_opt {
                if cand.score < floor {
                    cand.score = floor;
                }
            } else if gentle_nudge > 0.0 {
                cand.score += gentle_nudge;
            }
        }

        let mut merged_seen: std::collections::HashSet<String> =
            merged_full.iter().map(|c| c.text.clone()).collect();
        let mut remaining_stage1: Vec<Candidate> = Vec::new();
        for s1 in stage1_full {
            if merged_seen.contains(&s1.text) {
                continue;
            }
            let (floor_opt, rej_penalty, _gentle_nudge, _keep_visible) =
                personal_protection(&s1.text, s1.kind);
            if rej_penalty == 0.0
                && let Some(floor) = floor_opt
            {
                merged_seen.insert(s1.text.clone());
                protected_texts.insert(s1.text.clone());
                merged_full.push(Candidate {
                    text: s1.text,
                    score: floor,
                    consumed_bytes: s1.consumed_bytes,
                    kind: s1.kind,
                });
            } else {
                remaining_stage1.push(s1);
            }
        }
        merged_full.sort_by(|a, b| b.score.total_cmp(&a.score));

        // Append remaining Stage-1 full-span candidates (e.g. full 5x5 single-char homophone grid
        // or secondary dictionary words) strictly below the Route A neural frontier so no rare
        // character or fallback word is ever unreachable!
        let tail_base = if min_neural_score.is_finite() {
            min_neural_score - 1.0
        } else {
            -100.0
        };
        let mut tail_step = 0.0_f32;
        for s1 in remaining_stage1 {
            if merged_seen.insert(s1.text.clone()) {
                tail_step += 0.01;
                merged_full.push(Candidate {
                    text: s1.text,
                    score: tail_base - tail_step,
                    consumed_bytes: s1.consumed_bytes,
                    kind: s1.kind,
                });
            }
        }

        // Never re-inject `MatchKind::Completion` (`stage1_completions`) into the numbered
        // candidate bar — completions live strictly in `sess.tab_completion` for Tab-only commit!
        let _ = stage1_completions;
        let _ = is_single_syl_ctx;
        let _ = lead_full_count;

        let is_single_syl_input = self.is_single_syllable_query(&lower_raw);
        let allow_traditional = effective_left
            .chars()
            .rev()
            .take(24)
            .any(chime_phonetics::is_obvious_traditional_char);

        // In Simplified mode, suppress stray Traditional beam variants (`我喜歡`, `中國`) once a
        // clean Simplified candidate already leads, unless explicitly protected by personal memory.
        if !is_single_syl_input && !allow_traditional && merged_full.len() > 1 {
            let lead_is_simplified = !merged_full[0]
                .text
                .chars()
                .any(chime_phonetics::is_obvious_traditional_char);
            if lead_is_simplified {
                let first = merged_full.remove(0);
                merged_full.retain(|c| {
                    protected_texts.contains(&c.text)
                        || !c
                            .text
                            .chars()
                            .any(chime_phonetics::is_obvious_traditional_char)
                });
                merged_full.insert(0, first);
            }
        }

        // Top-5 Quality Law: keep #1 and only genuinely competitive full-span runner-ups on Page 1
        // (lexically grounded homophones within a calibrated log-likelihood margin, tight neural
        // runner-ups, or personally protected phrases). Everything else yields Page-1 slots
        // immediately to prefix words and high-frequency leading single characters, while moderate
        // alternatives land cleanly on Page 2 ahead of the rare single-character tail and extreme
        // forced-beam garbage (`中果`, `握喜欢`, `输入发`, `我急拥`) is pruned completely.
        let (front_full, overflow) = if middle_partial.is_empty() || is_single_syl_input {
            (merged_full, Vec::new())
        } else {
            let top_full_chars = merged_full.first().map_or(0, |c| c.text.chars().count());
            let top_score = merged_full.first().map_or(0.0_f32, |c| c.score);
            let max_front = match top_full_chars {
                0..=2 => 4,
                3..=4 => 3,
                _ => 2,
            };
            let mut front: Vec<Candidate> = Vec::with_capacity(max_front);
            let mut overflow_buf: Vec<Candidate> = Vec::new();
            let mut iter = merged_full.into_iter();
            if let Some(first) = iter.next() {
                front.push(first);
            }
            for cand in iter {
                let delta = top_score - cand.score;
                let is_protected = protected_texts.contains(&cand.text);
                let is_polyphone_bad = polyphone_violations.contains(&cand.text);
                let is_pure_cjk = cand
                    .text
                    .chars()
                    .all(|ch| ('\u{4E00}'..='\u{9FA5}').contains(&ch));
                let is_grounded = !is_pure_cjk
                    || chime_lexicon::is_lexically_grounded_cjk_sentence(&self.lexicon, &cand.text);
                let is_lexicon_exact = !is_polyphone_bad
                    && cand.kind == MatchKind::Exact
                    && (stage1_exact_texts.contains(&cand.text) || is_grounded);
                let is_lexicon_fuzzy = !is_polyphone_bad
                    && cand.kind == MatchKind::Fuzzy
                    && (stage1_fuzzy_texts.contains(&cand.text) || is_grounded);
                let max_delta = match top_full_chars {
                    0..=2 => 3.2,
                    3 => 2.2,
                    4 => 2.8,
                    _ => 2.5,
                };
                let qualifies_front = !is_polyphone_bad
                    && ((is_protected && front.len() < 4)
                        || (front.len() < max_front
                            && cand.kind == MatchKind::Exact
                            && if is_grounded {
                                delta <= max_delta
                                    || (top_full_chars <= 2
                                        && front.len() < 3
                                        && cand.score > tail_base)
                            } else if top_full_chars <= 2 && has_grounded_exact_stage1 {
                                delta <= 0.8
                            } else if top_full_chars <= 3 {
                                delta <= 1.5
                            } else {
                                delta <= 1.8 && front.len() < 2
                            })
                        || (front.len() < max_front
                            && is_lexicon_fuzzy
                            && (delta <= max_delta + 1.5
                                || (top_full_chars <= 3
                                    && front
                                        .iter()
                                        .filter(|f| f.kind == MatchKind::Fuzzy)
                                        .count()
                                        < 2
                                    && cand.score > tail_base))));
                if qualifies_front {
                    front.push(cand);
                } else if top_full_chars >= 5 {
                    // On 5+ char sentences, NEVER flood the expanded 5x5 grid with unguided
                    // Stage-1 Viterbi permutations (`审计结果出来告诉沃/窝/蜗/卧`, `生技结果...`).
                    // Keep only explicit personal phrases, whole-phrase static idioms/poems, or
                    // at most 3 tight neural runner-ups (`cand.score > tail_base`, `delta <= 7.0`).
                    let is_whole_static_phrase = self
                        .lexicon
                        .lookup_cjk_static_log_prob(&cand.text)
                        .is_some();
                    if is_protected || is_whole_static_phrase {
                        if overflow_buf.len() < 8 {
                            overflow_buf.push(cand);
                        }
                    } else if !is_polyphone_bad
                        && cand.score > tail_base
                        && overflow_buf.len() < 3
                        && delta <= 7.0
                    {
                        overflow_buf.push(cand);
                    }
                } else if (is_protected || is_lexicon_exact || is_lexicon_fuzzy)
                    && overflow_buf.len() < 48
                {
                    // Never drop genuine exact/fuzzy lexicon or user-habit words (`<= 4` chars,
                    // e.g. `部署`, `shengji -> 审计` under `en_eng=true`): even when another
                    // homophone leads Page 1, every valid dictionary word remains reachable on
                    // Page 2+ instead of disappearing!
                    overflow_buf.push(cand);
                } else if overflow_buf.len() < 12 && delta <= if is_grounded { 7.5 } else { 5.5 } {
                    overflow_buf.push(cand);
                }
            }
            (front, overflow_buf)
        };
        // Promote the leading multi-char word of the #1 Route-A winner (`审计` inside
        // `审计结果出来告诉我`) to the front of `middle_partial` so users can immediately partial-
        // commit the winning prefix without hunting past lower-ranked homophones (`生计`).
        if let Some(lead) = front_full.first()
            && lead.text.chars().count() >= 4
            && let Some(best_idx) = middle_partial
                .iter()
                .enumerate()
                .filter(|(_, c)| {
                    c.text.chars().count() >= 2 && lead.text.starts_with(c.text.as_str())
                })
                .max_by_key(|(_, c)| c.text.chars().count())
                .map(|(i, _)| i)
            && best_idx > 0
        {
            let promoted = middle_partial.remove(best_idx);
            middle_partial.insert(0, promoted);
        }
        interleave_partial_and_overflow(front_full, middle_partial, overflow, raw_fallback)
    }

    #[cfg(feature = "neural-mlx")]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(crate) fn rerank_candidates_with_budget(
        worker: &AsyncRerankHandle,
        session_id: u64,
        generation_id: u64,
        app_bundle_id: String,
        effective_left: String,
        raw_clone: &str,
        mut cands: Vec<Candidate>,
        timing: TimingBudgetConfig,
    ) -> Vec<Candidate> {
        let has_left_ctx = !effective_left.trim().is_empty();
        let lead_full_count = cands
            .iter()
            .take_while(|c| {
                c.consumed_bytes == raw_clone.len()
                    && !(c.kind == MatchKind::CodeSwitch && c.text == raw_clone)
            })
            .count();

        // OOV stepwise mode (`玉` + `guigou`) or single-syllable contextual lookup (`很` + `ji`):
        // contextually rerank the top 28 single chars in `OpenContextual` mode so the context-best
        // character jumps straight onto Page 1!
        let is_long_sentence_lead = cands
            .first()
            .is_some_and(|c| c.consumed_bytes == raw_clone.len() && c.text.chars().count() >= 5);
        let is_single_syl_cands = !cands.is_empty()
            && cands
                .iter()
                .take(4)
                .filter(|c| c.kind == MatchKind::Exact)
                .all(|c| c.consumed_bytes == raw_clone.len() && c.text.chars().count() == 1);
        if has_left_ctx && (is_single_syl_cands || (lead_full_count <= 1 && !is_long_sentence_lead))
        {
            let sc_indices: Vec<usize> = cands
                .iter()
                .enumerate()
                .skip(if is_single_syl_cands {
                    0
                } else {
                    lead_full_count
                })
                .filter(|(_, c)| {
                    (is_single_syl_cands || c.consumed_bytes < raw_clone.len())
                        && c.text.chars().count() == 1
                        && c.kind == MatchKind::Exact
                })
                .take(28)
                .map(|(i, _)| i)
                .collect();
            if sc_indices.len() >= 2 {
                let sc_texts: Vec<String> =
                    sc_indices.iter().map(|&i| cands[i].text.clone()).collect();
                let job = RerankJob {
                    session_id,
                    generation_id,
                    app_bundle_id,
                    left_context: effective_left,
                    candidate_texts: sc_texts,
                    scoring_mode: ScoringMode::OpenContextual,
                    dispatched_at: Instant::now(),
                };
                if let Some(bonuses) = worker
                    .submit_with_budget(job, Duration::from_millis(timing.oov_rerank_budget_ms))
                {
                    let lower_raw_oov = raw_clone.to_ascii_lowercase();
                    let mut reranked: Vec<Candidate> = sc_indices
                        .iter()
                        .zip(bonuses)
                        .map(|(&idx, bonus)| {
                            let mut c = cands[idx].clone();
                            let bound_pen = if c.consumed_bytes < lower_raw_oov.len()
                                && lower_raw_oov.is_char_boundary(c.consumed_bytes)
                                && c.text.chars().next().is_some_and(|ch| {
                                    chime_phonetics::is_bound_archaic_polyphone_reading(
                                        ch,
                                        &lower_raw_oov[..c.consumed_bytes],
                                    )
                                }) {
                                -6.5
                            } else {
                                0.0
                            };
                            c.score += bonus + bound_pen;
                            c
                        })
                        .collect();
                    reranked.sort_by(|a, b| {
                        let a_exact = u8::from(a.kind == MatchKind::Exact);
                        let b_exact = u8::from(b.kind == MatchKind::Exact);
                        b_exact
                            .cmp(&a_exact)
                            .then_with(|| b.score.total_cmp(&a.score))
                    });
                    for (&idx, updated) in sc_indices.iter().zip(reranked) {
                        cands[idx] = updated;
                    }
                }
                return cands;
            }
        }

        // Partition `cands` into ALL full-span non-raw candidates (leading + trailing overflow
        // from Stage-1) vs. middle partial/prefix candidates and raw fallback. Reranking the full
        // pool BEFORE re-applying `keep_full = lead_full_count` gives `Chime.app` 100% parity with
        // synchronous `LatticeDecoder` so candidates ranked #7..#22 by Stage-1 (e.g. `上一版`,
        // `我自己写一页纸`) can rise straight to #1!
        let mut all_full: Vec<Candidate> = Vec::new();
        let mut middle_partial: Vec<Candidate> = Vec::new();
        let mut raw_fallback: Vec<Candidate> = Vec::new();
        for cand in cands {
            if cand.consumed_bytes == raw_clone.len() {
                if cand.kind == MatchKind::CodeSwitch && cand.text == raw_clone {
                    raw_fallback.push(cand);
                } else {
                    all_full.push(cand);
                }
            } else {
                middle_partial.push(cand);
            }
        }

        let is_single_syl_query = all_full
            .iter()
            .any(|c| c.kind == MatchKind::Exact && c.text.chars().count() == 1);
        let is_single_syl_ctx = has_left_ctx && middle_partial.is_empty() && is_single_syl_query;

        let reassemble = |mut full: Vec<Candidate>,
                          middle: Vec<Candidate>,
                          raw: Vec<Candidate>|
         -> Vec<Candidate> {
            let keep_full = if middle.is_empty() || is_single_syl_query {
                full.len()
            } else {
                lead_full_count.max(1).min(full.len())
            };
            let mut overflow = if full.len() > keep_full {
                full.split_off(keep_full)
            } else {
                Vec::new()
            };
            overflow.truncate(24);
            interleave_partial_and_overflow(full, middle, overflow, raw)
        };

        let best_non_comp = all_full
            .iter()
            .find(|c| c.kind != MatchKind::Completion)
            .map_or(f32::NEG_INFINITY, |c| c.score);
        let score_margin = if is_single_syl_ctx { 8.5 } else { 6.8 };
        let batch_cap = if is_single_syl_ctx { 20 } else { 22 };
        let scored_indices: Vec<usize> = all_full
            .iter()
            .enumerate()
            .filter(|(_, c)| {
                (is_single_syl_ctx || c.kind != MatchKind::Completion)
                    && c.score >= best_non_comp - score_margin
            })
            .take(batch_cap)
            .map(|(i, _)| i)
            .collect();
        if scored_indices.len() < 2 {
            return reassemble(all_full, middle_partial, raw_fallback);
        }
        let full_texts: Vec<String> = scored_indices
            .iter()
            .map(|&i| all_full[i].text.clone())
            .collect();
        let has_fem_cue = effective_left.chars().any(|c| {
            matches!(
                c,
                '她' | '女'
                    | '妈'
                    | '姐'
                    | '妹'
                    | '姑'
                    | '娘'
                    | '妻'
                    | '婆'
                    | '姨'
                    | '嫂'
                    | '妇'
                    | '母'
                    | '护'
                    | '闺'
                    | '它'
                    | '猫'
                    | '狗'
            )
        });
        let job = RerankJob {
            session_id,
            generation_id,
            app_bundle_id,
            left_context: effective_left,
            candidate_texts: full_texts,
            scoring_mode: if is_single_syl_ctx {
                ScoringMode::OpenContextual
            } else {
                ScoringMode::ClosedSentence
            },
            dispatched_at: Instant::now(),
        };
        let Some(bonuses) =
            worker.submit_with_budget(job, Duration::from_millis(timing.sentence_rerank_budget_ms))
        else {
            return reassemble(all_full, middle_partial, raw_fallback);
        };
        let env_before = scored_indices
            .iter()
            .map(|&i| all_full[i].score)
            .fold(f32::NEG_INFINITY, f32::max);
        let min_bonus = bonuses.iter().copied().fold(0.0_f32, f32::min);
        let mut scored_mask = vec![false; all_full.len()];
        let mut env_after = f32::NEG_INFINITY;
        for (&idx, &bonus) in scored_indices.iter().zip(bonuses.iter()) {
            all_full[idx].score += bonus;
            env_after = env_after.max(all_full[idx].score);
            scored_mask[idx] = true;
        }
        let unscored_shift = (min_bonus - 0.40).min(-0.40);
        for (idx, cand) in all_full.iter_mut().enumerate() {
            if !scored_mask[idx] && (is_single_syl_ctx || cand.kind != MatchKind::Completion) {
                cand.score += unscored_shift;
            }
        }
        let drift = env_after - env_before;
        if drift.is_finite() {
            for cand in &mut all_full {
                if is_single_syl_ctx || cand.kind != MatchKind::Completion {
                    cand.score -= drift;
                }
            }
        }
        all_full.sort_by(|a, b| b.score.total_cmp(&a.score));
        if !has_fem_cue {
            chime_decoder::apply_unmarked_pronoun_symmetry(&mut all_full, raw_clone.len());
        }
        let _ = is_single_syl_ctx;
        reassemble(all_full, middle_partial, raw_fallback)
    }
}
