//! Candidate post-processing (variant normalization, live-entity injection, emoji/date-time
//! suggestions) and commit orchestration (Route-A flush, partial-prefix step commit, atomic
//! habit/negative-feedback/voice-repair WAL persistence).

use std::time::{Duration, Instant};

use chime_decoder::{Candidate, MatchKind};
use chime_lexicon::{TypingSample, UserStore, VariantNormalizer};
use chime_phonetics::ShuangpinScheme;

use crate::{
    ChimeEngine, EngineResponse, apply_boundary_pangu_spacing, datetime, emoji,
    session::LastAutoCommit,
    voice_bridge::{self, find_phonetic_repair_span},
};

struct CommitLearningInput<'a> {
    idx: usize,
    tail_reading: &'a str,
    full_keys: &'a str,
    chosen: &'a Candidate,
    final_text: &'a str,
    global_idx: usize,
    had_partial_prefix: bool,
    initial_rejected: Option<String>,
}

struct CommitLearningDecision {
    learn_key: String,
    is_ephemeral_dt: bool,
    is_oov_personal: bool,
    top_rejected_pair: Option<String>,
    auto_commit_override: Option<String>,
    high_info_entity: bool,
}

struct CommitPersistencePlan<'a> {
    is_ephemeral_dt: bool,
    learn_key: &'a str,
    final_text: &'a str,
    app_id: &'a str,
    now_epoch_secs: u64,
    top_rejected_pair: Option<String>,
    auto_commit_override: Option<String>,
    voice_repair_span: Option<String>,
    voice_repair_wrong_reading: Option<String>,
    last_voice_log_id: i64,
    prev_word: String,
    left_ctx_snapshot: String,
}

impl ChimeEngine {
    pub(crate) fn normalize_and_dedup_candidates(&mut self, idx: usize) {
        Self::normalize_and_dedup_candidates_with(
            self.config.normalize_variants,
            &self.variant_normalizer,
            &mut self.sessions[idx].composing.all_candidates,
        );
    }

    pub(crate) fn normalize_and_dedup_candidates_with(
        enabled: bool,
        normalizer: &VariantNormalizer,
        cands: &mut Vec<Candidate>,
    ) {
        if !enabled || normalizer.is_empty() || cands.is_empty() {
            return;
        }
        let mut seen: Vec<(String, usize)> = Vec::with_capacity(cands.len());
        let mut out: Vec<Candidate> = Vec::with_capacity(cands.len());
        for mut cand in cands.drain(..) {
            if !matches!(cand.kind, MatchKind::CodeSwitch | MatchKind::Emoji)
                && let std::borrow::Cow::Owned(normalized) = normalizer.normalize(&cand.text)
            {
                cand.text = normalized;
            }
            let key = (cand.text.clone(), cand.consumed_bytes);
            if !seen.iter().any(|existing| existing == &key) {
                seen.push(key);
                out.push(cand);
            }
        }
        *cands = out;
    }

    /// Surfaces exact or prefix-matched RAM-only live screen/clipboard entities (`BidirEditTagger`,
    /// `Clade`, `陈晓岚`) directly into Frame-0 Stage-1 candidates so they appear with zero latency
    /// even when absent from the static lexicon.
    pub(crate) fn inject_live_entity_stage1_matches(&mut self, idx: usize, raw_clone: &str) {
        if self.entity_bus.live_is_empty() || raw_clone.len() < 2 {
            return;
        }
        let raw_clean: String = raw_clone
            .bytes()
            .filter(|b| *b != b'\'')
            .map(|b| char::from(b.to_ascii_lowercase()))
            .collect();
        if raw_clean.len() < 2 {
            return;
        }
        let now = Instant::now();
        let top_score = self.sessions[idx]
            .composing
            .all_candidates
            .first()
            .map_or(0.0, |c| c.score);
        let mut exact_hits: Vec<String> = Vec::new();
        let mut prefix_hits: Vec<String> = Vec::new();
        for entry in self.entity_bus.live_entities_rev() {
            if now.saturating_duration_since(entry.last_seen) >= Duration::from_mins(10) {
                continue;
            }
            let surf = &entry.surface;
            let key = &entry.compact_key;
            if key == &raw_clean {
                if !exact_hits.contains(surf) {
                    exact_hits.push(surf.clone());
                }
            } else if entry.is_ascii
                && raw_clean.len() >= 4
                && key.len() > raw_clean.len()
                && key.starts_with(&raw_clean)
                && !chime_phonetics::can_segment_exact(&raw_clean)
                && !prefix_hits.contains(surf)
                && prefix_hits.len() < 2
            {
                prefix_hits.push(surf.clone());
            }
        }
        let cands = &mut self.sessions[idx].composing.all_candidates;
        for surf in exact_hits.into_iter().rev() {
            if let Some(pos) = cands
                .iter()
                .position(|c| c.text == surf && c.consumed_bytes == raw_clone.len())
            {
                let mut item = cands.remove(pos);
                item.score = top_score + 0.50;
                item.kind = MatchKind::Exact;
                cands.insert(0, item);
            } else {
                cands.insert(
                    0,
                    Candidate {
                        text: surf,
                        score: top_score + 0.50,
                        kind: MatchKind::Exact,
                        consumed_bytes: raw_clone.len(),
                    },
                );
            }
        }
        for surf in prefix_hits {
            if !cands.iter().any(|c| c.text == surf) {
                let insert_at = cands.len().min(1);
                cands.insert(
                    insert_at,
                    Candidate {
                        text: surf,
                        score: top_score - 0.15,
                        kind: MatchKind::Completion,
                        consumed_bytes: raw_clone.len(),
                    },
                );
            }
        }
    }

    pub(crate) fn apply_emoji_suggestions(&mut self, idx: usize) {
        let raw = self.sessions[idx].composing.keys.as_str().to_string();
        let is_dev = UserStore::is_developer_app(&self.sessions[idx].app_bundle_id);
        let now_dt_secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        datetime::inject_date_time_candidates(
            &mut self.sessions[idx].composing.all_candidates,
            &raw,
            now_dt_secs,
            self.config.date_time_shortcuts,
        );
        emoji::inject_emoji_and_kaomoji(
            &mut self.sessions[idx].composing.all_candidates,
            &raw,
            emoji::EmojiSuggestionOptions {
                emoji_enabled: self.config.emoji_suggestions,
                kaomoji_enabled: self.config.kaomoji_suggestions,
                suppress_in_ide: self.config.suppress_emoji_in_ide,
                is_developer_app: is_dev,
            },
        );
    }

    #[cfg(feature = "neural-mlx")]
    fn flush_pending_route_a_for_commit(&mut self, idx: usize, now_epoch_secs: u64) {
        let cur_gen = self.sessions[idx].composing.generation;
        let route_a_pending = self.sessions[idx]
            .composing
            .async_rerank
            .pending_route_a_gen
            == Some(cur_gen);
        if !route_a_pending {
            if self.async_reranker.is_some() {
                self.counters.inc_commit_route_a_ready();
            } else {
                self.counters.inc_commit_stage1_only();
            }
            return;
        }
        let within_legacy_window = self.sessions[idx]
            .composing
            .async_rerank
            .last_recompute_at
            .is_some_and(|t| {
                t.elapsed() <= Duration::from_millis(self.tuning.timing.commit_flush_max_age_ms)
            });
        if !(self.tuning.timing.flush_whenever_route_a_pending || within_legacy_window) {
            self.counters.inc_commit_stage1_under_80ms();
            return;
        }

        self.sessions[idx]
            .composing
            .async_rerank
            .pending_route_a_gen = None;
        self.sessions[idx].composing.async_rerank.pending_tier2_gen = None;
        let session_id = self.sessions[idx].id.raw();
        let generation_id = cur_gen.raw();
        if let Some(ra) = self.async_reranker.as_ref().and_then(|worker| {
            worker.flush_and_wait_route_a(
                session_id,
                generation_id,
                Duration::from_millis(self.tuning.timing.commit_flush_timeout_ms),
            )
        }) && !ra.candidates.is_empty()
        {
            self.counters.inc_commit_route_a_flushed();
            let app_bundle_id = self.sessions[idx].app_bundle_id.clone();
            let effective_left = self.effective_left_context(idx);
            let raw_clone = self.sessions[idx].composing.keys.as_str().to_string();
            let mut displayed = self.sessions[idx].composing.all_candidates.clone();
            emoji::strip_emoji_candidates(&mut displayed);
            self.sessions[idx].composing.all_candidates = self.merge_route_a_candidates(
                &app_bundle_id,
                &effective_left,
                &raw_clone,
                now_epoch_secs,
                &displayed,
                ra.candidates,
            );
            self.normalize_and_dedup_candidates(idx);
        } else {
            self.counters.inc_commit_route_a_timeout();
        }
    }

    pub(crate) fn commit_candidate_global(
        &mut self,
        idx: usize,
        global_idx: usize,
        now_epoch_secs: u64,
        allow_route_a_flush: bool,
    ) -> EngineResponse {
        #[cfg(not(feature = "neural-mlx"))]
        let _ = allow_route_a_flush;
        #[cfg(feature = "neural-mlx")]
        if allow_route_a_flush
            && global_idx == 0
            && !self.sessions[idx].composing.user_touched_candidates
            && self.sessions[idx].composing.partial_prefix.is_empty()
            && !self.sessions[idx].composing.keys.is_empty()
        {
            self.flush_pending_route_a_for_commit(idx, now_epoch_secs);
        }

        let Some(chosen) = self.sessions[idx]
            .composing
            .all_candidates
            .get(global_idx)
            .cloned()
        else {
            return EngineResponse::default();
        };
        self.commit_candidate_value(idx, &chosen, global_idx, now_epoch_secs)
    }

    fn commit_partial_prefix(
        &mut self,
        idx: usize,
        chosen: &Candidate,
        consume: usize,
        buf_len: usize,
        now_epoch_secs: u64,
    ) -> EngineResponse {
        if self.sessions[idx].composing.partial_prefix.is_empty()
            && self.sessions[idx].composing.initial_rejected_top1.is_none()
            && let Some(top0) = self.sessions[idx].composing.all_candidates.first()
            && top0.consumed_bytes == buf_len
            && !matches!(top0.kind, MatchKind::CodeSwitch | MatchKind::Emoji)
            && (2..=6).contains(&top0.text.chars().count())
        {
            self.sessions[idx].composing.initial_rejected_top1 = Some(top0.text.clone());
        }
        let prefix_keys =
            self.sessions[idx].composing.keys.as_str()[..consume].to_ascii_lowercase();
        let app_id = self.sessions[idx].app_bundle_id.clone();
        self.user_store
            .record_commit(&prefix_keys, &chosen.text, &app_id, now_epoch_secs);
        self.sessions[idx]
            .composing
            .accept_partial(consume, &chosen.text);
        self.recompute_session(idx, now_epoch_secs)
    }

    fn commit_emoji_candidate(
        &mut self,
        idx: usize,
        partial_prefix: &str,
        emoji_text: &str,
    ) -> EngineResponse {
        // Emoji & Kaomoji commits stay 100% clean: never penalize #1 Chinese word, never record
        // SQLite habits/bigrams, and never pollute the neural LM left context.
        let mut output = String::new();
        if !partial_prefix.is_empty() {
            let spaced_prefix = apply_boundary_pangu_spacing(
                self.sessions[idx].context.left(),
                partial_prefix,
                self.config.pangu_spacing,
            );
            self.sessions[idx].record_emitted_text(&spaced_prefix);
            output.push_str(&spaced_prefix);
        }
        output.push_str(emoji_text);
        // Clear rolling `left_context` so characters typed before an emoji/kaomoji never leak into
        // subsequent Pangu auto-spacing or decimal/colon punctuation exemptions, while keeping the
        // emoji itself out of neural LM context.
        self.sessions[idx].context.clear_left();
        self.sessions[idx].clear_composing();
        self.sessions[idx].ghost.suggestion = None;
        self.build_snapshot(idx, true, output)
    }

    fn persist_committed_habit(&mut self, plan: CommitPersistencePlan<'_>) {
        let now_ms = plan.now_epoch_secs.saturating_mul(1000);
        let record_training = self.config.record_training_samples;
        let record_timeline = record_training || self.config.voice.debug_mode;

        let is_raw_canonical_pinyin_commit = plan.final_text.len() >= 2
            && plan.final_text.eq_ignore_ascii_case(plan.learn_key)
            && plan.final_text.bytes().all(|b| b.is_ascii_lowercase())
            && chime_phonetics::can_segment_exact(plan.final_text)
            && !self.lexicon.is_known_valid_english(plan.final_text);

        // Batch all per-commit SQLite WAL writes into a single atomic transaction (`clade:RFC-64`
        // M4.5).
        self.user_store.with_batch_transaction(|store| {
            if !plan.is_ephemeral_dt && !is_raw_canonical_pinyin_commit {
                if let Some(ref rejected) = plan.top_rejected_pair {
                    store.record_negative_feedback(plan.learn_key, rejected, plan.final_text);
                } else if let Some(ref prev_word_rej) = plan.auto_commit_override {
                    store.record_negative_feedback(plan.learn_key, prev_word_rej, plan.final_text);
                }
                store.record_commit(
                    plan.learn_key,
                    plan.final_text,
                    plan.app_id,
                    plan.now_epoch_secs,
                );
            }

            if let Some(ref wrong_span) = plan.voice_repair_span {
                if let Some(ref wrong_reading) = plan.voice_repair_wrong_reading {
                    store.demote_or_purge_misrecognition(wrong_reading, wrong_span);
                }
                store.record_commit(
                    plan.learn_key,
                    plan.final_text,
                    plan.app_id,
                    plan.now_epoch_secs,
                );
                store.record_commit(
                    plan.learn_key,
                    plan.final_text,
                    plan.app_id,
                    plan.now_epoch_secs,
                );
                store.record_timeline_event(
                    now_ms,
                    "keyboard_repair",
                    plan.app_id,
                    plan.final_text,
                    wrong_span,
                    plan.final_text,
                    plan.last_voice_log_id,
                );
            } else if record_timeline {
                store.record_timeline_event(
                    now_ms,
                    "keyboard",
                    plan.app_id,
                    plan.final_text,
                    "",
                    "",
                    0,
                );
            }

            if !plan.prev_word.is_empty() {
                store.record_bigram(&plan.prev_word, plan.final_text, plan.now_epoch_secs);
            }

            if record_training {
                store.record_typing_sample(
                    &TypingSample {
                        left_context: plan.left_ctx_snapshot,
                        raw_keys: plan.learn_key.to_string(),
                        committed_surface: plan.final_text.to_string(),
                        app_bundle_id: plan.app_id.to_string(),
                    },
                    plan.now_epoch_secs,
                );
            }
        });
    }

    fn analyze_commit_learning(&self, input: CommitLearningInput<'_>) -> CommitLearningDecision {
        let CommitLearningInput {
            idx,
            tail_reading,
            full_keys,
            chosen,
            final_text,
            global_idx,
            had_partial_prefix,
            initial_rejected,
        } = input;
        let raw_learn_key = if full_keys.is_empty() {
            tail_reading
        } else {
            full_keys
        };
        let lower_learn_key = raw_learn_key.to_ascii_lowercase();
        let final_char_cnt = final_text.chars().count();
        let is_all_cjk = final_char_cnt > 0
            && final_text
                .chars()
                .all(|c| ('\u{4E00}'..='\u{9FA5}').contains(&c));
        let is_ephemeral_dt =
            datetime::is_ephemeral_date_time_expansion(tail_reading, &chosen.text);
        // Only classify OOV personal phrases when the result is actually needed (non-#1 / partial
        // composition or Full Pinyin apostrophe folding), keeping regular Top-1 commits zero-cost.
        let needs_oov_check = !is_ephemeral_dt
            && is_all_cjk
            && (2..=6).contains(&final_char_cnt)
            && (had_partial_prefix
                || global_idx > 0
                || (self.config.scheme == ShuangpinScheme::Full && lower_learn_key.contains('\'')));
        let is_oov_personal =
            needs_oov_check && voice_bridge::is_oov_personal_cjk_phrase(&self.lexicon, final_text);
        let learn_key: String = if is_oov_personal
            && let Some(folded) =
                chime_phonetics::fold_oov_apostrophes(&lower_learn_key, self.config.scheme)
        {
            folded
        } else {
            lower_learn_key
        };
        let top_rejected_pair = if !is_ephemeral_dt && had_partial_prefix {
            if is_all_cjk
                && (2..=6).contains(&final_char_cnt)
                && !final_text
                    .chars()
                    .any(chime_lexicon::is_personal_entity_particle)
                && let Some(rej) = initial_rejected
                && rej != final_text
            {
                Some(rej)
            } else {
                None
            }
        } else if !is_ephemeral_dt
            && global_idx > 0
            && let Some(top_rejected) = self.sessions[idx].composing.all_candidates.first()
            && top_rejected.consumed_bytes == chosen.consumed_bytes
        {
            Some(top_rejected.text.clone())
        } else {
            None
        };
        let auto_commit_override = if !is_ephemeral_dt
            && top_rejected_pair.is_none()
            && let Some(prev) = &self.sessions[idx].last_auto_committed
            && prev.reading == learn_key
            && prev.surface != final_text
        {
            Some(prev.surface.clone())
        } else {
            None
        };
        let high_info_entity = !is_ephemeral_dt
            && (top_rejected_pair.is_some() || auto_commit_override.is_some())
            && voice_bridge::is_high_information_entity(&self.lexicon, final_text);

        CommitLearningDecision {
            learn_key,
            is_ephemeral_dt,
            is_oov_personal,
            top_rejected_pair,
            auto_commit_override,
            high_info_entity,
        }
    }

    pub(crate) fn commit_candidate_value(
        &mut self,
        idx: usize,
        chosen: &Candidate,
        global_idx: usize,
        now_epoch_secs: u64,
    ) -> EngineResponse {
        // Step-by-step partial prefix selection (`consumed_bytes < keys.len()`).
        let buf_len = self.sessions[idx].composing.keys.len();
        let consume = chosen.consumed_bytes.min(buf_len);
        if consume > 0 && consume < buf_len {
            return self.commit_partial_prefix(idx, chosen, consume, buf_len, now_epoch_secs);
        }

        // Full completion of the sentence.
        #[cfg(feature = "neural-mlx")]
        if let Some(worker) = &self.async_reranker {
            worker.cancel_in_flight_route_a();
        }
        let tail_reading = self.sessions[idx].composing.keys.take_raw();
        let full_keys = std::mem::take(&mut self.sessions[idx].composing.full_sentence_keys);
        let partial_prefix = std::mem::take(&mut self.sessions[idx].composing.partial_prefix);
        let initial_rejected = self.sessions[idx].composing.initial_rejected_top1.take();
        let had_partial_prefix = !partial_prefix.is_empty();

        if chosen.kind == MatchKind::Emoji {
            return self.commit_emoji_candidate(idx, &partial_prefix, &chosen.text);
        }

        let mut final_text = partial_prefix;
        final_text.push_str(&chosen.text);
        let app_id = self.sessions[idx].app_bundle_id.clone();

        let learning = self.analyze_commit_learning(CommitLearningInput {
            idx,
            tail_reading: &tail_reading,
            full_keys: &full_keys,
            chosen,
            final_text: &final_text,
            global_idx,
            had_partial_prefix,
            initial_rejected,
        });

        let voice_repair_span = if let Some((voice_text, voice_ts)) =
            self.sessions[idx].voice.last_voice_commit.as_ref()
            && now_epoch_secs.saturating_sub(*voice_ts) <= 60
        {
            find_phonetic_repair_span(voice_text, &final_text)
        } else {
            None
        };
        let voice_repair_wrong_reading = voice_repair_span
            .as_deref()
            .and_then(voice_bridge::derive_entity_reading);
        let has_voice_repair = voice_repair_span.is_some();

        let plan = CommitPersistencePlan {
            is_ephemeral_dt: learning.is_ephemeral_dt,
            learn_key: &learning.learn_key,
            final_text: &final_text,
            app_id: &app_id,
            now_epoch_secs,
            top_rejected_pair: learning.top_rejected_pair,
            auto_commit_override: learning.auto_commit_override,
            voice_repair_span,
            voice_repair_wrong_reading,
            last_voice_log_id: self.sessions[idx].voice.last_voice_log_id,
            prev_word: self.sessions[idx].last_committed_word.clone(),
            left_ctx_snapshot: self.sessions[idx].context.left().to_string(),
        };
        self.persist_committed_habit(plan);

        if learning.high_info_entity || has_voice_repair {
            let _ = self.promote_live_entity(&final_text);
        } else if learning.is_oov_personal && (had_partial_prefix || global_idx > 0) {
            let _ = self.promote_live_entity_scoped(&final_text, &app_id, true);
        }

        self.sessions[idx]
            .last_committed_word
            .clone_from(&final_text);
        self.entity_bus.record_recent_entity(&final_text);

        let spaced_output = apply_boundary_pangu_spacing(
            self.sessions[idx].context.left(),
            &final_text,
            self.config.pangu_spacing,
        );
        self.sessions[idx].last_auto_committed = Some(LastAutoCommit {
            reading: learning.learn_key,
            surface: final_text,
            app_bundle_id: app_id.clone(),
        });
        self.sessions[idx].record_emitted_text(&spaced_output);
        self.record_app_rolling_context(&app_id, &spaced_output);
        self.sessions[idx].clear_composing();
        self.sessions[idx].ghost.suggestion = self.compute_ghost_for_session(idx);
        self.maybe_dispatch_neural_ghost(idx);

        self.build_snapshot(idx, true, spaced_output)
    }
}
