//! Asynchronous Stage-2 rerank, Route-A neural beam, ghost completion polling, and external
//! synchronous reranking (e.g., iOS `CoreMLMicroReranker`).

use std::sync::Arc;

#[cfg(feature = "neural-mlx")]
use chime_decoder::apply_anti_jitter_freeze_window;
use chime_decoder::{Candidate, DecodeContext, LatticeDecoder, MatchKind, NeuralReranker};
#[cfg(feature = "neural-mlx")]
use chime_lexicon::UserStore;
#[cfg(feature = "neural-mlx")]
use chime_neural::{GhostResult, RerankResult, RouteAResult};

use crate::{
    ChimeEngine, EngineResponse,
    domain::{GenerationId, SessionId},
    extract_tab_only_completion,
};
#[cfg(feature = "neural-mlx")]
use crate::{datetime, emoji};

impl ChimeEngine {
    /// Returns `true` when `session_id` has an in-flight asynchronous Route A or Phase-2 Tier-2
    /// decode for its current `generation_id` that macOS polling should keep awaiting
    /// (`clade:RFC-64` M1.3).
    #[must_use]
    pub fn has_pending_async_work(&self, session_id: u64) -> bool {
        #[cfg(feature = "neural-mlx")]
        {
            let sid = SessionId(session_id);
            self.sessions.iter().any(|s| {
                s.id == sid
                    && !s.composing.user_touched_candidates
                    && (s.composing.async_rerank.pending_route_a_gen
                        == Some(s.composing.generation)
                        || s.composing.async_rerank.pending_tier2_gen
                            == Some(s.composing.generation))
            })
        }
        #[cfg(not(feature = "neural-mlx"))]
        {
            let _ = session_id;
            false
        }
    }

    /// Polls completed asynchronous Stage-2 neural reranks and asynchronous Route A neural beam
    /// decodes, applying the Anti-Jitter Freeze Window before refreshing the candidate bar.
    #[cfg(not(feature = "neural-mlx"))]
    #[allow(clippy::unused_self)]
    pub const fn poll_async_rerank(&mut self, _session_id: u64) -> Option<EngineResponse> {
        None
    }

    /// Returns `true` while an asynchronous Route A neural beam decode is still in flight for
    /// `session_id`'s current keystroke generation.
    #[cfg(feature = "neural-mlx")]
    #[must_use]
    pub fn is_route_a_pending(&self, session_id: u64) -> bool {
        let sid = SessionId(session_id);
        self.sessions.iter().any(|s| {
            s.id == sid
                && s.composing.async_rerank.pending_route_a_gen == Some(s.composing.generation)
        })
    }

    /// Polls completed asynchronous Stage-2 neural reranks and asynchronous Route A neural beam
    /// decodes, applying the Anti-Jitter Freeze Window before refreshing the candidate bar.
    #[cfg(feature = "neural-mlx")]
    pub fn poll_async_rerank(&mut self, session_id: u64) -> Option<EngineResponse> {
        let (results, route_a_results, ghost_results) = {
            let worker = self.async_reranker.as_ref()?;
            (
                worker.drain_results(),
                worker.drain_route_a_results(),
                worker.drain_ghost_results(),
            )
        };
        if results.is_empty() && route_a_results.is_empty() && ghost_results.is_empty() {
            return None;
        }

        let target_sid = SessionId(session_id);
        let mut updated_for_target = false;
        let freeze_ms = self.config.anti_jitter_ms;
        let now_epoch_secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());

        for res in results {
            if self.apply_stage2_rerank_result(res, target_sid, freeze_ms, now_epoch_secs) {
                updated_for_target = true;
            }
        }
        for ra in route_a_results {
            if self.apply_route_a_result(ra, target_sid, freeze_ms, now_epoch_secs) {
                updated_for_target = true;
            }
        }
        for ghost in ghost_results {
            if self.apply_ghost_result(ghost, target_sid) {
                updated_for_target = true;
            }
        }

        if updated_for_target {
            let pos = self.sessions.iter().position(|s| s.id == target_sid)?;
            Some(self.build_snapshot(pos, true, String::new()))
        } else {
            None
        }
    }

    #[cfg(feature = "neural-mlx")]
    fn apply_stage2_rerank_result(
        &mut self,
        res: RerankResult,
        target_sid: SessionId,
        freeze_ms: u64,
        now_epoch_secs: u64,
    ) -> bool {
        let res_sid = SessionId(res.session_id);
        let res_gen = GenerationId(res.generation_id);
        let Some(sess) = self.sessions.iter_mut().find(|s| s.id == res_sid) else {
            return false;
        };
        // Drop stale reranks from earlier keystrokes, or freeze the entire bar once the user
        // has interacted with candidates, moved their cursor, picked a partial prefix, or
        // expanded the 5x5 grid (strict WYSIWYG lock).
        if sess.composing.generation != res_gen
            || sess.composing.all_candidates.is_empty()
            || sess.composing.selected_global_idx != 0
            || sess.composing.grid_expanded
            || sess.composing.user_touched_candidates
            || !sess.composing.partial_prefix.is_empty()
        {
            return false;
        }
        let raw_buf = sess.composing.keys.as_str().to_string();
        let mut displayed = sess.composing.all_candidates.clone();
        emoji::strip_emoji_candidates(&mut displayed);
        datetime::strip_date_time_candidates(&mut displayed, &raw_buf);
        let mut rescored = displayed.clone();
        let best_non_comp = displayed
            .iter()
            .find(|c| c.consumed_bytes == raw_buf.len() && c.kind != MatchKind::Completion)
            .map_or(f32::NEG_INFINITY, |c| c.score);
        for (cand, bonus) in rescored
            .iter_mut()
            .filter(|c| {
                c.consumed_bytes == raw_buf.len()
                    && c.kind != MatchKind::Completion
                    && c.score >= best_non_comp - 5.4
            })
            .take(10)
            .zip(res.bonus_scores)
        {
            cand.score += bonus;
        }
        let lead_full_count = rescored
            .iter()
            .take_while(|c| {
                c.consumed_bytes == raw_buf.len()
                    && !(c.kind == MatchKind::CodeSwitch && c.text == raw_buf)
            })
            .count();
        let mut full_part = rescored[..lead_full_count].to_vec();
        let rest_part = rescored[lead_full_count..].to_vec();
        full_part.sort_by(|a, b| b.score.total_cmp(&a.score));
        full_part.extend(rest_part);

        sess.composing.all_candidates =
            apply_anti_jitter_freeze_window(&displayed, full_part, res.elapsed_ms, freeze_ms);
        Self::normalize_and_dedup_candidates_with(
            self.config.normalize_variants,
            &self.variant_normalizer,
            &mut sess.composing.all_candidates,
        );
        let is_dev = UserStore::is_developer_app(&sess.app_bundle_id);
        datetime::inject_date_time_candidates(
            &mut sess.composing.all_candidates,
            &raw_buf,
            now_epoch_secs,
            self.config.date_time_shortcuts,
        );
        emoji::inject_emoji_and_kaomoji(
            &mut sess.composing.all_candidates,
            &raw_buf,
            emoji::EmojiSuggestionOptions {
                emoji_enabled: self.config.emoji_suggestions,
                kaomoji_enabled: self.config.kaomoji_suggestions,
                suppress_in_ide: self.config.suppress_emoji_in_ide,
                is_developer_app: is_dev,
            },
        );
        res_sid == target_sid
    }

    #[cfg(feature = "neural-mlx")]
    pub(crate) fn apply_route_a_result(
        &mut self,
        ra: RouteAResult,
        target_sid: SessionId,
        freeze_ms: u64,
        now_epoch_secs: u64,
    ) -> bool {
        let ra_sid = SessionId(ra.session_id);
        let ra_gen = GenerationId(ra.generation_id);
        let Some(pos) = self.sessions.iter().position(|s| s.id == ra_sid) else {
            return false;
        };
        if self.sessions[pos].composing.generation != ra_gen
            || self.sessions[pos].composing.all_candidates.is_empty()
            || ra.candidates.is_empty()
            || self.sessions[pos].composing.selected_global_idx != 0
            || self.sessions[pos].composing.grid_expanded
            || self.sessions[pos].composing.user_touched_candidates
            || !self.sessions[pos].composing.partial_prefix.is_empty()
        {
            if ra.is_tier2 {
                self.counters.inc_tier2_dropped_stale();
                if self.sessions[pos].composing.async_rerank.pending_tier2_gen == Some(ra_gen) {
                    self.sessions[pos].composing.async_rerank.pending_tier2_gen = None;
                }
            }
            if self.sessions[pos]
                .composing
                .async_rerank
                .pending_route_a_gen
                == Some(ra_gen)
            {
                self.sessions[pos]
                    .composing
                    .async_rerank
                    .pending_route_a_gen = None;
            }
            return false;
        }

        let app_bundle_id = self.sessions[pos].app_bundle_id.clone();
        let effective_left = self.effective_left_context(pos);
        let raw_clone = self.sessions[pos].composing.keys.as_str().to_string();
        let mut displayed = self.sessions[pos].composing.all_candidates.clone();
        emoji::strip_emoji_candidates(&mut displayed);
        datetime::strip_date_time_candidates(&mut displayed, &raw_clone);

        let merged = self.merge_route_a_candidates(
            &app_bundle_id,
            &effective_left,
            &raw_clone,
            now_epoch_secs,
            &displayed,
            ra.candidates,
        );
        let merged_top1 = merged.first().map(|c| c.text.clone());
        // Route A (`BI-12L` constrained neural beam) is the authoritative semantic decoder;
        // Stage-1 Frame-0 is only an instant 0.3 ms placeholder while Route A completes.
        self.sessions[pos]
            .composing
            .async_rerank
            .pending_route_a_gen = None;
        if ra.is_tier2 {
            self.sessions[pos].composing.async_rerank.pending_tier2_gen = None;
        }
        let exempt_freeze = self.tuning.timing.exempt_uninteracted_freeze
            && !self.sessions[pos].composing.user_touched_candidates;
        let final_cands = if exempt_freeze {
            self.counters.inc_freeze_exempted();
            merged
        } else {
            let route_a_freeze_ms = if displayed
                .first()
                .is_some_and(|c| c.kind == MatchKind::TypoCorrected)
            {
                u64::MAX
            } else {
                freeze_ms.max(self.tuning.timing.route_a_freeze_floor_ms)
            };
            apply_anti_jitter_freeze_window(&displayed, merged, ra.elapsed_ms, route_a_freeze_ms)
        };
        let final_top1 = final_cands.first().map(|c| c.text.as_str());
        let top1_was_frozen = merged_top1.as_deref().is_some()
            && final_top1 != merged_top1.as_deref()
            && displayed.first().map(|c| c.text.as_str()) == final_top1;
        if top1_was_frozen {
            self.counters.inc_freeze_triggered();
            if ra.is_tier2 {
                self.counters.inc_tier2_dropped_frozen();
            }
        } else if ra.is_tier2 {
            self.counters.inc_tier2_displayed();
        } else {
            self.counters.inc_route_a_delivered();
        }
        self.sessions[pos].composing.all_candidates = final_cands;
        self.normalize_and_dedup_candidates(pos);
        self.apply_emoji_suggestions(pos);
        ra_sid == target_sid
    }

    #[cfg(feature = "neural-mlx")]
    fn apply_ghost_result(&mut self, ghost: GhostResult, target_sid: SessionId) -> bool {
        let ghost_sid = SessionId(ghost.session_id);
        let ghost_gen = GenerationId(ghost.generation_id);
        let Some(pos) = self.sessions.iter().position(|s| s.id == ghost_sid) else {
            return false;
        };
        let sess = &mut self.sessions[pos];
        if sess.composing.generation != ghost_gen
            || sess.is_composing()
            || sess.ghost.dismissed
            || sess.ghost.suggestion.is_some()
        {
            return false;
        }
        sess.ghost.suggestion = Some(ghost.ghost_text);
        ghost_sid == target_sid
    }

    /// Re-decodes an active composing session using an external synchronous [`NeuralReranker`]
    /// (such as iOS `CoreMLMicroReranker` on Apple Neural Engine) to enable mid-sentence
    /// open-prefix beam guidance, full-sentence neural scoring, and conservative `{的, 地, 得}`
    /// grammatical particle polish on Top-1 (`RES-150 Wave 11c`).
    ///
    /// Returns `None` if `session_id` is missing, `generation_id` is stale, `raw_buffer` is empty,
    /// the user has already moved the highlight cursor or expanded the grid (PM-24 WYSIWYG lock),
    /// or `inline_english_mode` is active.
    pub fn rescore_session_with_external_reranker(
        &mut self,
        session_id: u64,
        generation_id: u64,
        reranker: &Arc<dyn NeuralReranker>,
        now_epoch_secs: u64,
    ) -> Option<EngineResponse> {
        #[derive(Debug)]
        struct ArcRerankerAdapter(Arc<dyn NeuralReranker>);
        impl NeuralReranker for ArcRerankerAdapter {
            fn score_batch(
                &self,
                left_context: &str,
                app_bundle_id: &str,
                candidates: &[Candidate],
            ) -> Vec<f32> {
                self.0.score_batch(left_context, app_bundle_id, candidates)
            }

            fn score_open_prefix_batch(
                &self,
                left_context: &str,
                app_bundle_id: &str,
                candidates: &[Candidate],
            ) -> Vec<f32> {
                self.0
                    .score_open_prefix_batch(left_context, app_bundle_id, candidates)
            }

            fn score_contextual_open_batch(
                &self,
                left_context: &str,
                app_bundle_id: &str,
                candidates: &[Candidate],
            ) -> Vec<f32> {
                self.0
                    .score_contextual_open_batch(left_context, app_bundle_id, candidates)
            }
        }

        let sid = SessionId(session_id);
        let target_gen = GenerationId(generation_id);
        let idx = self.sessions.iter().position(|s| s.id == sid)?;
        if self.inline_english_mode
            || self.sessions[idx].composing.generation != target_gen
            || self.sessions[idx].composing.keys.is_empty()
            || self.sessions[idx].composing.all_candidates.is_empty()
            || self.sessions[idx].composing.selected_global_idx != 0
            || self.sessions[idx].composing.grid_expanded
        {
            return None;
        }

        let raw_clone = self.sessions[idx].composing.keys.as_str().to_string();
        let app_clone = self.sessions[idx].app_bundle_id.clone();
        let effective_left = self.effective_left_context(idx);
        let touch_hints_clone = self.sessions[idx].composing.keys.hints().to_vec();
        let ctx = DecodeContext {
            left_context: &effective_left,
            app_bundle_id: &app_clone,
            scheme: self.config.scheme,
            fuzzy: self.config.fuzzy,
            pangu_spacing: self.config.pangu_spacing,
            uppercase_triggers_english: self.config.uppercase_triggers_english,
            english_auto_correct: self.config.english_auto_correct,
            now_epoch_secs,
            touch_hints: &touch_hints_clone,
            single_initial: self.config.single_letter_shortcuts,
        };

        let guided_decoder =
            LatticeDecoder::new().with_reranker(Box::new(ArcRerankerAdapter(Arc::clone(reranker))));
        let mut cands = guided_decoder.decode(&raw_clone, &self.lexicon, &self.user_store, &ctx);
        if cands.is_empty() {
            return None;
        }

        Self::polish_top_candidate_de_particles(
            &effective_left,
            &app_clone,
            reranker.as_ref(),
            &mut cands,
        );

        self.sessions[idx].composing.all_candidates = cands;
        self.normalize_and_dedup_candidates(idx);
        self.inject_live_entity_stage1_matches(idx, &raw_clone);
        self.sessions[idx].composing.tab_completion =
            extract_tab_only_completion(&mut self.sessions[idx].composing.all_candidates);
        self.apply_emoji_suggestions(idx);

        Some(self.build_snapshot(idx, true, String::new()))
    }

    /// Runs a single batched neural check over `{的, 地, 得}` grammatical particle swaps of the
    /// Top-1 candidate, promoting a swapped variant only when it beats the original by a strict
    /// hysteresis margin (`+0.12` scaled nats, preventing false flips).
    pub(crate) fn polish_top_candidate_de_particles(
        left_context: &str,
        app_bundle_id: &str,
        reranker: &dyn NeuralReranker,
        cands: &mut Vec<Candidate>,
    ) {
        const DE_PARTICLES: [char; 3] = ['的', '地', '得'];
        const HYSTERESIS_MARGIN: f32 = 0.12;
        const MAX_VARIANTS: usize = 5;

        let Some(top0) = cands.first() else {
            return;
        };
        if matches!(top0.kind, MatchKind::CodeSwitch | MatchKind::Completion) {
            return;
        }
        let orig_text = top0.text.clone();
        let chars: Vec<char> = orig_text.chars().collect();
        let mut variants: Vec<Candidate> = Vec::with_capacity(MAX_VARIANTS + 1);
        variants.push(top0.clone());

        'outer: for (pos, &ch) in chars.iter().enumerate() {
            if !DE_PARTICLES.contains(&ch) {
                continue;
            }
            for &alt in &DE_PARTICLES {
                if alt == ch {
                    continue;
                }
                let mut mutated = chars.clone();
                mutated[pos] = alt;
                let text: String = mutated.into_iter().collect();
                if variants.iter().all(|v| v.text != text) {
                    let mut cand = top0.clone();
                    cand.text = text;
                    variants.push(cand);
                    if variants.len() > MAX_VARIANTS {
                        break 'outer;
                    }
                }
            }
        }
        if variants.len() <= 1 {
            return;
        }

        let scores = reranker.score_batch(left_context, app_bundle_id, &variants);
        let Some(&base_score) = scores.first() else {
            return;
        };
        if !base_score.is_finite() {
            return;
        }
        let mut best_idx = 0usize;
        let mut best_score = base_score;
        for (i, &sc) in scores.iter().enumerate().skip(1) {
            if sc.is_finite() && sc > best_score {
                best_score = sc;
                best_idx = i;
            }
        }
        if best_idx > 0 && (best_score - base_score) >= HYSTERESIS_MARGIN {
            let mut winner = variants[best_idx].clone();
            let winner_text = winner.text.clone();
            // Place the winning variant at Top-1 WITHOUT overwriting/erasing the original Top-1
            // (so e.g. promoting `得` for `de` keeps `的` immediately accessible at Top-2).
            winner.score = cands[0].score + (best_score - base_score);
            cands.retain(|c| c.text != winner_text);
            cands.insert(0, winner);
        }
    }
}
