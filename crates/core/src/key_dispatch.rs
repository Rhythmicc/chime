//! Synchronous keystroke dispatch, composing control/paging/quick-select state transitions,
//! candidate selection/demotion, raw preedit editing, and Stage-1/Route-A recomputation.

#[cfg(feature = "neural-mlx")]
use std::time::Instant;

use chime_decoder::{Candidate, DecodeContext, MatchKind};
use chime_phonetics::{
    ShuangpinScheme, TouchKeyHint, char_tone_mask_for_syllable, format_segmented_preedit,
};

use crate::{
    CandidateLayout, CandidateSliceResponse, ChimeEngine, EngineResponse, KeyEvent,
    PunctuationState, VirtualKey, apply_boundary_pangu_spacing, domain::SessionId,
    extract_tab_only_completion, is_cjk_hanzi,
};
#[cfg(feature = "neural-mlx")]
use crate::{RouteADispatch, domain::GenerationId, has_incomplete_syllable_tail};

impl ChimeEngine {
    /// Returns `true` while an asynchronous Route A neural beam decode is still in flight for
    /// `session_id`'s current keystroke generation.
    #[cfg(not(feature = "neural-mlx"))]
    #[must_use]
    #[allow(clippy::unused_self)]
    pub const fn is_route_a_pending(&self, _session_id: u64) -> bool {
        false
    }

    /// Returns a 26-bit lowercase ASCII bitmask (`bit 0 = 'a' .. bit 25 = 'z'`) of keys that can
    /// validly continue the active session's trailing syllable (`DES-370 §1.1`).
    #[must_use]
    pub fn valid_next_pinyin_keys(&self, session_id: u64) -> u32 {
        let sid = SessionId(session_id);
        let Some(sess) = self.sessions.iter().find(|s| s.id == sid) else {
            return 0;
        };
        if sess.composing.keys.is_empty() {
            return 0;
        }
        chime_decoder::valid_next_pinyin_keys(sess.composing.keys.as_str(), self.config.scheme)
    }

    /// Processes a single key event synchronously on the hot path.
    pub fn process_key(
        &mut self,
        session_id: u64,
        event: KeyEvent,
        now_epoch_secs: u64,
    ) -> EngineResponse {
        self.process_key_with_touch_hint(session_id, event, TouchKeyHint::default(), now_epoch_secs)
    }

    /// Processes a single key event accompanied by a 2D touchscreen neighbor hint (`DES-359 §4.2`).
    pub fn process_key_with_touch_hint(
        &mut self,
        session_id: u64,
        event: KeyEvent,
        touch_hint: TouchKeyHint,
        now_epoch_secs: u64,
    ) -> EngineResponse {
        // Opportunistically drain any finished Stage-2 rerank before handling the new key.
        let _ = self.poll_async_rerank(session_id);

        if event.secure_input || event.has_command_or_ctrl {
            self.reset_session(session_id);
            return EngineResponse::default();
        }

        let Some(idx) = self.touch_session(session_id) else {
            return EngineResponse::default();
        };

        self.sessions[idx].inline_english_mode = self.inline_english_mode;
        if self.inline_english_mode {
            return self.handle_inline_english_key(idx, event, now_epoch_secs);
        }

        let ch = event.ascii_char;
        let is_composing = self.sessions[idx].is_composing();

        if !is_composing
            && let Some(resp) = self.handle_idle_virtual_key(idx, event, now_epoch_secs)
        {
            return resp;
        }

        if is_composing
            && let Some(nav_resp) = self.handle_composing_control_key(idx, event, now_epoch_secs)
        {
            return nav_resp;
        }

        // Microsoft Shuangpin uses `;` as the `ing` final key when already composing or after an
        // initial.
        let is_ms_ing_semicolon = self.config.scheme == ShuangpinScheme::Microsoft
            && ch == b';'
            && !self.sessions[idx].composing.keys.is_empty();

        let starts_composing = ch.is_ascii_alphabetic();
        let continues_composing = !self.sessions[idx].composing.keys.is_empty()
            && (ch.is_ascii_alphanumeric()
                || is_ms_ing_semicolon
                || matches!(ch, b'\'' | b'_' | b'.' | b'-' | b'/'));

        if starts_composing || continues_composing {
            self.sessions[idx].composing.push_key(ch, touch_hint);
            return self.recompute_session(idx, now_epoch_secs);
        }

        if self.config.chinese_punctuation
            && ch != 0
            && let Some(resp) =
                self.handle_chinese_punctuation_key(idx, ch, is_composing, now_epoch_secs)
        {
            return resp;
        }

        // Symmetric Pangu auto-spacing before standalone ASCII digits typed right after CJK Hanzi
        // (`我有` + `100` + `个` -> `我有 100 个` when `pangu_spacing == true`, `我有100个` when
        // false).
        if !is_composing
            && self.config.pangu_spacing
            && ch.is_ascii_digit()
            && self.sessions[idx]
                .context
                .last_char()
                .is_some_and(is_cjk_hanzi)
        {
            let spaced = format!(" {}", char::from(ch));
            self.sessions[idx].record_emitted_text(&spaced);
            return EngineResponse {
                handled: true,
                committed_text: spaced,
                chinese_punctuation: self.config.chinese_punctuation,
                candidate_layout: self.config.candidate_layout,
                candidate_font_size: self.config.candidate_font_size,
                show_status_toast: self.config.show_status_toast,
                ..EngineResponse::default()
            };
        }

        if !is_composing && (ch.is_ascii_graphic() || ch == b' ') {
            let s = char::from(ch).to_string();
            self.sessions[idx].record_emitted_text(&s);
        }

        EngineResponse {
            chinese_punctuation: self.config.chinese_punctuation,
            candidate_layout: self.config.candidate_layout,
            candidate_font_size: self.config.candidate_font_size,
            show_status_toast: self.config.show_status_toast,
            ..EngineResponse::default()
        }
    }

    fn handle_idle_virtual_key(
        &mut self,
        idx: usize,
        event: KeyEvent,
        now_epoch_secs: u64,
    ) -> Option<EngineResponse> {
        match event.virtual_key() {
            VirtualKey::Tab if !event.shift && !self.sessions[idx].ghost.dismissed => {
                let resolved_ghost = self.sessions[idx]
                    .ghost
                    .suggestion
                    .take()
                    .or_else(|| self.compute_ghost_for_session(idx));
                if let Some(ghost) = resolved_ghost {
                    let prev_w = self.sessions[idx].last_committed_word.clone();
                    if !prev_w.is_empty() {
                        self.user_store
                            .record_bigram(&prev_w, &ghost, now_epoch_secs);
                    }
                    self.sessions[idx].last_committed_word.clone_from(&ghost);
                    self.sessions[idx].record_emitted_text(&ghost);
                    self.sessions[idx].ghost.suggestion = self.compute_ghost_for_session(idx);
                    self.maybe_dispatch_neural_ghost(idx);
                    return Some(self.build_snapshot(idx, true, ghost));
                }
                self.sessions[idx].context.clear_left();
                self.sessions[idx].ghost.clear();
            }
            VirtualKey::Escape if self.sessions[idx].ghost.suggestion.is_some() => {
                // Dismiss ghost suggestion on Escape without passing Esc to host app.
                self.sessions[idx].ghost.dismiss();
                return Some(self.build_snapshot(idx, true, String::new()));
            }
            VirtualKey::Delete => {
                // Idle Backspace: keep sliding `left_context` accurate in terminals AND
                // symmetrically revert any just-auto-committed Top-1 phrase across
                // `user_habits`, `custom_words`, and `app_affinity`.
                self.sessions[idx].pop_left_context_chars(1);
                if let Some(prev) = self.sessions[idx].last_auto_committed.take() {
                    self.user_store.revert_commit_for_app(
                        &prev.reading,
                        &prev.surface,
                        &prev.app_bundle_id,
                    );
                }
                self.sessions[idx].ghost.suggestion = None;
                return Some(EngineResponse {
                    handled: false,
                    chinese_punctuation: self.config.chinese_punctuation,
                    candidate_layout: self.config.candidate_layout,
                    ..EngineResponse::default()
                });
            }
            VirtualKey::Return => {
                self.sessions[idx].record_emitted_text("\n");
                let rolling_app = self.sessions[idx].app_bundle_id.clone();
                self.record_app_rolling_context(&rolling_app, "\n");
                self.sessions[idx].last_auto_committed = None;
                self.sessions[idx].ghost.suggestion = None;
            }
            VirtualKey::Left
            | VirtualKey::Right
            | VirtualKey::Up
            | VirtualKey::Down
            | VirtualKey::PageUp
            | VirtualKey::PageDown
            | VirtualKey::Other(0x73 | 0x77) => {
                // Cursor moved to an unknown document offset; clear cached `left_context` so
                // stale trailing CJK never injects a stray Pangu space after English/whitespace.
                self.sessions[idx].context.clear_left();
                self.sessions[idx].ghost.clear();
            }
            _ => {
                self.sessions[idx].ghost.clear();
            }
        }
        None
    }

    fn handle_chinese_punctuation_key(
        &mut self,
        idx: usize,
        ch: u8,
        is_composing: bool,
        now_epoch_secs: u64,
    ) -> Option<EngineResponse> {
        if is_composing && PunctuationState::triggers_preedit_commit(ch) {
            let pick = self.sessions[idx].composing.selected_global_idx;
            let mut resp = self.commit_candidate_global(idx, pick, now_epoch_secs, true);
            // If partial commit left remaining chars, flush top-1 of remainder too.
            if !self.sessions[idx].composing.keys.is_empty() {
                let tail = self.commit_candidate_global(idx, 0, now_epoch_secs, false);
                resp.committed_text.push_str(&tail.committed_text);
            }
            let prev_ch = self.sessions[idx].context.last_char();
            if let Some(mapped) = self.sessions[idx].punctuation.map_punctuation(ch, prev_ch) {
                resp.committed_text.push_str(mapped);
                self.sessions[idx].record_emitted_text(mapped);
                self.sessions[idx].ghost.suggestion = self.compute_ghost_for_session(idx);
                resp.ghost_text = self.sessions[idx].ghost.text_or_empty();
            }
            resp.preedit_text.clear();
            resp.candidates.clear();
            return Some(resp);
        }
        if !is_composing {
            let prev_ch = self.sessions[idx].context.last_char();
            if let Some(mapped) = self.sessions[idx].punctuation.map_punctuation(ch, prev_ch) {
                self.sessions[idx].record_emitted_text(mapped);
                let next_ghost = self.compute_ghost_for_session(idx);
                self.sessions[idx].ghost.suggestion.clone_from(&next_ghost);
                return Some(EngineResponse {
                    handled: true,
                    committed_text: mapped.to_string(),
                    chinese_punctuation: self.config.chinese_punctuation,
                    ghost_text: next_ghost.unwrap_or_default(),
                    candidate_layout: self.config.candidate_layout,
                    ..EngineResponse::default()
                });
            }
        }
        None
    }

    /// Selects candidate `page_relative_index` (`0..eff_page_size`) on the active page (e.g. mouse
    /// click).
    pub fn select_candidate(
        &mut self,
        session_id: u64,
        page_relative_index: usize,
        now_epoch_secs: u64,
    ) -> EngineResponse {
        let Some(idx) = self.touch_session(session_id) else {
            return EngineResponse::default();
        };
        if !self.sessions[idx].is_composing()
            && let Some(ghost) = self.sessions[idx].ghost.suggestion.take()
        {
            self.sessions[idx].record_emitted_text(&ghost);
            self.sessions[idx].ghost.suggestion = self.compute_ghost_for_session(idx);
            self.maybe_dispatch_neural_ghost(idx);
            return self.build_snapshot(idx, true, ghost);
        }
        let page_size = self.effective_page_size(idx);
        let page_start = (self.sessions[idx].composing.selected_global_idx / page_size) * page_size;
        let global_idx = page_start + page_relative_index;
        self.commit_candidate_global(idx, global_idx, now_epoch_secs, false)
    }

    /// Selects a candidate directly by its 0-based `global_index` across the entire candidate list
    /// (independent of desktop page offsets, for continuous touch-scrolling UIs on iOS).
    pub fn select_candidate_global(
        &mut self,
        session_id: u64,
        global_index: usize,
        now_epoch_secs: u64,
    ) -> EngineResponse {
        let Some(idx) = self.touch_session(session_id) else {
            return EngineResponse::default();
        };
        if !self.sessions[idx].is_composing()
            && let Some(ghost) = self.sessions[idx].ghost.suggestion.take()
        {
            self.sessions[idx].record_emitted_text(&ghost);
            self.sessions[idx].ghost.suggestion = self.compute_ghost_for_session(idx);
            self.maybe_dispatch_neural_ghost(idx);
            return self.build_snapshot(idx, true, ghost);
        }
        self.commit_candidate_global(idx, global_index, now_epoch_secs, false)
    }

    /// Returns a lazy slice `offset..offset+limit` from the session's active ranked candidate list
    /// without mutating pagination state (for iOS continuous horizontal/vertical scrolling).
    #[must_use]
    pub fn candidates_slice(
        &self,
        session_id: u64,
        offset: usize,
        limit: usize,
    ) -> CandidateSliceResponse {
        let sid = SessionId(session_id);
        let Some(sess) = self.sessions.iter().find(|s| s.id == sid) else {
            return CandidateSliceResponse::default();
        };
        let total = sess.composing.all_candidates.len();
        if offset >= total || limit == 0 {
            return CandidateSliceResponse {
                offset: offset.min(total),
                total_candidates: total,
                candidates: Vec::new(),
                candidate_tones: Vec::new(),
            };
        }
        let end = offset.saturating_add(limit).min(total);
        let slice = sess.composing.all_candidates[offset..end].to_vec();
        let first_syl = Self::first_syllable_hint(sess.composing.keys.as_str(), self.config.scheme);
        let tones = Self::compute_candidate_tones(&slice, &first_syl);
        CandidateSliceResponse {
            offset,
            total_candidates: total,
            candidates: slice,
            candidate_tones: tones,
        }
    }

    /// Demotes or purges the learned personal-dictionary entry corresponding to `global_index` in
    /// the active composing session (long-press delete/demote on mobile) and recomputes candidates.
    pub fn demote_candidate_global(
        &mut self,
        session_id: u64,
        global_index: usize,
        now_epoch_secs: u64,
    ) -> EngineResponse {
        let Some(idx) = self.touch_session(session_id) else {
            return EngineResponse::default();
        };
        let Some(chosen) = self.sessions[idx]
            .composing
            .all_candidates
            .get(global_index)
            .cloned()
        else {
            return self.build_snapshot(idx, false, String::new());
        };
        let raw_buf = self.sessions[idx].composing.keys.as_str().to_string();
        let consumed = chosen.consumed_bytes.min(raw_buf.len());
        let reading_slice = if consumed > 0 && raw_buf.is_char_boundary(consumed) {
            &raw_buf[..consumed]
        } else {
            raw_buf.as_str()
        };
        let normalized_reading: String = reading_slice
            .chars()
            .filter(char::is_ascii_alphabetic)
            .map(|c| c.to_ascii_lowercase())
            .collect();
        let replacement_hint = self.sessions[idx]
            .composing
            .all_candidates
            .iter()
            .enumerate()
            .find(|(i, c)| {
                *i != global_index
                    && c.text != chosen.text
                    && c.consumed_bytes == chosen.consumed_bytes
                    && !matches!(c.kind, MatchKind::Completion | MatchKind::Emoji)
            })
            .or_else(|| {
                self.sessions[idx]
                    .composing
                    .all_candidates
                    .iter()
                    .enumerate()
                    .find(|(i, c)| {
                        *i != global_index
                            && c.text != chosen.text
                            && !matches!(c.kind, MatchKind::Completion | MatchKind::Emoji)
                    })
            })
            .map(|(_, c)| c.text.clone());

        if !normalized_reading.is_empty() && !chosen.text.is_empty() {
            self.user_store
                .demote_or_purge_misrecognition(&normalized_reading, &chosen.text);
            if let Some(alt) = replacement_hint {
                self.user_store
                    .record_negative_feedback(&normalized_reading, &chosen.text, &alt);
            }
            self.sessions[idx].composing.decode_cache.clear();
        }
        let mut resp = self.recompute_session(idx, now_epoch_secs);
        resp.toast_override = format!("已降低「{}」权重", chosen.text);
        resp
    }

    /// Replaces the active session's raw composing buffer (used for interactive syllable splitting
    /// with `'` or truncating back to an earlier syllable on mobile) and recomputes candidates.
    pub fn edit_preedit_raw(
        &mut self,
        session_id: u64,
        new_raw: &str,
        now_epoch_secs: u64,
    ) -> EngineResponse {
        /// Maximum composing keystroke length accepted by `edit_preedit_raw` (~80+ syllables) to
        /// prevent multi-second Viterbi UI freezes on adversarial or buggy client payloads.
        const MAX_PREEDIT_RAW_BYTES: usize = 256;
        let Some(idx) = self.touch_session(session_id) else {
            return EngineResponse::default();
        };
        let cleaned: String = new_raw
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '\'')
            .take(MAX_PREEDIT_RAW_BYTES)
            .collect();
        self.sessions[idx].composing.initial_rejected_top1 = None;
        self.sessions[idx]
            .composing
            .keys
            .replace_without_hints(&cleaned);
        self.sessions[idx].composing.decode_cache.clear();
        self.recompute_session(idx, now_epoch_secs)
    }

    pub(crate) fn first_syllable_hint(raw_buffer: &str, scheme: ShuangpinScheme) -> String {
        if raw_buffer.is_empty() {
            return String::new();
        }
        let seg = format_segmented_preedit(raw_buffer, scheme);
        seg.split([' ', '\''])
            .next()
            .unwrap_or_default()
            .to_ascii_lowercase()
    }

    pub(crate) fn compute_candidate_tones(
        candidates: &[Candidate],
        first_syllable: &str,
    ) -> Vec<u8> {
        candidates
            .iter()
            .map(|c| {
                c.text
                    .chars()
                    .next()
                    .map_or(0, |ch| char_tone_mask_for_syllable(ch, first_syllable))
            })
            .collect()
    }

    /// One-shot stateless decode helper used by CLI and offline benchmark harnesses.
    #[must_use]
    pub fn decode_stateless(
        &self,
        raw_input: &str,
        left_context: &str,
        app_bundle_id: &str,
    ) -> Vec<Candidate> {
        let ctx = DecodeContext {
            left_context,
            app_bundle_id,
            scheme: self.config.scheme,
            fuzzy: self.config.fuzzy,
            pangu_spacing: self.config.pangu_spacing,
            uppercase_triggers_english: self.config.uppercase_triggers_english,
            english_auto_correct: self.config.english_auto_correct,
            now_epoch_secs: 0,
            touch_hints: &[],
            single_initial: self.config.single_letter_shortcuts,
        };
        self.decoder
            .decode(raw_input, &self.lexicon, &self.user_store, &ctx)
    }

    fn handle_composing_control_key(
        &mut self,
        idx: usize,
        event: KeyEvent,
        now_epoch_secs: u64,
    ) -> Option<EngineResponse> {
        let ch = event.ascii_char;
        let total = self.sessions[idx].composing.all_candidates.len();
        let page_size = self.effective_page_size(idx);
        let grid = self.sessions[idx].composing.grid_expanded;

        match event.virtual_key() {
            VirtualKey::Space => {
                let sel = self.sessions[idx].composing.selected_global_idx;
                return Some(self.commit_candidate_global(idx, sel, now_epoch_secs, true));
            }
            VirtualKey::Return => {
                let mut raw_out = std::mem::take(&mut self.sessions[idx].composing.partial_prefix);
                raw_out.push_str(&self.sessions[idx].composing.keys.take_raw());
                self.sessions[idx].clear_composing();
                let out = apply_boundary_pangu_spacing(
                    self.sessions[idx].context.left(),
                    &raw_out,
                    self.config.pangu_spacing,
                );
                self.sessions[idx].record_emitted_text(&out);
                return Some(EngineResponse {
                    handled: true,
                    committed_text: out,
                    chinese_punctuation: self.config.chinese_punctuation,
                    candidate_layout: self.config.candidate_layout,
                    ..EngineResponse::default()
                });
            }
            VirtualKey::Delete => {
                self.sessions[idx].composing.backspace();
                return Some(self.recompute_session(idx, now_epoch_secs));
            }
            VirtualKey::Escape => {
                if grid {
                    self.sessions[idx].composing.grid_expanded = false;
                    return Some(self.build_snapshot(idx, true, String::new()));
                }
                self.sessions[idx].clear_composing();
                return Some(EngineResponse {
                    handled: true,
                    chinese_punctuation: self.config.chinese_punctuation,
                    candidate_layout: self.config.candidate_layout,
                    ..EngineResponse::default()
                });
            }
            VirtualKey::Tab if total >= 1 => {
                if let Some(resp) =
                    self.handle_composing_tab_key(idx, event.shift, total, now_epoch_secs)
                {
                    return Some(resp);
                }
            }
            _ => {}
        }

        if let Some(resp) =
            self.handle_composing_navigation_key(idx, event, ch, total, page_size, grid)
        {
            return Some(resp);
        }

        self.handle_composing_quick_select(idx, ch, total, page_size, grid, now_epoch_secs)
    }

    fn handle_composing_tab_key(
        &mut self,
        idx: usize,
        shift: bool,
        total: usize,
        now_epoch_secs: u64,
    ) -> Option<EngineResponse> {
        if !shift {
            if let Some(comp) = self.sessions[idx].composing.tab_completion.take() {
                return Some(self.commit_candidate_value(idx, &comp, 0, now_epoch_secs));
            }
            let cur = self.sessions[idx]
                .composing
                .selected_global_idx
                .min(total - 1);
            let cur_text = &self.sessions[idx].composing.all_candidates[cur].text;
            if self.lexicon.next_clause_completion(cur_text).is_some()
                || self.user_store.predict_next_phrase(cur_text).is_some()
            {
                return Some(self.commit_candidate_global(idx, cur, now_epoch_secs, false));
            }
        }
        if total > 1 {
            let comp = &mut self.sessions[idx].composing;
            let cur = comp.selected_global_idx;
            if let Some(prev) = comp.typo_rollback_prev_idx.take() {
                comp.selected_global_idx = prev.min(total - 1);
            } else if comp.all_candidates[cur].kind == MatchKind::TypoCorrected {
                if let Some(exact_idx) = comp
                    .all_candidates
                    .iter()
                    .position(|c| matches!(c.kind, MatchKind::Exact | MatchKind::CodeSwitch))
                {
                    comp.typo_rollback_prev_idx = Some(cur);
                    comp.selected_global_idx = exact_idx;
                } else {
                    comp.selected_global_idx = (cur + 1) % total;
                }
            } else {
                comp.selected_global_idx = (cur + 1) % total;
            }
            comp.user_touched_candidates = true;
            return Some(self.build_snapshot(idx, true, String::new()));
        }
        None
    }

    fn handle_composing_navigation_key(
        &mut self,
        idx: usize,
        event: KeyEvent,
        ch: u8,
        total: usize,
        page_size: usize,
        grid: bool,
    ) -> Option<EngineResponse> {
        let horizontal = self.config.candidate_layout == CandidateLayout::Horizontal;
        let is_next_page_key = (self.config.minus_equal_paging && ch == b'=')
            || (self.config.bracket_paging && ch == b']')
            || (self.config.comma_period_paging && ch == b'.');
        let is_prev_page_key = (self.config.minus_equal_paging && ch == b'-')
            || (self.config.bracket_paging && ch == b'[')
            || (self.config.comma_period_paging && ch == b',');

        match event.virtual_key() {
            VirtualKey::Down if total > 0 => {
                let comp = &mut self.sessions[idx].composing;
                comp.user_touched_candidates = true;
                if !grid && total > page_size {
                    comp.grid_expanded = true;
                } else if grid {
                    let next = comp.selected_global_idx + 5;
                    comp.selected_global_idx = if next < total { next } else { total - 1 };
                } else {
                    comp.selected_global_idx = (comp.selected_global_idx + 1) % total;
                }
                return Some(self.build_snapshot(idx, true, String::new()));
            }
            VirtualKey::Up if total > 0 => {
                let comp = &mut self.sessions[idx].composing;
                comp.user_touched_candidates = true;
                let cur = comp.selected_global_idx;
                if grid {
                    if cur < 5 {
                        comp.grid_expanded = false;
                    } else {
                        comp.selected_global_idx = cur - 5;
                    }
                } else {
                    comp.selected_global_idx = if cur == 0 { total - 1 } else { cur - 1 };
                }
                return Some(self.build_snapshot(idx, true, String::new()));
            }
            VirtualKey::Right if total > 0 => {
                let comp = &mut self.sessions[idx].composing;
                comp.user_touched_candidates = true;
                comp.selected_global_idx = (comp.selected_global_idx + 1) % total;
                return Some(self.build_snapshot(idx, true, String::new()));
            }
            VirtualKey::Left if total > 0 => {
                let comp = &mut self.sessions[idx].composing;
                comp.user_touched_candidates = true;
                let cur = comp.selected_global_idx;
                comp.selected_global_idx = if cur == 0 { total - 1 } else { cur - 1 };
                return Some(self.build_snapshot(idx, true, String::new()));
            }
            VirtualKey::PageDown if total > page_size => {
                return Some(
                    self.turn_candidate_page(idx, total, page_size, grid, horizontal, true),
                );
            }
            VirtualKey::PageUp if total > page_size => {
                return Some(
                    self.turn_candidate_page(idx, total, page_size, grid, horizontal, false),
                );
            }
            _ => {}
        }

        if is_next_page_key && total > page_size {
            return Some(self.turn_candidate_page(idx, total, page_size, grid, horizontal, true));
        }
        if is_prev_page_key && total > page_size {
            return Some(self.turn_candidate_page(idx, total, page_size, grid, horizontal, false));
        }
        None
    }

    fn turn_candidate_page(
        &mut self,
        idx: usize,
        total: usize,
        page_size: usize,
        grid: bool,
        horizontal: bool,
        forward: bool,
    ) -> EngineResponse {
        let comp = &mut self.sessions[idx].composing;
        comp.user_touched_candidates = true;
        if !grid && horizontal {
            comp.grid_expanded = true;
        }
        if forward {
            let next_page = ((comp.selected_global_idx / page_size) + 1) * page_size;
            comp.selected_global_idx = if next_page < total { next_page } else { 0 };
        } else {
            let cur_page = comp.selected_global_idx / page_size;
            comp.selected_global_idx = cur_page.saturating_sub(1) * page_size;
        }
        self.build_snapshot(idx, true, String::new())
    }

    fn handle_composing_quick_select(
        &mut self,
        idx: usize,
        ch: u8,
        total: usize,
        page_size: usize,
        grid: bool,
        now_epoch_secs: u64,
    ) -> Option<EngineResponse> {
        // Optional `;` / `'` quick selection of 2nd and 3rd candidates (Sogou/Doubao/Rime style).
        if self.config.semicolon_apostrophe_select && !grid {
            let page_start =
                (self.sessions[idx].composing.selected_global_idx / page_size) * page_size;
            if ch == b';'
                && self.config.scheme != ShuangpinScheme::Microsoft
                && page_size >= 2
                && page_start + 1 < total
            {
                return Some(self.commit_candidate_global(
                    idx,
                    page_start + 1,
                    now_epoch_secs,
                    false,
                ));
            }
            if ch == b'\'' && page_size >= 3 && page_start + 2 < total {
                return Some(self.commit_candidate_global(
                    idx,
                    page_start + 2,
                    now_epoch_secs,
                    false,
                ));
            }
        }

        // Digit selection:
        // - In 5x5 grid: `1..=5` selects column `0..5` on the currently highlighted row.
        // - In compact bar: `1..=bar_size` selects on the current bar page.
        if (b'1'..=b'9').contains(&ch) {
            let rel = usize::from(ch - b'1');
            let global_idx = if grid && rel < 5 {
                let row_start = (self.sessions[idx].composing.selected_global_idx / 5) * 5;
                Some(row_start + rel)
            } else if !grid && rel < page_size {
                let page_start =
                    (self.sessions[idx].composing.selected_global_idx / page_size) * page_size;
                Some(page_start + rel)
            } else {
                None
            };
            if let Some(g_idx) = global_idx
                && g_idx < total
            {
                return Some(self.commit_candidate_global(idx, g_idx, now_epoch_secs, false));
            }
        }

        // Period `.` when composing a pure Chinese phrase commits candidate #1 + `。`.
        if self.config.chinese_punctuation
            && ch == b'.'
            && !self.sessions[idx]
                .composing
                .keys
                .as_str()
                .bytes()
                .any(|b| b.is_ascii_digit())
            && self.sessions[idx]
                .composing
                .all_candidates
                .first()
                .is_some_and(|c| c.kind != MatchKind::CodeSwitch)
        {
            let sel = self.sessions[idx].composing.selected_global_idx;
            let mut resp = self.commit_candidate_global(idx, sel, now_epoch_secs, true);
            if !self.sessions[idx].composing.keys.is_empty() {
                let tail = self.commit_candidate_global(idx, 0, now_epoch_secs, false);
                resp.committed_text.push_str(&tail.committed_text);
            }
            resp.committed_text.push('。');
            self.sessions[idx].record_emitted_text("。");
            return Some(resp);
        }

        None
    }

    #[cfg(feature = "neural-mlx")]
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    fn record_recompute_burst(&mut self, idx: usize, raw_clone: &str) -> (u64, bool) {
        let now_inst = Instant::now();
        let raw_len = raw_clone.len();
        let ar = &mut self.sessions[idx].composing.async_rerank;
        let gap_ms = ar
            .last_recompute_at
            .map(|prev| now_inst.saturating_duration_since(prev).as_millis() as f32);
        ar.last_recompute_at = Some(now_inst);

        if let Some(g) = gap_ms {
            if g < 360.0 {
                let ema = &mut ar.ema_key_gap_ms;
                *ema = if *ema <= 0.0 {
                    g
                } else {
                    0.65 * *ema + 0.35 * g
                };
            } else if g >= 600.0 {
                ar.ema_key_gap_ms = 0.0;
            }
        }

        let burst_coalesce_ms = if gap_ms.is_some_and(|g| g < 320.0) && raw_len >= 3 {
            let adaptive = (ar.ema_key_gap_ms * 1.30).round() as u64;
            adaptive.clamp(95, 215)
        } else {
            0
        };

        if raw_len < ar.last_route_a_checkpoint_len {
            ar.last_route_a_checkpoint_len = 0;
        }
        let lower_raw = raw_clone.to_ascii_lowercase();
        let need_cp = burst_coalesce_ms > 0
            && raw_len.saturating_sub(ar.last_route_a_checkpoint_len) >= 22
            && (chime_phonetics::can_segment_exact(&lower_raw)
                || !has_incomplete_syllable_tail(&lower_raw));
        if need_cp {
            ar.last_route_a_checkpoint_len = raw_len;
        }
        (burst_coalesce_ms, need_cp)
    }

    pub(crate) fn effective_left_context(&self, idx: usize) -> String {
        const MAX_CTX_CHARS: usize = 128;
        let app_id = &self.sessions[idx].app_bundle_id;
        let direct_left = self.sessions[idx].context.left();
        let direct_chars = direct_left.chars().count();
        let mut effective_left = String::new();
        // Always supplement short AX line context with recent per-app rolling commits (not only
        // when AX returns empty, `clade:RFC-64` M2.6), deduplicating any trailing overlap and
        // preserving `\n` turn boundaries within the 128-char window.
        if direct_chars < MAX_CTX_CHARS
            && let Some(rolling) = self.entity_bus.active_app_rolling_context(app_id)
        {
            if direct_left.trim().is_empty() || rolling.ends_with(direct_left) {
                let char_cnt = rolling.chars().count();
                if char_cnt > MAX_CTX_CHARS {
                    effective_left.extend(rolling.chars().skip(char_cnt - MAX_CTX_CHARS));
                } else {
                    effective_left.push_str(rolling);
                }
            } else {
                let budget = MAX_CTX_CHARS.saturating_sub(direct_chars + 1);
                if budget > 0 {
                    let r_chars = rolling.chars().count();
                    let prefix: String = if r_chars > budget {
                        rolling.chars().skip(r_chars - budget).collect()
                    } else {
                        rolling.to_string()
                    };
                    effective_left.push_str(&prefix);
                    if !prefix.ends_with('\n') && !direct_left.starts_with('\n') {
                        effective_left.push('\n');
                    }
                }
                effective_left.push_str(direct_left);
            }
        } else {
            effective_left.push_str(direct_left);
        }
        effective_left.push_str(&self.sessions[idx].composing.partial_prefix);
        effective_left
    }

    fn recompute_empty_buffer(&mut self, idx: usize) -> EngineResponse {
        #[cfg(feature = "neural-mlx")]
        if let Some(worker) = &self.async_reranker {
            worker.cancel_in_flight_route_a();
        }
        if !self.sessions[idx].composing.partial_prefix.is_empty() {
            let raw_committed = std::mem::take(&mut self.sessions[idx].composing.partial_prefix);
            self.sessions[idx].clear_composing();
            let committed = apply_boundary_pangu_spacing(
                self.sessions[idx].context.left(),
                &raw_committed,
                self.config.pangu_spacing,
            );
            self.sessions[idx].record_emitted_text(&committed);
            self.sessions[idx].ghost.suggestion = self.compute_ghost_for_session(idx);
            return self.build_snapshot(idx, true, committed);
        }
        self.sessions[idx].composing.all_candidates.clear();
        self.build_snapshot(idx, true, String::new())
    }

    #[cfg(feature = "neural-mlx")]
    fn dispatch_recompute_neural_stage(
        &mut self,
        idx: usize,
        gen_id: GenerationId,
        effective_left: String,
        raw_clone: &str,
        now_epoch_secs: u64,
        cands: Vec<Candidate>,
    ) -> Vec<Candidate> {
        let (burst_coalesce_ms, need_cache_checkpoint) =
            self.record_recompute_burst(idx, raw_clone);
        if self.sessions[idx].composing.user_touched_candidates
            || !self.sessions[idx].composing.partial_prefix.is_empty()
        {
            return cands;
        }
        let Some(worker) = &self.async_reranker else {
            return cands;
        };
        let app_clone = self.sessions[idx].app_bundle_id.clone();
        match self.dispatch_route_a(
            worker,
            self.sessions[idx].id.raw(),
            gen_id.raw(),
            &app_clone,
            &effective_left,
            !self.sessions[idx].context.right().trim().is_empty(),
            raw_clone,
            now_epoch_secs,
            burst_coalesce_ms,
            need_cache_checkpoint,
            &cands,
        ) {
            RouteADispatch::Sync(route_a_cands) => {
                if worker.has_tier2() {
                    self.sessions[idx].composing.async_rerank.pending_tier2_gen = Some(gen_id);
                }
                route_a_cands
            }
            RouteADispatch::PendingAsync => {
                self.sessions[idx]
                    .composing
                    .async_rerank
                    .pending_route_a_gen = Some(gen_id);
                if worker.has_tier2() {
                    self.sessions[idx].composing.async_rerank.pending_tier2_gen = Some(gen_id);
                }
                cands
            }
            RouteADispatch::SkipMidSyllable => cands,
            RouteADispatch::NotEligible => Self::rerank_candidates_with_budget(
                worker,
                self.sessions[idx].id.raw(),
                gen_id.raw(),
                app_clone,
                effective_left,
                raw_clone,
                cands,
                self.tuning.timing,
            ),
        }
    }

    pub(crate) fn recompute_session(&mut self, idx: usize, now_epoch_secs: u64) -> EngineResponse {
        let gen_id = self.sessions[idx].composing.generation.bump();
        self.sessions[idx].composing.selected_global_idx = 0;
        self.sessions[idx].composing.grid_expanded = false;
        self.sessions[idx].ghost.clear();
        self.sessions[idx].composing.typo_rollback_prev_idx = None;
        #[cfg(feature = "neural-mlx")]
        {
            self.sessions[idx]
                .composing
                .async_rerank
                .pending_route_a_gen = None;
            self.sessions[idx].composing.async_rerank.pending_tier2_gen = None;
        }

        if self.sessions[idx].composing.keys.is_empty() {
            return self.recompute_empty_buffer(idx);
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
        let cands = self.decoder.decode_incremental(
            &raw_clone,
            &self.lexicon,
            &self.user_store,
            &ctx,
            &mut self.sessions[idx].composing.decode_cache,
        );
        #[cfg(feature = "neural-mlx")]
        let cands = self.dispatch_recompute_neural_stage(
            idx,
            gen_id,
            effective_left,
            &raw_clone,
            now_epoch_secs,
            cands,
        );
        #[cfg(not(feature = "neural-mlx"))]
        let _ = gen_id;

        self.sessions[idx].composing.all_candidates = cands;
        self.normalize_and_dedup_candidates(idx);
        self.inject_live_entity_stage1_matches(idx, &raw_clone);
        // Sacred Bar Exactness Invariant: extract ALL `MatchKind::Completion` candidates out of
        // `all_candidates` into `tab_completion` so Space / `1..9` / mouse selection NEVER commit
        // untyped characters; continuations/completions trigger EXCLUSIVELY via `Tab`.
        self.sessions[idx].composing.tab_completion =
            extract_tab_only_completion(&mut self.sessions[idx].composing.all_candidates);
        self.apply_emoji_suggestions(idx);

        self.build_snapshot(idx, true, String::new())
    }
}
