//! Terminal beam candidate materialization, custom-phrase & completion injection, pronoun
//! symmetry, personal reranker head & `NeuralReranker` rescoring, and homophone expansion.

use std::{borrow::Cow, collections::HashMap};

use chime_lexicon::{HabitMemoryPort, Lexicon};
use chime_phonetics::{ShuangpinScheme, SyllableId, expand_shuangpin_pair_with_fuzzy};
use smallvec::SmallVec;

use crate::{
    BeamState, Candidate, DecodeContext, LatticeDecoder, LatticeEdge, MatchKind,
    linguistics::{
        apply_unmarked_pronoun_symmetry, cross_boundary_compound_chars,
        expand_fuzzy_prefix_queries, extract_context_anchors, extract_greedy_syllables,
        extract_greedy_syllables_with_fuzzy, has_explicit_feminine_antecedent,
        has_feminine_or_neuter_cue, matches_expected_clause_prefix,
        promote_or_synthesize_pronoun_twin,
    },
};

impl LatticeDecoder {
    #[allow(clippy::too_many_lines)]
    pub(crate) fn finalize_candidates<H: HabitMemoryPort + ?Sized>(
        &self,
        raw_input: &str,
        terminal_beams: &[BeamState],
        leading_edges: &[LatticeEdge],
        lexicon: &Lexicon,
        user_store: &H,
        ctx: &DecodeContext<'_>,
    ) -> Vec<Candidate> {
        let n = raw_input.len();
        let lower_all = raw_input.to_ascii_lowercase();
        let single_exact_syl = if ctx.scheme == ShuangpinScheme::Full && !raw_input.contains('\'') {
            ctx.fuzzy.lookup_exact(&lower_all)
        } else {
            None
        };
        let shuangpin_single_syls: SmallVec<[SyllableId; 6]> = if ctx.scheme
            != ShuangpinScheme::Full
            && lower_all.len() == 2
            && !raw_input.contains('\'')
        {
            let b = lower_all.as_bytes();
            expand_shuangpin_pair_with_fuzzy(ctx.scheme, b[0], b[1], &ctx.fuzzy)
                .into_iter()
                .map(|(id, _, _)| id)
                .collect()
        } else {
            SmallVec::new()
        };
        let is_single_syllable_input =
            single_exact_syl.is_some() || !shuangpin_single_syls.is_empty();

        let best_single_exact_score = if is_single_syllable_input {
            terminal_beams
                .iter()
                .filter(|st| {
                    !st.last_is_english
                        && st.kind == MatchKind::Exact
                        && st.text.chars().count() == 1
                })
                .map(|st| st.score)
                .fold(f32::NEG_INFINITY, f32::max)
        } else {
            f32::NEG_INFINITY
        };
        let mut exact_single_rank = 0usize;

        let has_left_ctx = !ctx.left_context.trim().is_empty();
        let cross_boundary_map = if has_left_ctx {
            let lead_syl = single_exact_syl.or_else(|| {
                leading_edges
                    .iter()
                    .find(|e| {
                        !e.is_english
                            && e.surface.chars().count() == 1
                            && e.kind == MatchKind::Exact
                            && e.end <= lower_all.len()
                    })
                    .and_then(|e| ctx.fuzzy.lookup_exact(&lower_all[..e.end]))
            });
            lead_syl
                .map_or_default(|syl| cross_boundary_compound_chars(ctx.left_context, syl, lexicon))
        } else {
            HashMap::new()
        };

        let mut full_candidates: Vec<Candidate> = terminal_beams
            .iter()
            .filter(|st| {
                // Never split a valid single syllable (`gen`) into multi-char vowel fragments
                // (`g + en = 个嗯`) when no apostrophe `'` was typed!
                !(is_single_syllable_input && !st.last_is_english && st.text.chars().count() > 1)
            })
            .map(|st| {
                // Single-syllable inputs and single-edge full-span words (`st.edge_count <= 1`,
                // e.g. `nihao` -> `你好`) already received their safely clamped `user_bonus`
                // (`[-1.5, 2.2]`) on the lattice edge. Never apply `score_boost` a second time
                // here — double-applying an unclamped negative penalty caused a single rejection
                // to banish the rejected word out of all candidate pages (GitHub #49).
                // Multi-edge composed paths (`st.edge_count >= 2`) only receive a bounded delta.
                let user_delta = if st.text.chars().count() == 1
                    || is_single_syllable_input
                    || st.edge_count <= 1
                {
                    0.0
                } else {
                    crate::finite_or_zero(user_store.score_boost(
                        raw_input,
                        &st.text,
                        ctx.app_bundle_id,
                        ctx.now_epoch_secs,
                    ))
                    .clamp(-1.25, 2.20)
                };
                // Demote rare single characters (`哏`, `艮`, `揯`) below top everyday 2-character
                // words (`根据`, `根本`) ONLY when `left_context` is empty! With surrounding
                // context (`玉` + `gui`), all homophone single characters must enter Stage-2 on
                // equal footing so contextual cohesion (`玉` + `桂`) is never pre-handicapped!
                let is_exact_single = is_single_syllable_input
                    && !st.last_is_english
                    && st.kind == MatchKind::Exact
                    && st.text.chars().count() == 1;
                if is_exact_single {
                    exact_single_rank += 1;
                }
                let rare_single_pen = if !has_left_ctx
                    && is_exact_single
                    && exact_single_rank > 2
                    && st.score < -4.35_f32.min(best_single_exact_score - 0.15)
                {
                    -3.20
                } else {
                    0.0
                };
                let cb_bonus = if is_exact_single {
                    cross_boundary_map.get(&st.text).copied().unwrap_or(0.0)
                } else {
                    0.0
                };
                Candidate {
                    text: st.text.clone(),
                    score: st.score + user_delta + rare_single_pen + cb_bonus,
                    kind: st.kind,
                    consumed_bytes: n,
                }
            })
            .collect();

        // First-principles canonical-exact dominance in Stage-1 Frame-0: when the user typed
        // 100% canonical exact Pinyin (`yuyicuowu`) and at least one exact Chinese decomposition
        // exists (`语义错误`), never let a static `.imepack` single-edge `TypoCorrected` guess
        // (`羽衣催舞` via `cuo -> cui`) steal Slot #1 in Frame-0 before Route A (`BI-12L`) scores
        // the true joint semantic likelihood.
        let full_is_canonical_pinyin =
            ctx.scheme == ShuangpinScheme::Full && chime_phonetics::can_segment_exact(&lower_all);
        if full_is_canonical_pinyin
            && n >= 4
            && let Some(best_exact_score) = full_candidates
                .iter()
                .filter(|c| c.kind == MatchKind::Exact)
                .map(|c| c.score)
                .reduce(f32::max)
        {
            for cand in &mut full_candidates {
                if cand.kind == MatchKind::TypoCorrected && cand.score >= best_exact_score {
                    cand.score = best_exact_score - 0.50;
                }
            }
        }
        let is_oov_fragmented = if !is_single_syllable_input && n >= 4 {
            terminal_beams
                .iter()
                .find(|st| !st.last_is_english)
                .is_some_and(|top| {
                    #[allow(clippy::cast_precision_loss)]
                    let char_cnt = top.text.chars().count().max(1) as f32;
                    let avg_score = top.score / char_cnt;
                    (top.edge_count >= 2
                        && !top.has_bigram_link
                        && (top.max_word_chars <= 1 || avg_score < -3.35))
                        || (full_is_canonical_pinyin && top.kind == MatchKind::TypoCorrected)
                        || (full_is_canonical_pinyin && char_cnt <= 2.0 && top.score < -5.80)
                })
        } else {
            false
        };

        // Include custom user-coined full phrases from L1 Cedar trie! Every commit is indexed
        // there under its reading, so for a lone initial that would replay raw-letter commits and
        // earlier picks as `Exact` candidates, outranking the lexicon (and surviving the
        // `single_letter_shortcuts` switch being turned off). Lone initials are ranked through
        // the habit boost on their `Abbreviation` edges instead.
        let folded_custom_key = chime_phonetics::fold_oov_apostrophes(&lower_all, ctx.scheme);
        let (custom_lookup_key, custom_phrases): (&str, &[(String, f32)]) =
            if ctx.is_lone_initial(&lower_all) {
                (lower_all.as_str(), &[])
            } else {
                let direct = user_store.lookup_custom_phrases(&lower_all);
                if direct.is_empty()
                    && let Some(ref folded) = folded_custom_key
                {
                    (
                        folded.as_str(),
                        user_store.lookup_custom_phrases(folded.as_str()),
                    )
                } else {
                    (lower_all.as_str(), direct)
                }
            };
        let is_raw_pinyin = raw_input.len() >= 2
            && raw_input.bytes().all(|b| b.is_ascii_lowercase())
            && chime_phonetics::can_segment_exact(raw_input)
            && !lexicon.is_known_valid_english(raw_input);
        for (surf, weight) in custom_phrases {
            if is_single_syllable_input && surf.chars().count() > 1 {
                continue;
            }
            // Never echo raw lowercase canonical Pinyin (`shengji`, `nihao`) from `user_habits`
            // into numbered candidate slots: pressing Return always commits raw Pinyin verbatim.
            if is_raw_pinyin && surf.eq_ignore_ascii_case(raw_input) {
                continue;
            }
            // Guard against a single accidental Top-1 commit of a bound/archaic polyphone
            // stitch (e.g. historical `wojiyong -> 我给用`, `commit_count == 1`) resurfacing from
            // `user_habits`/`custom_words` and bypassing the lattice bound-polyphone penalty.
            if has_unlexiconed_bound_polyphone_reading(lexicon, &lower_all, ctx.scheme, surf) {
                let auth =
                    user_store.candidate_authority(custom_lookup_key, surf, ctx.now_epoch_secs);
                if auth.commit_count < 2 && auth.neg_pref_count == 0 && !auth.is_consolidated {
                    continue;
                }
            }
            if !full_candidates.iter().any(|c| c.text == *surf) {
                let boost = crate::finite_or_zero(user_store.score_boost(
                    custom_lookup_key,
                    surf,
                    ctx.app_bundle_id,
                    ctx.now_epoch_secs,
                ))
                .clamp(0.0, 2.5);
                let safe_weight = crate::finite_or_zero(*weight).max(0.0);
                full_candidates.push(Candidate {
                    text: surf.clone(),
                    score: -2.0 + (1.0 + safe_weight).ln() + boost * 0.45,
                    kind: MatchKind::Exact,
                    consumed_bytes: n,
                });
            }
        }

        // Include derived initialisms (`lyd` -> `李易达` after committing `liyida` once) for
        // Full-Pinyin non-syllable abbreviation queries, never hijacking canonical Full Pinyin
        // words (`mama`, `dada`) or valid single syllables (`la`, `da`).
        let abbrev_lookup_key: Cow<'_, str> = if lower_all.contains('\'') {
            Cow::Owned(lower_all.replace('\'', ""))
        } else {
            Cow::Borrowed(lower_all.as_str())
        };
        let custom_abbrevs: &[(String, String, f32)] = if ctx.scheme == ShuangpinScheme::Full
            && !is_single_syllable_input
            && (2..=6).contains(&abbrev_lookup_key.len())
            && abbrev_lookup_key.bytes().all(|b| b.is_ascii_lowercase())
            && !chime_phonetics::is_valid_syllable(&abbrev_lookup_key)
            && !chime_phonetics::can_segment_strict_orthography(&lower_all)
        {
            user_store.lookup_custom_abbrevs(abbrev_lookup_key.as_ref())
        } else {
            &[]
        };
        let top_non_comp_before_abbrev: Option<(String, f32)> = full_candidates
            .iter()
            .filter(|c| c.kind != MatchKind::Completion)
            .max_by(|a, b| a.score.total_cmp(&b.score))
            .map(|c| (c.text.clone(), c.score));
        let top_is_everyday_abbrev = top_non_comp_before_abbrev.as_ref().is_some_and(|(t, _)| {
            lexicon
                .lookup_cjk_static_log_prob(t)
                .is_some_and(|lp| lp >= -3.85)
        });
        for (src_reading, surf, _) in custom_abbrevs.iter().take(4) {
            let auth = user_store.candidate_authority(
                abbrev_lookup_key.as_ref(),
                surf,
                ctx.now_epoch_secs,
            );
            if auth.decayed_weight < 0.05 || auth.neg_rej_count > auth.neg_pref_count {
                continue;
            }
            let src_auth = user_store.candidate_authority(src_reading, surf, ctx.now_epoch_secs);
            if src_auth.neg_rej_count > src_auth.neg_pref_count {
                continue;
            }
            let safe_w = crate::finite_or_zero(auth.decayed_weight).max(0.0);
            let ln_w = (1.0 + safe_w).ln();
            let static_lp = lexicon.lookup_cjk_static_log_prob(surf);
            let is_rare_or_oov = static_lp.is_none_or(|lp| lp < -5.25);
            let mut abbrev_score = if is_rare_or_oov {
                let base = top_non_comp_before_abbrev
                    .as_ref()
                    .map_or(-3.90, |(_, s)| (s + 0.35).max(-3.90));
                base + (ln_w * 0.45).min(1.20)
            } else {
                static_lp.unwrap_or(-5.25) - 1.35 + (ln_w * 0.45).min(0.90)
            };
            if top_is_everyday_abbrev
                && let Some((_, top_s)) = top_non_comp_before_abbrev.as_ref()
                && abbrev_score >= *top_s
            {
                abbrev_score = *top_s - 0.15;
            }
            if let Some(existing) = full_candidates.iter_mut().find(|c| c.text == *surf) {
                if abbrev_score > existing.score {
                    existing.score = abbrev_score;
                }
            } else {
                full_candidates.push(Candidate {
                    text: surf.clone(),
                    score: abbrev_score,
                    kind: MatchKind::Abbreviation,
                    consumed_bytes: n,
                });
            }
        }

        // On single-syllable inputs (`gen`), populate high-utility 2-syllable everyday words
        // (`根据`, `根本`) into slots #4/#5 instead of cold Unihan single characters!
        if let Some(syl_id) = single_exact_syl {
            for phrase in lexicon.complete_2syl_from_single(syl_id, 3) {
                if !full_candidates.iter().any(|c| c.text == phrase.surface) {
                    let bg = if ctx.left_context.is_empty() {
                        0.0
                    } else {
                        let (_, prev_w) = extract_context_anchors(ctx.left_context);
                        lexicon.bigram_bonus(&prev_w, &phrase.surface) * 0.5
                    };
                    full_candidates.push(Candidate {
                        text: phrase.surface,
                        score: phrase.log_prob - 1.25 + bg,
                        kind: MatchKind::Completion,
                        consumed_bytes: n,
                    });
                }
            }
        }

        // Append curated English/tech prefix completions (`chatg` -> `ChatGPT`, `kubern` ->
        // `Kubernetes`), ignoring low-prior `/usr/share/dict/words` entries (`mingelen`) so valid
        // Mandarin words (`minge` -> `名额`) are never displaced!
        if lower_all.len() >= 4 {
            for comp in lexicon.complete_english_prefix(&lower_all, 4) {
                if (comp.is_tech_term || comp.log_prob > -4.5)
                    && !full_candidates.iter().any(|c| c.text == comp.surface)
                {
                    full_candidates.push(Candidate {
                        text: comp.surface,
                        score: comp.log_prob - 0.8,
                        kind: MatchKind::Completion,
                        consumed_bytes: n,
                    });
                }
            }
        }

        // Append classical poetry, tongue-twister, idiom & proverb prefix completions
        // (`tianshengwocai` -> `天生我材必有用`, `babaibiaobing` -> `八百标兵奔北坡`) ONLY when 4+
        // syllables are typed — kept strictly as `MatchKind::Completion` for Tab-only triggering
        // (never promoted into numbered candidate bar slots, and never matching 3-syllable everyday
        // phrases like `wozhengchang` into obscure opera lines).
        if let Some(exact_syls) =
            extract_greedy_syllables_with_fuzzy(&lower_all, ctx.scheme, &ctx.fuzzy)
            && exact_syls.len() >= 4
        {
            for (q_syls, fz_pen) in expand_fuzzy_prefix_queries(&exact_syls, &ctx.fuzzy) {
                for verse in lexicon.complete_pinyin_prefix(&q_syls, 6) {
                    if !full_candidates.iter().any(|c| c.text == verse.surface) {
                        #[allow(clippy::cast_precision_loss)]
                        let comp_score = verse.log_prob
                            + ((q_syls.len().saturating_sub(2)) as f32) * 0.75
                            - fz_pen;
                        full_candidates.push(Candidate {
                            text: verse.surface,
                            score: comp_score,
                            kind: MatchKind::Completion,
                            consumed_bytes: n,
                        });
                    }
                }
            }
        }

        // Context-guided next-verse continuation promotion
        // (`君不见黄河之水天上来，奔流到海不复回。` + `junbujian` -> `#1 君不见高堂明镜悲白发`) AND
        // anti-repeat penalty against repeating an already-typed 5+ character verse verbatim!
        if !ctx.left_context.is_empty() && !is_single_syllable_input {
            if let Some(next_raw) = lexicon.next_clause_completion(ctx.left_context) {
                let clean_next = next_raw.trim_start_matches(|c: char| {
                    matches!(
                        c,
                        '，' | '。' | '！' | '？' | '；' | '：' | ',' | '.' | '!' | '?' | ';'
                    )
                });
                if !clean_next.is_empty()
                    && matches_expected_clause_prefix(&lower_all, clean_next, ctx)
                {
                    if let Some(existing) =
                        full_candidates.iter_mut().find(|c| c.text == clean_next)
                    {
                        existing.score += 7.5;
                    } else {
                        full_candidates.push(Candidate {
                            text: clean_next.to_string(),
                            score: 4.5,
                            kind: MatchKind::Completion,
                            consumed_bytes: n,
                        });
                    }
                }
            }

            for cand in &mut full_candidates {
                if cand.text.chars().count() >= 5 && ctx.left_context.contains(&cand.text) {
                    cand.score -= 5.5;
                }
            }
        }

        full_candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
        full_candidates.truncate(36);

        // Soft 1-bit nasal-fuzzy noisy-channel fallback (`in<->ing`, `en<->eng`): when standard
        // Pinyin (fuzzy OFF) yields only low per-syllable exact likelihood (`< -3.05` nats/syl),
        // probe single-syllable nasal slips with a fixed channel penalty (`-1.85`) so normal exact
        // words pay zero latency and are never hijacked.
        if ctx.scheme == ShuangpinScheme::Full
            && !ctx.fuzzy.in_ing
            && !ctx.fuzzy.en_eng
            && !is_single_syllable_input
            && (5..=18).contains(&lower_all.len())
            && lower_all.bytes().all(|b| b.is_ascii_lowercase())
        {
            let best_exact_score = full_candidates
                .iter()
                .find(|c| c.kind == MatchKind::Exact)
                .map_or(f32::NEG_INFINITY, |c| c.score);
            if let Some(exact_syls) = extract_greedy_syllables(&lower_all, ShuangpinScheme::Full)
                && (2..=6).contains(&exact_syls.len())
            {
                #[allow(clippy::cast_precision_loss)]
                let per_syl_lp = best_exact_score / (exact_syls.len() as f32);
                if per_syl_lp < -3.05 {
                    let mut soft_fuzzy = ctx.fuzzy;
                    soft_fuzzy.in_ing = true;
                    soft_fuzzy.en_eng = true;
                    let soft_ctx = DecodeContext {
                        fuzzy: soft_fuzzy,
                        ..*ctx
                    };
                    let mut rescued: Vec<Candidate> = Vec::new();
                    for (alt_syls, fz_pen) in
                        expand_fuzzy_prefix_queries(&exact_syls, &soft_ctx.fuzzy)
                    {
                        if alt_syls == exact_syls {
                            continue;
                        }
                        for entry in lexicon.lookup_exact(&alt_syls) {
                            let s = entry.log_prob - 1.85 - fz_pen;
                            if !full_candidates.iter().any(|c| c.text == entry.surface)
                                && !rescued.iter().any(|c| c.text == entry.surface)
                            {
                                rescued.push(Candidate {
                                    text: entry.surface.clone(),
                                    score: s,
                                    kind: MatchKind::TypoCorrected,
                                    consumed_bytes: n,
                                });
                            }
                        }
                        if (3..=5).contains(&alt_syls.len()) {
                            for mid in 1..alt_syls.len() {
                                let left_hits = lexicon.lookup_exact(&alt_syls[..mid]);
                                let right_hits = lexicon.lookup_exact(&alt_syls[mid..]);
                                if let (Some(l), Some(r)) = (left_hits.first(), right_hits.first())
                                {
                                    let combined = format!("{}{}", l.surface, r.surface);
                                    let s = l.log_prob + r.log_prob - 2.35 - fz_pen;
                                    if !full_candidates.iter().any(|c| c.text == combined)
                                        && !rescued.iter().any(|c| c.text == combined)
                                    {
                                        rescued.push(Candidate {
                                            text: combined,
                                            score: s,
                                            kind: MatchKind::TypoCorrected,
                                            consumed_bytes: n,
                                        });
                                    }
                                }
                            }
                        }
                    }
                    if !rescued.is_empty() {
                        full_candidates.extend(rescued);
                        full_candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
                        full_candidates.truncate(36);
                    }
                }
            }
        }

        let has_final_reranker = self
            .reranker
            .as_ref()
            .is_some_and(|r| r.supports_final_rerank());
        let contextual_single_syl = is_single_syllable_input && has_left_ctx;
        if let Some(reranker) = &self.reranker
            && (has_final_reranker || contextual_single_syl)
        {
            let best_non_comp = full_candidates
                .iter()
                .find(|c| c.kind != MatchKind::Completion)
                .map_or(f32::NEG_INFINITY, |c| c.score);
            let score_margin = if contextual_single_syl { 8.5 } else { 6.8 };
            let batch_cap = if contextual_single_syl { 28 } else { 22 };
            let mut scored_indices: Vec<usize> = full_candidates
                .iter()
                .enumerate()
                .filter(|(_, c)| {
                    (contextual_single_syl || c.kind != MatchKind::Completion)
                        && c.score >= best_non_comp - score_margin
                })
                .map(|(i, _)| i)
                .take(batch_cap)
                .collect();
            if scored_indices.len() >= 2 {
                let env_before = scored_indices
                    .iter()
                    .map(|&i| full_candidates[i].score)
                    .fold(f32::NEG_INFINITY, f32::max);
                let batch: Vec<Candidate> = scored_indices
                    .iter()
                    .map(|&i| full_candidates[i].clone())
                    .collect();
                let bonuses = if contextual_single_syl {
                    reranker.score_contextual_open_batch(
                        ctx.left_context,
                        ctx.app_bundle_id,
                        &batch,
                    )
                } else {
                    reranker.score_batch(ctx.left_context, ctx.app_bundle_id, &batch)
                };
                let has_any_finite = bonuses.iter().any(|b| b.is_finite());
                if has_any_finite {
                    let min_bonus = bonuses
                        .iter()
                        .copied()
                        .filter(|b| b.is_finite())
                        .fold(0.0_f32, f32::min);
                    let mut scored_mask = vec![false; full_candidates.len()];
                    let mut env_after = f32::NEG_INFINITY;
                    for (&idx, &bonus) in scored_indices.iter().zip(bonuses.iter()) {
                        if bonus.is_finite() {
                            let next_score = full_candidates[idx].score + bonus;
                            if next_score.is_finite() {
                                full_candidates[idx].score = next_score;
                                env_after = env_after.max(full_candidates[idx].score);
                                scored_mask[idx] = true;
                            }
                        }
                    }
                    let unscored_shift = (min_bonus - 0.40).min(-0.40);
                    for (idx, cand) in full_candidates.iter_mut().enumerate() {
                        if !scored_mask[idx]
                            && (contextual_single_syl || cand.kind != MatchKind::Completion)
                        {
                            cand.score += unscored_shift;
                        }
                    }
                    // Envelope-preserving calibration: keep exact pairwise differences among all
                    // scored candidates while anchoring their maximum score to `env_before`.
                    let drift = env_after - env_before;
                    if env_after.is_finite() && env_before.is_finite() && drift.is_finite() {
                        for cand in &mut full_candidates {
                            if contextual_single_syl || cand.kind != MatchKind::Completion {
                                cand.score -= drift;
                            }
                        }
                    }
                }
                scored_indices.clear();
                full_candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
            }
        }

        if has_explicit_feminine_antecedent(ctx.left_context) {
            promote_or_synthesize_pronoun_twin(&mut full_candidates, n, '他', '她', 0.35);
        } else if (!has_left_ctx || !has_final_reranker)
            && !has_feminine_or_neuter_cue(ctx.left_context)
        {
            // Only apply unmarked pronoun symmetry when there is no context or no contextual
            // neural LM; when a neural LM has already scored `left_context`, let it resolve
            // `他`/`她`/`它` across all antecedents without heuristic overrides.
            apply_unmarked_pronoun_symmetry(&mut full_candidates, n);
        }

        // Slot-1 Exactness Invariant: `MatchKind::Completion` represents untyped future syllables
        // for `Tab` auto-completion, never usurping Slot #1 (`Space` key) when a full-span match
        // for the actually typed syllables exists (unless explicitly promoted by left-context
        // couplet continuation `score > 2.0`)!
        if let Some((top_full, top_kind)) = full_candidates
            .iter()
            .find(|c| c.kind != MatchKind::Completion)
            .map(|c| (c.score, c.kind))
        {
            let mut clamped_comp = false;
            for cand in &mut full_candidates {
                let full_is_plausible =
                    top_kind == MatchKind::Exact || top_full > cand.score - 2.20;
                if full_is_plausible
                    && cand.kind == MatchKind::Completion
                    && cand.score < 2.0
                    && cand.score >= top_full
                {
                    cand.score = top_full - 0.05;
                    clamped_comp = true;
                }
            }
            if clamped_comp {
                full_candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
            }
        }

        // Apply lightweight L2-anchored personal keyboard reranker delta (`clade:RFC-121` §3.2
        // Step 1, `< 50 KB`, bounded in `[-1.5, +1.5]` so global decoding stays rock-solid).
        let personal_rr = user_store.personal_reranker();
        if !personal_rr.is_empty() {
            let mut rr_changed = false;
            for cand in &mut full_candidates {
                if cand.kind == MatchKind::Completion || cand.kind == MatchKind::Emoji {
                    continue;
                }
                let has_habit = user_store.score_boost(
                    &lower_all,
                    &cand.text,
                    ctx.app_bundle_id,
                    ctx.now_epoch_secs,
                ) > 0.05;
                let has_app = !ctx.app_bundle_id.is_empty()
                    && user_store.score_boost(&lower_all, &cand.text, ctx.app_bundle_id, 0)
                        > user_store.score_boost(&lower_all, &cand.text, "", 0) + 0.01;
                let feats = chime_lexicon::compute_surface_features(
                    &cand.text,
                    cand.kind == MatchKind::Exact,
                    cand.kind == MatchKind::Fuzzy,
                    cand.kind == MatchKind::Abbreviation,
                    cand.kind == MatchKind::TypoCorrected,
                    cand.kind == MatchKind::CodeSwitch,
                    has_habit,
                    has_app,
                );
                let delta = personal_rr.score_candidate_delta(
                    &lower_all,
                    ctx.app_bundle_id,
                    &cand.text,
                    feats,
                );
                if delta.abs() > 1e-4 {
                    cand.score += delta;
                    rr_changed = true;
                }
            }
            if rr_changed {
                full_candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
            }
        }

        // Never promote `MatchKind::Completion` into the numbered candidate bar: untyped
        // continuations/completions are strictly Tab-only (`ChimeEngine` separates them out of
        // `all_candidates` into `tab_completion`) so Space / 1..9 only commit what the user typed.

        // Cap leading full-span candidates by query length so long sentences never fill the entire
        // Top-5 Quality Law: keep #1 and only genuinely plausible full-span runner-ups on Page 1
        // (lexically grounded homophones within a tight probability margin, or protected custom
        // phrases), then immediately offer clean multi-char prefix words and high-frequency
        // leading single characters instead of filling Page 1 with cartesian-product stitches
        // (`我急拥`, `输入发`, `中果`)!
        let mut overflow_full: Vec<Candidate> = Vec::new();
        let top_full_chars = full_candidates
            .first()
            .map_or(0, |c| c.text.chars().count());
        let allow_traditional = ctx
            .left_context
            .chars()
            .rev()
            .take(24)
            .any(chime_phonetics::is_obvious_traditional_char);
        if !is_single_syllable_input && !full_candidates.is_empty() {
            let lead_is_simplified = !full_candidates[0]
                .text
                .chars()
                .any(chime_phonetics::is_obvious_traditional_char);
            if !allow_traditional && lead_is_simplified && full_candidates.len() > 1 {
                let first = full_candidates.remove(0);
                full_candidates.retain(|c| {
                    c.kind == MatchKind::Completion
                        || custom_phrases.iter().any(|(s, _)| s == &c.text)
                        || custom_abbrevs.iter().any(|(_, s, _)| s == &c.text)
                        || !c
                            .text
                            .chars()
                            .any(chime_phonetics::is_obvious_traditional_char)
                });
                full_candidates.insert(0, first);
            }

            let has_user_coined = !custom_phrases.is_empty() || !custom_abbrevs.is_empty();
            let top_score = full_candidates[0].score;
            let max_front = if is_oov_fragmented && !has_user_coined {
                1
            } else if top_full_chars >= 5 {
                2
            } else if top_full_chars >= 3 {
                3
            } else {
                4
            };
            let overflow_cap = if has_final_reranker { 6 } else { 16 };
            let mut front_full: Vec<Candidate> = Vec::with_capacity(max_front);
            let mut iter = full_candidates.into_iter();
            if let Some(first) = iter.next() {
                front_full.push(first);
            }
            for cand in iter {
                let delta = top_score - cand.score;
                let is_custom = custom_phrases.iter().any(|(s, _)| s == &cand.text)
                    || custom_abbrevs.iter().any(|(_, s, _)| s == &cand.text);
                let is_pure_cjk = cand
                    .text
                    .chars()
                    .all(|ch| ('\u{4E00}'..='\u{9FA5}').contains(&ch));
                let is_grounded =
                    !is_pure_cjk || chime_lexicon::is_lexically_grounded_cjk(lexicon, &cand.text);
                let qualifies_front = front_full.len() < max_front
                    && (cand.kind == MatchKind::Completion
                        || is_custom
                        || (matches!(cand.kind, MatchKind::Exact | MatchKind::Fuzzy)
                            && if is_grounded {
                                let max_delta = match top_full_chars {
                                    0..=2 => 3.0,
                                    3 => 2.2,
                                    4 => 2.5,
                                    _ => 2.0,
                                };
                                delta <= max_delta
                            } else {
                                cand.kind == MatchKind::Exact
                                    && top_full_chars <= 3
                                    && delta <= 1.2
                                    && front_full.len() < 2
                            }));
                if qualifies_front {
                    front_full.push(cand);
                } else if overflow_full.len() < overflow_cap
                    && (is_custom
                        || cand.kind == MatchKind::Completion
                        || !has_final_reranker
                        || delta <= if is_grounded { 7.5 } else { 5.5 })
                {
                    overflow_full.push(cand);
                }
            }
            full_candidates = front_full;
        }

        // 1) Append clean multi-character partial prefix word candidates (`consumed_bytes < n`,
        //    `chars >= 2`) for step-by-step phrase composition, aligned on canonical syllable
        //    boundaries when the input is canonical Pinyin so `zhongguo` never splits mid-syllable
        //    into `中古` (`zhonggu` + `o`) and `wojiyong`/`shurufa` never inject typo prefixes
        //    (`莴苣`, `舒服`, `注入`)!
        let canonical_prefix_ends: SmallVec<[usize; 8]> =
            if full_is_canonical_pinyin && !lower_all.contains('\'') {
                let seg = chime_phonetics::format_segmented_preedit(&lower_all, ctx.scheme);
                let mut ends = SmallVec::new();
                let mut acc = 0usize;
                for part in seg.split('\'').filter(|s| !s.is_empty()) {
                    acc += part.len();
                    if acc < n {
                        ends.push(acc);
                    }
                }
                ends
            } else {
                SmallVec::new()
            };
        let mut multi_prefix_edges: Vec<&LatticeEdge> = leading_edges
            .iter()
            .filter(|e| {
                e.end < n
                    && !e.is_english
                    && e.surface.chars().count() >= 2
                    && (!full_is_canonical_pinyin
                        || matches!(e.kind, MatchKind::Exact | MatchKind::Fuzzy))
                    && if canonical_prefix_ends.is_empty() {
                        !full_is_canonical_pinyin
                            || chime_phonetics::can_segment_exact(&lower_all[e.end..])
                    } else {
                        canonical_prefix_ends.contains(&e.end)
                    }
                    && (!full_is_canonical_pinyin || e.score >= -4.80)
                    && (!is_oov_fragmented || e.score >= -5.35)
            })
            .collect();
        multi_prefix_edges
            .sort_by(|a, b| b.end.cmp(&a.end).then_with(|| b.score.total_cmp(&a.score)));

        let prefix_cap = if top_full_chars <= 3 { 2 } else { 3 };
        let mut added_fuzzy_prefix = false;
        let mut kept_prefixes = 0usize;
        for pe in multi_prefix_edges {
            if kept_prefixes >= prefix_cap {
                // If an explicitly enabled fuzzy prefix (`审计` inside `shengjijieguoruhe`)
                // scored just behind the top-3 exact prefixes (`升级/省级/生计`), reserve 1 extra
                // slot so the fuzzy prefix word remains reachable without crowding Page 1.
                if added_fuzzy_prefix || pe.kind != MatchKind::Fuzzy {
                    continue;
                }
                if !full_candidates.iter().any(|c| c.text == pe.surface) {
                    full_candidates.push(Candidate {
                        text: pe.surface.clone(),
                        score: pe.score - 6.0,
                        kind: pe.kind,
                        consumed_bytes: pe.end,
                    });
                }
                break;
            }
            if !full_candidates.iter().any(|c| c.text == pe.surface) {
                if pe.kind == MatchKind::Fuzzy {
                    added_fuzzy_prefix = true;
                }
                full_candidates.push(Candidate {
                    text: pe.surface.clone(),
                    score: pe.score - 6.0,
                    kind: pe.kind,
                    consumed_bytes: pe.end,
                });
                kept_prefixes += 1;
            }
        }

        // 2) Always append rich single-character candidates (`chars == 1`, up to 35 chars) for the
        // leading syllable (also verifying a valid Pinyin remainder so `gu` + `igou` is excluded!).
        let mut single_char_cands: Vec<Candidate> = leading_edges
            .iter()
            .filter(|e| {
                !e.is_english
                    && e.surface.chars().count() == 1
                    && (!full_is_canonical_pinyin
                        || e.end == n
                        || chime_phonetics::can_segment_exact(&lower_all[e.end..]))
            })
            .map(|e| {
                let cb = cross_boundary_map.get(&e.surface).copied().unwrap_or(0.0);
                Candidate {
                    text: e.surface.clone(),
                    score: e.score + cb - 9.0,
                    kind: e.kind,
                    consumed_bytes: e.end,
                }
            })
            .collect();
        // Sort by calibrated score (fuzzy single chars already carry a `-1.65` nat penalty and
        // high-frequency floor in `lattice.rs`, so common exact chars like `生/省/声/胜/盛/升`
        // lead cleanly while common fuzzy chars like `什/身/深/神/审` surface on Page 1 of the
        // 5x5 grid instead of being buried behind 40+ obscure exact characters).
        single_char_cands.sort_by(|a, b| {
            b.score.total_cmp(&a.score).then_with(|| {
                let a_exact = u8::from(a.kind == MatchKind::Exact);
                let b_exact = u8::from(b.kind == MatchKind::Exact);
                b_exact.cmp(&a_exact)
            })
        });

        // Contextually rerank the top 28 leading single-character candidates in open-prefix mode
        // whenever stepping through an OOV phrase OR typing a single syllable with left context
        // (`很` + `ji` -> `急`, `的` + `jian` -> `减`/`简`), so everyday target characters surface
        // immediately on Page 1 instead of requiring multi-page linear paging!
        if is_oov_fragmented
            && has_left_ctx
            && single_char_cands.len() >= 2
            && let Some(reranker) = &self.reranker
        {
            let top_k = single_char_cands.len().min(28);
            let bonuses = reranker.score_contextual_open_batch(
                ctx.left_context,
                ctx.app_bundle_id,
                &single_char_cands[..top_k],
            );
            for (cand, bonus) in single_char_cands[..top_k].iter_mut().zip(bonuses) {
                if bonus.is_finite() {
                    let bound_pen = if cand.consumed_bytes < n
                        && cand.consumed_bytes <= lower_all.len()
                        && lower_all.is_char_boundary(cand.consumed_bytes)
                        && cand.text.chars().next().is_some_and(|ch| {
                            chime_phonetics::is_bound_archaic_polyphone_reading(
                                ch,
                                &lower_all[..cand.consumed_bytes],
                            )
                        }) {
                        -6.5
                    } else {
                        0.0
                    };
                    let next_score = cand.score + bonus + bound_pen;
                    if next_score.is_finite() {
                        cand.score = next_score;
                    }
                }
            }
            single_char_cands[..top_k].sort_by(|a, b| {
                let a_exact = u8::from(a.kind == MatchKind::Exact);
                let b_exact = u8::from(b.kind == MatchKind::Exact);
                b_exact
                    .cmp(&a_exact)
                    .then_with(|| b.score.total_cmp(&a.score))
            });
        }

        // On multi-syllable queries, place the top 6 everyday single chars of syllable #1 first,
        // then interleave `overflow_full` (remaining full-span alternatives #2..#8) BEFORE the
        // 40-180 rare Unihan single-character tail so desired full-span words always appear on
        // Page 1-2 instead of Page 8+ while keeping every rare character reachable!
        let front_single_char_cap: usize = 6;
        let mut deferred_single_chars: Vec<Candidate> = Vec::new();
        let mut front_singles_added = 0usize;
        for sc in single_char_cands {
            if !is_single_syllable_input && front_singles_added >= front_single_char_cap {
                deferred_single_chars.push(sc);
                continue;
            }
            if !is_single_syllable_input && full_candidates.len() >= 180 {
                break;
            }
            if !full_candidates.iter().any(|c| c.text == sc.text) {
                full_candidates.push(sc);
                front_singles_added += 1;
            }
        }

        for extra in overflow_full {
            if !full_candidates.iter().any(|c| c.text == extra.text) {
                full_candidates.push(extra);
            }
        }

        for sc in deferred_single_chars {
            if full_candidates.len() >= 180 {
                break;
            }
            if !full_candidates.iter().any(|c| c.text == sc.text) {
                full_candidates.push(sc);
            }
        }

        // Complete single-character homophone tail: high-density Mandarin syllables (`yi`, `ji`,
        // `shi`, `yan`, `yu`, `xian`, ...) contain 40-150 legitimate everyday & given-name
        // characters (`妍`, `嫣`, `琰`, `闫`, `砚`, `檐`, `熠`, `懿`, ...). Append EVERY
        // remaining exact single character from the mmap lexicon strictly below the top scored
        // frontier so no character in `core.imedict` is ever cut off when paging or expanding the
        // 5x5 grid!
        let mut full_tail_syls: SmallVec<[(SyllableId, usize); 2]> = SmallVec::new();
        if let Some(sid) = single_exact_syl {
            full_tail_syls.push((sid, n));
        } else if !shuangpin_single_syls.is_empty() {
            for sid in &shuangpin_single_syls {
                full_tail_syls.push((*sid, n));
            }
        } else if let Some(lead) = leading_edges.iter().find(|e| {
            !e.is_english
                && e.surface.chars().count() == 1
                && e.kind == MatchKind::Exact
                && e.end <= lower_all.len()
                && (!full_is_canonical_pinyin
                    || e.end == n
                    || chime_phonetics::can_segment_exact(&lower_all[e.end..]))
        }) {
            if ctx.scheme == ShuangpinScheme::Full {
                if let Some(sid) = ctx.fuzzy.lookup_exact(&lower_all[..lead.end]) {
                    full_tail_syls.push((sid, lead.end));
                }
            } else if lead.end == 2 {
                let b = lower_all.as_bytes();
                for (sid, _, _) in
                    expand_shuangpin_pair_with_fuzzy(ctx.scheme, b[0], b[1], &ctx.fuzzy)
                {
                    full_tail_syls.push((sid, 2));
                }
            }
        }
        if !full_tail_syls.is_empty() {
            let mut seen: std::collections::HashSet<String> =
                full_candidates.iter().map(|c| c.text.clone()).collect();
            let tail_cap = if is_single_syllable_input {
                usize::MAX
            } else {
                180
            };
            for &(sid, consumed) in &full_tail_syls {
                // Tier 2: EVERY single character present in `core.imedict` / mounted `.imepack`
                // layers in strict descending corpus frequency order (zero truncation on single
                // syllables!).
                let lex_limit = if is_single_syllable_input {
                    usize::MAX
                } else {
                    256
                };
                for entry in lexicon.lookup_exact_with_limit(&[sid], lex_limit) {
                    if full_candidates.len() >= tail_cap {
                        break;
                    }
                    if entry.surface.chars().count() != 1 {
                        continue;
                    }
                    if seen.insert(entry.surface.clone()) {
                        let cb = cross_boundary_map
                            .get(&entry.surface)
                            .copied()
                            .unwrap_or(0.0);
                        full_candidates.push(Candidate {
                            text: entry.surface,
                            score: entry.log_prob + cb - 10.0,
                            kind: MatchKind::Exact,
                            consumed_bytes: consumed,
                        });
                    }
                }
            }
            // Tier 3 (single-syllable exhaustive fallback): append any remaining Unicode CJK
            // Unified Ideographs (`U+4E00..=U+9FFF`, e.g. `玙`, `晟`, `晗`, `煊`, `犇`, `骉`)
            // strictly AFTER all corpus-ranked lexicon characters so common characters always
            // lead while every single Chinese character can be paged through in order.
            if is_single_syllable_input {
                let mut rank_step = 0.0_f32;
                for &(sid, consumed) in &full_tail_syls {
                    for &ch in chime_phonetics::unicode_chars_for_syllable(sid) {
                        let text = ch.to_string();
                        if seen.insert(text.clone()) {
                            rank_step += 0.001;
                            full_candidates.push(Candidate {
                                text,
                                score: -24.0 - rank_step,
                                kind: MatchKind::Exact,
                                consumed_bytes: consumed,
                            });
                        }
                    }
                }
            }
        }

        // Keep raw input fallback only when non-Pinyin/English or when no non-completion
        // candidates exist; pure lowercase canonical Pinyin (`shengji`, `nihao`) is committed via
        // Return directly and must not occupy candidate slots.
        let has_non_completion = full_candidates
            .iter()
            .any(|c| c.kind != MatchKind::Completion);
        if (!has_non_completion || !is_raw_pinyin)
            && !full_candidates.iter().any(|c| c.text == raw_input)
        {
            #[allow(clippy::cast_precision_loss)]
            let fallback_score = -15.0 - 2.5 * (n as f32);
            full_candidates.push(Candidate {
                text: raw_input.to_string(),
                score: fallback_score,
                kind: MatchKind::CodeSwitch,
                consumed_bytes: n,
            });
        }

        full_candidates
    }
}

/// Returns `true` when `surface` (multi-char CJK) aligns syllable-for-syllable with `lower_raw`
/// and contains a bound/archaic single-char polyphone reading (e.g. `wojiyong -> 我给用` where
/// `给/ji` is not part of a valid static lexicon compound such as `给予`, `供给`, or `自给自足`).
fn has_unlexiconed_bound_polyphone_reading<L: chime_lexicon::StaticLexiconLookup + ?Sized>(
    lexicon: &L,
    lower_raw: &str,
    scheme: ShuangpinScheme,
    surface: &str,
) -> bool {
    if scheme != ShuangpinScheme::Full {
        return false;
    }
    let chars: Vec<char> = surface.chars().collect();
    if chars.len() < 2 || !chars.iter().all(|c| ('\u{4E00}'..='\u{9FA5}').contains(c)) {
        return false;
    }
    let seg = chime_phonetics::format_segmented_preedit(lower_raw, scheme);
    let syls: Vec<&str> = seg.split('\'').filter(|s| !s.is_empty()).collect();
    if syls.len() != chars.len() {
        return false;
    }
    let Some(syl_ids): Option<Vec<SyllableId>> = syls
        .iter()
        .map(|s| chime_phonetics::lookup_syllable(s))
        .collect()
    else {
        return false;
    };
    if lexicon
        .lookup_exact_static_surface_log_prob(&syl_ids, surface)
        .is_some()
    {
        return false;
    }
    for (idx, (&ch, &syl)) in chars.iter().zip(syls.iter()).enumerate() {
        if !chime_phonetics::is_bound_archaic_polyphone_reading(ch, syl) {
            continue;
        }
        let left_compound = idx > 0 && {
            let pair: String = [chars[idx - 1], ch].into_iter().collect();
            lexicon
                .lookup_exact_static_surface_log_prob(&syl_ids[idx - 1..=idx], &pair)
                .is_some()
        };
        let right_compound = idx + 1 < chars.len() && {
            let pair: String = [ch, chars[idx + 1]].into_iter().collect();
            lexicon
                .lookup_exact_static_surface_log_prob(&syl_ids[idx..=idx + 1], &pair)
                .is_some()
        };
        if !left_compound && !right_compound {
            return true;
        }
    }
    false
}
