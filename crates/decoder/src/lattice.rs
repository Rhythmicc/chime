//! Lattice edge construction (Mandarin Pinyin/Shuangpin, mixed jianpin, fuzzy/typo spans,
//! English code-switching/typo recovery) and diversity-preserving beam pruning.

use std::collections::HashMap;

use chime_lexicon::{HabitMemoryPort, Lexicon, WordEntry};
use chime_phonetics::{
    CodeSwitchSignal, ShuangpinScheme, SyllableId, classify_code_switch, expand_shuangpin_initial,
    expand_shuangpin_pair, expand_shuangpin_pair_with_fuzzy, generate_touch_typo_variants,
    generate_typo_variants, lookup_syllable, shuangpin_initial_mask_with_fuzzy,
};
use smallvec::SmallVec;

use crate::{
    BeamNode, DecodeContext, LatticeDecoder, LatticeEdge, MatchKind,
    linguistics::{
        compute_canonical_boundary_masks, format_corrected_english_surface, merge_match_kind,
        starts_with_tech_acronym_plus_pinyin,
    },
};

impl LatticeDecoder {
    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    pub(crate) fn build_edges_from<H: HabitMemoryPort + ?Sized>(
        &self,
        raw_input: &str,
        lower: &str,
        full_is_canonical: bool,
        start_from: usize,
        lexicon: &Lexicon,
        user_store: &H,
        ctx: &DecodeContext<'_>,
        is_dev_app: bool,
        edges: &mut [Vec<LatticeEdge>],
    ) {
        let _ = self;
        let n = raw_input.len();
        let syl_edges = Self::build_syllable_spans(lower, ctx, full_is_canonical, start_from);

        // A lone initial has no syllable of its own, so how often a surface was typed in this app
        // under *any* reading says nothing about what this key means. Count only the key's own
        // habits; otherwise per-app popularity saturates the habit boost for every common character
        // and leaves plain word frequency to decide, drowning out explicit picks.
        let lone_initial = ctx.single_initial && ctx.is_lone_initial(lower);
        let habit_app_id = if lone_initial { "" } else { ctx.app_bundle_id };
        Self::populate_mandarin_edges(
            lower,
            &syl_edges,
            full_is_canonical,
            start_from,
            lexicon,
            user_store,
            habit_app_id,
            ctx.now_epoch_secs,
            is_dev_app,
            lone_initial,
            edges,
        );

        // Super-abbreviation initial skeletons (`zgr` -> `中国人`, `wsm` -> `为什么`, `bzd` ->
        // `不知道`): only trigger on whole-input abbreviation queries (or explicit `'`-delimited
        // spans), NEVER mid-syllable inside a valid full-Pinyin sentence where nasal codas (`ng` +
        // `d/z/s/c/l/h`) would otherwise hallucinate `戈达尔(gde)` / `工作(gz)` / `能够(ng)`!
        if ctx.scheme == ShuangpinScheme::Full {
            let full_is_canon_4 = n >= 4 && full_is_canonical;
            for start in start_from..n {
                let left_delimited = start == 0 || lower.as_bytes()[start - 1] == b'\'';
                if full_is_canon_4 && start > 0 {
                    break;
                }
                for len in 2..=6.min(n - start) {
                    let end = start + len;
                    let right_delimited = end == n || lower.as_bytes()[end] == b'\'';
                    if full_is_canon_4 && (!left_delimited || !right_delimited) {
                        continue;
                    }
                    let sub = &lower[start..end];
                    if !sub.bytes().all(|b| b.is_ascii_lowercase())
                        || chime_phonetics::is_valid_syllable(sub)
                    {
                        continue;
                    }
                    for entry in lexicon.lookup_skeleton(sub).into_iter().take(3) {
                        edges[start].push(LatticeEdge {
                            end,
                            surface: entry.surface,
                            score: entry.log_prob - 1.35,
                            kind: MatchKind::Abbreviation,
                            is_english: false,
                        });
                    }
                }
            }
            // Mixed Jianpin + Quanpin 2-syllable phrase matching (`kyi` -> `可以`, `bshi` ->
            // `不是`, `zme` -> `怎么`, `rguo` -> `如果`, `zhdao` -> `知道`, `xianz` -> `现在`,
            // `nikyi` -> `你可以`, `zhegekyi` -> `这个可以`): only runs when `!full_is_canonical`
            // (0 us overhead and 0% regression on canonical full-Pinyin sentences!).
            if !full_is_canonical {
                Self::populate_mixed_jianpin_edges(lower, start_from, lexicon, edges);
            }
        }

        // Modeless English / Code-Switch track (`macos` -> `macOS`, `github` -> `GitHub`, `pr` ->
        // `PR`), bounded to <= 18 bytes and pruned to valid Pinyin boundaries on canonical
        // lowercase sentences to eliminate O(N^2) substring lookups and typo scans!
        let is_pure_lower = raw_input
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b == b'\'');
        let (can_reach_left, can_reach_right) = if full_is_canonical && is_pure_lower {
            compute_canonical_boundary_masks(lower)
        } else {
            (Vec::new(), Vec::new())
        };
        let use_boundary_mask = !can_reach_left.is_empty();

        for start in start_from..n {
            if use_boundary_mask && !can_reach_left[start] {
                continue;
            }
            let end_cap = n.min(start + 18);
            for end in (start + 2)..=end_cap {
                if use_boundary_mask && !can_reach_right[end] {
                    continue;
                }
                let raw_sub = &raw_input[start..end];
                let lower_sub = &lower[start..end];
                if ctx.scheme != ShuangpinScheme::Full && raw_sub == lower_sub && (end - start) <= 4
                {
                    continue;
                }
                if let Some(eng) = lexicon.lookup_english(lower_sub) {
                    let is_generic_lower =
                        !eng.is_tech_term && eng.surface == lower_sub && raw_sub == lower_sub;
                    let is_upper_acronym_on_pinyin_syl = raw_sub == lower_sub
                        && eng.surface.bytes().all(|b| b.is_ascii_uppercase())
                        && chime_phonetics::is_valid_syllable(lower_sub);
                    // Suppress all-uppercase English acronyms (`GUI`, `AI`) from hijacking a
                    // canonical lowercase Mandarin syllable inside a pure-Pinyin sentence
                    // (`yuguigou`, `yugui`, `baogui`) when the user typed no uppercase letters!
                    if is_upper_acronym_on_pinyin_syl
                        && !(start == 0 && end == n)
                        && full_is_canonical
                    {
                        continue;
                    }
                    // Suppress generic lowercase English words (`and`, `any`, `chile`, `wang`,
                    // `song`) from tearing apart Shuangpin pairs or internal Mandarin syllables
                    // (`jiandan` -> `ji + and + an`) when the user typed no uppercase cue and the
                    // word is neither a tech term nor proper-cased!
                    if is_generic_lower {
                        if ctx.scheme != ShuangpinScheme::Full {
                            // Suppress internal generic English fragments from tearing apart
                            // Shuangpin pairs, while allowing whole-input English words (`>= 5`
                            // chars, e.g. `action`, `chrome`, `milestone`, `insights`, #40) to
                            // stay intact instead of splitting into `act ion` / `Ch rome`.
                            if !(start == 0 && end == n && (end - start) >= 5) {
                                continue;
                            }
                        } else if !(start == 0 && end == n)
                            && (full_is_canonical
                                || (end - start) < 5
                                || chime_phonetics::can_segment_exact(lower_sub))
                        {
                            continue;
                        }
                    }
                    // On standalone canonical Pinyin inputs (`women` -> `我们`, `gui` -> `贵/归`),
                    // keep lowercase English homographs and acronyms below primary Mandarin words.
                    let base_eng_lp = if is_upper_acronym_on_pinyin_syl && start == 0 && end == n {
                        eng.log_prob.min(-5.15)
                    } else if start == 0
                        && end == n
                        && !eng.is_tech_term
                        && eng.surface == lower_sub
                        && raw_sub == lower_sub
                        && chime_phonetics::can_segment_exact(lower_sub)
                    {
                        eng.log_prob.min(-5.80)
                    } else {
                        eng.log_prob
                    };
                    let dev_bonus =
                        if is_dev_app && eng.is_tech_term && !is_upper_acronym_on_pinyin_syl {
                            0.95
                        } else {
                            0.0
                        };
                    let phonotactic_bonus = if chime_phonetics::can_segment_exact(lower_sub) {
                        0.0
                    } else if classify_code_switch(raw_sub) == CodeSwitchSignal::PhonotacticEnglish
                    {
                        1.2
                    } else if start == 0
                        && end == n
                        && (3..=8).contains(&lower_sub.len())
                        && (eng.is_tech_term || eng.log_prob > -5.8)
                    {
                        // Common standalone non-Pinyin English words (`not`, `for`, `mac`, `git`,
                        // `log`, `run`, `fix`, `app`) must beat nonsensical 3-char Jianpin
                        // concatenations like `not -> 嗯呕吐`!
                        2.4
                    } else {
                        0.0
                    };
                    edges[start].push(LatticeEdge {
                        end,
                        surface: eng.surface,
                        score: base_eng_lp + dev_bonus + phonotactic_bonus,
                        kind: MatchKind::CodeSwitch,
                        is_english: true,
                    });
                } else if ctx.scheme == ShuangpinScheme::Full {
                    if !(full_is_canonical && is_pure_lower && !(start == 0 && end == n)) {
                        Self::populate_english_typo_edges(
                            raw_sub,
                            lower_sub,
                            start,
                            end,
                            n,
                            lexicon,
                            ctx.english_auto_correct,
                            is_dev_app,
                            &mut edges[start],
                        );
                    }
                    if start == 0
                        && end == n
                        && classify_code_switch(raw_sub) != CodeSwitchSignal::AmbiguousAscii
                    {
                        // First-principles OOV intact-word guard: when a standalone 4..=16 char
                        // ASCII token (`plasma`, `qwen`, `synapse`) is phonotactically English and
                        // begins with NEITHER a valid 2-char Pinyin syllable (`kan`, `yong`) NOR a
                        // known >= 3-char English word (`fix` in `fixdiao`), keep it intact instead
                        // of shattering it into nonsense 2-letter fragments + trailing Hanzi
                        // (`pl as 码`).
                        let has_pinyin_prefix = (2..=6.min(lower_sub.len()))
                            .any(|k| chime_phonetics::lookup_syllable(&lower_sub[..k]).is_some());
                        let has_en_word_prefix = (3..lower_sub.len())
                            .any(|k| lexicon.lookup_english(&lower_sub[..k]).is_some());
                        let is_intact_oov_en = !full_is_canonical
                            && (4..=16).contains(&raw_sub.len())
                            && classify_code_switch(raw_sub)
                                == CodeSwitchSignal::PhonotacticEnglish
                            && !has_pinyin_prefix
                            && !has_en_word_prefix;
                        #[allow(clippy::cast_precision_loss)]
                        let per_char_cost = if is_intact_oov_en {
                            -5.20 - 0.55 * (raw_sub.len() as f32)
                        } else if raw_sub == lower_sub {
                            -3.20 - 1.95 * (raw_sub.len() as f32)
                        } else {
                            -1.95 * (raw_sub.len() as f32)
                        };
                        edges[start].push(LatticeEdge {
                            end,
                            surface: raw_sub.to_string(),
                            score: per_char_cost,
                            kind: MatchKind::CodeSwitch,
                            is_english: true,
                        });
                    }
                } else if start == 0
                    && end == n
                    && classify_code_switch(raw_sub) != CodeSwitchSignal::AmbiguousAscii
                {
                    #[allow(clippy::cast_precision_loss)]
                    let per_char_cost = if raw_sub == lower_sub {
                        -3.20 - 1.95 * (raw_sub.len() as f32)
                    } else {
                        -1.95 * (raw_sub.len() as f32)
                    };
                    edges[start].push(LatticeEdge {
                        end,
                        surface: raw_sub.to_string(),
                        score: per_char_cost,
                        kind: MatchKind::CodeSwitch,
                        is_english: true,
                    });
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn populate_english_typo_edges(
        raw_sub: &str,
        lower_sub: &str,
        start: usize,
        end: usize,
        total_len: usize,
        lexicon: &Lexicon,
        english_auto_correct: bool,
        is_dev_app: bool,
        out_edges: &mut Vec<LatticeEdge>,
    ) {
        let span_len = end - start;
        if !english_auto_correct
            || !(4..=18).contains(&span_len)
            || !lower_sub.bytes().all(|b| b.is_ascii_lowercase())
            || chime_phonetics::can_segment_exact(lower_sub)
            || lexicon.is_known_valid_english(lower_sub)
        {
            return;
        }

        let is_full_query = start == 0 && end == total_len;
        if is_full_query {
            // Do not hijack clean prefixes of longer English words (`pytho` -> `Python ⇥`).
            if lexicon
                .complete_english_prefix(lower_sub, 1)
                .into_iter()
                .any(|c| c.is_tech_term || c.log_prob > -4.5)
            {
                return;
            }
            for (corr, ranked_score, _) in lexicon.correct_english_word(lower_sub, 2) {
                let corr_lower = corr.surface.to_ascii_lowercase();
                if !corr.is_tech_term
                    && corr.surface == corr_lower
                    && chime_phonetics::can_segment_exact(&corr_lower)
                {
                    continue;
                }
                let dev_bonus = if is_dev_app && corr.is_tech_term {
                    0.85
                } else {
                    0.0
                };
                out_edges.push(LatticeEdge {
                    end,
                    surface: format_corrected_english_surface(raw_sub, &corr.surface),
                    score: ranked_score - 0.25 + dev_bonus,
                    kind: MatchKind::TypoCorrected,
                    is_english: true,
                });
            }
        } else if (5..=14).contains(&span_len)
            && (total_len <= 24 || start == 0 || end == total_len)
            && classify_code_switch(raw_sub) == CodeSwitchSignal::PhonotacticEnglish
        {
            for (corr, ranked_score, _) in lexicon.correct_english_word(lower_sub, 1) {
                if corr.log_prob < -4.25 {
                    continue;
                }
                let corr_lower = corr.surface.to_ascii_lowercase();
                if !corr.is_tech_term
                    && corr.surface == corr_lower
                    && chime_phonetics::can_segment_exact(&corr_lower)
                {
                    continue;
                }
                let dev_bonus = if is_dev_app && corr.is_tech_term {
                    0.85
                } else {
                    0.0
                };
                out_edges.push(LatticeEdge {
                    end,
                    surface: format_corrected_english_surface(raw_sub, &corr.surface),
                    score: ranked_score + 0.95 + dev_bonus,
                    kind: MatchKind::TypoCorrected,
                    is_english: true,
                });
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn build_syllable_spans(
        lower: &str,
        ctx: &DecodeContext<'_>,
        full_is_canonical: bool,
        start_from: usize,
    ) -> Vec<Vec<(usize, SyllableId, f32, MatchKind)>> {
        let n = lower.len();
        let bytes = lower.as_bytes();
        let full_already_exact = n >= 10 && full_is_canonical;
        let mut spans: Vec<Vec<(usize, SyllableId, f32, MatchKind)>> = vec![Vec::new(); n];

        let has_touch_hints =
            ctx.touch_hints.len() == n && ctx.touch_hints.iter().any(|h| !h.neighbors.is_empty());

        let initial_mask = (ctx.scheme != ShuangpinScheme::Full)
            .then(|| shuangpin_initial_mask_with_fuzzy(ctx.scheme, bytes, &ctx.fuzzy));
        for i in start_from..n {
            if bytes[i] == b'\'' {
                continue;
            }
            if let Some(mask) = &initial_mask {
                if i + 2 <= n {
                    for (id, pen, is_fuzzy) in expand_shuangpin_pair_with_fuzzy(
                        ctx.scheme,
                        bytes[i],
                        bytes[i + 1],
                        &ctx.fuzzy,
                    ) {
                        spans[i].push((
                            i + 2,
                            id,
                            -pen,
                            if is_fuzzy {
                                MatchKind::Fuzzy
                            } else {
                                MatchKind::Exact
                            },
                        ));
                    }
                    if has_touch_hints {
                        // 2D touch neighbor recovery for Shuangpin pairs.
                        for alt in &ctx.touch_hints[i].neighbors {
                            let k = alt.key.to_ascii_lowercase();
                            if k == bytes[i] || !alt.cost.is_finite() || alt.cost < 0.0 {
                                continue;
                            }
                            let score = -(0.45 + alt.cost);
                            for id in expand_shuangpin_pair(ctx.scheme, k, bytes[i + 1]) {
                                if !spans[i]
                                    .iter()
                                    .any(|&(e, existing, _, _)| e == i + 2 && existing == id)
                                {
                                    spans[i].push((i + 2, id, score, MatchKind::TypoCorrected));
                                }
                            }
                        }
                        for alt in &ctx.touch_hints[i + 1].neighbors {
                            let k = alt.key.to_ascii_lowercase();
                            if k == bytes[i + 1] || !alt.cost.is_finite() || alt.cost < 0.0 {
                                continue;
                            }
                            let score = -(0.45 + alt.cost);
                            for id in expand_shuangpin_pair(ctx.scheme, bytes[i], k) {
                                if !spans[i]
                                    .iter()
                                    .any(|&(e, existing, _, _)| e == i + 2 && existing == id)
                                {
                                    spans[i].push((i + 2, id, score, MatchKind::TypoCorrected));
                                }
                            }
                        }
                    }
                }
                if mask[i] {
                    for id in expand_shuangpin_initial(ctx.scheme, bytes[i]) {
                        spans[i].push((
                            i + 1,
                            id,
                            chime_phonetics::shuangpin::initial_log_cost(i + 1, n),
                            MatchKind::Abbreviation,
                        ));
                    }
                }
                continue;
            }

            // A lone consonant is not a syllable, so Full Pinyin yields nothing for it. When opted
            // in, reuse the Shuangpin trailing-initial edge: every syllable of that
            // initial becomes an `Abbreviation` edge, ranked by the lexicon's own word
            // frequency and the user's habits.
            if ctx.single_initial && ctx.is_lone_initial(lower) {
                for id in chime_phonetics::syllables_for_initial(&lower[i..=i]) {
                    spans[i].push((
                        i + 1,
                        id,
                        chime_phonetics::shuangpin::initial_log_cost(1, 1),
                        MatchKind::Abbreviation,
                    ));
                }
            }

            let max_len = (n - i).min(7);
            for len in 1..=max_len {
                let sub = &lower[i..i + len];
                if sub.contains('\'') {
                    break;
                }
                // GB/T 16159 Phonotactic Integrity:
                // 1) Bare nasal interjections `n`/`m`/`ng` (`嗯`/`呣`) only occur as standalone
                //    queries or `'`-delimited syllables, never splitting nasal codas (`zhen` ->
                //    `zhe+n` `这嗯`, `yijian` -> `yijia+n` `一家嗯`)!
                if matches!(sub, "n" | "m" | "ng") {
                    let left_ok = i == 0 || bytes[i - 1] == b'\'';
                    let right_ok = i + len == n || bytes[i + len] == b'\'';
                    if !(left_ok && right_ok && n <= 3) {
                        continue;
                    }
                }
                // 2) Penalize splitting a valid preceding syllable across an un-apostrophized
                //    1-letter vowel (`jihuo` -> `ji+hu+o` `几乎哦`, `yijia` -> `yi+ji+a` `一级啊`,
                //    `xiaorenwu` -> `xia+o` `下哦`)!
                let cross_vowel_pen = if len == 1
                    && i > 0
                    && bytes[i - 1] != b'\''
                    && matches!(bytes[i], b'a' | b'o' | b'e')
                    && (1..=3.min(i)).any(|back| {
                        !lower[i - back..=i].contains('\'')
                            && ctx.fuzzy.lookup_exact(&lower[i - back..=i]).is_some()
                    }) {
                    if i + 1 < n { -3.40 } else { -1.80 }
                } else {
                    0.0
                };
                let is_exact_syl = ctx.fuzzy.lookup_exact(sub);
                if let Some(id) = is_exact_syl {
                    spans[i].push((i + len, id, cross_vowel_pen, MatchKind::Exact));
                }
                if cross_vowel_pen == 0.0 && (is_exact_syl.is_some() || len >= 2) {
                    for (fid, pen) in ctx.fuzzy.expand(sub) {
                        if !spans[i]
                            .iter()
                            .any(|&(e, existing, _, _)| e == i + len && existing == fid)
                        {
                            spans[i].push((i + len, fid, -pen, MatchKind::Fuzzy));
                        }
                    }
                }
                // Geminate boundary consonant elision (`chunuanhuakai` -> `chun` + `nuan`,
                // `xiniankuaile` -> `xin` + `nian`, `changjiangungunlai` -> `jiang` + `gun`):
                // when a typist presses a shared boundary `n` or `g` once instead of twice!
                if len >= 2
                    && i + len + 1 < n
                    && matches!(bytes[i + len], b'n' | b'g')
                    && matches!(bytes[i + len + 1], b'a' | b'e' | b'i' | b'o' | b'u' | b'v')
                {
                    let extended = &lower[i..=i + len];
                    if !extended.contains('\'')
                        && let Some(gem_id) = lookup_syllable(extended)
                        && !spans[i]
                            .iter()
                            .any(|&(e, existing, _, _)| e == i + len && existing == gem_id)
                    {
                        spans[i].push((i + len, gem_id, -0.85, MatchKind::TypoCorrected));
                    }
                }
                if has_touch_hints && len <= 6 {
                    // When the user already typed an exact Mandarin syllable (e.g. `mang` in
                    // `taimang`), require a strong penalty (`1.85`) so a nearby border key (`l`)
                    // never hijacks exact Pinyin (`太忙` -> `太郎`), while keeping `0.35` for
                    // genuinely invalid/non-exact near-miss typos (e.g. `no` -> `ni`).
                    let touch_base_pen = if is_exact_syl.is_some() { 1.85 } else { 0.35 };
                    for (tid, tcost) in
                        generate_touch_typo_variants(sub, &ctx.touch_hints[i..i + len])
                    {
                        let score = -(touch_base_pen + tcost);
                        if let Some(existing) = spans[i]
                            .iter_mut()
                            .find(|(e, existing_id, _, _)| *e == i + len && *existing_id == tid)
                        {
                            if score > existing.2 {
                                existing.2 = score;
                            }
                        } else {
                            spans[i].push((i + len, tid, score, MatchKind::TypoCorrected));
                        }
                    }
                }
                if len >= 2 && !full_already_exact {
                    Self::expand_typo_spans(
                        sub,
                        i + len,
                        is_exact_syl.is_some(),
                        ctx,
                        &mut spans[i],
                    );
                }
            }
        }
        spans
    }

    fn expand_typo_spans(
        sub: &str,
        end: usize,
        is_exact_syl: bool,
        ctx: &DecodeContext<'_>,
        out: &mut Vec<(usize, SyllableId, f32, MatchKind)>,
    ) {
        if !is_exact_syl && starts_with_tech_acronym_plus_pinyin(sub) {
            return;
        }
        let sub_already_segments = !is_exact_syl && chime_phonetics::can_segment_exact(sub);
        let base_typo_pen = if is_exact_syl { 2.75 } else { 1.45 };
        let typo_cap = if is_exact_syl { 8 } else { 16 };
        for (tid, edit) in generate_typo_variants(sub).into_iter().take(typo_cap) {
            if sub_already_segments && matches!(edit, chime_phonetics::TypoEdit::NeighborKey { .. })
            {
                continue;
            }
            let t_cost = -(base_typo_pen + edit.cost());
            if !out
                .iter()
                .any(|&(e, existing, _, _)| e == end && existing == tid)
            {
                out.push((end, tid, t_cost, MatchKind::TypoCorrected));
            }
            if !is_exact_syl && sub.len() >= 3 {
                let canonical_t = chime_phonetics::canonical_syllable(tid);
                for (fid, fpen) in ctx.fuzzy.expand(canonical_t) {
                    if !out
                        .iter()
                        .any(|&(e, existing, _, _)| e == end && existing == fid)
                    {
                        out.push((end, fid, t_cost - fpen, MatchKind::TypoCorrected));
                    }
                }
            }
        }
    }

    /// Populates mixed Jianpin + Quanpin 2-syllable phrase edges (`initial + full_syllable` like
    /// `kyi` -> `可以`, `bshi` -> `不是`, `zme` -> `怎么`, `rguo` -> `如果`, `zhdao` -> `知道`,
    /// `nikyi` -> `你可以`, `zhegekyi` -> `这个可以`; and trailing `full_syllable + initial` like
    /// `xianz` -> `现在`, `meiy` -> `没有`, `zhid` -> `知道`).
    ///
    /// Only invoked in Full Pinyin mode when the full input cannot already segment as canonical
    /// exact Pinyin, keeping zero overhead and zero regression on canonical full-Pinyin queries.
    fn upsert_mixed_jianpin_edges(
        scratch: &mut Vec<chime_lexicon::WordEntry>,
        end: usize,
        penalty: f32,
        slot: &mut Vec<LatticeEdge>,
    ) {
        scratch.sort_by(|a, b| b.log_prob.total_cmp(&a.log_prob));
        let mut pushed = 0usize;
        for entry in scratch.drain(..) {
            let new_score = entry.log_prob - penalty;
            if let Some(existing) = slot
                .iter_mut()
                .find(|e| e.end == end && e.surface == entry.surface)
            {
                if new_score > existing.score {
                    existing.score = new_score;
                    existing.kind = MatchKind::Abbreviation;
                }
                continue;
            }
            slot.push(LatticeEdge {
                end,
                surface: entry.surface,
                score: new_score,
                kind: MatchKind::Abbreviation,
                is_english: false,
            });
            pushed += 1;
            if pushed >= 4 {
                break;
            }
        }
    }

    fn populate_mixed_jianpin_edges(
        lower: &str,
        start_from: usize,
        lexicon: &Lexicon,
        edges: &mut [Vec<LatticeEdge>],
    ) {
        let bytes = lower.as_bytes();
        let n = lower.len();
        let mut scratch: Vec<chime_lexicon::WordEntry> = Vec::with_capacity(8);

        for start in start_from..n {
            if !bytes[start].is_ascii_lowercase() {
                continue;
            }
            // Pattern A: `initial(1..=2) + full_syllable(2..=6)` (`kyi`, `bshi`, `zme`, `zhdao`).
            for init_len in [1usize, 2usize] {
                let mid = start + init_len;
                if mid >= n || !chime_phonetics::is_pinyin_initial(&lower[start..mid]) {
                    continue;
                }
                let syl_start = if bytes[mid] == b'\'' { mid + 1 } else { mid };
                if syl_start >= n {
                    continue;
                }
                let init_syls = chime_phonetics::syllables_for_initial(&lower[start..mid]);
                for syl_len in 2..=(n - syl_start).min(6) {
                    let end = syl_start + syl_len;
                    let syl_str = &lower[syl_start..end];
                    if !syl_str.bytes().all(|b| b.is_ascii_lowercase()) {
                        break;
                    }
                    let Some(s2) = lookup_syllable(syl_str) else {
                        continue;
                    };
                    let sub = &lower[start..end];
                    if chime_phonetics::is_valid_syllable(sub)
                        || chime_phonetics::can_segment_exact(sub)
                        || lexicon
                            .lookup_english(sub)
                            .is_some_and(|e| e.log_prob > -5.5)
                    {
                        continue;
                    }
                    scratch.clear();
                    for &s1 in &init_syls {
                        scratch.extend(
                            lexicon
                                .lookup_exact(&[s1, s2])
                                .into_iter()
                                .take(2)
                                .filter(|e| e.surface.chars().count() == 2),
                        );
                    }
                    Self::upsert_mixed_jianpin_edges(&mut scratch, end, 0.65, &mut edges[start]);
                }
            }

            // Pattern B: trailing `full_syllable(2..=6) + initial(1..=2)` (`xianz`, `meiy`,
            // `zhid`).
            for syl_len in 2..=(n - start).min(6) {
                let mid = start + syl_len;
                let syl_str = &lower[start..mid];
                if !syl_str.bytes().all(|b| b.is_ascii_lowercase()) {
                    break;
                }
                let Some(s1) = lookup_syllable(syl_str) else {
                    continue;
                };
                for init_len in [1usize, 2usize] {
                    let end = mid + init_len;
                    if end > n || (end < n && bytes[end] != b'\'') {
                        continue;
                    }
                    let init = &lower[mid..end];
                    let sub = &lower[start..end];
                    if !chime_phonetics::is_pinyin_initial(init)
                        || chime_phonetics::is_valid_syllable(sub)
                        || chime_phonetics::can_segment_exact(sub)
                        || lexicon
                            .lookup_english(sub)
                            .is_some_and(|e| e.log_prob > -5.5)
                    {
                        continue;
                    }
                    scratch.clear();
                    for s2 in chime_phonetics::syllables_for_initial(init) {
                        scratch.extend(
                            lexicon
                                .lookup_exact(&[s1, s2])
                                .into_iter()
                                .take(2)
                                .filter(|e| e.surface.chars().count() == 2),
                        );
                    }
                    Self::upsert_mixed_jianpin_edges(&mut scratch, end, 0.75, &mut edges[start]);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn populate_mandarin_edges<H: HabitMemoryPort + ?Sized>(
        lower: &str,
        syl_edges: &[Vec<(usize, SyllableId, f32, MatchKind)>],
        full_is_canonical: bool,
        start_from: usize,
        lexicon: &Lexicon,
        user_store: &H,
        app_bundle_id: &str,
        now_secs: u64,
        is_dev_app: bool,
        lone_initial: bool,
        edges: &mut [Vec<LatticeEdge>],
    ) {
        type EdgeVisit = (usize, usize, SmallVec<[SyllableId; 16]>, f32, MatchKind);
        let n = lower.len();
        let full_exact_seg = n >= 6 && full_is_canonical;
        for start in start_from..n {
            let mut stack: Vec<EdgeVisit> = Vec::new();
            for &(end1, id1, cost1, kind1) in &syl_edges[start] {
                let mut seq = SmallVec::new();
                seq.push(id1);
                stack.push((end1, start, seq, cost1, kind1));
            }

            while let Some((cur_end, last_syl_start, seq, acc_cost, acc_kind)) = stack.pop() {
                let raw_slice = &lower[start..cur_end];
                let take_limit = if start == 0 && seq.len() == 1 {
                    34
                } else if seq.len() == 1 {
                    if acc_kind == MatchKind::Exact {
                        if n >= 16 { 16 } else { 26 }
                    } else {
                        4
                    }
                } else {
                    8
                };
                let entries: Vec<WordEntry> = lexicon.lookup_exact_with_limit(&seq, take_limit);
                for entry in entries {
                    let is_single_char = entry.surface.chars().count() == 1;
                    // Anti-Cold-Word & Single-Syllable Exact Dominance:
                    // 1) Never inject cold fuzzy single characters (`耕`, `梗`, `绠`, `郠`) when
                    //    typing a single syllable (`gen`); keep only ultra-common chars (`更`) with
                    //    a `-1.65` penalty so exact chars (`跟`, `根`) always take #1 and #2!
                    // 2) Suppress 1-char typo guesses on already-valid single-syllable inputs!
                    let single_non_exact_pen = if is_single_char && seq.len() == 1 {
                        match acc_kind {
                            MatchKind::Fuzzy => {
                                let min_lp = if start == 0 && cur_end == n {
                                    -4.15
                                } else {
                                    -3.85
                                };
                                if entry.log_prob < min_lp {
                                    continue;
                                }
                                -1.65
                            }
                            MatchKind::TypoCorrected => {
                                if start == 0
                                    && cur_end == n
                                    && chime_phonetics::is_valid_syllable(raw_slice)
                                {
                                    continue;
                                }
                                if entry.log_prob < -4.15 {
                                    continue;
                                }
                                -0.95
                            }
                            _ => 0.0,
                        }
                    } else {
                        0.0
                    };

                    // Bound/archaic single-char heteronym guard (e.g. `给/ji`, `会/kuai`, `的/di`,
                    // `说/shui`) + sentence-initial final-particle guard
                    // (`吧/吗/呢/啊/呀/啦/嘛/呗/哦` starting a multi-syllable query like
                    // `baxingneng -> 把性能` instead of `吧性能`, while keeping 1-syllable `ba ->
                    // 吧`, sentence-final `好吧`, and multi-char dictionary words like
                    // `吧台`/`阿姨` completely untouched).
                    let bound_polyphone_pen = if is_single_char && seq.len() == 1 {
                        let syl_str = chime_phonetics::canonical_syllable(seq[0]);
                        let archaic_pen = if entry.surface.chars().next().is_some_and(|ch| {
                            chime_phonetics::is_bound_archaic_polyphone_reading(ch, syl_str)
                        }) {
                            if start == 0 && cur_end == n {
                                -2.5
                            } else {
                                -6.5
                            }
                        } else {
                            0.0
                        };
                        let initial_final_particle_pen = if start == 0
                            && cur_end < n
                            && matches!(
                                entry.surface.as_str(),
                                "吧" | "吗" | "呢" | "啊" | "呀" | "啦" | "嘛" | "呗" | "哦"
                            ) {
                            -2.6
                        } else {
                            0.0
                        };
                        archaic_pen + initial_final_particle_pen
                    } else {
                        0.0
                    };

                    let tech_bonus = if is_dev_app && entry.is_tech_term {
                        0.45
                    } else {
                        0.0
                    };
                    // Scope personal habits carefully:
                    // - Single-character habits apply ONLY to 1-syllable queries (`[-1.5, 1.35]`).
                    // - Multi-character habits on internal sub-edges of a longer sentence are
                    //   tightly bounded (`[-0.60, 0.65]`) so an everyday 2-char habit (`几个`) can
                    //   never tear apart a valid 3-char word (`这几个`) or drown out LM scores!
                    // - Exact full-span matches (`start == 0 && cur_end == n`) are capped at
                    //   `[-1.50, 2.20]` so habits promote preferred words without pushing valid
                    //   homophones outside Stage-2's neural reranking window.
                    let is_full_span_edge = start == 0 && cur_end == n;
                    let user_bonus = if is_single_char && !is_full_span_edge {
                        0.0
                    } else {
                        let raw_boost = crate::finite_or_zero(user_store.score_boost(
                            raw_slice,
                            &entry.surface,
                            app_bundle_id,
                            now_secs,
                        ));
                        if is_single_char && lone_initial {
                            // Stage-2 reranking never runs for a lone consonant, so there is no
                            // window to protect. A wider ceiling lets the pick count keep
                            // ordering characters the user has chosen more than once.
                            raw_boost.clamp(-1.5, 4.0)
                        } else if is_single_char {
                            raw_boost.clamp(-1.5, 1.35)
                        } else if is_full_span_edge {
                            raw_boost.clamp(-1.5, 2.20)
                        } else {
                            raw_boost.clamp(-0.60, 0.65)
                        }
                    };
                    // Information-theoretic frequency-calibrated lexical cohesion bonus:
                    // Genuine common compounds (`现在 -3.3`, `方案 -3.7`, `安静 -4.3`) receive
                    // strong multi-syllable cohesion, while rare proper names (`李德 -5.45`, `得数
                    // -5.50`, `龋齿 -6.10`, `童一剑 -6.42`) receive near-zero bonus so they never
                    // hijack adjacent grammatical clitics (`里 + 的`, `去 + 吃`, `同 + 一间`)!
                    #[allow(clippy::cast_precision_loss)]
                    let word_len_bonus = match seq.len() {
                        0 | 1 => 0.0,
                        2 | 3 => {
                            let cohesion = ((entry.log_prob + 5.55) / 1.65).clamp(0.05, 1.0);
                            // Distinguish explicitly user-enabled `MatchKind::Fuzzy` (which already
                            // paid `fuzzy_penalty` in `acc_cost`) from accidental motor slips
                            // (`TypoCorrected`) so common fuzzy prefix words (`审计` inside
                            // `shengjijieguoruhe`) stay competitive in Stage-1 partials while typo
                            // guesses (`莴苣` inside `wojiyong`) remain strictly suppressed.
                            let embedded_non_exact = if is_full_span_edge {
                                0.0
                            } else {
                                match acc_kind {
                                    MatchKind::Exact => 0.0,
                                    MatchKind::Fuzzy => -0.20,
                                    _ => {
                                        if full_exact_seg {
                                            -1.35
                                        } else {
                                            -0.45
                                        }
                                    }
                                }
                            };
                            ((seq.len() - 1) as f32) * 0.72 * cohesion + embedded_non_exact
                        }
                        len => {
                            let base = 2.05 + ((len - 4) as f32) * 1.08;
                            if is_full_span_edge {
                                base
                            } else {
                                match acc_kind {
                                    MatchKind::Exact => base,
                                    MatchKind::Fuzzy => base - 0.35,
                                    _ => base - 1.65,
                                }
                            }
                        }
                    };
                    edges[start].push(LatticeEdge {
                        end: cur_end,
                        surface: entry.surface,
                        score: entry.log_prob
                            + acc_cost
                            + single_non_exact_pen
                            + bound_polyphone_pen
                            + word_len_bonus
                            + tech_bonus
                            + user_bonus,
                        kind: acc_kind,
                        is_english: false,
                    });
                }

                // Allow up to 16-syllable exact idioms, poems, merged Song Ci clauses & tongue
                // twisters (`念去去，千里烟波`, `君不见黄河之水天上来`,
                // `蓦然回首那人却在灯火阑珊处`), gated at every step by $O(\log N)$ prefix
                // existence check!
                if seq.len() < 16 && lexicon.has_longer_pinyin_prefix(&seq) {
                    let has_sep = cur_end < n && lower.as_bytes()[cur_end] == b'\'';
                    let next_pos = if has_sep { cur_end + 1 } else { cur_end };
                    if next_pos < n {
                        for &(end2, id2, cost2, kind2) in &syl_edges[next_pos] {
                            // Never chain multiple motor-slip typos inside a single word (`O(K^2)`
                            // explosion)!
                            if acc_kind == MatchKind::TypoCorrected
                                && kind2 == MatchKind::TypoCorrected
                            {
                                continue;
                            }
                            // Mild hiatus preference (`-0.35`) when a multi-syllable dictionary
                            // word splits a potential single syllable (`xian` -> `西安`, `jie` ->
                            // `饥饿`) without an apostrophe, so single-syllable words (`先`, `姐`)
                            // win standalone while established compounds (`去西安旅行`, `忍受饥饿`)
                            // remain competitive in context!
                            let hiatus_pen = if !has_sep
                                && chime_phonetics::canonical_syllable(id2)
                                    .bytes()
                                    .next()
                                    .is_some_and(|b| matches!(b, b'a' | b'o' | b'e'))
                                && lookup_syllable(&lower[last_syl_start..end2]).is_some()
                            {
                                -0.35
                            } else {
                                0.0
                            };
                            let mut next_seq = seq.clone();
                            next_seq.push(id2);
                            let merged_kind = merge_match_kind(acc_kind, kind2);
                            stack.push((
                                end2,
                                next_pos,
                                next_seq,
                                acc_cost + cost2 + hiatus_pen,
                                merged_kind,
                            ));
                        }
                    }
                }
            }
        }
    }

    pub(crate) fn prune_bucket_once(
        target: &mut Vec<u32>,
        nodes: &[BeamNode],
        beam_width: usize,
        scratch: &mut PruneScratch,
    ) {
        if target.len() <= 1 {
            return;
        }
        // O(K) in-place deduplication by `(text_hash, char_count)`, keeping the highest-scoring
        // node per surface across all incoming edges that landed at this byte position.
        scratch.dedup.clear();
        let mut write_idx = 0usize;
        for read_idx in 0..target.len() {
            let cand_id = target[read_idx];
            let cand = nodes[cand_id as usize];
            let key = (cand.text_hash, cand.char_count);
            if let Some(&slot_idx) = scratch.dedup.get(&key) {
                if cand.score > nodes[target[slot_idx] as usize].score {
                    target[slot_idx] = cand_id;
                }
            } else {
                scratch.dedup.insert(key, write_idx);
                target[write_idx] = cand_id;
                write_idx += 1;
            }
        }
        target.truncate(write_idx);

        target.sort_by(|&a, &b| nodes[b as usize].score.total_cmp(&nodes[a as usize].score));
        if target.len() <= beam_width {
            return;
        }

        // Zero-allocation multi-scale diverse beam pruning using rolling `u64` prefix hashes:
        // 1) Cap any 2-char opening (`head2_hash`) at 12 slots;
        // 2) Cap any `(char_len - 2)` prefix (`prev2_hash`, when `char_len >= 5`) at 8/3 slots;
        // 3) Cap `(char_len - 1)` stem (`prev1_hash`) at 8/1/2 slots!
        scratch.kept.clear();
        scratch.overflow.clear();
        scratch.stem_counts.clear();
        scratch.pre2_counts.clear();
        scratch.head_counts.clear();
        let mut top_stem: Option<u64> = None;
        let mut top_pre2: Option<u64> = None;

        for &nid in target.iter() {
            if scratch.kept.len() >= beam_width {
                break;
            }
            let st = nodes[nid as usize];
            let char_count = st.char_count;
            if char_count >= 4 {
                let hc = scratch.head_counts.entry(st.head2_hash).or_insert(0);
                if *hc >= 12 {
                    scratch.overflow.push(nid);
                    continue;
                }
                *hc += 1;
            }
            if char_count >= 5 {
                if top_pre2.is_none() {
                    top_pre2 = Some(st.prev2_hash);
                }
                let pre2_cap = if top_pre2 == Some(st.prev2_hash) {
                    8
                } else {
                    3
                };
                let pc = scratch.pre2_counts.entry(st.prev2_hash).or_insert(0);
                if *pc >= pre2_cap {
                    scratch.overflow.push(nid);
                    continue;
                }
                *pc += 1;
            }
            if char_count >= 3 {
                if top_stem.is_none() {
                    top_stem = Some(st.prev1_hash);
                }
                let cap = if top_stem == Some(st.prev1_hash) {
                    8
                } else if char_count <= 4 {
                    1
                } else {
                    2
                };
                let count = scratch.stem_counts.entry(st.prev1_hash).or_insert(0);
                if *count >= cap {
                    scratch.overflow.push(nid);
                    continue;
                }
                *count += 1;
            }
            scratch.kept.push(nid);
        }

        for &nid in &scratch.overflow {
            if scratch.kept.len() >= beam_width {
                break;
            }
            scratch.kept.push(nid);
        }
        target.clear();
        target.extend_from_slice(&scratch.kept);
    }
}

pub(crate) struct PruneScratch {
    dedup: HashMap<(u64, u16), usize>,
    kept: Vec<u32>,
    overflow: Vec<u32>,
    stem_counts: HashMap<u64, u8>,
    pre2_counts: HashMap<u64, u8>,
    head_counts: HashMap<u64, u8>,
}

impl PruneScratch {
    pub(crate) fn with_capacity(beam_width: usize) -> Self {
        Self {
            dedup: HashMap::with_capacity(beam_width * 8),
            kept: Vec::with_capacity(beam_width),
            overflow: Vec::with_capacity(beam_width * 2),
            stem_counts: HashMap::with_capacity(beam_width),
            pre2_counts: HashMap::with_capacity(beam_width),
            head_counts: HashMap::with_capacity(beam_width),
        }
    }
}

#[inline]
pub(crate) fn node_surface<'a>(
    node_id: u32,
    nodes: &[BeamNode],
    edges_by_start: &'a [Vec<LatticeEdge>],
    seed_fallback: &'a str,
) -> &'a str {
    if node_id == u32::MAX {
        return seed_fallback;
    }
    let nd = nodes[node_id as usize];
    if nd.edge_start == u16::MAX {
        return seed_fallback;
    }
    &edges_by_start[usize::from(nd.edge_start)][usize::from(nd.edge_idx)].surface
}

pub(crate) fn materialize_node_text(
    node_id: u32,
    nodes: &[BeamNode],
    edges_by_start: &[Vec<LatticeEdge>],
    pangu_spacing: bool,
) -> String {
    let mut chain: SmallVec<[&LatticeEdge; 16]> = SmallVec::new();
    let mut cur = node_id;
    while cur != u32::MAX {
        let nd = nodes[cur as usize];
        if nd.edge_start == u16::MAX {
            break;
        }
        chain.push(&edges_by_start[usize::from(nd.edge_start)][usize::from(nd.edge_idx)]);
        cur = nd.parent;
    }
    let mut out = String::with_capacity(chain.len() * 6);
    let mut prev_is_english = false;
    for (idx, edge) in chain.iter().rev().enumerate() {
        if idx > 0
            && pangu_spacing
            && (prev_is_english != edge.is_english)
            && !out.ends_with(' ')
            && !edge.surface.starts_with(' ')
        {
            out.push(' ');
        }
        out.push_str(&edge.surface);
        prev_is_english = edge.is_english;
    }
    out
}
