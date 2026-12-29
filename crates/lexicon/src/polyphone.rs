//! First-principles Mandarin word-level polyphone grounding law.
//!
//! Single-character input (`len == 1`) legitimately exposes all readings of a polyphone character.
//! Multi-character words and phrases (`len >= 2`), however, must obey Mandarin word-level
//! phonology rather than freely stitching a character's rare/bound secondary reading into an
//! unrelated word:
//!
//! 1. **Rule A (Authoritative Word Pronunciation Contradiction Veto)**: When a `2..=6` char
//!    candidate `W` exists in the static pronunciation lexicon (`core.imedict`) — e.g. `乘机`
//!    (`cheng ji`), `会计` (`kuai ji`), `银行` (`yin hang`), `音乐` (`yin yue`), `没有` (`mei
//!    you`), `解开` (`jie kai`) — and the user's syllables (under active `FuzzyConfig`) do **not**
//!    match any attested reading of `W`, `W` is a false polyphone stitch and is vetoed.
//! 2. **Rule B (Word-Licensed Secondary Polyphone Law)**: Inside any `>= 2` char CJK candidate
//!    aligned to syllables `S`, a character `W[k]` matched via a non-primary reading `S[k]` must be
//!    licensed by an attested `2..=4` char dictionary word `W[a..b]` (`a <= k < b`) matching
//!    `S[a..b]` (with enabled fuzzy expansion) — e.g. `沉没` in `沉没了`, `千乘` in `千乘之国`,
//!    `会计` in `会计师`, `解数` in `浑身解数`, `人参` in `人参果`. Unlicensed stitches (`没记` for
//!    `moji`, `值解` for `zhixie`, `参集`/`参记` for `shenji`) are penalized and excluded from Page
//!    1.

use chime_phonetics::{
    FuzzyConfig, ShuangpinScheme, SyllableId, canonical_syllable, expand_shuangpin_pair_with_fuzzy,
    lookup_syllable,
};
use pinyin::ToPinyinMulti;
use smallvec::SmallVec;

use crate::StaticLexiconLookup;

/// Verdict returned by [`evaluate_word_polyphone_grounding`] for a multi-character candidate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PolyphoneVerdict {
    /// Additive log-probability penalty (`<= 0.0`). `0.0` indicates a phonetically valid reading.
    pub penalty: f32,
    /// When `true`, the candidate violates word-level polyphone phonology and must be excluded
    /// from Page-1 front slots and dictionary-word preservation.
    pub exclude_from_front: bool,
}

impl PolyphoneVerdict {
    /// Phonetically clean candidate with zero penalty.
    #[must_use]
    pub const fn clean() -> Self {
        Self {
            penalty: 0.0,
            exclude_from_front: false,
        }
    }

    /// Returns `true` when this candidate triggered a polyphone violation.
    #[must_use]
    pub fn is_violation(self) -> bool {
        self.exclude_from_front || self.penalty < -1e-4
    }
}

/// Small closed set of Mandarin characters whose secondary reading is genuinely productive in
/// free syntax outside fixed dictionary compounds (e.g. `慢慢地`, `我得走了`, `受不了`, `睡着`,
/// `还钱`, `长高`, `重训`, `这一行`, `调参数`, `弹出来`).
///
/// Note: Rule A (contradictory dictionary word veto) STILL applies to these characters — e.g.
/// `银行` under `yinxing`, `重要` under `chongyao`, `长度` under `zhangdu`, `还有` under
/// `huanyou`, `调节` under `diaojie`, `弹琴` under `danqin` are all still vetoed.
fn is_productive_free_syntax_secondary(ch: char, syl: &str) -> bool {
    matches!(
        (ch, syl),
        ('地', "de")
            | ('得', "dei")
            | ('了', "liao")
            | ('着', "zhao")
            | ('还', "huan")
            | ('长', "zhang")
            | ('重', "chong")
            | ('行', "hang")
            | ('调', "tiao")
            | ('弹', "tan")
    )
}

/// Collects all distinct canonical Mandarin readings of `ch` in dictionary order (primary first).
fn char_readings(ch: char) -> SmallVec<[SyllableId; 4]> {
    let mut out = SmallVec::new();
    let Some(multi) = ch.to_pinyin_multi() else {
        return out;
    };
    for py in multi {
        if let Some(sid) = lookup_syllable(py.plain())
            && !out.contains(&sid)
        {
            out.push(sid);
        }
    }
    out
}

/// Returns `true` if `a` equals `b` or `b` is an enabled 1-step fuzzy equivalent of `a`.
fn syllable_matches_with_fuzzy(a: SyllableId, b: SyllableId, fuzzy: FuzzyConfig) -> bool {
    if a == b {
        return true;
    }
    fuzzy
        .expand(canonical_syllable(a))
        .iter()
        .any(|&(fid, _)| fid == b)
}

/// Checks whether `span_surface` (`2..=6` chars) is attested in `lexicon` under `span_syls` or
/// any enabled fuzzy equivalent of `span_syls` (up to 2 fuzzy edits).
fn is_attested_with_fuzzy<L: StaticLexiconLookup + ?Sized>(
    lexicon: &L,
    span_surface: &str,
    span_syls: &[SyllableId],
    fuzzy: FuzzyConfig,
) -> bool {
    if lexicon
        .lookup_exact_static_surface_log_prob(span_syls, span_surface)
        .is_some()
    {
        return true;
    }
    let has_fuzzy = fuzzy.z_zh
        || fuzzy.c_ch
        || fuzzy.s_sh
        || fuzzy.n_l
        || fuzzy.f_h
        || fuzzy.r_l
        || fuzzy.an_ang
        || fuzzy.en_eng
        || fuzzy.in_ing
        || fuzzy.ian_iang
        || fuzzy.uan_uang;
    if !has_fuzzy || span_syls.len() > 6 {
        return false;
    }
    let mut buf: SmallVec<[SyllableId; 6]> = SmallVec::from_slice(span_syls);
    // 1-syllable fuzzy variants.
    for i in 0..span_syls.len() {
        let orig = span_syls[i];
        let alts = fuzzy.expand(canonical_syllable(orig));
        for &(fid, _) in &alts {
            buf[i] = fid;
            if lexicon
                .lookup_exact_static_surface_log_prob(&buf, span_surface)
                .is_some()
            {
                return true;
            }
        }
        buf[i] = orig;
    }
    // 2-syllable fuzzy variants for short 2-4 char words (`senzen -> 深圳`, `zenzeng -> 真正`).
    if span_syls.len() <= 4 {
        for i in 0..span_syls.len() {
            let orig_i = span_syls[i];
            let alts_i = fuzzy.expand(canonical_syllable(orig_i));
            if alts_i.is_empty() {
                continue;
            }
            for j in (i + 1)..span_syls.len() {
                let orig_j = span_syls[j];
                let alts_j = fuzzy.expand(canonical_syllable(orig_j));
                if alts_j.is_empty() {
                    continue;
                }
                for &(fi, _) in &alts_i {
                    buf[i] = fi;
                    for &(fj, _) in &alts_j {
                        buf[j] = fj;
                        if lexicon
                            .lookup_exact_static_surface_log_prob(&buf, span_surface)
                            .is_some()
                        {
                            return true;
                        }
                    }
                }
                buf[j] = orig_j;
            }
            buf[i] = orig_i;
        }
    }
    false
}

struct AlignState<'a> {
    lower: &'a str,
    bytes: &'a [u8],
    readings: &'a [SmallVec<[SyllableId; 4]>],
    fuzzy: FuzzyConfig,
    best_cost: u32,
    best_path: Option<SmallVec<[SyllableId; 12]>>,
}

fn align_dfs(
    st: &mut AlignState<'_>,
    ci: usize,
    pos: usize,
    cost: u32,
    cur: &mut SmallVec<[SyllableId; 12]>,
) {
    if cost >= st.best_cost {
        return;
    }
    let mut p = pos;
    while p < st.bytes.len() && st.bytes[p] == b'\'' {
        p += 1;
    }
    if ci == st.readings.len() {
        if p == st.bytes.len() {
            st.best_cost = cost;
            st.best_path = Some(cur.clone());
        }
        return;
    }
    let rem_chars = st.readings.len() - ci;
    let rem_bytes = st.bytes.len().saturating_sub(p);
    if rem_bytes < rem_chars {
        return;
    }
    let max_end = (p + 6).min(st.bytes.len());
    for end in (p + 1)..=max_end {
        if st.bytes[end - 1] == b'\'' {
            break;
        }
        let slice = &st.lower[p..end];
        if !slice.bytes().all(|b| b.is_ascii_lowercase()) {
            break;
        }
        if let Some(sid) = st.fuzzy.lookup_exact(slice)
            && st.readings[ci].contains(&sid)
        {
            cur.push(sid);
            align_dfs(st, ci + 1, end, cost, cur);
            cur.pop();
            if st.best_cost == 0 {
                return;
            }
        }
        if slice.len() >= 2 && cost + 1 < st.best_cost {
            for (fid, _) in st.fuzzy.expand(slice) {
                if st.readings[ci].contains(&fid) {
                    cur.push(fid);
                    align_dfs(st, ci + 1, end, cost + 1, cur);
                    cur.pop();
                }
            }
        }
    }
}

/// Aligns `raw_input` under `(scheme, fuzzy)` to each CJK character of `chars` (`L >= 2`),
/// returning the exact matched reading `SyllableId` for each character (preferring exact matches
/// over fuzzy matches). Returns `None` if `raw_input` cannot be cleanly aligned (e.g. Jianpin
/// abbreviations or motor typos), ensuring zero false positives outside phonetic alignments.
fn align_surface_syllables(
    raw_input: &str,
    chars: &[char],
    readings_per_char: &[SmallVec<[SyllableId; 4]>],
    scheme: ShuangpinScheme,
    fuzzy: FuzzyConfig,
) -> Option<SmallVec<[SyllableId; 12]>> {
    let lower = raw_input.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let n = bytes.len();
    let l = chars.len();
    if !(2..=12).contains(&l) || n < l {
        return None;
    }

    if scheme != ShuangpinScheme::Full {
        let clean: SmallVec<[u8; 24]> = bytes.iter().copied().filter(|&b| b != b'\'').collect();
        if clean.len() != l * 2 || !clean.iter().all(u8::is_ascii_lowercase) {
            return None;
        }
        let mut out = SmallVec::with_capacity(l);
        for i in 0..l {
            let expanded =
                expand_shuangpin_pair_with_fuzzy(scheme, clean[2 * i], clean[2 * i + 1], &fuzzy);
            let mut best: Option<(SyllableId, bool)> = None;
            for (sid, _pen, is_fuzzy) in expanded {
                if readings_per_char[i].contains(&sid) {
                    if !is_fuzzy {
                        best = Some((sid, false));
                        break;
                    }
                    if best.is_none() {
                        best = Some((sid, true));
                    }
                }
            }
            out.push(best?.0);
        }
        return Some(out);
    }

    let mut st = AlignState {
        lower: &lower,
        bytes,
        readings: readings_per_char,
        fuzzy,
        best_cost: u32::MAX,
        best_path: None,
    };
    let mut cur = SmallVec::with_capacity(l);
    align_dfs(&mut st, 0, 0, 0, &mut cur);
    st.best_path
}

/// Determines whether `matched_sid` is a secondary (non-primary) reading of `ch`.
///
/// Uses `lexicon` single-character frequencies when available (treating readings within `0.35`
/// nats of the character's highest-frequency single-char reading as primary), falling back to
/// standard dictionary primary order (`readings[0]`) when single-char priors are absent.
fn is_secondary_polyphone_reading<L: StaticLexiconLookup + ?Sized>(
    lexicon: &L,
    ch: char,
    readings: &[SyllableId],
    matched_sid: SyllableId,
    fuzzy: FuzzyConfig,
) -> bool {
    if readings.len() <= 1 {
        return false;
    }
    let matched_str = canonical_syllable(matched_sid);
    if is_productive_free_syntax_secondary(ch, matched_str) {
        return false;
    }

    let mut char_buf = [0u8; 4];
    let ch_str = ch.encode_utf8(&mut char_buf);
    let mut best_lp = f32::NEG_INFINITY;
    let mut lps: SmallVec<[(SyllableId, f32); 4]> = SmallVec::new();
    for &r in readings {
        if let Some(lp) = lexicon.lookup_exact_static_surface_log_prob(&[r], ch_str) {
            best_lp = best_lp.max(lp);
            lps.push((r, lp));
        }
    }

    if best_lp.is_finite() {
        // Data-driven primary check from `core.imedict` single-char frequency distribution:
        // a reading is primary if its frequency (or its fuzzy equivalent) is within 0.35 nats
        // of the character's dominant reading.
        for &(r, lp) in &lps {
            if lp >= best_lp - 0.35 && syllable_matches_with_fuzzy(matched_sid, r, fuzzy) {
                return false;
            }
        }
        // If `matched_sid` is itself the standard dictionary first reading (`readings[0]`) and
        // was missing from a minimal test lexicon, treat it as primary.
        if !lps.iter().any(|&(r, _)| r == readings[0])
            && syllable_matches_with_fuzzy(matched_sid, readings[0], fuzzy)
        {
            return false;
        }
        return true;
    }

    // Fallback when single-char priors are absent (e.g. minimal unit-test lexicon):
    // `readings[0]` is the primary Mandarin reading.
    !syllable_matches_with_fuzzy(matched_sid, readings[0], fuzzy)
}

/// Evaluates a candidate surface against the Universal Mandarin Word-Level Polyphone Grounding
/// Law (Rules A & B).
///
/// Single-character candidates (`chars.len() < 2`), non-CJK candidates, and non-aligned
/// abbreviations/typos always return [`PolyphoneVerdict::clean()`].
#[must_use]
pub fn evaluate_word_polyphone_grounding<L: StaticLexiconLookup + ?Sized>(
    lexicon: &L,
    raw_input: &str,
    surface: &str,
    scheme: ShuangpinScheme,
    fuzzy: FuzzyConfig,
) -> PolyphoneVerdict {
    let chars: SmallVec<[char; 12]> = surface.chars().collect();
    let l = chars.len();
    if !(2..=12).contains(&l)
        || !chars
            .iter()
            .all(|&c| ('\u{4E00}'..='\u{9FA5}').contains(&c))
    {
        return PolyphoneVerdict::clean();
    }

    let readings_per_char: SmallVec<[SmallVec<[SyllableId; 4]>; 12]> =
        chars.iter().map(|&c| char_readings(c)).collect();
    if readings_per_char.iter().any(SmallVec::is_empty) {
        return PolyphoneVerdict::clean();
    }
    // Fast path: if zero characters in `surface` are polyphones, no polyphone violation is
    // possible!
    if readings_per_char.iter().all(|rs| rs.len() <= 1) {
        return PolyphoneVerdict::clean();
    }

    let Some(aligned) =
        align_surface_syllables(raw_input, &chars, &readings_per_char, scheme, fuzzy)
    else {
        return PolyphoneVerdict::clean();
    };

    // Rule A: Whole-word authoritative pronunciation contradiction veto (`2..=6` chars).
    // If `surface` is a known Mandarin dictionary word (`乘机`, `会计`, `银行`, `音乐`, `没有`,
    // `解开`, `重要`, `长度`, `还有`, `调节`, `弹琴`, ...), its aligned syllables MUST match an
    // attested reading of `surface` in `core.imedict` (under active fuzzy rules).
    if l <= 6 && lexicon.lookup_cjk_static_log_prob(surface).is_some() {
        if !is_attested_with_fuzzy(lexicon, surface, &aligned, fuzzy) {
            return PolyphoneVerdict {
                penalty: -12.0,
                exclude_from_front: true,
            };
        }
        // Whole word is explicitly attested under `aligned` -> every polyphone inside it is
        // licensed (`千乘`, `会计`, `银行`, `沉没`, `审计`, `升级`, ...)!
        return PolyphoneVerdict::clean();
    }

    // Helper: checks if character position `k` is licensed by ANY attested `2..=4` char dictionary
    // word spanning `a..b` (`a <= k < b`) under `aligned[a..b]`.
    let is_pos_licensed = |k: usize| -> bool {
        let max_span = l.min(4);
        for span_len in 2..=max_span {
            let a_min = (k + 1).saturating_sub(span_len);
            let a_max = k.min(l - span_len);
            for a in a_min..=a_max {
                let b = a + span_len;
                let sub: String = chars[a..b].iter().collect();
                if is_attested_with_fuzzy(lexicon, &sub, &aligned[a..b], fuzzy) {
                    return true;
                }
            }
        }
        false
    };

    // Rule B: Every non-primary polyphone reading inside a multi-character candidate must be
    // licensed by an attested `2..=4` char dictionary word (`沉没了`, `会计师`, `千乘之国`,
    // `浑身解数`, `人参果`), catching unlicensed stitches (`没记`, `值解`, `参集`, `参记`, ...).
    let mut unlicensed_secondary = 0usize;
    for k in 0..l {
        if is_secondary_polyphone_reading(
            lexicon,
            chars[k],
            &readings_per_char[k],
            aligned[k],
            fuzzy,
        ) && !is_pos_licensed(k)
        {
            unlicensed_secondary += 1;
        }
    }

    // Internal Rule A for 3+ char phrases: catch an embedded high-frequency contradictory
    // dictionary word (`我乘机去了` typed as `woshengjiqulen` where `乘机` is only `cheng ji` and
    // neither `我乘` nor `乘机` is attested under `sheng`).
    let mut internal_contradiction = false;
    if l >= 3 {
        'outer: for span_len in [2usize, 3] {
            if span_len >= l {
                continue;
            }
            for a in 0..=(l - span_len) {
                let b = a + span_len;
                if (a..b).all(|k| readings_per_char[k].len() <= 1) {
                    continue;
                }
                let sub: String = chars[a..b].iter().collect();
                if lexicon
                    .lookup_cjk_static_log_prob(&sub)
                    .is_some_and(|lp| lp >= -5.20)
                    && !is_attested_with_fuzzy(lexicon, &sub, &aligned[a..b], fuzzy)
                    && (a..b).any(|k| readings_per_char[k].len() > 1 && !is_pos_licensed(k))
                {
                    internal_contradiction = true;
                    break 'outer;
                }
            }
        }
    }

    if unlicensed_secondary > 0 || internal_contradiction {
        #[allow(clippy::cast_precision_loss)]
        let pen =
            -6.0 * (unlicensed_secondary as f32) - if internal_contradiction { 8.0 } else { 0.0 };
        PolyphoneVerdict {
            penalty: pen.max(-18.0),
            exclude_from_front: true,
        }
    } else {
        PolyphoneVerdict::clean()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Lexicon;

    fn polyphone_test_lexicon() -> Lexicon {
        let mut lex = Lexicon::new();
        for (surf, py, lp) in [
            // Single-char priors showing primary vs secondary readings
            ("乘", "cheng", -4.2),
            ("乘", "sheng", -8.5),
            ("没", "mei", -2.5),
            ("没", "mo", -6.8),
            ("解", "jie", -3.8),
            ("解", "xie", -8.2),
            ("参", "can", -4.1),
            ("参", "shen", -7.4),
            ("会", "hui", -2.2),
            ("会", "kuai", -7.9),
            ("行", "xing", -3.1),
            ("行", "hang", -4.5),
            // Authoritative multi-char dictionary words
            ("乘机", "cheng ji", -4.6),
            ("千乘", "qian sheng", -6.2),
            ("审计", "shen ji", -4.2),
            ("升级", "sheng ji", -3.4),
            ("会计", "kuai ji", -4.1),
            ("银行", "yin hang", -3.2),
            ("音乐", "yin yue", -3.1),
            ("没有", "mei you", -2.1),
            ("沉没", "chen mo", -5.1),
            ("墨迹", "mo ji", -5.5),
            ("致谢", "zhi xie", -5.1),
            ("解开", "jie kai", -4.4),
            ("解数", "xie shu", -6.1),
            ("人参", "ren shen", -4.8),
            ("重要", "zhong yao", -2.6),
        ] {
            lex.insert_pinyin_word(surf, py, lp, false);
        }
        lex
    }

    #[test]
    fn rule_a_vetoes_contradictory_word_readings_and_allows_attested_ones() {
        let lex = polyphone_test_lexicon();
        let fuzzy_en = FuzzyConfig {
            en_eng: true,
            ..FuzzyConfig::default()
        };

        // Contradictory dictionary word readings must be vetoed.
        for (raw, word) in [
            ("shengji", "乘机"),
            ("huiji", "会计"),
            ("yinxing", "银行"),
            ("yinle", "音乐"),
            ("moyou", "没有"),
            ("xiekai", "解开"),
            ("chongyao", "重要"),
        ] {
            let v =
                evaluate_word_polyphone_grounding(&lex, raw, word, ShuangpinScheme::Full, fuzzy_en);
            assert!(
                v.is_violation() && v.exclude_from_front && v.penalty <= -10.0,
                "expected Rule A veto for `{raw}` -> `{word}`, got {v:?}"
            );
        }

        // Attested readings (exact or enabled fuzzy) must pass cleanly.
        for (raw, word) in [
            ("chengji", "乘机"),
            ("qiansheng", "千乘"),
            ("kuaiji", "会计"),
            ("yinhang", "银行"),
            ("yinyue", "音乐"),
            ("meiyou", "没有"),
            ("shengji", "升级"),
            ("shengji", "审计"), // en_eng fuzzy match of attested `shen ji`!
            ("shenji", "审计"),
            ("zhongyao", "重要"),
        ] {
            let v =
                evaluate_word_polyphone_grounding(&lex, raw, word, ShuangpinScheme::Full, fuzzy_en);
            assert!(
                !v.is_violation(),
                "expected clean verdict for `{raw}` -> `{word}`, got {v:?}"
            );
        }
    }

    #[test]
    fn rule_b_catches_unlicensed_secondary_stitches_and_licenses_attested_compounds() {
        let lex = polyphone_test_lexicon();
        let fuzzy = FuzzyConfig::default();

        // Unlicensed secondary polyphone stitches must be penalized & excluded from front.
        for (raw, word) in [
            ("moji", "没记"),
            ("zhixie", "值解"),
            ("shenji", "参集"),
            ("shenji", "参记"),
            ("shengle", "乘了"),
        ] {
            let v =
                evaluate_word_polyphone_grounding(&lex, raw, word, ShuangpinScheme::Full, fuzzy);
            assert!(
                v.is_violation() && v.exclude_from_front,
                "expected Rule B violation for `{raw}` -> `{word}`, got {v:?}"
            );
        }

        // Compounds licensed by an attested 2+ char word must pass cleanly!
        for (raw, word) in [
            ("chenmole", "沉没了"),
            ("kuaijishi", "会计师"),
            ("renshenguo", "人参果"),
            ("hunshenxieshu", "浑身解数"),
            ("yinhangka", "银行卡"),
        ] {
            let v =
                evaluate_word_polyphone_grounding(&lex, raw, word, ShuangpinScheme::Full, fuzzy);
            assert!(
                !v.is_violation(),
                "expected licensed compound `{raw}` -> `{word}` to pass, got {v:?}"
            );
        }

        // Single-character input is always exempt (`乘` under `sheng`, `解` under `xie`, `没` under
        // `mo`).
        for (raw, ch) in [("sheng", "乘"), ("xie", "解"), ("mo", "没"), ("shen", "参")] {
            let v = evaluate_word_polyphone_grounding(&lex, raw, ch, ShuangpinScheme::Full, fuzzy);
            assert!(
                !v.is_violation(),
                "single char `{raw}` -> `{ch}` must be exempt"
            );
        }
    }
}
