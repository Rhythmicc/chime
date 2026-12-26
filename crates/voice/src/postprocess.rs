//! Conservative bilingual disfluency / filler-word cleanup and ITN for offline ASR transcripts.
//!
//! Supports three user-selectable [`VoiceOutputStyle`] tiers:
//! - [`VoiceOutputStyle::Raw`]: verbatim ASR output with zero rule rewriting.
//! - [`VoiceOutputStyle::LightClean`] (default): removes standalone hesitation fillers (`呃`, `嗯`,
//!   `啊`, `额`, `唔`, `诶`, `um`, `uh`, discourse `那`), repairs obvious pause-induced mid-clause
//!   periods (`但是。这个`, `改输入法的。一些`) and stutter duplicates, and applies spoken
//!   version/decimal + alphanumeric code ITN (`0.19.1`, `P0到P2`, `G4`, `A100`).
//! - [`VoiceOutputStyle::WrittenPolish`]: builds on `LightClean` with deeper spoken-filler cleanup
//!   (plus user custom fillers) and is paired with `BI-12L` perplexity-gated semantic pruning in
//!   `chime-core`.

use std::borrow::Cow;

use serde::{Deserialize, Serialize};

/// User-selectable post-processing style for offline voice dictation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VoiceOutputStyle {
    /// Verbatim ASR transcript without filler removal or ITN rewriting.
    Raw,
    /// Conservative hesitation-filler removal, pause-period repair, and ITN (default).
    #[default]
    LightClean,
    /// Tighter written-prose polish (deeper spoken-filler cleanup + `BI-12L` semantic pruning).
    WrittenPolish,
}

impl VoiceOutputStyle {
    /// Parses a config string (`"raw"`, `"light_clean"`, `"written_polish"`), defaulting to
    /// [`Self::LightClean`].
    #[must_use]
    pub fn from_config_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "raw" => Self::Raw,
            "written_polish" | "written" | "polish" => Self::WrittenPolish,
            _ => Self::LightClean,
        }
    }
}

/// Cleans standalone Chinese and English hesitation fillers using the default
/// [`VoiceOutputStyle::LightClean`] policy.
#[must_use]
pub fn clean_transcript(raw: &str) -> String {
    clean_transcript_with_style(raw, VoiceOutputStyle::LightClean)
}

/// Cleans an ASR transcript according to `style`.
#[must_use]
pub fn clean_transcript_with_style(raw: &str, style: VoiceOutputStyle) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() || style == VoiceOutputStyle::Raw {
        return trimmed.to_string();
    }

    let chars: Vec<char> = trimmed.chars().collect();
    let mut out: Vec<char> = Vec::with_capacity(chars.len());
    let mut i = 0usize;
    let mut capitalize_next_ascii = false;

    while i < chars.len() {
        // 1. Try Chinese hesitation filler run (1..=3 chars, e.g. `呃`, `呃呃`, `嗯`, `啊`, `那`).
        if let Some((next_i, stripped_had_sentence_start)) = try_match_zh_filler(&chars, i, &out) {
            if stripped_had_sentence_start {
                capitalize_next_ascii = true;
            }
            i = next_i;
            continue;
        }

        // 2. Try English hesitation filler word (`um`, `uh`, `ah`, `erm`, `hmm`, …).
        if let Some((next_i, stripped_had_sentence_start)) = try_match_en_filler(&chars, i, &out) {
            if stripped_had_sentence_start {
                capitalize_next_ascii = true;
            }
            i = next_i;
            continue;
        }

        let mut ch = chars[i];
        if capitalize_next_ascii {
            if ch.is_ascii_lowercase() {
                ch = ch.to_ascii_uppercase();
                capitalize_next_ascii = false;
            } else if !ch.is_whitespace() {
                capitalize_next_ascii = false;
            }
        }
        out.push(ch);
        i += 1;
    }

    let cleaned = tidy_punctuation(&out);
    let base = if has_meaningful_content(&cleaned) {
        cleaned
    } else {
        trimmed.to_string()
    };
    normalize_bilingual_technical_itn(&base)
}

/// Structural precedence tier for sentence & clause punctuation (shared single source of truth
/// across [`tidy_punctuation`] and `edit_tagger::reconstruct_from_tags`).
///
/// Adjacent non-ellipsis punctuation marks are algebraically invalid in Chinese/English prose:
/// when filler deletion brings two marks together, the strictly stronger tier wins
/// (`，` + `。` -> `。`), while equal or weaker trailing marks are absorbed
/// (`？` + `，` -> `？`, `？` + `。` -> `？`, `，` + `，` -> `，`).
#[inline]
pub(crate) const fn punct_precedence(c: char) -> u8 {
    match c {
        '。' | '？' | '！' | '.' | '?' | '!' => 3,
        '；' | ';' => 2,
        '，' | ',' | '、' | '：' | ':' => 1,
        _ => 0,
    }
}

fn is_sentence_boundary(c: char) -> bool {
    matches!(c, '。' | '！' | '？' | '.' | '!' | '?' | '；' | ';' | '\n')
}

fn is_clause_punct(c: char) -> bool {
    matches!(c, '，' | ',' | '、' | '：' | ':' | '…' | '—')
}

fn is_any_punct(c: char) -> bool {
    is_sentence_boundary(c) || is_clause_punct(c)
}

fn is_zh_unconditional_filler(c: char) -> bool {
    c == '呃'
}

fn is_zh_pure_hesitation(c: char) -> bool {
    matches!(c, '呃' | '唔' | '诶' | '欸')
}

fn is_zh_ambiguous_filler(c: char) -> bool {
    matches!(c, '嗯' | '啊' | '额')
}

fn is_zh_filler_char(c: char) -> bool {
    is_zh_pure_hesitation(c) || is_zh_ambiguous_filler(c)
}

fn prev_non_ws(out: &[char]) -> Option<char> {
    out.iter().rev().copied().find(|c| !c.is_whitespace())
}

fn consume_trailing_clause_sep(chars: &[char], mut j: usize) -> usize {
    // Consume ellipsis `...` or `……` or single clause separator + trailing spaces.
    while j < chars.len() && chars[j].is_whitespace() {
        j += 1;
    }
    if j + 2 < chars.len() && chars[j] == '.' && chars[j + 1] == '.' && chars[j + 2] == '.' {
        while j < chars.len() && chars[j] == '.' {
            j += 1;
        }
        while j < chars.len() && chars[j].is_whitespace() {
            j += 1;
        }
        return j;
    }
    let mut consumed_sep = false;
    while j < chars.len() && is_clause_punct(chars[j]) {
        consumed_sep = true;
        j += 1;
    }
    if consumed_sep {
        while j < chars.len() && chars[j].is_whitespace() {
            j += 1;
        }
    }
    j
}

fn try_match_zh_discourse_na(chars: &[char], i: usize, out: &[char]) -> Option<(usize, bool)> {
    const DISCOURSE_TRIGGERS: &[&str] = &[
        "你",
        "我",
        "咱",
        "大家",
        "这个",
        "这里",
        "这边",
        "这样",
        "这些",
        "这种",
        "接下来",
        "现在",
        "其实",
        "注意",
        "比如",
        "首先",
        "另外",
        "最后",
        "下面",
        "刚才",
        "刚刚",
    ];
    if chars[i] != '那' {
        return None;
    }
    let prev = prev_non_ws(out);
    if !prev.is_none_or(is_any_punct) {
        return None;
    }
    // Never strip `那` inside quotes or immediately after an opening quote/bracket.
    if prev.is_some_and(|c| matches!(c, '“' | '「' | '『' | '"' | '\'' | '（' | '(')) {
        return None;
    }
    let rest_start = i + 1;
    let next_ch = chars.get(rest_start).copied()?;
    let at_sentence_start = prev.is_none_or(is_sentence_boundary);

    // 1. Standalone `那，` / `那、` at start or after punctuation (but NOT conditional
    //    `如果…，那，`).
    if is_clause_punct(next_ch) {
        let after_sep = consume_trailing_clause_sep(chars, rest_start);
        return Some((after_sep, at_sentence_start));
    }

    // 2. Spoken filler `那` directly before non-demonstrative discourse starters (`那你看一下`,
    //    `那这个零和二`, `那注意每一版`), strictly excluding demonstrative compounds (`那个`,
    //    `那么`, `那里`, `那样`, `那些`, `那种`, `那时`…) and conditional apodosis (`那就`).
    let rest: String = chars[rest_start..(rest_start + 3).min(chars.len())]
        .iter()
        .collect();
    if DISCOURSE_TRIGGERS.iter().any(|t| rest.starts_with(t)) {
        return Some((rest_start, at_sentence_start));
    }
    None
}

fn try_match_zh_filler(chars: &[char], i: usize, out: &[char]) -> Option<(usize, bool)> {
    if let Some(m) = try_match_zh_discourse_na(chars, i, out) {
        return Some(m);
    }
    let first = chars[i];
    if !is_zh_filler_char(first) {
        return None;
    }

    // Match 1..=3 repeated filler chars (e.g. `呃`, `呃呃`, `嗯嗯`).
    let mut end = i + 1;
    while end < chars.len() && end - i < 3 && chars[end] == first {
        end += 1;
    }

    let prev = prev_non_ws(out);
    let at_sentence_start = prev.is_none_or(is_sentence_boundary);
    let bounded_before = prev.is_none_or(is_any_punct);
    let next_ch = chars.get(end).copied();

    // `呃` is virtually always a spoken hesitation filler even mid-clause (`不要让呃GPU空转`,
    // `都要呃质量`, `还有呃，其他`); only preserve the medical word `呃逆`.
    if is_zh_unconditional_filler(first) {
        if end - i == 1 && next_ch == Some('逆') {
            return None;
        }
        let after_sep = consume_trailing_clause_sep(chars, end);
        return Some((after_sep, at_sentence_start));
    }

    // `嗯` is also a pure spoken hesitation filler even mid-clause (`如果使用嗯H100`), except
    // inside quotes (`“嗯”`), verbalized onomatopoeia (`嗯了一声`), or standalone replies (`嗯。`,
    // which are preserved by `has_meaningful_content`).
    if first == '嗯' {
        let in_quote = prev.is_some_and(|c| matches!(c, '“' | '「' | '『' | '"' | '\''));
        if !in_quote && next_ch != Some('了') {
            let after_sep = consume_trailing_clause_sep(chars, end);
            return Some((after_sep, at_sentence_start));
        }
        return None;
    }

    // Mid-clause `嗯`/`诶`/`欸` immediately followed by clause punctuation (`想办法去嗯，通过`) is
    // also a hesitation filler and safe to remove; other chars (`啊`, `额`, `唔`) require a
    // boundary before so modal particles (`好啊`), lexical words (`金额`/`额头`), and Cantonese
    // (`唔好`) stay intact.
    if !bounded_before {
        let mid_clause_comma = matches!(first, '嗯' | '诶' | '欸')
            && next_ch.is_some_and(|c| is_clause_punct(c) || c == '.');
        if !mid_clause_comma {
            return None;
        }
        let after_sep = consume_trailing_clause_sep(chars, end);
        return Some((after_sep, at_sentence_start));
    }

    let bounded_after = match next_ch {
        None => true,
        Some(c) if c.is_whitespace() || is_any_punct(c) => true,
        // Pure hesitation chars (`唔`/`诶`/`欸`) after punctuation/start are safe even when ASR
        // omits the following comma (`"怎么样？诶我觉得可以"`).
        Some(_) => is_zh_pure_hesitation(first),
    };
    if !bounded_after {
        return None;
    }

    let after_sep = consume_trailing_clause_sep(chars, end);
    Some((after_sep, at_sentence_start))
}

fn is_en_filler_word(lower: &str, has_punct_neighbor: bool) -> bool {
    match lower {
        "um" | "uh" | "ah" | "erm" | "uhm" => true,
        "er" => has_punct_neighbor,
        _ => {
            let bytes = lower.as_bytes();
            if bytes.len() < 3 {
                return false;
            }
            let all_rest = |ch: u8| bytes[1..].iter().all(|&b| b == ch);
            (bytes[0] == b'u' && (all_rest(b'm') || all_rest(b'h')))
                || (bytes[0] == b'a' && all_rest(b'h'))
                || (bytes[0] == b'h' && all_rest(b'm'))
        }
    }
}

fn try_match_en_filler(chars: &[char], i: usize, out: &[char]) -> Option<(usize, bool)> {
    if !chars[i].is_ascii_alphabetic() {
        return None;
    }
    // Must begin at word boundary (start, whitespace, or punctuation; not inside hyphenated words).
    if let Some(&prev_raw) = out.last()
        && (prev_raw.is_ascii_alphanumeric() || prev_raw == '-' || prev_raw == '\'')
    {
        return None;
    }

    let mut end = i;
    while end < chars.len() && chars[end].is_ascii_alphabetic() {
        end += 1;
    }
    // Reject words followed by hyphen/apostrophe/alnum (e.g. `uh-huh`, `um's`, `ah2`).
    if let Some(&after) = chars.get(end)
        && (after.is_ascii_alphanumeric() || after == '-' || after == '\'')
    {
        return None;
    }

    let lower: String = chars[i..end].iter().map(char::to_ascii_lowercase).collect();
    let prev = prev_non_ws(out);
    let next_non_ws = chars[end..].iter().copied().find(|c| !c.is_whitespace());
    let has_punct_neighbor = prev.is_none_or(is_any_punct) || next_non_ws.is_none_or(is_any_punct);
    if !is_en_filler_word(&lower, has_punct_neighbor) {
        return None;
    }

    let at_sentence_start = prev.is_none_or(is_sentence_boundary);
    let mut after_sep = consume_trailing_clause_sep(chars, end);
    // If preceded by a space and followed by another space/word, consume one extra space so we
    // don't leave double spaces.
    if out.last().is_some_and(|c| c.is_whitespace()) {
        while after_sep < chars.len() && chars[after_sep].is_whitespace() {
            after_sep += 1;
        }
    }
    Some((after_sep, at_sentence_start))
}

fn tidy_punctuation(chars: &[char]) -> String {
    let mut res: Vec<char> = Vec::with_capacity(chars.len());
    for (idx, &ch) in chars.iter().enumerate() {
        let prec = punct_precedence(ch);
        // Drop leading whitespace or dangling punctuation at start of string.
        if res.is_empty() && (ch.is_whitespace() || is_clause_punct(ch) || prec > 0) {
            continue;
        }
        // Collapse repeated ASCII spaces.
        if ch.is_whitespace() && res.last().is_some_and(|c| c.is_whitespace()) {
            continue;
        }
        // Preserve intentional ASCII ellipsis (`...`) while still unifying all other adjacent
        // punctuation marks under the strict `punct_precedence` lattice.
        let is_ascii_ellipsis_dot =
            ch == '.' && (chars.get(idx + 1) == Some(&'.') || (idx >= 1 && chars[idx - 1] == '.'));
        if prec > 0 && !is_ascii_ellipsis_dot {
            while res.last().is_some_and(|c| c.is_whitespace()) {
                res.pop();
            }
            if res.is_empty() {
                continue;
            }
            if let Some(&prev) = res.last() {
                let prev_prec = punct_precedence(prev);
                if prev_prec > 0 {
                    if prec > prev_prec {
                        res.pop();
                        res.push(ch);
                    }
                    continue;
                }
                if is_clause_punct(prev) && prec >= 2 {
                    res.pop();
                    res.push(ch);
                    continue;
                }
            }
            res.push(ch);
            continue;
        }
        // Collapse duplicate non-lattice clause punctuation (`……`, `——` stay; spaces stripped).
        if is_clause_punct(ch) {
            while res.last().is_some_and(|c| c.is_whitespace()) {
                res.pop();
            }
            if res.last().is_some_and(|&c| is_any_punct(c)) {
                continue;
            }
        }
        res.push(ch);
    }

    while res
        .last()
        .is_some_and(|&c| c.is_whitespace() || is_clause_punct(c))
    {
        res.pop();
    }

    res.into_iter().collect()
}

fn has_meaningful_content(s: &str) -> bool {
    s.chars().any(|c| !c.is_whitespace() && !is_any_punct(c))
}

/// Unified Stage-B Class-A deterministic Inverse Text Normalization (ITN) (`< 0.1 ms`).
///
/// Delegates to the single-source-of-truth [`chime_rewrite::normalize_structured_numeric_itn`]
/// permanent systems engine (Primitive 1 structured notation + Primitive 2 canonical multi-digit
/// Chinese numerals), while leaving context-dependent single-digit prose and semantic repairs to
/// Pass 2 (`Rewrite-LoRA` + `numeric_guard`).
#[must_use]
pub(crate) fn normalize_bilingual_technical_itn(input: &str) -> String {
    chime_rewrite::normalize_structured_numeric_itn(input)
}

// ============================================================================
// Stage C: Script Punctuation, Spacing & Streaming Chunk Boundary Normalization
// ============================================================================

#[inline]
const fn is_cjk_hanzi(c: char) -> bool {
    matches!(c, '\u{4E00}'..='\u{9FFF}' | '\u{3400}'..='\u{4DBF}')
}

#[inline]
const fn cjk_punct_collapse_tier(ch: char) -> u8 {
    match ch {
        '？' | '！' => 3,
        '。' => 2,
        '，' | '、' | '；' => 1,
        _ => 0,
    }
}

/// `[PERMANENT SYSTEMS LAYER]`
/// Removes accidental single spaces inserted between adjacent CJK characters while keeping
/// ASCII-word spacing intact.
#[must_use]
pub(crate) fn strip_cjk_inter_char_spaces(input: &str) -> String {
    let chars: Vec<char> = input.chars().collect();
    let n = chars.len();
    let mut out = String::with_capacity(input.len());
    for i in 0..n {
        if chars[i] == ' '
            && i > 0
            && i + 1 < n
            && is_cjk_hanzi(chars[i - 1])
            && is_cjk_hanzi(chars[i + 1])
        {
            continue;
        }
        out.push(chars[i]);
    }
    out
}

/// `[PERMANENT SYSTEMS LAYER]`
/// Single-pass `O(n)` algebraic collapse of impossible adjacent CJK punctuation pairs
/// (`，？` -> `？`, `，。` -> `。`, `。，` -> `。`, `？。` -> `？`, `，，` -> `，`, `。。` -> `。`)
/// while preserving `……`, `——`, `？！`, `！？`, and closing quotes (`”。`, `”？`).
#[must_use]
pub(crate) fn collapse_impossible_double_punctuation(text: &str) -> Cow<'_, str> {
    let mut prev_tier = 0u8;
    let mut prev_ch = '\0';
    let mut needs_fix = false;
    for ch in text.chars() {
        let tier = cjk_punct_collapse_tier(ch);
        if tier > 0 && prev_tier > 0 && !matches!((prev_ch, ch), ('？', '！') | ('！', '？')) {
            needs_fix = true;
            break;
        }
        prev_tier = tier;
        prev_ch = ch;
    }
    if !needs_fix {
        return Cow::Borrowed(text);
    }

    let mut out: Vec<char> = Vec::with_capacity(text.len());
    for ch in text.chars() {
        let tier = cjk_punct_collapse_tier(ch);
        if tier > 0
            && let Some(&prev) = out.last()
        {
            let p_tier = cjk_punct_collapse_tier(prev);
            if p_tier > 0 && !matches!((prev, ch), ('？', '！') | ('！', '？')) {
                if tier > p_tier {
                    out.pop();
                    out.push(ch);
                }
                continue;
            }
        }
        out.push(ch);
    }
    Cow::Owned(out.into_iter().collect())
}

/// `[PERMANENT SYSTEMS LAYER]`
/// When streaming long-utterance roll splits an audio chunk mid-sentence, Qwen3-ASR often appends
/// a synthetic period (`。`) on incomplete phrase modifiers (`我其实并不。`) or trailing
/// conjunctions (`但是。` -> `但是，`) so the next chunk stitches seamlessly.
#[must_use]
pub(crate) fn strip_rolling_chunk_mid_phrase_period(text: &str) -> String {
    const TRAILING_CONJUNCTIONS: &[&str] = &[
        "但是",
        "而且",
        "不过",
        "因为",
        "所以",
        "如果",
        "虽然",
        "或者",
        "包括",
        "并且",
        "以及",
        "然后",
        "同时",
        "就是",
        "尤其是",
        "比如",
        "例如",
    ];
    const INCOMPLETE_MODIFIERS: &[char] = &[
        '的', '地', '得', '不', '很', '更', '最', '款', '个', '种', '把', '被', '将', '和', '与',
        '跟', '从', '在', '对', '让', '给', '向', '用', '按', '为', '于', '这', '那',
    ];
    let trimmed = text.trim();
    let Some(stem) = trimmed.strip_suffix('。') else {
        return trimmed.to_string();
    };
    if TRAILING_CONJUNCTIONS.iter().any(|c| stem.ends_with(c)) {
        return format!("{stem}，");
    }
    if stem
        .chars()
        .last()
        .is_some_and(|c| INCOMPLETE_MODIFIERS.contains(&c))
    {
        return stem.to_string();
    }
    trimmed.to_string()
}

/// `[PERMANENT SYSTEMS LAYER]`
/// Strips standalone or CJK-adjacent English hesitation fillers (`um`, `uh`, `erm`, `uhm`)
/// without touching real English words or hyphenated tokens.
#[must_use]
pub(crate) fn strip_residual_en_hesitations(text: &str) -> String {
    if !text.bytes().any(|b| b.is_ascii_alphabetic()) {
        return text.to_string();
    }
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut out: Vec<char> = Vec::with_capacity(n);
    let mut i = 0usize;
    let mut changed = false;

    while i < n {
        if chars[i].is_ascii_alphabetic() {
            let prev_is_ascii_word = out
                .last()
                .is_some_and(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '\''));
            let mut end = i;
            while end < n && chars[end].is_ascii_alphabetic() {
                end += 1;
            }
            let next_is_ascii_word = chars
                .get(end)
                .is_some_and(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '\''));
            if !prev_is_ascii_word && !next_is_ascii_word {
                let lower: String = chars[i..end].iter().map(char::to_ascii_lowercase).collect();
                let is_pure_en_filler = matches!(lower.as_str(), "um" | "uh" | "erm" | "uhm");
                let has_clause_sep_after = chars
                    .get(end)
                    .is_some_and(|c| matches!(c, ',' | '，' | '、' | ' '));
                let prev_is_cjk_or_punct = out.last().is_none_or(|&c| {
                    !c.is_ascii()
                        || c.is_whitespace()
                        || matches!(c, ',' | '.' | '!' | '?' | ';' | ':')
                });
                if is_pure_en_filler && prev_is_cjk_or_punct && (has_clause_sep_after || end == n) {
                    changed = true;
                    let mut next = end;
                    while next < n && matches!(chars[next], ',' | '，' | '、') {
                        next += 1;
                    }
                    if out.last().is_some_and(|c| c.is_whitespace()) {
                        while next < n && chars[next].is_whitespace() {
                            next += 1;
                        }
                    }
                    i = next;
                    continue;
                }
            }
            out.extend_from_slice(&chars[i..end]);
            i = end;
            continue;
        }
        out.push(chars[i]);
        i += 1;
    }
    if changed {
        out.into_iter().collect()
    } else {
        text.to_string()
    }
}

/// `[PERMANENT SYSTEMS LAYER]`
/// Script-consistent punctuation and standard English post-punctuation spacing.
#[must_use]
pub(crate) fn normalize_script_punctuation_and_spacing(input: &str) -> String {
    if input.is_empty() {
        return String::new();
    }
    let has_cjk = input.chars().any(is_cjk_hanzi);
    let mut chars: Vec<char> = input.chars().collect();

    if has_cjk {
        let n = chars.len();
        for i in 1..n.saturating_sub(1) {
            if !matches!(chars[i], '，' | '；' | '、') {
                continue;
            }
            let prev_ascii =
                chars[i - 1].is_ascii_alphanumeric() || matches!(chars[i - 1], '"' | '\'' | ')');
            let next_ascii = chars[i + 1].is_ascii_alphabetic()
                || (chars[i + 1] == ' ' && i + 2 < n && chars[i + 2].is_ascii_alphabetic());
            if !prev_ascii || !next_ascii {
                continue;
            }
            let mut l = i;
            while l > 0 && !is_cjk_hanzi(chars[l - 1]) && !is_sentence_boundary(chars[l - 1]) {
                l -= 1;
            }
            let mut r = i + 1;
            while r < n && !is_cjk_hanzi(chars[r]) && !is_sentence_boundary(chars[r]) {
                r += 1;
            }
            let span: String = chars[l..r].iter().collect();
            let ascii_words = span
                .split(|c: char| !c.is_ascii_alphabetic())
                .filter(|w| !w.is_empty())
                .count();
            if ascii_words >= 3 {
                chars[i] = if chars[i] == '；' { ';' } else { ',' };
            }
        }
    } else if input.chars().any(|c| c.is_ascii_alphabetic()) {
        for ch in &mut chars {
            *ch = match *ch {
                '，' | '、' => ',',
                '。' => '.',
                '？' => '?',
                '！' => '!',
                '；' => ';',
                '：' => ':',
                '“' | '”' => '"',
                '‘' | '’' => '\'',
                '（' => '(',
                '）' => ')',
                other => other,
            };
        }
    }

    let mut out = String::with_capacity(input.len() + 16);
    let n = chars.len();
    for i in 0..n {
        let ch = chars[i];
        out.push(ch);
        if i + 1 >= n {
            continue;
        }
        let nxt = chars[i + 1];
        if matches!(ch, ',' | '?' | '!' | ';') && nxt.is_ascii_alphabetic() {
            out.push(' ');
        } else if ch == '.' && nxt.is_ascii_alphanumeric() {
            let is_dotted_abbrev = i >= 3
                && chars[i - 1].is_ascii_alphabetic()
                && chars[i - 2] == '.'
                && chars[i - 3].is_ascii_alphabetic()
                && (i == 3 || !chars[i - 4].is_ascii_alphanumeric())
                && !(i + 2 < n && chars[i + 2] == '.');
            if is_dotted_abbrev && nxt.is_ascii_alphabetic() {
                out.push(' ');
            } else if nxt.is_ascii_uppercase() {
                let next_is_title_word = i + 2 < n && chars[i + 2].is_ascii_lowercase();
                let prev_is_closing = i > 0 && matches!(chars[i - 1], '"' | '\'' | ')');
                let prev_word_len = (0..i)
                    .rev()
                    .take_while(|&k| chars[k].is_ascii_alphanumeric())
                    .count();
                if next_is_title_word && (prev_is_closing || prev_word_len >= 2) {
                    out.push(' ');
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{VoiceOutputStyle, clean_transcript, clean_transcript_with_style};

    #[test]
    fn raw_style_preserves_transcript_verbatim() {
        let raw = "呃，这个保持原样。";
        assert_eq!(clean_transcript_with_style(raw, VoiceOutputStyle::Raw), raw);
    }

    #[test]
    fn removes_chinese_hesitation_fillers_reported_in_live_test() {
        let input =
            "Hello，我现在觉得怎么样？呃，这个听写的效果如何？我觉得还可以再更好的improve。";
        assert_eq!(
            clean_transcript(input),
            "Hello，我现在觉得怎么样？这个听写的效果如何？我觉得还可以再更好的improve。"
        );
    }

    #[test]
    fn removes_leading_and_mid_sentence_zh_fillers_cleanly() {
        assert_eq!(clean_transcript("呃，我觉得可以。"), "我觉得可以。");
        assert_eq!(
            clean_transcript("嗯，好的，啊，我们明天见。"),
            "好的，我们明天见。"
        );
        assert_eq!(
            clean_transcript("这个方案，呃，我觉得还需要讨论一下。"),
            "这个方案，我觉得还需要讨论一下。"
        );
        assert_eq!(
            clean_transcript("额……我想一下，呃呃，算了。"),
            "我想一下，算了。"
        );
        assert_eq!(clean_transcript("好的，嗯。"), "好的。");
        assert_eq!(
            clean_transcript("这个怎么样？呃我觉得可以。"),
            "这个怎么样？我觉得可以。"
        );
    }

    #[test]
    fn preserves_modal_particles_real_words_and_single_word_replies() {
        assert_eq!(
            clean_transcript("你好啊！今天天气真好啊。"),
            "你好啊！今天天气真好啊。"
        );
        assert_eq!(
            clean_transcript("他的额头有点烫，金额是100元。"),
            "他的额头有点烫，金额是100元。"
        );
        assert_eq!(clean_transcript("他经常呃逆。"), "他经常呃逆。");
        assert_eq!(clean_transcript("嗯。"), "嗯。");
        assert_eq!(clean_transcript("啊？"), "啊？");
    }

    #[test]
    fn removes_mid_clause_hesitation_fillers_without_preceding_comma() {
        let input = "就是尽量不要让呃GPU空转。那注意每一版的这个训练，都要呃质量要比前一版要好。\
                     你要有一个很好的呃对比的标准。你要去想办法去呃，通过这个Judge去看。还有呃，\
                     其他一些周边的辅助的模型。";
        assert_eq!(
            clean_transcript(input),
            "就是尽量不要让GPU空转。注意每一版的这个训练，都要质量要比前一版要好。\
             你要有一个很好的对比的标准。你要去想办法去通过这个Judge去看。\
             还有其他一些周边的辅助的模型。"
        );
    }

    #[test]
    fn removes_discourse_na_and_normalizes_alphanumeric_codes_from_live_dictation() {
        let input = "可以把P零到P二都先做了，然后，你看一看申请GPU，如果能申请到G四，\
                     最好是G四或者是A一百的话，那就并行的去做P三。那你看一下刚才的这一段语音，\
                     对吧？P零到P二，那这个零和二应该用阿拉伯数字，而不是用中文。这里的这个“那”，\
                     也需要把它，作为filter word，移除掉，是吧？";
        assert_eq!(
            clean_transcript(input),
            "可以把P0到P2都先做了，然后，你看一看申请GPU，如果能申请到G4，最好是G4或者是A100的话，\
             那就并行的去做P3。你看一下刚才的这一段语音，对吧？P0到P2，\
             这个零和二应该用阿拉伯数字，而不是用中文。这里的这个“那”，也需要把它，作为filter \
             word，移除掉，是吧？"
        );
        // Guard against false positives on demonstratives and natural `一` collocations.
        assert_eq!(
            clean_transcript(
                "那么我们多说几句话。那个方案不错，那里也很快。AI一般不会错，UI一个按钮，\
                 GPU一直跑。"
            ),
            "那么我们多说几句话。那个方案不错，那里也很快。AI一般不会错，UI一个按钮，GPU一直跑。"
        );
        // Mid-clause `嗯` without surrounding comma (`如果使用嗯H100`), preserving `嗯了一声` /
        // `“嗯”`.
        assert_eq!(
            clean_transcript("如果使用嗯H100或者说G5，还是G4，是不是会更效率更快？他嗯了一声。"),
            "如果使用H100或者说G5，还是G4，是不是会更效率更快？他嗯了一声。"
        );
    }

    #[test]
    fn removes_english_hesitation_fillers_and_fixes_capitalization() {
        assert_eq!(
            clean_transcript("Um, I think, uh, we can ship this. Ah, let's check."),
            "I think, we can ship this. Let's check."
        );
        assert_eq!(
            clean_transcript("Uh... what about umbrella and ahead?"),
            "What about umbrella and ahead?"
        );
        assert_eq!(
            clean_transcript("I have a car and an apple, uh-huh."),
            "I have a car and an apple, uh-huh."
        );
    }

    #[test]
    fn converts_spoken_versions_and_decimals_while_preserving_clock_times() {
        assert_eq!(
            clean_transcript(
                "这样可以出一个零点一九点一的版本。我看到了一个问题，就是零点一九点一。"
            ),
            "这样可以出一个0.19.1的版本。我看到了一个问题，就是0.19.1。"
        );
        assert_eq!(
            clean_transcript(
                "Qwen3 ASR零点六B模型，速度提升了两点五倍，只需零点三秒，占用约一点八GB。"
            ),
            "Qwen3 ASR0.6B模型，速度提升了2.5倍，只需0.3秒，占用约1.8GB。"
        );
        assert_eq!(
            clean_transcript(
                "今天下午三点半，明天早上八点十五出发，现在两点钟，零点十五分到了，他有一点累。"
            ),
            "今天下午三点半，明天早上八点十五出发，现在两点钟，零点十五分到了，他有一点累。"
        );
    }

    #[test]
    fn tidy_punctuation_enforces_precedence_lattice() {
        assert_eq!(
            clean_transcript("未来怎么办？呃，我觉得应该存下来。"),
            "未来怎么办？我觉得应该存下来。"
        );
        assert_eq!(clean_transcript("好的，呃。"), "好的。");
        assert_eq!(clean_transcript("是吗？。"), "是吗？");
        assert_eq!(clean_transcript("真的吗！？"), "真的吗！");
        assert_eq!(clean_transcript("等等...好吧。"), "等等...好吧。");
    }

    #[test]
    fn stage_c_double_punct_collapse_and_rolling_chunk_period_work() {
        assert_eq!(
            super::collapse_impossible_double_punctuation("真的吗，？"),
            "真的吗？"
        );
        assert_eq!(
            super::collapse_impossible_double_punctuation("真的吗？。"),
            "真的吗？"
        );
        assert_eq!(
            super::collapse_impossible_double_punctuation("真的吗？！"),
            "真的吗？！"
        );
        assert_eq!(
            super::collapse_impossible_double_punctuation("他说“行”。"),
            "他说“行”。"
        );
        assert_eq!(
            super::strip_rolling_chunk_mid_phrase_period("我其实并不。"),
            "我其实并不"
        );
        assert_eq!(
            super::strip_rolling_chunk_mid_phrase_period("虽然质量很高，但是。"),
            "虽然质量很高，但是，"
        );
        assert_eq!(
            super::strip_rolling_chunk_mid_phrase_period("这是一个完整的句子。"),
            "这是一个完整的句子。"
        );
        assert_eq!(
            super::normalize_script_punctuation_and_spacing(
                r#"My thoughts of the candidate is a "yes".Although I have a little bit concern on the decisions that you use clickhouse，for the work，they do so"#
            ),
            r#"My thoughts of the candidate is a "yes". Although I have a little bit concern on the decisions that you use clickhouse, for the work, they do so"#
        );
        assert_eq!(
            super::normalize_script_punctuation_and_spacing(
                "let's do a meeting at 3 p.m.tomorrow afternoon, no, at 4 p.m."
            ),
            "let's do a meeting at 3 p.m. tomorrow afternoon, no, at 4 p.m."
        );
        assert_eq!(
            super::strip_cjk_inter_char_spaces(
                "可能 agent 做的 越来 越离谱，但是 你 不 去 follow up 的 话，你 可能 最后 只 能 \
                 盲从。"
            ),
            "可能 agent 做的越来越离谱，但是你不去 follow up 的话，你可能最后只能盲从。"
        );
    }

    #[test]
    fn bilingual_technical_itn_normalizes_specs_and_preserves_prose() {
        assert_eq!(
            super::normalize_bilingual_technical_itn(
                "底层语音模型升级，M5 Pro六十四GB释放实力，三bit五十一K四bit完整一百五十一K词表。"
            ),
            "底层语音模型升级，M5 Pro 64GB释放实力，3-bit 51K 4-bit完整151K词表。"
        );
        assert_eq!(
            super::normalize_bilingual_technical_itn(
                "古希腊的都可以生成四K，准确率百分之九十八点八。"
            ),
            "古希腊的都可以生成4K，准确率98.8%。"
        );
        assert_eq!(
            super::normalize_bilingual_technical_itn(
                "P零、P一都可以做，M五 Pro和H一百也行，A一下B一个不动。"
            ),
            "P0、P1都可以做，M5 Pro和H100也行，A一下B一个不动。"
        );
        assert_eq!(
            super::normalize_bilingual_technical_itn(
                "我们明天下午五点开个小会，看看这两句，从第一性原理出发，one of two people。"
            ),
            "我们明天下午五点开个小会，看看这两句，从第一性原理出发，one of two people。"
        );
    }

    #[test]
    fn spoken_arithmetic_dimensions_itn_handles_exact_chained_mixed_and_guards_idioms() {
        // 1. Exact reproduction (`八乘十四`) + full-sentence + explicit `乘以`.
        assert_eq!(super::normalize_bilingual_technical_itn("八乘十四"), "8×14");
        assert_eq!(
            super::normalize_bilingual_technical_itn("尺寸是八乘十四厘米。"),
            "尺寸是8×14厘米。"
        );
        assert_eq!(
            super::normalize_bilingual_technical_itn("八乘以十四"),
            "8×14"
        );

        // 2. Siblings: single-digit, chained dimensions, large resolutions, decimals, mixed
        //    Arabic/Chinese, and spoken division.
        assert_eq!(super::normalize_bilingual_technical_itn("三乘五"), "3×5");
        assert_eq!(
            super::normalize_bilingual_technical_itn("三乘四乘五"),
            "3×4×5"
        );
        assert_eq!(
            super::normalize_bilingual_technical_itn("分辨率一千九百二十乘一千零八十"),
            "分辨率1920×1080"
        );
        assert_eq!(
            super::normalize_bilingual_technical_itn("三点五乘两点二"),
            "3.5×2.2"
        );
        assert_eq!(super::normalize_bilingual_technical_itn("8乘十四"), "8×14");
        assert_eq!(super::normalize_bilingual_technical_itn("八乘14"), "8×14");
        assert_eq!(
            super::normalize_bilingual_technical_itn("一百除以四等于二十五"),
            "100÷4=25"
        );
        assert_eq!(
            super::normalize_bilingual_technical_itn(
                "三加五等于八，屏幕十六比九，温度零下五度，长八厘米。"
            ),
            "3+5=8，屏幕16:9，温度-5度，长8厘米。"
        );

        // 3. Boundary counter-examples: classical idioms, prose, discounts, brands, and approx
        //    pairs stay intact.
        assert_eq!(
            super::normalize_bilingual_technical_itn("千乘之国"),
            "千乘之国"
        );
        assert_eq!(
            super::normalize_bilingual_technical_itn("千乘万骑"),
            "千乘万骑"
        );
        assert_eq!(
            super::normalize_bilingual_technical_itn("乘坐地铁去机场"),
            "乘坐地铁去机场"
        );
        assert_eq!(
            super::normalize_bilingual_technical_itn("乘风破浪"),
            "乘风破浪"
        );
        assert_eq!(
            super::normalize_bilingual_technical_itn("两三乘四"),
            "两三乘四"
        );
        assert_eq!(
            super::normalize_bilingual_technical_itn("满三百减五十，一加十三手机，五比三大。"),
            "满300减50，一加13手机，五比三大。"
        );

        // 4. Cross-layer: `LightClean` normalizes immediately while `Raw` preserves verbatim text.
        assert_eq!(clean_transcript("八乘十四"), "8×14");
        assert_eq!(
            clean_transcript("十六比九，零下五度，长八厘米"),
            "16:9，-5度，长8厘米"
        );
        assert_eq!(
            clean_transcript_with_style("八乘十四", VoiceOutputStyle::Raw),
            "八乘十四"
        );
        assert_eq!(
            clean_transcript_with_style("十六比九，零下五度", VoiceOutputStyle::Raw),
            "十六比九，零下五度"
        );
        // 5. Pure arithmetic/numeric expressions preserve Chinese punctuation instead of
        //    misclassifying them as pure English (`8×44，3×45。`, never `8×44,3×45.`).
        assert_eq!(
            super::normalize_script_punctuation_and_spacing("8×44，3×45。"),
            "8×44，3×45。"
        );
        assert_eq!(
            super::normalize_script_punctuation_and_spacing("0.19×6.28。"),
            "0.19×6.28。"
        );
        assert_eq!(
            super::normalize_script_punctuation_and_spacing("Hello world，nice。"),
            "Hello world, nice."
        );
    }
}
