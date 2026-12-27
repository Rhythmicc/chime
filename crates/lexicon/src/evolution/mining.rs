//! Implicit edit mining, in-field manual diff extraction, numeral-slot template synthesis,
//! privacy/noise filtering, and cross-lingual acoustic plausibility scoring (`clade:RFC-121`).

use std::collections::HashSet;

use pinyin::ToPinyinMulti;

use super::types::{CROSS_MODAL_WINDOW_MS, MinedImplicitEdit, TimelineEventRecord};

/// Parses a spoken English, Chinese, or Arabic numeral token into its canonical Arabic digit
/// string (`"one"` / `"一"` / `"1"` -> `"1"`, `"two"` / `"二"` / `"两"` / `"2"` -> `"2"`, …).
#[must_use]
pub fn parse_numeral_slot_token(tok: &str) -> Option<String> {
    let trimmed = tok.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.len() <= 3 && trimmed.bytes().all(|b| b.is_ascii_digit()) {
        return Some(trimmed.to_string());
    }
    let lower = trimmed.to_ascii_lowercase();
    let mapped = match lower.as_str() {
        "zero" | "零" | "〇" => "0",
        "one" | "first" | "一" | "壹" => "1",
        "two" | "second" | "二" | "两" | "貳" | "贰" => "2",
        "three" | "third" | "三" | "叁" => "3",
        "four" | "fourth" | "四" => "4",
        "five" | "fifth" | "五" => "5",
        "six" | "sixth" | "六" => "6",
        "seven" | "seventh" | "七" => "7",
        "eight" | "eighth" | "八" => "8",
        "nine" | "ninth" | "九" => "9",
        "ten" | "tenth" | "十" => "10",
        "eleven" | "十一" => "11",
        "twelve" | "十二" => "12",
        _ => return None,
    };
    Some(mapped.to_string())
}

/// Decomposes a `<word><space?><numeral>` phrase (e.g. `"face one"`, `"Face Two"`, `"phase 1"`,
/// `"Face六"`, `"face一"`) into `(word_stem, canonical_digit)`.
#[must_use]
pub fn decompose_word_numeral_phrase(raw: &str) -> Option<(String, String)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let parts: Vec<&str> = trimmed.split_whitespace().collect();
    if parts.len() == 2 {
        let stem = parts[0];
        if (2..=20).contains(&stem.len())
            && stem.bytes().all(|b| b.is_ascii_alphabetic())
            && let Some(num) = parse_numeral_slot_token(parts[1])
        {
            return Some((stem.to_string(), num));
        }
        return None;
    }
    if parts.len() == 1 {
        // Handle attached ASCII+digit (`Face1`, `phase2`) or ASCII+CJK numeral (`Face六`,
        // `face一`).
        let alpha_end = trimmed
            .char_indices()
            .find(|(_, c)| !c.is_ascii_alphabetic())
            .map(|(i, _)| i)?;
        let stem = &trimmed[..alpha_end];
        let tail = &trimmed[alpha_end..];
        if (2..=20).contains(&stem.len())
            && !tail.is_empty()
            && let Some(num) = parse_numeral_slot_token(tail)
        {
            return Some((stem.to_string(), num));
        }
    }
    None
}

/// Returns `true` when `slip_norm` is a generalized numeral-slot confusion template
/// (e.g. `"face <n>"`).
#[must_use]
pub fn is_template_confusion_slip(slip_norm: &str) -> bool {
    slip_norm.ends_with(" <n>") && slip_norm.len() >= 6
}

/// When a verified confusion pair maps `<slip_stem> <num> -> <canon_stem> <num>` with matching
/// numeral value and phonetically plausible stems (e.g. `"face one" -> "phase 1"`,
/// `"Face Two" -> "Phase 2"`, `"Face六" -> "Phase 6"`), synthesizes the generalized slot template
/// `("face <n>", "phase <n>")` that automatically generalizes across all numerals while NEVER
/// matching non-numeric phrases like `"Hugging Face"` or `"Face ID"`.
#[must_use]
pub fn synthesize_numeral_slot_template(
    slip_raw: &str,
    canonical: &str,
) -> Option<(String, String)> {
    let (s_stem, s_num) = decompose_word_numeral_phrase(slip_raw)?;
    let (c_stem, c_num) = decompose_word_numeral_phrase(canonical)?;
    if s_num != c_num || s_stem.eq_ignore_ascii_case(&c_stem) {
        return None;
    }
    if acoustic_plausibility(&s_stem, &c_stem) < 0.55 {
        return None;
    }
    Some((
        format!("{} <n>", s_stem.to_ascii_lowercase()),
        format!("{c_stem} <n>"),
    ))
}

/// Extracts exact, anchored manual user edits `(old_span, new_span)` when the user modifies a
/// recently committed voice utterance `voice_text` directly inside an active text field
/// (`observed_field`, e.g. from `AXValue` or `IMKTextInput.attributedSubstring`).
///
/// Works identically for English typing (`face one -> phase 1`, `face two -> phase 2`), Chinese
/// typing (`受精体 -> 瘦金体`), cursor back-edits, and copy-paste replacements while maintaining
/// near-zero false positives via >= 4-char shared context anchoring.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn extract_in_field_manual_edits(
    voice_text: &str,
    observed_field: &str,
) -> Vec<(String, String)> {
    let v_trim = voice_text.trim();
    let s_trim = observed_field.trim();
    if v_trim.chars().count() < 4 || s_trim.chars().count() < 4 || s_trim.contains(v_trim) {
        return Vec::new();
    }

    let mut edits: Vec<(String, String)> = Vec::new();
    let mut seen: HashSet<(String, String)> = HashSet::new();

    // Split into clause-level chunks so multi-sentence edits anchor tightly.
    let clauses: Vec<&str> = v_trim
        .split(['。', '！', '？', '\n'])
        .map(str::trim)
        .filter(|c| c.chars().count() >= 4)
        .collect();
    let probe_clauses: Vec<&str> = if clauses.is_empty() {
        vec![v_trim]
    } else {
        clauses
    };

    for clause in probe_clauses {
        if s_trim.contains(clause) {
            continue;
        }
        let c_chars: Vec<char> = clause.chars().collect();
        let s_chars: Vec<char> = s_trim.chars().collect();
        if c_chars.len() < 6 || s_chars.len() < 4 {
            continue;
        }
        // Locate a shared 4-char anchor from the start or end of `clause` inside `s_trim`.
        let mut matched_window: Option<&[char]> = None;
        let left_anchor_len = 4.min(c_chars.len());
        let left_anchor = &c_chars[..left_anchor_len];
        if let Some(pos) = find_char_subslice(&s_chars, left_anchor) {
            let max_end = (pos + c_chars.len() + 24).min(s_chars.len());
            // Clamp at the next sentence terminator when scanning a multi-sentence buffer so
            // subsequent sentences (`。然后继续。`) never leak into the edited clause window.
            let clause_end = s_chars[pos + left_anchor_len..max_end]
                .iter()
                .position(|&ch| matches!(ch, '。' | '！' | '？' | '\n'))
                .map_or(max_end, |rel| pos + left_anchor_len + rel);
            // Tighten right end using a 3-char suffix anchor when available.
            let end_idx = if c_chars.len() >= 8 {
                let right_anchor = &c_chars[c_chars.len() - 3..];
                find_char_subslice(&s_chars[pos + left_anchor_len..clause_end], right_anchor)
                    .map_or(clause_end, |rel| pos + left_anchor_len + rel + 3)
            } else {
                clause_end
            };
            matched_window = Some(&s_chars[pos..end_idx]);
        } else if c_chars.len() >= 8 {
            let right_anchor = &c_chars[c_chars.len() - 4..];
            if let Some(rpos) = find_char_subslice(&s_chars, right_anchor) {
                let start_idx = rpos.saturating_sub(c_chars.len() + 16);
                matched_window = Some(&s_chars[start_idx..rpos + 4]);
            }
        }

        let Some(win_chars) = matched_window else {
            continue;
        };
        let win_str: String = win_chars.iter().collect();
        for (old_span, new_span) in extract_multi_span_diffs(clause, &win_str) {
            // Block mid-backspace transient prefix truncations (`fly -> fl`, `record -> rec`) so
            // 2-second AX polling never logs half-deleted words while the user is still typing.
            if old_span.is_ascii()
                && new_span.is_ascii()
                && new_span.len() < old_span.len()
                && new_span.len() <= 3
                && old_span
                    .to_ascii_lowercase()
                    .starts_with(&new_span.to_ascii_lowercase())
            {
                continue;
            }
            if !is_safe_confusion_pair(&old_span, &new_span) {
                continue;
            }
            let plausible = pair_passes_structural_plausibility(&old_span, &new_span)
                || synthesize_numeral_slot_template(&old_span, &new_span).is_some();
            if !plausible {
                continue;
            }
            let key = (normalize_confusion_slip(&old_span), new_span.clone());
            if seen.insert(key) {
                edits.push((old_span, new_span));
            }
        }
    }
    edits
}

fn find_char_subslice(haystack: &[char], needle: &[char]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Tokenizes a mixed CJK/English string into atomic tokens (each CJK char or ASCII word/number)
/// for multi-span minimal diffing (`"face one, face two"` vs `"phase 1, phase 2"`).
fn tokenize_for_diff(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur_ascii = String::new();
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            cur_ascii.push(ch);
        } else {
            if !cur_ascii.is_empty() {
                out.push(std::mem::take(&mut cur_ascii));
            }
            if is_cjk_han(ch) {
                out.push(ch.to_string());
            }
        }
    }
    if !cur_ascii.is_empty() {
        out.push(cur_ascii);
    }
    out
}

fn join_diff_tokens(tokens: &[String]) -> String {
    let mut out = String::new();
    for tok in tokens {
        if !out.is_empty()
            && out
                .bytes()
                .last()
                .is_some_and(|b| b.is_ascii_alphanumeric())
            && tok
                .bytes()
                .next()
                .is_some_and(|b| b.is_ascii_alphanumeric())
        {
            out.push(' ');
        }
        out.push_str(tok);
    }
    out
}

/// Computes token-level LCS alignment between `old_text` and `new_text` and emits all concise
/// differing spans (`1..=3` tokens on each side, e.g. `("face one", "phase 1")` AND
/// `("face two", "phase 2")` from the same sentence).
fn extract_multi_span_diffs(old_text: &str, new_text: &str) -> Vec<(String, String)> {
    let old_toks = tokenize_for_diff(old_text);
    let new_toks = tokenize_for_diff(new_text);
    let old_len = old_toks.len();
    let new_len = new_toks.len();
    if old_len == 0 || new_len == 0 || old_len > 96 || new_len > 96 {
        return Vec::new();
    }

    // Standard DP LCS table.
    let mut dp = vec![vec![0u16; new_len + 1]; old_len + 1];
    for i in (0..old_len).rev() {
        for j in (0..new_len).rev() {
            dp[i][j] = if old_toks[i] == new_toks[j] {
                dp[i + 1][j + 1] + 1
            } else {
                dp[i + 1][j].max(dp[i][j + 1])
            };
        }
    }
    // Require substantial shared sentence overlap (>= 50% of shorter side) so we only diff
    // genuine in-place edits, never two unrelated sentences.
    let lcs_len = usize::from(dp[0][0]);
    if lcs_len < 3 || lcs_len * 2 < old_len.min(new_len) {
        return Vec::new();
    }

    let mut spans = Vec::new();
    let mut i = 0usize;
    let mut j = 0usize;
    while i < old_len && j < new_len {
        if old_toks[i] == new_toks[j] {
            i += 1;
            j += 1;
            continue;
        }
        let i0 = i;
        let j0 = j;
        if dp[i][j] == 0 {
            // Trailing edit at the very end of the sentence (`...出现 face one, face two` ->
            // `...出现 phase 1, phase 2`): consume both remaining tails together.
            i = old_len;
            j = new_len;
        } else {
            while i < old_len && j < new_len && old_toks[i] != new_toks[j] {
                if dp[i + 1][j] == dp[i][j] {
                    i += 1;
                } else if dp[i][j + 1] == dp[i][j] {
                    j += 1;
                } else {
                    i += 1;
                    j += 1;
                }
            }
        }
        let old_slice = &old_toks[i0..i];
        let new_slice = &new_toks[j0..j];
        if !old_slice.is_empty()
            && !new_slice.is_empty()
            && old_slice.len() <= 3
            && new_slice.len() <= 3
        {
            let old_s = join_diff_tokens(old_slice);
            let new_s = join_diff_tokens(new_slice);
            if old_s != new_s {
                spans.push((old_s, new_s));
            }
        }
        // Special case: user edited `"face one face two"` -> `"phase 1 phase 2"` (4 tokens
        // back-to-back).
        else if old_slice.len() == 4 && new_slice.len() == 4 {
            for chunk_idx in [0usize, 2usize] {
                let old_s = join_diff_tokens(&old_slice[chunk_idx..chunk_idx + 2]);
                let new_s = join_diff_tokens(&new_slice[chunk_idx..chunk_idx + 2]);
                if old_s != new_s {
                    spans.push((old_s, new_s));
                }
            }
        }
    }
    spans
}

/// Normalizes a slip token/phrase into its canonical confusion-map lookup key.
#[must_use]
pub fn normalize_confusion_slip(raw: &str) -> String {
    let trimmed = raw.trim().trim_matches(|c: char| {
        matches!(
            c,
            '"' | '\''
                | '“'
                | '”'
                | '‘'
                | '’'
                | '.'
                | ','
                | '!'
                | '?'
                | ';'
                | ':'
                | '，'
                | '。'
                | '！'
                | '？'
                | '；'
                | '：'
                | '、'
                | '('
                | ')'
                | '（'
                | '）'
                | '['
                | ']'
                | '【'
                | '】'
        )
    });
    let mut out = String::with_capacity(trimmed.len());
    let mut prev_space = false;
    for ch in trimmed.chars() {
        if ch.is_whitespace() {
            if !prev_space && !out.is_empty() {
                out.push(' ');
                prev_space = true;
            }
        } else {
            prev_space = false;
            if ch.is_ascii() {
                out.push(ch.to_ascii_lowercase());
            } else {
                out.push(ch);
            }
        }
    }
    out.trim_end().to_string()
}

/// Returns `true` if `ch` is a CJK Unified Ideograph.
#[must_use]
pub fn is_cjk_han(ch: char) -> bool {
    matches!(ch, '\u{4E00}'..='\u{9FFF}' | '\u{3400}'..='\u{4DBF}')
}

/// Returns `true` when `text` looks like a secret, credential, URL, file path, or long numeric
/// identifier that must NEVER enter local personalization or training.
#[must_use]
pub fn contains_sensitive_or_noise_pattern(text: &str) -> bool {
    let t = text.trim();
    if t.is_empty() {
        return true;
    }
    let lower = t.to_ascii_lowercase();
    for prefix in [
        "sk-",
        "sk_live_",
        "sk_test_",
        "rk_live_",
        "rk_test_",
        "whsec_",
        "ghp_",
        "gho_",
        "ghu_",
        "ghs_",
        "ghr_",
        "github_pat_",
        "akia",
        "aiza",
        "xoxb-",
        "xoxp-",
        "xoxa-",
        "xoxr-",
        "bearer ",
        "-----begin ",
        "http://",
        "https://",
        "postgres://",
        "postgresql://",
        "mysql://",
        "mongodb://",
        "mongodb+srv://",
        "redis://",
        "rediss://",
        "amqp://",
        "ssh-rsa",
        "ssh-ed25519",
        "/users/",
        "/tmp/",
        "~/",
    ] {
        if lower.contains(prefix) {
            return true;
        }
    }
    // Reject AWS temporary access key IDs (`ASIA` + 16 uppercase alphanumeric chars) without
    // false-positiving on the ordinary proper noun `"Asia"`.
    if let Some(pos) = t.find("ASIA") {
        let rest = &t[pos + 4..];
        if rest.len() >= 16
            && rest
                .as_bytes()
                .iter()
                .take(16)
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
        {
            return true;
        }
    }
    // Reject JWT bearer tokens (`eyJ<hdr>.<payload>.<sig>`).
    if let Some(pos) = t.find("eyJ") {
        let tok = t[pos..].split_whitespace().next().unwrap_or("");
        let mut parts = tok.split('.');
        if tok.len() >= 24
            && let (Some(p1), Some(p2), Some(p3), None) =
                (parts.next(), parts.next(), parts.next(), parts.next())
            && !p1.is_empty()
            && !p2.is_empty()
            && !p3.is_empty()
            && [p1, p2, p3].iter().all(|p| {
                p.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'='))
            })
        {
            return true;
        }
    }
    if t.contains('@') && t.contains('.') && !t.contains(' ') {
        return true;
    }
    // Reject 6+ consecutive digits (OTP / phone / credit card / ID).
    let mut digit_run = 0usize;
    for ch in t.chars() {
        if ch.is_ascii_digit() {
            digit_run += 1;
            if digit_run >= 6 {
                return true;
            }
        } else {
            digit_run = 0;
        }
    }
    // Reject 7+ char hex hashes (`28e05dc`, `f068aaf`).
    t.len() >= 7
        && t.bytes().all(|b| b.is_ascii_hexdigit())
        && t.bytes().any(|b| b.is_ascii_digit())
        && t.bytes().any(|b| b.is_ascii_alphabetic())
}

/// Returns `true` if `(slip_raw, canonical)` is a safe, non-sensitive, non-trivial confusion pair.
#[must_use]
pub fn is_safe_confusion_pair(slip_raw: &str, canonical: &str) -> bool {
    const STOP_SLIPS: &[&str] = &[
        "的", "了", "是", "在", "我", "你", "他", "她", "它", "这", "那", "有", "没", "就", "都",
        "和", "与", "很", "会", "能", "啊", "呃", "嗯", "哦", "吧", "呢", "吗", "a", "i", "an",
        "the", "and", "or", "to", "of", "in", "on", "at", "is", "it", "be", "we", "he", "no", "ok",
        "yes", "for", "not", "but",
    ];
    let slip_norm = normalize_confusion_slip(slip_raw);
    let canon = canonical.trim();
    if slip_norm.is_empty() || canon.is_empty() {
        return false;
    }
    if slip_raw.trim() == canon {
        return false;
    }
    if contains_sensitive_or_noise_pattern(&slip_norm) || contains_sensitive_or_noise_pattern(canon)
    {
        return false;
    }
    let slip_chars = slip_norm.chars().count();
    let canon_chars = canon.chars().count();
    if !(2..=24).contains(&slip_chars) || !(2..=32).contains(&canon_chars) {
        return false;
    }
    if STOP_SLIPS.contains(&slip_norm.as_str()) {
        return false;
    }
    // Reject truncated 2-letter lowercase ASCII fragments (`fly -> fl`), matching
    // `migrate_pingpong_overrides_once` while preserving 2-letter uppercase acronyms (`AI`/`UI`).
    if canon.len() <= 2
        && canon.bytes().all(|b| b.is_ascii_lowercase())
        && slip_norm.len() >= 3
        && slip_norm.bytes().all(|b| b.is_ascii_lowercase())
    {
        return false;
    }
    // Reject pure digits / punctuation.
    if !slip_norm
        .chars()
        .any(|c| c.is_ascii_alphabetic() || is_cjk_han(c))
        || !canon
            .chars()
            .any(|c| c.is_ascii_alphabetic() || is_cjk_han(c))
    {
        return false;
    }
    true
}

/// Computes ASCII Levenshtein edit distance on short normalized strings.
#[must_use]
pub fn ascii_levenshtein(a: &str, b: &str) -> usize {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab.is_empty() {
        return bb.len();
    }
    if bb.is_empty() {
        return ab.len();
    }
    let mut prev: Vec<usize> = (0..=bb.len()).collect();
    let mut curr = vec![0usize; bb.len() + 1];
    for (i, &ca) in ab.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in bb.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[bb.len()]
}

fn cjk_to_plain_pinyin_concat(s: &str) -> String {
    let mut out = String::new();
    for ch in s.chars() {
        if is_cjk_han(ch) {
            if let Some(py) = ch
                .to_pinyin_multi()
                .and_then(|m| m.into_iter().next())
                .map(pinyin::Pinyin::plain)
            {
                out.push_str(py);
            }
        } else if ch.is_ascii_alphabetic() {
            out.push(ch.to_ascii_lowercase());
        }
    }
    out
}

fn phonetic_consonant_skeleton(ascii_lower: &str) -> String {
    let mut folded = String::with_capacity(ascii_lower.len());
    let bytes = ascii_lower.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if !b.is_ascii_alphabetic() {
            i += 1;
            continue;
        }
        // Fold digraphs & voicing pairs (`ph->f`, `ch/sh/zh/j/q->c`, `c/k/g/q->k`, `b/p->p`,
        // `d/t->t`, `v/f/w->f`, `l/r/n->l`, `s/z/x->s`).
        let mapped = if b == b'p' && bytes.get(i + 1) == Some(&b'h') {
            i += 1;
            b'f'
        } else if matches!(b, b'a' | b'e' | b'i' | b'o' | b'u' | b'y' | b'h') {
            i += 1;
            continue;
        } else {
            match b {
                b'b' | b'p' => b'p',
                b'd' | b't' => b't',
                b'c' | b'k' | b'g' | b'q' | b'j' => b'k',
                b'f' | b'v' | b'w' => b'f',
                b's' | b'z' | b'x' => b's',
                b'l' | b'r' | b'n' => b'l',
                other => other,
            }
        };
        if folded.as_bytes().last().copied() != Some(mapped) {
            folded.push(mapped as char);
        }
        i += 1;
    }
    folded
}

/// Estimates acoustic/phonetic plausibility in `[0.0, 1.0]` between a spoken ASR slip and a
/// candidate correction (supports EN->EN, CJK->CJK, CJK->EN transliterations like `哭得->CUDA`,
/// and spaced acronym slips like `F C->RFC` or `LAI->CLI`).
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn acoustic_plausibility(slip: &str, canonical: &str) -> f32 {
    let s_norm = normalize_confusion_slip(slip);
    let c_norm = normalize_confusion_slip(canonical);
    if s_norm.is_empty() || c_norm.is_empty() {
        return 0.0;
    }
    let s_compact: String = s_norm.chars().filter(|c| !c.is_whitespace()).collect();
    let c_compact: String = c_norm.chars().filter(|c| !c.is_whitespace()).collect();
    if s_compact == c_compact {
        return 0.98;
    }

    // 1. Convert both sides to Latin/Pinyin phonetic strings.
    let s_py = cjk_to_plain_pinyin_concat(&s_norm);
    let c_py = cjk_to_plain_pinyin_concat(&c_norm);
    if s_py.is_empty() || c_py.is_empty() {
        return 0.0;
    }
    if s_py == c_py {
        return 0.96;
    }

    // 2. Acronym letter overlap (`F C` vs `RFC`, `LAI` vs `CLI`, `V L L M` vs `vLLM`).
    let canon_is_acronym =
        canonical.len() <= 6 && canonical.bytes().filter(u8::is_ascii_uppercase).count() >= 2;
    if canon_is_acronym && s_compact.is_ascii() && c_compact.is_ascii() {
        let dist = ascii_levenshtein(&s_compact, &c_compact);
        let max_len = s_compact.len().max(c_compact.len()).max(1);
        if dist <= 2 {
            let ratio = 1.0 - (dist as f32 / max_len as f32);
            return (0.55 + 0.40 * ratio).clamp(0.0, 0.95);
        }
    }

    // 3. Consonant-skeleton similarity (catches `Get Up` vs `GitHub`, `Pitoc` vs `PyTorch`, `Qura`
    //    vs `CUDA`, `哭得` (`kude`) vs `CUDA` (`cuda`), `扑打` (`puda`) vs `Python`).
    let s_skel = phonetic_consonant_skeleton(&s_py);
    let c_skel = phonetic_consonant_skeleton(&c_py);
    let skel_score = if !s_skel.is_empty() && !c_skel.is_empty() {
        let dist = ascii_levenshtein(&s_skel, &c_skel);
        let max_l = s_skel.len().max(c_skel.len()).max(1);
        1.0 - (dist as f32 / max_l as f32)
    } else {
        0.0
    };

    // 4. Direct Pinyin/ASCII character similarity.
    let py_dist = ascii_levenshtein(&s_py, &c_py);
    let py_max = s_py.len().max(c_py.len()).max(1);
    let py_min = s_py.len().min(c_py.len()).max(1);
    let len_ratio = py_min as f32 / py_max as f32;
    let py_score = 1.0 - (py_dist as f32 / py_max as f32);

    // 5. Shared onset bonus (`p` in `Pitoc`/`PyTorch`, `k` in `哭得`/`CUDA`, `g` in `Get
    //    Up`/`GitHub`).
    let onset_bonus =
        if !s_skel.is_empty() && !c_skel.is_empty() && s_skel.as_bytes()[0] == c_skel.as_bytes()[0]
        {
            0.15
        } else {
            0.0
        };

    // 6. Rhyme / suffix bonus (`Time` vs `Chime` -> both end with `ime`).
    let rhyme_bonus = if s_py.len() >= 3
        && c_py.len() >= 3
        && s_py.as_bytes()[s_py.len() - 3..] == c_py.as_bytes()[c_py.len() - 3..]
    {
        0.25
    } else {
        0.0
    };

    let raw = (skel_score.max(py_score) + onset_bonus + rhyme_bonus).clamp(0.0, 0.95);
    // Dampen pairs with severe phonetic length mismatch (e.g., 6-char sentence vs single term).
    if len_ratio < 0.55 {
        raw * len_ratio
    } else {
        raw
    }
}

/// Extracts the minimal differing span `(old_span, new_span, left_ctx)` between two strings
/// (used on `voice_repair` / `keyboard_repair` pairs).
#[must_use]
pub fn extract_minimal_diff_span(
    old_text: &str,
    new_text: &str,
) -> Option<(String, String, String)> {
    let old_chars: Vec<char> = old_text.chars().collect();
    let new_chars: Vec<char> = new_text.chars().collect();
    if old_chars == new_chars || old_chars.is_empty() || new_chars.is_empty() {
        return None;
    }

    let mut prefix = 0usize;
    while prefix < old_chars.len()
        && prefix < new_chars.len()
        && old_chars[prefix] == new_chars[prefix]
    {
        prefix += 1;
    }

    let mut suffix = 0usize;
    while suffix + prefix < old_chars.len()
        && suffix + prefix < new_chars.len()
        && old_chars[old_chars.len() - 1 - suffix] == new_chars[new_chars.len() - 1 - suffix]
    {
        suffix += 1;
    }

    // Expand boundaries outward to whole ASCII tokens so we never slice `"GitHub"` into `"it"`.
    while prefix > 0
        && (old_chars[prefix - 1].is_ascii_alphanumeric()
            || new_chars[prefix - 1].is_ascii_alphanumeric())
    {
        prefix -= 1;
    }
    let mut old_end = old_chars.len().saturating_sub(suffix);
    let mut new_end = new_chars.len().saturating_sub(suffix);
    while old_end < old_chars.len() && old_chars[old_end].is_ascii_alphanumeric() {
        old_end += 1;
    }
    while new_end < new_chars.len() && new_chars[new_end].is_ascii_alphanumeric() {
        new_end += 1;
    }

    if prefix >= old_end || prefix >= new_end {
        return None;
    }
    let old_span: String = old_chars[prefix..old_end].iter().collect();
    let new_span: String = new_chars[prefix..new_end].iter().collect();
    let ctx_start = prefix.saturating_sub(16);
    let left_ctx: String = old_chars[ctx_start..prefix].iter().collect();
    Some((
        old_span.trim().to_string(),
        new_span.trim().to_string(),
        left_ctx,
    ))
}

fn split_candidate_spans(text: &str) -> Vec<String> {
    let mut spans = Vec::new();
    let mut cur_ascii = String::new();
    let mut cur_cjk = String::new();
    let mut ascii_words: Vec<String> = Vec::new();

    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            if !cur_cjk.is_empty() {
                spans.push(std::mem::take(&mut cur_cjk));
            }
            cur_ascii.push(ch);
        } else if is_cjk_han(ch) {
            if !cur_ascii.is_empty() {
                let tok = std::mem::take(&mut cur_ascii);
                ascii_words.push(tok.clone());
                spans.push(tok);
            }
            cur_cjk.push(ch);
        } else {
            if !cur_ascii.is_empty() {
                let tok = std::mem::take(&mut cur_ascii);
                ascii_words.push(tok.clone());
                spans.push(tok);
            }
            if !cur_cjk.is_empty() {
                spans.push(std::mem::take(&mut cur_cjk));
            }
            if ch != ' ' && ascii_words.len() >= 2 {
                for w in ascii_words.windows(2) {
                    spans.push(format!("{} {}", w[0], w[1]));
                }
                ascii_words.clear();
            }
        }
    }
    if !cur_ascii.is_empty() {
        let tok = std::mem::take(&mut cur_ascii);
        ascii_words.push(tok.clone());
        spans.push(tok);
    }
    if !cur_cjk.is_empty() {
        spans.push(cur_cjk);
    }
    if ascii_words.len() >= 2 {
        for w in ascii_words.windows(2) {
            spans.push(format!("{} {}", w[0], w[1]));
        }
    }
    // Only extract 2..=3 char CJK substrings from very short CJK utterances (<= 5 chars)
    // so long prose sentences never produce spurious random substring pairings.
    let cjk_chunks: Vec<String> = spans
        .iter()
        .filter(|s| s.chars().all(is_cjk_han))
        .cloned()
        .collect();
    for chunk in cjk_chunks {
        let chars: Vec<char> = chunk.chars().collect();
        if chars.len() > 2 && chars.len() <= 5 {
            for len in 2..=3 {
                for win in chars.windows(len) {
                    spans.push(win.iter().collect());
                }
            }
        }
    }
    spans
}

fn cjk_pair_is_strict_homophone(slip: &str, canonical: &str) -> bool {
    let s_chars = slip.chars().count();
    let c_chars = canonical.chars().count();
    if s_chars != c_chars || !(2..=4).contains(&s_chars) {
        return false;
    }
    let s_py = cjk_to_plain_pinyin_concat(slip);
    let c_py = cjk_to_plain_pinyin_concat(canonical);
    if s_py.is_empty() || c_py.is_empty() {
        return false;
    }
    if s_py.as_bytes()[0] != c_py.as_bytes()[0] {
        return false;
    }
    ascii_levenshtein(&s_py, &c_py) <= 2
}

#[allow(clippy::cast_precision_loss)]
fn pair_passes_structural_plausibility(slip: &str, canonical: &str) -> bool {
    let slip_cjk = slip.chars().all(is_cjk_han);
    let canon_cjk = canonical.chars().all(is_cjk_han);
    if slip_cjk && canon_cjk {
        return cjk_pair_is_strict_homophone(slip, canonical);
    }
    // CJK -> ASCII transliteration (`哭得 -> CUDA`, `扑打 -> Python`): keep slip concise (2..=4
    // chars).
    if slip_cjk && canonical.is_ascii() {
        let s_len = slip.chars().count();
        return (2..=4).contains(&s_len) && acoustic_plausibility(slip, canonical) >= 0.62;
    }
    // ASCII -> ASCII (`F C -> RFC`, `Get Up -> GitHub`, `Pitoc -> PyTorch`, `Time -> Chime`).
    if slip.is_ascii() && canonical.is_ascii() {
        if synthesize_numeral_slot_template(slip, canonical).is_some() {
            return true;
        }
        return acoustic_plausibility(slip, canonical) >= 0.58;
    }
    // Mixed/CJK numeral phrase (`Face六 -> Phase 6`): allow via numeral slot template.
    if synthesize_numeral_slot_template(slip, canonical).is_some() {
        return true;
    }
    // ASCII slip -> pure CJK word (`Claire -> 关于` false positives): require high direct pinyin
    // string similarity without consonant folding.
    if slip.is_ascii() && canon_cjk {
        let s_py = cjk_to_plain_pinyin_concat(slip);
        let c_py = cjk_to_plain_pinyin_concat(canonical);
        let max_l = s_py.len().max(c_py.len()).max(1);
        let sim = 1.0 - (ascii_levenshtein(&s_py, &c_py) as f32 / max_l as f32);
        return sim >= 0.65;
    }
    acoustic_plausibility(slip, canonical) >= 0.68
}

fn looks_like_proper_noun_or_entity(s: &str) -> bool {
    let t = s.trim();
    if t.len() < 2 || t.len() > 32 {
        return false;
    }
    if t.bytes().any(|b| b.is_ascii_uppercase())
        && t.bytes().all(|b| b.is_ascii_graphic() || b == b' ')
    {
        return true;
    }
    if t.chars().all(is_cjk_han) && (2..=5).contains(&t.chars().count()) {
        return true;
    }
    false
}

/// Mines implicit supervision triples from `input_timeline` events (`voice_repair`,
/// `keyboard_repair`, and 60s cross-modal `voice -> keyboard` corrections) plus confirmed
/// `negative_feedback` pairs (`clade:RFC-121` §2.1).
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn mine_implicit_edits(
    events: &[TimelineEventRecord],
    negative_feedback: &[(String, String, String, u32)],
) -> Vec<MinedImplicitEdit> {
    let mut mined = Vec::new();
    let mut seen_dedup: HashSet<(String, String, i64)> = HashSet::new();

    // 1. Gold-standard explicit edits (`user_manual_edit`, `voice_repair`, `keyboard_repair`).
    for ev in events {
        if (ev.modality == "user_manual_edit"
            || ev.modality == "voice_repair"
            || ev.modality == "keyboard_repair")
            && !ev.diff_old.is_empty()
            && !ev.diff_new.is_empty()
        {
            let is_gold_manual = ev.modality == "user_manual_edit";
            let pairs: Vec<(String, String, String)> = if is_gold_manual {
                vec![(ev.diff_old.clone(), ev.diff_new.clone(), String::new())]
            } else {
                extract_minimal_diff_span(&ev.diff_old, &ev.diff_new)
                    .into_iter()
                    .collect()
            };
            for (old_span, new_span, left_ctx) in pairs {
                if !is_safe_confusion_pair(&old_span, &new_span)
                    || !pair_passes_structural_plausibility(&old_span, &new_span)
                {
                    continue;
                }
                let plausibility = acoustic_plausibility(&old_span, &new_span);
                let ts_secs = u64::try_from(ev.created_ms.max(0) / 1000).unwrap_or(0);
                let dedup_key = (
                    normalize_confusion_slip(&old_span),
                    new_span.clone(),
                    ev.created_ms / 60_000,
                );
                if seen_dedup.insert(dedup_key) {
                    let confirm_weight = if is_gold_manual { 2 } else { 1 };
                    mined.push(MinedImplicitEdit {
                        slip: old_span.clone(),
                        canonical: new_span.clone(),
                        app_bundle_id: ev.app_bundle_id.clone(),
                        left_context: left_ctx,
                        source: ev.modality.clone(),
                        timestamp_secs: ts_secs,
                        plausibility: plausibility.max(0.85),
                        confirm_weight,
                    });
                    if let Some((tpl_slip, tpl_canon)) =
                        synthesize_numeral_slot_template(&old_span, &new_span)
                    {
                        mined.push(MinedImplicitEdit {
                            slip: tpl_slip,
                            canonical: tpl_canon,
                            app_bundle_id: ev.app_bundle_id.clone(),
                            left_context: String::new(),
                            source: format!("{}_template", ev.modality),
                            timestamp_secs: ts_secs,
                            plausibility: 0.92,
                            confirm_weight: 2,
                        });
                    }
                }
            }
        }
    }

    // 2. Ultra-strict short cross-modal `voice -> keyboard` alignment (`<= 6` char voice slip
    //    immediately followed within 15 seconds by an ASCII/mixed proper noun like `哭得。 ->
    //    CUDA`). Long multi-clause voice utterances are NEVER heuristically paired against later
    //    sentences (eliminating `github -> 区别` / `clade -> 就出来` false pairs).
    for (idx, ev) in events.iter().enumerate() {
        if ev.modality != "voice" || ev.text.trim().is_empty() {
            continue;
        }
        let voice_clean = ev.text.trim();
        if voice_clean.chars().count() > 8 {
            continue;
        }
        let voice_spans = split_candidate_spans(voice_clean);
        if voice_spans.is_empty() {
            continue;
        }

        for next in events.iter().skip(idx + 1).take(3) {
            let dt = next.created_ms - ev.created_ms;
            if dt < 0 {
                continue;
            }
            if dt > CROSS_MODAL_WINDOW_MS {
                break;
            }
            if (next.modality != "keyboard" && next.modality != "keyboard_en")
                || next.app_bundle_id != ev.app_bundle_id
            {
                continue;
            }
            let kb_text = next.text.trim();
            // Strictly require ASCII/mixed entity canonical (never pair with ordinary CJK prose).
            if kb_text.is_empty()
                || kb_text.chars().count() > 24
                || kb_text.chars().all(is_cjk_han)
                || !looks_like_proper_noun_or_entity(kb_text)
            {
                continue;
            }
            let mut best_span: Option<(String, f32)> = None;
            for span in &voice_spans {
                if !is_safe_confusion_pair(span, kb_text)
                    || !pair_passes_structural_plausibility(span, kb_text)
                {
                    continue;
                }
                let p = acoustic_plausibility(span, kb_text);
                if p >= 0.65 && best_span.as_ref().is_none_or(|(_, cur)| p > *cur) {
                    best_span = Some((span.clone(), p));
                }
            }
            if let Some((slip, plausibility)) = best_span {
                let ts_secs = u64::try_from(next.created_ms.max(0) / 1000).unwrap_or(0);
                let dedup_key = (
                    normalize_confusion_slip(&slip),
                    kb_text.to_string(),
                    next.created_ms / 60_000,
                );
                if seen_dedup.insert(dedup_key) {
                    mined.push(MinedImplicitEdit {
                        slip,
                        canonical: kb_text.to_string(),
                        app_bundle_id: ev.app_bundle_id.clone(),
                        left_context: String::new(),
                        source: "cross_modal_voice_keyboard".to_string(),
                        timestamp_secs: ts_secs,
                        plausibility,
                        confirm_weight: 1,
                    });
                }
            }
        }
    }

    // 3. Repeated `negative_feedback` overrides (`count >= 2`) for entity-grade confusions. Skip
    //    bidirectional ping-pong pairs where both `(A -> B)` and `(B -> A)` exist for the same
    //    reading (context-dependent homophone peers like `同意 ⇄ 统一`, `上线 ⇄ 上限`, `问题 ⇄
    //    文体`, `回复 ⇄ 恢复`).
    for (reading, rejected, preferred, count) in negative_feedback {
        let has_reverse = negative_feedback.iter().any(|(r, rej, pref, c)| {
            r == reading && rej == preferred && pref == rejected && *c > 0
        });
        if !has_reverse
            && *count >= 2
            && is_safe_confusion_pair(rejected, preferred)
            && pair_passes_structural_plausibility(rejected, preferred)
        {
            let p = acoustic_plausibility(rejected, preferred);
            mined.push(MinedImplicitEdit {
                slip: rejected.clone(),
                canonical: preferred.clone(),
                app_bundle_id: String::new(),
                left_context: reading.clone(),
                source: "negative_feedback".to_string(),
                timestamp_secs: 0,
                plausibility: p,
                confirm_weight: 1,
            });
        }
    }

    mined
}
