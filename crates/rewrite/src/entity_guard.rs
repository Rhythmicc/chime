//! Permanent systems-layer entity fidelity & anti-hijack guard for Pass-2 `Rewrite-LoRA` outputs
//! (`clade:RFC-119`).
//!
//! Pure, deterministic, zero-hardcoded-wordlist Neuro-Symbolic verifier mirroring
//! [`crate::numeric_guard`]:
//! 1. **Anti-distractor hijack**: blocks phonetically distant ASCII/alphanumeric substitutions
//!    induced by unrelated `[CTX]` distractors (`Hiku -> H100`, `HiQ -> H100`, `Rapel -> Cargo`,
//!    `Crete -> Cargo`, `social -> SaaS`, `AS Music -> ASMR`) while permitting genuine phonetic
//!    entity repairs (`PITOTCH -> PyTorch`, `Hiku -> Haiku`, `gitup -> GitHub`, `AS Music ->
//!    AceMusic`, `JMLI -> Gemini`).
//! 2. **Anti-over-translation**: preserves mixed-language English words (`run`, `check`, `deploy`,
//!    `social`, `review`, `debug`) when Pass-2 gratuitously translates them into Chinese (`运行`,
//!    `检查`, `社交`).
//! 3. **Anti-casing-downgrade**: never lets Pass-2 downgrade an already capitalized entity
//!    (`Mailflow`, `Chime`, `PyTorch`) into plain lowercase (`mailflow`, `chime`).
//! 4. **Anti-acronym-truncation**: prevents dropping letters when collapsing spaced-letter acronyms
//!    (`I P A -> IP` is repaired to `IPA`).

use crate::numeric_guard::is_zh_numeral_char;

const SELF_REPAIR_CUES: &[&str] = &[
    "不对",
    "不是",
    "说错",
    "搞错",
    "写错",
    "改成",
    "换成",
    "改一下",
    "重说",
    "重来",
    "算了",
    "不用",
    "不要",
    "错了",
    "其实",
    "应该",
];

const EN_REPAIR_CUES: &[&str] = &[
    "no", "wait", "sorry", "actually", "mean", "scratch", "oops", "rather", "instead", "nope",
];

#[derive(Debug, Clone, PartialEq, Eq)]
struct Token {
    text: String,
    is_ascii_word: bool,
    is_space: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum TokenOp {
    Equal(Vec<Token>),
    Replace(Vec<Token>, Vec<Token>),
}

/// Verifies entity fidelity of a Pass-2 `POLISH:` output against the raw Pass-1 `draft` and
/// deterministically reverts distractor hijacks, gratuitous English-to-Chinese translations,
/// canonical-casing downgrades, and truncated spaced acronyms (`clade:RFC-119`).
///
/// Automatically steps aside when `draft` contains an explicit self-repair cue (`不对`, `改成`,
/// `actually`, etc.) so legitimate mid-utterance user corrections are never blocked.
#[must_use]
pub fn verify_and_repair_entity_fidelity(draft: &str, polished: &str) -> String {
    if draft == polished || draft.trim().is_empty() || polished.trim().is_empty() {
        return polished.to_string();
    }
    let draft_no_q = draft.replace("是不是", "").replace("要不要", "");
    if SELF_REPAIR_CUES.iter().any(|cue| draft_no_q.contains(cue)) {
        return polished.to_string();
    }
    let lower_draft = draft.to_ascii_lowercase();
    if lower_draft
        .split(|c: char| !c.is_ascii_alphabetic())
        .any(|w| EN_REPAIR_CUES.contains(&w))
    {
        return polished.to_string();
    }

    let old_toks = tokenize(draft);
    let new_toks = tokenize(polished);
    let ops = merge_space_bridged_replaces(&diff_tokens(&old_toks, &new_toks));

    let mut out = String::with_capacity(polished.len() + 16);
    let mut changed = false;
    for op in ops {
        match op {
            TokenOp::Equal(toks) => {
                for t in toks {
                    out.push_str(&t.text);
                }
            }
            TokenOp::Replace(old_seg, new_seg) => {
                if let Some(repaired) = guard_replace_segment(&old_seg, &new_seg) {
                    out.push_str(&repaired);
                    changed = true;
                } else {
                    for t in new_seg {
                        out.push_str(&t.text);
                    }
                }
            }
        }
    }
    if changed { out } else { polished.to_string() }
}

#[allow(clippy::too_many_lines)]
fn guard_replace_segment(old_seg: &[Token], new_seg: &[Token]) -> Option<String> {
    let old_ascii: Vec<&str> = old_seg
        .iter()
        .filter(|t| t.is_ascii_word)
        .map(|t| t.text.as_str())
        .collect();
    if old_ascii.is_empty() {
        return None;
    }

    let new_ascii: Vec<&str> = new_seg
        .iter()
        .filter(|t| t.is_ascii_word)
        .map(|t| t.text.as_str())
        .collect();
    let old_has_cjk = old_seg.iter().any(|t| t.text.chars().any(is_cjk_han));
    let new_has_cjk = new_seg.iter().any(|t| t.text.chars().any(is_cjk_han));

    // Rule 1: Spaced single-letter acronym truncation (`I P A` -> `IP` => repair to `IPA`).
    if !old_has_cjk
        && old_ascii.len() >= 2
        && old_ascii.len() <= 5
        && old_ascii
            .iter()
            .all(|w| w.len() == 1 && w.bytes().all(|b| b.is_ascii_alphabetic()))
        && new_ascii.len() == 1
        && !new_has_cjk
    {
        let joined_upper: String = old_ascii.iter().map(|w| w.to_ascii_uppercase()).collect();
        let new_upper = new_ascii[0].to_ascii_uppercase();
        if new_upper.len() < joined_upper.len() && joined_upper.starts_with(&new_upper) {
            return Some(rebuild_with_surrounding_spaces(new_seg, &joined_upper));
        }
    }

    // Rule 2: Gratuitous English-to-Chinese translation of a lowercase English word embedded in
    // bilingual speech (`A100 run这个` -> `A100运行这个`, `check一下` -> `检查一下`).
    // Exempts English tokens that are phonetically transliterated into CJK or followed by Chinese
    // numerals being converted to digits.
    if old_ascii.len() == 1
        && !old_has_cjk
        && new_ascii.is_empty()
        && new_has_cjk
        && old_ascii[0].len() >= 2
        && old_ascii[0].bytes().all(|b| b.is_ascii_lowercase())
    {
        let new_cjk_count = new_seg
            .iter()
            .flat_map(|t| t.text.chars())
            .filter(|&c| is_cjk_han(c))
            .count();
        if (1..=3).contains(&new_cjk_count) {
            return Some(rebuild_with_surrounding_spaces(old_seg, old_ascii[0]));
        }
    }

    // Rule 3 & 4: ASCII-to-ASCII entity substitution checks.
    if new_ascii.is_empty() || new_has_cjk {
        return None;
    }

    // Preserve segments where spoken Chinese or English numerals alongside ASCII were converted
    // (`H一百` -> `H100`, `Qwen三` -> `Qwen3`, `Cuben Four` -> `Qwen4`, `四比特` -> `4-bit`).
    let old_has_zh_num = old_seg
        .iter()
        .any(|t| t.text.chars().any(is_zh_numeral_char));
    let old_has_en_num = old_ascii.iter().any(|w| {
        matches!(
            w.to_ascii_lowercase().as_str(),
            "zero"
                | "one"
                | "two"
                | "three"
                | "four"
                | "five"
                | "six"
                | "seven"
                | "eight"
                | "nine"
                | "ten"
        )
    });
    if old_has_zh_num || old_has_en_num {
        return None;
    }

    let old_joined_raw = concat_tokens(old_seg);
    let old_compact: String = old_ascii
        .iter()
        .flat_map(|w| w.chars())
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase())
        .collect();
    let new_compact: String = new_ascii
        .iter()
        .flat_map(|w| w.chars())
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase())
        .collect();

    if old_compact.is_empty() || new_compact.is_empty() {
        return None;
    }

    // Rule 3: Anti-casing-downgrade (`Mailflow` -> `mailflow`, `Chime` -> `chime`).
    if old_compact == new_compact {
        if old_ascii.len() == 1
            && new_ascii.len() == 1
            && casing_rank(old_ascii[0]) > casing_rank(new_ascii[0])
        {
            return Some(rebuild_with_surrounding_spaces(new_seg, old_ascii[0]));
        }
        return None;
    }

    // Rule 4a: Digit injection hijack (`Hiku -> H100`, `HiQ -> H100`): if `new` introduces digits
    // that were completely absent from `old` (and no Chinese numerals existed in `old`), reject!
    let old_has_digit = old_compact.bytes().any(|b| b.is_ascii_digit());
    let new_has_digit = new_compact.bytes().any(|b| b.is_ascii_digit());
    if new_has_digit && !old_has_digit {
        return Some(old_joined_raw);
    }

    // Rule 4b: Multi-word substantive word swallow (`AS Music` -> `ASMR` drops real 5-letter word
    // `Music`, whereas `AS Music` -> `AceMusic` preserves `music` and `fifth icon` -> `favicon`
    // matches `icon` len 4 and preserves length).
    if old_ascii.len() >= 2 && new_ascii.len() == 1 {
        let last_word = old_ascii[old_ascii.len() - 1];
        let last_lower = last_word.to_ascii_lowercase();
        if last_lower.len() >= 5
            && !new_compact.contains(&last_lower)
            && (old_compact.len() >= new_compact.len() + 3
                || !is_phonetically_plausible_ascii_edit(&old_compact, &new_compact))
        {
            return Some(old_joined_raw);
        }
    }

    // Rule 4c: Single-token distractor hijack (`Rapel -> Cargo`, `Crete -> Cargo`,
    // `social -> SaaS`, `JMLI -> YAML`): reject edits whose consonant skeleton or spelling is
    // phonetically incompatible with the spoken draft token.
    // Exempt 2..=4 letter all-uppercase acronyms within edit distance 1 (`IFC -> RFC`).
    let is_close_uppercase_acronym = old_ascii.len() == 1
        && new_ascii.len() == 1
        && (2..=4).contains(&old_ascii[0].len())
        && old_ascii[0].len() == new_ascii[0].len()
        && old_ascii[0].bytes().all(|b| b.is_ascii_uppercase())
        && new_ascii[0].bytes().all(|b| b.is_ascii_uppercase())
        && ascii_edit_distance(&old_compact, &new_compact) <= 1;
    if !old_has_cjk
        && !is_close_uppercase_acronym
        && !is_phonetically_plausible_ascii_edit(&old_compact, &new_compact)
    {
        return Some(old_joined_raw);
    }

    // Rule 4d: Lowercase common English prose word replaced by an uppercase/camel-case acronym
    // that shrinks length by >= 2 chars (`social` -> `SaaS`).
    if old_ascii.len() == 1
        && new_ascii.len() == 1
        && old_ascii[0].len() >= 5
        && old_ascii[0].bytes().all(|b| b.is_ascii_lowercase())
        && casing_rank(new_ascii[0]) >= 3
        && old_compact.len() >= new_compact.len() + 2
        && ascii_edit_distance(&old_compact, &new_compact) >= 3
    {
        return Some(rebuild_with_surrounding_spaces(new_seg, old_ascii[0]));
    }

    None
}

/// Returns `true` when `old_compact` -> `new_compact` is a phonetically plausible ASR error
/// correction (`PITOTCH -> pytorch`, `Hiku -> haiku`, `gitup -> github`, `JMLI -> gemini`,
/// `fifthicon -> favicon`, `asmusic -> acemusic`, `rapel -> repo`, `crete -> crates`) and
/// `false` for unrelated `[CTX]` distractor hijacks (`rapel -> cargo`, `crete -> cargo`,
/// `jmli -> yaml`, `asmusic -> asmr`, `hiku -> h100`).
fn is_phonetically_plausible_ascii_edit(old_compact: &str, new_compact: &str) -> bool {
    let old_alpha: String = old_compact
        .chars()
        .filter(char::is_ascii_alphabetic)
        .collect();
    let new_alpha: String = new_compact
        .chars()
        .filter(char::is_ascii_alphabetic)
        .collect();
    if old_alpha.is_empty() || new_alpha.is_empty() {
        return old_compact == new_compact;
    }

    let old_skel = voicing_fold(&english_phonetic_key(&old_alpha));
    let new_skel = voicing_fold(&english_phonetic_key(&new_alpha));
    if old_skel.is_empty() || new_skel.is_empty() {
        return false;
    }

    let lead_old = old_skel.as_bytes()[0];
    let lead_new = new_skel.as_bytes()[0];
    let lead_compatible = lead_old == lead_new
        || matches!(
            (lead_old.min(lead_new), lead_old.max(lead_new)),
            (b'a', b'e' | b'i')
                | (b'c', b'k' | b's')
                | (b'f', b'h' | b'p' | b'v' | b'w')
                | (b'g', b'j' | b'k')
                | (b'i', b'e' | b'y')
                | (b'j', b's')
                | (b'k', b'q' | b's')
                | (b'l', b'r')
                | (b'm', b'n')
                | (b's', b'x' | b'z')
        );
    if !lead_compatible {
        return false;
    }

    let skel_dist = ascii_edit_distance(&old_skel, &new_skel);
    let char_dist = ascii_edit_distance(&old_alpha, &new_alpha);
    let max_skel_len = old_skel.len().max(new_skel.len());
    let min_alpha_len = old_alpha.len().min(new_alpha.len());

    if skel_dist == 0 {
        return true;
    }
    // Labial confusion (`v/f <-> b/p` in `leave -> lib` where `lf` <-> `lb` share onset `l`).
    if old_skel.len() == 2
        && new_skel.len() == 2
        && old_skel.as_bytes()[0] == new_skel.as_bytes()[0]
        && matches!(
            (
                old_skel.as_bytes()[1].min(new_skel.as_bytes()[1]),
                old_skel.as_bytes()[1].max(new_skel.as_bytes()[1])
            ),
            (b'b', b'f')
        )
    {
        return true;
    }
    if skel_dist == 1 {
        if min_alpha_len <= 5 {
            // Short tokens (`crete` vs `crates`: char_dist=2 OK; `crete` vs `cargo`: char_dist=4
            // NO; `rapel` vs `repo`: char_dist=2 OK; `jmli` vs `gemini`: skel `jml` vs `jmn`,
            // len 4 vs 6 vowel-compressed ASR draft with char_dist=4 OK).
            let max_char_dist = if old_skel.len() >= 3
                && new_skel.len() >= 3
                && old_alpha.len().max(new_alpha.len()) >= 6
                && old_alpha.len() != new_alpha.len()
            {
                4
            } else {
                3
            };
            return char_dist <= max_char_dist
                && (old_skel.len() >= 3 || char_dist <= 2)
                && !(old_alpha.len() == 5 && new_alpha.len() == 5 && char_dist >= 4);
        }
        return char_dist <= 4;
    }
    // Allow skel_dist == 2 only for longer multi-syllable words (`len >= 6`, e.g. `fifthicon` ->
    // `favicon`, `kubernetes` typos) where at least half the skeleton matches.
    skel_dist == 2
        && max_skel_len >= 3
        && old_alpha.len().max(new_alpha.len()) >= 6
        && char_dist <= 5
}

fn tokenize(s: &str) -> Vec<Token> {
    let mut out = Vec::new();
    let chars: Vec<char> = s.chars().collect();
    let n = chars.len();
    let mut i = 0usize;
    while i < n {
        let c = chars[i];
        if c.is_ascii_alphanumeric() {
            let start = i;
            while i < n
                && (chars[i].is_ascii_alphanumeric()
                    || (matches!(chars[i], '-' | '_' | '.')
                        && i + 1 < n
                        && chars[i + 1].is_ascii_alphanumeric()))
            {
                i += 1;
            }
            out.push(Token {
                text: chars[start..i].iter().collect(),
                is_ascii_word: true,
                is_space: false,
            });
        } else if c.is_whitespace() {
            let start = i;
            while i < n && chars[i].is_whitespace() {
                i += 1;
            }
            out.push(Token {
                text: chars[start..i].iter().collect(),
                is_ascii_word: false,
                is_space: true,
            });
        } else {
            out.push(Token {
                text: c.to_string(),
                is_ascii_word: false,
                is_space: false,
            });
            i += 1;
        }
    }
    out
}

#[allow(clippy::many_single_char_names)]
fn diff_tokens(a: &[Token], b: &[Token]) -> Vec<TokenOp> {
    let m = a.len();
    let n = b.len();
    let mut dp = vec![vec![0usize; n + 1]; m + 1];
    for i in (0..m).rev() {
        for j in (0..n).rev() {
            dp[i][j] = if a[i] == b[j] {
                dp[i + 1][j + 1] + 1
            } else {
                dp[i + 1][j].max(dp[i][j + 1])
            };
        }
    }

    let mut ops: Vec<TokenOp> = Vec::new();
    let mut i = 0usize;
    let mut j = 0usize;
    let mut eq_buf: Vec<Token> = Vec::new();
    let mut old_buf: Vec<Token> = Vec::new();
    let mut new_buf: Vec<Token> = Vec::new();

    let flush_eq = |ops: &mut Vec<TokenOp>, eq_buf: &mut Vec<Token>| {
        if !eq_buf.is_empty() {
            ops.push(TokenOp::Equal(std::mem::take(eq_buf)));
        }
    };
    let flush_rep = |ops: &mut Vec<TokenOp>, old_buf: &mut Vec<Token>, new_buf: &mut Vec<Token>| {
        if !old_buf.is_empty() || !new_buf.is_empty() {
            ops.push(TokenOp::Replace(
                std::mem::take(old_buf),
                std::mem::take(new_buf),
            ));
        }
    };

    while i < m && j < n {
        if a[i] == b[j] {
            flush_rep(&mut ops, &mut old_buf, &mut new_buf);
            eq_buf.push(a[i].clone());
            i += 1;
            j += 1;
        } else {
            flush_eq(&mut ops, &mut eq_buf);
            if dp[i + 1][j] >= dp[i][j + 1] {
                old_buf.push(a[i].clone());
                i += 1;
            } else {
                new_buf.push(b[j].clone());
                j += 1;
            }
        }
    }
    while i < m {
        flush_eq(&mut ops, &mut eq_buf);
        old_buf.push(a[i].clone());
        i += 1;
    }
    while j < n {
        flush_eq(&mut ops, &mut eq_buf);
        new_buf.push(b[j].clone());
        j += 1;
    }
    flush_eq(&mut ops, &mut eq_buf);
    flush_rep(&mut ops, &mut old_buf, &mut new_buf);
    ops
}

/// Merges `Replace + Equal(pure whitespace) + Replace` runs into a single atomic `Replace` so
/// multi-word ASCII repairs (`fifth icon -> favicon`, `gitup pages -> GitHubPages`) are never
/// torn in half by an incidental shared space token.
fn merge_space_bridged_replaces(ops: &[TokenOp]) -> Vec<TokenOp> {
    let mut out: Vec<TokenOp> = Vec::with_capacity(ops.len());
    let mut idx = 0usize;
    while idx < ops.len() {
        if idx + 2 < ops.len()
            && let TokenOp::Replace(ref old1, ref new1) = ops[idx]
            && let TokenOp::Equal(ref mid) = ops[idx + 1]
            && mid.iter().all(|t| t.is_space)
            && let TokenOp::Replace(ref old2, ref new2) = ops[idx + 2]
        {
            let mut merged_old = Vec::with_capacity(old1.len() + mid.len() + old2.len());
            merged_old.extend_from_slice(old1);
            merged_old.extend_from_slice(mid);
            merged_old.extend_from_slice(old2);
            let mut merged_new = Vec::with_capacity(new1.len() + mid.len() + new2.len());
            merged_new.extend_from_slice(new1);
            merged_new.extend_from_slice(mid);
            merged_new.extend_from_slice(new2);
            out.push(TokenOp::Replace(merged_old, merged_new));
            idx += 3;
            continue;
        }
        out.push(ops[idx].clone());
        idx += 1;
    }
    out
}

fn concat_tokens(toks: &[Token]) -> String {
    let mut s = String::new();
    for t in toks {
        s.push_str(&t.text);
    }
    s
}

fn rebuild_with_surrounding_spaces(seg: &[Token], core: &str) -> String {
    let lead = seg
        .first()
        .filter(|t| t.is_space)
        .map_or("", |t| t.text.as_str());
    let trail = seg
        .last()
        .filter(|t| t.is_space && seg.len() > 1)
        .map_or("", |t| t.text.as_str());
    format!("{lead}{core}{trail}")
}

fn is_cjk_han(c: char) -> bool {
    ('\u{4E00}'..='\u{9FFF}').contains(&c)
}

fn casing_rank(surface: &str) -> u8 {
    let mut upper = 0usize;
    let mut lower = 0usize;
    let mut internal_upper = false;
    for (idx, b) in surface.bytes().enumerate() {
        if b.is_ascii_uppercase() {
            upper += 1;
            if idx > 0 {
                internal_upper = true;
            }
        } else if b.is_ascii_lowercase() {
            lower += 1;
        }
    }
    if upper == 0 {
        1
    } else if internal_upper || (upper >= 2 && lower == 0) {
        3
    } else {
        2
    }
}

fn english_phonetic_key(word: &str) -> String {
    let bytes: Vec<u8> = word
        .bytes()
        .filter(u8::is_ascii_alphabetic)
        .map(|b| b.to_ascii_lowercase())
        .collect();
    if bytes.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(bytes.len());
    let mut push_dedup = |c: char| {
        if !out.ends_with(c) {
            out.push(c);
        }
    };
    let n = bytes.len();
    let mut i = 0usize;
    while i < n {
        let b = bytes[i];
        let next = bytes.get(i + 1).copied().unwrap_or(0);
        if b == b'p' && next == b'h' {
            push_dedup('f');
            i += 2;
            continue;
        }
        if b == b't' && next == b'h' {
            push_dedup('f');
            i += 2;
            continue;
        }
        if matches!(b, b's' | b'c' | b'z') && next == b'h' {
            push_dedup('x');
            i += 2;
            continue;
        }
        if b == b'd' && next == b'g' {
            push_dedup('j');
            i += 2;
            continue;
        }
        if b == b'c' && next == b'k' {
            push_dedup('k');
            i += 2;
            continue;
        }
        match b {
            b'a' | b'e' | b'i' | b'o' | b'u' | b'y' => {
                if i == 0 {
                    push_dedup(b as char);
                }
            }
            b'h' => {
                if i == 0 {
                    push_dedup('h');
                }
            }
            b'c' => {
                if matches!(next, b'e' | b'i' | b'y') {
                    push_dedup('s');
                } else {
                    push_dedup('k');
                }
            }
            b'g' => {
                if matches!(next, b'e' | b'i' | b'y') {
                    push_dedup('j');
                } else {
                    push_dedup('g');
                }
            }
            b'q' => push_dedup('k'),
            b'v' => push_dedup('f'),
            b'z' => push_dedup('s'),
            _ => push_dedup(b as char),
        }
        i += 1;
    }
    out
}

fn voicing_fold(skel: &str) -> String {
    skel.chars()
        .map(|c| match c {
            'p' => 'b',
            'd' => 't',
            'g' => 'k',
            other => other,
        })
        .collect()
}

fn ascii_edit_distance(a: &str, b: &str) -> usize {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    let m = ab.len();
    let n = bb.len();
    if m == 0 {
        return n;
    }
    if n == 0 {
        return m;
    }
    let mut dp = vec![vec![0usize; n + 1]; m + 1];
    for (i, row) in dp.iter_mut().enumerate().take(m + 1) {
        row[0] = i;
    }
    for (j, cell) in dp[0].iter_mut().enumerate().take(n + 1) {
        *cell = j;
    }
    for i in 1..=m {
        for j in 1..=n {
            let cost = usize::from(ab[i - 1] != bb[j - 1]);
            let mut best = (dp[i - 1][j] + 1)
                .min(dp[i][j - 1] + 1)
                .min(dp[i - 1][j - 1] + cost);
            if i > 1 && j > 1 && ab[i - 1] == bb[j - 2] && ab[i - 2] == bb[j - 1] {
                best = best.min(dp[i - 2][j - 2] + 1);
            }
            dp[i][j] = best;
        }
    }
    dp[m][n]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_distractor_hijacks_from_flight_recorder() {
        // #2536 / #2746: `Hiku` / `HiQ` must NEVER be hijacked into `H100`.
        assert_eq!(
            verify_and_repair_entity_fidelity(
                "后端LLM的话还是使用Hiku五点五。",
                "后端LLM的话还是使用H100五点五。"
            ),
            "后端LLM的话还是使用Hiku五点五。"
        );
        // #2535: `social` must NEVER be hijacked into `SaaS`.
        assert_eq!(
            verify_and_repair_entity_fidelity(
                "这是我们评估的第二十四个social应用。",
                "这是我们评估的第24个SaaS应用。"
            ),
            "这是我们评估的第24个social应用。"
        );
        // #2508: `AS Music` must NEVER be hijacked into `ASMR`.
        assert_eq!(
            verify_and_repair_entity_fidelity(
                "我刚才试了一下AS Music的生成效果。",
                "我刚才试了一下ASMR的生成效果。"
            ),
            "我刚才试了一下AS Music的生成效果。"
        );
        // #2484 / #2489: `Rapel` / `Crete` must NEVER be hijacked into `Cargo`.
        assert_eq!(
            verify_and_repair_entity_fidelity(
                "先把这个Rapel拉到本地跑一遍测试。",
                "先把这个Cargo拉到本地跑一遍测试。"
            ),
            "先把这个Rapel拉到本地跑一遍测试。"
        );
        assert_eq!(
            verify_and_repair_entity_fidelity(
                "我们要把这几个核心库发布到Crete上面。",
                "我们要把这几个核心库发布到Cargo上面。"
            ),
            "我们要把这几个核心库发布到Crete上面。"
        );
        // #2477: `JMLI` must NEVER be hijacked into `YAML`.
        assert_eq!(
            verify_and_repair_entity_fidelity(
                "这个场景主要依赖JMLI的图片识别能力。",
                "这个场景主要依赖YAML的图片识别能力。"
            ),
            "这个场景主要依赖JMLI的图片识别能力。"
        );
    }

    #[test]
    fn blocks_over_translation_casing_downgrade_and_acronym_truncation() {
        // #2467: mixed-language English verb `run` must NEVER be translated to `运行`.
        assert_eq!(
            verify_and_repair_entity_fidelity(
                "在A100上run了四零二号任务。",
                "在A100上运行了402号任务。"
            ),
            "在A100上run了402号任务。"
        );
        // #2750 / #2532: canonical casing must NEVER be downgraded to lowercase.
        assert_eq!(
            verify_and_repair_entity_fidelity(
                "帮我看一下Mailflow和Chime的状态。",
                "帮我看一下mailflow和chime的状态。"
            ),
            "帮我看一下Mailflow和Chime的状态。"
        );
        // #2706: spaced acronym `I P A` truncated to `IP` is deterministically restored to `IPA`.
        assert_eq!(
            verify_and_repair_entity_fidelity(
                "从I P A里面把音标提取出来。",
                "从IP里面把音标提取出来。"
            ),
            "从IPA里面把音标提取出来。"
        );
    }

    #[test]
    fn permits_genuine_phonetic_repairs_and_explicit_self_repairs() {
        assert_eq!(
            verify_and_repair_entity_fidelity(
                "我们底层训练还是基于PITOTCH来做的。",
                "我们底层训练还是基于PyTorch来做的。"
            ),
            "我们底层训练还是基于PyTorch来做的。"
        );
        assert_eq!(
            verify_and_repair_entity_fidelity(
                "简单分类任务直接用Hiku就够了。",
                "简单分类任务直接用Haiku就够了。"
            ),
            "简单分类任务直接用Haiku就够了。"
        );
        assert_eq!(
            verify_and_repair_entity_fidelity(
                "昨晚听了一下AS Music生成的伴奏。",
                "昨晚听了一下AceMusic生成的伴奏。"
            ),
            "昨晚听了一下AceMusic生成的伴奏。"
        );
        assert_eq!(
            verify_and_repair_entity_fidelity(
                "发完版记得检查一下gitup pages有没有刷新。",
                "发完版记得检查一下GitHub pages有没有刷新。"
            ),
            "发完版记得检查一下GitHub pages有没有刷新。"
        );
        assert_eq!(
            verify_and_repair_entity_fidelity(
                "顺便把网站的fifth icon也替换一下。",
                "顺便把网站的favicon也替换一下。"
            ),
            "顺便把网站的favicon也替换一下。"
        );
        assert_eq!(
            verify_and_repair_entity_fidelity("这台机器是H一百的显卡。", "这台机器是H100的显卡。"),
            "这台机器是H100的显卡。"
        );
        // Legacy v13/v14 probes: `leave -> lib`, `IFC -> RFC`, `Cuben Four -> Qwen4`, and
        // space-bridged `fifth icon -> favicon` must all pass cleanly.
        assert_eq!(
            verify_and_repair_entity_fidelity(
                "我把核心函数都移到了 leave 目录下面。",
                "我把核心函数都移到了 lib 目录下面。"
            ),
            "我把核心函数都移到了 lib 目录下面。"
        );
        assert_eq!(
            verify_and_repair_entity_fidelity(
                "这个设计方案咱们尽快写到 IFC 里面去。",
                "这个设计方案咱们尽快写到 RFC 里面去。"
            ),
            "这个设计方案咱们尽快写到 RFC 里面去。"
        );
        assert_eq!(
            verify_and_repair_entity_fidelity(
                "刚才试了一下 Cuben Four 的推理速度，在单卡上确实很快。",
                "刚才试了一下 Qwen4 的推理速度，在单卡上确实很快。"
            ),
            "刚才试了一下 Qwen4 的推理速度，在单卡上确实很快。"
        );
        assert_eq!(
            verify_and_repair_entity_fidelity(
                "顺便把网站的 fifth icon 也替换一下。",
                "顺便把网站的 favicon 也替换一下。"
            ),
            "顺便把网站的 favicon 也替换一下。"
        );
        // Explicit spoken self-repair bypasses the guard cleanly.
        assert_eq!(
            verify_and_repair_entity_fidelity(
                "我们用Redis，不对，改成Kafka吧。",
                "我们用Kafka吧。"
            ),
            "我们用Kafka吧。"
        );
    }
}
