//! Unified first-principles Chinese/Arabic spoken numeric lexer, Class-A deterministic ITN
//! reducer, and Class-B Pass-2 candidate gate (`chime-rewrite`).
//!
//! # Architecture
//! All deterministic spoken-number handling across `chime-rewrite` and `chime-voice` shares a
//! **single** canonical lexical scanner (`scan_int_spans` / `parse_zh_int`) instead of separate
//! ad-hoc string scanners:
//!
//! 1. **Single-Source-of-Truth Lexer (`IntSpan`)**: tokenizes Arabic and spoken Chinese integer
//!    runs once, annotating each span with exact structural metadata (`is_single_zh`,
//!    `is_bare_magnitude`, `is_approx_pair`, `has_zh_unit`).
//! 2. **Class A — Syntax-Unambiguous Structured Numeric Grammars
//!    ([`normalize_structured_numeric_itn`])**:
//!    - Dotted versions & decimals (`零点一九点一 -> 0.19.1`, `零点六B -> 0.6B`, `v一点二 -> v1.2`)
//!    - Percentages & permille (`百分之九十八点八 -> 98.8%`, `千分之五 -> 5‰`)
//!    - Arithmetic, dimension & equality chains (`八乘十四 -> 8×14`, `三乘四乘五 -> 3×4×5`,
//!      `三加五等于八 -> 3+5=8`, `一百除以四等于二十五 -> 100÷4=25`, `十减三 -> 10-3`)
//!    - Ratios & aspect ratios (`十六比九 -> 16:9`, `四比三 -> 4:3`, `一比一百 -> 1:100`)
//!    - Signed numbers & sub-zero temperatures (`负三点五 -> -3.5`, `零下五度 -> -5度`, `正负零点五
//!      -> ±0.5`)
//!    - Unambiguous ASCII & compound SI units (`六十四GB -> 64GB`, `三bit -> 3-bit`, `八厘米 ->
//!      8厘米`, `三毫秒 -> 3毫秒`, `六公斤 -> 6公斤`)
//!    - Technical letter prefixes (`P零 -> P0`, `M五 Pro -> M5 Pro`, `H一百 -> H100`)
//! 3. **Class B — Exclusion-Based Pass-2 Gate ([`contains_candidate_spoken_chinese_number`])**:
//!    Built on the exact same `scan_int_spans` lexer. Instead of maintaining an ever-growing
//!    allowlist of special cases, any non-protected spoken Chinese number span (multi-char
//!    numerals, or single-char numerals in any numeric/unit/operator/range/date context) is
//!    forwarded to Pass 2 (`Rewrite-LoRA`) while everyday prose & idioms (`今天下午三点在二号会议室
//!    同步一下上线进度。`, `第一性原理`, `千乘之国`, `千乘万骑`) fast-path skip Pass 2.

/// Script family of a lexed integer span.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NumScript {
    /// Contiguous ASCII digits (`0..=9`).
    Arabic,
    /// Contiguous spoken Chinese numeral characters (`零〇一幺二两三四五六七八九十百千万`).
    Chinese,
}

/// Canonical integer token produced by [`scan_int_spans`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct IntSpan {
    /// Inclusive start char index in the source `&[char]` slice.
    pub start: usize,
    /// Exclusive end char index in the source `&[char]` slice.
    pub end: usize,
    pub script: NumScript,
    /// True when the span is a single Chinese numeral character (`一`..`九`, `十`, `两`, `零`).
    pub is_single_zh: bool,
    /// True when the span starts with a bare magnitude unit without a leading digit (`百`, `千`,
    /// `万`, e.g. `千乘之国`, `千乘万骑`, `万人空巷`).
    pub is_bare_magnitude: bool,
    /// True when the span is an ambiguous 2-char Chinese approximation pair with no positional
    /// unit (`一两`, `两三`, `三四`, `四五`, `五六`, `六七`, `七八`, `八九`, `三五`).
    pub is_approx_pair: bool,
}

/// Returns `true` for core Chinese numeral characters (`零〇一幺二两三四五六七八九十百千万`).
#[inline]
pub(crate) const fn is_zh_int_char(ch: char) -> bool {
    zh_digit_val(ch).is_some() || zh_unit_val(ch).is_some()
}

/// Maps a single Chinese numeral digit (`零`..`九`, `〇`, `幺`, `两`) to `0..=9`.
#[inline]
pub(crate) const fn zh_digit_val(ch: char) -> Option<u64> {
    match ch {
        '零' | '〇' => Some(0),
        '一' | '幺' => Some(1),
        '二' | '两' => Some(2),
        '三' => Some(3),
        '四' => Some(4),
        '五' => Some(5),
        '六' => Some(6),
        '七' => Some(7),
        '八' => Some(8),
        '九' => Some(9),
        _ => None,
    }
}

/// Maps a Chinese positional scale unit (`十`/`百`/`千`/`万`) to its multiplier.
#[inline]
const fn zh_unit_val(ch: char) -> Option<u64> {
    match ch {
        '十' => Some(10),
        '百' => Some(100),
        '千' => Some(1000),
        '万' => Some(10_000),
        _ => None,
    }
}

/// Returns `true` for 2-character Chinese approximate-number pairs without positional units
/// (`一二十`, `二三十`, `两三公里`, `三五天`, `七八个`), which mean an approximate range rather
/// than a two-digit number.
#[inline]
const fn is_zh_approx_pair(a: char, b: char) -> bool {
    matches!(
        (a, b),
        ('一', '二' | '两')
            | ('二' | '两', '三')
            | ('三', '四' | '五')
            | ('四', '五')
            | ('五', '六')
            | ('六', '七')
            | ('七', '八')
            | ('八', '九')
    )
}

/// Parses a contiguous Chinese integer slice into `(value, digit_str, has_zh_unit)`.
///
/// Supports both pure digit-by-digit strings (`零五` -> `(5, "05")`, `一九` -> `(19, "19")`)
/// and full positional integers (`十四` -> `14`, `一千九百二十` -> `1920`, `两百零五` -> `205`,
/// `三万五` -> `35000`).
pub(crate) fn parse_zh_int_slice(slice: &[char]) -> Option<(u64, String, bool)> {
    if slice.is_empty() {
        return None;
    }
    let has_unit = slice.iter().any(|&c| zh_unit_val(c).is_some());
    if !has_unit {
        let mut digits = String::with_capacity(slice.len());
        let mut acc = 0u64;
        for &c in slice {
            let d = zh_digit_val(c)?;
            digits.push(char::from(b'0' + u8::try_from(d).ok()?));
            acc = acc.checked_mul(10)?.checked_add(d)?;
        }
        return Some((acc, digits, false));
    }

    let mut section = 0u64;
    let mut total = 0u64;
    let mut cur: Option<u64> = None;
    let mut last_unit: Option<u64> = None;
    let mut saw_zero = false;

    for &c in slice {
        if let Some(d) = zh_digit_val(c) {
            if d == 0 {
                saw_zero = true;
                cur = None;
            } else {
                cur = Some(d);
            }
        } else {
            let u = zh_unit_val(c)?;
            if u == 10_000 {
                section = section.checked_add(cur.unwrap_or(0))?;
                let mult = if section == 0 { 1 } else { section };
                total = total.checked_add(mult.checked_mul(10_000)?)?;
                section = 0;
                cur = None;
                last_unit = Some(10_000);
                saw_zero = false;
            } else {
                let mult = cur.unwrap_or(1);
                section = section.checked_add(mult.checked_mul(u)?)?;
                cur = None;
                last_unit = Some(u);
                saw_zero = false;
            }
        }
    }
    if let Some(rem) = cur {
        // Colloquial shorthand trailing digit after a magnitude unit without `零`, e.g.
        // `三万五` -> `35000`, `一百二` -> `120`, `一千五` -> `1500`.
        let scale = if saw_zero {
            1
        } else {
            match last_unit {
                Some(10_000) => 1_000,
                Some(1_000) => 100,
                Some(100) => 10,
                _ => 1,
            }
        };
        section = section.checked_add(rem.checked_mul(scale)?)?;
    }
    let val = total.checked_add(section)?;
    Some((val, val.to_string(), true))
}

/// Finds the exclusive end index of a single valid Chinese integer starting at `start`.
///
/// Enforces the Chinese positional-numeral boundary invariant so adjacent spoken numbers without
/// ASR pause punctuation (`十四三` -> `十四` + `三`, `十四十五` -> `十四` + `十五`,
/// `一百二百` -> `一百` + `二百`) never fuse or silently overwrite digits, while preserving pure
/// digit-by-digit runs (`四零二`, `二零二六`, `零五`).
fn scan_zh_int_end(chars: &[char], start: usize) -> usize {
    let n = chars.len();
    let mut end = start;
    let mut has_unit = false;
    let mut prev_was_nonzero_digit = false;
    let mut last_sub_wan_unit: Option<u64> = None;

    while end < n {
        let ch = chars[end];
        if let Some(d) = zh_digit_val(ch) {
            if has_unit && prev_was_nonzero_digit && d != 0 {
                break;
            }
            if has_unit && last_sub_wan_unit == Some(10) && d == 0 {
                break;
            }
            prev_was_nonzero_digit = d != 0;
            end += 1;
        } else if let Some(u) = zh_unit_val(ch) {
            if u == 10_000 {
                if has_unit && last_sub_wan_unit.is_none() && !prev_was_nonzero_digit {
                    break;
                }
                has_unit = true;
                last_sub_wan_unit = None;
                prev_was_nonzero_digit = false;
                end += 1;
            } else {
                if !has_unit && end - start >= 2 {
                    break;
                }
                if let Some(prev_u) = last_sub_wan_unit
                    && u >= prev_u
                {
                    let is_qian_si_prefix = ch == '千'
                        && matches!(
                            chars.get(end + 1).copied(),
                            Some('赫' | '米' | '克' | '瓦' | '伏' | '字' | '兆' | '卡' | '帕')
                        );
                    if !is_qian_si_prefix && u >= 100 && prev_was_nonzero_digit && end > start {
                        end -= 1;
                    }
                    break;
                }
                has_unit = true;
                last_sub_wan_unit = Some(u);
                prev_was_nonzero_digit = false;
                end += 1;
            }
        } else {
            break;
        }
    }
    end
}

/// Scans `chars` once into all maximal non-overlapping Arabic and Chinese [`IntSpan`] tokens.
#[must_use]
pub(crate) fn scan_int_spans(chars: &[char]) -> Vec<IntSpan> {
    let n = chars.len();
    let mut spans = Vec::new();
    let mut i = 0usize;
    while i < n {
        if chars[i].is_ascii_digit() {
            let start = i;
            while i < n && chars[i].is_ascii_digit() {
                i += 1;
            }
            spans.push(IntSpan {
                start,
                end: i,
                script: NumScript::Arabic,
                is_single_zh: false,
                is_bare_magnitude: false,
                is_approx_pair: false,
            });
            continue;
        }
        if is_zh_int_char(chars[i]) {
            let start = i;
            let end = scan_zh_int_end(chars, start).max(start + 1);
            let slice = &chars[start..end];
            if let Some((_, _, has_zh_unit)) = parse_zh_int_slice(slice) {
                let len = slice.len();
                let is_bare_magnitude = matches!(slice[0], '百' | '千' | '万');
                let is_approx_pair =
                    !has_zh_unit && len == 2 && is_zh_approx_pair(slice[0], slice[1]);
                spans.push(IntSpan {
                    start,
                    end,
                    script: NumScript::Chinese,
                    is_single_zh: len == 1,
                    is_bare_magnitude,
                    is_approx_pair,
                });
            }
            i = end;
            continue;
        }
        i += 1;
    }
    spans
}

// ============================================================================
// Class-A Structured Numeric Grammar Reducer (Single Source of Truth)
// ============================================================================

/// Parsed numeric operand (integer or decimal, Arabic or Chinese) anchored at a char range.
#[derive(Debug, Clone)]
struct ParsedOperand {
    end: usize,
    formatted: String,
    script: NumScript,
    is_single_zh: bool,
    int_val: Option<u64>,
}

/// Parses a single valid numeric operand starting at `start`, optionally consuming a Chinese `点`
/// or ASCII `.` fractional tail.
///
/// Rejects mid-number starts unless `at_consumed_boundary` is `true` (meaning the previous valid
/// positional number ended exactly at `start`, e.g. `十四` + `三` in `八乘十四三加五等于八`),
/// bare magnitude heads (`百`/`千`/`万`), and ambiguous approximation pairs (`两三`, `三四`).
fn parse_operand_at_with_boundary(
    chars: &[char],
    start: usize,
    allow_zh_decimal: bool,
    at_consumed_boundary: bool,
) -> Option<ParsedOperand> {
    let n = chars.len();
    if start >= n {
        return None;
    }
    // Never start inside an already-rejected numeral or digit run (e.g. `三` inside `两三乘四`),
    // while allowing a brand-new positional span immediately after a consumed span (`十四` | `三`).
    if !at_consumed_boundary
        && start > 0
        && (chars[start - 1].is_ascii_digit() || is_zh_int_char(chars[start - 1]))
    {
        return None;
    }

    // 1. Arabic integer or decimal (`8`, `14`, `1920`, `3.5`).
    if chars[start].is_ascii_digit() {
        let mut end = start;
        while end < n && chars[end].is_ascii_digit() {
            end += 1;
        }
        let int_str: String = chars[start..end].iter().collect();
        let int_val = int_str.parse::<u64>().ok();
        if end + 1 < n && chars[end] == '.' && chars[end + 1].is_ascii_digit() {
            end += 1;
            while end < n && chars[end].is_ascii_digit() {
                end += 1;
            }
        }
        return Some(ParsedOperand {
            end,
            formatted: chars[start..end].iter().collect(),
            script: NumScript::Arabic,
            is_single_zh: false,
            int_val,
        });
    }

    // 2. Spoken Chinese integer or decimal (`八`, `十四`, `一千九百二十`, `三点五`).
    if !is_zh_int_char(chars[start]) || matches!(chars[start], '百' | '千' | '万') {
        return None;
    }
    let mut end = scan_zh_int_end(chars, start);
    if end <= start {
        return None;
    }
    let slice = &chars[start..end];
    let (int_val, _, has_unit) = parse_zh_int_slice(slice)?;
    if !has_unit && slice.len() == 2 && is_zh_approx_pair(slice[0], slice[1]) {
        return None;
    }

    let mut formatted = int_val.to_string();
    let mut has_decimal = false;
    if allow_zh_decimal && end + 1 < n && chars[end] == '点' {
        let mut frac_end = end + 1;
        let mut frac = String::new();
        while frac_end < n {
            if let Some(d) = zh_digit_val(chars[frac_end]) {
                if let Ok(b) = u8::try_from(d) {
                    frac.push(char::from(b'0' + b));
                }
                frac_end += 1;
            } else {
                break;
            }
        }
        if !frac.is_empty() {
            formatted.push('.');
            formatted.push_str(&frac);
            end = frac_end;
            has_decimal = true;
        }
    }

    Some(ParsedOperand {
        end,
        formatted,
        script: NumScript::Chinese,
        is_single_zh: slice.len() == 1 && !has_decimal,
        int_val: Some(int_val),
    })
}

fn parse_operand_at(chars: &[char], start: usize, allow_zh_decimal: bool) -> Option<ParsedOperand> {
    parse_operand_at_with_boundary(chars, start, allow_zh_decimal, false)
}

/// Unified Class-A deterministic Inverse Text Normalization (ITN) for spoken Chinese/English
/// numerals and structured notation (`< 0.1 ms`, strictly idempotent, zero external allocations
/// when no numeric triggers exist).
///
/// Built from **one** canonical positional-boundary-aware lexer (`scan_zh_int_end` /
/// `scan_int_spans`) and **two** orthogonal deterministic primitives:
/// - **Primitive 1 (Structured Notation Algebra)**:
///   1. Dotted versions & decimals (`0.19.1`, `0.6B`, `3.14159`, `v1.2`, preserving clock times)
///   2. Percentages & permille (`98.8%`, `5‰`)
///   3. Arithmetic, dimension, discount & equality chains (`8×14`, `3×4×5`, `3+5=8`, `100÷4=25`,
///      `满300减50`)
///   4. Ratios & aspect ratios (`16:9`, `4:3`, `1:100`)
///   5. Signed numbers & sub-zero temperatures (`-3.5`, `-5度`, `±0.5`, `-2层`)
///   6. Calendar month-day dates (`三月八号 -> 3月8号`, `十二月二十五日 -> 12月25日`, preserving
///      lunar dates without `日`/`号` like `八月十五`)
///   7. Explicit ASCII & unambiguous compound SI units (`64GB`, `3-bit`, `8厘米`, `3毫秒`, `6公斤`)
///   8. Single-letter ASCII technical prefixes (`P0`, `M5 Pro`, `H100`, `G4`)
/// - **Primitive 2 (Canonical Multi-Digit Chinese Numerals)**: Scale-preserving positional integers
///   (`一千元 -> 1000元`, `第三十七个 -> 第37个`, `三万五 -> 3.5万`, `两百零五万 -> 205万`,
///   `一万零三十五 -> 10035`) and unambiguous digit strings (`四零二 -> 402`, `二零二六 -> 2026`),
///   subject to strictly four orthogonal exclusion predicates (approximates, Chinese clock/lunar
///   pair uniformity, bare magnitudes, and the closed fixed-idiom/holiday lexicon).
#[must_use]
pub fn normalize_structured_numeric_itn(input: &str) -> String {
    if input.is_empty() {
        return String::new();
    }
    let has_any_num = input
        .chars()
        .any(|c| c.is_ascii_digit() || is_zh_int_char(c));
    if !has_any_num {
        return input.to_string();
    }

    let s1 = reduce_dotted_versions_and_decimals(input);
    let s2 = reduce_percentages_and_permille(&s1);
    let s3 = reduce_arithmetic_and_equations(&s2);
    let s4 = reduce_ratios(&s3);
    let s5 = reduce_signed_numbers(&s4);
    let s6 = reduce_calendar_dates(&s5);
    let s7 = reduce_unit_quantities(&s6);
    let s8 = reduce_ascii_tech_prefixes(&s7);
    reduce_canonical_multi_zh_numerals(&s8)
}

// --- Grammar 1: Dotted versions & decimals ----------------------------------

fn has_time_prefix(chars: &[char], pos: usize) -> bool {
    const PREFIXES: &[&str] = &[
        "上午", "下午", "早上", "早晨", "中午", "傍晚", "晚上", "凌晨", "半夜", "夜里", "今晚",
        "明早", "明晚", "今天", "明天", "昨天", "每天", "每周",
    ];
    let window_start = pos.saturating_sub(4);
    let prefix_str: String = chars[window_start..pos].iter().collect();
    PREFIXES.iter().any(|p| prefix_str.ends_with(p))
}

fn has_time_suffix(chars: &[char], pos: usize) -> bool {
    const SUFFIXES: &[&str] = &[
        "分", "钟", "整", "半", "刻", "来钟", "左右", "开会", "出发", "起床",
    ];
    let window_end = (pos + 4).min(chars.len());
    let suffix_str: String = chars[pos..window_end].iter().collect();
    SUFFIXES.iter().any(|s| suffix_str.starts_with(s))
}

fn has_decimal_prefix(chars: &[char], pos: usize) -> bool {
    const ZH_PREFIXES: &[&str] = &[
        "第",
        "版本",
        "约",
        "大约",
        "大概",
        "高达",
        "超过",
        "达到",
        "低于",
        "高于",
        "涨到",
        "跌到",
        "降至",
        "升至",
        "百分之",
        "千分之",
        "正负",
        "零下",
        "负",
    ];
    let mut trimmed_end = pos;
    while trimmed_end > 0 && chars[trimmed_end - 1].is_whitespace() {
        trimmed_end -= 1;
    }
    if trimmed_end > 0 && matches!(chars[trimmed_end - 1], 'v' | 'V') {
        let before_v = trimmed_end.saturating_sub(2);
        if trimmed_end == 1 || !chars[before_v].is_ascii_alphanumeric() {
            return true;
        }
    }
    let window_start = trimmed_end.saturating_sub(4);
    let prefix_str: String = chars[window_start..trimmed_end].iter().collect();
    ZH_PREFIXES.iter().any(|p| prefix_str.ends_with(p))
}

fn has_decimal_suffix(chars: &[char], pos: usize) -> bool {
    const ZH_SUFFIXES: &[&str] = &[
        "版本",
        "版",
        "倍",
        "秒",
        "毫秒",
        "微秒",
        "纳秒",
        "纳米",
        "米",
        "厘米",
        "毫米",
        "微米",
        "公里",
        "千米",
        "克",
        "千克",
        "公斤",
        "吨",
        "升",
        "毫升",
        "元",
        "块",
        "美元",
        "万",
        "亿",
        "度",
        "摄氏度",
        "华氏度",
        "伏",
        "瓦",
        "安培",
        "赫兹",
        "像素",
        "英寸",
        "寸",
        "匹",
        "级",
        "折",
        "成",
        "分贝",
        "兆",
        "千兆",
        "平方米",
        "立方米",
        "％",
        "%",
        "‰",
        "℃",
    ];
    const ASCII_UNITS: &[&str] = &[
        "b", "k", "m", "g", "t", "kb", "mb", "gb", "tb", "ms", "us", "ns", "s", "hz", "khz", "mhz",
        "ghz", "px", "pt", "em", "rem", "fps", "x", "mm", "cm", "km", "kg", "ml", "db", "v", "w",
    ];

    let mut idx = pos;
    while idx < chars.len() && chars[idx].is_whitespace() {
        idx += 1;
    }
    if idx >= chars.len() {
        return false;
    }

    let window_end = (idx + 4).min(chars.len());
    let suffix_str: String = chars[idx..window_end].iter().collect();
    if ZH_SUFFIXES.iter().any(|s| suffix_str.starts_with(s)) {
        return true;
    }

    if chars[idx].is_ascii_alphabetic() {
        let mut word_end = idx;
        while word_end < chars.len() && chars[word_end].is_ascii_alphabetic() {
            word_end += 1;
        }
        let unit: String = chars[idx..word_end]
            .iter()
            .map(char::to_ascii_lowercase)
            .collect();
        if ASCII_UNITS.contains(&unit.as_str()) {
            return true;
        }
    }
    false
}

fn parse_dotted_segment(
    chars: &[char],
    start: usize,
    allow_liang_single: bool,
) -> Option<(String, usize)> {
    if start >= chars.len() {
        return None;
    }
    if chars[start].is_ascii_digit() {
        let mut end = start;
        while end < chars.len() && chars[end].is_ascii_digit() {
            end += 1;
        }
        return Some((chars[start..end].iter().collect(), end));
    }
    if allow_liang_single && chars[start] == '两' && chars.get(start + 1) == Some(&'点') {
        return Some(("2".to_string(), start + 1));
    }
    // Dotted version / decimal segment allows digits plus `十`/`百` (`零五` -> `"05"`,
    // `一九` -> `"19"`, `十九` -> `"19"`, `二百零五` -> `"205"`).
    let mut end = start;
    while end < chars.len()
        && (zh_digit_val(chars[end]).is_some() || matches!(chars[end], '十' | '百'))
    {
        if chars[end] == '两' && end == start && !allow_liang_single {
            break;
        }
        end += 1;
    }
    if end == start {
        return None;
    }
    let (_, digit_str, _) = parse_zh_int_slice(&chars[start..end])?;
    Some((digit_str, end))
}

fn reduce_dotted_versions_and_decimals(input: &str) -> String {
    if !input.contains('点') {
        return input.to_string();
    }
    let chars: Vec<char> = input.chars().collect();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;

    while i < chars.len() {
        if let Some((first_seg, mut cursor)) = parse_dotted_segment(&chars, i, true)
            && chars.get(cursor) == Some(&'点')
        {
            let mut segments = vec![first_seg];
            let mut second_has_zh_unit = false;
            while chars.get(cursor) == Some(&'点') {
                let seg_start = cursor + 1;
                if let Some((next_seg, next_end)) = parse_dotted_segment(&chars, seg_start, false) {
                    if segments.len() == 1 {
                        second_has_zh_unit = chars[seg_start..next_end]
                            .iter()
                            .any(|&c| matches!(c, '十' | '百'));
                    }
                    segments.push(next_seg);
                    cursor = next_end;
                } else {
                    break;
                }
            }

            if segments.len() >= 2 {
                let is_multi_dot = segments.len() >= 3;
                let has_explicit_unit = has_decimal_suffix(&chars, cursor);
                let is_time = !is_multi_dot
                    && (second_has_zh_unit
                        || has_time_suffix(&chars, cursor)
                        || (has_time_prefix(&chars, i) && !has_explicit_unit));
                let single_dot_positive = segments[0] == "0"
                    || segments[1].len() >= 3
                    || has_decimal_prefix(&chars, i)
                    || has_explicit_unit;

                if is_multi_dot || (!is_time && single_dot_positive) {
                    out.push_str(&segments.join("."));
                    i = cursor;
                    continue;
                }
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

// --- Grammar 2: Percentages & Permille --------------------------------------

fn reduce_percentages_and_permille(input: &str) -> String {
    if !input.contains("百分之") && !input.contains("千分之") {
        return input.to_string();
    }
    let chars: Vec<char> = input.chars().collect();
    let n = chars.len();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;

    while i < n {
        if i + 3 < n && chars[i + 1] == '分' && chars[i + 2] == '之' {
            let symbol = match chars[i] {
                '百' => Some('%'),
                '千' => Some('‰'),
                _ => None,
            };
            if let Some(sym) = symbol
                && let Some(op) = parse_operand_at(&chars, i + 3, true)
            {
                out.push_str(&op.formatted);
                out.push(sym);
                i = op.end;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

// --- Grammar 3: Arithmetic, Dimensions & Equations --------------------------

#[inline]
const fn is_zh_classifier_after_add_sub(ch: char) -> bool {
    matches!(
        ch,
        '个' | '天' | '次' | '下' | '倍' | '周' | '年' | '月' | '条' | '件' | '份' | '组' | '步'
    )
}

fn match_arith_op(chars: &[char], pos: usize) -> Option<(char, usize)> {
    let n = chars.len();
    if pos >= n {
        return None;
    }
    if pos + 1 < n && chars[pos] == '乘' && chars[pos + 1] == '以' {
        return Some(('×', pos + 2));
    }
    if chars[pos] == '乘' {
        return Some(('×', pos + 1));
    }
    if pos + 1 < n && chars[pos] == '除' && chars[pos + 1] == '以' {
        return Some(('÷', pos + 2));
    }
    if pos + 1 < n && chars[pos] == '加' && chars[pos + 1] == '上' {
        return Some(('+', pos + 2));
    }
    if chars[pos] == '加' {
        return Some(('+', pos + 1));
    }
    if pos + 1 < n && chars[pos] == '减' && chars[pos + 1] == '去' {
        return Some(('-', pos + 2));
    }
    if chars[pos] == '减' {
        return Some(('-', pos + 1));
    }
    None
}

/// Parses an optional closing `等于 [负] <Operand>` tail after an arithmetic chain.
fn parse_optional_equation_rhs(chars: &[char], cursor: usize) -> Option<(ParsedOperand, usize)> {
    let n = chars.len();
    let mut eq_pos = cursor;
    if eq_pos < n && chars[eq_pos] == ' ' {
        eq_pos += 1;
    }
    if eq_pos + 1 >= n || chars[eq_pos] != '等' || chars[eq_pos + 1] != '于' {
        return None;
    }
    let mut val_pos = eq_pos + 2;
    if val_pos < n && chars[val_pos] == ' ' {
        val_pos += 1;
    }
    let is_neg = val_pos < n && chars[val_pos] == '负';
    let num_start = if is_neg { val_pos + 1 } else { val_pos };
    let mut rhs = parse_operand_at(chars, num_start, true)?;
    if is_neg {
        rhs.formatted.insert(0, '-');
    }
    let next_cursor = rhs.end;
    Some((rhs, next_cursor))
}

fn reduce_arithmetic_and_equations(input: &str) -> String {
    if !input.contains('乘')
        && !input.contains("除以")
        && !input.contains('加')
        && !input.contains('减')
    {
        return input.to_string();
    }
    let chars: Vec<char> = input.chars().collect();
    let n = chars.len();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    let mut last_consumed_end: Option<usize> = None;

    while i < n {
        let at_consumed = last_consumed_end == Some(i);
        if let Some(first) = parse_operand_at_with_boundary(&chars, i, true, at_consumed) {
            let prev_is_man_discount = i > 0 && chars[i - 1] == '满';
            let mut cursor = first.end;
            let mut parts: Vec<(char, ParsedOperand)> = Vec::new();
            let mut man_discount_rhs: Option<ParsedOperand> = None;

            loop {
                let mut op_pos = cursor;
                if op_pos < n && chars[op_pos] == ' ' {
                    op_pos += 1;
                }
                let Some((sym, after_op)) = match_arith_op(&chars, op_pos) else {
                    break;
                };
                let mut rhs_pos = after_op;
                if rhs_pos < n && chars[rhs_pos] == ' ' {
                    rhs_pos += 1;
                }
                let Some(rhs) = parse_operand_at(&chars, rhs_pos, true) else {
                    break;
                };
                if sym == '-' && parts.is_empty() && prev_is_man_discount {
                    cursor = rhs.end;
                    man_discount_rhs = Some(rhs);
                    break;
                }
                if matches!(sym, '+' | '-')
                    && rhs.is_single_zh
                    && rhs.int_val.is_some_and(|v| v <= 2)
                    && chars
                        .get(rhs.end)
                        .is_some_and(|&nc| is_zh_classifier_after_add_sub(nc))
                {
                    break;
                }
                cursor = rhs.end;
                parts.push((sym, rhs));
            }

            if let Some(rhs) = man_discount_rhs {
                out.push_str(&first.formatted);
                out.push('减');
                out.push_str(&rhs.formatted);
                last_consumed_end = Some(cursor);
                i = cursor;
                continue;
            }

            if !parts.is_empty() {
                let eq_rhs =
                    if let Some((rhs, next_cursor)) = parse_optional_equation_rhs(&chars, cursor) {
                        cursor = next_cursor;
                        Some(rhs)
                    } else {
                        None
                    };

                // Guard OnePlus phone models (`一加十三`, `一加12`) when not part of an equation.
                let is_oneplus_brand = eq_rhs.is_none()
                    && parts.len() == 1
                    && parts[0].0 == '+'
                    && first.script == NumScript::Chinese
                    && first.int_val == Some(1)
                    && parts[0].1.int_val.is_some_and(|v| (3..=25).contains(&v));

                if !is_oneplus_brand {
                    if out.chars().last().is_some_and(|c| c.is_ascii_digit()) {
                        out.push('，');
                    }
                    out.push_str(&first.formatted);
                    for (sym, rhs) in &parts {
                        out.push(*sym);
                        out.push_str(&rhs.formatted);
                    }
                    if let Some(eq) = eq_rhs {
                        out.push('=');
                        out.push_str(&eq.formatted);
                    }
                    last_consumed_end = Some(cursor);
                    i = cursor;
                    continue;
                }
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

// --- Grammar 4: Ratios & Aspect Ratios --------------------------------------

#[inline]
const fn is_comparative_right_guard(ch: char) -> bool {
    matches!(
        ch,
        '大' | '小'
            | '多'
            | '少'
            | '高'
            | '低'
            | '快'
            | '慢'
            | '长'
            | '短'
            | '重'
            | '轻'
            | '贵'
            | '早'
            | '晚'
            | '强'
            | '弱'
            | '好'
            | '差'
            | '个'
            | '天'
            | '周'
            | '月'
            | '年'
            | '倍'
            | '元'
            | '块'
            | '岁'
    )
}

fn reduce_ratios(input: &str) -> String {
    if !input.contains('比') {
        return input.to_string();
    }
    let chars: Vec<char> = input.chars().collect();
    let n = chars.len();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;

    while i < n {
        if let Some(lhs) = parse_operand_at(&chars, i, true) {
            let mut cursor = lhs.end;
            let mut rhs_list: Vec<ParsedOperand> = Vec::new();
            loop {
                let mut op_pos = cursor;
                if op_pos < n && chars[op_pos] == ' ' {
                    op_pos += 1;
                }
                if op_pos >= n || chars[op_pos] != '比' {
                    break;
                }
                let mut rhs_pos = op_pos + 1;
                if rhs_pos < n && chars[rhs_pos] == ' ' {
                    rhs_pos += 1;
                }
                let Some(rhs) = parse_operand_at(&chars, rhs_pos, true) else {
                    break;
                };
                if chars
                    .get(rhs.end)
                    .is_some_and(|&nc| is_comparative_right_guard(nc))
                {
                    rhs_list.clear();
                    break;
                }
                cursor = rhs.end;
                rhs_list.push(rhs);
            }
            if !rhs_list.is_empty() {
                out.push_str(&lhs.formatted);
                for rhs in &rhs_list {
                    out.push(':');
                    out.push_str(&rhs.formatted);
                }
                i = cursor;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

// --- Grammar 5: Signed Numbers & Sub-zero Temperatures ----------------------

#[inline]
const fn is_signed_right_unit_or_op(ch: char) -> bool {
    matches!(
        ch,
        '度' | '摄'
            | '℃'
            | '°'
            | '楼'
            | '层'
            | '分'
            | '元'
            | '块'
            | '秒'
            | '米'
            | '厘'
            | '毫'
            | '倍'
            | '%'
            | '％'
            | '‰'
            | '+'
            | '-'
            | '×'
            | '÷'
            | '='
    )
}

fn reduce_signed_numbers(input: &str) -> String {
    if !input.contains('负') && !input.contains("零下") {
        return input.to_string();
    }
    let chars: Vec<char> = input.chars().collect();
    let n = chars.len();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;

    while i < n {
        // 1. `正负 <Num>` -> `±<Num>` (guarding `正负两极`).
        if i + 2 < n
            && chars[i] == '正'
            && chars[i + 1] == '负'
            && let Some(op) = parse_operand_at(&chars, i + 2, true)
        {
            let blocked_idiom = op.is_single_zh
                && chars
                    .get(op.end)
                    .is_some_and(|&nc| matches!(nc, '极' | '面' | '方' | '向' | '边'));
            if !blocked_idiom {
                out.push('±');
                out.push_str(&op.formatted);
                i = op.end;
                continue;
            }
        }
        // 2. `零下 <Num>` -> `-<Num>` (`零下五度 -> -5度`, `零下十二点五摄氏度 -> -12.5摄氏度`).
        if i + 2 < n
            && chars[i] == '零'
            && chars[i + 1] == '下'
            && let Some(op) = parse_operand_at(&chars, i + 2, true)
        {
            out.push('-');
            out.push_str(&op.formatted);
            i = op.end;
            continue;
        }
        // 3. `负 <Num>` -> `-<Num>` (strictly guarded against prose like `胜负一念之间`,
        //    `不负一心`).
        if chars[i] == '负'
            && i + 1 < n
            && (i == 0 || !matches!(chars[i - 1], '胜' | '不' | '正' | '减' | '肩' | '背'))
            && let Some(op) = parse_operand_at(&chars, i + 1, true)
        {
            let next_ch = chars.get(op.end).copied();
            let next_is_unit_or_boundary = next_ch.is_none_or(|nc| {
                is_signed_right_unit_or_op(nc)
                    || nc.is_ascii_alphabetic()
                    || matches!(nc, '，' | '。' | '；' | '、' | ',' | '.' | ';' | ')' | '）')
            });
            let safe_single = !op.is_single_zh
                || op.int_val == Some(10)
                || next_ch
                    .is_some_and(|nc| is_signed_right_unit_or_op(nc) || nc.is_ascii_alphabetic());
            if safe_single && next_is_unit_or_boundary {
                out.push('-');
                out.push_str(&op.formatted);
                i = op.end;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

// --- Grammar 6: Full Calendar Month-Day Dates (`三月八号 -> 3月8号`) --------

fn reduce_calendar_dates(input: &str) -> String {
    if !input.contains('月') || (!input.contains('日') && !input.contains('号')) {
        return input.to_string();
    }
    let chars: Vec<char> = input.chars().collect();
    let n = chars.len();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;

    while i < n {
        if let Some(month) = parse_operand_at(&chars, i, false)
            && month.int_val.is_some_and(|m| (1..=12).contains(&m))
            && chars.get(month.end) == Some(&'月')
            && let Some(day) = parse_operand_at(&chars, month.end + 1, false)
            && day.int_val.is_some_and(|d| (1..=31).contains(&d))
            && let Some(&suffix) = chars.get(day.end)
            && matches!(suffix, '日' | '号')
            && (month.script == NumScript::Chinese || day.script == NumScript::Chinese)
        {
            out.push_str(&month.formatted);
            out.push('月');
            out.push_str(&day.formatted);
            out.push(suffix);
            i = day.end + 1;
            continue;
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

// --- Grammar 7: Explicit ASCII & Unambiguous Compound SI Units --------------

/// Compound Chinese SI / physical units that have zero idiomatic or non-numeric prose collisions.
const UNAMBIGUOUS_ZH_SI_UNITS: &[&str] = &[
    "摄氏度",
    "华氏度",
    "千赫兹",
    "兆赫兹",
    "平方米",
    "立方米",
    "厘米",
    "毫米",
    "微米",
    "纳米",
    "千米",
    "公里",
    "千克",
    "公斤",
    "毫升",
    "毫秒",
    "微秒",
    "纳秒",
    "赫兹",
    "像素",
    "分贝",
    "英寸",
];

fn match_ascii_tech_unit(chars: &[char], pos: usize) -> Option<(String, usize, bool)> {
    let mut ustart = pos;
    if chars.get(ustart) == Some(&' ') {
        ustart += 1;
    }
    if ustart >= chars.len() || !chars[ustart].is_ascii_alphabetic() {
        return None;
    }
    let mut uend = ustart;
    while uend < chars.len() && chars[uend].is_ascii_alphabetic() {
        uend += 1;
    }
    if chars
        .get(uend)
        .is_some_and(|c| c.is_ascii_alphanumeric() || *c == '_')
    {
        return None;
    }
    let raw: String = chars[ustart..uend].iter().collect();
    let lower = raw.to_ascii_lowercase();
    if matches!(lower.as_str(), "bit" | "bits") {
        return Some((lower, uend, true));
    }
    let canonical = match lower.as_str() {
        "gb" => Some("GB"),
        "mb" => Some("MB"),
        "kb" => Some("KB"),
        "tb" => Some("TB"),
        "pb" => Some("PB"),
        "gib" => Some("GiB"),
        "mib" => Some("MiB"),
        "kib" => Some("KiB"),
        "hz" => Some("Hz"),
        "khz" => Some("kHz"),
        "mhz" => Some("MHz"),
        "ghz" => Some("GHz"),
        "ms" => Some("ms"),
        "us" => Some("us"),
        "ns" => Some("ns"),
        "fps" => Some("fps"),
        "px" => Some("px"),
        "pt" => Some("pt"),
        "db" => Some("dB"),
        "cu" => Some("CU"),
        "nm" => Some("nm"),
        "mm" => Some("mm"),
        "cm" => Some("cm"),
        "km" => Some("km"),
        "kg" => Some("kg"),
        _ => None,
    };
    if let Some(c) = canonical {
        return Some((c.to_string(), uend, false));
    }
    if matches!(raw.as_str(), "K" | "M" | "G" | "T" | "B" | "W" | "V" | "A") {
        return Some((raw, uend, false));
    }
    None
}

fn match_unambiguous_zh_si_unit(chars: &[char], pos: usize) -> Option<(&'static str, usize)> {
    if pos >= chars.len() {
        return None;
    }
    let window_end = (pos + 4).min(chars.len());
    let slice_str: String = chars[pos..window_end].iter().collect();
    for &unit in UNAMBIGUOUS_ZH_SI_UNITS {
        if slice_str.starts_with(unit) {
            return Some((unit, pos + unit.chars().count()));
        }
    }
    None
}

fn reduce_unit_quantities(input: &str) -> String {
    let chars: Vec<char> = input.chars().collect();
    let n = chars.len();
    let mut out = String::with_capacity(input.len() + 8);
    let mut i = 0usize;

    while i < n {
        let prev_is_ordinal = i > 0 && chars[i - 1] == '第';
        if !prev_is_ordinal
            && is_zh_int_char(chars[i])
            && let Some(op) = parse_operand_at(&chars, i, true)
        {
            if let Some((unit, unit_end, hyphen_bit)) = match_ascii_tech_unit(&chars, op.end) {
                if out
                    .chars()
                    .last()
                    .is_some_and(|c| c.is_ascii_alphanumeric())
                {
                    out.push(' ');
                }
                out.push_str(&op.formatted);
                if hyphen_bit {
                    out.push('-');
                }
                out.push_str(&unit);
                i = unit_end;
                continue;
            }
            if let Some((unit, unit_end)) = match_unambiguous_zh_si_unit(&chars, op.end) {
                out.push_str(&op.formatted);
                out.push_str(unit);
                i = unit_end;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

// --- Grammar 7: Single-Letter ASCII Technical Prefixes ----------------------

fn reduce_ascii_tech_prefixes(input: &str) -> String {
    if !input.bytes().any(|b| b.is_ascii_alphabetic()) {
        return input.to_string();
    }
    let chars: Vec<char> = input.chars().collect();
    let n = chars.len();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;

    while i < n {
        let ch = chars[i];
        let prev_is_ascii_alnum = i > 0 && chars[i - 1].is_ascii_alphanumeric();
        let is_tech_prefix = !prev_is_ascii_alnum
            && (ch.is_ascii_uppercase() || ch == 'v')
            && i + 1 < n
            && is_zh_int_char(chars[i + 1]);
        if is_tech_prefix && let Some(op) = parse_operand_at(&chars, i + 1, false) {
            let val = op.int_val.unwrap_or(u64::MAX);
            let single_ambiguous_yi_liang = op.is_single_zh && matches!(chars[i + 1], '一' | '两');
            let next_blocks_coll = chars.get(op.end).is_some_and(|&nc| {
                matches!(
                    nc,
                    '下' | '个'
                        | '次'
                        | '点'
                        | '起'
                        | '种'
                        | '般'
                        | '直'
                        | '样'
                        | '些'
                        | '定'
                        | '边'
                        | '会'
                        | '遍'
                        | '块'
                        | '步'
                        | '句'
                        | '段'
                        | '天'
                        | '年'
                        | '月'
                        | '周'
                        | '分'
                        | '秒'
                        | '倍'
                        | '半'
                        | '套'
                        | '份'
                        | '条'
                        | '张'
                        | '把'
                        | '位'
                        | '名'
                        | '只'
                        | '件'
                        | '家'
                        | '所'
                        | '台'
                        | '部'
                        | '颗'
                )
            });
            if val <= 999
                && !(single_ambiguous_yi_liang && next_blocks_coll)
                && !(chars[i + 1] == '两' && op.is_single_zh)
            {
                out.push(ch);
                out.push_str(&op.formatted);
                i = op.end;
                continue;
            }
        }
        out.push(ch);
        i += 1;
    }
    out
}

// --- Primitive 2: Canonical Multi-Digit Chinese Numerals --------------------

/// Closed timeless Chinese idiom / holiday lexicon containing multi-digit Chinese numerals that
/// must remain in Hanzi (`十万火急`, `三十六计`, `十一假期`, `一五一十`, etc.).
///
/// All single-digit idioms (`一心一意`, `第一性`), bare magnitudes (`千万`, `百年`, `千乘之国`),
/// and approximate pairs (`两三`, `一二十`, `两三百`) are already excluded structurally without
/// needing entries here.
fn is_multi_zh_fixed_idiom_or_holiday(chars: &[char], start: usize, end: usize) -> bool {
    const MULTI_ZH_FIXED: &[&str] = &[
        "十万火急",
        "十万八千里",
        "三十六计",
        "七十二变",
        "三百六十行",
        "十八般武艺",
        "十八层地狱",
        "二十四节气",
        "十二生肖",
        "十一假期",
        "十一黄金周",
        "双十一",
        "一五一十",
        "一二三四",
        "九九归一",
        "九十九步",
        "十全十美",
        "十拿九稳",
        "十二分",
        "七零八落",
        "八九不离十",
        "十有八九",
        "三六九等",
    ];
    let win_start = start.saturating_sub(3);
    let win_end = (end + 4).min(chars.len());
    let window: String = chars[win_start..win_end].iter().collect();
    MULTI_ZH_FIXED.iter().any(|p| window.contains(p))
}

/// Formats a canonical `MultiZh` span into idiomatic Arabic digits, preserving `万` scale when
/// lossless (`三万五 -> 3.5万`, `两百零五万 -> 205万`, `两万 -> 2万`) and exact integer digits
/// otherwise (`一万零三十五 -> 10035`, `一千 -> 1000`, `四零二 -> 402`).
fn format_canonical_multi_zh(slice: &[char]) -> Option<String> {
    let has_unit = slice.iter().any(|&c| zh_unit_val(c).is_some());
    if !has_unit {
        let has_code_marker = slice.iter().any(|&c| matches!(c, '零' | '〇' | '幺'));
        if slice.len() >= 4 || (slice.len() == 3 && has_code_marker) {
            let (_, digit_str, _) = parse_zh_int_slice(slice)?;
            return Some(digit_str);
        }
        return None;
    }

    if let Some(wan_pos) = slice.iter().position(|&c| c == '万')
        && wan_pos > 0
    {
        let upper = &slice[..wan_pos];
        let lower = &slice[wan_pos + 1..];
        let (upper_val, _, _) = parse_zh_int_slice(upper)?;
        if lower.is_empty() {
            return Some(format!("{upper_val}万"));
        }
        if lower.len() == 1
            && let Some(d) = zh_digit_val(lower[0])
            && d > 0
        {
            return Some(format!("{upper_val}.{d}万"));
        }
    }

    let (val, _, _) = parse_zh_int_slice(slice)?;
    Some(val.to_string())
}

fn has_quantitative_numeral_prefix(chars: &[char], start: usize) -> bool {
    const QUANTITATIVE_PREFIX_CHARS: &str = "第满减加乘除共约超达高低涨跌降升破剩花差赔赚收付\
        报扣抵省增限占含存有是为到至从每近逾足整号码款型版级区栋楼层室桌路线队班组批期卷集\
        章节条页行点分秒负正零多少了给要买卖";
    const QUANTITATIVE_PREFIX_WORDS: &[&str] = &[
        "大约",
        "大概",
        "一共",
        "总共",
        "超过",
        "高达",
        "达到",
        "低于",
        "高于",
        "一加",
        "华为",
        "小米",
        "苹果",
        "三星",
        "荣耀",
        "型号",
        "版本",
        "端口",
        "编号",
        "房间号",
    ];
    if start == 0 {
        return false;
    }
    let prev = chars[start - 1];
    if prev.is_ascii_alphanumeric() || QUANTITATIVE_PREFIX_CHARS.contains(prev) {
        return true;
    }
    let win_start = start.saturating_sub(3);
    let prefix: String = chars[win_start..start].iter().collect();
    QUANTITATIVE_PREFIX_WORDS
        .iter()
        .any(|p| prefix.ends_with(p))
}

fn is_modern_classifier_or_unit_char(next_ch: char, next2: Option<char>) -> bool {
    const MODERN_UNIT_OR_CLASSIFIER_CHARS: &str = "元块角毛圆美欧港英镑万亿个名位人口只头匹条\
        张把台部架辆艘列座栋间套件双对副支根棵朵颗粒片段节句字词行页篇本册卷集期版次遍趟场\
        局轮批组队班排连营团年月周天日号时刻秒毫微纳米厘公千克斤两吨升度伏瓦安赫像寸倍成折分\
        级档层楼室款种类样项道题门科家所户村镇县市省国左右多余以上下内外起止到至乘加减除比等\
        岁钱箱盒瓶杯碗盘袋包帧核线路步招";
    if next_ch == '回' {
        return next2 != Some('合');
    }
    MODERN_UNIT_OR_CLASSIFIER_CHARS.contains(next_ch)
}

/// Returns `true` when a bare 2-char round Chinese numeral (`八百`, `五百`, `三百`, `三千`,
/// `十万`, `十八`, `三十`, `四十`, `五十`, ...) is directly fused before a non-classifier Hanzi
/// content word without any quantitative prefix or classifier/unit anchor — the defining
/// grammatical signature of Classical/literary Chinese, idioms, proverbs, and tongue twisters
/// (`八百标兵奔北坡`, `八百壮士`, `五百罗汉`, `十八罗汉`, `三千越甲`, `三千佳丽`, `三千世界`,
/// `十万大军`, `三十而立`, `四十不惑`, `五十知天命`, `三百回合`, `八百里加急`, `飞流直下三千尺`).
///
/// Modern Chinese quantitative prose either uses a classifier/unit (`八百个标兵`, `八百名`,
/// `八百人`, `一千元`, `二十五个方案`, `十五分钟`, `一百二十八GB`) or a quantitative prefix
/// (`满三百减五十`, `满减三百`, `第三十七个`, `一加十三手机`), all of which continue to convert.
fn is_bare_classical_classifierless_numeral(chars: &[char], start: usize, end: usize) -> bool {
    let slice = &chars[start..end];
    if slice.len() != 2 || !slice.iter().any(|&c| zh_unit_val(c).is_some()) {
        return false;
    }
    let Some(&next_ch) = chars.get(end) else {
        return false;
    };
    if !('\u{4E00}'..='\u{9FA5}').contains(&next_ch) {
        return false;
    }
    if has_quantitative_numeral_prefix(chars, start) {
        return false;
    }
    !is_modern_classifier_or_unit_char(next_ch, chars.get(end + 1).copied())
}

/// Primitive 2: converts remaining unambiguous multi-digit Chinese numerals (`一千元 -> 1000元`,
/// `两千元 -> 2000元`, `满减三百 -> 满减300`, `第三十七个 -> 第37个`, `三万五 -> 3.5万`,
/// `四零二 -> 402`, `二零二六 -> 2026`) under strictly five orthogonal exclusion predicates:
/// - **E1 (Approximates)**: adjacent `几` (`几十`, `二十几`), `百八十`, or `ApproxPair` + unit
///   (`两三百`, `一二十`, already tokenized separately by `scan_int_spans`).
/// - **E2 (Clock/lunar pair uniformity)**: `<zh_hour>点<zh_min>` (`八点十五`, `零点十五分`) and
///   bare lunar `<zh_month>月<zh_day>` without `日`/`号` (`八月十五`).
/// - **E3 (Bare magnitude)**: spans starting with bare `百`/`千`/`万` (`百年`, `千万`, `千乘之国`).
/// - **E4 (Fixed idiom/holiday lexicon)**: closed timeless table in
///   [`is_multi_zh_fixed_idiom_or_holiday`].
/// - **E5 (Classical classifier-less bare round numeral)**: bare 2-char round numerals fused
///   directly before a non-classifier Hanzi word without a quantitative prefix (`八百标兵奔北坡`,
///   `八百壮士`, `五百罗汉`, `十八罗汉`, `三千越甲`, `十万大军`, `三十而立`, `三百回合`).
fn reduce_canonical_multi_zh_numerals(input: &str) -> String {
    let chars: Vec<char> = input.chars().collect();
    let n = chars.len();
    let spans = scan_int_spans(&chars);
    if !spans
        .iter()
        .any(|s| s.script == NumScript::Chinese && !s.is_single_zh)
    {
        return input.to_string();
    }

    let mut out = String::with_capacity(input.len());
    let mut cursor = 0usize;

    for span in &spans {
        if span.script != NumScript::Chinese
            || span.is_single_zh
            || span.is_bare_magnitude
            || span.is_approx_pair
        {
            continue;
        }
        let prev_is_approx = span.start > 0 && matches!(chars[span.start - 1], '几' | '百');
        let next_is_ji = chars.get(span.end) == Some(&'几');
        if prev_is_approx || next_is_ji {
            continue;
        }
        let prev_is_zh_clock_or_lunar = span.start >= 2
            && ((chars[span.start - 1] == '点' && is_zh_int_char(chars[span.start - 2]))
                || (chars[span.start - 1] == '月'
                    && (is_zh_int_char(chars[span.start - 2])
                        || matches!(chars[span.start - 2], '正' | '腊'))));
        if prev_is_zh_clock_or_lunar {
            continue;
        }
        if is_multi_zh_fixed_idiom_or_holiday(&chars, span.start, span.end) {
            continue;
        }
        if is_bare_classical_classifierless_numeral(&chars, span.start, span.end) {
            continue;
        }
        let slice = &chars[span.start..span.end];
        let Some(formatted) = format_canonical_multi_zh(slice) else {
            continue;
        };

        for &ch in &chars[cursor..span.start] {
            out.push(ch);
        }
        out.push_str(&formatted);
        cursor = span.end;
    }

    if cursor == 0 {
        return input.to_string();
    }
    for &ch in &chars[cursor..n] {
        out.push(ch);
    }
    out
}

// ============================================================================
// Class-B Exclusion-Based Pass-2 Gate (Built on the Exact Same IntSpan Lexer)
// ============================================================================

/// Single-character physical, duration, or currency units that signal a numeric measurement even
/// when paired with a single-character Chinese numeral (`五米`, `三秒`, `八度`, `六克`).
#[inline]
fn is_single_char_measurement_unit(chars: &[char], pos: usize) -> bool {
    if pos >= chars.len() {
        return false;
    }
    match chars[pos] {
        '米' | '吨' | '升' | '伏' | '瓦' | '安' => {
            // Avoid `大米` / `一米阳光`? `米` after numeral is overwhelmingly measurement (`五米`).
            true
        }
        '秒' => {
            // `三秒`, `五秒钟`, excluding `秒杀`.
            chars.get(pos + 1) != Some(&'杀')
        }
        '克' => {
            // `五克`, excluding `克服` / `克隆`.
            !matches!(chars.get(pos + 1), Some('服' | '隆'))
        }
        '度' => {
            // `五度`, excluding `一度认为` / `一度电`? Wait: `一度` is often figurative
            // (`一度认为`).
            pos > 0 && chars[pos - 1] != '一'
        }
        '分' => chars.get(pos + 1) == Some(&'钟'),
        '小' => chars.get(pos + 1) == Some(&'时'),
        '块' => chars.get(pos + 1) == Some(&'钱'),
        '美' | '欧' => chars.get(pos + 1) == Some(&'元'),
        '港' => chars.get(pos + 1) == Some(&'币'),
        _ => false,
    }
}

/// Checks whether a span at `[start, end)` sits inside a protected Chinese fixed expression or
/// idiom (`第一性`, `千乘之国`, `千乘万骑`, `万无一失`, `十分重要`, `十足`).
fn is_inside_protected_idiom(chars: &[char], start: usize, end: usize) -> bool {
    const PROTECTED_PATTERNS: &[&str] = &[
        "第一性",
        "千乘之国",
        "千乘万骑",
        "万乘之尊",
        "万无一失",
        "千方百计",
        "百发百中",
        "十全十美",
        "一心一意",
        "三言两语",
        "五花八门",
        "七上八下",
        "九牛一毛",
        "半斤八两",
        "说一不二",
        "独一无二",
        "一举两得",
        "一模一样",
        "一五一十",
        "千山万水",
        "成千上万",
    ];

    // 1. Exact span-aligned 2-char lexicalized words (`十分重要` / `十足`, never colliding with
    //    `二十分钟` or `十分钟`).
    let slice = &chars[start..end];
    if slice == ['十'] {
        if chars.get(end) == Some(&'分') && chars.get(end + 1) != Some(&'钟') {
            return true;
        }
        if chars.get(end) == Some(&'足') {
            return true;
        }
    }

    // 2. Multi-character fixed idioms (`第一性`, 4-char idioms).
    let win_start = start.saturating_sub(3);
    let win_end = (end + 3).min(chars.len());
    let window: String = chars[win_start..win_end].iter().collect();
    PROTECTED_PATTERNS.iter().any(|p| window.contains(p))
}

/// Fast `< 0.01 ms` exclusion-based Pass-2 numeric gate built on [`scan_int_spans`]
/// (`clade:RFC-112`).
///
/// Returns `true` whenever `draft` contains a spoken Chinese numeral span that warrants either
/// deterministic Class-A ITN or Pass-2 (`Rewrite-LoRA`) semantic Arabic-vs-Hanzi arbitration:
/// - Any non-idiom multi-character Chinese numeral run (`三十七`, `四零二`, `二零二六`, `三万五`),
///   excluding bare approximate pairs (`两三`) without numeric operators/units;
/// - Any non-bare-magnitude Chinese numeral span (including single-character numerals)
///   participating in a numeric context: arithmetic/ratio/range operator
///   (`乘`/`除以`/`加`/`减`/`比`/`到`/`至`), decimal/clock-minute `点 + digit`, percentage/permille
///   (`百分之`/`千分之`), signed prefix (`负`/`零下`/`正负`), full month-day date (`三月八号`), or
///   explicit SI/ASCII/measurement unit (`八厘米`, `五米`, `三秒`, `六十四GB`).
///
/// Everyday Chinese prose with incidental single numerals (`今天下午三点在二号会议室同步一下上线
/// 进度。`, `千乘之国`, `乘车去机场`, `第一性原理`) returns `false` so high-confidence utterances
/// keep fast-path zero-Pass-2 latency.
#[must_use]
pub fn contains_candidate_spoken_chinese_number(draft: &str) -> bool {
    let chars: Vec<char> = draft.chars().collect();
    let n = chars.len();
    let spans = scan_int_spans(&chars);
    if spans.is_empty() {
        return false;
    }

    for (idx, span) in spans.iter().enumerate() {
        if span.script != NumScript::Chinese {
            continue;
        }
        if span.is_bare_magnitude
            || is_inside_protected_idiom(&chars, span.start, span.end)
            || is_multi_zh_fixed_idiom_or_holiday(&chars, span.start, span.end)
            || is_bare_classical_classifierless_numeral(&chars, span.start, span.end)
        {
            continue;
        }

        // 1. Multi-character Chinese numeral run (`三十七`, `四零二`, `二十五`, `三万五`,
        //    `一百二十`), excluding standalone approx pairs (`两三`, `三五`) unless paired with a
        //    numeric operator/unit below.
        if !span.is_single_zh && !span.is_approx_pair {
            return true;
        }

        // 2. Spoken percentage / permille prefix (`百分之五`, `千分之五`).
        if span.start >= 3
            && chars[span.start - 2] == '分'
            && chars[span.start - 1] == '之'
            && matches!(chars[span.start - 3], '百' | '千')
        {
            return true;
        }

        // 3. Signed / sub-zero prefix (`负五度`, `零下三度`, `正负三`).
        if span.start >= 2
            && ((chars[span.start - 2] == '零' && chars[span.start - 1] == '下')
                || (chars[span.start - 2] == '正' && chars[span.start - 1] == '负'))
        {
            return true;
        }
        if span.start >= 1
            && chars[span.start - 1] == '负'
            && (span.start < 2 || !matches!(chars[span.start - 2], '胜' | '不'))
            && chars
                .get(span.end)
                .is_none_or(|&nc| is_signed_right_unit_or_op(nc) || nc.is_ascii_alphabetic())
        {
            return true;
        }

        // 4. Decimal or clock-minutes `Num + 点 + digit/十` (`零点五`, `三点一四`, `八点十五`).
        if span.end + 1 < n
            && chars[span.end] == '点'
            && (zh_digit_val(chars[span.end + 1]).is_some()
                || chars[span.end + 1] == '十'
                || chars[span.end + 1].is_ascii_digit())
        {
            return true;
        }

        // 5. Explicit SI, measurement, or ASCII technical unit (`八厘米`, `五米`, `三秒`, `四K`,
        //    `三bit`, `五分钟`).
        if !span.is_approx_pair
            && (match_unambiguous_zh_si_unit(&chars, span.end).is_some()
                || match_ascii_tech_unit(&chars, span.end).is_some()
                || is_single_char_measurement_unit(&chars, span.end))
        {
            return true;
        }

        // 6. Full month-day date (`三月八号`, `五月一日`).
        if span.end + 2 < n
            && chars[span.end] == '月'
            && is_zh_int_char(chars[span.end + 1])
            && matches!(chars[span.end + 2], '日' | '号' | '十')
        {
            return true;
        }

        // 7. Binary numeric relation with an adjacent non-bare-magnitude span (either Chinese or
        //    Arabic): arithmetic (`乘`/`乘以`/`除以`/`加`/`减`), ratio (`比`), or range
        //    (`到`/`至`).
        if !span.is_approx_pair {
            if let Some(next_span) = spans.get(idx + 1)
                && !next_span.is_bare_magnitude
                && !next_span.is_approx_pair
                && span_connector_is_numeric(&chars, span.end, next_span.start, next_span.end)
            {
                return true;
            }
            if idx > 0 {
                let prev_span = &spans[idx - 1];
                if !prev_span.is_bare_magnitude
                    && !prev_span.is_approx_pair
                    && span_connector_is_numeric(&chars, prev_span.end, span.start, span.end)
                {
                    return true;
                }
            }
        }
    }

    false
}

/// Checks whether the text strictly between two adjacent [`IntSpan`]s is a numeric binary operator
/// (`乘`, `乘以`, `除以`, `加`, `加上`, `减`, `减去`, `比`, `到`, `至`).
fn span_connector_is_numeric(
    chars: &[char],
    left_end: usize,
    right_start: usize,
    right_end: usize,
) -> bool {
    if right_start <= left_end || right_start - left_end > 4 {
        return false;
    }
    let gap: String = chars[left_end..right_start]
        .iter()
        .filter(|c| !c.is_whitespace())
        .collect();
    match gap.as_str() {
        "乘" | "乘以" | "除以" | "加" | "加上" | "减" | "减去" | "到" | "至" => true,
        "比" => !chars
            .get(right_end)
            .is_some_and(|&nc| is_comparative_right_guard(nc)),
        _ => false,
    }
}

/// Extracts the canonical ordered sequence of numeric operand values from a math/ratio block
/// (handling both Chinese positional boundaries like `十四` | `三` and Arabic decimals/integers).
///
/// Used by `numeric_guard::verify_and_repair_numeric_fidelity` to enforce the Global
/// Number-Sequence Conservation Law: Pass 2 is strictly forbidden from dropping, inventing, or
/// mutating operands inside a structured mathematical expression without a spoken self-repair cue.
#[must_use]
pub(crate) fn extract_expression_operand_values(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut vals = Vec::new();
    let mut i = 0usize;
    let mut last_consumed_end: Option<usize> = None;

    while i < n {
        let at_consumed = last_consumed_end == Some(i);
        if let Some(op) = parse_operand_at_with_boundary(&chars, i, true, at_consumed) {
            let skip_prose = op.is_single_zh
                && (is_inside_protected_idiom(&chars, i, op.end)
                    || (op.int_val.is_some_and(|v| v <= 2)
                        && chars
                            .get(op.end)
                            .is_some_and(|&nc| matches!(nc, '个' | '下' | '起' | '般' | '共'))));
            if !skip_prose {
                vals.push(op.formatted);
            }
            last_consumed_end = Some(op.end);
            i = op.end;
            continue;
        }
        i += 1;
    }
    vals
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn structured_numeric_itn_covers_all_closed_class_a_families() {
        // 1. Arithmetic, dimensions & equations (`×`, `÷`, `+`, `-`, `=`).
        assert_eq!(normalize_structured_numeric_itn("八乘十四"), "8×14");
        assert_eq!(
            normalize_structured_numeric_itn("尺寸是八乘十四厘米。"),
            "尺寸是8×14厘米。"
        );
        assert_eq!(normalize_structured_numeric_itn("八乘以十四"), "8×14");
        assert_eq!(normalize_structured_numeric_itn("三乘四乘五"), "3×4×5");
        assert_eq!(
            normalize_structured_numeric_itn("分辨率一千九百二十乘一千零八十"),
            "分辨率1920×1080"
        );
        assert_eq!(
            normalize_structured_numeric_itn("三点五乘两点二"),
            "3.5×2.2"
        );
        assert_eq!(normalize_structured_numeric_itn("8乘十四"), "8×14");
        assert_eq!(normalize_structured_numeric_itn("八乘14"), "8×14");
        assert_eq!(normalize_structured_numeric_itn("八加十四"), "8+14");
        assert_eq!(normalize_structured_numeric_itn("三加五等于八"), "3+5=8");
        assert_eq!(normalize_structured_numeric_itn("十减三"), "10-3");
        assert_eq!(
            normalize_structured_numeric_itn("一百除以四等于二十五"),
            "100÷4=25"
        );
        assert_eq!(
            normalize_structured_numeric_itn("八乘十四等于一百一十二"),
            "8×14=112"
        );
        assert_eq!(normalize_structured_numeric_itn("三减五等于负二"), "3-5=-2");

        // 2. Ratios & aspect ratios (`:`).
        assert_eq!(
            normalize_structured_numeric_itn("十六比九的屏幕"),
            "16:9的屏幕"
        );
        assert_eq!(normalize_structured_numeric_itn("四比三画幅"), "4:3画幅");
        assert_eq!(
            normalize_structured_numeric_itn("一比一百的模型"),
            "1:100的模型"
        );
        assert_eq!(normalize_structured_numeric_itn("一比一复刻"), "1:1复刻");
        assert_eq!(
            normalize_structured_numeric_itn("比分是二比零"),
            "比分是2:0"
        );

        // 3. Percentages & permille (`%`, `‰`).
        assert_eq!(
            normalize_structured_numeric_itn("准确率百分之九十八点八"),
            "准确率98.8%"
        );
        assert_eq!(normalize_structured_numeric_itn("千分之五"), "5‰");
        assert_eq!(normalize_structured_numeric_itn("千分之三点二"), "3.2‰");

        // 4. Signed numbers & sub-zero temperatures (`-`, `±`).
        assert_eq!(normalize_structured_numeric_itn("零下五度"), "-5度");
        assert_eq!(
            normalize_structured_numeric_itn("零下十二点五摄氏度"),
            "-12.5摄氏度"
        );
        assert_eq!(normalize_structured_numeric_itn("负三点五"), "-3.5");
        assert_eq!(normalize_structured_numeric_itn("负五度"), "-5度");
        assert_eq!(
            normalize_structured_numeric_itn("停车场在负二层"),
            "停车场在-2层"
        );
        assert_eq!(
            normalize_structured_numeric_itn("误差正负零点五"),
            "误差±0.5"
        );

        // 5. Dotted versions & decimals (preserving clock times).
        assert_eq!(
            normalize_structured_numeric_itn("零点一九点一版本"),
            "0.19.1版本"
        );
        assert_eq!(
            normalize_structured_numeric_itn(
                "Qwen3 ASR零点六B模型，速度提升了两点五倍，只需零点三秒，占用约一点八GB。"
            ),
            "Qwen3 ASR0.6B模型，速度提升了2.5倍，只需0.3秒，占用约1.8GB。"
        );

        // 6. Unambiguous ASCII & compound SI units + tech prefixes.
        assert_eq!(
            normalize_structured_numeric_itn(
                "M5 Pro六十四GB释放实力，三bit五十一K四bit完整一百五十一K词表。"
            ),
            "M5 Pro 64GB释放实力，3-bit 51K 4-bit完整151K词表。"
        );
        assert_eq!(
            normalize_structured_numeric_itn("长八厘米宽三毫米，重六公斤，延迟三毫秒。"),
            "长8厘米宽3毫米，重6公斤，延迟3毫秒。"
        );
        assert_eq!(
            normalize_structured_numeric_itn("P零、P一都可以做，M五 Pro和H一百也行。"),
            "P0、P1都可以做，M5 Pro和H100也行。"
        );
    }

    #[test]
    fn structured_numeric_itn_guards_idioms_prose_brands_and_discounts() {
        // Classical idioms & prose
        assert_eq!(normalize_structured_numeric_itn("千乘之国"), "千乘之国");
        assert_eq!(normalize_structured_numeric_itn("千乘万骑"), "千乘万骑");
        assert_eq!(
            normalize_structured_numeric_itn("乘坐地铁去机场"),
            "乘坐地铁去机场"
        );
        assert_eq!(normalize_structured_numeric_itn("乘风破浪"), "乘风破浪");
        // Approx pairs
        assert_eq!(normalize_structured_numeric_itn("两三乘四"), "两三乘四");
        assert_eq!(normalize_structured_numeric_itn("两三公里"), "两三公里");
        assert_eq!(normalize_structured_numeric_itn("三五厘米"), "三五厘米");
        // E-commerce discount (`满三百减五十` converts numerals to `满300减50`, NEVER `满300-50`)
        assert_eq!(
            normalize_structured_numeric_itn("满三百减五十"),
            "满300减50"
        );
        // Concatenated spoken expressions without ASR pause punctuation (`八乘十四三加五等于八。`)
        assert_eq!(
            normalize_structured_numeric_itn("八乘十四三加五等于八。"),
            "8×14，3+5=8。"
        );
        // Live flight-recorder #3064 combined sentence
        assert_eq!(
            normalize_structured_numeric_itn("零下五度长八厘米宽三毫米千分之五满三百减五十。"),
            "-5度长8厘米宽3毫米5‰满300减50。"
        );
        // Live flight-recorder #3068: multi-digit cardinals convert deterministically while
        // single-digit `两个人` stays natural Chinese.
        assert_eq!(
            normalize_structured_numeric_itn(
                "今天我进店消费了一千元乘以两个人，相当于花费了两千元，但是满减三百。"
            ),
            "今天我进店消费了1000元乘以两个人，相当于花费了2000元，但是满减300。"
        );
        // Primitive 2 canonical multi-digit numerals: ordinals, scale-preserving `万`, exact
        // internal zeros, digit strings, and full calendar dates.
        assert_eq!(
            normalize_structured_numeric_itn("这是第三十七个问题，总共有二十五个方案。"),
            "这是第37个问题，总共有25个方案。"
        );
        assert_eq!(
            normalize_structured_numeric_itn(
                "预算大概三万五左右，今年营收达到两百零五万，一共花了一万零三十五块。"
            ),
            "预算大概3.5万左右，今年营收达到205万，一共花了10035块。"
        );
        assert_eq!(
            normalize_structured_numeric_itn(
                "房间号是四零二，从二零二六年开始，接口报了四零四错误，端口八零八零。"
            ),
            "房间号是402，从2026年开始，接口报了404错误，端口8080。"
        );
        assert_eq!(
            normalize_structured_numeric_itn("三月八号正式发布，十月一日放假，八月十五中秋节。"),
            "3月8号正式发布，10月1日放假，八月十五中秋节。"
        );
        // Phone brand (`一加十三` MUST NOT become `1+13`; Primitive 2 renders canonical `一加13`).
        assert_eq!(
            normalize_structured_numeric_itn("一加十三手机"),
            "一加13手机"
        );
        // E1 approximates & E4 closed idiom/holiday lexicon stay intact.
        assert_eq!(
            normalize_structured_numeric_itn(
                "两三百人，一二十个，几十万，二十几个方案，百八十块。"
            ),
            "两三百人，一二十个，几十万，二十几个方案，百八十块。"
        );
        assert_eq!(
            normalize_structured_numeric_itn(
                "十万火急，三十六计，七十二变，十一假期，双十一，一五一十。"
            ),
            "十万火急，三十六计，七十二变，十一假期，双十一，一五一十。"
        );
        // E5 classical/literary classifier-less bare round numerals stay Hanzi, while
        // modern classifier/unit equivalents still convert to Arabic.
        for literary in [
            "八百标兵奔北坡。",
            "八百壮士守四行。",
            "五百罗汉和十八罗汉。",
            "三千越甲可吞吴，飞流直下三千尺。",
            "三十而立，四十不惑，五十知天命。",
            "大战三百回合，十万大军压境，八百里加急。",
        ] {
            assert_eq!(
                normalize_structured_numeric_itn(literary),
                literary,
                "literary classifier-less numeral should stay Hanzi: {literary}"
            );
        }
        assert_eq!(
            normalize_structured_numeric_itn("八百个标兵，八百名士兵，八百人。"),
            "800个标兵，800名士兵，800人。"
        );
        // Comparative `比` (`五比三大` must NOT become `5:3大`)
        assert_eq!(normalize_structured_numeric_itn("五比三大"), "五比三大");
        assert_eq!(normalize_structured_numeric_itn("三比两个多"), "三比两个多");
        // Prose `负` / `正负`
        assert_eq!(
            normalize_structured_numeric_itn("胜负一念之间"),
            "胜负一念之间"
        );
        assert_eq!(
            normalize_structured_numeric_itn("正负两极分化"),
            "正负两极分化"
        );
        // Clock times & everyday collocations
        assert_eq!(
            normalize_structured_numeric_itn(
                "今天下午三点半，明天早上八点十五出发，现在两点钟，零点十五分到了，他有一点累。"
            ),
            "今天下午三点半，明天早上八点十五出发，现在两点钟，零点十五分到了，他有一点累。"
        );
        assert_eq!(
            normalize_structured_numeric_itn("A一下B一个不动，AI一般，UI一个，GPU一直跑。"),
            "A一下B一个不动，AI一般，UI一个，GPU一直跑。"
        );
    }

    #[test]
    fn exclusion_gate_covers_all_numeric_families_and_skips_plain_prose() {
        // Positives across all families (including single-digit ops, ranges, SI units, signed)
        for s in [
            "这是第三十七个问题。",
            "会议室在B座四零二。",
            "总共有二十五个方案。",
            "准确率达到百分之九十五。",
            "千分之五的误差。",
            "明天早上八点十五开会。",
            "三月八号正式发布。",
            "八乘十四",
            "八乘四",
            "三乘五",
            "8乘四",
            "八加五",
            "十减三",
            "九除以三",
            "十六比九",
            "四比三",
            "负五度",
            "零下三度",
            "三到五天",
            "八厘米",
            "五米",
            "三秒",
            "六公斤",
            "五分钟",
            "十分钟",
            "二十分钟",
            "一万一千",
            "一千万",
        ] {
            assert!(
                contains_candidate_spoken_chinese_number(s),
                "expected gate=true for {s:?}"
            );
        }

        // Negatives: everyday prose, idioms, bare magnitudes, comparative prose
        for s in [
            "今天下午三点在二号会议室同步一下上线进度。",
            "我们直接开始今天的评审吧。",
            "你把代码推送到主分支就行。",
            "从第一性原理出发思考这个问题。",
            "乘车去机场",
            "乘风破浪",
            "千乘之国",
            "千乘万骑",
            "胜负一念之间",
            "两三个人",
            "十分重要",
            "信心十足",
            "千万别忘了",
            "万一出错了",
            "八百标兵奔北坡。",
            "八百壮士守四行。",
            "十万火急，三十六计。",
        ] {
            assert!(
                !contains_candidate_spoken_chinese_number(s),
                "expected gate=false for {s:?}"
            );
        }

        // Idempotency: running structured ITN twice produces identical output across all families.
        for s in [
            "尺寸是八乘十四厘米，屏幕十六比九，温度零下五度，准确率百分之九十八点八，\
             误差正负零点五。",
            "三加五等于八，一百除以四等于二十五，M5 Pro六十四GB，P零到P二。",
        ] {
            let once = normalize_structured_numeric_itn(s);
            let twice = normalize_structured_numeric_itn(&once);
            assert_eq!(once, twice, "ITN must be strictly idempotent for {s:?}");
        }
    }
}
