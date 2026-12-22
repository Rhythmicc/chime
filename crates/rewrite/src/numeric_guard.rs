//! Deterministic Chinese-to-Arabic numeric fidelity guard and Pass-2 candidate gate
//! (`clade:RFC-112`).
//!
//! Architectural split (Neuro-Symbolic Layer 1):
//! - The neural `Rewrite-LoRA` (`v16+`) decides *whether* a spoken Chinese number should become
//!   Arabic numerals based on discourse semantics (e.g. `第三十七个 -> 第37个`, `四零二 -> 402` vs.
//!   idioms/proper nouns/approximations `第一性原理`, `三言两语`, `两三个`, `一个人`).
//! - Whenever the model elects to convert a Chinese numeral span into Arabic numerals, this module
//!   verifies exact arithmetic / digit-by-digit parity and deterministically repairs carry/drop
//!   errors (e.g. `一万零三十五 -> 1035` repaired to `10035`, dropped phone digits restored).

use std::cmp::Ordering;

/// Explicit self-repair cues indicating the speaker intentionally changed a value mid-utterance.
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
    "其实",
    "而是",
];

/// Returns `true` if `ch` is a spoken Chinese digit or magnitude/decimal character.
#[must_use]
pub const fn is_zh_numeral_char(ch: char) -> bool {
    matches!(
        ch,
        '零' | '〇'
            | '一'
            | '二'
            | '两'
            | '三'
            | '四'
            | '五'
            | '六'
            | '七'
            | '八'
            | '九'
            | '十'
            | '百'
            | '千'
            | '万'
            | '亿'
            | '幺'
    )
}

const fn zh_digit_value(ch: char) -> Option<u8> {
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

/// Computes the exact character-count compression slack attributable strictly to verified
/// Chinese-to-Arabic numeric conversions between `draft` and `repaired` (`clade:RFC-112`).
///
/// Unrelated clause deletions never gain extra slack when Chinese numerals were left unconverted.
#[must_use]
pub fn verified_numeric_compression_slack(draft: &str, repaired: &str) -> usize {
    if draft == repaired || !repaired.bytes().any(|b| b.is_ascii_digit()) {
        return 0;
    }
    let src: Vec<char> = draft.chars().collect();
    let dst: Vec<char> = repaired.chars().collect();
    let ops = diff_char_blocks(&src, &dst);
    let mut slack = 0usize;
    for op in ops {
        if let DiffOp::Replace(i1, i2, j1, j2) = op {
            if touches_external_numeric_boundary(&src, i1, i2, &dst, j1, j2) {
                continue;
            }
            let before: String = src[i1..i2].iter().collect();
            let after: String = dst[j1..j2].iter().collect();
            if parse_zh_number(before.trim()).is_some()
                && parse_arabic_number(after.trim()).is_some()
            {
                let before_len = i2.saturating_sub(i1);
                let after_len = j2.saturating_sub(j1);
                slack = slack.saturating_add(before_len.saturating_sub(after_len));
            }
        }
    }
    slack
}

const fn is_boundary_numeric_char(ch: char) -> bool {
    (is_zh_numeral_char(ch) && !matches!(ch, '万' | '亿')) || ch.is_ascii_digit()
}

fn touches_external_numeric_boundary(
    src: &[char],
    i1: usize,
    i2: usize,
    dst: &[char],
    j1: usize,
    j2: usize,
) -> bool {
    (i1 > 0 && is_boundary_numeric_char(src[i1 - 1]))
        || (i2 < src.len() && is_boundary_numeric_char(src[i2]))
        || (j1 > 0 && is_boundary_numeric_char(dst[j1 - 1]))
        || (j2 < dst.len() && is_boundary_numeric_char(dst[j2]))
}

/// Fast `< 0.01 ms` read-only gate for `should_skip_pass2_high_confidence` (`clade:RFC-112`):
/// returns `true` when `draft` contains a spoken Chinese numeral pattern that warrants sending the
/// utterance to Pass 2 (`Rewrite-LoRA`) for semantic Arabic-vs-Hanzi arbitration instead of
/// short-circuiting Pass 2.
#[must_use]
pub fn contains_candidate_spoken_chinese_number(draft: &str) -> bool {
    let chars: Vec<char> = draft.chars().collect();
    let n = chars.len();
    for i in 0..n {
        let ch = chars[i];
        // 1. Multi-digit ordinal `第 + >=2 numeral chars` (`第三十七个`, `第十二章`).
        if ch == '第'
            && i + 2 < n
            && is_zh_numeral_char(chars[i + 1])
            && is_zh_numeral_char(chars[i + 2])
        {
            return true;
        }
        // 2. Spoken percentage `百分之 + numeral`.
        if ch == '百'
            && i + 3 < n
            && chars[i + 1] == '分'
            && chars[i + 2] == '之'
            && is_zh_numeral_char(chars[i + 3])
        {
            return true;
        }
        if !is_zh_numeral_char(ch) && !ch.is_ascii_digit() {
            continue;
        }
        // 6. Spoken multiplication / division expression (`八乘十四`, `三乘五`, `8乘四`,
        //    `九除以三`), excluding bare classical magnitude heads (`千乘之国`, `千乘万骑`).
        let is_bare_mag_head = matches!(ch, '百' | '千' | '万')
            && (i == 0 || (!is_zh_numeral_char(chars[i - 1]) && !chars[i - 1].is_ascii_digit()));
        if !is_bare_mag_head && i + 2 < n && chars[i + 1] == '乘' {
            let rhs_idx = if i + 3 < n && chars[i + 2] == '以' {
                i + 3
            } else {
                i + 2
            };
            if rhs_idx < n
                && (is_zh_numeral_char(chars[rhs_idx]) || chars[rhs_idx].is_ascii_digit())
            {
                return true;
            }
        }
        if !is_bare_mag_head
            && i + 3 < n
            && chars[i + 1] == '除'
            && chars[i + 2] == '以'
            && (is_zh_numeral_char(chars[i + 3]) || chars[i + 3].is_ascii_digit())
        {
            return true;
        }
        if !is_zh_numeral_char(ch) {
            continue;
        }
        // 3. Any contiguous run of >= 2 Chinese numeral characters (`三十七`, `四零二`, `二零二六`,
        //    `一百二十`, `三万五`, `一三八...`).
        if i + 1 < n && is_zh_numeral_char(chars[i + 1]) {
            return true;
        }
        // 4. Decimal or clock minutes `digit + 点 + digit/十` (`零点五`, `三点一四`, `八点十五`).
        if i + 2 < n
            && chars[i + 1] == '点'
            && (zh_digit_value(chars[i + 2]).is_some() || chars[i + 2] == '十')
        {
            return true;
        }
        // 5. Full month-day date (`三月八号`, `五月一日`).
        if i + 3 < n
            && chars[i + 1] == '月'
            && is_zh_numeral_char(chars[i + 2])
            && matches!(chars[i + 3], '日' | '号' | '十')
        {
            return true;
        }
    }
    false
}

/// Exact rational representation `num / 10^scale` for lossless numeric comparison without float
/// rounding drift.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ExactDecimal {
    num: u128,
    scale: u32,
}

impl ExactDecimal {
    fn from_int(v: u128) -> Self {
        Self { num: v, scale: 0 }
    }

    fn normalized(mut self) -> Self {
        while self.scale > 0 && self.num.is_multiple_of(10) {
            self.num /= 10;
            self.scale -= 1;
        }
        if self.num == 0 {
            self.scale = 0;
        }
        self
    }

    fn mul_pow10(self, exp: u32) -> Option<Self> {
        if exp >= self.scale {
            let factor = 10u128.checked_pow(exp - self.scale)?;
            Some(Self {
                num: self.num.checked_mul(factor)?,
                scale: 0,
            })
        } else {
            Some(
                Self {
                    num: self.num,
                    scale: self.scale - exp,
                }
                .normalized(),
            )
        }
    }

    fn eq_value(self, other: Self) -> bool {
        let a = self.normalized();
        let b = other.normalized();
        a == b
    }

    fn format_plain(self) -> String {
        let n = self.normalized();
        if n.scale == 0 {
            return n.num.to_string();
        }
        let s = n.num.to_string();
        let scale = n.scale as usize;
        if s.len() <= scale {
            format!("0.{}{s}", "0".repeat(scale - s.len()))
        } else {
            let split = s.len() - scale;
            format!("{}.{}", &s[..split], &s[split..])
        }
    }

    fn format_with_unit(self, unit: char) -> Option<String> {
        let unit_exp = match unit {
            '万' => 4u32,
            '亿' => 8u32,
            _ => return None,
        };
        let shifted = Self {
            num: self.num,
            scale: self.scale.checked_add(unit_exp)?,
        }
        .normalized();
        Some(format!("{}{unit}", shifted.format_plain()))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ParsedZhNumber {
    /// Digit-by-digit code/ID/year/phone string (`四零二` -> `"402"`).
    DigitString(String),
    /// Cardinal / decimal numeric value with optional trailing `万`/`亿` preference.
    Quantity {
        value: ExactDecimal,
        preferred_unit: Option<char>,
        is_percent: bool,
    },
}

fn parse_zh_section_under_10000(chars: &[char]) -> Option<(u128, Option<u32>)> {
    if chars.is_empty() {
        return None;
    }
    let mut total: u128 = 0;
    let mut pending_digit: Option<u128> = None;
    let mut last_unit_exp: Option<u32> = None;
    let mut saw_zero = false;
    let mut saw_any_unit = false;

    for &ch in chars {
        if let Some(d) = zh_digit_value(ch) {
            if d == 0 {
                if pending_digit.is_some() {
                    return None;
                }
                saw_zero = true;
            } else {
                if pending_digit.is_some() {
                    // Two consecutive non-zero digits without a multiplier is not a valid cardinal
                    // section (e.g. `两三` approximation or digit string).
                    return None;
                }
                pending_digit = Some(u128::from(d));
            }
            continue;
        }
        let (unit_val, exp) = match ch {
            '十' => (10u128, 1u32),
            '百' => (100u128, 2u32),
            '千' => (1000u128, 3u32),
            _ => return None,
        };
        // Reject ascending/duplicate units inside a 4-digit section (e.g. `十百`).
        if last_unit_exp.is_some_and(|prev| exp >= prev) {
            return None;
        }
        let digit = match pending_digit.take() {
            Some(d) => d,
            None if ch == '十' && !saw_any_unit => 1,
            None => return None,
        };
        total = total.checked_add(digit.checked_mul(unit_val)?)?;
        last_unit_exp = Some(exp);
        saw_zero = false;
        saw_any_unit = true;
    }

    if let Some(rem) = pending_digit {
        // Colloquial trailing-digit shorthand without intervening `零`:
        // `一百五` -> 150, `两千三` -> 2300.
        if !saw_zero
            && let Some(exp) = last_unit_exp
            && exp >= 2
        {
            let implied = 10u128.checked_pow(exp - 1)?;
            total = total.checked_add(rem.checked_mul(implied)?)?;
            return Some((total, Some(exp - 1)));
        }
        total = total.checked_add(rem)?;
        return Some((total, Some(0)));
    }

    Some((total, last_unit_exp))
}

fn parse_zh_cardinal_int(chars: &[char]) -> Option<(u128, Option<char>)> {
    if chars.is_empty() {
        return None;
    }
    // Split hierarchically on `亿` first so ascending compound quantities like `一万二千亿`
    // (`(一万二千) * 10^8 = 1_200_000_000_000`) evaluate accurately rather than summing `万` and
    // `亿` independently.
    if let Some(yi_pos) = chars.iter().position(|&c| c == '亿') {
        if chars[yi_pos + 1..].contains(&'亿') || yi_pos == 0 {
            return None;
        }
        let (high_val, _) = parse_zh_under_yi(&chars[..yi_pos])?;
        let mut total = high_val.checked_mul(100_000_000u128)?;
        let tail = &chars[yi_pos + 1..];
        if tail.is_empty() {
            return Some((total, Some('亿')));
        }
        // Colloquial shorthand after `亿` without `零`: `两亿三` -> 230_000_000.
        if tail.len() == 1
            && let Some(d) = zh_digit_value(tail[0])
            && d > 0
        {
            total = total.checked_add(u128::from(d).checked_mul(10_000_000u128)?)?;
            return Some((total, Some('亿')));
        }
        let clean_tail = if matches!(tail.first(), Some('零' | '〇')) {
            &tail[1..]
        } else {
            tail
        };
        if !clean_tail.is_empty() {
            let (low_val, _) = parse_zh_under_yi(clean_tail)?;
            total = total.checked_add(low_val)?;
        }
        return Some((total, None));
    }
    parse_zh_under_yi(chars)
}

fn parse_zh_under_yi(chars: &[char]) -> Option<(u128, Option<char>)> {
    if chars.is_empty() || chars.contains(&'亿') {
        return None;
    }
    let mut total: u128 = 0;
    let mut seg_start = 0usize;
    let mut saw_wan = false;
    let mut preferred_unit: Option<char> = None;

    for (i, &ch) in chars.iter().enumerate() {
        if ch == '万' {
            if saw_wan || i == seg_start {
                return None;
            }
            let (sec_val, _) = parse_zh_section_under_10000(&chars[seg_start..i])?;
            total = total.checked_add(sec_val.checked_mul(10_000u128)?)?;
            seg_start = i + 1;
            saw_wan = true;
            preferred_unit = Some('万');
        }
    }

    let tail = &chars[seg_start..];
    if !tail.is_empty() {
        // Colloquial shorthand after `万` without `零`: `三万五` -> 35_000.
        if saw_wan
            && tail.len() == 1
            && let Some(d) = zh_digit_value(tail[0])
            && d > 0
        {
            total = total.checked_add(u128::from(d).checked_mul(1_000u128)?)?;
            return Some((total, preferred_unit));
        }
        let clean_tail = if matches!(tail.first(), Some('零' | '〇')) {
            &tail[1..]
        } else {
            tail
        };
        if !clean_tail.is_empty() {
            let (tail_val, _) = parse_zh_section_under_10000(clean_tail)?;
            total = total.checked_add(tail_val)?;
            preferred_unit = None;
        }
    }

    Some((total, preferred_unit))
}

fn parse_zh_number(span: &str) -> Option<ParsedZhNumber> {
    if span.is_empty() {
        return None;
    }
    let (is_percent, body) = match span.strip_prefix("百分之") {
        Some(rest) if !rest.is_empty() => (true, rest),
        Some(_) => return None,
        None => (false, span),
    };

    let chars: Vec<char> = body.chars().collect();
    // Reject obvious Chinese approximations (`两三`, `三五`, `十几`, `几十`).
    if chars.contains(&'几') {
        return None;
    }

    // Check decimal form (`零点五`, `一点五亿`, `九十八点八`).
    if let Some(dot_pos) = chars.iter().position(|&c| c == '点') {
        if dot_pos == 0 || dot_pos + 1 >= chars.len() {
            return None;
        }
        let int_slice = &chars[..dot_pos];
        let mut frac_slice = &chars[dot_pos + 1..];
        let mut trailing_unit: Option<char> = None;
        if let Some(&last) = frac_slice.last()
            && matches!(last, '万' | '亿')
        {
            trailing_unit = Some(last);
            frac_slice = &frac_slice[..frac_slice.len() - 1];
        }
        if frac_slice.is_empty() {
            return None;
        }
        let (int_val, _) = if int_slice.len() == 1 && zh_digit_value(int_slice[0]).is_some() {
            (u128::from(zh_digit_value(int_slice[0])?), None)
        } else {
            parse_zh_cardinal_int(int_slice)?
        };
        let mut num = int_val;
        let mut scale = 0u32;
        for &c in frac_slice {
            let d = zh_digit_value(c)?;
            num = num.checked_mul(10)?.checked_add(u128::from(d))?;
            scale = scale.checked_add(1)?;
        }
        let mut dec = ExactDecimal { num, scale }.normalized();
        if let Some(u) = trailing_unit {
            let exp = if u == '亿' { 8 } else { 4 };
            dec = dec.mul_pow10(exp)?;
        }
        return Some(ParsedZhNumber::Quantity {
            value: dec,
            preferred_unit: trailing_unit,
            is_percent,
        });
    }

    // Pure digit-by-digit code string (`四零二`, `二零二六`, `一三八...`, `幺零零八六`):
    // no magnitude characters (`十/百/千/万/亿`), length >= 2, all pure digits.
    let has_magnitude = chars
        .iter()
        .any(|&c| matches!(c, '十' | '百' | '千' | '万' | '亿'));
    if !is_percent
        && !has_magnitude
        && chars.len() >= 2
        && chars.iter().all(|&c| zh_digit_value(c).is_some())
    {
        // Avoid misclassifying two-char approximations like `两三` / `三五` unless converted to
        // digits by the model (which is checked against digit string equality).
        let mut digits = String::with_capacity(chars.len());
        for &c in &chars {
            let d = zh_digit_value(c)?;
            digits.push(char::from(b'0' + d));
        }
        return Some(ParsedZhNumber::DigitString(digits));
    }

    // Single Chinese digit (`三`, `七`) or full cardinal (`三十七`, `一万零三十五`, `三万五`).
    if chars.len() == 1 {
        if let Some(d) = zh_digit_value(chars[0]) {
            return Some(ParsedZhNumber::Quantity {
                value: ExactDecimal::from_int(u128::from(d)),
                preferred_unit: None,
                is_percent,
            });
        }
        if chars[0] == '十' {
            return Some(ParsedZhNumber::Quantity {
                value: ExactDecimal::from_int(10),
                preferred_unit: None,
                is_percent,
            });
        }
        return None;
    }

    let (val, pref_unit) = parse_zh_cardinal_int(&chars)?;
    Some(ParsedZhNumber::Quantity {
        value: ExactDecimal::from_int(val),
        preferred_unit: pref_unit,
        is_percent,
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedArabicNumber {
    raw_digits: String,
    value: ExactDecimal,
    unit: Option<char>,
    is_percent: bool,
}

fn parse_arabic_number(span: &str) -> Option<ParsedArabicNumber> {
    let s = span.trim();
    if s.is_empty() {
        return None;
    }
    let (is_percent, s) = match s.strip_suffix('%') {
        Some(rest) => (true, rest),
        None => (false, s),
    };
    let (unit, s) = if let Some(rest) = s.strip_suffix('万') {
        (Some('万'), rest)
    } else if let Some(rest) = s.strip_suffix('亿') {
        (Some('亿'), rest)
    } else {
        (None, s)
    };
    // Strip standard thousands separators `,` when present.
    let cleaned: String = s.chars().filter(|&c| c != ',').collect();
    if cleaned.is_empty() {
        return None;
    }
    let mut dot_count = 0usize;
    let mut digit_count = 0usize;
    for ch in cleaned.chars() {
        if ch == '.' {
            dot_count += 1;
            if dot_count > 1 {
                return None;
            }
        } else if ch.is_ascii_digit() {
            digit_count += 1;
        } else {
            return None;
        }
    }
    if digit_count == 0 {
        return None;
    }

    let (int_part, frac_part) = match cleaned.split_once('.') {
        Some((a, b)) => (a, b),
        None => (cleaned.as_str(), ""),
    };
    let mut num: u128 = 0;
    for ch in int_part.chars() {
        let d = u128::from(ch as u8 - b'0');
        num = num.checked_mul(10)?.checked_add(d)?;
    }
    let mut scale = 0u32;
    for ch in frac_part.chars() {
        let d = u128::from(ch as u8 - b'0');
        num = num.checked_mul(10)?.checked_add(d)?;
        scale = scale.checked_add(1)?;
    }
    let mut value = ExactDecimal { num, scale }.normalized();
    if let Some(u) = unit {
        let exp = if u == '亿' { 8 } else { 4 };
        value = value.mul_pow10(exp)?;
    }
    Some(ParsedArabicNumber {
        raw_digits: cleaned,
        value,
        unit,
        is_percent,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DiffOp {
    Equal(usize, usize, usize),
    Replace(usize, usize, usize, usize),
}

/// Computes minimal character-level LCS edit blocks between `a` and `b` (bounded to short
/// dictation utterances, `< 0.05 ms`).
fn diff_char_blocks(src: &[char], dst: &[char]) -> Vec<DiffOp> {
    let src_len = src.len();
    let dst_len = dst.len();
    // Fast-path identical prefix and suffix so the DP table only covers the changed middle.
    let mut prefix = 0usize;
    while prefix < src_len && prefix < dst_len && src[prefix] == dst[prefix] {
        prefix += 1;
    }
    let mut suffix = 0usize;
    while suffix < (src_len - prefix)
        && suffix < (dst_len - prefix)
        && src[src_len - 1 - suffix] == dst[dst_len - 1 - suffix]
    {
        suffix += 1;
    }

    let mid_src = &src[prefix..src_len - suffix];
    let mid_dst = &dst[prefix..dst_len - suffix];
    let mid_src_len = mid_src.len();
    let mid_dst_len = mid_dst.len();

    let mut ops = Vec::new();
    if prefix > 0 {
        ops.push(DiffOp::Equal(0, 0, prefix));
    }

    // Fallback to a single replace block if the changed middle is unusually large.
    if mid_src_len.saturating_mul(mid_dst_len) > 65_536 {
        if mid_src_len > 0 || mid_dst_len > 0 {
            ops.push(DiffOp::Replace(
                prefix,
                src_len - suffix,
                prefix,
                dst_len - suffix,
            ));
        }
        if suffix > 0 {
            ops.push(DiffOp::Equal(src_len - suffix, dst_len - suffix, suffix));
        }
        return ops;
    }

    // Standard LCS DP over the changed middle slice.
    let cols = mid_dst_len + 1;
    let mut dp = vec![0u16; (mid_src_len + 1) * cols];
    for row in (0..mid_src_len).rev() {
        for col in (0..mid_dst_len).rev() {
            dp[row * cols + col] = if mid_src[row] == mid_dst[col] {
                dp[(row + 1) * cols + (col + 1)].saturating_add(1)
            } else {
                dp[(row + 1) * cols + col].max(dp[row * cols + (col + 1)])
            };
        }
    }

    let mut row = 0usize;
    let mut col = 0usize;
    while row < mid_src_len || col < mid_dst_len {
        if row < mid_src_len && col < mid_dst_len && mid_src[row] == mid_dst[col] {
            let eq_src = row;
            let eq_dst = col;
            while row < mid_src_len && col < mid_dst_len && mid_src[row] == mid_dst[col] {
                row += 1;
                col += 1;
            }
            ops.push(DiffOp::Equal(
                prefix + eq_src,
                prefix + eq_dst,
                row - eq_src,
            ));
        } else {
            let rep_src = row;
            let rep_dst = col;
            while (row < mid_src_len || col < mid_dst_len)
                && !(row < mid_src_len && col < mid_dst_len && mid_src[row] == mid_dst[col])
            {
                if row < mid_src_len && col < mid_dst_len {
                    match dp[(row + 1) * cols + col].cmp(&dp[row * cols + (col + 1)]) {
                        Ordering::Greater | Ordering::Equal => row += 1,
                        Ordering::Less => col += 1,
                    }
                } else if row < mid_src_len {
                    row += 1;
                } else {
                    col += 1;
                }
            }
            ops.push(DiffOp::Replace(
                prefix + rep_src,
                prefix + row,
                prefix + rep_dst,
                prefix + col,
            ));
        }
    }

    if suffix > 0 {
        ops.push(DiffOp::Equal(src_len - suffix, dst_len - suffix, suffix));
    }
    merge_numeric_bridge_ops(src, &ops)
}

const fn is_numeric_bridge_char(ch: char) -> bool {
    is_zh_numeral_char(ch) || matches!(ch, '点' | '.' | ',' | '%') || ch.is_ascii_digit()
}

/// Merges `Replace + Equal(numeric bridge) + Replace` triples into a single `Replace` block so
/// shared units like `万`/`亿` in `三万五 -> 3.5万` are never split across separate spans.
fn merge_numeric_bridge_ops(src: &[char], ops: &[DiffOp]) -> Vec<DiffOp> {
    let mut merged: Vec<DiffOp> = Vec::with_capacity(ops.len());
    let mut idx = 0usize;
    while idx < ops.len() {
        if idx + 2 < ops.len()
            && let DiffOp::Replace(src_start, _, dst_start, _) = ops[idx]
            && let DiffOp::Equal(eq_src, _, eq_len) = ops[idx + 1]
            && let DiffOp::Replace(_, mut src_end, _, mut dst_end) = ops[idx + 2]
            && eq_len <= 2
            && src[eq_src..eq_src + eq_len]
                .iter()
                .all(|&c| is_numeric_bridge_char(c))
        {
            idx += 3;
            while idx + 1 < ops.len()
                && let DiffOp::Equal(next_eq_src, _, next_eq_len) = ops[idx]
                && let DiffOp::Replace(_, next_src_end, _, next_dst_end) = ops[idx + 1]
                && next_eq_len <= 2
                && src[next_eq_src..next_eq_src + next_eq_len]
                    .iter()
                    .all(|&c| is_numeric_bridge_char(c))
            {
                src_end = next_src_end;
                dst_end = next_dst_end;
                idx += 2;
            }
            merged.push(DiffOp::Replace(src_start, src_end, dst_start, dst_end));
            continue;
        }
        merged.push(ops[idx]);
        idx += 1;
    }
    merged
}

/// Verifies numeric fidelity of a Pass-2 `POLISH:` output against the raw Pass-1 `draft` and
/// deterministically repairs any Chinese-to-Arabic carry/truncation mistakes made by the neural
/// model (`clade:RFC-112`).
///
/// - Never alters non-numeric edits, punctuation, or homophone rescues.
/// - Skips repair when `draft` contains an explicit self-repair cue (`不对`, `改成`, etc.), since
///   the speaker intentionally changed the number mid-utterance.
#[must_use]
pub fn verify_and_repair_numeric_fidelity(draft: &str, polished: &str) -> String {
    if draft == polished || !polished.bytes().any(|b| b.is_ascii_digit()) {
        return polished.to_string();
    }
    // Respect explicit spoken self-repairs where the user intentionally changed a number.
    let draft_no_q = draft.replace("是不是", "").replace("要不要", "");
    if SELF_REPAIR_CUES.iter().any(|cue| draft_no_q.contains(cue)) {
        return polished.to_string();
    }

    let a: Vec<char> = draft.chars().collect();
    let b: Vec<char> = polished.chars().collect();
    let ops = diff_char_blocks(&a, &b);

    let mut out = String::with_capacity(polished.len() + 8);
    let mut changed = false;

    for op in ops {
        match op {
            DiffOp::Equal(_, j, len) => {
                for &ch in &b[j..j + len] {
                    out.push(ch);
                }
            }
            DiffOp::Replace(i1, i2, j1, j2) => {
                let before: String = a[i1..i2].iter().collect();
                let after: String = b[j1..j2].iter().collect();
                // Skip partial/mixed numeric boundaries (e.g. `一百零5元 -> 105元` where the shared
                // trailing `5` lies outside the diff block) so we never corrupt mixed-script
                // digits.
                if !touches_external_numeric_boundary(&a, i1, i2, &b, j1, j2)
                    && let Some(repaired) = repair_numeric_span(&before, &after)
                {
                    if repaired != after {
                        changed = true;
                    }
                    out.push_str(&repaired);
                } else {
                    out.push_str(&after);
                }
            }
        }
    }

    if changed { out } else { polished.to_string() }
}

fn repair_numeric_span(before: &str, after: &str) -> Option<String> {
    let zh = parse_zh_number(before.trim())?;
    let ar = parse_arabic_number(after.trim())?;
    let lead_ws: String = after.chars().take_while(|c| c.is_whitespace()).collect();
    let trail_ws: String = after
        .chars()
        .rev()
        .take_while(|c| c.is_whitespace())
        .collect::<String>()
        .chars()
        .rev()
        .collect();

    let fixed_core = match zh {
        ParsedZhNumber::DigitString(expected_digits) => {
            if ar.unit.is_some() || ar.is_percent {
                return None;
            }
            if ar.raw_digits == expected_digits {
                return Some(after.to_string());
            }
            expected_digits
        }
        ParsedZhNumber::Quantity {
            value,
            preferred_unit,
            is_percent,
        } => {
            if is_percent != ar.is_percent {
                return None;
            }
            if value.eq_value(ar.value) {
                return Some(after.to_string());
            }
            let unit = ar.unit.or(preferred_unit);
            let mut body = if let Some(u) = unit
                && let Some(formatted) = value.format_with_unit(u)
            {
                formatted
            } else {
                value.format_plain()
            };
            if is_percent {
                body.push('%');
            }
            body
        }
    };

    Some(format!("{lead_ws}{fixed_core}{trail_ws}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gate_detects_candidate_chinese_numbers_and_skips_plain_prose() {
        assert!(contains_candidate_spoken_chinese_number(
            "这是第三十七个问题。"
        ));
        assert!(contains_candidate_spoken_chinese_number(
            "会议室在B座四零二。"
        ));
        assert!(contains_candidate_spoken_chinese_number(
            "总共有二十五个方案。"
        ));
        assert!(contains_candidate_spoken_chinese_number(
            "准确率达到百分之九十五。"
        ));
        assert!(contains_candidate_spoken_chinese_number(
            "明天早上八点十五开会。"
        ));
        assert!(contains_candidate_spoken_chinese_number(
            "三月八号正式发布。"
        ));
        assert!(!contains_candidate_spoken_chinese_number(
            "今天下午三点在二号会议室同步一下上线进度。"
        ));
        assert!(!contains_candidate_spoken_chinese_number(
            "我们直接开始今天的评审吧。"
        ));
        assert!(!contains_candidate_spoken_chinese_number(
            "你把代码推送到主分支就行。"
        ));
    }

    #[test]
    fn exact_conversions_pass_unchanged() {
        assert_eq!(
            verify_and_repair_numeric_fidelity("这是第三十七个问题。", "这是第37个问题。"),
            "这是第37个问题。"
        );
        assert_eq!(
            verify_and_repair_numeric_fidelity("预算大概三万五左右。", "预算大概3.5万左右。"),
            "预算大概3.5万左右。"
        );
        assert_eq!(
            verify_and_repair_numeric_fidelity("房间号是四零二。", "房间号是402。"),
            "房间号是402。"
        );
    }

    #[test]
    fn repairs_carry_errors_and_dropped_digits_deterministically() {
        // Model miscalculated `一万零三十五` -> `1035`: guard deterministically fixes to `10035`.
        assert_eq!(
            verify_and_repair_numeric_fidelity("一共花了一万零三十五块。", "一共花了1035块。"),
            "一共花了10035块。"
        );
        // Model miscalculated `两百零五万` -> `250万`: guard fixes to `205万`.
        assert_eq!(
            verify_and_repair_numeric_fidelity("今年营收达到两百零五万。", "今年营收达到250万。"),
            "今年营收达到205万。"
        );
        // Model dropped a digit from an 11-digit phone code: guard restores exact digits.
        assert_eq!(
            verify_and_repair_numeric_fidelity(
                "手机号是一三八零零一三八零零零。",
                "手机号是1380013800。"
            ),
            "手机号是13800138000。"
        );
        // Model dropped a zero in `四零二` -> `42`: guard restores `402`.
        assert_eq!(
            verify_and_repair_numeric_fidelity("在四零二会议室。", "在42会议室。"),
            "在402会议室。"
        );
    }

    #[test]
    fn respects_explicit_spoken_self_repair_of_numbers() {
        assert_eq!(
            verify_and_repair_numeric_fidelity("我们订三十个，不对，改成四十个。", "我们订40个。"),
            "我们订40个。"
        );
    }

    #[test]
    fn leaves_lexicalized_terms_and_homophone_repairs_untouched() {
        assert_eq!(
            verify_and_repair_numeric_fidelity(
                "从第一性原理出发思考这个问题。",
                "从第一性原理出发思考这个问题。"
            ),
            "从第一性原理出发思考这个问题。"
        );
        assert_eq!(
            verify_and_repair_numeric_fidelity("现在遇到了一格温题。", "现在遇到了一个问题。"),
            "现在遇到了一个问题。"
        );
    }

    #[test]
    fn preserves_mixed_script_digits_and_ascending_wan_yi_units() {
        // Mixed Chinese/Arabic input (`一百零5元 -> 105元`) must NEVER corrupt to `1005元`.
        assert_eq!(
            verify_and_repair_numeric_fidelity("金额是一百零5元。", "金额是105元。"),
            "金额是105元。"
        );
        // Ascending `万` before `亿` (`一万二千亿 = 1_200_000_000_000`) must parse hierarchically.
        assert_eq!(
            verify_and_repair_numeric_fidelity("预算为一万二千亿元。", "预算为1200000000000元。"),
            "预算为1200000000000元。"
        );
        // Verified compression slack is 0 when numerals were left untouched and exact when
        // converted.
        assert_eq!(
            verified_numeric_compression_slack(
                "验证码是七三九四八二，请保留完整日志。",
                "验证码是七三九四八二。"
            ),
            0
        );
        assert_eq!(
            verified_numeric_compression_slack("一共三千五百六十八条记录。", "一共3568条记录。"),
            3
        );
    }

    #[test]
    fn detects_spoken_multiplication_and_division_while_ignoring_idioms() {
        // 1. Exact reproduction (`八乘十四`) and single-digit siblings (`八乘四`, `三乘五`).
        assert!(contains_candidate_spoken_chinese_number("八乘十四"));
        assert!(contains_candidate_spoken_chinese_number("八乘四"));
        assert!(contains_candidate_spoken_chinese_number("三乘五"));
        assert!(contains_candidate_spoken_chinese_number("八乘以十四"));
        // 2. Sibling mixed Arabic/Chinese and division expressions.
        assert!(contains_candidate_spoken_chinese_number("8乘四"));
        assert!(contains_candidate_spoken_chinese_number("九除以三"));
        assert!(contains_candidate_spoken_chinese_number(
            "尺寸是八乘十四厘米。"
        ));
        // 3. Boundary counter-examples: prose & classical idioms must NOT trigger Pass-2 ITN.
        assert!(!contains_candidate_spoken_chinese_number("乘车去机场"));
        assert!(!contains_candidate_spoken_chinese_number("乘风破浪"));
        assert!(!contains_candidate_spoken_chinese_number("千乘之国"));
        assert!(!contains_candidate_spoken_chinese_number("千乘万骑"));
    }
}
