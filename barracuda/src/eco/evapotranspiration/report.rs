// SPDX-License-Identifier: AGPL-3.0-or-later
//! Reporting boundary for scientific values.
//!
//! Internal arithmetic stays f64. This module rounds only when a value is
//! shown as thousandths (1000 units per whole unit). Ties round away from
//! zero. The same rule is implemented in
//! `control/fao56/penman_monteith.py`.

/// Scale from a whole unit to the stored integer.
pub const MILLI_PER_UNIT: i64 = 1000;

/// Round a finite f64 to thousandths, half away from zero.
///
/// `f64 * 1000` is not a decimal. Callers that need an exact decimal tie
/// use [`report_decimal`] on the original decimal text.
pub fn milli_from_f64(value: f64) -> Result<i64, &'static str> {
    if !value.is_finite() {
        return Err("non_finite");
    }
    let scaled = value * MILLI_PER_UNIT as f64;
    if !scaled.is_finite() || scaled.abs() > i64::MAX as f64 {
        return Err("overflow");
    }
    let rounded = scaled.round();
    if !rounded.is_finite() || rounded.abs() > i64::MAX as f64 {
        return Err("overflow");
    }
    Ok(rounded as i64)
}

/// Format a thousandths integer as a signed `000.000` field.
///
/// More than three digits before the point are kept. The caller can see
/// that the fixed field was too narrow from the length.
#[must_use]
pub fn format_milli(milli: i64) -> String {
    let sign = if milli < 0 { "-" } else { "" };
    let mag = milli.unsigned_abs();
    let whole = mag / 1000;
    let frac = mag % 1000;
    format!("{sign}{whole:03}.{frac:03}")
}

/// Round a decimal string to thousandths, half away from zero.
///
/// Accepts a finite decimal such as `1.0005` or `-1.0005`. Rejects
/// exponents, NaN, and extra signs.
pub fn report_decimal(text: &str) -> Result<String, &'static str> {
    let trimmed = text.trim();
    let (sign, digits) = if let Some(rest) = trimmed.strip_prefix('-') {
        ("-", rest)
    } else if let Some(rest) = trimmed.strip_prefix('+') {
        ("", rest)
    } else {
        ("", trimmed)
    };
    if digits.is_empty() || digits.eq_ignore_ascii_case("nan") || digits.eq_ignore_ascii_case("inf")
    {
        return Err("non_finite");
    }
    let (whole, frac) = match digits.split_once('.') {
        Some((whole, frac)) => (whole, frac),
        None => (digits, ""),
    };
    if whole.is_empty() || !whole.chars().all(|c| c.is_ascii_digit()) || !frac.chars().all(|c| c.is_ascii_digit())
    {
        return Err("invalid");
    }
    let mut kept = if frac.len() >= 3 {
        frac[..3].to_string()
    } else {
        format!("{frac:0<3}")
    };
    let rest = if frac.len() > 3 { &frac[3..] } else { "" };
    let round_up = should_round_away(rest);
    if round_up {
        kept = increment_digits(whole, &kept)?;
    } else {
        kept = format!("{whole}{kept}");
    }
    if kept.len() < 4 {
        return Err("invalid");
    }
    let split = kept.len() - 3;
    let whole_out = &kept[..split];
    let frac_out = &kept[split..];
    let shown_sign = if sign == "-" && kept.chars().any(|c| c != '0') {
        "-"
    } else {
        ""
    };
    let whole_num: u128 = whole_out.parse().map_err(|_| "overflow")?;
    Ok(format!("{shown_sign}{whole_num:03}.{frac_out}"))
}

fn should_round_away(rest: &str) -> bool {
    let Some(first) = rest.as_bytes().first() else {
        return false;
    };
    if *first > b'5' {
        return true;
    }
    if *first < b'5' {
        return false;
    }
    true
}

fn increment_digits(whole: &str, kept_frac: &str) -> Result<String, &'static str> {
    let mut digits: Vec<u8> = format!("{whole}{kept_frac}").into_bytes();
    let mut carry = true;
    for digit in digits.iter_mut().rev() {
        if !carry {
            break;
        }
        if *digit == b'9' {
            *digit = b'0';
        } else {
            *digit += 1;
            carry = false;
        }
    }
    if carry {
        digits.insert(0, b'1');
    }
    String::from_utf8(digits).map_err(|_| "invalid")
}
