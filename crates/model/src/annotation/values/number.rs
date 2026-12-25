//! JSON numbers in annotation values, compared and spelled exactly through
//! the shared decimal, without expanding exponents or rounding.
use query_language::number::Decimal;
use serde_json::Number;
use std::cmp::Ordering;

// serde_json keeps a number's text as written (`arbitrary_precision`), and
// that text is always a decimal lexeme.
fn decimal(number: &Number) -> Decimal {
    Decimal::parse(&number.to_string()).expect("a JSON number is a decimal lexeme")
}

pub(in crate::annotation) fn compare(left: &Number, right: &Number) -> Ordering {
    decimal(left).cmp(&decimal(right))
}

pub(in crate::annotation) fn integer(number: &Number) -> bool {
    decimal(number).is_integer()
}

/// One text for every spelling of a number: `1`, `1.0` and `10e-1` give the
/// same text, and numbers that compare unequal give different texts. The
/// spelling is `{sign}0.{significant digits}e{power of ten of the leading
/// digit}`, and `0` for zero; it is part of a numeric tag's stored
/// uniqueness digest, so it does not change.
pub(super) fn canonical(number: &Number) -> String {
    let decimal = decimal(number);
    if decimal.digits() == "0" {
        return "0".into();
    }
    format!(
        "{}0.{}e{}",
        if decimal.is_negative() { "-" } else { "" },
        decimal.digits(),
        decimal.leading_power()
    )
}
