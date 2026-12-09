//! Captured partial-text fragments as their sender states them. A step's
//! fragments are checked as it is taken in; the index keeps none of them,
//! since no reader uses a fragment's stored text (a span read reads the
//! original text) and the captured bytes keep every record. A chain whose
//! parse states only fragments keeps only the record every parse keeps, and
//! replacing its parse composes nothing.
use crate::{Result, StoreError};
use polylogue_model::Output;

/// Checks every fragment of `output`: its record validates, and its byte
/// range in the receiving input is ordered and within SQLite's integers.
pub(crate) fn validate(output: &Output) -> Result<()> {
    for row in &output.fragments {
        row.record.validate().map_err(StoreError::internal)?;
        if row.offset > row.end {
            return Err(StoreError::internal(
                "receiving fragment byte range ends before it starts",
            ));
        }
        if i64::try_from(row.end).is_err() {
            return Err(StoreError::internal(
                "receiving fragment byte range exceeds SQLite's integer range",
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
