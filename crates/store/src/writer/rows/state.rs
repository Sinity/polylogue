//! The chain's next state from its stored state and one step. A step that
//! does not start where the stored parse ends is refused before anything is
//! written; only a parser's failure of the chain's bytes makes it failed.
use super::*;
use polylogue_model::chain::{ChainState, Outcomes, ParserState};

/// The state after `step`, which starts at the stored state's end (or at
/// the chain's first byte, replacing it) and reads through `length` stored
/// bytes when it reaches their end.
pub(super) fn next(
    previous: &ChainState,
    step: &PreparedPart,
    length: u64,
    read: StateRead,
) -> Result<ChainState> {
    let mut counts = if step.reset {
        Outcomes::default()
    } else {
        previous.counts()
    }
    .plus(&step.counts)
    .ok_or_else(|| StoreError::internal("record accounting exceeds SQLite's integer range"))?;
    // The parser used the record. The index could not store it. Change the
    // aggregate once per cited record, without guessing its parser kind.
    for &refused in step.rows.refused.values() {
        counts.used -= refused;
        counts.unreadable += refused;
    }
    // A failure stands at the stored length it was met at.
    let seen_to = if step.at_end || step.failure.is_some() {
        length
    } else {
        step.parsed_upto
    };
    if seen_to < step.parsed_upto {
        return Err(StoreError::internal("a step parsed past the bytes it saw"));
    }
    Ok(match &step.failure {
        Some(failure) => ChainState::Failed {
            version: step.parse_version.clone(),
            parsed_to: step.parsed_upto,
            seen_to,
            failure: failure.clone(),
            counts,
        },
        None => ChainState::Parsed {
            version: step.parse_version.clone(),
            parsed_to: step.parsed_upto,
            seen_to,
            resume: match step.delivery {
                _ if matches!(read, StateRead::Position) => None,
                Some(number) if !step.at_end => Some(ParserState::delivered(number + 1, length)),
                _ => step.resume.clone(),
            },
            counts,
        },
    })
}

/// Refuses a step that continues the chain's parse from anywhere but where
/// the stored parse ends: it was planned from an earlier state, and the
/// chain stays pending from the stored one. An export's parse ends after the
/// deliveries it has committed, any other at a byte. A step from the first
/// byte replaces the parse.
pub(super) fn check_start(
    input: &str,
    chain: i64,
    length: u64,
    previous: &ChainState,
    step: &PreparedPart,
) -> Result<()> {
    if step.reset {
        return Ok(());
    }
    let (start, parsed_to) = match step.delivery {
        Some(number) => (number, previous.deliveries(length)),
        None => (step.start, previous.parsed_to()),
    };
    let same_version = previous
        .version()
        .is_none_or(|version| version == step.parse_version);
    if start == parsed_to && same_version {
        return Ok(());
    }
    Err(StoreError::StalePart {
        input: input.to_owned(),
        chain,
        start,
        version: step.parse_version.clone(),
        parsed_to,
        stored_version: previous.version().map(str::to_owned),
    })
}
