//! An extension can yield and read older names from its committed prefix.
//! A replacement or export must retain its own lookups until the scan ends.
use crate::EngineError;
use polylogue_model::{ChainFailure, Output};
use polylogue_sources::chain_names::{ChainNames, NoEarlierRows, SettleError, settle};
use polylogue_store::chain_names::{ChainRows, StagedNames};

pub(crate) type MemoryNames = ChainNames<Option<ChainRows>>;

pub(crate) enum Names {
    InMemory(Box<MemoryNames>),
    Staged(Box<StagedNames>),
}

impl Names {
    pub(crate) fn in_memory(before: Option<ChainRows>) -> Self {
        Self::InMemory(Box::new(ChainNames::new(before)))
    }

    pub(crate) fn staged() -> polylogue_store::Result<Self> {
        Ok(Self::Staged(Box::new(StagedNames::new()?)))
    }

    pub(crate) fn held_bytes(&self) -> u64 {
        match self {
            Self::InMemory(names) => names.held_bytes(),
            Self::Staged(_) => 0,
        }
    }

    pub(crate) fn settle(
        &mut self,
        out: &mut Output,
        start: u64,
        whole: bool,
    ) -> Result<(), EngineError> {
        settle_step(out, whole, |out| match self {
            Self::InMemory(names) => names.settle_from(out, start),
            Self::Staged(names) => names.settle_from(out, start),
        })
    }
}

/// Whole conversations have their own namespace, even within a large export.
pub(crate) fn settle_step(
    out: &mut Output,
    whole: bool,
    keep: impl FnOnce(&mut Output) -> Result<(), SettleError<polylogue_store::StoreError>>,
) -> Result<(), EngineError> {
    if whole {
        settle(out, &mut NoEarlierRows)
            .map_err(|error| ChainFailure::malformed(error.problem()))?;
        return Ok(());
    }
    keep(out).map_err(|error| match error {
        SettleError::Content(problem) => EngineError::Chain(ChainFailure::malformed(problem)),
        SettleError::Lookup(error) => error.into(),
    })
}
