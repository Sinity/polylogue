//! In-place steps for the index: plain SQL that brings a group's stored
//! tables to its declared SQL without recomputing its rows (a rename, an added
//! or dropped column, a new index). Each runs once, recorded by name in meta
//! `in_place_steps`, and is deleted from this list in the first change after
//! the deploy that applied it. A step never touches an archive file: those
//! change only by additions ([`super::ArchiveFile`]).

/// One in-place step of one index group.
pub struct InPlaceStep {
    pub name: &'static str,
    pub group: &'static str,
    pub sql: &'static str,
}

pub const STEPS: &[InPlaceStep] = &[];
