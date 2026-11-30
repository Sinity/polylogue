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

pub const STEPS: &[InPlaceStep] = &[
    // No query reads message parses by their content hash alone, and each
    // entry was a page of its own written per message.
    InPlaceStep {
        name: "drop message_parse_hash",
        group: "parse",
        sql: "DROP INDEX IF EXISTS message_parse_hash;",
    },
];
