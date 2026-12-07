//! Change cursors (`read_position`) across index rebuilds, saves and
//! selections; the live view and the change feed as queries are tested in
//! the store.

use super::fixture_context;
use super::{run, save_rows};
use crate::daemon::query::*;
use polylogue_model::Timestamp;

fn ask(text: &str, now: i64) -> QueryRequest<'_> {
    QueryRequest {
        text,
        cursor: None,
        page_size: Some(100),
        why: false,
        session: None,
        context: fixture_context(now, "UTC", 0),
        embeddings: false,
        ranking_identity: None,
        near: None,
        fields: &[],
    }
}

/// 2026-10-18 14:00 UTC.
const T0: i64 = 1_792_332_000_000;

mod change_generation;
