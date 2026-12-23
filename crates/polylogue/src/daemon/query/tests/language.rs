//! What query texts mean: which rows, columns, notes and outcome each one
//! gives through the daemon's own query handler, over small archives written
//! row by row (`polylogue_store::fixture::query_archives`), the real Morrow
//! archive and homes the real engine reads. Expected values come from those
//! inputs and the docs, never from the handler's own assembly.

mod agent_input;
mod combine;
mod composition;
mod counts;
mod day;
mod generated;
mod input_events;
mod live;
mod logical_sessions;
mod metadata;
mod morrow;
mod references;
mod reported_timing;
mod rows;
mod sequences;
mod shared_cases;
mod titles;
mod unknowns;
mod upstream;

use polylogue_model::{
    Block, ErrorReason, LinkKind, Message, PromptKind, Role, Session, SessionKind, ToolAction,
    ToolOutcome,
};
use polylogue_store::Reader;
use polylogue_store::fixture::query_archives::*;
use polylogue_store::fixture::writer::{WriterArchive, event, link, result_block};
use query_language::time::{Clock, DaySetting};
use serde_json::{Value, json};

pub(super) use super::{Failure, QueryRequest, ask, fixture_context, q, run, run_q};

/// `now` (ms) in `zone`, whose logical day starts `start_minutes` after
/// midnight.
pub fn clock(now: i64, zone: &str, start_minutes: u16) -> Clock {
    Clock::new(
        jiff::Timestamp::from_millisecond(now).unwrap(),
        DaySetting::new(
            jiff::tz::TimeZone::get(zone).unwrap(),
            jiff::civil::Time::constant(
                (start_minutes / 60) as i8,
                (start_minutes % 60) as i8,
                0,
                0,
            ),
        )
        .unwrap(),
    )
}

/// Every row of `request`, read page by page through each page's `next`
/// cursor, and the count every page carries.
pub fn every_page(reader: &Reader<'_>, request: QueryRequest<'_>) -> (Vec<Value>, Value) {
    let mut rows = Vec::new();
    let mut cursor: Option<String> = None;
    let mut count = None;
    loop {
        let page = run(
            reader,
            QueryRequest {
                cursor: cursor.as_deref(),
                ..request.clone()
            },
        )
        .unwrap_or_else(|f| panic!("{}: {} {}", request.text, f.code(), f.message));
        match &count {
            None => count = Some(page["count"].clone()),
            // A continuation states the first page's count.
            Some(count) => assert_eq!(&page["count"], count, "{}", request.text),
        }
        rows.extend(page["rows"].as_array().unwrap().iter().cloned());
        match page["next"].as_str() {
            Some(next) => cursor = Some(next.to_owned()),
            None => break,
        }
    }
    (rows, count.expect("a first page"))
}

/// Writes the saved query `name` of `text` into `archive`, compiled against
/// the definitions already saved there.
pub fn save_definition(archive: &WriterArchive, name: &str, text: &str) {
    let plan = definition(archive, text);
    archive.saved_query(name, &plan);
}

/// The saved query `name` of `text` as another archive wrote it, restored
/// beside any definition of the same name written here.
pub fn save_restored_definition(archive: &WriterArchive, name: &str, text: &str) {
    let plan = definition(archive, text);
    archive.restore_saved_query(name, &plan);
}

fn definition(archive: &WriterArchive, text: &str) -> polylogue_query::plan::Plan {
    let pool = archive.reads().unwrap();
    let reader = pool.reader().unwrap();
    let options = crate::daemon::query::execution_options(&reader, &ask(text), 7).unwrap();
    reader.prepare_query_plan(text, &options).unwrap()
}
