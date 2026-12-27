//! Archives for tests, enabled with the `fixture` feature; never part of
//! the product. [`writer::WriterArchive`] runs the real writer over a
//! temporary archive: tests hand it parsed records and read back what the
//! writer and the derive step made of them.

pub mod arrivals;
pub mod authored;
pub mod changes;
pub mod notices;
pub mod old_deliveries;
pub mod options;
pub mod query_archives;

pub mod writer;

use crate::Result;
use crate::archive::{Archive, open_write};
use rusqlite::Connection;
use std::borrow::Borrow;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// Runs `work` and counts the SQLite virtual machine steps `conn` takes for
/// it, to bound how work grows with stored rows. Unlike time, steps do not
/// depend on the machine or its load. A reader's
/// [`sqlite_steps`](crate::read::limit::ReadLimit::sqlite_steps) counts in
/// thousands, too coarse for a lookup.
pub fn steps<C: Borrow<Connection>, T>(mut conn: C, work: impl FnOnce(&mut C) -> T) -> (T, u64) {
    let steps = Arc::new(AtomicU64::new(0));
    let counted = Arc::clone(&steps);
    let count = move || {
        counted.fetch_add(1, Ordering::Relaxed);
        false
    };
    conn.borrow().progress_handler(1, Some(count)).unwrap();
    let value = work(&mut conn);
    let conn: &Connection = conn.borrow();
    conn.progress_handler(0, None::<fn() -> bool>).unwrap();
    (value, steps.load(Ordering::Relaxed))
}

/// Every session whose summaries are current has the figures that computing
/// them from its rows gives.
pub fn assert_figures(paths: &crate::paths::HomePaths) {
    crate::summary::figures::Checked::default().check(&paths.index_db());
}

/// The parser version the writer fixtures parse `claude-code` chains under,
/// as the parse contract status and completeness judge them by.
pub fn synthetic_contracts() -> Vec<crate::ParserContract> {
    vec![crate::ParserContract::Expected {
        origin: "claude-code".into(),
        version: "synthetic=1".into(),
    }]
}

/// Records the chains of `origin` as parsed under the version before its
/// parser's narrow change ([`polylogue_sources::origin::NarrowChange`]).
pub fn parse_before_narrow_change(archive: &Archive, origin: &str) -> Result<()> {
    let (before, _) = polylogue_sources::origin::by_name(origin)
        .and_then(|origin| origin.before_narrow_change())
        .ok_or_else(|| crate::StoreError::invalid("the origin declares no narrow change"))?;
    let conn = open_write(&archive.paths.index_db(), crate::archive::cache::SETUP)?;
    conn.execute(
        "UPDATE parse_state SET parser_version = ?2
         WHERE input_pk IN (SELECT pk FROM input_key WHERE origin = ?1)",
        [origin, &before],
    )?;
    Ok(())
}

/// Marks one origin's parses as older, in an isolated test or benchmark archive.
/// The caller serializes writes and keeps the archive lock.
pub fn older_parse(archive: &Archive, origin: &str) -> Result<(u64, u64)> {
    let conn = open_write(&archive.paths.index_db(), crate::archive::cache::SETUP)?;
    crate::source::attach(
        &conn,
        &archive.paths,
        &[crate::source::ArchiveSchema::Inputs],
    )?;
    let size = conn.query_row(
        &format!(
            "SELECT count(*), coalesce(sum({}), 0)
             FROM parse_state p JOIN input_key i ON i.pk = p.input_pk WHERE i.origin = ?1",
            crate::source::chain_length_sql("i.id", "p.chain")
        ),
        [origin],
        |r| Ok((r.get::<_, i64>(0)? as u64, r.get::<_, i64>(1)? as u64)),
    )?;
    let tx = conn.unchecked_transaction()?;
    tx.execute(
        "UPDATE parse_state SET parser_version = 'older parse'
         WHERE input_pk IN (SELECT pk FROM input_key WHERE origin = ?1)",
        [origin],
    )?;
    crate::archive::bump_counter(&tx)?;
    tx.commit()?;
    Ok(size)
}
