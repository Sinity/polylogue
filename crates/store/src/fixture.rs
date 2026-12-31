//! Archives for tests, enabled with the `fixture` feature; never part of
//! the product. [`writer::WriterArchive`] runs the real writer over a
//! temporary archive: tests hand it parsed records and read back what the
//! writer and the derive step made of them.

pub mod arrivals;
pub mod authored;
pub mod changes;
pub mod notices;
pub mod options;
pub mod query_archives;

pub mod writer;

use crate::Result;
use crate::archive::{Archive, open_write};
use rusqlite::Connection;
use std::borrow::Borrow;

/// Runs `work` and counts the SQLite virtual machine steps `conn` takes for
/// it, to bound how work grows with stored rows. Unlike time, steps do not
/// depend on the machine or its load. A reader's
/// [`sqlite_steps`](crate::read::limit::ReadLimit::sqlite_steps) counts in
/// thousands, too coarse for a lookup.
#[allow(unsafe_code)]
pub fn steps<C: Borrow<Connection>, T>(mut conn: C, work: impl FnOnce(&mut C) -> T) -> (T, u64) {
    use rusqlite::ffi;
    use std::cell::Cell;
    thread_local! { static STEPS: Cell<u64> = const { Cell::new(0) }; }
    unsafe extern "C" fn count(_: *mut std::ffi::c_void) -> std::ffi::c_int {
        STEPS.set(STEPS.get().saturating_add(1));
        0
    }
    STEPS.set(0);
    // SAFETY: the fixture borrows the open SQLite handle only for each
    // registration call. The static callback holds no reference to the
    // connection or measurement, even if a test panics. SQLite runs it
    // synchronously on the thread executing the measured statements.
    unsafe {
        ffi::sqlite3_progress_handler(conn.borrow().handle(), 1, Some(count), std::ptr::null_mut());
    }
    let value = work(&mut conn);
    // SAFETY: the same open-handle requirement applies when removing it.
    unsafe {
        ffi::sqlite3_progress_handler(conn.borrow().handle(), 0, None, std::ptr::null_mut());
    }
    (value, STEPS.get())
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
        .and_then(|origin| origin.narrow_predecessors().next())
        .ok_or_else(|| crate::StoreError::invalid("the origin declares no narrow change"))?;
    let conn = open_write(&archive.paths.index_db(), crate::archive::cache::SETUP)?;
    conn.execute(
        "UPDATE parse_state SET parser_version = ?2
         WHERE input_pk IN (SELECT pk FROM input_key WHERE origin = ?1)",
        [origin, &before],
    )?;
    Ok(())
}

/// States what the records of `kind` held in the chains of `origin` as a
/// version that did not know the fields at `paths` did: those a chain's
/// records held, it did not expect. Each is a boolean or a text.
pub fn unknown_before(archive: &Archive, origin: &str, kind: &str, paths: &[&str]) -> Result<()> {
    use polylogue_model::{HeldFields, JsonType, UnexpectedField};
    let conn = open_write(&archive.paths.index_db(), crate::archive::cache::SETUP)?;
    let tx = conn.unchecked_transaction()?;
    let chains: Vec<(i64, i64)> = tx
        .prepare(
            "SELECT p.input_pk, p.chain FROM parse_state p JOIN input_key k ON k.pk = p.input_pk
             WHERE k.origin = ?1",
        )?
        .query_map([origin], |row| Ok((row.get(0)?, row.get(1)?)))?
        .collect::<rusqlite::Result<_>>()?;
    for chain in chains {
        for now in crate::unexpected_fields::held(&tx, chain, kind)? {
            let declared: Vec<(String, Vec<JsonType>)> = serde_json::from_str(&now.declaration)?;
            let was_held = |bit: usize| now.held[bit / 8] & (1 << (bit % 8)) != 0;
            let (unknown, known): (Vec<_>, Vec<_>) = declared
                .into_iter()
                .enumerate()
                .partition(|(_, (path, _))| paths.contains(&path.as_str()));
            let mut held = vec![0_u8; known.len().div_ceil(8)];
            for (bit, (before, _)) in known.iter().enumerate() {
                held[bit / 8] |= u8::from(was_held(*before)) << (bit % 8);
            }
            let known: Vec<_> = known.into_iter().map(|(_, field)| field).collect();
            tx.execute(
                "DELETE FROM held_field WHERE input_pk = ?1 AND chain = ?2 AND record_kind = ?3",
                rusqlite::params![chain.0, chain.1, kind],
            )?;
            let before = HeldFields {
                declaration: serde_json::to_string(&known)?,
                held,
                ..now.clone()
            };
            crate::unexpected_fields::write_held(&tx, chain.0, chain.1, &before)?;
            for (_, (path, _)) in unknown.into_iter().filter(|(bit, _)| was_held(*bit)) {
                let field = UnexpectedField {
                    record_kind: kind.to_owned(),
                    table: None,
                    path,
                    json_type: JsonType::Boolean,
                    count: 1,
                    unused: 1,
                    unknown_kinds: 0,
                    unknown_table: false,
                    expected: Vec::new(),
                    dynamic_map: false,
                    known_kinds: Vec::new(),
                    last_end: None,
                };
                crate::unexpected_fields::write_unexpected(&tx, chain.0, chain.1, &field, 0)?;
            }
        }
    }
    tx.commit()?;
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
