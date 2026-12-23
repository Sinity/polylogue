//! Archives for tests, enabled with the `fixture` feature; never part of
//! the product. [`writer::WriterArchive`] runs the real writer over a
//! temporary archive: tests hand it parsed records and read back what the
//! writer and the derive step made of them.

pub mod arrivals;
pub mod authored;
pub mod notices;
pub mod old_deliveries;
pub mod options;
pub mod query_archives;
pub mod writer;

use crate::Result;
use crate::archive::{Archive, open_write};

/// The parser version the writer fixtures parse `claude-code` chains under,
/// as the parse contract status and completeness judge them by.
pub fn synthetic_contracts() -> Vec<crate::ParserContract> {
    vec![crate::ParserContract::Expected {
        origin: "claude-code".into(),
        version: "synthetic=1".into(),
    }]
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
    let counter = crate::archive::bump_counter(&tx)?;
    crate::meta_set(&tx, "parsing_position", counter)?;
    tx.commit()?;
    Ok(size)
}
