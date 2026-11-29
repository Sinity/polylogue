use crate::Result;
use crate::capture_read::{ConfirmedSource, SourceSelector, SourceStatus};
use crate::input_rows::{ObservationRow, Seen};
use rusqlite::{Connection, OptionalExtension, params};

/// An observation's kind, revision, chain and length as stored.
type SeenColumns = (String, Option<i64>, Option<i64>, Option<i64>);

/// The input last observed at the selected location, by its exact bytes.
pub(crate) fn confirmed_source(
    conn: &Connection,
    selector: &SourceSelector,
) -> Result<(SourceStatus, Option<ConfirmedSource>)> {
    let found: Option<(String, ObservationRow, SeenColumns)> = conn.query_row(
            "SELECT o.input,o.id,o.machine,m.host,o.path_bytes,o.kind,o.revision,o.chain,o.length,o.file_device,o.file_inode,o.file_length,o.file_mtime_ns,o.file_ctime_ns,o.polylogue_version,o.seen_at,o.details_json FROM inputs.observation o JOIN inputs.input i ON i.id=o.input JOIN inputs.machine m ON m.id=o.machine WHERE i.origin=?1 AND o.machine=?2 AND o.path_bytes=?3 ORDER BY o.id DESC LIMIT 1",
            params![selector.origin,selector.machine,selector.path_bytes],
            |row| Ok((row.get(0)?,ObservationRow {
                id:row.get(1)?,machine:row.get(2)?,host:row.get(3)?,path_bytes:row.get(4)?,seen:Seen::Deleted,device:row.get(9)?,inode:row.get(10)?,size:row.get(11)?,mtime_ns:row.get(12)?,ctime_ns:row.get(13)?,polylogue_version:row.get(14)?,seen_at:row.get(15)?,details_json:row.get(16)?,container:None,
            },(row.get(5)?,row.get(6)?,row.get(7)?,row.get(8)?))),
        ).optional()?;
    let by_path_bytes = found
        .map(
            |(input, mut observation, (class, revision, chain, length))| {
                observation.seen = Seen::from_columns(&class, revision, chain, length)?;
                Ok::<_, crate::StoreError>((input, observation))
            },
        )
        .transpose()?;
    let mut confirmed =
        by_path_bytes.map(|(input, observation)| ConfirmedSource { input, observation });
    if let Some(confirmed) = &mut confirmed {
        confirmed.observation.container = conn.query_row(
                "SELECT container_input,position,kind,path_bytes FROM inputs.container_member WHERE observation=?1",
                [&confirmed.observation.id],
                |row| Ok(crate::InContainer { input:row.get(0)?,member_index:u64::try_from(row.get::<_,i64>(1)?).map_err(|error| rusqlite::Error::FromSqlConversionFailure(1,rusqlite::types::Type::Integer,Box::new(error)))?,kind:row.get(2)?,path_bytes:row.get(3)? }),
            ).optional()?;
    }
    Ok((SourceStatus::Ready, confirmed))
}
