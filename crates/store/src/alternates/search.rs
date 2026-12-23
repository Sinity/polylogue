use super::*;

/// Brings the index's `alternate_text` (derived, searchable) up to the
/// alternates stored in authored.db; `alternate_indexed` records the
/// authored commit each alternate was taken in at, so repeating is a no-op.
pub(crate) fn project(conn: &Connection) -> Result<()> {
    conn.execute(
        "DELETE FROM alternate_text WHERE NOT EXISTS(
             SELECT 1 FROM authored.alternate v WHERE v.id=alternate_text.alternate)",
        [],
    )?;
    conn.execute(
        "DELETE FROM alternate_indexed WHERE NOT EXISTS(
             SELECT 1 FROM authored.alternate v WHERE v.id=alternate_indexed.alternate)",
        [],
    )?;
    let mut statement = conn.prepare(
        "SELECT v.id,v.commit_number FROM authored.alternate v
         LEFT JOIN alternate_indexed i ON i.alternate=v.id
         WHERE i.commit_number IS NULL OR i.commit_number!=v.commit_number ORDER BY v.id",
    )?;
    let mut rows = statement.query([])?;
    while let Some(row) = rows.next()? {
        let id: String = row.get(0)?;
        let counter: i64 = row.get(1)?;
        conn.execute("DELETE FROM alternate_text WHERE alternate=?1", [&id])?;
        super::rows::parts(conn, &id, |part| {
            conn.execute(
                "INSERT INTO alternate_text(alternate,position,body) VALUES(?1,?2,?3)",
                params![
                    id,
                    crate::to_i64(part.n, "alternate part number is out of range")?,
                    part.body
                ],
            )?;
            Ok(())
        })?;
        conn.execute("INSERT INTO alternate_indexed(alternate,commit_number) VALUES(?1,?2) ON CONFLICT(alternate) DO UPDATE SET commit_number=excluded.commit_number",params![id,counter])?;
    }
    Ok(())
}
