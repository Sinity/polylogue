use super::*;

#[cfg(any(test, feature = "fixture"))]
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct AlternateMatch {
    pub alternate: Alternate,
    pub part: AlternatePart,
}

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

impl Reader<'_> {
    /// Explicit alternate search. Captured-content searches do not
    /// read this index. Language restricts the alternate's destination.
    #[cfg(any(test, feature = "fixture"))]
    pub fn visit_alternate_search(
        &self,
        text: &str,
        language: Option<&str>,
        mut visit: impl FnMut(AlternateMatch) -> Result<()>,
    ) -> Result<()> {
        let conn = self.conn()?;
        let mut statement = conn.prepare(
            "SELECT t.alternate,t.position FROM alternate_fts
             JOIN alternate_text t ON t.rowid=alternate_fts.rowid
             JOIN authored.alternate v ON v.id=t.alternate
             JOIN authored.revision_standing s ON s.kind='alternate' AND s.id=v.id AND s.state='current'
             WHERE alternate_fts MATCH ?1 AND (?2 IS NULL OR v.to_lang=?2)
             ORDER BY rank,t.alternate,t.position",
        )?;
        let mut rows = statement.query(params![text, language])?;
        while let Some(row) = rows.next()? {
            let id: String = row.get(0)?;
            let n: i64 = row.get(1)?;
            let alternate = super::rows::get(conn, &id)?.ok_or_else(|| {
                StoreError::stored(0, "alternate search refers to an absent alternate")
            })?;
            let n = u64::try_from(n).map_err(|error| {
                crate::StoreError::stored(
                    0,
                    format!("negative indexed alternate part number: {error}"),
                )
            })?;
            let part = super::rows::get_part(conn, &id, n)?.ok_or_else(|| {
                StoreError::stored(1, "alternate search refers to an absent part")
            })?;
            visit(AlternateMatch { alternate, part })?;
        }
        Ok(())
    }
}
