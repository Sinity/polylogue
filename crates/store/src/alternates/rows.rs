use super::*;
use rusqlite::OptionalExtension as _;

const COLUMNS: &str = "id,root,base,source,source_hash,kind,from_lang,to_lang,author,via,method,machine,created_at,commit_number";

fn alternate(row: &rusqlite::Row<'_>) -> Result<Alternate> {
    use crate::row::Columns;
    Ok(Alternate {
        id: row.get(0)?,
        root: row.get(1)?,
        base: row.get(2)?,
        source: row.get(3)?,
        source_hash: BlobHash(row.hash(4)?),
        kind: row.name::<AlternateKind>(5)?,
        from_lang: row.get(6)?,
        to_lang: row.get(7)?,
        author: row.id::<Author>(8)?,
        via: row.get(9)?,
        method: row.get(10)?,
        machine: row.get(11)?,
        created_at: Timestamp::from_unix_ms(row.get(12)?)
            .ok_or_else(|| StoreError::stored(12, "alternate time is out of range"))?,
        commit_number: row.get(13)?,
    })
}
/// A time as the alternate table stores it, in whole milliseconds.
pub(super) fn millis(at: Timestamp) -> Result<Timestamp> {
    Timestamp::from_unix_ms(at.unix_ms())
        .ok_or_else(|| StoreError::internal("alternate time is out of range"))
}
pub(crate) fn get(conn: &Connection, id: &str) -> Result<Option<Alternate>> {
    let mut statement = conn.prepare(&format!(
        "SELECT {COLUMNS} FROM authored.alternate WHERE id=?1"
    ))?;
    let mut rows = statement.query([id])?;
    rows.next()?.map(alternate).transpose()
}
pub(super) fn visit(
    conn: &Connection,
    filter: &str,
    value: Option<i64>,
    mut f: impl FnMut(Alternate) -> Result<()>,
) -> Result<()> {
    let mut statement = conn.prepare(&format!(
        "SELECT {COLUMNS} FROM authored.alternate {filter} ORDER BY id"
    ))?;
    let mut rows = if let Some(value) = value {
        statement.query([value])?
    } else {
        statement.query([])?
    };
    while let Some(row) = rows.next()? {
        f(alternate(row)?)?;
    }
    Ok(())
}
pub(super) fn part(row: &rusqlite::Row<'_>) -> Result<AlternatePart> {
    use crate::row::Columns;
    Ok(AlternatePart {
        alternate: row.get(0)?,
        n: row.get(1)?,
        of: row.get(2)?,
        of_hash: BlobHash(row.hash(3)?),
        relation: row.name::<AlternateRelation>(4)?,
        body: crate::encoding::unpack_text(&row.get::<_, Vec<u8>>(5)?)?,
    })
}
pub(super) fn parts(
    conn: &Connection,
    id: &str,
    mut visit: impl FnMut(AlternatePart) -> Result<()>,
) -> Result<()> {
    parts_while(conn, id, |part| {
        visit(part)?;
        Ok(true)
    })
}
pub(crate) fn parts_while(
    conn: &Connection,
    id: &str,
    mut visit: impl FnMut(AlternatePart) -> Result<bool>,
) -> Result<()> {
    let mut statement=conn.prepare_cached("SELECT alternate,position,source,source_hash,relation,body FROM authored.alternate_part WHERE alternate=?1 ORDER BY position")?;
    let mut rows = statement.query([id])?;
    while let Some(row) = rows.next()? {
        if !visit(part(row)?)? {
            break;
        }
    }
    Ok(())
}

pub(super) fn get_part(conn: &Connection, id: &str, n: u64) -> Result<Option<AlternatePart>> {
    let mut statement=conn.prepare_cached("SELECT alternate,position,source,source_hash,relation,body FROM authored.alternate_part WHERE alternate=?1 AND position=?2")?;
    let mut rows = statement.query(params![
        id,
        crate::to_i64(n, "alternate part number is out of range")?
    ])?;
    rows.next()?.map(part).transpose()
}

/// An alternate has a single predecessor. Both lookup directions matter:
/// the arriving row may itself be a missing base. A missing endpoint
/// carries no evidence about its binding yet.
pub(super) fn check_links(
    conn: &Connection,
    v: &Alternate,
    checked: &mut BTreeSet<String>,
) -> Result<()> {
    if conn
        .prepare_cached(
            "SELECT 1 FROM authored.alternate WHERE (id=?1 OR base=?2)
           AND (root<>?3 OR source<>?4 OR source_hash<>?5 OR kind<>?6
                OR from_lang IS NOT ?7 OR to_lang IS NOT ?8) LIMIT 1",
        )?
        .exists(params![
            v.base,
            v.id,
            v.root,
            v.source,
            &v.source_hash.0[..],
            v.kind.as_str(),
            v.from_lang,
            v.to_lang
        ])?
    {
        return Err(polylogue_model::Reason::AlternateRevisionChanges {}.into());
    }
    let Some(base) = &v.base else { return Ok(()) };
    // A new leaf cannot close a cycle. Imports in the opposite order
    // may reconnect both sides of a chain in a single insert.
    if base != &v.id
        && !conn
            .prepare_cached("SELECT 1 FROM authored.alternate WHERE base=?1 LIMIT 1")?
            .exists([&v.id])?
    {
        return Ok(());
    }
    let mut predecessor = conn.prepare_cached("SELECT base FROM authored.alternate WHERE id=?1")?;
    let mut path = BTreeSet::from([v.id.clone()]);
    let mut next = Some(base.clone());
    while let Some(id) = next {
        if checked.contains(&id) {
            break;
        }
        if !path.insert(id.clone()) {
            return Err(StoreError::stored_data(format!(
                "alternate revision cycle at {}",
                reference_string(&v.root, &id)
            )));
        }
        next = predecessor
            .query_row([id], |row| row.get::<_, Option<String>>(0))
            .optional()?
            .flatten();
    }
    checked.extend(path);
    Ok(())
}

pub(super) fn insert(conn: &Connection, v: &Alternate, counter: i64) -> Result<bool> {
    if let Some(existing) = get(conn, &v.id)? {
        let mut expected = v.clone();
        expected.commit_number = existing.commit_number;
        // The time is stored in Unix milliseconds.
        expected.created_at = millis(v.created_at)?;
        return if existing == expected {
            Ok(false)
        } else {
            Err(StoreError::Conflict(super::reference_string(
                &v.root, &v.id,
            )))
        };
    }
    check_links(conn, v, &mut BTreeSet::new())?;
    conn.execute("INSERT INTO authored.alternate(id,root,base,source,source_hash,kind,from_lang,to_lang,author,via,method,machine,created_at,commit_number) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14)",params![v.id,v.root,v.base,v.source,&v.source_hash.0[..],v.kind.as_str(),v.from_lang,v.to_lang,v.author.to_string(),v.via,v.method,v.machine,v.created_at.unix_ms(),counter])?;
    Ok(true)
}
pub(super) fn insert_part(conn: &Connection, p: &AlternatePart) -> Result<()> {
    if let Some(existing) = get_part(conn, &p.alternate, p.n)? {
        return if existing == *p {
            Ok(())
        } else {
            Err(StoreError::Conflict(format!(
                "alternate:{}#{}",
                p.alternate, p.n
            )))
        };
    }
    conn.execute("INSERT INTO authored.alternate_part(alternate,position,source,source_hash,relation,body) VALUES(?1,?2,?3,?4,?5,?6)",params![p.alternate,crate::to_i64(p.n, "alternate part number is out of range")?,p.of,&p.of_hash.0[..],p.relation.as_str(),crate::encoding::pack_text(&p.body)?])?;
    Ok(())
}
