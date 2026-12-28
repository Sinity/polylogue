//! Copies a chosen set of inputs out of an archive into a new, smaller
//! archive home: the same `archive.json`, `inputs.db` holding only those
//! inputs and the blobs their extents name, those blobs' encoded frames
//! copied into new segments in their original order, and the other archive
//! databases. The new home has no index.
use rusqlite::{Connection, OpenFlags, params};
use serde_json::{Value, json};
use std::{
    collections::BTreeSet,
    fs,
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    process::Command,
};

/// Where a new segment starts once the current one reaches it; the store's
/// own segment target, so the copy is laid out as the store would lay it out.
const SEGMENT_TARGET: u64 = 4 << 30;

/// How each `inputs.db` table is reduced to the kept inputs, by name. A
/// table that is not listed refuses the copy: a new table needs a rule.
enum Rule {
    /// Every row.
    Whole,
    /// Rows whose `input` column names a kept input.
    ByInput(&'static str),
    /// Rows whose `(recorder, sequence)` names an entry of a kept input.
    ByEntry,
    /// No row, and the result says how many there were. A pack and what is
    /// kept of it beside the entries belong to no input.
    LeftOut,
    /// Rows derived by the copy itself.
    Rebuilt,
}

fn rule(table: &str) -> Option<Rule> {
    Some(match table {
        // A recorder's last sequence number stays, so what the copy records
        // later takes none that an input left out had.
        "meta" | "machine" | "commit_identity" | "recorder" => Rule::Whole,
        "input" => Rule::ByInput("id"),
        "revision" | "chain" | "extent" | "observation" => Rule::ByInput("input"),
        "assembled" => Rule::ByEntry,
        "pack" | "pack_record" => Rule::LeftOut,
        "container" | "container_member" | "blob" | "segment_file" => Rule::Rebuilt,
        _ => return None,
    })
}

fn sql(error: rusqlite::Error) -> String {
    error.to_string()
}

/// Opens a database file of the source archive without writing to it.
pub fn read_only(path: &Path) -> Result<Connection, String> {
    Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )
    .map_err(|e| format!("{}: {e}", path.display()))
}

/// Requests no copy-on-write for a directory before files are created in
/// it, as the daemon does for its archive on Btrfs. Filesystems without
/// the attribute refuse it, and the copy works there all the same.
fn no_cow(directory: &Path) {
    Command::new("chattr")
        .args(["+C", "--"])
        .arg(directory)
        .output()
        .ok();
}

/// Creates `destination` (an archive directory) holding `kept` of the
/// archive at `source`. Returns what was copied.
pub fn archive(
    source: &Path,
    kept: &BTreeSet<String>,
    destination: &Path,
) -> Result<Value, String> {
    fs::create_dir(destination).map_err(|e| format!("{}: {e}", destination.display()))?;
    no_cow(destination);
    fs::write(
        destination.join("archive.json"),
        fs::read(source.join("archive.json")).map_err(|e| format!("archive.json: {e}"))?,
    )
    .map_err(|e| format!("archive.json: {e}"))?;
    let inputs = inputs_db(source, kept, destination)?;
    for name in ["authored.db", "queries.db"] {
        backup(&source.join(name), &destination.join(name))?;
    }
    let vectors = vectors_db(&source.join("vectors.db"), &destination.join("vectors.db"))?;
    Ok(json!({"inputs": inputs, "vectors": vectors}))
}

/// A whole copy of a database of the frozen source: its file and its log,
/// which SQLite applies when the copy is first opened. Files are cloned
/// where the filesystem shares blocks.
fn backup(source: &Path, destination: &Path) -> Result<(), String> {
    for suffix in ["", "-wal"] {
        let from = PathBuf::from(format!("{}{suffix}", source.display()));
        if !from.exists() {
            continue;
        }
        let to = PathBuf::from(format!("{}{suffix}", destination.display()));
        let output = Command::new("cp")
            .args(["--reflink=auto", "--no-preserve=mode", "--"])
            .arg(&from)
            .arg(&to)
            .output()
            .map_err(|e| e.to_string())?;
        if !output.status.success() {
            return Err(format!(
                "copying {}: {}",
                from.display(),
                String::from_utf8_lossy(&output.stderr).trim()
            ));
        }
    }
    // Opening once applies the log, so the copy is one file like the others.
    Connection::open(destination)
        .and_then(|conn| conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE)"))
        .map_err(|e| format!("{}: {e}", destination.display()))
}

/// The source's schema statements of one kind, in their recorded order.
fn schema(conn: &Connection, kind: &str) -> Result<Vec<(String, String)>, String> {
    conn.prepare(
        "SELECT name, sql FROM sqlite_schema WHERE type=?1 AND sql IS NOT NULL
         AND name NOT LIKE 'sqlite_%' ORDER BY rowid",
    )
    .map_err(sql)?
    .query_map([kind], |r| Ok((r.get(0)?, r.get(1)?)))
    .map_err(sql)?
    .collect::<rusqlite::Result<_>>()
    .map_err(sql)
}

/// A new database with the source's tables and its header values, the
/// source attached as `src`; indexes, views and triggers come after the rows.
fn empty_like(source: &Path, destination: &Path) -> Result<(Connection, Vec<String>), String> {
    let conn = Connection::open(destination).map_err(sql)?;
    // Tables are filled one at a time; `foreign_key_check` checks the
    // result once the copy is whole.
    conn.execute_batch("PRAGMA foreign_keys=OFF").map_err(sql)?;
    let attach = format!(
        "file:{}?mode=ro",
        source.to_str().ok_or("a source path that is not UTF-8")?
    );
    conn.execute("ATTACH DATABASE ?1 AS src", [attach])
        .map_err(|e| format!("{}: {e}", source.display()))?;
    let src = read_only(source)?;
    for pragma in ["user_version", "application_id"] {
        let value: i64 = src
            .query_row(&format!("PRAGMA {pragma}"), [], |r| r.get(0))
            .map_err(sql)?;
        conn.execute_batch(&format!("PRAGMA main.{pragma}={value}"))
            .map_err(sql)?;
    }
    let mut tables = Vec::new();
    for (name, create) in schema(&src, "table")? {
        conn.execute_batch(&create).map_err(sql)?;
        tables.push(name);
    }
    Ok((conn, tables))
}

fn finish_schema(conn: &Connection, source: &Path) -> Result<(), String> {
    let src = read_only(source)?;
    for kind in ["index", "view", "trigger"] {
        for (_, create) in schema(&src, kind)? {
            conn.execute_batch(&create).map_err(sql)?;
        }
    }
    Ok(())
}

fn inputs_db(source: &Path, kept: &BTreeSet<String>, destination: &Path) -> Result<Value, String> {
    let from = source.join("inputs.db");
    let to = destination.join("inputs.db");
    let (conn, tables) = empty_like(&from, &to)?;
    conn.execute_batch("BEGIN; CREATE TEMP TABLE kept(id TEXT PRIMARY KEY) WITHOUT ROWID;")
        .map_err(sql)?;
    {
        let mut insert = conn.prepare("INSERT INTO kept VALUES (?1)").map_err(sql)?;
        for id in kept {
            insert.execute([id]).map_err(sql)?;
        }
    }
    let mut left_out = serde_json::Map::new();
    for table in &tables {
        match rule(table).ok_or_else(|| {
            format!("inputs.db table {table} has no copy rule; add one before sampling")
        })? {
            Rule::Whole => conn.execute(
                &format!("INSERT INTO main.{table} SELECT * FROM src.{table}"),
                [],
            ),
            Rule::ByInput(column) => conn.execute(
                &format!(
                    "INSERT INTO main.{table} SELECT t.* FROM kept k JOIN src.{table} t ON t.{column}=k.id"
                ),
                [],
            ),
            Rule::ByEntry => conn.execute(
                &format!(
                    "INSERT INTO main.{table} SELECT t.* FROM src.{table} t
                     WHERE EXISTS (SELECT 1 FROM src.revision r JOIN kept k ON k.id=r.input
                         WHERE r.recorder=t.recorder AND r.sequence=t.sequence)
                       OR EXISTS (SELECT 1 FROM src.observation o JOIN kept k ON k.id=o.input
                         WHERE o.recorder=t.recorder AND o.sequence=t.sequence)"
                ),
                [],
            ),
            Rule::LeftOut => conn
                .query_row(&format!("SELECT count(*) FROM src.{table}"), [], |r| {
                    r.get::<_, i64>(0)
                })
                .map(|rows| {
                    left_out.insert(table.clone(), rows.into());
                    0
                }),
            Rule::Rebuilt => Ok(0),
        }
        .map_err(|e| format!("copying {table}: {e}"))?;
    }
    // A container's listing is copied when every member input it names is
    // kept, and every container nested in it is copied. A member drawn
    // without the rest of its package keeps its own rows; its
    // observations still name the package it came from.
    conn.execute_batch(
        "CREATE TEMP TABLE kept_container(hash BLOB PRIMARY KEY) WITHOUT ROWID;
         INSERT INTO kept_container SELECT DISTINCT m.container FROM src.container_member m
           JOIN kept k ON k.id=m.input
           WHERE NOT EXISTS (SELECT 1 FROM src.container_member o WHERE o.container=m.container
             AND o.input IS NOT NULL AND o.input NOT IN (SELECT id FROM kept));",
    )
    .map_err(|e| format!("choosing containers: {e}"))?;
    // A container's nested containers are kept with it when they hold no
    // member input of their own, and must be kept when they do.
    loop {
        let added = conn
            .execute(
                "INSERT OR IGNORE INTO kept_container SELECT m.nested FROM src.container_member m
                 JOIN kept_container k ON k.hash=m.container
                 WHERE m.nested IS NOT NULL
                   AND NOT EXISTS (SELECT 1 FROM src.container_member o WHERE o.container=m.nested
                     AND o.input IS NOT NULL AND o.input NOT IN (SELECT id FROM kept))",
                [],
            )
            .map_err(sql)?;
        let removed = conn
            .execute(
                "DELETE FROM kept_container WHERE hash IN (SELECT m.container FROM src.container_member m
                 WHERE m.nested IS NOT NULL AND m.nested NOT IN (SELECT hash FROM kept_container))",
                [],
            )
            .map_err(sql)?;
        if added == 0 && removed == 0 {
            break;
        }
    }
    conn.execute_batch(
        "INSERT INTO main.container SELECT t.* FROM kept_container k JOIN src.container t ON t.hash=k.hash;
         INSERT INTO main.container_member SELECT t.* FROM kept_container k
           JOIN src.container_member t ON t.container=k.hash;",
    )
    .map_err(|e| format!("copying containers: {e}"))?;
    let partial: i64 = conn
        .query_row(
            "SELECT count(DISTINCT m.container) FROM src.container_member m JOIN kept k ON k.id=m.input
             WHERE m.container NOT IN (SELECT hash FROM kept_container)",
            [],
            |r| r.get(0),
        )
        .map_err(sql)?;
    let blobs = segments(&conn, source, destination)?;
    conn.execute_batch("COMMIT").map_err(sql)?;
    conn.execute_batch("DETACH DATABASE src").map_err(sql)?;
    finish_schema(&conn, &from)?;
    let check: Vec<String> = conn
        .prepare("PRAGMA foreign_key_check")
        .map_err(sql)?
        .query_map([], |r| r.get::<_, String>(0))
        .map_err(sql)?
        .collect::<rusqlite::Result<_>>()
        .map_err(sql)?;
    if !check.is_empty() {
        return Err(format!(
            "the copied inputs.db breaks foreign keys in {check:?}"
        ));
    }
    conn.execute_batch("VACUUM").map_err(sql)?;
    let count =
        |q: &str| -> Result<i64, String> { conn.query_row(q, [], |r| r.get(0)).map_err(sql) };
    Ok(json!({
        "inputs": count("SELECT count(*) FROM input")?,
        "revisions": count("SELECT count(*) FROM revision")?,
        "logical_bytes": count(
            "SELECT coalesce(sum(length),0) FROM (SELECT max(length) AS length FROM revision GROUP BY input, chain)"
        )?,
        "blobs": blobs,
        "containers": count("SELECT count(*) FROM container")?,
        "containers_left_out_with_members_kept": partial,
        "rows_left_out": left_out,
    }))
}

/// Copies the encoded frames of every blob a kept extent or entry names into
/// new segments, in the order they had in the source, and records them.
fn segments(conn: &Connection, source: &Path, destination: &Path) -> Result<Value, String> {
    let mut blobs: Vec<(Vec<u8>, i64, i64, hashed_blobs::Extent)> = conn
        .prepare(
            "SELECT b.hash, b.length, b.stored_length, b.location FROM src.blob b
             WHERE b.hash IN (SELECT blob FROM main.extent
               UNION SELECT sources FROM main.assembled WHERE sources IS NOT NULL)",
        )
        .map_err(sql)?
        .query_map([], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get::<_, Vec<u8>>(3)?))
        })
        .map_err(sql)?
        .map(|row| {
            let (hash, length, stored, location) = row.map_err(sql)?;
            let extent = hashed_blobs::Extent::decode(&location).map_err(|e| e.to_string())?;
            Ok((hash, length, stored, extent))
        })
        .collect::<Result<_, String>>()?;
    blobs.sort_by(|a, b| (&a.3.segment, a.3.offset).cmp(&(&b.3.segment, b.3.offset)));
    let directory = destination.join("segments");
    fs::create_dir(&directory).map_err(|e| format!("{}: {e}", directory.display()))?;
    no_cow(&directory);
    let mut number = 0u32;
    let mut out: Option<fs::File> = None;
    let mut end = 0u64;
    let mut input: Option<(String, fs::File)> = None;
    let mut written = Vec::new();
    let mut insert = conn
        .prepare("INSERT INTO main.blob(hash,length,stored_length,location) VALUES (?1,?2,?3,?4)")
        .map_err(sql)?;
    for (hash, length, stored, extent) in &blobs {
        if out.is_none() || end >= SEGMENT_TARGET {
            if let Some(file) = out.take() {
                file.sync_all().map_err(|e| e.to_string())?;
                written.push((format!("segments/{number:08}.seg"), end));
            }
            number += 1;
            let path = directory.join(format!("{number:08}.seg"));
            out = Some(fs::File::create(&path).map_err(|e| format!("{}: {e}", path.display()))?);
            end = 0;
        }
        if input
            .as_ref()
            .is_none_or(|(name, _)| *name != extent.segment)
        {
            let path = source.join(&extent.segment);
            let file = fs::File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            input = Some((extent.segment.clone(), file));
        }
        let (_, file) = input.as_mut().expect("opened above");
        file.seek(SeekFrom::Start(extent.offset))
            .map_err(|e| e.to_string())?;
        let target = out.as_mut().expect("opened above");
        let copied =
            std::io::copy(&mut file.take(extent.len), target).map_err(|e| e.to_string())?;
        if copied != extent.len {
            return Err(format!(
                "{} ends inside a blob at {}",
                extent.segment, extent.offset
            ));
        }
        let moved = hashed_blobs::Extent {
            segment: format!("segments/{number:08}.seg"),
            offset: end,
            ..extent.clone()
        };
        end += extent.len;
        insert
            .execute(params![hash, length, stored, moved.encode()])
            .map_err(sql)?;
    }
    if let Some(mut file) = out.take() {
        file.flush().map_err(|e| e.to_string())?;
        file.sync_all().map_err(|e| e.to_string())?;
        written.push((format!("segments/{number:08}.seg"), end));
    }
    for (name, length) in &written {
        conn.execute(
            "INSERT INTO main.segment_file(name, committed_length) VALUES (?1, ?2)",
            params![name, *length as i64],
        )
        .map_err(sql)?;
    }
    let last = written.last().map_or(0, |(_, length)| *length);
    fs::write(directory.join("committed-length"), last.to_le_bytes())
        .map_err(|e| format!("committed-length: {e}"))?;
    let stored_bytes: u64 = written.iter().map(|(_, length)| length).sum();
    Ok(json!({"blobs": blobs.len(), "segments": written.len(), "stored_bytes": stored_bytes}))
}

/// The vector store's schema and bookkeeping without vectors: vectors are
/// keyed by text, and which texts a sample holds is known only to its index.
fn vectors_db(source: &Path, destination: &Path) -> Result<Value, String> {
    let (conn, tables) = empty_like(source, destination)?;
    let mut copied = Vec::new();
    for table in &tables {
        if matches!(table.as_str(), "vector" | "vector_failure" | "query_vector") {
            continue;
        }
        conn.execute(
            &format!("INSERT INTO main.{table} SELECT * FROM src.{table}"),
            [],
        )
        .map_err(|e| format!("copying vectors.db {table}: {e}"))?;
        copied.push(table.clone());
    }
    conn.execute_batch("DETACH DATABASE src").map_err(sql)?;
    finish_schema(&conn, source)?;
    Ok(json!({"vectors": 0, "tables_copied": copied}))
}

/// Checks every stored extent of the copy against its recorded hashes.
pub fn verify(destination: &Path) -> Result<u64, String> {
    let conn = read_only(&destination.join("inputs.db"))?;
    let extents: Vec<hashed_blobs::Extent> = conn
        .prepare("SELECT location FROM blob")
        .map_err(sql)?
        .query_map([], |r| r.get::<_, Vec<u8>>(0))
        .map_err(sql)?
        .map(|row| hashed_blobs::Extent::decode(&row.map_err(sql)?).map_err(|e| e.to_string()))
        .collect::<Result<_, String>>()?;
    let mismatches = hashed_blobs::Reader::new(destination).scan(&extents);
    if let Some(first) = mismatches.first() {
        return Err(format!(
            "{} of {} copied blobs do not match their records, first {}: {}",
            mismatches.len(),
            extents.len(),
            first.extent.segment,
            first.error
        ));
    }
    Ok(extents.len() as u64)
}
