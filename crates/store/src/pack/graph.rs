//! Everything a pack states, checked as a whole before any of it is admitted.
//!
//! A pack can hold millions of entries in any order, so what they name is
//! collected in a temporary database and checked by reading it in order.

use super::container::{GroupKind, canonical, within};
use super::records::{CatalogBlob, Entry, EntryId, Extent, Record, Step};
use super::{Outcome, Pack, Place, malformed, refuse};
use crate::{ConnExt as _, Result};
use polylogue_model::BlobHash;
use rusqlite::{Connection, OptionalExtension as _, params};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

const TABLES: &str = "
    PRAGMA journal_mode = OFF;
    PRAGMA synchronous = OFF;
    CREATE TABLE blob(
        hash BLOB PRIMARY KEY, start INTEGER NOT NULL, stored INTEGER NOT NULL,
        length INTEGER NOT NULL, frames BLOB NOT NULL, encoded BLOB NOT NULL
    ) STRICT, WITHOUT ROWID;
    -- The furthest byte any record names of a blob, and one record that does.
    CREATE TABLE need(
        blob BLOB PRIMARY KEY, reach INTEGER NOT NULL, place TEXT NOT NULL,
        -- 0: only vectors name it. Their values are read from the pack, and
        -- the archive does not keep the blob.
        kept INTEGER NOT NULL
    ) STRICT, WITHOUT ROWID;
    CREATE TABLE recorder(pk INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE) STRICT;
    -- One entry, with its chain when it adds bytes or the entry it looks at
    -- when it adds none (`start` is then NULL).
    CREATE TABLE entry(
        recorder INTEGER NOT NULL, sequence INTEGER NOT NULL, stamp INTEGER NOT NULL,
        input TEXT NOT NULL, of_recorder INTEGER NOT NULL, of_sequence INTEGER NOT NULL,
        start INTEGER, length INTEGER, group_number INTEGER NOT NULL,
        line_start INTEGER NOT NULL, line_length INTEGER NOT NULL, basis TEXT, witnessed INTEGER NOT NULL,
        PRIMARY KEY(recorder, sequence)
    ) STRICT, WITHOUT ROWID;
    CREATE INDEX entry_chain ON entry(of_recorder, of_sequence, stamp) WHERE start IS NOT NULL;
    -- Entries carried only as conflicts, which fill their recorder's range.
    CREATE TABLE disputed(
        recorder INTEGER NOT NULL, sequence INTEGER NOT NULL, PRIMARY KEY(recorder, sequence)
    ) STRICT, WITHOUT ROWID;
    CREATE TABLE other(
        kind TEXT NOT NULL, identity BLOB NOT NULL, group_number INTEGER NOT NULL,
        line_start INTEGER NOT NULL, line_length INTEGER NOT NULL,
        PRIMARY KEY(kind, identity)
    ) STRICT, WITHOUT ROWID;
";

/// A pack whose records are whole and fit together and the archive given.
#[derive(Debug)]
pub struct Contents {
    pub pack: Pack,
    pub(super) found: Connection,
}

impl Contents {
    /// Reads the pack at `path` for `archive`, and admits nothing.
    pub fn check(archive: &crate::Archive, path: &Path) -> Result<Self> {
        let held = crate::index::file::archive_sources(archive.paths())?;
        super::rows::only_own_entries(&held, &archive.blobs()?)?;
        Self::read(Pack::open(path)?, &held, archive.paths())
    }

    /// Reads every record of the pack. `archive` has `inputs.db` attached:
    /// what this pack builds on must already be there. The blobs themselves
    /// are checked when they are copied.
    pub(super) fn read(
        pack: Pack,
        archive: &Connection,
        paths: &crate::paths::HomePaths,
    ) -> Result<Self> {
        for id in &pack.manifest.requires {
            if !archive.exists(
                "SELECT EXISTS(SELECT 1 FROM inputs.pack WHERE id = ?1 AND complete = 1)",
                [&id.0[..]],
            )? {
                return Err(refuse(
                    Outcome::Missing,
                    "manifest",
                    format!("it builds on pack {id}, which is not here; import that one first"),
                ));
            }
        }
        // Deleted by SQLite when the connection closes.
        let place = tempfile::Builder::new()
            .prefix("pack-")
            .tempfile_in(paths.scratch_dir())?
            .into_temp_path();
        let found = Connection::open(&place)?;
        drop(place);
        found.execute_batch(TABLES)?;
        found.execute_batch("BEGIN")?;
        let this = Self { pack, found };
        let mut reading = Reading {
            found: &this.found,
            archive,
            paths,
            blobs: std::sync::Arc::new(paths.blobs()),
            external: this
                .pack
                .manifest
                .features
                .iter()
                .any(|f| f == super::EXTERNAL_REVISION),
            witnessed: this
                .pack
                .manifest
                .features
                .iter()
                .any(|feature| feature == super::ENTRY_COMMIT),
            recorders: HashMap::new(),
            counts: BTreeMap::new(),
        };
        for (number, group) in this.pack.manifest.groups.iter().enumerate() {
            let name = format!("group {number}");
            let bytes = this.pack.group(group, &name)?;
            let records = reading.group(group.kind, number, &bytes, &name)?;
            if records != group.records {
                return Err(malformed(
                    name,
                    format!(
                        "{records} records, where the manifest states {}",
                        group.records
                    ),
                ));
            }
        }
        if reading.counts != this.pack.manifest.counts {
            return Err(malformed(
                "manifest",
                "its counts differ from the records in its groups",
            ));
        }
        this.found.execute_batch("COMMIT")?;
        this.check_cut()?;
        this.check_layout()?;
        this.check_blob_ranges(archive)?;
        this.check_chains(archive)?;
        this.check_looks(archive)?;
        Ok(this)
    }

    /// Whether the cut and the entries agree: no gap, nothing outside, and
    /// stamps that rise within each input.
    fn check_cut(&self) -> Result<()> {
        let cut = self.pack.manifest.cut.get(&GroupKind::Inputs);
        let mut stated = cut.cloned().unwrap_or_default();
        let mut rows = self.found.prepare(
            "SELECT r.id, min(e.sequence), max(e.sequence), count(*)
             FROM (SELECT recorder, sequence FROM entry UNION SELECT * FROM disputed) e
             JOIN recorder r ON r.pk = e.recorder GROUP BY r.id",
        )?;
        let mut rows = rows.query([])?;
        while let Some(row) = rows.next()? {
            let id: String = row.get(0)?;
            let (first, last, count): (i64, i64, i64) = (row.get(1)?, row.get(2)?, row.get(3)?);
            let range = last - first + 1;
            if count < range {
                return Err(malformed(
                    "manifest",
                    format!(
                        "{} of the {range} entries {id} recorded from {first} to {last} are \
                         missing: the archive this pack was made from held only a part of them",
                        range - count
                    ),
                ));
            }
            if stated.remove(&id) != Some((first, last)) || count != range {
                return Err(malformed(
                    "manifest",
                    format!("the entries of {id} are not the range its cut states"),
                ));
            }
        }
        if let Some((id, _)) = stated.into_iter().next() {
            return Err(malformed(
                "manifest",
                format!("its cut states entries of {id}, and there are none"),
            ));
        }
        let fallen = self
            .found
            .query_row(
                "SELECT r.id, e.sequence FROM (
                     SELECT recorder, sequence, stamp,
                            lag(stamp) OVER (PARTITION BY recorder, input ORDER BY sequence) AS before
                     FROM entry WHERE witnessed=0
                 ) e JOIN recorder r ON r.pk = e.recorder WHERE e.stamp <= e.before LIMIT 1",
                [],
                |row| Ok(EntryId(row.get(0)?, row.get(1)?)),
            )
            .optional()?;
        if let Some(id) = fallen {
            return Err(malformed(
                id,
                "its stamp is not above the one before it of its input",
            ));
        }
        // Two branches can interleave under a foreign recorder. Only a
        // dependency, not an adjacent sequence, orders witnessed entries.
        let reversed = self
            .found
            .query_row(
                "SELECT r.id,e.sequence FROM entry e JOIN recorder r ON r.pk=e.recorder
             JOIN recorder b ON b.id=e.basis ->> '$[0][0]'
             JOIN entry p ON p.recorder=b.pk AND p.sequence=e.basis ->> '$[0][1]'
             WHERE e.basis IS NOT NULL AND (p.stamp>=e.stamp OR p.input<>e.input OR p.start IS NULL)
             LIMIT 1",
                [],
                |row| Ok(EntryId(row.get(0)?, row.get(1)?)),
            )
            .optional()?;
        if let Some(id) = reversed {
            return Err(malformed(
                id,
                "its basis is not an earlier revision of its input",
            ));
        }
        Ok(())
    }

    /// Whether head, blobs, groups, manifest and foot fill the file.
    fn check_layout(&self) -> Result<()> {
        let mut parts = self.pack.frame().to_vec();
        parts.extend(
            self.pack
                .manifest
                .groups
                .iter()
                .map(|g| (g.offset, g.stored)),
        );
        parts.sort_unstable();
        let mut parts = parts.into_iter().peekable();
        let mut end = 0;
        let mut next = |start: u64, length: u64| {
            if start != end {
                return Err(malformed(
                    format!("byte {}", end.min(start)),
                    "bytes no part of the pack states, or two parts state",
                ));
            }
            end = start + length;
            Ok(())
        };
        let mut blobs = self
            .found
            .prepare("SELECT start, stored FROM blob ORDER BY start")?;
        let mut blobs = blobs.query([])?;
        while let Some(row) = blobs.next()? {
            let (start, stored): (i64, i64) = (row.get(0)?, row.get(1)?);
            let start = start as u64;
            while let Some((at, length)) = parts.next_if(|(at, _)| *at <= start) {
                next(at, length)?;
            }
            next(start, stored as u64)?;
        }
        parts.try_for_each(|(at, length)| next(at, length))
    }

    /// Whether each blob a record names is in the pack or the archive and
    /// is long enough.
    fn check_blob_ranges(&self, archive: &Connection) -> Result<()> {
        let mut needs = self.found.prepare(
            "SELECT n.blob, n.reach, n.place, b.length, n.kept
             FROM need n LEFT JOIN blob b ON b.hash = n.blob",
        )?;
        let mut needs = needs.query([])?;
        while let Some(row) = needs.next()? {
            let hash = BlobHash(row.get(0)?);
            let (reach, place): (i64, String) = (row.get(1)?, row.get(2)?);
            let length = match row.get::<_, Option<i64>>(3)? {
                Some(length) => Some(length),
                None if !row.get::<_, bool>(4)? => {
                    return Err(refuse(
                        Outcome::Missing,
                        place,
                        format!("blob {hash}, which holds its values, is not in the pack"),
                    ));
                }
                None => archive.scalar_optional(
                    "SELECT length FROM inputs.blob WHERE hash = ?1",
                    [&hash.0[..]],
                )?,
            };
            match length {
                None => {
                    return Err(refuse(
                        Outcome::Missing,
                        place,
                        format!("blob {hash} is neither in the pack nor in the archive"),
                    ));
                }
                Some(length) if length < reach => {
                    return Err(malformed(
                        place,
                        format!("it names byte {reach} of blob {hash}, which has {length}"),
                    ));
                }
                Some(_) => {}
            }
        }
        Ok(())
    }

    /// Whether each chain's steps follow on one another, from the entry that
    /// started it or from a point the archive holds.
    fn check_chains(&self, archive: &Connection) -> Result<()> {
        let mut steps = self.found.prepare(
            "SELECT o.id, e.of_sequence, r.id, e.sequence, e.input, e.start, e.length, e.basis
             FROM entry e INDEXED BY entry_chain JOIN recorder r ON r.pk = e.recorder
             JOIN recorder o ON o.pk = e.of_recorder
             WHERE e.start IS NOT NULL
             ORDER BY e.of_recorder, e.of_sequence, e.stamp, r.id, e.sequence",
        )?;
        let mut steps = steps.query([])?;
        let mut open: Option<(EntryId, String, u64)> = None;
        // Where the steps of the open chain ended.
        let mut ends = std::collections::BTreeSet::new();
        while let Some(row) = steps.next()? {
            let chain = EntryId(row.get(0)?, row.get(1)?);
            let id = EntryId(row.get(2)?, row.get(3)?);
            let input: String = row.get(4)?;
            let (start, length) = (row.get::<_, i64>(5)? as u64, row.get::<_, i64>(6)? as u64);
            // Whether the archive has the chain up to where this step begins. It
            // can have more of it: another archive read on in the same file.
            // Admission then compares the bytes both state.
            let reaches_here = || {
                archive.exists(
                    "SELECT EXISTS(SELECT 1 FROM inputs.recorder n
                         JOIN inputs.revision c ON c.recorder = n.pk AND c.sequence = ?2
                         JOIN inputs.revision p ON p.input = c.input AND p.chain = c.chain
                         WHERE n.id = ?1 AND c.input = ?3 AND c.number = c.chain
                           AND p.length >= ?4)",
                    params![chain.0, chain.1, input, start as i64],
                )
            };
            // Whether a step in the archive ended exactly there. One that ended
            // inside what the archive held already is kept as a record.
            let ended_here = || {
                archive.exists(
                    "SELECT EXISTS(SELECT 1 FROM inputs.recorder n
                         JOIN inputs.revision c ON c.recorder = n.pk AND c.sequence = ?2
                         JOIN inputs.revision p ON p.input = c.input AND p.chain = c.chain
                         WHERE n.id = ?1 AND c.input = ?3 AND c.number = c.chain
                           AND p.length = ?4)
                     OR EXISTS(SELECT 1 FROM inputs.pack_record k WHERE k.kind = 'entry'
                           AND k.record ->> '$.step.chain[0]' = ?1
                           AND k.record ->> '$.step.chain[1]' = ?2
                           AND k.record ->> '$.input.id' = ?3
                           AND k.record ->> '$.step.length' = ?4)",
                    params![chain.0, chain.1, input, start as i64],
                )
            };
            match &open {
                Some((known, of, end)) if *known == chain => {
                    if *of != input {
                        return Err(malformed(id, format!("its chain, {chain}, is of {of}")));
                    }
                    // Two archives that read on in one file can state the
                    // same bytes; a gap is nobody's statement.
                    if *end < start || id == chain {
                        return Err(malformed(
                            id,
                            format!("it starts at byte {start}, and its chain ends at {end}"),
                        ));
                    }
                }
                _ if id == chain => {}
                _ if self.holds(&chain)? => {
                    return Err(malformed(
                        id,
                        format!("it is stamped before {chain}, its chain"),
                    ));
                }
                _ if reaches_here()? => {}
                _ if self
                    .held_basis(archive, row.get(7)?)?
                    .is_some_and(|parent| {
                        parent.input.id == input
                            && parent.step.bytes().is_some_and(|prefix| {
                                prefix.length == start
                                    && prefix.chain.unqualified() == chain.unqualified()
                            })
                    }) => {}
                _ => {
                    return Err(refuse(
                        Outcome::Missing,
                        id,
                        format!("no step here ends its chain, {chain}, at byte {start}"),
                    ));
                }
            }
            if !matches!(&open, Some((known, ..)) if *known == chain) {
                ends.clear();
            }
            // A step without bytes of its own is at a length the chain had, not
            // somewhere inside it.
            if id != chain && start == length && !ends.contains(&start) && !ended_here()? {
                return Err(malformed(
                    id,
                    format!("no step of its chain, {chain}, ends at byte {start}"),
                ));
            }
            ends.insert(length);
            let reach = match &open {
                Some((known, _, end)) if *known == chain => length.max(*end),
                _ => length,
            };
            open = Some((chain, input, reach));
        }
        Ok(())
    }

    /// A delta can continue a branch stored under another name here.
    fn held_basis(&self, archive: &Connection, basis: Option<String>) -> Result<Option<Entry>> {
        let Some(line) = basis else { return Ok(None) };
        let (id, commit, hash): (EntryId, Option<String>, BlobHash) = serde_json::from_str(&line)?;
        super::rows::basis_entry(archive, &id, commit.as_deref(), hash)
    }

    fn holds(&self, id: &EntryId) -> Result<bool> {
        self.found.exists(
            "SELECT EXISTS(SELECT 1 FROM entry e JOIN recorder r ON r.pk = e.recorder
             WHERE r.id = ?1 AND e.sequence = ?2)",
            params![id.0, id.1],
        )
    }

    /// Whether each entry that only looked names one that stored bytes.
    fn check_looks(&self, archive: &Connection) -> Result<()> {
        let mut looks = self.found.prepare(
            "SELECT r.id, e.sequence, o.id, e.of_sequence, e.input, e.length, t.length,
                 t.stamp >= e.stamp, e.basis
             FROM entry e JOIN recorder r ON r.pk = e.recorder
             JOIN recorder o ON o.pk = e.of_recorder
             LEFT JOIN entry t ON t.recorder = e.of_recorder AND t.sequence = e.of_sequence
                 AND t.input = e.input AND t.start IS NOT NULL
             WHERE e.start IS NULL",
        )?;
        let mut looks = looks.query([])?;
        while let Some(row) = looks.next()? {
            let id = EntryId(row.get(0)?, row.get(1)?);
            let of = EntryId(row.get(2)?, row.get(3)?);
            let input: String = row.get(4)?;
            if row.get::<_, Option<bool>>(7)? == Some(true) {
                return Err(malformed(
                    id,
                    format!("it is stamped before {of}, which it saw"),
                ));
            }
            let held: Option<i64> = if let Some(length) = row.get(6)? {
                Some(length)
            } else if let Some(parent) = self.held_basis(archive, row.get(8)?)? {
                parent.step.bytes().map(|bytes| bytes.length as i64)
            } else {
                archive.scalar_optional(
                    "SELECT v.length FROM inputs.recorder n JOIN inputs.revision v
                         ON v.recorder = n.pk AND v.sequence = ?2
                     WHERE n.id = ?1 AND v.input = ?3",
                    params![of.0, of.1, input],
                )?
            };
            let Some(held) = held else {
                return Err(refuse(
                    Outcome::Missing,
                    id,
                    format!("{of}, which it saw again, is not here"),
                ));
            };
            // A file seen holding part of a chain names the entry that
            // started it, which can be shorter.
            let seen: Option<i64> = row.get(5)?;
            if seen.is_some_and(|length| length > held)
                && (row.get::<_, Option<String>>(8)?.is_some()
                    || !self.chain_reaches(archive, &of, &input, seen)?)
            {
                return Err(malformed(id, format!("it saw more than {of} held")));
            }
        }
        Ok(())
    }

    fn chain_reaches(
        &self,
        archive: &Connection,
        start: &EntryId,
        input: &str,
        length: Option<i64>,
    ) -> Result<bool> {
        let given = params![start.0, start.1, input, length];
        Ok(self.found.scalar::<bool>(
            "SELECT EXISTS(SELECT 1 FROM entry e JOIN recorder o ON o.pk = e.of_recorder
             WHERE o.id = ?1 AND e.of_sequence = ?2 AND e.input = ?3 AND e.start IS NOT NULL
               AND e.length >= ?4)",
            given,
        )? || archive.scalar::<bool>(
            "SELECT EXISTS(SELECT 1 FROM inputs.recorder n
                 JOIN inputs.revision c ON c.recorder = n.pk AND c.sequence = ?2
                 JOIN inputs.revision v ON v.input = c.input AND v.chain = c.number
             WHERE n.id = ?1 AND c.input = ?3 AND v.length >= ?4)",
            given,
        )?)
    }

    /// The size of the pack's encoded blobs.
    pub(super) fn stored_bytes(&self) -> Result<u64> {
        let stored: i64 = self.found.scalar(
            "SELECT coalesce(sum(stored), 0) FROM blob WHERE hash NOT IN
                 (SELECT blob FROM need WHERE kept = 0)",
            [],
        )?;
        Ok(stored as u64)
    }

    /// Each record but the catalog's, after those it builds on: entries as
    /// they were recorded, then containers, then what names either, then
    /// queries, authored records and vectors as the pack orders them.
    pub(super) fn records(&self, mut each: impl FnMut(Record) -> Result<()>) -> Result<()> {
        // Groups are written in this order, so few are read twice.
        const OPEN_GROUPS: usize = 4;
        let mut open: Vec<(i64, Vec<u8>)> = Vec::new();
        for sql in [
            "SELECT e.group_number, e.line_start, e.line_length FROM entry e
             JOIN recorder r ON r.pk = e.recorder ORDER BY e.stamp, r.id, e.sequence",
            "SELECT group_number, line_start, line_length FROM other
             ORDER BY CASE
                 WHEN kind = 'container' THEN 0
                 WHEN kind IN ('query', 'run') THEN 2
                 WHEN kind IN ('request', 'annotation') THEN 3
                 WHEN kind IN ('vector', 'query_vector', 'vector_failure', 'provider_call') THEN 4
                 ELSE 1 END, group_number, line_start",
        ] {
            let mut lines = self.found.prepare(sql)?;
            let mut lines = lines.query([])?;
            while let Some(line) = lines.next()? {
                let (number, start, length) = <(i64, i64, i64)>::try_from(line)?;
                match open.iter().position(|(held, _)| *held == number) {
                    Some(at) => {
                        let group = open.remove(at);
                        open.push(group);
                    }
                    None => {
                        let group = &self.pack.manifest.groups[number as usize];
                        if open.len() == OPEN_GROUPS {
                            open.remove(0);
                        }
                        open.push((number, self.pack.group(group, &format!("group {number}"))?));
                    }
                }
                let (_, bytes) = open.last().expect("the group just read");
                let line = bytes
                    .get(start as usize..(start + length) as usize)
                    .ok_or_else(|| malformed("file", "it changed while it was read"))?;
                each(canonical(line, "file")?)?;
            }
        }
        Ok(())
    }

    /// Each blob of the pack the archive keeps, or each it does not because
    /// only vectors name it, in the file's order.
    pub(super) fn blobs(
        &self,
        kept: bool,
        mut each: impl FnMut(CatalogBlob) -> Result<()>,
    ) -> Result<()> {
        let mut blobs = self.found.prepare(
            "SELECT hash, start, stored, length, frames, encoded FROM blob b
             WHERE NOT EXISTS(SELECT 1 FROM need n WHERE n.blob = b.hash AND n.kept = 0) = ?1
             ORDER BY start",
        )?;
        let mut blobs = blobs.query([kept])?;
        while let Some(row) = blobs.next()? {
            each(catalog_blob(row)?)?;
        }
        Ok(())
    }

    pub(super) fn blob_at(&self, hash: BlobHash) -> Result<CatalogBlob> {
        Ok(self
            .found
            .prepare_cached(
                "SELECT hash, start, stored, length, frames, encoded FROM blob WHERE hash = ?1",
            )?
            .query_row([&hash.0[..]], catalog_blob)?)
    }
}

fn catalog_blob(row: &rusqlite::Row<'_>) -> rusqlite::Result<CatalogBlob> {
    Ok(CatalogBlob {
        blob: BlobHash(row.get(0)?),
        offset: row.get::<_, i64>(1)? as u64,
        stored: row.get::<_, i64>(2)? as u64,
        length: row.get::<_, i64>(3)? as u64,
        index: BlobHash(row.get(4)?),
        encoded: BlobHash(row.get(5)?),
    })
}

struct Reading<'a> {
    archive: &'a Connection,
    paths: &'a crate::paths::HomePaths,
    blobs: std::sync::Arc<crate::blobs::Blobs>,
    external: bool,
    witnessed: bool,
    found: &'a Connection,
    recorders: HashMap<String, i64>,
    counts: BTreeMap<String, u64>,
}

impl Reading<'_> {
    /// Takes in one group's records and answers how many there were.
    fn group(&mut self, kind: GroupKind, number: usize, bytes: &[u8], name: &str) -> Result<u64> {
        let mut records = 0;
        let mut start = 0;
        while start < bytes.len() {
            let name = format!("{name}, record {records}");
            let length = bytes[start..]
                .iter()
                .position(|byte| *byte == b'\n')
                .ok_or_else(|| malformed(&name, "its line does not end"))?;
            let line = &bytes[start..start + length];
            let record: Record = canonical(line, &name)?;
            if record.group() != kind {
                return Err(malformed(
                    name,
                    format!("a {} record in a group of {}", record.kind(), kind.as_str()),
                ));
            }
            *self.counts.entry(record.kind().into()).or_default() += 1;
            let line = (number, start, length);
            record.check(&name)?;
            let (ranges, whole) = record.blobs();
            for Extent(hash, start, length) in ranges {
                self.reach(*hash, start + length, kind != GroupKind::Vectors, &name)?;
            }
            if let Some(whole) = whole {
                self.reach(whole, 0, true, &name)?;
            }
            match record {
                Record::Entry(entry) => self.entry(&entry, line, &name)?,
                Record::Blob(blob) => self.blob(blob, &name)?,
                Record::Container(container) => {
                    self.other("container", &container.hash.0, line, &name)?;
                }
                Record::Member(member) => {
                    let mut identity = member.container.0.to_vec();
                    identity.extend(member.position.to_be_bytes());
                    self.other("member", &identity, line, &name)?;
                }
                Record::Body(body) => self.other("body", &body.hash.0, line, &name)?,
                // One identity can be disputed by several records.
                Record::Conflict(conflict) => {
                    self.other("conflict", &bytes[start..start + length], line, &name)?;
                    if let Record::Entry(entry) = &*conflict.record {
                        let recorder = self.recorder(&entry.recorder)?;
                        self.found.execute(
                            "INSERT INTO disputed VALUES (?1, ?2) ON CONFLICT DO NOTHING",
                            params![recorder, entry.sequence],
                        )?;
                    }
                }
                Record::External(ref external) => {
                    if external.required {
                        if !self.external || external.hash.is_none() {
                            return Err(malformed(
                                name,
                                "required original needs external-revision and a hash",
                            ));
                        }
                        if !external.present(self.archive, self.paths, &self.blobs)? {
                            return Err(refuse(
                                Outcome::Missing,
                                &name,
                                format!(
                                    "import the exact ordinary original for {} first",
                                    external.input
                                ),
                            ));
                        }
                    }
                    self.other("external", record.identity().as_bytes(), line, &name)?;
                }
                record @ (Record::Request(_)
                | Record::Annotation(_)
                | Record::Query(_)
                | Record::Run(_)
                | Record::Vector(_)
                | Record::QueryVector(_)
                | Record::VectorFailure(_)
                | Record::ProviderCall(_)) => {
                    self.other(record.kind(), record.identity().as_bytes(), line, &name)?;
                }
            }
            records += 1;
            start += length + 1;
        }
        Ok(records)
    }

    fn entry(
        &mut self,
        entry: &Entry,
        (group, start, length): (usize, usize, usize),
        name: &str,
    ) -> Result<()> {
        if !self.witnessed && (entry.commit.is_some() || entry.basis.is_some()) {
            return Err(malformed(
                name,
                "the manifest does not declare entry-commit",
            ));
        }
        let (of, range) = match &entry.step {
            Step::Seen { revision, length } => (revision, (None, Some(*length))),
            Step::Gone { revision } => (revision, (None, None)),
            step => {
                let bytes = step.bytes().expect("a step that stores");
                (&bytes.chain, (Some(bytes.offset), Some(bytes.length)))
            }
        };
        let out_of_range = |_| malformed(name, "a length is out of range");
        let recorder = self.recorder(&entry.recorder)?;
        let of_recorder = self.recorder(&of.0)?;
        let new = self
            .found
            .prepare_cached(
                "INSERT INTO entry VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)
                 ON CONFLICT DO NOTHING",
            )?
            .execute(params![
                recorder,
                entry.sequence,
                entry.stamp,
                entry.input.id,
                of_recorder,
                of.1,
                range
                    .0
                    .map(i64::try_from)
                    .transpose()
                    .map_err(out_of_range)?,
                range
                    .1
                    .map(i64::try_from)
                    .transpose()
                    .map_err(out_of_range)?,
                group as i64,
                start as i64,
                length as i64,
                entry
                    .basis
                    .as_ref()
                    .map(serde_json::to_string)
                    .transpose()?,
                entry.commit.is_some() || entry.basis.is_some(),
            ])?;
        if new == 0 {
            return Err(malformed(
                name,
                format!("{} is in the pack twice", entry.id()),
            ));
        }
        Ok(())
    }

    fn recorder(&mut self, id: &str) -> Result<i64> {
        if let Some(pk) = self.recorders.get(id) {
            return Ok(*pk);
        }
        self.found
            .execute("INSERT INTO recorder(id) VALUES (?1)", [id])?;
        let pk = self.found.last_insert_rowid();
        self.recorders.insert(id.to_owned(), pk);
        Ok(pk)
    }

    fn blob(&self, blob: CatalogBlob, name: &str) -> Result<()> {
        let place: Place = blob.place();
        within(place, i64::MAX as u64, name)?;
        let length = i64::try_from(blob.length)
            .map_err(|error| malformed(name, format!("a length is out of range: {error}")))?;
        let new = self
            .found
            .prepare_cached(
                "INSERT INTO blob VALUES (?1, ?2, ?3, ?4, ?5, ?6) ON CONFLICT DO NOTHING",
            )?
            .execute(params![
                &blob.blob.0[..],
                blob.offset as i64,
                blob.stored as i64,
                length,
                &blob.index.0[..],
                &blob.encoded.0[..],
            ])?;
        if new == 0 {
            return Err(malformed(
                name,
                format!("blob {} is in the catalog twice", blob.blob),
            ));
        }
        Ok(())
    }

    fn reach(&self, blob: BlobHash, reach: u64, kept: bool, name: &str) -> Result<()> {
        let reach = i64::try_from(reach)
            .map_err(|error| malformed(name, format!("a length is out of range: {error}")))?;
        self.found
            .prepare_cached(
                "INSERT INTO need VALUES (?1, ?2, ?3, ?4) ON CONFLICT(blob) DO UPDATE
                 SET reach = max(reach, excluded.reach), kept = max(kept, excluded.kept),
                     place = iif(excluded.reach > reach, excluded.place, place)
                 WHERE excluded.reach > reach OR excluded.kept > kept",
            )?
            .execute(params![&blob.0[..], reach, name, kept])?;
        Ok(())
    }

    fn other(
        &self,
        kind: &str,
        identity: &[u8],
        (group, start, length): (usize, usize, usize),
        name: &str,
    ) -> Result<()> {
        let new = self
            .found
            .prepare_cached("INSERT INTO other VALUES (?1, ?2, ?3, ?4, ?5) ON CONFLICT DO NOTHING")?
            .execute(params![
                kind,
                identity,
                group as i64,
                start as i64,
                length as i64
            ])?;
        if new == 0 {
            return Err(malformed(name, format!("this {kind} is in the pack twice")));
        }
        Ok(())
    }
}
