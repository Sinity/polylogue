//! An entry as its record states it, and as inputs.db keeps it.
//!
//! Both directions are here, so that an exported entry and the rows it is
//! admitted as cannot come to disagree: importing a pack twice compares each
//! record with what [`entry_at`] reads back.

use super::records::{
    Container, Entry, EntryId, Extent, InputName, Made, Member, Order, PlaceSeen, Record, Step,
    StepBytes, bytes_of,
};
use super::{Outcome, malformed};
use crate::blobs::Blobs;
use crate::input_rows::{Location, ObservationClass, ObservationRow, RevisionKind, RevisionRow};
use crate::row::{Rows as _, row};
use crate::{ConnExt as _, OptionExt as _, Result, StoreError};
use base64::Engine as _;
use polylogue_model::BlobHash;
use rusqlite::{Connection, OptionalExtension as _, params};

row! {
    /// What an entry says of its bytes beside where they were found.
    struct AssembledRow {
        arrangement: String,
        made_by: Option<String>,
        recipe: Option<String>,
        sources: Option<[u8; 32]>,
    }
    statements {
        const OF_ENTRY = "SELECT arrangement, made_by, recipe, sources FROM inputs.assembled
            WHERE recorder = ?1 AND sequence = ?2";
    }
}

row! {
    /// One range of a blob in a chain's bytes.
    struct ExtentRow {
        chain_offset: i64,
        length: i64,
        blob: [u8; 32],
        blob_offset: i64,
    }
    statements {
        const OVER_RANGE = "SELECT chain_offset, length, blob, blob_offset FROM inputs.extent
            WHERE input = ?1 AND chain = ?2 AND chain_offset < ?4 AND chain_offset + length > ?3
            ORDER BY chain_offset";
    }
}

#[cfg(test)]
pub(crate) fn declared_rows(check: &mut crate::row::Check<'_>) {
    check.row::<AssembledRow>();
    check.row::<ExtentRow>();
}

fn length_of(stored: i64) -> Result<u64> {
    u64::try_from(stored).map_err(|error| StoreError::stored(0, format!("a length: {error}")))
}

fn number_in_range(number: u64) -> Result<i64> {
    crate::to_i64(number, "a pack's number exceeds the archive's range")
}

/// The entry that made revision `number` of `input`.
fn name_of(conn: &Connection, input: &str, number: i64) -> Result<EntryId> {
    conn.prepare_cached(
        "SELECT n.id, v.sequence FROM inputs.revision v JOIN inputs.recorder n ON n.pk = v.recorder
         WHERE v.input = ?1 AND v.number = ?2",
    )?
    .query_row(params![input, number], |row| {
        Ok(EntryId(row.get(0)?, row.get(1)?))
    })
    .optional()?
    .ok_or_else(|| StoreError::stored(0, format!("{input} has no revision {number}")))
}

/// The number and chain of the revision an entry made, when it is here.
fn revision_of(conn: &Connection, input: &str, id: &EntryId) -> Result<Option<RevisionRow>> {
    let Some(recorder) = recorder(conn, &id.0)? else {
        return Ok(None);
    };
    let row = conn.maybe(&RevisionRow::OF_ENTRY, params![recorder, id.1])?;
    Ok(row.filter(|row| row.input == input))
}

fn recorder(conn: &Connection, id: &str) -> Result<Option<i64>> {
    conn.value("SELECT pk FROM inputs.recorder WHERE id = ?1", [id])
}

/// The bytes `[start, end)` of a chain, as ranges of blobs.
fn extents(
    conn: &Connection,
    input: &str,
    chain: i64,
    start: u64,
    end: u64,
) -> Result<Vec<Extent>> {
    if start == end {
        return Ok(Vec::new());
    }
    let rows = conn.all(
        &ExtentRow::OVER_RANGE,
        params![input, chain, number_in_range(start)?, number_in_range(end)?],
    )?;
    let mut at = start;
    let mut found = Vec::with_capacity(rows.len());
    for row in rows {
        let offset = length_of(row.chain_offset)?;
        let stop = (offset + length_of(row.length)?).min(end);
        if offset > at {
            break;
        }
        found.push(Extent(
            BlobHash(row.blob),
            length_of(row.blob_offset)? + (at - offset),
            stop - at,
        ));
        at = stop;
    }
    (at == end)
        .then_some(found)
        .or_stored("a chain's extents have a gap")
}

/// The length a chain had before revision `number`.
fn length_before(conn: &Connection, input: &str, chain: i64, number: i64) -> Result<Option<u64>> {
    conn.value::<Option<i64>>(
        "SELECT max(length) FROM inputs.revision WHERE input = ?1 AND chain = ?2 AND number < ?3",
        params![input, chain, number],
    )?
    .flatten()
    .map(length_of)
    .transpose()
}

/// An entry whose rows alone would not state it as its recorder does.
fn kept(conn: &Connection, id: &EntryId) -> Result<Option<Entry>> {
    let line: Option<String> = conn.value(
        "SELECT record FROM inputs.pack_record
         WHERE kind = 'entry' AND identity = ?1 AND conflict = 0",
        [id.to_string()],
    )?;
    match line.map(|line| serde_json::from_str(&line)).transpose()? {
        None => Ok(None),
        Some(Record::Entry(entry)) => Ok(Some(*entry)),
        Some(_) => Err(StoreError::stored(
            0,
            format!("{id} is kept as another record"),
        )),
    }
}

/// One entry this archive holds, as the archive that recorded it states it.
pub(super) fn entry_at(conn: &Connection, id: &EntryId) -> Result<Option<Entry>> {
    if let Some(kept) = kept(conn, id)? {
        return Ok(Some(kept));
    }
    let Some(recorder) = recorder(conn, &id.0)? else {
        return Ok(None);
    };
    let revision = conn.maybe(&RevisionRow::OF_ENTRY, params![recorder, id.1])?;
    let observation = conn.maybe(&ObservationRow::OF_ENTRY, params![recorder, id.1])?;
    let (input, number) = match (&revision, &observation) {
        (Some(revision), _) => (revision.input.clone(), revision.number),
        (None, Some(observation)) => (observation.input.clone(), observation.number),
        (None, None) => return Ok(None),
    };
    let step = match (&revision, &observation) {
        (Some(revision), _) => stored_step(conn, revision)?,
        (None, Some(observation)) => looked(conn, observation)?,
        (None, None) => unreachable!("one of the two is here"),
    };
    let place = match (&observation, &revision) {
        (Some(observation), _) => Some(place_of(observation)?),
        (None, Some(revision)) => match revision.seen_at {
            None => None,
            Some(seen_at) => {
                let before = ObservationRow::before(conn, &input, recorder, number)?
                    .or_stored("an append names no place, and nothing before it does")?;
                Some(PlaceSeen {
                    length: None,
                    mtime_ns: revision.file_mtime_ns,
                    ctime_ns: revision.file_ctime_ns,
                    seen_at,
                    reading: None,
                    import: None,
                    ..place_of(&before)?
                })
            }
        },
        (None, None) => None,
    };
    let assembled = conn.maybe(&AssembledRow::OF_ENTRY, params![recorder, id.1])?;
    let origin = conn.scalar("SELECT origin FROM inputs.input WHERE id = ?1", [&input])?;
    let (order, made, sources) = match assembled {
        None => (Order::Recorded, None, None),
        Some(row) => (
            match row.arrangement.as_str() {
                "recorded" => Order::Recorded,
                "assigned" => Order::Assigned,
                other => return Err(StoreError::stored(0, format!("arrangement {other}"))),
            },
            row.made_by
                .zip(row.recipe)
                .map(|(by, recipe)| Made { by, recipe }),
            row.sources.map(BlobHash),
        ),
    };
    Ok(Some(Entry {
        recorder: id.0.clone(),
        sequence: id.1,
        stamp: number,
        input: InputName { id: input, origin },
        step,
        place,
        order,
        made,
        sources,
    }))
}

fn stored_step(conn: &Connection, revision: &RevisionRow) -> Result<Step> {
    let (input, chain) = (revision.input.as_str(), revision.chain);
    let length = length_of(revision.length)?;
    let starts = chain == revision.number;
    let offset = if starts {
        0
    } else {
        length_before(conn, input, chain, revision.number)?
            .or_stored("a chain has no revision before this one")?
    };
    let bytes = StepBytes {
        chain: name_of(conn, input, chain)?,
        offset,
        length,
        extents: extents(conn, input, chain, offset, length)?,
        compared: revision.compared_length.map(length_of).transpose()?,
    };
    Ok(match revision.kind {
        RevisionKind::First => Step::First(bytes),
        RevisionKind::Imported => Step::Imported(bytes),
        RevisionKind::Appended => Step::Appended(bytes),
        RevisionKind::Rewritten => Step::Rewritten(bytes),
    })
}

fn looked(conn: &Connection, observation: &ObservationRow) -> Result<Step> {
    // A prefix of a chain is held by the chain, not by one of its revisions.
    let held = observation
        .revision
        .or(observation.chain)
        .or_stored("an observation names no revision")?;
    let revision = name_of(conn, &observation.input, held)?;
    Ok(if observation.kind == ObservationClass::Deleted {
        Step::Gone { revision }
    } else {
        Step::Seen {
            revision,
            length: length_of(observation.length.or_stored("a sighting has no length")?)?,
        }
    })
}

fn place_of(row: &ObservationRow) -> Result<PlaceSeen> {
    let details: Option<serde_json::Value> = row
        .details_json
        .as_deref()
        .map(serde_json::from_str)
        .transpose()?;
    let imported = details.as_ref().is_some_and(|d| d.get("import").is_some());
    let (reading, import) = if imported {
        (None, details)
    } else {
        (details, None)
    };
    Ok(PlaceSeen {
        machine: row.machine.clone(),
        host: row.host.clone(),
        path_b64: base64::engine::general_purpose::STANDARD.encode(&row.path_bytes),
        device: row.file_device,
        inode: row.file_inode,
        length: row.file_length,
        mtime_ns: row.file_mtime_ns,
        ctime_ns: row.file_ctime_ns,
        seen_at: row.seen_at,
        reading,
        import,
    })
}

/// Whether two statements of one entry say the same. Stored bytes can be cut
/// into other blobs than they were recorded in, so extents are compared by
/// what they hold.
fn same(blobs: &Blobs, held: &Entry, given: &Entry) -> Result<bool> {
    if held == given {
        return Ok(true);
    }
    let bare = |entry: &Entry| {
        let mut entry = entry.clone();
        if let Some(bytes) = entry.step.bytes_mut() {
            bytes.extents.clear();
        }
        entry
    };
    if bare(held) != bare(given) {
        return Ok(false);
    }
    match (held.step.bytes(), given.step.bytes()) {
        (Some(held), Some(given)) => same_bytes(blobs, &held.extents, &given.extents),
        _ => Ok(true),
    }
}

/// The part `[from, to)` of the bytes the extents hold together.
fn cut(extents: &[Extent], from: u64, to: u64) -> Vec<Extent> {
    let mut at = 0;
    let mut kept = Vec::new();
    for Extent(blob, start, length) in extents {
        let (first, last) = (from.max(at), to.min(at + length));
        if first < last {
            kept.push(Extent(*blob, start + (first - at), last - first));
        }
        at += length;
    }
    kept
}

fn same_bytes(blobs: &Blobs, left: &[Extent], right: &[Extent]) -> Result<bool> {
    const WINDOW: u64 = 4 << 20;
    let (mut left, mut right) = (left.iter().copied(), right.iter().copied());
    let (mut a, mut b) = (left.next(), right.next());
    loop {
        let (Some(x), Some(y)) = (a, b) else {
            return Ok(a.is_none() && b.is_none());
        };
        let alike = (x.0, x.1) == (y.0, y.1);
        let length = x.2.min(y.2).min(if alike { u64::MAX } else { WINDOW });
        let read = |Extent(hash, start, _): Extent| {
            blobs.read_range(&hashed_blobs::Hash(hash.0), start, length)
        };
        if !alike && read(x)? != read(y)? {
            return Ok(false);
        }
        let rest = |Extent(hash, start, whole): Extent| {
            (whole > length).then_some(Extent(hash, start + length, whole - length))
        };
        a = rest(x).or_else(|| left.next());
        b = rest(y).or_else(|| right.next());
    }
}

/// What an entry became.
enum Admitted {
    As(Outcome),
    /// It adds nothing to what the archive holds of its chain, so it is kept
    /// as it states itself.
    Kept,
}

/// How the bytes of a step fit what the archive holds of their chain.
enum Placed {
    /// They follow it, all new.
    Follows(i64),
    /// The first `held` bytes of the chain are here, from another archive
    /// that read on in the same file, and what follows them is new.
    Overlaps {
        chain: i64,
        held: u64,
    },
    /// All of them are here.
    Within,
    Differs,
}

/// What admits the records of one pack in one transaction.
pub(crate) struct Admission<'a> {
    pub tx: &'a Connection,
    pub blobs: &'a Blobs,
    pub pack: BlobHash,
    pub commit_number: i64,
}

impl Admission<'_> {
    /// Admits one record whose blobs are stored. Records come after those
    /// they build on, except that a member can name an input of another pack.
    pub fn admit(&self, record: &Record) -> Result<Outcome> {
        let outcome = match record {
            Record::Entry(entry) => match self.entry(entry)? {
                Admitted::As(outcome) => outcome,
                Admitted::Kept => return self.keep(record, false),
            },
            Record::Container(container) => self.container(container)?,
            Record::Member(member) => self.member(member)?,
            Record::Body(_) | Record::External(_) => return self.keep(record, false),
            Record::Conflict(conflict) => return self.keep(&conflict.record, true),
            Record::Blob(_)
            | Record::Request(_)
            | Record::Annotation(_)
            | Record::Query(_)
            | Record::Run(_)
            | Record::Vector(_)
            | Record::QueryVector(_)
            | Record::VectorFailure(_)
            | Record::ProviderCall(_) => {
                return Err(StoreError::internal(
                    "a record of another file was given to the inputs",
                ));
            }
        };
        if outcome == Outcome::Conflicting {
            return self.keep(record, true);
        }
        Ok(outcome)
    }

    /// Keeps a record as it states itself. One that names something already
    /// kept with other content is a conflict too, and both stay.
    fn keep(&self, record: &Record, conflict: bool) -> Result<Outcome> {
        let identity = record.identity();
        let line =
            canonical_json::canonical_json(record).map_err(|error| malformed(&identity, error))?;
        let hash = BlobHash::of(&line);
        let kind = record.kind();
        let (alike, others): (bool, bool) = self
            .tx
            .prepare_cached(
                "SELECT count(*) FILTER (WHERE hash = ?3) > 0, count(*) FILTER (WHERE hash <> ?3) > 0
                 FROM inputs.pack_record WHERE kind = ?1 AND identity = ?2",
            )?
            .query_row(params![kind, identity, &hash.0[..]], |row| {
                Ok((row.get(0)?, row.get(1)?))
            })?;
        let conflict = conflict || others;
        if conflict {
            // Which of them came first says nothing about which is right.
            self.tx.execute(
                "UPDATE inputs.pack_record SET conflict = 1
                 WHERE kind = ?1 AND identity = ?2 AND conflict = 0",
                params![kind, identity],
            )?;
        }
        if !alike {
            self.tx
                .prepare_cached(
                    "INSERT INTO inputs.pack_record(kind, identity, hash, conflict, record, pack,
                         commit_number)
                     VALUES (?1, ?2, ?3, ?4, CAST(?5 AS TEXT), ?6, ?7)",
                )?
                .execute(params![
                    kind,
                    identity,
                    &hash.0[..],
                    conflict,
                    line,
                    &self.pack.0[..],
                    self.commit_number
                ])?;
        }
        Ok(match (conflict, alike) {
            (true, _) => Outcome::Conflicting,
            (false, true) => Outcome::Repeated,
            (false, false) => Outcome::Accepted,
        })
    }

    fn entry(&self, entry: &Entry) -> Result<Admitted> {
        const CONFLICTING: Result<Admitted> = Ok(Admitted::As(Outcome::Conflicting));
        let tx = self.tx;
        if let Some(held) = entry_at(tx, &entry.id())? {
            return Ok(Admitted::As(if same(self.blobs, &held, entry)? {
                Outcome::Repeated
            } else {
                Outcome::Conflicting
            }));
        }
        let input = entry.input.id.as_str();
        let of_another_origin = tx.scalar::<bool>(
            "SELECT EXISTS(SELECT 1 FROM inputs.input WHERE id = ?1 AND origin <> ?2)",
            params![input, entry.input.origin],
        )?;
        if of_another_origin {
            return CONFLICTING;
        }
        let number = self.number(entry)?;
        // What the entry adds, all known before the first row is written.
        let mut revision = None;
        let (class, held, chain, length) = match &entry.step {
            Step::Seen { revision: of, .. } | Step::Gone { revision: of } => {
                let Some(held) = revision_of(tx, input, of)? else {
                    // A look at an entry that is only kept is kept with it.
                    return if kept(tx, of)?.is_some() {
                        Ok(Admitted::Kept)
                    } else {
                        CONFLICTING
                    };
                };
                match &entry.step {
                    Step::Seen { length, .. } => {
                        let length = number_in_range(*length)?;
                        let class = if held.kind == RevisionKind::Imported {
                            ObservationClass::Imported
                        } else {
                            ObservationClass::Back
                        };
                        if held.length == length {
                            (class, Some(held.number), None, Some(length))
                        } else {
                            (class, None, Some(held.chain), Some(length))
                        }
                    }
                    _ => (ObservationClass::Deleted, Some(held.number), None, None),
                }
            }
            step => {
                let bytes = step.bytes().expect("a step that stores");
                let (chain, from) = match self.placed(entry, number, bytes)? {
                    Placed::Follows(chain) => (chain, bytes.offset),
                    Placed::Overlaps { chain, held } => {
                        self.keep(&Record::Entry(Box::new(entry.clone())), false)?;
                        (chain, held)
                    }
                    Placed::Within => return Ok(Admitted::Kept),
                    Placed::Differs => return CONFLICTING,
                };
                let (kind, class) = match step {
                    Step::First(_) => (RevisionKind::First, ObservationClass::First),
                    Step::Imported(_) => (RevisionKind::Imported, ObservationClass::Imported),
                    Step::Appended(_) => (RevisionKind::Appended, ObservationClass::Appended),
                    _ => (RevisionKind::Rewritten, ObservationClass::Rewritten),
                };
                let length = number_in_range(bytes.length)?;
                revision = Some((kind, chain, bytes, from));
                (class, Some(number), None, Some(length))
            }
        };

        if number != entry.stamp {
            // It states its own number wherever it goes from here.
            self.keep(&Record::Entry(Box::new(entry.clone())), false)?;
        }
        let recorder = self.recorder(entry)?;
        crate::input_rows::input(tx, input, &entry.input.origin)?;
        if let Some((kind, chain, bytes, from)) = revision {
            let place = entry.place.as_ref();
            tx.insert(
                &RevisionRow::INSERT,
                &RevisionRow {
                    input: input.into(),
                    number,
                    kind,
                    chain,
                    length: number_in_range(bytes.length)?,
                    seen_at: place.map(|place| place.seen_at),
                    file_mtime_ns: place.and_then(|place| place.mtime_ns),
                    file_ctime_ns: place.and_then(|place| place.ctime_ns),
                    compared_length: bytes.compared.map(number_in_range).transpose()?,
                    recorder,
                    sequence: entry.sequence,
                    commit_number: self.commit_number,
                },
            )?;
            if chain == number {
                crate::input_rows::chain(tx, input, number, self.commit_number)?;
            }
            self.extents(input, chain, bytes, from)?;
        }
        if let Some(place) = &entry.place {
            let path_bytes = bytes_of(&place.path_b64, "entry")?;
            // As the recorder does, an append that found the file still in
            // its place writes no observation.
            let still = entry.step.is_append()
                && place.length.is_none()
                && place.reading.is_none()
                && place.import.is_none()
                && ObservationRow::before(tx, input, recorder, number)?.is_some_and(|last| {
                    last.host == place.host
                        && last.still_there(&Location {
                            machine: &place.machine,
                            path_bytes: &path_bytes,
                            device: place.device,
                            inode: place.inode,
                        })
                });
            if !still {
                self.observed(
                    entry,
                    number,
                    place,
                    path_bytes,
                    recorder,
                    (class, held, chain, length),
                )?;
            }
        }
        if entry.order == Order::Assigned || entry.made.is_some() || entry.sources.is_some() {
            tx.prepare_cached(
                "INSERT INTO inputs.assembled(recorder, sequence, arrangement, made_by, recipe,
                     sources, commit_number)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            )?
            .execute(params![
                recorder,
                entry.sequence,
                match entry.order {
                    Order::Recorded => "recorded",
                    Order::Assigned => "assigned",
                },
                entry.made.as_ref().map(|made| &made.by),
                entry.made.as_ref().map(|made| &made.recipe),
                entry.sources.map(|sources| sources.0.to_vec()),
                self.commit_number,
            ])?;
        }
        Ok(Admitted::As(Outcome::Accepted))
    }

    /// The number an entry gets here: the one it states, unless another
    /// archive that ends its numbers with the same digits gave its own entry
    /// of the input that number. Then the archive with the smaller ID comes
    /// first, whichever arrived first.
    fn number(&self, entry: &Entry) -> Result<i64> {
        let input = entry.input.id.as_str();
        let holder = |number: i64| -> Result<Option<String>> {
            self.tx.value(
                "SELECT n.id FROM (
                     SELECT recorder FROM inputs.revision WHERE input = ?1 AND number = ?2
                     UNION ALL SELECT recorder FROM inputs.observation WHERE id = ?3) h
                 JOIN inputs.recorder n ON n.pk = h.recorder LIMIT 1",
                params![
                    input,
                    number,
                    crate::input_rows::observation_id(number, input)
                ],
            )
        };
        let stated = entry.stamp;
        let Some(other) = holder(stated)? else {
            return Ok(stated);
        };
        if entry.recorder < other && stated > 1 && holder(stated - 1)?.is_none() {
            return Ok(stated - 1);
        }
        let mut number = stated + 1;
        while holder(number)?.is_some() {
            number += 1;
        }
        Ok(number)
    }

    /// How a step's bytes fit the chain they belong to.
    fn placed(&self, entry: &Entry, number: i64, bytes: &StepBytes) -> Result<Placed> {
        let (tx, input) = (self.tx, entry.input.id.as_str());
        if bytes.chain == entry.id() {
            return Ok(Placed::Follows(number));
        }
        let Some(start) = revision_of(tx, input, &bytes.chain)? else {
            return Ok(Placed::Differs);
        };
        let chain = start.chain;
        let (held, last): (Option<i64>, Option<i64>) = tx
            .prepare_cached(
                "SELECT max(length), max(number) FROM inputs.revision
                 WHERE input = ?1 AND chain = ?2",
            )?
            .query_row(params![input, chain], |row| Ok((row.get(0)?, row.get(1)?)))?;
        let held = length_of(held.or_stored("a chain has no revision")?)?;
        let newest = last.is_some_and(|last| last < number);
        if chain != start.number || held < bytes.offset {
            return Ok(Placed::Differs);
        }
        if held == bytes.offset && newest {
            return Ok(Placed::Follows(chain));
        }
        let both = held.min(bytes.length);
        let there = extents(tx, input, chain, bytes.offset, both)?;
        let given = cut(&bytes.extents, 0, both - bytes.offset);
        Ok(if !same_bytes(self.blobs, &there, &given)? {
            Placed::Differs
        } else if bytes.length <= held {
            Placed::Within
        } else if newest {
            Placed::Overlaps { chain, held }
        } else {
            // Its bytes would come before a revision that lacks them.
            Placed::Differs
        })
    }

    /// Stores the bytes of a step from byte `from` of its chain on.
    fn extents(&self, input: &str, chain: i64, bytes: &StepBytes, from: u64) -> Result<()> {
        let mut insert = self.tx.prepare_cached(
            "INSERT INTO inputs.extent(input, chain, chain_offset, length, blob, blob_offset,
                 commit_number)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
        )?;
        let mut offset = from;
        let new = cut(
            &bytes.extents,
            from - bytes.offset,
            bytes.length - bytes.offset,
        );
        for Extent(blob, start, length) in new {
            insert.execute(params![
                input,
                chain,
                number_in_range(offset)?,
                number_in_range(length)?,
                &blob.0[..],
                number_in_range(start)?,
                self.commit_number,
            ])?;
            offset += length;
        }
        Ok(())
    }

    fn observed(
        &self,
        entry: &Entry,
        number: i64,
        place: &PlaceSeen,
        path_bytes: Vec<u8>,
        recorder: i64,
        (kind, revision, chain, length): (ObservationClass, Option<i64>, Option<i64>, Option<i64>),
    ) -> Result<()> {
        self.tx
            .prepare_cached(
                "INSERT INTO inputs.machine(id, host, first_seen_at) SELECT ?1, ?2, ?3
                 WHERE ?2 IS NOT NULL
                 ON CONFLICT(id, host) DO UPDATE SET first_seen_at = excluded.first_seen_at
                 WHERE excluded.first_seen_at < machine.first_seen_at",
            )?
            .execute(params![place.machine, place.host, place.seen_at])?;
        let details = place.import.as_ref().or(place.reading.as_ref());
        self.tx.insert(
            &ObservationRow::INSERT,
            &ObservationRow {
                id: crate::input_rows::observation_id(number, &entry.input.id),
                number,
                recorder,
                sequence: entry.sequence,
                input: entry.input.id.clone(),
                machine: place.machine.clone(),
                host: place.host.clone(),
                kind,
                revision,
                chain,
                length,
                file_device: place.device,
                file_inode: place.inode,
                file_length: place.length,
                file_mtime_ns: place.mtime_ns,
                file_ctime_ns: place.ctime_ns,
                details_json: details.map(serde_json::to_string).transpose()?,
                seen_at: place.seen_at,
                commit_number: self.commit_number,
                path_bytes,
            },
        )
    }

    /// The key of an entry's recorder, which now holds this entry.
    fn recorder(&self, entry: &Entry) -> Result<i64> {
        Ok(self
            .tx
            .prepare_cached(
                "INSERT INTO inputs.recorder(id, sequence) VALUES (?1, ?2)
                 ON CONFLICT(id) DO UPDATE SET sequence = max(sequence, excluded.sequence)
                 RETURNING pk",
            )?
            .query_row(params![entry.recorder, entry.sequence], |row| row.get(0))?)
    }

    fn container(&self, container: &Container) -> Result<Outcome> {
        let new = self
            .tx
            .prepare_cached(
                "INSERT INTO inputs.container(hash, format, length, member_count, commit_number)
                 VALUES (?1, ?2, ?3, ?4, ?5) ON CONFLICT DO NOTHING",
            )?
            .execute(params![
                &container.hash.0[..],
                container.format,
                number_in_range(container.length)?,
                number_in_range(container.members)?,
                self.commit_number,
            ])?;
        if new == 1 {
            return Ok(Outcome::Accepted);
        }
        let held = container_at(self.tx, container.hash)?;
        Ok(if held.as_ref() == Some(container) {
            Outcome::Repeated
        } else {
            Outcome::Conflicting
        })
    }

    fn member(&self, member: &Member) -> Result<Outcome> {
        let tx = self.tx;
        let here = |sql: &str, key: &[u8]| tx.scalar::<bool>(sql, [key]);
        let listed = "SELECT EXISTS(SELECT 1 FROM inputs.container WHERE hash = ?1)";
        if !here(listed, &member.container.0)?
            || member
                .nested
                .is_some_and(|nested| !here(listed, &nested.0).unwrap_or(false))
        {
            return Ok(Outcome::Conflicting);
        }
        let input_here = match &member.input {
            Some(input) => tx.scalar::<bool>(
                "SELECT EXISTS(SELECT 1 FROM inputs.input WHERE id = ?1)",
                [input],
            )?,
            None => true,
        };
        if !input_here {
            return Ok(Outcome::Conflicting);
        }
        if let Some(held) = member_at(tx, member.container, member.position)? {
            // A member refused at first and stored later gained its input.
            let gains = held.input.is_none() && member.input.is_some();
            let bare = |member: &Member| Member {
                input: None,
                ..member.clone()
            };
            return Ok(if held == *member {
                Outcome::Repeated
            } else if bare(&held) != bare(member) {
                Outcome::Conflicting
            } else if gains {
                tx.execute(
                    "UPDATE inputs.container_member SET input = ?3
                     WHERE container = ?1 AND position = ?2",
                    params![
                        &member.container.0[..],
                        number_in_range(member.position)?,
                        member.input
                    ],
                )?;
                Outcome::Accepted
            } else if member.input.is_none() {
                Outcome::Repeated
            } else {
                Outcome::Conflicting
            });
        }
        tx.prepare_cached(
            "INSERT INTO inputs.container_member(container, position, path_bytes, kind, length,
                 stored_length, checksum, modified_at, input, nested, commit_number)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
        )?
        .execute(params![
            &member.container.0[..],
            number_in_range(member.position)?,
            bytes_of(&member.path_b64, "member")?,
            member.holds,
            member.length.map(number_in_range).transpose()?,
            member.stored_length.map(number_in_range).transpose()?,
            member.checksum,
            member.modified_at,
            member.input,
            member.nested.map(|nested| nested.0.to_vec()),
            self.commit_number,
        ])?;
        Ok(Outcome::Accepted)
    }
}

pub(super) fn container_at(conn: &Connection, hash: BlobHash) -> Result<Option<Container>> {
    let row = conn
        .prepare_cached(
            "SELECT format, length, member_count FROM inputs.container WHERE hash = ?1",
        )?
        .query_row([&hash.0[..]], |row| <(String, i64, i64)>::try_from(row))
        .optional()?;
    row.map(|(format, length, members)| {
        Ok(Container {
            hash,
            format,
            length: length_of(length)?,
            members: length_of(members)?,
        })
    })
    .transpose()
}

pub(super) fn member_at(
    conn: &Connection,
    container: BlobHash,
    position: u64,
) -> Result<Option<Member>> {
    let row = conn
        .prepare_cached(
            "SELECT path_bytes, kind, length, stored_length, checksum, modified_at, input, nested
             FROM inputs.container_member WHERE container = ?1 AND position = ?2",
        )?
        .query_row(
            params![&container.0[..], number_in_range(position)?],
            |row| {
                <(
                    Vec<u8>,
                    String,
                    Option<i64>,
                    Option<i64>,
                    Option<String>,
                    Option<i64>,
                    Option<String>,
                    Option<[u8; 32]>,
                )>::try_from(row)
            },
        )
        .optional()?;
    row.map(
        |(path, holds, length, stored_length, checksum, modified_at, input, nested)| {
            Ok(Member {
                container,
                position,
                path_b64: base64::engine::general_purpose::STANDARD.encode(path),
                holds,
                length: length.map(length_of).transpose()?,
                stored_length: stored_length.map(length_of).transpose()?,
                checksum,
                modified_at,
                input,
                nested: nested.map(BlobHash),
            })
        },
    )
    .transpose()
}
