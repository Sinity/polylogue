//! The durable part of verification. A restore has no derived index and
//! must never start a writer just to find out whether it can be opened.
use super::*;
use crate::pack::Record;
use crate::paths::HomePaths;
use crate::source::ArchiveSchema;
use polylogue_model::BlobHash;
use rusqlite::Connection;
use std::collections::BTreeMap;

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Recovery {
    pub complete: bool,
    pub archive_id: String,
    pub commit_numbers: BTreeMap<String, u64>,
    /// Committed ends, excluding unsynced or uncommitted tails.
    pub segments: BTreeMap<String, u64>,
    /// Last held sequence of each recorder, including entries kept verbatim.
    pub recorders: BTreeMap<String, i64>,
    pub packs: u64,
    pub bodies: u64,
    pub originals: u64,
    pub queries: u64,
    pub runs: u64,
    pub requests: u64,
    pub annotations: u64,
    pub deliveries: u64,
    pub purchases: u64,
    pub vectors: u64,
    pub query_vectors: u64,
}

impl Verification {
    pub(super) fn finish(&mut self, required: &BTreeMap<String, u64>) {
        if let Some(r) = &self.recovery {
            for (name, count) in [
                ("body", r.bodies),
                ("external", r.originals),
                ("query", r.queries),
                ("run", r.runs),
                ("request", r.requests),
                ("annotation", r.annotations),
                ("provider_call", r.purchases),
                ("vector", r.vectors),
                ("query_vector", r.query_vectors),
            ] {
                if let Some(&minimum) = required.get(name)
                    && count < minimum
                {
                    self.problem(
                        ProblemKind::Incomplete,
                        name,
                        format!("a pack contains {minimum} records, only {count} remain"),
                    );
                }
            }
        }
        if let Some(recovery) = &mut self.recovery {
            recovery.complete = self.problems.is_empty()
                && self.blobs.checked == self.counts.blobs
                && self.blobs.bytes == self.counts.blob_bytes;
        }
    }
}

/// Check an existing, stopped archive without opening an index, migrating,
/// collecting tails or looking for sources. The caller supplies its home.
pub fn restored(root: &Path, against: Option<&Path>) -> Result<Verification> {
    let paths = HomePaths::of(root);
    let mut found = Verification {
        recovery: Some(Recovery::default()),
        ..Verification::default()
    };
    let conn = Connection::open_in_memory()?;
    if !paths.archive_json().is_file() {
        found.problem(
            ProblemKind::Incomplete,
            "archive.json",
            "missing archive identity",
        );
    }
    for schema in ArchiveSchema::ALL {
        let path = schema.path(&paths);
        if !path.is_file() {
            found.problem(
                ProblemKind::Incomplete,
                schema.name(),
                "missing archive file",
            );
        } else if let Err(error) = crate::source::attach_readonly(&conn, &path, schema) {
            found.problem(ProblemKind::Database, schema.name(), error.to_string());
        }
    }
    if !found.problems.is_empty() {
        return Ok(found);
    }
    conn.execute_batch("BEGIN")?;
    let started = Instant::now();
    for file in crate::schema::ARCHIVE_FILES {
        let name = file.schema.name();
        quick_check(
            &conn,
            name,
            name.into(),
            file.schema.path(&paths).display().to_string(),
            &mut found,
        )?;
        if found.databases.last().is_some_and(|db| db.result != ["ok"]) {
            continue;
        }
        schema_check(&conn, file, &mut found)?;
        if conn.scalar::<u32>(&format!("PRAGMA {name}.user_version"), [])? < file.version() {
            found.problem(
                ProblemKind::Schema,
                name,
                "open a working copy with this release to finish upgrading it",
            );
        }
    }
    found.timings.databases_ms = elapsed_ms(started);
    if !found.problems.is_empty() {
        return Ok(found);
    }
    let started = Instant::now();
    let (last, required) = rows(&conn, &paths, &mut found)?;
    vectors(&conn, &mut found)?;
    if let Some(before) = against {
        compare(&paths, &HomePaths::of(before), &mut found)?;
    }
    found.timings.rows_ms = elapsed_ms(started);
    let started = Instant::now();
    blob_bytes(
        &paths.archive_dir(),
        last,
        &mut found,
        &mut |_| Ok(()),
        |first, last| conn.all(&BlobRow::BATCH, params![first, last, BLOB_BATCH]),
    )?;
    found.timings.blobs_ms = elapsed_ms(started);
    found.finish(&required);
    Ok(found)
}

fn file_cut(
    conn: &Connection,
    file: ArchiveSchema,
    recovery: &mut Recovery,
    found: &mut Verification,
) -> Result<()> {
    let name = file.name();
    let id: Option<String> = conn.scalar_optional(
        &format!("SELECT value FROM {name}.meta WHERE key='archive_id'"),
        [],
    )?;
    if id.as_ref() != Some(&recovery.archive_id) {
        found.problem(
            ProblemKind::InvalidRecord,
            name,
            "missing or different archive identity",
        );
    }
    let number = crate::source::commit_number(conn, file)?;
    if !conn.exists(
        &format!("SELECT EXISTS(SELECT 1 FROM {name}.meta WHERE key='commit_number')"),
        [],
    )? {
        found.problem(ProblemKind::Incomplete, name, "missing commit number");
    }
    if matches!(file, ArchiveSchema::Inputs | ArchiveSchema::Authored)
        && !conn.exists(
            &format!("SELECT EXISTS(SELECT 1 FROM {name}.commit_identity WHERE commit_number=?1)"),
            [number],
        )?
    {
        found.problem(ProblemKind::Incomplete, name, "missing commit identity");
    }
    recovery.commit_numbers.insert(name.into(), number);
    let mut check = conn.prepare(&format!("PRAGMA {name}.foreign_key_check"))?;
    let mut missing = check.query([])?;
    while let Some(row) = missing.next()? {
        let table: String = row.get(0)?;
        let parent: String = row.get(2)?;
        // The range check names the exact input, chain and offset.
        if name == "inputs" && table == "extent" && parent == "blob" {
            continue;
        }
        found.problem(
            ProblemKind::Incomplete,
            format!("{name}.{table}"),
            format!("missing {parent} row"),
        );
    }
    Ok(())
}

pub(super) fn records(
    conn: &Connection,
    paths: &HomePaths,
    found: &mut Verification,
) -> Result<BTreeMap<String, u64>> {
    let metadata = match crate::archive::metadata::read(paths) {
        Ok(Some(metadata)) => metadata,
        other => {
            let reason = other.err().map_or_else(
                || "missing archive identity".to_owned(),
                |error| error.to_string(),
            );
            found.problem(ProblemKind::InvalidRecord, "archive.json", reason);
            found.recovery = Some(Recovery::default());
            return Ok(BTreeMap::new());
        }
    };
    if metadata.files.len() != ArchiveSchema::ALL.len()
        || metadata.mode != crate::archive::metadata::Mode::Standalone
    {
        found.problem(
            ProblemKind::Incomplete,
            "archive.json",
            "not a complete standalone archive",
        );
    }
    let mut recovery = Recovery {
        archive_id: metadata.archive_id.0,
        requests: conn.scalar("SELECT count(*) FROM authored.request", [])?,
        annotations: conn.scalar("SELECT count(*) FROM authored.annotation", [])?,
        deliveries: conn.scalar("SELECT count(*) FROM authored.delivery", [])?,
        ..Recovery::default()
    };
    for file in [
        ArchiveSchema::Authored,
        ArchiveSchema::Queries,
        ArchiveSchema::Inputs,
    ] {
        file_cut(conn, file, &mut recovery, found)?;
    }
    recorder_cut(conn, &mut recovery, found)?;
    let mut segments = conn.prepare("SELECT name, committed_length FROM inputs.segment_file")?;
    let mut rows = segments.query([])?;
    while let Some(row) = rows.next()? {
        let name: String = row.get(0)?;
        let end: u64 = row.get(1)?;
        if !name
            .strip_prefix("segments/")
            .is_some_and(|file| !file.contains('/'))
            || !paths
                .archive_dir()
                .join(&name)
                .symlink_metadata()
                .is_ok_and(|m| m.is_file() && m.len() >= end)
        {
            found.problem(
                ProblemKind::Incomplete,
                &name,
                format!("missing committed bytes through {end}"),
            );
        }
        recovery.segments.insert(name, end);
    }
    if let Err(error) = crate::pack::visit_queries(conn, |record| {
        if let Err(error) = record.check("queries") {
            found.problem(
                ProblemKind::InvalidRecord,
                record.identity(),
                error.to_string(),
            );
        }
        match record {
            Record::Query(_) => recovery.queries += 1,
            Record::Run(_) => recovery.runs += 1,
            _ => unreachable!("only queries and runs"),
        }
        Ok(())
    }) {
        found.problem(ProblemKind::InvalidRecord, "queries", error.to_string());
    }
    authored(conn, found);
    if let Err(error) = checkpoints(conn, found) {
        found.problem(
            ProblemKind::InvalidRecord,
            "authored.notice_state",
            error.to_string(),
        );
    }
    let required = packs(conn, paths, &mut recovery, found)?;
    found.recovery = Some(recovery);
    Ok(required)
}

fn recorder_cut(
    conn: &Connection,
    recovery: &mut Recovery,
    found: &mut Verification,
) -> Result<()> {
    // An entry can be both a revision and an observation, or be kept
    // verbatim without either (a second recorder saw the same bytes).
    let mut entries = conn.prepare(
        "WITH held(id, sequence) AS (
           SELECT n.id, r.sequence FROM inputs.revision r JOIN inputs.recorder n ON n.pk=r.recorder
           UNION SELECT n.id, o.sequence FROM inputs.observation o JOIN inputs.recorder n ON n.pk=o.recorder
           UNION SELECT record->>'recorder', record->>'sequence'
             FROM inputs.pack_record WHERE kind='entry' AND conflict=0 AND json_valid(record)
         )
         SELECT id, min(sequence), max(sequence), count(*) FROM held GROUP BY id")?;
    let mut rows = entries.query([])?;
    while let Some(row) = rows.next()? {
        let id: String = row.get(0)?;
        let last: i64 = row.get(2)?;
        if row.get::<_, i64>(1)? != 1 || row.get::<_, i64>(3)? != last {
            found.problem(ProblemKind::Incomplete, &id, "recorder sequence has a hole");
        }
        recovery.recorders.insert(id, last);
    }
    let mut recorders = conn.prepare("SELECT id, sequence FROM inputs.recorder")?;
    let mut rows = recorders.query([])?;
    while let Some(row) = rows.next()? {
        let id: String = row.get(0)?;
        if *recovery.recorders.entry(id.clone()).or_default() < row.get::<_, i64>(1)? {
            found.problem(ProblemKind::Incomplete, id, "missing recorder tail");
        }
    }
    // A longer, independently recording copy can supply a contiguous
    // tail without advancing our *native* next sequence. Count only those
    // logical numbers that are actually present under a qualified name.
    let mut additional = recovery
        .recorders
        .iter()
        .filter_map(|(id, &last)| {
            crate::pack::EntryId(id.clone(), last)
                .original()
                .map(|(of, _)| of)
        })
        .collect::<Vec<_>>();
    additional.sort_unstable();
    for crate::pack::EntryId(origin, sequence) in additional {
        let last = recovery.recorders.entry(origin.clone()).or_default();
        if sequence > last.saturating_add(1) {
            found.problem(
                ProblemKind::Incomplete,
                &origin,
                "missing entry before a qualified acquisition",
            );
        }
        *last = (*last).max(sequence);
    }
    Ok(())
}

/// The request retains the reply from which the reader's rows were
/// stored. Check both row sets in ordinal order, one stored row at a time.
fn saved_rows_match(
    conn: &Connection,
    saved: &polylogue_model::authored::SavedResult,
) -> Result<bool> {
    let parts = crate::selection::decode_saved_result_body(&saved.id, &saved.rows_json)?;
    if !conn.exists(
        "SELECT EXISTS(SELECT 1 FROM authored.saved_result WHERE id=?1 AND name IS ?2 AND query=?3 AND ran_at=?4 AND read_position=?5 AND row_count=?6)",
        params![saved.id, saved.name, saved.query, saved.ran_at.unix_ms(), saved.read_position, parts.rows.len()],
    )? {
        return Ok(false);
    }
    let mut statement = conn.prepare_cached(
        "SELECT part,ordinal,identity_json,values_json FROM authored.saved_result_row WHERE result=?1 ORDER BY part,ordinal",
    )?;
    let mut rows = statement.query([&saved.id])?;
    for (part, expected, identities) in [
        ("matches", parts.matches, None),
        ("rows", parts.rows, parts.identities),
    ] {
        for (ordinal, value) in expected.iter().enumerate() {
            let Some(row) = rows.next()? else {
                return Ok(false);
            };
            if row.get::<_, String>(0)? != part
                || row.get::<_, usize>(1)? != ordinal
                || row.get::<_, Option<String>>(2)?.as_deref()
                    != identities.as_ref().map(|all| all[ordinal].get())
                || row.get::<_, String>(3)? != value.get()
            {
                return Ok(false);
            }
        }
    }
    Ok(rows.next()?.is_none())
}

/// Only a local notice commit installs an active checkpoint. Imported
/// requests preserve the evaluator's history without arming it here.
fn checkpoints(conn: &Connection, found: &mut Verification) -> Result<()> {
    let mut statement =
        conn.prepare("SELECT evaluator, body, commit_number FROM authored.notice_state")?;
    let mut rows = statement.query([])?;
    while let Some(row) = rows.next()? {
        let owner: String = row.get(0)?;
        let state: polylogue_model::notice::Checkpoint =
            crate::encoding::unpack_json(&row.get::<_, Vec<u8>>(1)?)?;
        let ids: Vec<String> = conn.values(
            "SELECT id FROM authored.request WHERE commit_number=?1",
            [row.get::<_, i64>(2)?],
        )?;
        let mut known = false;
        for id in ids {
            if crate::authored_records::stored_request(conn, &id)?
                .is_some_and(|request| request.effect.notice_checkpoints.contains(&state))
            {
                known = true;
                break;
            }
        }
        if state.owner != owner || !known {
            found.problem(
                ProblemKind::InvalidRecord,
                "authored.notice_state",
                "checkpoint differs from its authored commit",
            );
        }
    }
    Ok(())
}

fn authored(conn: &Connection, found: &mut Verification) {
    if let Err(error) = crate::authored_records::visit(conn, &mut |prepared| {
        crate::authored_records::validate(prepared)?;
        if let Some(receipts) = &prepared.effect.line_receipts {
            for &ordinal in receipts.steps.keys() {
                let step = polylogue_model::authored::LineStep {
                    line: prepared.request.id.clone(),
                    ordinal,
                };
                if let Err(error) = crate::authored_records::lines::step(
                    conn,
                    &step,
                    &prepared.request.machine,
                    &prepared.request.authorship,
                ) {
                    found.problem(
                        ProblemKind::InvalidRecord,
                        step.request_id(),
                        format!("invalid step receipt: {error}"),
                    );
                }
            }
        }
        for fact in &prepared.effect.annotations {
            if crate::annotations::get(conn, &fact.id)?.map(|a| a.fact)
                != Some(crate::annotations::canonical_fact(fact)?)
            {
                found.problem(
                    ProblemKind::Incomplete,
                    &prepared.request.id,
                    format!("missing or changed annotation {}", fact.id),
                );
            }
        }
        for saved in &prepared.effect.saved_rows {
            if !saved_rows_match(conn, saved)? {
                found.problem(
                    ProblemKind::Incomplete,
                    &prepared.request.id,
                    format!("missing or changed saved result {}", saved.id),
                );
            }
        }
        for change in &prepared.effect.import_jobs {
            let job = &change.job;
            // A pack keeps the job's history but intentionally changes
            // execution eligibility. Later events can extend that history.
            if !crate::import_jobs::header(conn, &job.id)?.is_some_and(|stored| {
                stored.provider == job.provider
                    && stored.since == job.since
                    && stored.created_at == job.created_at
            }) {
                found.problem(
                    ProblemKind::Incomplete,
                    &prepared.request.id,
                    format!("missing or changed import job {}", job.id),
                );
            }
            for event in job.events.iter().chain(&change.added_events) {
                if crate::import_jobs::event(conn, &job.id, &event.request)?.as_ref() != Some(event)
                {
                    found.problem(
                        ProblemKind::Incomplete,
                        &prepared.request.id,
                        format!("missing or changed import event {}", event.request),
                    );
                }
            }
        }
        for event in &prepared.effect.notice_events {
            let body: Option<Vec<u8>> = conn.scalar_optional(
                "SELECT body FROM authored.notice_event WHERE request=?1 AND request_position=?2 AND delivery=?3 AND at=?4",
                params![event.request, event.request_position, event.event.delivery_id(), event.at.unix_ms()],
            )?;
            let stored = body
                .as_deref()
                .map(crate::encoding::unpack_json::<polylogue_model::notice::EventRecord>)
                .transpose()?;
            if stored.as_ref() != Some(event) {
                found.problem(
                    ProblemKind::Incomplete,
                    &prepared.request.id,
                    format!("missing or changed notice receipt {}", event.request),
                );
            }
        }
        for change in &prepared.effect.deliveries {
            let delivery = &change.delivery;
            let stored = crate::authored_records::delivery_events(conn, &delivery.id)?;
            if !crate::authored_records::delivery_stored(conn, delivery)?
                || !delivery
                    .events
                    .iter()
                    .chain(&change.added_events)
                    .all(|event| stored.contains(event))
            {
                found.problem(
                    ProblemKind::Incomplete,
                    &prepared.request.id,
                    format!("missing delivery or outcome {}", delivery.id),
                );
            }
        }
        Ok(())
    }) {
        found.problem(
            ProblemKind::InvalidRecord,
            "authored.request",
            error.to_string(),
        );
    }
}

fn packs(
    conn: &Connection,
    paths: &HomePaths,
    recovery: &mut Recovery,
    found: &mut Verification,
) -> Result<BTreeMap<String, u64>> {
    let blobs = Arc::new(paths.blobs());
    // A pack cannot repeat an identity within a kind. Different packs
    // may overlap, so their counts are lower bounds and must not be added.
    let mut required = BTreeMap::<String, u64>::new();
    let mut packs = conn.prepare("SELECT id, complete FROM inputs.pack ORDER BY id")?;
    let mut rows = packs.query([])?;
    while let Some(row) = rows.next()? {
        let id = BlobHash(row.get(0)?);
        recovery.packs += 1;
        if row.get::<_, i64>(1)? != 1 {
            found.problem(
                ProblemKind::Incomplete,
                id.to_string(),
                "pack import did not finish",
            );
        }
        match crate::pack::manifest(conn, &blobs, id) {
            Ok(manifest) => {
                for (kind, count) in manifest.counts {
                    let minimum = required.entry(kind).or_default();
                    *minimum = count.max(*minimum);
                }
                for (recorder, &(_, last)) in manifest
                    .cut
                    .get(&crate::pack::GroupKind::Inputs)
                    .into_iter()
                    .flatten()
                {
                    if recovery
                        .recorders
                        .get(recorder)
                        .copied()
                        .unwrap_or_default()
                        < last
                        && !crate::pack::held_as_original(conn, recorder, last)?
                    {
                        found.problem(
                            ProblemKind::Incomplete,
                            id.to_string(),
                            format!("requires entries of {recorder} through {last}"),
                        );
                    }
                }
                for parent in manifest.requires {
                    if !conn.exists(
                        "SELECT EXISTS(SELECT 1 FROM inputs.pack WHERE id=?1 AND complete=1)",
                        [&parent.0[..]],
                    )? {
                        found.problem(
                            ProblemKind::Incomplete,
                            id.to_string(),
                            format!("requires pack {parent}"),
                        );
                    }
                }
                for omission in manifest.omissions {
                    found.problem(
                        ProblemKind::Incomplete,
                        id.to_string(),
                        omission.to_string(),
                    );
                }
            }
            Err(error) => found.problem(
                ProblemKind::InvalidRecord,
                id.to_string(),
                error.to_string(),
            ),
        }
    }
    kept_records(conn, paths, &blobs, recovery, found)?;
    Ok(required)
}

fn kept_records(
    conn: &Connection,
    paths: &HomePaths,
    blobs: &Arc<crate::blobs::Blobs>,
    recovery: &mut Recovery,
    found: &mut Verification,
) -> Result<()> {
    let mut kept =
        conn.prepare("SELECT identity, hash, record, conflict, kind FROM inputs.pack_record")?;
    let mut rows = kept.query([])?;
    while let Some(row) = rows.next()? {
        let id: String = row.get(0)?;
        let line: String = row.get(2)?;
        if BlobHash::of(line.as_bytes()) != BlobHash(row.get(1)?) {
            found.problem(ProblemKind::InvalidRecord, id, "damaged pack record");
            continue;
        }
        let Ok(record) = serde_json::from_str::<Record>(&line) else {
            found.problem(ProblemKind::InvalidRecord, id, "cannot decode pack record");
            continue;
        };
        if record.identity() != id || record.kind() != row.get::<_, String>(4)? {
            found.problem(
                ProblemKind::InvalidRecord,
                id,
                "pack record has another identity",
            );
            continue;
        }
        if row.get::<_, bool>(3)? {
            if !crate::pack::resolved(conn, &record)? {
                found.problem(
                    ProblemKind::InvalidRecord,
                    &id,
                    "conflicting pack record unavailable to readers",
                );
            }
        } else if let Record::Entry(entry) = &record {
            match crate::pack::readable(conn, blobs, entry) {
                Ok(true) => {}
                Ok(false) => found.problem(
                    ProblemKind::Incomplete,
                    &id,
                    format!("input {} is retained only as a pack record", entry.input.id),
                ),
                Err(error) => {
                    found.problem(ProblemKind::RevisionUnreadable, &id, error.to_string())
                }
            }
        }
        if matches!(record, Record::Body(_)) {
            recovery.bodies += 1;
        }
        if let Record::External(original) = &record {
            recovery.originals += 1;
            match original_present(conn, paths, blobs, original) {
                Ok(true) => {}
                Ok(false) => found.problem(
                    ProblemKind::Incomplete,
                    id,
                    format!("missing original: {}", original.reason),
                ),
                Err(error) => found.problem(ProblemKind::RevisionUnreadable, id, error.to_string()),
            }
            continue;
        }
        let (ranges, whole) = record.blobs();
        for (hash, end) in ranges
            .iter()
            .map(|r| (r.0, r.1.checked_add(r.2)))
            .chain(whole.map(|hash| (hash, Some(0))))
        {
            if !conn.exists(
                "SELECT EXISTS(SELECT 1 FROM inputs.blob WHERE hash=?1 AND length>=?2)",
                params![&hash.0[..], end],
            )? {
                found.problem(
                    ProblemKind::BodyMissing,
                    &id,
                    format!("missing bytes of {hash}"),
                );
            }
        }
    }
    Ok(())
}

/// A file can be split into many stored extents. A path or length match
/// alone cannot identify the original revision.
fn original_present(
    conn: &Connection,
    paths: &HomePaths,
    blobs: &Arc<crate::blobs::Blobs>,
    original: &crate::pack::External,
) -> Result<bool> {
    let Some(hash) = original.hash else {
        return Ok(false);
    };
    let mut revisions = conn.prepare_cached(
        "SELECT DISTINCT r.chain FROM inputs.revision r JOIN inputs.input i ON i.id=r.input
         WHERE r.input=?1 AND i.origin=?2 AND r.length=?3",
    )?;
    let mut rows = revisions.query(params![original.input, original.origin, original.length])?;
    while let Some(row) = rows.next()? {
        let stored = crate::blobs::StoredChain::load_on(
            conn,
            &paths.inputs_db(),
            &original.input,
            row.get(0)?,
            0..original.length,
        )?;
        let (actual, size) = BlobHash::of_reader(stored.reader(Arc::clone(blobs)))?;
        if size == original.length && actual == hash {
            return Ok(true);
        }
    }
    Ok(false)
}

pub(super) fn vectors(conn: &Connection, found: &mut Verification) -> Result<()> {
    let mut recovery = found.recovery.take().expect("archive rows checked first");
    file_cut(conn, ArchiveSchema::Vectors, &mut recovery, found)?;
    let mut last = None;
    if let Err(error) = crate::pack::vectors::visit(conn, |record, _| {
        if let Err(error) = record.check("vectors") {
            found.problem(
                ProblemKind::InvalidRecord,
                record.identity(),
                error.to_string(),
            );
        }
        match record {
            // The reader visits calls by recorder and sequence.
            Record::ProviderCall(call) => {
                let previous = last
                    .as_ref()
                    .filter(|(id, _)| id == &call.recorder)
                    .map_or(0, |(_, n)| *n);
                if previous != call.sequence.saturating_sub(1) {
                    found.problem(
                        ProblemKind::Incomplete,
                        &call.recorder,
                        format!("missing purchases before {}", call.sequence),
                    );
                }
                last = Some((call.recorder, call.sequence));
                recovery.purchases += 1;
            }
            Record::Vector(_) => recovery.vectors += 1,
            Record::QueryVector(_) => recovery.query_vectors += 1,
            _ => {}
        }
        Ok(())
    }) {
        found.problem(ProblemKind::InvalidRecord, "vectors", error.to_string());
    }
    found.recovery = Some(recovery);
    Ok(())
}

/// Check containment, not equal row counts: a new write is welcome, but
/// cannot stand in for the row it displaced. Probe the current primary key
/// for each earlier row instead of sorting two full copies of the archive.
fn compare(paths: &HomePaths, before: &HomePaths, found: &mut Verification) -> Result<()> {
    for file in crate::schema::ARCHIVE_FILES {
        let schema = file.schema.name();
        let old = Connection::open_in_memory()?;
        crate::source::attach(&old, before, &[file.schema])?;
        if let Some(reason) = crate::schema::archive_file::check(&old, file)? {
            found.problem(ProblemKind::Schema, schema, reason);
            continue;
        }
        if old.scalar::<u32>(&format!("PRAGMA {schema}.user_version"), [])? != file.version() {
            found.problem(
                ProblemKind::Schema,
                schema,
                "the comparison needs the same archive layout",
            );
            continue;
        }
        crate::source::attach_as(&old, &file.schema.path(paths), "current")?;
        let mut tables = old.prepare(&format!(
            "SELECT name FROM {schema}.sqlite_schema WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ))?;
        let mut names = tables.query([])?;
        while let Some(row) = names.next()? {
            let table: String = row.get(0)?;
            let mut columns = old.prepare(&format!("PRAGMA {schema}.table_info(\"{table}\")"))?;
            let mut rows = columns.query([])?;
            let mut same = Vec::new();
            while let Some(row) = rows.next()? {
                let col: String = row.get(1)?;
                let equal = format!("n.\"{col}\" IS o.\"{col}\"");
                same.push(match (table.as_str(), col.as_str()) {
                    ("notice_state", "body") => format!("({equal} OR n.commit_number > o.commit_number)"),
                    ("notice_state", "commit_number") => "n.commit_number >= o.commit_number".into(),
                    ("pack_record","conflict") => format!("({equal} OR (o.kind='entry' AND o.conflict=1 AND n.conflict=0))"),
                    // Either half can arrive first. Never relax the shared
                    // identity, binding or hash, or an already present half.
                    ("query_run", "outcome" | "count" | "exact" | "finished_at" | "outcome_record") =>
                        format!("(o.outcome_record IS NULL OR {equal})"),
                    ("query_run", "query" | "query_reference" | "started_at" | "read_position" |
                        "author" | "via" | "begin_record" | "commit_number") =>
                        format!("(o.begin_record IS NULL OR {equal})"),
                    ("container_member", "input") => format!("(o.input IS NULL OR {equal})"),
                    ("revision", "agreed") => format!("({equal} OR (o.agreed IS NULL AND n.agreed=1))"),
                    ("recorder", "sequence") | ("key_revision", "revision") | ("segment_file", "committed_length") => format!("n.{col} >= o.{col}"),
                    ("meta", "value") => format!("({equal} OR (o.key IN ('commit_number','capture_commit') AND CAST(n.value AS INTEGER)>=CAST(o.value AS INTEGER))
                        OR CASE WHEN o.key='filled' AND json_valid(n.value) THEN
                        n.value ->> 'space' = o.value ->> 'space' AND json_type(n.value,'$.text')='integer'
                        AND (n.value ->> 'text')>=0 AND json_type(n.value,'$.index_instance')='text'
                        AND length(n.value ->> 'index_instance')>0 AND ((n.value ->> 'index_instance')<>(o.value ->> 'index_instance')
                        OR (n.value ->> 'text')>=(o.value ->> 'text')) ELSE 0 END)"),
                    _ => equal,
                });
            }
            let missing: u64 = old.scalar(
                &format!(
                    "SELECT count(*) FROM {schema}.\"{table}\" o WHERE NOT EXISTS
                  (SELECT 1 FROM current.\"{table}\" n WHERE {})",
                    same.join(" AND ")
                ),
                [],
            )?;
            if missing != 0 {
                found.problem(
                    ProblemKind::Lost,
                    format!("{schema}.{table}"),
                    format!("{missing} missing or changed rows"),
                );
            }
        }
    }
    Ok(())
}
