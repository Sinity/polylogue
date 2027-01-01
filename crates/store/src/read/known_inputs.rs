//! File positions restored by capture, in one archive read.

use super::*;
use crate::row::Row;

struct Source {
    origin: String,
    revision: Option<SourceRevision>,
}

struct SourceRevision {
    chain: i64,
    length: i64,
    mtime_ns: Option<i64>,
    ctime_ns: Option<i64>,
    commit_number: i64,
    number: i64,
    end_only: bool,
    observation: Option<i64>,
}

impl SourceRevision {
    fn read(row: &rusqlite::Row<'_>) -> rusqlite::Result<Self> {
        Ok(Self {
            chain: row.get(0)?,
            length: row.get(1)?,
            mtime_ns: row.get(2)?,
            ctime_ns: row.get(3)?,
            commit_number: row.get(4)?,
            number: row.get(5)?,
            end_only: row.get(6)?,
            observation: None,
        })
    }
}

/// At startup read each table in storage order. Joining by path would
/// fetch the input and latest revision at random for every location.
/// A point read only needs the inputs ever observed at that path.
fn sources(
    conn: &Connection,
    machine: &str,
    path: Option<&[u8]>,
    include_imported: bool,
) -> Result<HashMap<String, Source>> {
    let selection = |key: &str| match path {
        Some(_) => format!(
            "WHERE {key} IN (SELECT input FROM inputs.observation
                             WHERE machine = ?1 AND path_bytes = ?2)"
        ),
        None => String::new(),
    };
    let args = params![machine, path];
    let args = if path.is_some() { args } else { &[] };
    let mut origins = conn.prepare_cached(&format!(
        "SELECT id, origin FROM inputs.input {}",
        selection("id")
    ))?;
    let mut inputs = origins
        .query_map(args, |row| {
            Ok((
                row.get::<_, String>(0)?,
                Source {
                    origin: row.get(1)?,
                    revision: None,
                },
            ))
        })?
        .collect::<rusqlite::Result<HashMap<_, _>>>()?;

    // With imports accounted for, seek only the last revision of each
    // selected input, including in the early look at active files.
    let latest = include_imported
        || crate::stored_chains::visit_imports(conn, path.map(|p| (machine, p)), |id| {
            inputs.remove(&id);
        })?;
    if latest {
        // Seek once in primary-key order. The map already excludes imports,
        // and a descending seek yields the complete row at its first step.
        let mut selected: Vec<_> = inputs.iter_mut().collect();
        selected.sort_unstable_by_key(|(id, _)| *id);
        let mut revision = conn.prepare_cached(
            "SELECT chain, length, file_mtime_ns, file_ctime_ns, commit_number, number,
                    coalesce(compared_length < length AND agreed IS NULL, 0)
             FROM inputs.revision WHERE input=?1 ORDER BY number DESC LIMIT 1",
        )?;
        for (id, source) in selected {
            source.revision = revision.query_row([id], SourceRevision::read).optional()?;
        }
    } else {
        // SQLite takes bare columns from the unique max(number) row.
        let mut revisions = conn.prepare_cached(&format!(
            "SELECT chain, length, file_mtime_ns, file_ctime_ns, commit_number, max(number),
                    coalesce(compared_length < length AND agreed IS NULL, 0),
                    input, count(*) FILTER (WHERE kind = 'imported') > 0
             FROM inputs.revision {} GROUP BY input",
            selection("input")
        ))?;
        let mut rows = revisions.query(args)?;
        while let Some(row) = rows.next()? {
            let id: String = row.get(7)?;
            if row.get::<_, bool>(8)? {
                inputs.remove(&id);
            } else if let Some(source) = inputs.get_mut(&id) {
                source.revision = Some(SourceRevision::read(row)?);
            }
        }
    }
    Ok(inputs)
}

row! {
    struct Observation {
        deleted: bool,
        commit_number: i64,
        number: i64,
        device: Option<i64>,
        inode: Option<i64>,
        size: Option<i64>,
        mtime_ns: Option<i64>,
        ctime_ns: Option<i64>,
    }
}

impl Observation {
    fn facts(&self, revision: Option<&SourceRevision>) -> Option<FileFacts> {
        if self.deleted {
            return None;
        }
        // A plain append at the same location records only the revision.
        let (size, mtime, ctime) = match revision {
            Some(r) if r.number > self.number => (Some(r.length), r.mtime_ns, r.ctime_ns),
            _ => (self.size, self.mtime_ns, self.ctime_ns),
        };
        Some(FileFacts {
            device: self.device? as u64,
            inode: self.inode? as u64,
            size: size? as u64,
            mtime_ns: i128::from(mtime?),
            ctime_ns: i128::from(ctime?),
        })
    }
}

impl Reader<'_> {
    /// Source file facts come from provider observations.
    #[cfg(any(test, feature = "fixture"))]
    pub fn known_inputs(&self, machine: &str) -> Result<Vec<KnownInput>> {
        self.known_inputs_at(machine, None, true)
    }

    /// Committed state of one source path after a rejected write.
    #[cfg(any(test, feature = "fixture"))]
    pub fn known_input_at(&self, machine: &str, path: &[u8]) -> Result<Option<KnownInput>> {
        Ok(self.known_inputs_at(machine, Some(path), true)?.pop())
    }

    /// Source observations and stored byte positions used by discovery, excluding manual imports.
    pub fn known_watched_inputs(&self, machine: &str) -> Result<Vec<KnownInput>> {
        crate::fault::check("read.watched_inputs", machine)?;
        if crate::stored_chains::imports_only(self.conn()?)? {
            return Ok(Vec::new());
        }
        self.known_inputs_at(machine, None, false)
    }

    pub fn known_watched_input_at(&self, machine: &str, path: &[u8]) -> Result<Option<KnownInput>> {
        Ok(self.known_inputs_at(machine, Some(path), false)?.pop())
    }

    /// The paths on `machine` of the `inputs` files that got bytes last,
    /// among the last few thousand revisions.
    pub fn recent_watched_paths(&self, machine: &str, inputs: usize) -> Result<Vec<Vec<u8>>> {
        let conn = self.conn()?;
        if crate::stored_chains::imports_only(conn)? {
            return Ok(Vec::new());
        }
        Ok(conn
            .prepare_cached(
                "WITH last AS MATERIALIZED (
                    SELECT input, commit_number FROM inputs.revision
                    WHERE kind <> 'imported' ORDER BY commit_number DESC LIMIT 4096
                 ), recent AS MATERIALIZED (
                    SELECT input FROM last GROUP BY input
                    ORDER BY max(commit_number) DESC LIMIT ?2)
                 SELECT DISTINCT o.path_bytes
                 FROM recent CROSS JOIN inputs.observation o ON o.input = recent.input
                 WHERE o.machine = ?1 AND o.path_bytes IS NOT NULL",
            )?
            .query_map(params![machine, inputs as i64], |row| row.get(0))?
            .collect::<rusqlite::Result<_>>()?)
    }

    fn known_inputs_at(
        &self,
        machine: &str,
        path: Option<&[u8]>,
        include_imported: bool,
    ) -> Result<Vec<KnownInput>> {
        let conn = self.conn()?;
        let mut inputs = sources(conn, machine, path, include_imported)?;
        if inputs.is_empty() {
            return Ok(Vec::new());
        }

        // The path index covers both columns, including the observation ID
        // from the primary key. Within a path, archive commit order need
        // not match entry order: a pack can bring an earlier entry later.
        let args = params![machine, path];
        let (location, args) = match path {
            // Other paths of these same inputs can own the latest revision.
            Some(_) => (
                "+machine = ?1 AND input IN (SELECT input FROM inputs.observation
                         WHERE machine = ?1 AND path_bytes = ?2)",
                args,
            ),
            None => ("machine = ?1 ORDER BY path_bytes", &args[..1]),
        };
        let mut observations = conn.prepare_cached(&format!(
            "SELECT path_bytes, id FROM inputs.observation WHERE {location}"
        ))?;
        let mut rows = observations.query(args)?;
        let mut latest = Vec::<String>::new();
        let mut previous = Vec::new();
        while let Some(row) = rows.next()? {
            let id = row.get_ref(1)?.as_str().map_err(|error| {
                StoreError::stored_data(format!("invalid observation ID: {error}"))
            })?;
            let (number, input) = crate::input_rows::observation_key(id)?;
            let Some(source) = inputs.get_mut(input) else {
                continue;
            };
            // Even a path later taken by a different input may own the
            // latest revision. Retain its observation number separately.
            if let Some(revision) = &mut source.revision
                && number <= revision.number
            {
                revision.observation = revision.observation.max(Some(number));
            }
            let observed = row.get_ref(0)?.as_blob().map_err(|error| {
                StoreError::stored_data(format!("invalid observation path: {error}"))
            })?;
            if path.is_some_and(|requested| requested != observed) {
                continue;
            }
            if observed == previous
                && let Some(best) = latest.last_mut()
            {
                if id > best.as_str() {
                    id.clone_into(best);
                }
            } else {
                observed.clone_into(&mut previous);
                latest.push(id.to_owned());
            }
        }

        // Read file facts only for the surviving paths, in storage order.
        latest.sort_unstable();
        let mut facts = conn.prepare_cached(
            "SELECT kind = 'deleted' AS deleted, commit_number, number,
                    file_device AS device, file_inode AS inode, file_length AS size,
                    file_mtime_ns AS mtime_ns, file_ctime_ns AS ctime_ns, input, path_bytes
             FROM inputs.observation WHERE id=?",
        )?;
        let mut out = Vec::with_capacity(latest.len());
        for id in latest {
            let mut rows = facts.query([id])?;
            let row = rows
                .next()?
                .ok_or_else(|| StoreError::stored_data("missing observation"))?;
            let observation = Observation::from_row(row)?;
            let input_id: String = row.get("input")?;
            let path_bytes: Vec<u8> = row.get("path_bytes")?;
            let source = inputs
                .get(&input_id)
                .ok_or_else(|| StoreError::stored_data("unknown observation input"))?;
            let revision = source.revision.as_ref();
            let owner = revision.filter(|r| r.observation == Some(observation.number));
            out.push(KnownInput {
                path: String::from_utf8_lossy(&path_bytes).into_owned(),
                path_bytes,
                input_id,
                format: source.origin.clone(),
                facts: observation.facts(owner),
                chain: revision.map(|r| r.chain),
                stored: revision.map_or(0, |r| r.length as u64),
                end_only: revision.is_some_and(|r| r.end_only),
                committed_at: revision
                    .map_or(0, |r| r.commit_number)
                    .max(observation.commit_number)
                    .max(0) as u64,
            });
        }
        // Keep the same byte-path order for every read.
        out.sort_unstable_by(|a, b| a.path_bytes.cmp(&b.path_bytes));
        Ok(out)
    }
}
