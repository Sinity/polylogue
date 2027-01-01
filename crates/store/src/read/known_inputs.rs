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
    observation: Option<usize>,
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

    // With imports accounted for, walk input keys in order and seek only
    // the latest revision. Point reads already restrict history to the
    // inputs observed at the requested path.
    let latest = path.is_none()
        && (include_imported
            || crate::stored_chains::visit_imports(conn, |id| {
                inputs.remove(&id);
            })?);
    let mut revisions = if latest {
        conn.prepare_cached(
            "SELECT i.id, 0, r.chain, r.length, r.file_mtime_ns, r.file_ctime_ns,
                    r.commit_number, r.number,
                    coalesce(r.compared_length < r.length AND r.agreed IS NULL, 0)
             FROM inputs.input i CROSS JOIN inputs.revision r ON r.input=i.id
                 AND r.number=(SELECT number FROM inputs.revision
                               WHERE input=i.id ORDER BY number DESC LIMIT 1)
             ORDER BY i.id",
        )?
    } else {
        // SQLite takes bare columns from the unique max(number) row.
        conn.prepare_cached(&format!(
            "SELECT input, count(*) FILTER (WHERE kind = 'imported') > 0,
                    chain, length, file_mtime_ns, file_ctime_ns, commit_number, max(number),
                    coalesce(compared_length < length AND agreed IS NULL, 0)
             FROM inputs.revision {} GROUP BY input",
            selection("input")
        ))?
    };
    let mut rows = revisions.query(args)?;
    while let Some(row) = rows.next()? {
        let id: String = row.get(0)?;
        if !include_imported && row.get::<_, bool>(1)? {
            inputs.remove(&id);
        } else if let Some(source) = inputs.get_mut(&id) {
            source.revision = Some(SourceRevision {
                chain: row.get(2)?,
                length: row.get(3)?,
                mtime_ns: row.get(4)?,
                ctime_ns: row.get(5)?,
                commit_number: row.get(6)?,
                number: row.get(7)?,
                end_only: row.get(8)?,
                observation: None,
            });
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

struct SeenAt {
    input: String,
    position: usize,
    observation: Observation,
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
        self.known_inputs_at(machine, None, false)
    }

    pub fn known_watched_input_at(&self, machine: &str, path: &[u8]) -> Result<Option<KnownInput>> {
        Ok(self.known_inputs_at(machine, Some(path), false)?.pop())
    }

    /// The paths on `machine` of the `inputs` files that got bytes last,
    /// among the last few thousand revisions.
    pub fn recent_watched_paths(&self, machine: &str, inputs: usize) -> Result<Vec<Vec<u8>>> {
        Ok(self
            .conn()?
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

        // Scan the table forward at startup so storage readahead can follow
        // the records. Unary + keeps SQLite off the path index for that scan.
        let args = params![machine, path];
        let (location, args) = match path {
            // Other paths of these same inputs can own the latest revision.
            Some(_) => (
                "+machine = ?1 AND input IN (SELECT input FROM inputs.observation
                         WHERE machine = ?1 AND path_bytes = ?2)",
                args,
            ),
            None => ("+machine = ?1", &args[..1]),
        };
        let mut observations = conn.prepare_cached(&format!(
            "SELECT kind = 'deleted' AS deleted, commit_number, number,
                    file_device AS device, file_inode AS inode, file_length AS size,
                    file_mtime_ns AS mtime_ns, file_ctime_ns AS ctime_ns, input, path_bytes
             FROM inputs.observation WHERE {location} ORDER BY id"
        ))?;
        let mut rows = observations.query(args)?;
        let mut paths: HashMap<Vec<u8>, SeenAt> = HashMap::new();
        let mut position = 0;
        while let Some(row) = rows.next()? {
            position += 1;
            let input = row.get_ref("input")?.as_str().map_err(|error| {
                StoreError::stored_data(format!("invalid observation input: {error}"))
            })?;
            let Some(source) = inputs.get_mut(input) else {
                continue;
            };
            // The latest observation at or before the revision owns its
            // facts, even if a subsequent observation reused that path.
            if let Some(revision) = &mut source.revision
                && row.get::<_, i64>("number")? <= revision.number
            {
                revision.observation = Some(position);
            }
            let observed = row.get_ref("path_bytes")?.as_blob().map_err(|error| {
                StoreError::stored_data(format!("invalid observation path: {error}"))
            })?;
            if path.is_some_and(|requested| requested != observed) {
                continue;
            }
            let observation = Observation::from_row(row)?;
            if let Some(previous) = paths.get_mut(observed) {
                if previous.input != input {
                    previous.input = input.to_owned();
                }
                previous.position = position;
                previous.observation = observation;
            } else {
                paths.insert(
                    observed.to_vec(),
                    SeenAt {
                        input: input.to_owned(),
                        position,
                        observation,
                    },
                );
            }
        }
        let mut out: Vec<_> = paths
            .into_iter()
            .map(|(path_bytes, seen)| {
                let source = &inputs[&seen.input];
                let revision = source.revision.as_ref();
                let owner = revision.filter(|r| r.observation == Some(seen.position));
                KnownInput {
                    path: String::from_utf8_lossy(&path_bytes).into_owned(),
                    path_bytes,
                    input_id: seen.input,
                    format: source.origin.clone(),
                    facts: seen.observation.facts(owner),
                    chain: revision.map(|r| r.chain),
                    stored: revision.map_or(0, |r| r.length as u64),
                    end_only: revision.is_some_and(|r| r.end_only),
                    committed_at: revision
                        .map_or(0, |r| r.commit_number)
                        .max(seen.observation.commit_number)
                        .max(0) as u64,
                }
            })
            .collect();
        // Keep the same byte-path order for every read.
        out.sort_unstable_by(|a, b| a.path_bytes.cmp(&b.path_bytes));
        Ok(out)
    }
}
