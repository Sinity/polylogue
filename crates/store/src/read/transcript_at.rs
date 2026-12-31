//! Reopen a physical session by capture, independently of message timestamps.
use super::*;
use polylogue_model::read::ReadAt;
use std::collections::BTreeSet;
use std::os::unix::ffi::OsStringExt as _;

#[derive(Clone, Copy, Debug)]
pub struct CapturedRevision {
    pub point: RevisionPoint,
    pub seen_at: Option<i64>,
}

/// Each chain contributes its last eligible prefix. The newest revision of
/// the input determines which chain holds content-named messages.
pub struct TranscriptCapture {
    pub input: String,
    pub prefixes: Vec<(CapturedRevision, PendingChain)>,
    pub successor: Option<CapturedRevision>,
    pub undated: bool,
}

/// What a transcript as captured is made of.
pub struct TranscriptCaptures {
    /// The session under each of its names, the sessions it inherits from
    /// and its direct children: whose rows the reading composes.
    pub sessions: BTreeSet<String>,
    pub inputs: Vec<TranscriptCapture>,
    time: Option<i64>,
    commit: Option<i64>,
}

/// The names of session ?1, of its ancestors and of its direct children. A
/// reference is no relationship: following mentions would reach the archive.
const FAMILY: &str = "WITH RECURSIVE own(id) AS (
        SELECT ?1
        UNION SELECT alias FROM own JOIN session_alias ON session_id=own.id
        UNION SELECT session_id FROM own JOIN session_alias ON alias=own.id
    ), above(id) AS (
        SELECT id FROM own
        UNION SELECT alias FROM above JOIN session_alias ON session_id=above.id
        UNION SELECT session_id FROM above JOIN session_alias ON alias=above.id
        UNION SELECT parent_id FROM above JOIN link_parse ON child_id=above.id AND kind<>'reference'
        UNION SELECT parent_id FROM above JOIN shared_prefix ON child_id=above.id AND mode<>'restated'
    ), names(id) AS (
        SELECT id FROM above
        UNION SELECT child_id FROM own JOIN link_parse ON parent_id=own.id AND kind<>'reference'
        UNION SELECT child_id FROM own JOIN shared_prefix ON parent_id=own.id AND mode<>'restated'
    )";

impl Reader<'_> {
    pub fn transcript_captures(
        &self,
        session: &SessionId,
        at: &ReadAt,
        successors_through: Option<i64>,
    ) -> Result<TranscriptCaptures> {
        let (time, commit) = match at {
            ReadAt::Time(at) => (Some(at.unix_ms()), None),
            ReadAt::Position(at) => (None, Some(at.inputs)),
            ReadAt::Checkpoint(at) => (None, Some(at.read.inputs)),
            ReadAt::TimeExpression(_) => {
                return Err(StoreError::internal("unresolved capture time"));
            }
        };
        let conn = self.conn()?;
        // Use statements, not today's winners. A rewrite or a withdrawn link
        // can remove a message or the only route to an inherited prefix.
        let sessions = conn
            .prepare_cached(&format!("{FAMILY} SELECT id FROM names"))?
            .query_map([session.to_string()], |row| row.get(0))?
            .collect::<rusqlite::Result<BTreeSet<String>>>()?;
        let mut inputs = conn.prepare_cached(&format!(
            "{FAMILY}, sources(pk) AS (
                SELECT input_pk FROM names JOIN session_parse ON session_id=names.id
                UNION SELECT input_pk FROM names JOIN message_parse ON session_id=names.id
                UNION SELECT input_pk FROM names JOIN event_parse ON session_id=names.id
                UNION SELECT input_pk FROM names JOIN link_parse ON parent_id=names.id
                UNION SELECT input_pk FROM names JOIN session_alias ON session_id=names.id
            )
            SELECT k.id, i.origin FROM sources JOIN input_key k USING(pk)
            JOIN inputs.input i ON i.id=k.id ORDER BY k.id"
        ))?;
        let mut revisions = conn.prepare_cached(
            "SELECT number, chain, length, seen_at, kind='imported',
                coalesce(seen_at<=?2 OR commit_number<=?3,0),
                ?4 IS NULL OR commit_number<=?4
             FROM inputs.revision WHERE input=?1 ORDER BY number",
        )?;
        // Follow inputs.input_reading's format preference among observations
        // that already existed. A later import can specialize the same bytes.
        let mut location = conn.prepare_cached(
            "WITH eligible AS MATERIALIZED (
                SELECT id, path_bytes, CASE WHEN kind='imported' AND json_valid(details_json)
                     THEN json_extract(details_json,'$.import_format') END AS format
                FROM inputs.observation WHERE input=?1 AND (seen_at<=?2 OR commit_number<=?3)
             )
             SELECT format, coalesce(path_bytes,(SELECT path_bytes FROM eligible ORDER BY id LIMIT 1))
             FROM eligible ORDER BY typeof(format)='text' DESC, format='export-file',
                 CASE WHEN typeof(format)='text' THEN id END DESC, id LIMIT 1"
        )?;
        let mut captures = Vec::new();
        for row in inputs.query_map([session.to_string()], |row| {
            <(String, String)>::try_from(row)
        })? {
            self.check()?;
            let (input, origin) = row?;
            let mut selected = BTreeMap::new();
            let mut successor = None;
            let mut undated = false;
            let mut imported = false;
            let mut rows = revisions.query(params![input, time, commit, successors_through])?;
            while let Some(row) = rows.next()? {
                let revision = CapturedRevision {
                    point: RevisionPoint {
                        number: row.get(0)?,
                        chain: row.get(1)?,
                        length: row.get(2)?,
                    },
                    seen_at: row.get(3)?,
                };
                if row.get::<_, bool>(5)? {
                    selected.insert(revision.point.chain, revision);
                    imported |= row.get::<_, bool>(4)?;
                    successor = None;
                } else if revision.seen_at.is_none() && time.is_some() {
                    undated = true;
                } else if row.get::<_, bool>(6)? {
                    // New in-range evidence still changes the selection. A
                    // successor discovered later must not move an opening line.
                    successor.get_or_insert(revision);
                }
            }
            if selected.is_empty() && successor.is_none() && !undated {
                continue;
            }
            let (format, path) = location
                .query_row(params![input, time, commit], |r| {
                    <(Option<String>, Option<Vec<u8>>)>::try_from(r)
                })
                .optional()?
                .unwrap_or_default();
            let format = format.unwrap_or(origin);
            let path =
                path.map(|bytes| std::path::PathBuf::from(std::ffi::OsString::from_vec(bytes)));
            let mut selected = selected.into_values().collect::<Vec<_>>();
            selected.sort_by_key(|r| r.point.number);
            let current = selected.last().map(|r| r.point.number);
            let prefixes = selected
                .into_iter()
                .map(|r| {
                    (
                        r,
                        PendingChain {
                            input: input.clone(),
                            format: format.clone(),
                            path: path.clone(),
                            current: Some(r.point.number) == current,
                            chain: r.point.chain,
                            stored: r.point.length,
                            imported,
                            observed_at: r.seen_at,
                            parse_from: 0,
                            state: polylogue_model::chain::ChainState::Unparsed,
                            sidecar: None,
                        },
                    )
                })
                .collect();
            captures.push(TranscriptCapture {
                input,
                prefixes,
                successor,
                undated,
            });
        }
        Ok(TranscriptCaptures {
            sessions,
            inputs: captures,
            time,
            commit,
        })
    }

    /// The members and asset descriptions of the imports the selected inputs
    /// came by, as far as they were observed by the cutoff: a file from an
    /// export is found through them.
    pub(crate) fn copy_imports(
        &self,
        to: &Connection,
        captures: &TranscriptCaptures,
    ) -> Result<()> {
        let from = self.conn()?;
        let inputs: Vec<&str> = captures.inputs.iter().map(|c| c.input.as_str()).collect();
        let inputs = serde_json::to_string(&inputs)?;
        const MEMBERS: &str = "FROM import_member m JOIN inputs.observation o ON o.id=m.observation
             WHERE m.import_id IN (SELECT s.import_id FROM json_each(?1) i
                 JOIN import_member s ON s.input=i.value)
               AND (o.seen_at<=?2 OR o.commit_number<=?3)";
        for (table, rows) in [
            ("import_member", format!("SELECT m.* {MEMBERS}")),
            (
                "import_asset_metadata",
                format!("SELECT x.* FROM import_asset_metadata x
                         WHERE (x.input,x.revision,x.sidecar) IN (SELECT m.input,m.revision,m.sidecar {MEMBERS})"),
            ),
            (
                "import_asset_sidecar",
                format!("SELECT x.* FROM import_asset_sidecar x
                         WHERE (x.input,x.revision,x.sidecar) IN (SELECT m.input,m.revision,m.sidecar {MEMBERS})"),
            ),
        ] {
            let mut read = from.prepare_cached(&rows)?;
            let columns = read.column_count();
            let places = vec!["?"; columns].join(",");
            let mut write = to.prepare(&format!("INSERT INTO main.{table} VALUES ({places})"))?;
            let mut rows = read.query(params![inputs, captures.time, captures.commit])?;
            while let Some(row) = rows.next()? {
                self.check()?;
                let values = (0..columns)
                    .map(|n| row.get::<_, rusqlite::types::Value>(n))
                    .collect::<rusqlite::Result<Vec<_>>>()?;
                write.execute(rusqlite::params_from_iter(values))?;
            }
        }
        Ok(())
    }

    /// The inputs that hold messages.
    pub fn inputs_with_messages(&self) -> Result<BTreeSet<String>> {
        Ok(self
            .conn()?
            .prepare_cached(
                "SELECT id FROM input_key k WHERE EXISTS
                 (SELECT 1 FROM message_parse m WHERE m.input_pk=k.pk)",
            )?
            .query_map([], |row| row.get(0))?
            .collect::<rusqlite::Result<_>>()?)
    }

    /// An independent cache for the replay's row numbers. The read never
    /// enters the pool or commits a change to any attached file.
    pub(crate) fn transient_index(&self) -> Result<Reader<'_>> {
        let position = self.read_position()?;
        let files = self
            .started
            .get()
            .expect("pinned read")
            .latest()
            .files
            .isolated()?;
        let replay = self.pool.make_reader(
            None,
            false,
            self.scope.clone(),
            self.limit.clone(),
            Default::default(),
        );
        let mut conn = Connection::open_in_memory()?;
        crate::schema::create_index(&conn)?;
        crate::sql_functions::register_with_prices(
            &conn,
            Arc::clone(&self.archive().state.prices),
        )?;
        replay.functions.register(&conn, self.archive().clone())?;
        crate::source::attach(&conn, &self.archive().paths, ARCHIVE_SCHEMAS)?;
        replay.prepare(&mut conn)?;
        crate::meta_set(&conn, "index_instance", &position.index_instance)?;
        crate::meta_set(&conn, "commit_number", position.index.to_string())?;
        replay
            .started
            .get_or_init(|| StartedRead::new((conn, files)));
        // This snapshot can be a little newer than the source's. What the
        // reading composes was selected there, by revision.
        replay.read_position()?;
        Ok(replay)
    }
}
