//! Reopen a physical session by capture, independently of message timestamps.
use super::*;
use polylogue_model::read::ReadAt;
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

impl Reader<'_> {
    pub fn transcript_captures(
        &self,
        session: &SessionId,
        at: &ReadAt,
        successors_through: Option<i64>,
    ) -> Result<Vec<TranscriptCapture>> {
        let (time, commit) = match at {
            ReadAt::Time(at) => (Some(at.unix_ms()), None),
            ReadAt::Position(at) => (None, Some(at.inputs)),
            ReadAt::TimeExpression(_) => {
                return Err(StoreError::internal("unresolved capture time"));
            }
        };
        let conn = self.conn()?;
        // Use statements, not today's winners. A rewrite or a withdrawn link
        // can remove a message or the only route to an inherited prefix.
        let mut inputs = conn.prepare_cached(
            "WITH RECURSIVE names(id) AS (
                SELECT ?1
                UNION SELECT alias FROM names JOIN session_alias ON session_id=names.id
                UNION SELECT session_id FROM names JOIN session_alias ON alias=names.id
                UNION SELECT parent_id FROM names JOIN link_parse ON child_id=names.id
                UNION SELECT child_id FROM names JOIN link_parse ON parent_id=names.id
            ), sources(pk) AS (
                SELECT input_pk FROM names JOIN session_parse ON session_id=names.id
                UNION SELECT input_pk FROM names JOIN message_parse ON session_id=names.id
                UNION SELECT input_pk FROM names JOIN event_parse ON session_id=names.id
                UNION SELECT input_pk FROM names JOIN link_parse ON parent_id=names.id
                UNION SELECT input_pk FROM names JOIN session_alias ON session_id=names.id
            )
            SELECT k.id, i.origin FROM sources JOIN input_key k USING(pk)
            JOIN inputs.input i ON i.id=k.id ORDER BY k.id",
        )?;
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
        Ok(captures)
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
        let conn = Connection::open_in_memory()?;
        crate::schema::create_index(&conn)?;
        crate::sql_functions::register_with_prices(
            &conn,
            Arc::clone(&self.archive().state.prices),
        )?;
        replay.functions.register(&conn, self.archive().clone())?;
        crate::source::attach(&conn, &self.archive().paths, ARCHIVE_SCHEMAS)?;
        replay.prepare(&conn)?;
        crate::meta_set(&conn, "index_instance", &position.index_instance)?;
        crate::meta_set(&conn, "commit_number", position.index.to_string())?;
        replay
            .started
            .get_or_init(|| StartedRead::new((conn, files)));
        if replay.read_position()? != position {
            return Err(StoreError::SourceChanged(
                "archive advanced while opening the historical transcript",
            ));
        }
        Ok(replay)
    }
}
