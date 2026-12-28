//! A census of an archive and a settled index of it: every session's size
//! and shape, which inputs state which sessions, the lineage links, and
//! every input's bytes, history and compression, and what happens inside
//! each session (`steps.rs`). Only counts and
//! identifiers, never content. `census.db` holds the rows the draw needs;
//! `census.json` holds the distributions, which compare samples and
//! calibrate synthetic data.
use super::copy::read_only;
use super::steps;
use rusqlite::{Connection, params};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashMap},
    fs,
    path::{Path, PathBuf},
};

pub const SCHEMA: &str = "polylogue-bench-census/1";

pub(super) fn sql(error: rusqlite::Error) -> String {
    error.to_string()
}

/// What a block `b` with its `text` row `t` says, in bytes. A block's own
/// piece holds only what its text row and its data leave out, so it counts
/// where there is neither.
pub(super) const BLOCK_BYTES: &str = "CASE WHEN b.text_id IS NULL AND b.data_length IS NULL
     THEN b.content_length ELSE coalesce(t.length,0)+coalesce(b.data_length,0) END";

/// One session as its index shows it.
#[derive(Debug, Clone, Default)]
pub struct Session {
    pub id: String,
    pub origin: String,
    pub kind: String,
    pub messages: u64,
    pub tool_calls: u64,
    pub words: u64,
    pub compactions: u64,
    pub started_at: Option<i64>,
    pub depth: Option<u64>,
    pub events: u64,
    pub text_bytes: u64,
    pub attachments: u64,
    /// What happens inside it (`steps.rs`).
    pub steps: steps::Cells,
}

/// One input of the archive.
#[derive(Debug, Clone, Default)]
pub struct Input {
    pub id: String,
    pub origin: String,
    /// The sum over its chains of each chain's longest revision.
    pub logical_bytes: u64,
    /// Steps that stored bytes or returned to earlier ones. A file longer than
    /// one stored part has one for each part.
    pub revisions: u64,
    pub chains: u64,
    /// Compressed as stored by its source (a zstd file).
    pub compressed: bool,
    /// The containers it is a member of.
    pub containers: Vec<Vec<u8>>,
}

/// One input stating rows of one session.
#[derive(Debug, Clone)]
pub struct Edge {
    pub input: String,
    pub session: String,
    pub messages: u64,
    pub events: u64,
}

#[derive(Debug, Clone)]
pub struct Link {
    pub parent: String,
    pub child: String,
    pub kind: String,
}

#[derive(Debug, Default)]
pub struct Census {
    pub sessions: Vec<Session>,
    pub inputs: Vec<Input>,
    pub edges: Vec<Edge>,
    pub links: Vec<Link>,
}

/// The index database of an archive home or index directory, or the file
/// itself.
pub fn index_file(path: &Path) -> PathBuf {
    for candidate in [path.join("index/index.db"), path.join("index.db")] {
        if candidate.exists() {
            return candidate;
        }
    }
    path.to_owned()
}

/// Reads the census from a settled index (read-only, on one snapshot) and
/// the `inputs.db` of the archive it indexes.
pub fn read(index: &Path, inputs: &Path) -> Result<Census, String> {
    let index = index_file(index);
    let conn = read_only(&index)?;
    conn.execute_batch("BEGIN").map_err(sql)?;
    let mut by_pk: HashMap<i64, Session> = HashMap::new();
    {
        let mut statement = conn
            .prepare(
                "SELECT s.pk, s.id, s.origin, s.kind, coalesce(s.message_count,0),
                        coalesce(s.tool_call_count,0), coalesce(s.word_count,0),
                        coalesce(s.compaction_count,0), s.started_at, l.depth
                 FROM session s LEFT JOIN session_lineage l ON l.session_pk=s.pk",
            )
            .map_err(sql)?;
        let rows = statement
            .query_map([], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    Session {
                        id: r.get(1)?,
                        origin: r.get(2)?,
                        kind: r.get(3)?,
                        messages: r.get(4)?,
                        tool_calls: r.get(5)?,
                        words: r.get(6)?,
                        compactions: r.get(7)?,
                        started_at: r.get(8)?,
                        depth: r.get(9)?,
                        ..Session::default()
                    },
                ))
            })
            .map_err(sql)?;
        for row in rows {
            let (pk, session) = row.map_err(sql)?;
            by_pk.insert(pk, session);
        }
    }
    for row in conn
        .prepare("SELECT session_pk, count(*) FROM event WHERE session_pk IS NOT NULL GROUP BY session_pk")
        .map_err(sql)?
        .query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, u64>(1)?)))
        .map_err(sql)?
    {
        let (pk, events) = row.map_err(sql)?;
        if let Some(session) = by_pk.get_mut(&pk) {
            session.events = events;
        }
    }
    for row in conn
        .prepare(&format!(
            "SELECT b.session_pk,
                    sum(CASE WHEN b.kind IN ('text','thinking') THEN {BLOCK_BYTES} ELSE 0 END),
                    sum(b.kind IN ('file','image'))
             FROM block b LEFT JOIN text t ON t.id=b.text_id GROUP BY b.session_pk"
        ))
        .map_err(sql)?
        .query_map([], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, u64>(1)?,
                r.get::<_, u64>(2)?,
            ))
        })
        .map_err(sql)?
    {
        let (pk, text, attachments) = row.map_err(sql)?;
        if let Some(session) = by_pk.get_mut(&pk) {
            session.text_bytes = text;
            session.attachments = attachments;
        }
    }
    for (pk, cells) in steps::read(&conn)? {
        if let Some(session) = by_pk.get_mut(&pk) {
            session.steps = cells;
        }
    }
    let mut edges: BTreeMap<(String, String), (u64, u64)> = BTreeMap::new();
    for (table, filter, events) in [
        ("message_parse", "", false),
        ("event_parse", "WHERE session_id IS NOT NULL", true),
    ] {
        let query = format!(
            "SELECT k.id, e.session_id, e.n FROM
               (SELECT session_id, input_pk, count(*) n FROM {table} {filter} GROUP BY session_id, input_pk) e
             JOIN input_key k ON k.pk=e.input_pk"
        );
        for row in conn
            .prepare(&query)
            .map_err(sql)?
            .query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, u64>(2)?,
                ))
            })
            .map_err(sql)?
        {
            let (input, session, n) = row.map_err(sql)?;
            let counts = edges.entry((input, session)).or_default();
            if events { counts.1 += n } else { counts.0 += n }
        }
    }
    let links = conn
        // One relation per pair and kind; the index keeps a row per branch
        // point.
        .prepare("SELECT DISTINCT parent_id, child_id, kind FROM session_link")
        .map_err(sql)?
        .query_map([], |r| {
            Ok(Link {
                parent: r.get(0)?,
                child: r.get(1)?,
                kind: r.get(2)?,
            })
        })
        .map_err(sql)?
        .collect::<rusqlite::Result<Vec<_>>>()
        .map_err(sql)?;
    conn.execute_batch("COMMIT").map_err(sql)?;
    let mut sessions: Vec<Session> = by_pk.into_values().collect();
    sessions.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(Census {
        sessions,
        inputs: read_inputs(inputs)?,
        edges: edges
            .into_iter()
            .map(|((input, session), (messages, events))| Edge {
                input,
                session,
                messages,
                events,
            })
            .collect(),
        links,
    })
}

/// Every input of an archive's `inputs.db` with its bytes and history.
pub fn read_inputs(inputs: &Path) -> Result<Vec<Input>, String> {
    let conn = read_only(inputs)?;
    conn.execute_batch("BEGIN").map_err(sql)?;
    let mut by_id: BTreeMap<String, Input> = BTreeMap::new();
    for row in conn
        .prepare("SELECT id, origin FROM input")
        .map_err(sql)?
        .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))
        .map_err(sql)?
    {
        let (id, origin) = row.map_err(sql)?;
        by_id.insert(
            id.clone(),
            Input {
                id,
                origin,
                ..Input::default()
            },
        );
    }
    for row in conn
        .prepare(
            "SELECT input, sum(len), sum(revisions), count(*) FROM
               (SELECT input, chain, max(length) AS len, count(*) AS revisions FROM revision GROUP BY input, chain)
             GROUP BY input",
        )
        .map_err(sql)?
        .query_map([], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, u64>(1)?, r.get::<_, u64>(2)?, r.get::<_, u64>(3)?))
        })
        .map_err(sql)?
    {
        let (id, bytes, revisions, chains) = row.map_err(sql)?;
        if let Some(input) = by_id.get_mut(&id) {
            input.logical_bytes = bytes;
            input.revisions = revisions;
            input.chains = chains;
        }
    }
    for row in conn
        .prepare(
            "SELECT m.input, m.container, c.format FROM container_member m
             JOIN container c ON c.hash=m.container WHERE m.input IS NOT NULL",
        )
        .map_err(sql)?
        .query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, Vec<u8>>(1)?,
                r.get::<_, String>(2)?,
            ))
        })
        .map_err(sql)?
    {
        let (id, container, format) = row.map_err(sql)?;
        if let Some(input) = by_id.get_mut(&id) {
            input.compressed |= format == "zstd";
            input.containers.push(container);
        }
    }
    conn.execute_batch("COMMIT").map_err(sql)?;
    Ok(by_id.into_values().collect())
}

impl Census {
    /// Writes `census.db` (the rows) into `dir`.
    pub fn write(&self, dir: &Path) -> Result<(), String> {
        fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let path = dir.join("census.db");
        if path.exists() {
            return Err(format!(
                "{} exists; a census is written once",
                path.display()
            ));
        }
        let mut conn = Connection::open(&path).map_err(sql)?;
        conn.execute_batch(
            "CREATE TABLE session(id TEXT PRIMARY KEY, origin TEXT, kind TEXT, messages INT, tool_calls INT,
               words INT, compactions INT, started_at INT, depth INT, events INT, text_bytes INT, attachments INT, steps TEXT NOT NULL);
             CREATE TABLE input(id TEXT PRIMARY KEY, origin TEXT, logical_bytes INT, revisions INT, chains INT, compressed INT);
             CREATE TABLE input_container(input TEXT, container BLOB);
             CREATE TABLE edge(input TEXT, session TEXT, messages INT, events INT);
             CREATE TABLE link(parent TEXT, child TEXT, kind TEXT);",
        )
        .map_err(sql)?;
        let tx = conn.transaction().map_err(sql)?;
        {
            let mut s = tx
                .prepare("INSERT INTO session VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13)")
                .map_err(sql)?;
            for x in &self.sessions {
                s.execute(params![
                    x.id,
                    x.origin,
                    x.kind,
                    x.messages,
                    x.tool_calls,
                    x.words,
                    x.compactions,
                    x.started_at,
                    x.depth,
                    x.events,
                    x.text_bytes,
                    x.attachments,
                    steps::to_text(&x.steps)
                ])
                .map_err(sql)?;
            }
            let mut s = tx
                .prepare("INSERT INTO input VALUES (?1,?2,?3,?4,?5,?6)")
                .map_err(sql)?;
            let mut c = tx
                .prepare("INSERT INTO input_container VALUES (?1,?2)")
                .map_err(sql)?;
            for x in &self.inputs {
                s.execute(params![
                    x.id,
                    x.origin,
                    x.logical_bytes,
                    x.revisions,
                    x.chains,
                    x.compressed
                ])
                .map_err(sql)?;
                for container in &x.containers {
                    c.execute(params![x.id, container]).map_err(sql)?;
                }
            }
            let mut s = tx
                .prepare("INSERT INTO edge VALUES (?1,?2,?3,?4)")
                .map_err(sql)?;
            for x in &self.edges {
                s.execute(params![x.input, x.session, x.messages, x.events])
                    .map_err(sql)?;
            }
            let mut s = tx
                .prepare("INSERT INTO link VALUES (?1,?2,?3)")
                .map_err(sql)?;
            for x in &self.links {
                s.execute(params![x.parent, x.child, x.kind]).map_err(sql)?;
            }
        }
        tx.commit().map_err(sql)
    }

    /// Reads a `census.db` written by [`Census::write`].
    pub fn load(dir: &Path) -> Result<Census, String> {
        let conn = read_only(&dir.join("census.db"))?;
        let sessions = conn
            .prepare("SELECT id,origin,kind,messages,tool_calls,words,compactions,started_at,depth,events,text_bytes,attachments,steps FROM session ORDER BY id")
            .map_err(|e| format!("{e}; an older build took this census, take it again with `bench census`"))?
            .query_map([], |r| Ok((r.get::<_, String>(12)?, Session {
                id: r.get(0)?, origin: r.get(1)?, kind: r.get(2)?, messages: r.get(3)?, tool_calls: r.get(4)?,
                words: r.get(5)?, compactions: r.get(6)?, started_at: r.get(7)?, depth: r.get(8)?,
                events: r.get(9)?, text_bytes: r.get(10)?, attachments: r.get(11)?,
                steps: Vec::new(),
            })))
            .map_err(sql)?
            .map(|row| {
                let (cells, mut session) = row.map_err(sql)?;
                session.steps = steps::from_text(&cells)?;
                Ok(session)
            })
            .collect::<Result<Vec<_>, String>>()?;
        let mut inputs: BTreeMap<String, Input> = BTreeMap::new();
        for row in conn
            .prepare("SELECT id,origin,logical_bytes,revisions,chains,compressed FROM input")
            .map_err(sql)?
            .query_map([], |r| {
                Ok(Input {
                    id: r.get(0)?,
                    origin: r.get(1)?,
                    logical_bytes: r.get(2)?,
                    revisions: r.get(3)?,
                    chains: r.get(4)?,
                    compressed: r.get(5)?,
                    containers: Vec::new(),
                })
            })
            .map_err(sql)?
        {
            let input = row.map_err(sql)?;
            inputs.insert(input.id.clone(), input);
        }
        for row in conn
            .prepare("SELECT input, container FROM input_container")
            .map_err(sql)?
            .query_map([], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, Vec<u8>>(1)?))
            })
            .map_err(sql)?
        {
            let (id, container) = row.map_err(sql)?;
            if let Some(input) = inputs.get_mut(&id) {
                input.containers.push(container);
            }
        }
        let edges = conn
            .prepare("SELECT input,session,messages,events FROM edge")
            .map_err(sql)?
            .query_map([], |r| {
                Ok(Edge {
                    input: r.get(0)?,
                    session: r.get(1)?,
                    messages: r.get(2)?,
                    events: r.get(3)?,
                })
            })
            .map_err(sql)?
            .collect::<rusqlite::Result<Vec<_>>>()
            .map_err(sql)?;
        let links = conn
            .prepare("SELECT DISTINCT parent,child,kind FROM link")
            .map_err(sql)?
            .query_map([], |r| {
                Ok(Link {
                    parent: r.get(0)?,
                    child: r.get(1)?,
                    kind: r.get(2)?,
                })
            })
            .map_err(sql)?
            .collect::<rusqlite::Result<Vec<_>>>()
            .map_err(sql)?;
        Ok(Census {
            sessions,
            inputs: inputs.into_values().collect(),
            edges,
            links,
        })
    }
}

/// The census's own summary: totals and distributions, for `census.json`.
pub fn summary(census: &Census, hub: usize) -> Value {
    let units = super::draw::Units::of(census, hub);
    let all = super::draw::Selection::everything(census, &units);
    let mut summary = super::draw::distributions(census, &units, &all, &units.split)
        .with_steps(census, &units, &all)
        .to_json();
    summary["schema"] = json!(SCHEMA);
    summary
}
