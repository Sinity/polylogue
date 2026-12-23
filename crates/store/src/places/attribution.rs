//! Which repository and project a directory belongs to at an instant, and
//! from that what a session, a tool call or a model response worked on.
//!
//! The nearest directory at or above that a statement covers answers, one
//! that holds a checkout before a nearer one a statement of another time
//! only places inside one. A place's project is its repository; without
//! one it is the directory that directly holds main checkouts, else the
//! session's starting directory, else the directory itself, whichever of
//! them is deepest.

use super::{COLUMNS, Stretch};
use crate::session_sql::{directories_above, directory_key, path_under};
use crate::{Reader, Result};
use polylogue_model::ToolAction;
use polylogue_model::place::{call_directories, normalize_remote, states_place};
use rusqlite::Connection;
use rusqlite::functions::{Context, FunctionFlags};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, Mutex};

/// Every `checkout` row, held in memory by the connections that read them.
#[derive(Debug, Default)]
pub(crate) struct Checkouts {
    stretches: HashMap<String, Vec<Stretch>>,
    holders: HashSet<String>,
}

/// The repository a directory was in.
#[derive(Debug, Clone, PartialEq, Eq)]
struct InRepository<'c> {
    key: &'c str,
    name: Option<&'c str>,
    root: Option<&'c str>,
    /// The main checkout, or the nearest directory known to be inside it.
    home: &'c str,
    /// Whether the time asked about lies between the first and last
    /// statement; outside them the nearest one is taken.
    recorded: bool,
}

impl InRepository<'_> {
    /// How it is shown: its normalised remote, else its name.
    fn shown(&self) -> &str {
        if self.key.starts_with("root:") {
            self.name.unwrap_or(self.key)
        } else {
            self.key
        }
    }

    /// Whether `value`, in lower case, names it: its name, `owner/name`, a
    /// remote in any form, or its root commit.
    fn named(&self, value: &str) -> bool {
        let value = value.trim_end_matches('/');
        self.key == value
            || self
                .key
                .strip_suffix(value)
                .is_some_and(|rest| rest.ends_with('/'))
            || self.root == Some(value)
            || self.name.is_some_and(|name| name.to_lowercase() == value)
            || normalize_remote(value).is_some_and(|remote| {
                self.key == remote
                    || self
                        .key
                        .strip_suffix(&remote)
                        .is_some_and(|rest| rest.ends_with('/'))
            })
    }
}

/// The project a directory belongs to.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Project<'c> {
    repository: Option<InRepository<'c>>,
    home: String,
}

impl Project<'_> {
    fn shown(&self) -> &str {
        self.repository
            .as_ref()
            .and_then(|r| r.name)
            .unwrap_or_else(|| {
                self.home
                    .rsplit('/')
                    .next()
                    .filter(|name| !name.is_empty())
                    .unwrap_or(&self.home)
            })
    }

    /// Whether `value` names the project of `directory`: its repository, an
    /// absolute path at or above it, or the name of a directory at or above
    /// its home.
    fn named(&self, directory: &str, value: &str) -> bool {
        if value.starts_with('/') {
            return path_under(&self.home, value) || path_under(directory, value);
        }
        let value = value.to_lowercase();
        self.repository.as_ref().is_some_and(|r| r.named(&value))
            || self
                .home
                .split('/')
                .any(|part| part.to_lowercase() == value)
    }
}

impl Checkouts {
    pub(crate) fn read(conn: &Connection) -> Result<Self> {
        let mut statement = conn.prepare(&format!(
            "SELECT {COLUMNS}, path FROM checkout ORDER BY path, ordinal"
        ))?;
        let mut rows = statement.query([])?;
        let mut checkouts = Self::default();
        while let Some(row) = rows.next()? {
            let stretch = Stretch::read(row, 0)?;
            checkouts.holders.extend(stretch.holder.clone());
            checkouts
                .stretches
                .entry(row.get(10)?)
                .or_default()
                .push(stretch);
        }
        Ok(checkouts)
    }

    /// Without a time the latest answer stands.
    fn repository(&self, directory: &str, at: Option<i64>) -> Option<InRepository<'_>> {
        let at = at.unwrap_or(i64::MAX - 1);
        let covers = |stretch: &Stretch| {
            stretch
                .recorded
                .is_some_and(|(from, until)| from <= at && at <= until)
        };
        let mut nearest = None;
        for path in directories_above(directory) {
            let Some((path, stretches)) = self.stretches.get_key_value(path) else {
                continue;
            };
            let Some(stretch) = stretches.iter().find(|s| {
                s.from.is_none_or(|from| from <= at) && s.until.is_none_or(|until| at < until)
            }) else {
                continue;
            };
            if covers(stretch) || stretch.holds_git {
                nearest = Some((path, stretch));
                break;
            }
            nearest.get_or_insert((path, stretch));
        }
        let (path, stretch) = nearest?;
        Some(InRepository {
            key: stretch.repository.as_deref()?,
            name: stretch.name.as_deref(),
            root: stretch.root.as_deref(),
            home: stretch.main.as_deref().unwrap_or(path),
            recorded: covers(stretch),
        })
    }

    fn project(&self, directory: &str, start: Option<&str>, at: Option<i64>) -> Project<'_> {
        if let Some(repository) = self.repository(directory, at) {
            return Project {
                home: repository.home.to_owned(),
                repository: Some(repository),
            };
        }
        let above = directories_above(directory);
        let holder = above.iter().copied().find(|d| self.holders.contains(*d));
        let start = start
            .map(directory_key)
            .filter(|start| path_under(directory, start) && self.repository(start, at).is_none());
        let home = holder
            .into_iter()
            .chain(start)
            .max_by_key(|d| d.len())
            .unwrap_or(directory);
        Project {
            repository: None,
            home: home.to_owned(),
        }
    }
}

/// What a condition or a value is about.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Of {
    Repository,
    /// A repository by its exact key.
    Key,
    Project,
}

impl Of {
    fn parse(text: &str) -> std::result::Result<Self, String> {
        match text {
            "repo" => Ok(Self::Repository),
            "key" => Ok(Self::Key),
            "project" => Ok(Self::Project),
            other => Err(format!("a place has no {other:?}")),
        }
    }

    fn shown(
        self,
        checkouts: &Checkouts,
        directory: &str,
        start: Option<&str>,
        at: Option<i64>,
    ) -> Option<String> {
        match self {
            Self::Repository => Some(checkouts.repository(directory, at)?.shown().to_owned()),
            Self::Key => Some(checkouts.repository(directory, at)?.key.to_owned()),
            Self::Project => Some(checkouts.project(directory, start, at).shown().to_owned()),
        }
    }

    /// `None` when nothing says.
    fn named(
        self,
        checkouts: &Checkouts,
        directory: &str,
        start: Option<&str>,
        at: Option<i64>,
        value: &str,
    ) -> Option<bool> {
        match self {
            Self::Repository => Some(checkouts.repository(directory, at)?.named(value)),
            Self::Key => Some(checkouts.repository(directory, at)?.key == value),
            Self::Project => Some(
                checkouts
                    .project(directory, start, at)
                    .named(directory, value),
            ),
        }
    }
}

/// A stored span (`basis` then its JSON array) with `start` resolved to the
/// session's first directory; `None` when nothing says where.
fn answer(span: Option<&str>, start: Option<&str>) -> Option<(String, Vec<String>)> {
    let span = span?;
    let (basis, places) = span.split_at(span.find('[')?);
    if basis == "start" {
        let start = directory_key(start?);
        return states_place(start).then(|| ("start".into(), vec![start.to_owned()]));
    }
    Some((basis.into(), serde_json::from_str(places).ok()?))
}

/// The different things `directories` belong to, joined as one value: work
/// on several is shared between them.
fn shared(
    of: Of,
    checkouts: &Checkouts,
    directories: &[String],
    start: Option<&str>,
    at: Option<i64>,
) -> Option<String> {
    let names: BTreeSet<String> = directories
        .iter()
        .filter_map(|directory| of.shown(checkouts, directory, start, at))
        .collect();
    (!names.is_empty()).then(|| names.into_iter().collect::<Vec<_>>().join(" + "))
}

/// Which sessions' directories a set covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Population {
    /// Directories they recorded as their own or worked in.
    Recorded,
    /// Directories they worked in, or started in when nothing says.
    Worked,
    /// Every directory one of their rows could name.
    Named,
}

impl Population {
    fn parse(text: &str) -> std::result::Result<Self, String> {
        match text {
            "recorded" => Ok(Self::Recorded),
            "worked" => Ok(Self::Worked),
            "named" => Ok(Self::Named),
            other => Err(format!("sessions have no {other:?} directories")),
        }
    }

    /// The rows `(directory, session, at, first directory)` of one directory,
    /// from calls and from the sessions' own directories.
    fn sources(self) -> [&'static str; 2] {
        const WORKED: &str = "SELECT p.directory, p.session_pk, coalesce(p.at, s.started_at), json_extract(s.cwd_json, '$[0]')
             FROM session_place p JOIN session s ON s.pk = p.session_pk WHERE p.calls > 0 AND p.directory = ?1";
        match self {
            Self::Recorded => [
                WORKED,
                "SELECT d.cwd, d.session_pk, s.started_at, json_extract(s.cwd_json, '$[0]')
                 FROM session_directory d JOIN session s ON s.pk = d.session_pk WHERE d.cwd = ?1",
            ],
            Self::Worked => [
                WORKED,
                "SELECT d.cwd, d.session_pk, s.started_at, json_extract(s.cwd_json, '$[0]')
                 FROM session_directory d JOIN session s ON s.pk = d.session_pk
                 WHERE d.cwd = ?1 AND json_extract(s.cwd_json, '$[0]') = d.cwd
                   AND (NOT EXISTS (SELECT 1 FROM session_place p WHERE p.session_pk = s.pk AND p.calls > 0)
                     OR EXISTS (SELECT 1 FROM work_span w WHERE w.session_pk = s.pk AND w.basis = 'start'))",
            ],
            Self::Named => [
                "SELECT p.directory, p.session_pk, p.at, json_extract(s.cwd_json, '$[0]')
                 FROM session_place p JOIN session s ON s.pk = p.session_pk WHERE p.directory = ?1",
                "SELECT d.cwd, d.session_pk, s.started_at, json_extract(s.cwd_json, '$[0]')
                 FROM session_directory d JOIN session s ON s.pk = d.session_pk WHERE d.cwd = ?1",
            ],
        }
    }
}

/// The sessions with a directory of the population that belongs to
/// something, as `(session, what)`; with `value`, only what it names.
///
/// Whole directories are passed over first: a directory none of whose
/// stretches the value names cannot match at any time.
fn sessions(
    conn: &Connection,
    checkouts: &Checkouts,
    of: Of,
    population: Population,
    value: Option<&str>,
) -> Result<BTreeSet<(i64, String)>> {
    let directories: [Vec<String>; 2] = [
        "SELECT DISTINCT directory FROM session_place",
        "SELECT DISTINCT cwd FROM session_directory",
    ]
    .map(|sql| -> Result<Vec<String>> {
        Ok(conn
            .prepare(sql)?
            .query_map([], |r| r.get(0))?
            .collect::<rusqlite::Result<_>>()?)
    })
    .into_iter()
    .collect::<Result<Vec<_>>>()?
    .try_into()
    .expect("two sources");
    let mut found = BTreeSet::new();
    for (directories, sql) in directories.iter().zip(population.sources()) {
        let mut statement = conn.prepare(sql)?;
        for directory in directories {
            if !states_place(directory_key(directory)) {
                continue;
            }
            if of != Of::Project && !checkouts.can_match(directory, of, value) {
                continue;
            }
            let mut rows = statement.query([directory])?;
            while let Some(row) = rows.next()? {
                let pk: i64 = row.get(1)?;
                let at: Option<i64> = row.get(2)?;
                let start: Option<String> = row.get(3)?;
                let start = start.as_deref();
                if value.is_some_and(|value| {
                    of.named(checkouts, directory, start, at, value) != Some(true)
                }) {
                    continue;
                }
                if let Some(shown) = of.shown(checkouts, directory, start, at) {
                    found.insert((pk, shown));
                }
            }
        }
    }
    Ok(found)
}

impl Checkouts {
    /// Whether any stretch at or above `directory` is a repository, and one
    /// `value` names when it is given.
    fn can_match(&self, directory: &str, of: Of, value: Option<&str>) -> bool {
        directories_above(directory).into_iter().any(|path| {
            self.stretches.get(path).is_some_and(|stretches| {
                stretches.iter().any(|stretch| {
                    stretch.repository.as_deref().is_some_and(|key| {
                        let repository = InRepository {
                            key,
                            name: stretch.name.as_deref(),
                            root: stretch.root.as_deref(),
                            home: path,
                            recorded: false,
                        };
                        value.is_none_or(|value| match of {
                            Of::Key => key == value,
                            _ => repository.named(value),
                        })
                    })
                })
            })
        })
    }
}

/// What most of a session's working calls belong to, from
/// `[[directory, calls, at], …]`; else what its first directory does.
fn primary(
    of: Of,
    checkouts: &Checkouts,
    worked: &str,
    start: Option<&str>,
    started: Option<i64>,
) -> std::result::Result<Option<String>, serde_json::Error> {
    let worked: Vec<(String, i64, Option<i64>)> = serde_json::from_str(worked)?;
    let mut calls = BTreeMap::<String, i64>::new();
    for (directory, n, at) in worked {
        if let Some(shown) = of.shown(checkouts, &directory, start, at.or(started)) {
            *calls.entry(shown).or_default() += n;
        }
    }
    // Among equals the first by name.
    let most = calls
        .into_iter()
        .rev()
        .max_by_key(|(_, n)| *n)
        .map(|(shown, _)| shown);
    Ok(most.or_else(|| {
        let start = directory_key(start?);
        states_place(start)
            .then(|| of.shown(checkouts, start, Some(start), started))
            .flatten()
    }))
}

/// How the repository [`primary`] shows is known: `record` when a
/// statement's time covers some of the work there, else `nearest`.
fn repository_basis(
    checkouts: &Checkouts,
    worked: &str,
    start: Option<&str>,
    started: Option<i64>,
) -> std::result::Result<&'static str, serde_json::Error> {
    let Some(shown) = primary(Of::Repository, checkouts, worked, start, started)? else {
        return Ok("unknown");
    };
    let worked: Vec<(String, i64, Option<i64>)> = serde_json::from_str(worked)?;
    let recorded = worked
        .iter()
        .map(|(directory, _, at)| (directory.as_str(), at.or(started)))
        .chain(start.map(|start| (directory_key(start), started)))
        .filter_map(|(directory, at)| checkouts.repository(directory, at))
        .any(|repository| repository.recorded && repository.shown() == shown);
    Ok(if recorded { "record" } else { "nearest" })
}

type Held = Arc<Mutex<Option<(Option<String>, Arc<Checkouts>)>>>;

/// The rows of `revision`, which a statement reads once and passes with
/// every call, so a query over many rows loads them once.
#[allow(unsafe_code)]
fn held(
    ctx: &Context<'_>,
    held: &Held,
    revision: Option<String>,
) -> rusqlite::Result<Arc<Checkouts>> {
    let mut held = polylogue_model::LockExt::locked(&**held);
    if let Some((of, checkouts)) = &*held
        && *of == revision
    {
        return Ok(Arc::clone(checkouts));
    }
    // SAFETY: only synchronous reads on the calling thread, confined to
    // this callback. They must see the statement's pinned transaction.
    let conn = unsafe { ctx.get_connection()? };
    let checkouts = Arc::new(Checkouts::read(&conn).map_err(crate::cancellation::function_error)?);
    *held = Some((revision, Arc::clone(&checkouts)));
    Ok(checkouts)
}

fn refused(error: impl std::fmt::Display) -> rusqlite::Error {
    rusqlite::Error::UserFunctionError(error.to_string().into())
}

/// The functions the fields below are made of; the last argument of each
/// is the revision ([`CURRENT`]).
pub(crate) fn register(conn: &Connection) -> rusqlite::Result<()> {
    const FLAGS: FunctionFlags = FunctionFlags::SQLITE_UTF8;
    let rows = Held::default();
    conn.create_scalar_function("pl_call_span", 4, FLAGS, |ctx| {
        let action: Option<String> = ctx.get(0)?;
        let directory: Option<String> = ctx.get(1)?;
        let path: Option<String> = ctx.get(2)?;
        let command: Option<String> = ctx.get(3)?;
        let places = call_directories(
            action
                .as_deref()
                .and_then(ToolAction::from_name)
                .unwrap_or(ToolAction::Other),
            directory.as_deref(),
            path.as_deref(),
            command.as_deref(),
        )
        .all();
        Ok((!places.is_empty()).then(|| format!("stated{}", serde_json::json!(places))))
    })?;
    conn.create_scalar_function("pl_work_basis", 2, FLAGS, |ctx| {
        let span: Option<String> = ctx.get(0)?;
        let start: Option<String> = ctx.get(1)?;
        Ok(answer(span.as_deref(), start.as_deref())
            .map_or_else(|| "unknown".to_owned(), |(basis, _)| basis))
    })?;
    let own = Held::clone(&rows);
    conn.create_scalar_function("pl_worked_in", 5, FLAGS, move |ctx| {
        let of = Of::parse(&ctx.get::<String>(0)?).map_err(refused)?;
        let span: Option<String> = ctx.get(1)?;
        let start: Option<String> = ctx.get(2)?;
        let Some((_, places)) = answer(span.as_deref(), start.as_deref()) else {
            return Ok(None);
        };
        let checkouts = held(ctx, &own, ctx.get(4)?)?;
        Ok(shared(
            of,
            &checkouts,
            &places,
            start.as_deref(),
            ctx.get(3)?,
        ))
    })?;
    let own = Held::clone(&rows);
    conn.create_scalar_function("pl_works_in", 6, FLAGS, move |ctx| {
        let of = Of::parse(&ctx.get::<String>(0)?).map_err(refused)?;
        let span: Option<String> = ctx.get(1)?;
        let start: Option<String> = ctx.get(2)?;
        let start = start.as_deref();
        let at: Option<i64> = ctx.get(3)?;
        let value: String = ctx.get(4)?;
        let Some((_, places)) = answer(span.as_deref(), start) else {
            return Ok(None);
        };
        let checkouts = held(ctx, &own, ctx.get(5)?)?;
        let mut unknown = false;
        for place in &places {
            match of.named(&checkouts, place, start, at, &value) {
                Some(true) => return Ok(Some(true)),
                Some(false) => {}
                None => unknown = true,
            }
        }
        // A value a listing showed for work shared between several.
        if shared(of, &checkouts, &places, start, at)
            .is_some_and(|shown| shown.to_lowercase() == value.to_lowercase())
        {
            return Ok(Some(true));
        }
        Ok((!unknown).then_some(false))
    })?;
    let own = Held::clone(&rows);
    conn.create_scalar_function("pl_primary_place", 5, FLAGS, move |ctx| {
        let of = Of::parse(&ctx.get::<String>(0)?).map_err(refused)?;
        let worked: String = ctx.get(1)?;
        let start: Option<String> = ctx.get(2)?;
        let checkouts = held(ctx, &own, ctx.get(4)?)?;
        primary(of, &checkouts, &worked, start.as_deref(), ctx.get(3)?).map_err(refused)
    })?;
    let own = Held::clone(&rows);
    conn.create_scalar_function("pl_repository_basis", 4, FLAGS, move |ctx| {
        let worked: String = ctx.get(0)?;
        let start: Option<String> = ctx.get(1)?;
        let checkouts = held(ctx, &own, ctx.get(3)?)?;
        repository_basis(&checkouts, &worked, start.as_deref(), ctx.get(2)?).map_err(refused)
    })?;
    conn.create_scalar_function("pl_session_places", 4, FLAGS, move |ctx| {
        let of = Of::parse(&ctx.get::<String>(0)?).map_err(refused)?;
        let population = Population::parse(&ctx.get::<String>(1)?).map_err(refused)?;
        let value: Option<String> = ctx.get(2)?;
        let checkouts = held(ctx, &rows, ctx.get(3)?)?;
        session_places(ctx, &checkouts, of, population, value.as_deref())
    })
}

#[allow(unsafe_code)]
fn session_places(
    ctx: &Context<'_>,
    checkouts: &Checkouts,
    of: Of,
    population: Population,
    value: Option<&str>,
) -> rusqlite::Result<String> {
    // SAFETY: as in [`held`].
    let conn = unsafe { ctx.get_connection()? };
    let found = sessions(&conn, checkouts, of, population, value)
        .map_err(crate::cancellation::function_error)?;
    serde_json::to_string(&found).map_err(refused)
}

/// The revision the functions take, read once per statement.
const CURRENT: &str = "(SELECT value FROM main.meta WHERE key='places_revision')";

/// The first directory of the session `s`, where it started.
fn start(s: &str) -> String {
    format!("json_extract({s}.cwd_json, '$[0]')")
}

/// The session's repository (`repo`), its key (`key`) or project
/// (`project`): that of most calls that ran or changed files somewhere,
/// else that of its starting directory.
pub(crate) fn session(s: &str, of: &str) -> String {
    format!(
        "pl_primary_place('{of}', {}, {}, {s}.started_at, {CURRENT})",
        worked(s),
        start(s)
    )
}

/// How the repository [`session`] gives is known.
pub(crate) fn session_basis(s: &str) -> String {
    format!(
        "pl_repository_basis({}, {}, {s}.started_at, {CURRENT})",
        worked(s),
        start(s)
    )
}

/// `[[directory, calls, at], …]` of the session's working calls.
fn worked(s: &str) -> String {
    format!(
        "(SELECT json_group_array(json_array(sp.directory, sp.calls, sp.at)) \
         FROM main.session_place sp WHERE sp.session_pk = {s}.pk AND sp.calls > 0)"
    )
}

/// `(pk, value)` of every session and each repository it recorded or
/// worked in.
pub(crate) fn sessions_and(of: &str, population: &str) -> String {
    format!(
        "SELECT found.value ->> 0 AS pk, found.value ->> 1 AS value \
         FROM json_each(pl_session_places('{of}', '{population}', NULL, {CURRENT})) found"
    )
}

/// The sessions a value names, as a set the statement computes once.
pub(crate) fn sessions_named(of: &str, population: &str, value: &str) -> String {
    format!(
        "SELECT found.value ->> 0 FROM json_each(pl_session_places('{of}', '{population}', {value}, {CURRENT})) found"
    )
}

/// The span that covers the message `m`.
fn span(m: &str) -> String {
    format!(
        "(SELECT ws.basis || ws.places FROM main.work_span ws WHERE ws.session_pk = {m}.session_pk \
         AND ws.from_order <= {m}.session_order ORDER BY ws.from_order DESC LIMIT 1)"
    )
}

/// Whether the message is a model's response: only those worked anywhere.
pub(crate) fn is_response(m: &str) -> String {
    format!("({m}.role = 'assistant' AND {m}.written_by = 'model')")
}

pub(crate) fn response_basis(m: &str, s: &str) -> String {
    format!(
        "CASE WHEN {} THEN pl_work_basis({}, {}) END",
        is_response(m),
        span(m),
        start(s)
    )
}

pub(crate) fn response(m: &str, s: &str) -> String {
    format!(
        "CASE WHEN {} THEN pl_worked_in('project', {}, {}, {m}.at, {CURRENT}) END",
        is_response(m),
        span(m),
        start(s)
    )
}

pub(crate) fn response_named(m: &str, s: &str, of: &str, value: &str) -> String {
    format!(
        "CASE WHEN {} THEN pl_works_in('{of}', {}, {}, {m}.at, {value}, {CURRENT}) END",
        is_response(m),
        span(m),
        start(s)
    )
}

/// A call's own directories, else those of the response that made it.
fn call_span(t: &str, m: &str) -> String {
    format!(
        "coalesce(pl_call_span({t}.action, {t}.directory, {t}.path, {t}.command), {})",
        span(m)
    )
}

pub(crate) fn call(t: &str, m: &str, s: &str, of: &str) -> String {
    format!(
        "pl_worked_in('{of}', {}, {}, coalesce({t}.at, {m}.at), {CURRENT})",
        call_span(t, m),
        start(s)
    )
}

pub(crate) fn call_named(t: &str, m: &str, s: &str, of: &str, value: &str) -> String {
    format!(
        "pl_works_in('{of}', {}, {}, coalesce({t}.at, {m}.at), {value}, {CURRENT})",
        call_span(t, m),
        start(s)
    )
}

/// The project the session, or the root of its tree, was started in.
pub(crate) fn started_in(s: &str) -> String {
    format!("coalesce({}, {})", root(s, &|r| started(r)), started(s))
}

/// As [`started_in`], compared with a value.
pub(crate) fn started_in_named(s: &str, of: &str, value: &str) -> String {
    let named = |r: &str| {
        format!(
            "pl_works_in('{of}', 'start[]', {0}, {r}.started_at, {value}, {CURRENT})",
            start(r)
        )
    };
    format!("coalesce({}, {})", root(s, &named), named(s))
}

fn started(s: &str) -> String {
    format!(
        "pl_worked_in('project', 'start[]', {0}, {s}.started_at, {CURRENT})",
        start(s)
    )
}

fn root(s: &str, value: &dyn Fn(&str) -> String) -> String {
    format!(
        "(SELECT {} FROM main.session_lineage sl JOIN main.session sr ON sr.id = sl.root WHERE sl.session_pk = {s}.pk)",
        value("sr")
    )
}

impl Reader<'_> {
    /// The keys of the repositories recorded at `paths` now.
    pub fn repositories_at(&self, paths: &[String]) -> Result<Vec<String>> {
        let checkouts = Checkouts::read(self.conn()?)?;
        let keys: BTreeSet<String> = paths
            .iter()
            .filter_map(|path| {
                Some(
                    checkouts
                        .repository(directory_key(path), None)?
                        .key
                        .to_owned(),
                )
            })
            .collect();
        Ok(keys.into_iter().collect())
    }

    /// The names a note can give what `directories` belong to now: a
    /// repository's name, `owner/name` and remote, else the project's name.
    pub fn names_at(&self, directories: &[String]) -> Result<Vec<String>> {
        let checkouts = Checkouts::read(self.conn()?)?;
        let mut names: Vec<String> = Vec::new();
        for directory in directories {
            let project = checkouts.project(directory_key(directory), None, None);
            names.push(project.shown().to_owned());
            if let Some(repository) = &project.repository
                && !repository.key.starts_with("root:")
            {
                let parts: Vec<&str> = repository.key.rsplitn(3, '/').collect();
                if let [name, owner, _] = parts[..] {
                    names.push(format!("{owner}/{name}"));
                }
                names.push(repository.key.to_owned());
            }
        }
        let mut seen = HashSet::new();
        names.retain(|name| seen.insert(name.clone()));
        Ok(names)
    }

    /// Whether `repo` names the repository recorded at `directory` now.
    pub fn repository_named(&self, directory: &str, repo: &str) -> Result<bool> {
        Ok(Checkouts::read(self.conn()?)?
            .repository(directory_key(directory), None)
            .is_some_and(|repository| repository.named(&repo.to_lowercase())))
    }
}
