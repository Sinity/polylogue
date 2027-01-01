//! Which repository and project a directory belongs to at an instant, and
//! from that what a session, a tool call or a model response worked on.
//!
//! The nearest directory at or above that a statement covers answers, one
//! that holds a checkout before a nearer one a statement of another time
//! only places inside one. A place's project is its repository; without
//! one it is the directory that directly holds main checkouts, else the
//! session's starting directory, else the directory itself, whichever of
//! them is deepest. `tag project:NAME` about a directory (`cwd:PATH`) or a
//! repository (`repo:NAME`) states another: the nearest stated place at or
//! above decides, so one project can have many places, inside a repository
//! or across several. Statements are read with the query and stored nowhere
//! in the index.

use super::{COLUMNS, Stretch};
use crate::session_sql::{
    directories_above, directory_bounds, directory_key, path_range, path_under,
};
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
    /// The directory whose statement answered: the checkout, or the nearest
    /// one known to be inside it.
    at: &'c str,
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

    /// Whether `value` is its key. A root commit says which repository it is
    /// as well when a remote is its key: a caller's scope may hold only that.
    fn has_key(&self, value: &str) -> bool {
        self.key == value
            || value
                .strip_prefix("root:")
                .is_some_and(|root| self.root == Some(root))
    }

    /// Whether `value`, in lower case, names it: its name, `owner/name`, a
    /// remote in any form, or its root commit.
    fn named(&self, value: &str) -> bool {
        let value = value.trim_end_matches('/');
        self.has_key(value)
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
    /// The projects its nearest stated place is in. Several share its work.
    stated: BTreeSet<String>,
}

impl Project<'_> {
    fn names(&self) -> Vec<String> {
        if self.stated.is_empty() {
            vec![self.derived_name().to_owned()]
        } else {
            self.stated.iter().cloned().collect()
        }
    }

    fn derived_name(&self) -> &str {
        self.repository
            .as_ref()
            .and_then(|r| r.name)
            .unwrap_or_else(|| super::directory_name(&self.home).unwrap_or(&self.home))
    }

    /// Whether `value` names the project of `directory`: its repository, an
    /// absolute path at or above it, or the name of a directory at or above
    /// its home. A stated project answers to its own name alone.
    fn named(&self, directory: &str, value: &str) -> bool {
        if value.starts_with('/') {
            return path_under(&self.home, value) || path_under(directory, value);
        }
        let value = value.to_lowercase();
        if !self.stated.is_empty() {
            return self.stated.iter().any(|name| name.to_lowercase() == value);
        }
        self.repository.as_ref().is_some_and(|r| r.named(&value))
            || self
                .home
                .split('/')
                .any(|part| part.to_lowercase() == value)
    }
}

/// The projects stated for places: tags, as `[["cwd:PATH", NAME], …]`.
#[derive(Debug, Default)]
struct StatedProjects {
    directories: BTreeMap<String, BTreeSet<String>>,
    /// Each with the repository name as written, in lower case.
    repositories: Vec<(String, String)>,
}

impl StatedProjects {
    fn parse(tags: &str) -> std::result::Result<Self, serde_json::Error> {
        let mut stated = Self::default();
        for (about, project) in serde_json::from_str::<Vec<(String, String)>>(tags)? {
            if let Some(path) = about.strip_prefix("cwd:") {
                stated
                    .directories
                    .entry(directory_key(path).to_owned())
                    .or_default()
                    .insert(project);
            } else if let Some(repository) = about.strip_prefix("repo:") {
                stated
                    .repositories
                    .push((repository.to_lowercase(), project));
            }
        }
        Ok(stated)
    }

    /// What the nearest stated place at or above `directory` says: the
    /// directories within its checkout, then the repository, then the
    /// directories above. A linked worktree holds the main checkout's
    /// files, so a place stated in one is that place in the other.
    fn of(&self, directory: &str, repository: Option<&InRepository<'_>>) -> BTreeSet<String> {
        if self.directories.is_empty() && self.repositories.is_empty() {
            return BTreeSet::new();
        }
        let nearest = |from: &str, within: Option<&str>| {
            directories_above(from)
                .into_iter()
                .take_while(|path| within.is_none_or(|root| path_under(path, root)))
                .find_map(|path| self.directories.get(path))
                .cloned()
        };
        let Some(repository) = repository else {
            return nearest(directory, None).unwrap_or_default();
        };
        let below = directory.strip_prefix(repository.at).unwrap_or("");
        let in_main = format!("{}{below}", repository.home.trim_end_matches('/'));
        nearest(directory, Some(repository.at))
            .or_else(|| nearest(&in_main, Some(repository.home)))
            .or_else(|| {
                let named: BTreeSet<String> = self
                    .repositories
                    .iter()
                    .filter(|(name, _)| repository.named(name))
                    .map(|(_, project)| project.clone())
                    .collect();
                (!named.is_empty()).then_some(named)
            })
            .or_else(|| nearest(repository.home, None))
            .or_else(|| nearest(repository.at, None))
            .unwrap_or_default()
    }
}

/// What a statement reads places from.
#[derive(Debug, Default)]
struct Places {
    checkouts: Arc<Checkouts>,
    stated: Arc<StatedProjects>,
}

impl Places {
    fn project(&self, directory: &str, start: Option<&str>, at: Option<i64>) -> Project<'_> {
        self.checkouts.project(directory, start, at, &self.stated)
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

    pub(crate) fn trace_directory(
        &self,
        path: String,
        basis: &str,
        at: Option<i64>,
    ) -> polylogue_model::read::TraceStep {
        let place = at.and_then(|time| self.repository(&path, Some(time)));
        polylogue_model::read::TraceStep::Directory {
            repository: place.as_ref().map(|p| p.key.to_owned()),
            checkout: place.as_ref().map(|p| p.at.to_owned()),
            main: place.as_ref().map(|p| p.home.to_owned()),
            covered_by_records: place.is_some_and(|p| p.recorded),
            path,
            basis: basis.into(),
        }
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
            at: path,
            home: stretch.main.as_deref().unwrap_or(path),
            recorded: covers(stretch),
        })
    }

    fn project(
        &self,
        directory: &str,
        start: Option<&str>,
        at: Option<i64>,
        stated: &StatedProjects,
    ) -> Project<'_> {
        if let Some(repository) = self.repository(directory, at) {
            return Project {
                stated: stated.of(directory, Some(&repository)),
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
            stated: stated.of(directory, None),
            repository: None,
            home: home.to_owned(),
        }
    }
}

/// What a condition or a value is about.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Of {
    Repository,
    /// A repository by its key, or the root commit in it.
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

    /// Nothing for an unknown repository; several projects when several are
    /// stated for one place.
    fn shown(
        self,
        places: &Places,
        directory: &str,
        start: Option<&str>,
        at: Option<i64>,
    ) -> Vec<String> {
        let repository = || places.checkouts.repository(directory, at);
        match self {
            Self::Repository => repository()
                .map(|r| r.shown().to_owned())
                .into_iter()
                .collect(),
            Self::Key => repository().map(|r| r.key.to_owned()).into_iter().collect(),
            Self::Project => places.project(directory, start, at).names(),
        }
    }

    /// `None` when nothing says.
    fn named(
        self,
        places: &Places,
        directory: &str,
        start: Option<&str>,
        at: Option<i64>,
        value: &str,
    ) -> Option<bool> {
        let repository = || places.checkouts.repository(directory, at);
        match self {
            Self::Repository => Some(repository()?.named(value)),
            Self::Key => Some(repository()?.has_key(value)),
            Self::Project => Some(places.project(directory, start, at).named(directory, value)),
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
    places: &Places,
    directories: &[String],
    start: Option<&str>,
    at: Option<i64>,
) -> Option<String> {
    let names: BTreeSet<String> = directories
        .iter()
        .flat_map(|directory| of.shown(places, directory, start, at))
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

    /// Directory, session, time and first directory from calls and starts.
    fn sources(self, project: bool, ranged: bool) -> [String; 2] {
        let first = "json_extract(s.cwd_json, '$[0]')";
        let start = if project { first } else { "NULL" };
        let scope = |column| {
            if !ranged {
                "true".to_owned()
            } else {
                path_range(column, ["?1", "?2", "?3"].map(str::to_owned))
            }
        };
        // A dated call already supplies everything repository attribution
        // needs. Only undated calls need the session's start time.
        let join = if project {
            " CROSS JOIN session s ON s.pk=p.session_pk"
        } else {
            ""
        };
        let (at, calls) = match self {
            Self::Named => ("p.at", ""),
            _ if project => ("coalesce(p.at, s.started_at)", " AND p.calls > 0"),
            _ => (
                "coalesce(p.at, (SELECT started_at FROM session WHERE pk=p.session_pk))",
                " AND p.calls > 0",
            ),
        };
        // The work fold carries the last stated directory across turns.
        // Only the first span can therefore fall back to the start, even
        // when later calls name thousands of other places.
        let directories = if matches!(self, Self::Worked) {
            let fallback = "(NOT EXISTS (SELECT 1 FROM session_place p WHERE p.session_pk = s.pk AND p.calls > 0)
                     OR EXISTS (SELECT 1 FROM work_span w WHERE w.session_pk = s.pk AND w.basis = 'start'))";
            if !ranged {
                // session_directory indexes the entries of cwd_json. With
                // no path constraint, read the first entry in session order.
                format!(
                    "SELECT {first}, s.pk, s.started_at, {start} FROM session s
                    WHERE {first} IS NOT NULL AND {fallback}"
                )
            } else {
                format!(
                    "SELECT d.cwd, d.session_pk, s.started_at, {start}
                    FROM session_directory d CROSS JOIN session s ON s.pk=d.session_pk
                    WHERE {} AND {first}=d.cwd AND {fallback}",
                    scope("d.cwd")
                )
            }
        } else if !project && !ranged {
            // Across all repositories the only session fact we need is
            // the start time. Both indexes cover this join, including
            // undated sessions and every stated directory.
            "SELECT d.cwd, d.session_pk, s.started_at, NULL
             FROM session s INDEXED BY session_started
             CROSS JOIN session_directory d ON d.session_pk=s.pk"
                .to_owned()
        } else {
            format!(
                "SELECT d.cwd, d.session_pk, s.started_at, {start}
                FROM session_directory d CROSS JOIN session s ON s.pk=d.session_pk WHERE {}",
                scope("d.cwd")
            )
        };
        [
            format!(
                "SELECT p.directory, p.session_pk, {at}, {start}
                FROM session_place p{join} WHERE {}{calls}",
                scope("p.directory")
            ),
            directories,
        ]
    }
}

/// A condition consumes only distinct session keys. Only a listing or
/// grouping needs each place shown for each session.
#[derive(serde::Serialize)]
#[serde(untagged)]
enum SessionPlaces {
    Named(BTreeSet<i64>),
    All(BTreeSet<(i64, String)>),
}

/// Repository membership can only come from a recorded checkout at or
/// above the directory. Seek these ranges first, then check the actual
/// attribution at the time of each row. Projects can also name other paths.
fn sessions(
    conn: &Connection,
    places: &Places,
    of: Of,
    population: Population,
    value: Option<&str>,
    selected: Option<&[i64]>,
) -> Result<SessionPlaces> {
    let project = of == Of::Project;
    // A named repository can seek to just its checkouts. Across all
    // repositories, read in session order instead of jumping between the
    // directory index and the same session rows for every checkout.
    let range_name = value.filter(|_| !project);
    let ranged = range_name.is_some();
    let roots = if let Some(name) = range_name {
        places.checkouts.ranges(of, name)
    } else {
        vec![Vec::new()]
    };
    let mut sources = population.sources(project, ranged);
    let roots = if let Some(keys) = selected {
        // Restrict both the call and the starting-directory populations
        // before looking up any session or its work spans.
        sources[0].push_str(" AND p.session_pk IN (SELECT value FROM json_each(?1))");
        sources[1].push_str(" AND s.pk IN (SELECT value FROM json_each(?1))");
        vec![vec![serde_json::to_string(keys)?]]
    } else {
        roots
    };
    let mut keys = BTreeSet::new();
    let mut pairs = BTreeSet::new();
    for sql in sources {
        let mut statement = conn.prepare_cached(&sql)?;
        for bounds in &roots {
            let mut rows = statement.query(rusqlite::params_from_iter(bounds))?;
            while let Some(row) = rows.next()? {
                let pk: i64 = row.get(1)?;
                if keys.contains(&pk) {
                    continue;
                }
                let directory: String = row.get(0)?;
                if !states_place(directory_key(&directory)) {
                    continue;
                }
                let at: Option<i64> = row.get(2)?;
                let start: Option<String> = row.get(3)?;
                let start = start.as_deref();
                if let Some(value) = value {
                    if of.named(places, &directory, start, at, value) == Some(true) {
                        keys.insert(pk);
                    }
                } else {
                    for shown in of.shown(places, &directory, start, at) {
                        pairs.insert((pk, shown));
                    }
                }
            }
        }
    }
    Ok(if value.is_some() {
        SessionPlaces::Named(keys)
    } else {
        SessionPlaces::All(pairs)
    })
}

/// Repository comparison uses the same membership as a worked-place
/// query, but needs the keys grouped by session, without a JSON round trip.
pub(crate) fn worked_repositories(
    conn: &Connection,
    checkouts: &Arc<Checkouts>,
    selected: &[i64],
) -> Result<BTreeMap<i64, Vec<String>>> {
    let places = Places {
        checkouts: Arc::clone(checkouts),
        stated: Arc::default(),
    };
    let SessionPlaces::All(pairs) = sessions(
        conn,
        &places,
        Of::Key,
        Population::Worked,
        None,
        Some(selected),
    )?
    else {
        unreachable!("no named filter")
    };
    let mut by_session = BTreeMap::<i64, Vec<String>>::new();
    for (pk, repo) in pairs {
        by_session.entry(pk).or_default().push(repo);
    }
    Ok(by_session)
}

impl Checkouts {
    fn ranges(&self, of: Of, value: &str) -> Vec<Vec<String>> {
        let mut roots = HashSet::new();
        for (path, stretches) in &self.stretches {
            for stretch in stretches {
                let Some(key) = stretch.repository.as_deref() else {
                    continue;
                };
                let repository = InRepository {
                    key,
                    name: stretch.name.as_deref(),
                    root: stretch.root.as_deref(),
                    at: path,
                    home: path,
                    recorded: false,
                };
                if match of {
                    Of::Key => repository.has_key(value),
                    _ => repository.named(value),
                } {
                    roots.insert(path.as_str());
                    break;
                }
            }
        }
        // A nested checkout may supersede its parent at a different time.
        // Visit the range once and let repository() pick the right one.
        roots
            .iter()
            .filter(|path| {
                !directories_above(path)
                    .into_iter()
                    .skip(1)
                    .any(|parent| roots.contains(parent))
            })
            .map(|path| directory_bounds(path).into())
            .collect()
    }
}

/// What most of a session's working calls belong to, from
/// `[[directory, calls, at], …]`; else what its first directory does.
fn primary(
    of: Of,
    places: &Places,
    worked: &str,
    start: Option<&str>,
    started: Option<i64>,
) -> std::result::Result<Option<String>, serde_json::Error> {
    let worked: Vec<(String, i64, Option<i64>)> = serde_json::from_str(worked)?;
    let mut calls = BTreeMap::<String, i64>::new();
    for (directory, n, at) in worked {
        for shown in of.shown(places, &directory, start, at.or(started)) {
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
        if !states_place(start) {
            return None;
        }
        of.shown(places, start, Some(start), started)
            .into_iter()
            .next()
    }))
}

/// How the repository [`primary`] shows is known: `record` when a
/// statement's time covers some of the work there, else `nearest`.
fn repository_basis(
    places: &Places,
    worked: &str,
    start: Option<&str>,
    started: Option<i64>,
) -> std::result::Result<&'static str, serde_json::Error> {
    let Some(shown) = primary(Of::Repository, places, worked, start, started)? else {
        return Ok("unknown");
    };
    let worked: Vec<(String, i64, Option<i64>)> = serde_json::from_str(worked)?;
    let recorded = worked
        .iter()
        .map(|(directory, _, at)| (directory.as_str(), at.or(started)))
        .chain(start.map(|start| (directory_key(start), started)))
        .filter_map(|(directory, at)| places.checkouts.repository(directory, at))
        .any(|repository| repository.recorded && repository.shown() == shown);
    Ok(if recorded { "record" } else { "nearest" })
}

/// The rows a connection read last, with the revision they are of, and the
/// statements with the text they were given in.
#[derive(Debug, Default)]
struct Last {
    checkouts: Option<(Option<String>, Arc<Checkouts>)>,
    stated: Option<(String, Arc<StatedProjects>)>,
}

type Held = Arc<Mutex<Last>>;

/// The rows of the revision in argument `at` and the statements in the one
/// after it. A query passes both with every call and reads each once, so a
/// query over many rows loads them once.
#[allow(unsafe_code)]
fn held(ctx: &Context<'_>, held: &Held, at: usize) -> rusqlite::Result<Places> {
    let revision: Option<String> = ctx.get(at)?;
    let tags: Option<String> = ctx.get(at + 1)?;
    let mut held = polylogue_model::LockExt::locked(&**held);
    let current = held
        .checkouts
        .as_ref()
        .filter(|(of, _)| *of == revision)
        .map(|(_, checkouts)| Arc::clone(checkouts));
    let checkouts = match current {
        Some(checkouts) => checkouts,
        None => {
            // SAFETY: only synchronous reads on the calling thread, confined
            // to this callback. They must see the statement's pinned
            // transaction.
            let conn = unsafe { ctx.get_connection()? };
            let read =
                Arc::new(Checkouts::read(&conn).map_err(crate::cancellation::function_error)?);
            held.checkouts = Some((revision, Arc::clone(&read)));
            read
        }
    };
    let Some(tags) = tags else {
        return Ok(Places {
            checkouts,
            stated: Arc::default(),
        });
    };
    let current = held
        .stated
        .as_ref()
        .filter(|(of, _)| *of == tags)
        .map(|(_, stated)| Arc::clone(stated));
    let stated = match current {
        Some(stated) => stated,
        None => {
            let read = Arc::new(StatedProjects::parse(&tags).map_err(refused)?);
            held.stated = Some((tags, Arc::clone(&read)));
            read
        }
    };
    Ok(Places { checkouts, stated })
}

fn refused(error: impl std::fmt::Display) -> rusqlite::Error {
    rusqlite::Error::UserFunctionError(error.to_string().into())
}

/// The functions the fields below are made of; the last two arguments of
/// those that read places are [`read_from`]'s.
pub(crate) fn register(conn: &Connection) -> rusqlite::Result<()> {
    const FLAGS: FunctionFlags = FunctionFlags::SQLITE_UTF8;
    let rows = Held::default();
    conn.create_scalar_function("pl_message_key", 2, FLAGS, |ctx| {
        Ok(polylogue_model::session_order::Key::message(
            ctx.get_raw(0).as_blob()?,
            ctx.get_raw(1).as_str()?,
        )
        .0)
    })?;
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
    conn.create_scalar_function("pl_worked_in", 6, FLAGS, move |ctx| {
        let of = Of::parse(&ctx.get::<String>(0)?).map_err(refused)?;
        let span: Option<String> = ctx.get(1)?;
        let start: Option<String> = ctx.get(2)?;
        let Some((_, places)) = answer(span.as_deref(), start.as_deref()) else {
            return Ok(None);
        };
        let read = held(ctx, &own, 4)?;
        Ok(shared(of, &read, &places, start.as_deref(), ctx.get(3)?))
    })?;
    let own = Held::clone(&rows);
    conn.create_scalar_function("pl_works_in", 7, FLAGS, move |ctx| {
        let of = Of::parse(&ctx.get::<String>(0)?).map_err(refused)?;
        let span: Option<String> = ctx.get(1)?;
        let start: Option<String> = ctx.get(2)?;
        let start = start.as_deref();
        let at: Option<i64> = ctx.get(3)?;
        let value: String = ctx.get(4)?;
        let Some((_, places)) = answer(span.as_deref(), start) else {
            return Ok(None);
        };
        let read = held(ctx, &own, 5)?;
        let mut unknown = false;
        for place in &places {
            match of.named(&read, place, start, at, &value) {
                Some(true) => return Ok(Some(true)),
                Some(false) => {}
                None => unknown = true,
            }
        }
        // A value a listing showed for work shared between several.
        if shared(of, &read, &places, start, at)
            .is_some_and(|shown| shown.to_lowercase() == value.to_lowercase())
        {
            return Ok(Some(true));
        }
        Ok((!unknown).then_some(false))
    })?;
    let own = Held::clone(&rows);
    conn.create_scalar_function("pl_primary_place", 6, FLAGS, move |ctx| {
        let of = Of::parse(&ctx.get::<String>(0)?).map_err(refused)?;
        let worked: String = ctx.get(1)?;
        let start: Option<String> = ctx.get(2)?;
        let places = held(ctx, &own, 4)?;
        primary(of, &places, &worked, start.as_deref(), ctx.get(3)?).map_err(refused)
    })?;
    let own = Held::clone(&rows);
    conn.create_scalar_function("pl_repository_basis", 5, FLAGS, move |ctx| {
        let worked: String = ctx.get(0)?;
        let start: Option<String> = ctx.get(1)?;
        let places = held(ctx, &own, 3)?;
        repository_basis(&places, &worked, start.as_deref(), ctx.get(2)?).map_err(refused)
    })?;
    conn.create_scalar_function("pl_session_places", 5, FLAGS, move |ctx| {
        let of = Of::parse(&ctx.get::<String>(0)?).map_err(refused)?;
        let population = Population::parse(&ctx.get::<String>(1)?).map_err(refused)?;
        let value: Option<String> = ctx.get(2)?;
        let places = held(ctx, &rows, 3)?;
        session_places(ctx, &places, of, population, value.as_deref())
    })
}

#[allow(unsafe_code)]
fn session_places(
    ctx: &Context<'_>,
    places: &Places,
    of: Of,
    population: Population,
    value: Option<&str>,
) -> rusqlite::Result<String> {
    // SAFETY: as in [`held`].
    let conn = unsafe { ctx.get_connection()? };
    let found = sessions(&conn, places, of, population, value, None)
        .map_err(crate::cancellation::function_error)?;
    serde_json::to_string(&found).map_err(refused)
}

/// The last two arguments of a function that reads places for `of`, each
/// read once per statement: the revision of the `checkout` rows, and the
/// projects stated for places, which only `project` asks for.
fn read_from(of: &str) -> String {
    const REVISION: &str = "(SELECT value FROM main.meta WHERE key='places_revision')";
    if of != "project" {
        return format!("{REVISION}, NULL");
    }
    format!(
        "{REVISION}, (SELECT json_group_array(json_array(place, project)) FROM ( \
           SELECT DISTINCT pl.ref AS place, substr(pt.tag, 9) AS project FROM ( \
             SELECT tn.id, CASE WHEN tn.key IS NULL THEN json_extract(tn.value,'$.value') \
               WHEN json_extract(tn.value,'$.value') IS NULL THEN tn.key \
               ELSE tn.key || ':' || json_extract(tn.value,'$.value') END AS tag \
             FROM authored.annotation tn WHERE tn.kind = 'tag' AND {}) pt \
           JOIN authored.annotation_link pl ON pl.annotation = pt.id AND pl.role = 'about' \
           WHERE pl_lower(substr(pt.tag, 1, 8)) = 'project:' AND length(pt.tag) > 8 \
             AND (pl.ref GLOB 'cwd:*' OR pl.ref GLOB 'repo:*') \
           ORDER BY 1, 2))",
        crate::annotations::sql::current_annotation("tn")
    )
}

/// The first directory of the session `s`, where it started.
fn start(s: &str) -> String {
    format!("json_extract({s}.cwd_json, '$[0]')")
}

/// The session's repository (`repo`), its key (`key`) or project
/// (`project`): that of most calls that ran or changed files somewhere,
/// else that of its starting directory.
pub(crate) fn session(s: &str, of: &str) -> String {
    format!(
        "pl_primary_place('{of}', {}, {}, {s}.started_at, {})",
        worked(s),
        start(s),
        read_from(of)
    )
}

/// How the repository [`session`] gives is known.
pub(crate) fn session_basis(s: &str) -> String {
    format!(
        "pl_repository_basis({}, {}, {s}.started_at, {})",
        worked(s),
        start(s),
        read_from("repo")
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
         FROM json_each(pl_session_places('{of}', '{population}', NULL, {})) found",
        read_from(of)
    )
}

/// The sessions a value names, as a set the statement computes once.
pub(crate) fn sessions_named(of: &str, population: &str, value: &str) -> String {
    format!(
        "SELECT found.value FROM json_each(pl_session_places('{of}', '{population}', {value}, {})) found",
        read_from(of)
    )
}

/// The span that covers the message `m`.
fn span(m: &str) -> String {
    format!(
        "(SELECT ws.basis || ws.places FROM main.work_span ws WHERE ws.session_pk = {m}.session_pk \
         AND ws.from_order <= pl_message_key({m}.session_order, {m}.id) ORDER BY ws.from_order DESC LIMIT 1)"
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
        "CASE WHEN {} THEN pl_worked_in('project', {}, {}, {m}.at, {}) END",
        is_response(m),
        span(m),
        start(s),
        read_from("project")
    )
}

pub(crate) fn response_named(m: &str, s: &str, of: &str, value: &str) -> String {
    format!(
        "CASE WHEN {} THEN pl_works_in('{of}', {}, {}, {m}.at, {value}, {}) END",
        is_response(m),
        span(m),
        start(s),
        read_from(of)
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
        "pl_worked_in('{of}', {}, {}, coalesce({t}.at, {m}.at), {})",
        call_span(t, m),
        start(s),
        read_from(of)
    )
}

pub(crate) fn call_named(t: &str, m: &str, s: &str, of: &str, value: &str) -> String {
    format!(
        "pl_works_in('{of}', {}, {}, coalesce({t}.at, {m}.at), {value}, {})",
        call_span(t, m),
        start(s),
        read_from(of)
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
            "pl_works_in('{of}', 'start[]', {0}, {r}.started_at, {value}, {1})",
            start(r),
            read_from(of)
        )
    };
    format!("coalesce({}, {})", root(s, &named), named(s))
}

fn started(s: &str) -> String {
    format!(
        "pl_worked_in('project', 'start[]', {0}, {s}.started_at, {1})",
        start(s),
        read_from("project")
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
    /// repository's name, `owner/name` and remote, else the directory's own
    /// name, which a checkout has before any lookup recorded it.
    pub fn names_at(&self, directories: &[String]) -> Result<Vec<String>> {
        let checkouts = Checkouts::read(self.conn()?)?;
        let no_statements = StatedProjects::default();
        let mut names: Vec<String> = Vec::new();
        for directory in directories {
            // Notes are filed by repository and directory, not by a project
            // that several of them make up.
            let project = checkouts.project(directory_key(directory), None, None, &no_statements);
            names.push(if project.repository.is_some() {
                project.derived_name().to_owned()
            } else {
                super::directory_name(directory)
                    .unwrap_or(directory)
                    .to_owned()
            });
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
