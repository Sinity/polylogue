//! What directories were over time (docs/measures.md, working directories
//! and repository). Sources state it: Polylogue's own lookups, and a
//! harness's record of the checkout it ran in. This module stores the
//! statements and composes them, per directory, into the disjoint stretches
//! of `checkout`: a function of the statements present, whatever order they
//! arrived in. [`attribution`] answers from those rows which repository and
//! project a directory belongs to at an instant; no session's rows change
//! when a statement arrives.
//!
//! The rules for one directory:
//! - statements that agree (the same remote, or a shared root commit) join
//!   into one stretch, from the first to the last;
//! - before the first stretch and after the last, the nearest answers;
//! - between two that disagree nothing is known;
//! - a record that a session was in some checkout, without saying which
//!   repository's, carries the repository known on one side of it as far as
//!   that record, when the other side is no repository;
//! - a directory found outside any checkout says so of each one above it;
//! - statements without a time count only while no statement has one, and
//!   then only when they agree.

use crate::session_sql::{directories_above, directory_bounds, directory_key};
use crate::{Result, StoreError};
use polylogue_model::{DirectoryStatement, DirectoryWas, RepositoryIdentity, Session};
use rusqlite::{Connection, OptionalExtension, params};
use std::collections::BTreeSet;

pub(crate) mod attribution;

/// Moves whenever a `checkout` row changes, so a connection knows whether
/// the rows it holds are current.
pub(crate) const REVISION: &str = "places_revision";

/// Stores a statement of the chain `(input_pk, chain)` after those it made
/// before, extending the last one of the directory when it says the same.
pub(crate) fn state(
    tx: &Connection,
    statement: &DirectoryStatement,
    (input_pk, chain): (i64, i64),
    touched: &mut BTreeSet<String>,
) -> Result<()> {
    let path = directory_key(&statement.path);
    let row = Stated::of(&statement.was);
    let at = statement.at.map(|at| at.unix_ms());
    let until = statement
        .until
        .map(|at| at.unix_ms())
        .filter(|_| at.is_some());
    touched.insert(path.to_owned());
    let last: Option<(i64, Stated, Option<i64>)> = tx
        .prepare_cached(
            "SELECT position, was, repository, remote, root, main, from_at
             FROM directory_statement WHERE path = ?1 AND input_pk = ?2 AND chain = ?3 AND session_id = ''
             ORDER BY position DESC LIMIT 1",
        )?
        .query_row(params![path, input_pk, chain], |r| {
            Ok((r.get(0)?, Stated::read(r, 1)?, r.get(6)?))
        })
        .optional()?;
    if let Some((position, said, from)) = last
        && said == row
        && from.is_some() == at.is_some()
    {
        if let Some(at) = at {
            tx.prepare_cached(
                "UPDATE directory_statement SET
                    until_at = max(from_at, coalesce(until_at, from_at), ?4),
                    from_at = min(from_at, ?5)
                 WHERE input_pk = ?1 AND chain = ?2 AND session_id = '' AND position = ?3",
            )?
            .execute(params![
                input_pk,
                chain,
                position,
                until.unwrap_or(at).max(at),
                at
            ])?;
        }
        return Ok(());
    }
    let position: i64 = tx
        .prepare_cached(
            "SELECT coalesce(max(position) + 1, 0) FROM directory_statement
             WHERE input_pk = ?1 AND chain = ?2 AND session_id = ''",
        )?
        .query_row(params![input_pk, chain], |r| r.get(0))?;
    insert(tx, (input_pk, chain), "", position, path, (at, until), &row)
}

/// The statement a session's own facts make: its first directory was in the
/// repository they name when it started. A chain's facts are merged as its
/// steps arrive, so the statement is replaced when they change.
pub(crate) fn state_session(
    tx: &Connection,
    before: Option<&Session>,
    session: &Session,
    (input_pk, chain): (i64, i64),
    touched: &mut BTreeSet<String>,
) -> Result<()> {
    fn stated(session: &Session) -> Option<(&str, &str, Option<i64>)> {
        let at = session
            .started
            .filter(|_| session.started_quality == polylogue_model::TimeQuality::Intrinsic);
        Some((
            directory_key(session.cwd.first()?),
            session.repo.as_deref()?,
            at.map(|at| at.unix_ms()),
        ))
    }
    let now = stated(session);
    let before = before.and_then(stated);
    if before == now {
        return Ok(());
    }
    let id = session.id.to_string();
    if let Some((path, ..)) = before {
        touched.insert(path.to_owned());
        tx.prepare_cached(
            "DELETE FROM directory_statement WHERE input_pk = ?1 AND chain = ?2 AND session_id = ?3",
        )?
        .execute(params![input_pk, chain, id])?;
    }
    if let Some((path, repo, at)) = now {
        touched.insert(path.to_owned());
        let row = Stated::of(&DirectoryWas::Inside {
            repository: RepositoryIdentity::of_remote(repo),
            main: None,
        });
        insert(tx, (input_pk, chain), &id, 0, path, (at, None), &row)?;
    }
    Ok(())
}

fn insert(
    tx: &Connection,
    (input_pk, chain): (i64, i64),
    session: &str,
    position: i64,
    path: &str,
    (at, until): (Option<i64>, Option<i64>),
    row: &Stated,
) -> Result<()> {
    tx.prepare_cached(
        "INSERT INTO directory_statement(input_pk, chain, session_id, position, path, from_at, until_at,
             was, repository, remote, root, main)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
    )?
    .execute(params![
        input_pk,
        chain,
        session,
        position,
        path,
        at,
        until,
        row.was,
        row.repository,
        row.remote,
        row.root,
        row.main
    ])?;
    Ok(())
}

/// What a stored statement says, apart from where and when.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Stated {
    was: String,
    repository: Option<String>,
    remote: Option<String>,
    root: Option<String>,
    main: Option<String>,
}

impl Stated {
    fn of(was: &DirectoryWas) -> Self {
        let (name, repository, main) = match was {
            DirectoryWas::Checkout { repository, main } => {
                ("checkout", Some(repository), main.as_deref())
            }
            DirectoryWas::Inside { repository, main } => {
                ("inside", Some(repository), main.as_deref())
            }
            DirectoryWas::Outside => ("outside", None, None),
        };
        Self {
            was: name.into(),
            repository: repository.and_then(RepositoryIdentity::key),
            remote: repository.and_then(|r| r.remote.clone()),
            root: repository.and_then(|r| r.root().map(str::to_owned)),
            main: main.map(|main| directory_key(main).to_owned()),
        }
    }

    fn read(r: &rusqlite::Row<'_>, from: usize) -> rusqlite::Result<Self> {
        Ok(Self {
            was: r.get(from)?,
            repository: r.get(from + 1)?,
            remote: r.get(from + 2)?,
            root: r.get(from + 3)?,
            main: r.get(from + 4)?,
        })
    }

    /// In a checkout of a repository the source does not name.
    fn unnamed(&self) -> bool {
        self.was == "inside" && self.repository.is_none()
    }

    fn agrees(&self, other: &Self) -> bool {
        self.repository == other.repository || (self.root.is_some() && self.root == other.root)
    }
}

/// One stretch of a directory's time, as its `checkout` row.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Stretch {
    /// `None` reaches back for ever.
    pub from: Option<i64>,
    /// Exclusive; `None` reaches on for ever.
    pub until: Option<i64>,
    pub repository: Option<String>,
    pub name: Option<String>,
    pub root: Option<String>,
    pub main: Option<String>,
    pub holds_git: bool,
    pub holder: Option<String>,
    /// The first and last instant a statement gives.
    pub recorded: Option<(i64, i64)>,
}

const COLUMNS: &str =
    "from_at, until_at, repository, name, root, main, holds_git, holder, record_from, record_until";

impl Stretch {
    fn read(r: &rusqlite::Row<'_>, from: usize) -> rusqlite::Result<Self> {
        Ok(Self {
            from: r.get(from)?,
            until: r.get(from + 1)?,
            repository: r.get(from + 2)?,
            name: r.get(from + 3)?,
            root: r.get(from + 4)?,
            main: r.get(from + 5)?,
            holds_git: r.get(from + 6)?,
            holder: r.get(from + 7)?,
            recorded: r
                .get::<_, Option<i64>>(from + 8)?
                .zip(r.get::<_, Option<i64>>(from + 9)?),
        })
    }
}

/// Composes again the directories whose statements changed, and those above
/// them: a directory outside any checkout answers for each one above it.
pub(crate) fn compose(tx: &Connection, changed: &BTreeSet<String>) -> Result<()> {
    let mut paths: BTreeSet<&str> = BTreeSet::new();
    for path in changed {
        paths.extend(directories_above(path));
        paths.insert(path);
    }
    let mut moved = false;
    for path in paths {
        moved |= compose_one(tx, path)?;
    }
    if moved {
        move_revision(tx)?;
    }
    Ok(())
}

/// Composes every directory a statement names, for a recreated group.
pub(crate) fn compose_all(tx: &Connection) -> Result<u64> {
    let paths: Vec<String> = tx
        .prepare("SELECT DISTINCT path FROM directory_statement WHERE repository IS NOT NULL")?
        .query_map([], |r| r.get(0))?
        .collect::<rusqlite::Result<_>>()?;
    tx.execute("DELETE FROM checkout", [])?;
    for path in &paths {
        compose_one(tx, path)?;
    }
    move_revision(tx)?;
    Ok(paths.len() as u64)
}

fn move_revision(tx: &Connection) -> Result<()> {
    let revision: i64 = match crate::meta_get(tx, REVISION)? {
        Some(text) => text
            .parse()
            .map_err(|e| StoreError::stored_data(format!("{REVISION}: {e}")))?,
        None => 0,
    };
    crate::meta_set(tx, REVISION, (revision + 1).to_string())
}

/// Whether the directory's rows changed.
fn compose_one(tx: &Connection, path: &str) -> Result<bool> {
    let stored = stretches(tx, path)?;
    let [_, first, end] = directory_bounds(path);
    let statements: Vec<Statement> = tx
        .prepare_cached(
            "SELECT was, repository, remote, root, main, from_at, until_at FROM directory_statement
             WHERE path = ?1 AND (repository IS NOT NULL OR was IN ('inside', 'outside'))
             UNION ALL
             SELECT was, repository, remote, root, main, from_at, until_at FROM directory_statement
             WHERE was = 'outside' AND path >= ?2 AND path < ?3 AND path <> ?1",
        )?
        .query_map(params![path, first, end], |r| {
            Ok(Statement {
                said: Stated::read(r, 0)?,
                from: r.get(5)?,
                until: r.get(6)?,
            })
        })?
        .collect::<rusqlite::Result<_>>()?;
    let composed = composed(path, statements);
    if composed == stored {
        return Ok(false);
    }
    tx.prepare_cached("DELETE FROM checkout WHERE path = ?1")?
        .execute([path])?;
    let mut insert = tx.prepare_cached(&format!(
        "INSERT INTO checkout(path, ordinal, {COLUMNS})
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)"
    ))?;
    for (ordinal, s) in composed.iter().enumerate() {
        insert.execute(params![
            path,
            ordinal as i64,
            s.from,
            s.until,
            s.repository,
            s.name,
            s.root,
            s.main,
            s.holds_git,
            s.holder,
            s.recorded.map(|r| r.0),
            s.recorded.map(|r| r.1)
        ])?;
    }
    Ok(true)
}

fn stretches(conn: &Connection, path: &str) -> Result<Vec<Stretch>> {
    Ok(conn
        .prepare_cached(&format!(
            "SELECT {COLUMNS} FROM checkout WHERE path = ?1 ORDER BY ordinal"
        ))?
        .query_map([path], |r| Stretch::read(r, 0))?
        .collect::<rusqlite::Result<_>>()?)
}

#[derive(Debug, Clone)]
struct Statement {
    said: Stated,
    from: Option<i64>,
    until: Option<i64>,
}

/// The stretches of `path` from every statement that bears on it: at the
/// path itself, or of a directory below it found outside any checkout.
fn composed(path: &str, mut statements: Vec<Statement>) -> Vec<Stretch> {
    let names = |s: &Statement| s.said.repository.is_some();
    if !statements.iter().any(names) {
        return Vec::new();
    }
    if !statements.iter().any(|s| names(s) && s.from.is_some()) {
        statements.retain(names);
        // Without times nothing says which of two answers came later.
        statements.sort_by(|a, b| a.said.cmp(&b.said));
        let agree = statements.windows(2).all(|w| w[0].said.agrees(&w[1].said));
        return vec![if agree {
            stretch(path, &statements)
        } else {
            Stretch::default()
        }];
    }
    statements.retain(|s| s.from.is_some());
    let (unnamed, mut statements): (Vec<_>, Vec<_>) =
        statements.into_iter().partition(|s| s.said.unnamed());
    // The content after the times: the order must not depend on arrival.
    statements.sort_by(|a, b| (a.from, a.until, &a.said).cmp(&(b.from, b.until, &b.said)));
    let mut runs: Vec<Vec<Statement>> = Vec::new();
    for statement in statements {
        match runs.last_mut() {
            Some(run)
                if run
                    .iter()
                    .any(|earlier| earlier.said.agrees(&statement.said)) =>
            {
                run.push(statement);
            }
            _ => runs.push(vec![statement]),
        }
    }
    let mut runs: Vec<Run> = runs.into_iter().map(|run| Run::of(path, &run)).collect();
    for statement in &unnamed {
        carry(&mut runs, statement);
    }
    let mut stretches: Vec<Stretch> = Vec::new();
    let mut runs = runs.into_iter().peekable();
    while let Some(Run {
        mut one,
        from,
        last,
    }) = runs.next()
    {
        if !stretches.is_empty() {
            one.from = Some(from);
        }
        if let Some(next) = runs.peek() {
            let next = next.from;
            // Where two overlap the later statement stands.
            let end = (last + 1).min(next);
            one.until = Some(end);
            one.recorded = one.recorded.map(|(from, until)| (from, until.min(end - 1)));
            let gap = (end < next).then(|| Stretch {
                from: Some(end),
                until: Some(next),
                ..Stretch::default()
            });
            // Two statements of one instant leave the earlier no time.
            if stretches.is_empty() || from < end {
                stretches.push(one);
            }
            stretches.extend(gap);
        } else {
            stretches.push(one);
        }
    }
    stretches
}

/// Statements that agree, and the time they answer for.
struct Run {
    one: Stretch,
    from: i64,
    last: i64,
}

impl Run {
    fn of(path: &str, statements: &[Statement]) -> Self {
        let one = stretch(path, statements);
        let (from, last) = one.recorded.expect("a dated run");
        Self { one, from, last }
    }
}

/// Extends the repository known on one side of `unnamed` to the time of that
/// record. With a repository on both sides nothing says which it was, and
/// with none beyond it the nearest answers already.
fn carry(runs: &mut [Run], unnamed: &Statement) {
    let Some(from) = unnamed.from else {
        return;
    };
    let next = runs.partition_point(|run| run.from <= from);
    let Some(earlier) = next.checked_sub(1) else {
        return;
    };
    if next == runs.len() {
        return;
    }
    let known = |run: &Run| run.one.repository.is_some();
    match (known(&runs[earlier]), known(&runs[next])) {
        (true, false) => {
            let until = unnamed.until.unwrap_or(from);
            runs[earlier].last = runs[earlier].last.max(until);
        }
        (false, true) if runs[earlier].last < from => runs[next].from = from,
        _ => {}
    }
}

/// What a directory is called where no remote names it: its own name, or for
/// `PROJECT/repo` that of the directory above, which says what it is.
fn directory_name(directory: &str) -> Option<&str> {
    let mut parts = directory.rsplit('/').filter(|part| !part.is_empty());
    match parts.next()? {
        "repo" => parts.next().or(Some("repo")),
        name => Some(name),
    }
}

/// What statements that agree say together, over all time.
fn stretch(path: &str, run: &[Statement]) -> Stretch {
    let latest = |pick: fn(&Stated) -> Option<&String>| {
        run.iter().rev().find_map(|s| pick(&s.said).cloned())
    };
    let holds_git = run.iter().any(|s| s.said.was == "checkout");
    let main = latest(|s| s.main.as_ref());
    let remote = latest(|s| s.remote.as_ref());
    let repository = run
        .iter()
        .rev()
        .find(|s| s.said.remote.is_some())
        .or(run.last())
        .and_then(|s| s.said.repository.clone());
    let name = remote
        .as_deref()
        .and_then(|remote| {
            let remote = remote.trim_end_matches('/');
            let remote = remote.strip_suffix(".git").unwrap_or(remote);
            remote.rsplit(['/', ':']).next()
        })
        .filter(|name| !name.is_empty())
        .map(str::to_owned)
        .or_else(|| {
            let home = main.as_deref().or(holds_git.then_some(path))?;
            directory_name(home).map(str::to_owned)
        });
    let from = run.iter().filter_map(|s| s.from).min();
    let until = run.iter().filter_map(|s| s.until.or(s.from)).max();
    Stretch {
        from: None,
        until: None,
        name: name.filter(|_| repository.is_some()),
        root: latest(|s| s.root.as_ref()),
        // The directory that holds a repository's main checkout is where
        // the files beside it are kept.
        holder: (holds_git && main.is_none())
            .then(|| {
                directories_above(path)
                    .get(1)
                    .map(|above| (*above).to_owned())
            })
            .flatten(),
        repository,
        main,
        holds_git,
        recorded: from.zip(until),
    }
}

#[cfg(test)]
mod tests;
