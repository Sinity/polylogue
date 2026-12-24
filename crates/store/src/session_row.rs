//! The one mapping between the model's [`Session`] and its `session` row,
//! both ways. The session summary writes a session's merged facts through it,
//! and reads and exports read them back through it, so a `Session` field
//! is stored and read in one place.

use crate::Result;
use crate::cell::Cell;
use crate::row::Columns;
use polylogue_model::{Session, SessionId, SessionKind, Title, TitleSource};
use rusqlite::{Connection, Row, params_from_iter};

/// The session facts a header and a full session record share, of a row of
/// `session`.
pub(crate) const HEADER_COLUMNS: &str = "kind, title, title_source, cwd_json, branch, harness_version, started_time, mode, git_commit, model_provider";

/// The columns that hold a session's facts, in the order of [`cells`].
pub(crate) const COLUMNS: [&str; 15] = [
    "kind",
    "title",
    "title_source",
    "cwd_json",
    "cwd",
    "branch",
    "harness_version",
    "started_at",
    "mode",
    "git_commit",
    "model_provider",
    "instructions",
    "started_time",
    "started_until",
    "started_precision",
];

/// `s`'s facts as its row stores them; `cwd` is the last directory.
pub(crate) fn cells(s: &Session) -> Result<[Cell; COLUMNS.len()]> {
    let started = crate::encoding::TimeColumns::of(s.started, s.time_accuracy());
    Ok([
        s.kind.as_str().into(),
        s.title.as_ref().map(|t| t.text.as_str()).into(),
        s.title.as_ref().map(|t| t.source.as_str()).into(),
        serde_json::to_string(&s.cwd)?.into(),
        s.cwd.last().cloned().into(),
        s.git_branch.clone().into(),
        s.tool_version.clone().into(),
        started.at.into(),
        s.mode.clone().into(),
        s.git_commit.clone().into(),
        s.model_provider.clone().into(),
        s.instructions.clone().into(),
        crate::encoding::time_bytes(s.started, s.time_accuracy())?.into(),
        started.until.into(),
        started.precision_name().into(),
    ])
}

/// Writes `s`'s facts into the row `pk`.
pub(crate) fn write(conn: &Connection, pk: i64, s: &Session) -> Result<()> {
    conn.prepare_cached(&format!(
        "UPDATE session SET {} = ? WHERE pk = ?",
        COLUMNS.join(" = ?, ")
    ))?
    .execute(params_from_iter(cells(s)?.into_iter().chain([pk.into()])))?;
    Ok(())
}

/// The full session record adds the archived instructions after [`HEADER_COLUMNS`].
pub(crate) fn read(id: SessionId, r: &Row<'_>) -> rusqlite::Result<Session> {
    let mut s = read_header(id, r)?;
    s.instructions = r.get(10)?;
    Ok(s)
}

/// A header never loads the potentially large instructions of the source record.
pub(crate) fn read_header(id: SessionId, r: &Row<'_>) -> rusqlite::Result<Session> {
    let mut s = Session::new(id, r.name::<SessionKind>(0)?);
    // A title and its source are one fact: the row has both or neither.
    s.title = match (
        r.get::<_, Option<String>>(1)?,
        r.optional_name::<TitleSource>(2)?,
    ) {
        (Some(text), Some(source)) => Some(Title { text, source }),
        (None, None) => None,
        _ => {
            return Err(rusqlite::Error::FromSqlConversionFailure(
                1,
                rusqlite::types::Type::Text,
                "a session title without its source, or a source without a title".into(),
            ));
        }
    };
    s.cwd = r
        .get::<_, Option<String>>(3)?
        .map(|c| serde_json::from_str(&c).map_err(|e| unreadable_json(3, e)))
        .transpose()?
        .unwrap_or_default();
    s.git_branch = r.get(4)?;
    s.tool_version = r.get(5)?;
    let (at, accuracy) = crate::encoding::read_time(r, 6)?;
    s.started = at;
    s.started_quality = accuracy.quality;
    s.started_precision = accuracy.precision;
    s.started_until = accuracy.until;
    s.mode = r.get(7)?;
    s.git_commit = r.get(8)?;
    s.model_provider = r.get(9)?;
    Ok(s)
}

fn unreadable_json(column: usize, error: serde_json::Error) -> rusqlite::Error {
    rusqlite::Error::FromSqlConversionFailure(column, rusqlite::types::Type::Text, Box::new(error))
}

mod remove;
pub(crate) use remove::remove;
