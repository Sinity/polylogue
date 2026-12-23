//! The one mapping between the model's [`Session`] and its `session` row,
//! both ways. The session summary writes a session's merged facts through it,
//! and reads and exports read them back through it, so a `Session` field
//! is stored and read in one place.

use crate::Result;
use crate::row::Columns;
use polylogue_model::{Session, SessionId, SessionKind, Title, TitleSource};
use rusqlite::{Connection, Row, params};

/// The session facts a header and a full session record share, of a row of
/// `session`; its repository is the one it mostly worked in.
pub(crate) fn header_columns() -> String {
    format!(
        "kind, title, title_source, cwd_json, branch, {}, harness_version, started_time, mode, git_commit, model_provider",
        crate::places::attribution::session("session", "repo")
    )
}

/// Writes `s`'s facts into the row `pk`; `cwd` is the last directory.
pub(crate) fn write(conn: &Connection, pk: i64, s: &Session) -> Result<()> {
    let started = crate::encoding::TimeColumns::of(s.started, s.time_accuracy());
    conn.prepare_cached(
        "UPDATE session SET kind = ?2, title = ?3, title_source = ?4, cwd_json = ?5, cwd = ?6,
             branch = ?7, harness_version = ?8, started_at = ?9, mode = ?10, git_commit = ?11, model_provider = ?12, instructions = ?13, started_time = ?14,
             started_until = ?15, started_precision = ?16
         WHERE pk = ?1",
    )?
    .execute(params![
        pk,
        s.kind.as_str(),
        s.title.as_ref().map(|t| t.text.as_str()),
        s.title.as_ref().map(|t| t.source.as_str()),
        serde_json::to_string(&s.cwd)?,
        s.cwd.last(),
        s.git_branch,
        s.tool_version,
        started.at,
        s.mode,
        s.git_commit,
        s.model_provider,
        s.instructions,
        crate::encoding::time_bytes(s.started,s.time_accuracy())?,
        started.until,
        started.precision_name(),
    ])?;
    Ok(())
}

/// The full session record adds the archived instructions after [`header_columns`].
pub(crate) fn read(id: SessionId, r: &Row<'_>) -> rusqlite::Result<Session> {
    let mut s = read_header(id, r)?;
    s.instructions = r.get(11)?;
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
    s.repo = r.get(5)?;
    s.tool_version = r.get(6)?;
    let (at, accuracy) = crate::encoding::read_time(r, 7)?;
    s.started = at;
    s.started_quality = accuracy.quality;
    s.started_precision = accuracy.precision;
    s.started_until = accuracy.until;
    s.mode = r.get(8)?;
    s.git_commit = r.get(9)?;
    s.model_provider = r.get(10)?;
    Ok(s)
}

fn unreadable_json(column: usize, error: serde_json::Error) -> rusqlite::Error {
    rusqlite::Error::FromSqlConversionFailure(column, rusqlite::types::Type::Text, Box::new(error))
}

mod remove;
pub(crate) use remove::remove;
