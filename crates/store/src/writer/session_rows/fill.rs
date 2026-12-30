//! Composing everything the stored statements give, for the end of a fill
//! that only stored them ([`crate::summary::unread_fill`]). The statements
//! no longer change, so each range of them is resolved on any connection,
//! and the writer writes what it gives as it writes an update's rows. A
//! range composed before, or composed by an update since, writes nothing.

use super::events::ResolvedEvent;
use super::messages::ResolvedMessage;
use super::*;

/// Statements resolved together.
const RANGE: i64 = if cfg!(test) { 3 } else { 2_048 };

/// The ranges of keys of the statement table `table` after `composed`.
pub(in crate::writer) fn ranges(
    conn: &Connection,
    table: &str,
    composed: i64,
) -> Result<impl Iterator<Item = (i64, i64)> + use<>> {
    let last: i64 = conn.scalar(&format!("SELECT coalesce(max(pk),0) FROM {table}"), [])?;
    Ok((composed..last)
        .step_by(RANGE as usize)
        .map(move |after| (after + 1, last.min(after + RANGE))))
}

/// What a range of statements gives, resolved and ready to write.
pub(in crate::writer) struct Resolved<T> {
    /// The length of the range, in keys.
    pub statements: i64,
    rows: Vec<T>,
}

pub(in crate::writer) fn resolve_messages(
    conn: &Connection,
    range: (i64, i64),
) -> Result<Resolved<ResolvedMessage>> {
    Ok(Resolved {
        statements: range.1 - range.0 + 1,
        rows: Reducer::new(conn, false).resolve_range(range)?,
    })
}

/// Every message must be composed: an event is placed by the message it follows.
pub(in crate::writer) fn resolve_events(
    conn: &Connection,
    range: (i64, i64),
) -> Result<Resolved<ResolvedEvent>> {
    Ok(Resolved {
        statements: range.1 - range.0 + 1,
        rows: Reducer::new(conn, false).resolve_event_range(range)?,
    })
}

/// Names each event statement as its session's aliases have it shown, which
/// an update does for the statements it brings.
pub(in crate::writer) fn name_events(context: &Context<'_>) -> Result<()> {
    // With all bindings present, every affected stated name is either
    // an alias or the session it names. A contested alias names itself.
    FillStep::new(context).each(
        "SELECT alias FROM session_binding UNION SELECT session_id FROM session_binding",
        |work, row| work.name_session_events(&row.get::<_, String>(0)?, None),
    )
}

/// Shows the hook statements without an ID as the events that statements
/// with one, a page of them after the row `after`, record. Returns the
/// page's last row; naming a page again changes nothing.
pub(in crate::writer) fn name_events_without_id(
    context: &Context<'_>,
    after: i64,
) -> Result<Option<i64>> {
    CompositionWork::new(context).name_page_without_id(after)
}

/// One transaction's part of the composition.
pub(in crate::writer) struct FillStep<'a, 'c>(CompositionWork<'a, 'c>);

impl<'a, 'c> FillStep<'a, 'c> {
    pub(in crate::writer) fn new(context: &'a Context<'c>) -> Self {
        Self(CompositionWork::new(context))
    }

    pub(in crate::writer) fn messages(
        &mut self,
        resolved: Resolved<ResolvedMessage>,
    ) -> Result<()> {
        let work = &mut self.0;
        let mut fresh = Vec::with_capacity(resolved.rows.len());
        for message in resolved.rows {
            match work.shown_rows(&message.shown)? {
                Ok(rows) => {
                    work.write_message(message, rows, &mut fresh)?;
                }
                Err(origin) => work.displaced.push(origin),
            }
        }
        work.insert_page(&mut fresh)
    }

    pub(in crate::writer) fn events(
        &mut self,
        resolved: Resolved<ResolvedEvent>,
        existing: bool,
    ) -> Result<()> {
        self.0.write_events(resolved.rows, existing)
    }

    /// Composes what the step's rows reach: messages they displaced, the
    /// calls they make or answer and the events that follow them.
    pub(in crate::writer) fn finish(mut self) -> Result<u64> {
        let work = &mut self.0;
        let displaced = std::mem::take(&mut work.displaced);
        work.compose_messages(displaced)?;
        work.pair_calls(BTreeSet::new())?;
        work.compose_events(BTreeSet::new(), BTreeMap::new())?;
        parses::remove_released_texts(work.context.tx, &work.released_texts)?;
        super::super::facts::messages_composed(work.composed);
        Ok(work.written)
    }

    /// One page of the frozen names, with the last key recorded alongside
    /// its effects. Later batches already compose their own changes, so a
    /// restart can rebuild the remaining list even if names have gone.
    pub(in crate::writer) fn settle(&mut self, after: &str) -> Result<Option<String>> {
        let work = &mut self.0;
        let tx = work.tx();
        let mut keys = tx.prepare_cached(
            "SELECT name FROM temp.fill_names WHERE name>?1 ORDER BY name LIMIT ?2",
        )?;
        let mut rows = keys.query(params![after, RANGE + 1])?;
        let mut last = String::new();
        for _ in 0..RANGE {
            let Some(row) = rows.next()? else {
                return Ok(None);
            };
            last = row.get(0)?;
            crate::fault::check("write.fill_name", &last)?;
            if let Some(key) = last.strip_prefix(LINK) {
                work.compose_relation(serde_json::from_str(key)?)?;
            } else if let Some(id) = last.strip_prefix(DOCUMENT) {
                work.compose_document(id)?;
            } else if let Some(id) = last.strip_prefix(SESSION) {
                work.settle_session(id)?;
            } else {
                return Err(StoreError::Internal("unexpected fill key".into()));
            }
        }
        Ok(rows.next()?.map(|_| last))
    }

    /// The distinct keys can spill to SQLite's temporary files. Keep only
    /// one range of lookups in the reducer, in the same writer transaction.
    fn each(
        &mut self,
        sql: &str,
        mut write: impl FnMut(&mut CompositionWork<'a, 'c>, &rusqlite::Row<'_>) -> Result<()>,
    ) -> Result<()> {
        let work = &mut self.0;
        let tx = work.tx();
        let mut statement = tx.prepare(sql)?;
        let mut keys = statement.query([])?;
        let mut left = RANGE;
        while let Some(row) = keys.next()? {
            if left == 0 {
                work.reducer = Reducer::new(tx, work.context.changes.records_rows());
                work.sessions.clear();
                left = RANGE;
            }
            write(work, row)?;
            left -= 1;
        }
        Ok(())
    }
}

// The prefixes set the phase order. Link identity includes the nullable
// reason, so use the complete tuple rather than a separator inside a name.
const LINK: &str = "1:";
const DOCUMENT: &str = "2:";
const SESSION: &str = "3:";

/// Settlement can insert and remove sessions. Freeze the same population
/// as a single pass, including unbound names whose old rows may go. Keep
/// it in SQLite's temporary files, never a cursor across writer commits.
pub(in crate::writer) fn freeze_names(index: &Connection) -> Result<()> {
    index.execute_batch(
        "DROP TABLE IF EXISTS temp.fill_names;
         CREATE TEMP TABLE fill_names(name TEXT PRIMARY KEY) WITHOUT ROWID, STRICT;",
    )?;
    // Deduplicate after binding, as for an incremental edit.
    index.execute(
        "INSERT INTO temp.fill_names
         SELECT ?1 || json_array(
             coalesce((SELECT session_id FROM session_binding WHERE alias=l.parent_id LIMIT 1), l.parent_id),
             coalesce((SELECT session_id FROM session_binding WHERE alias=l.child_id LIMIT 1), l.child_id),
             l.kind, l.reason)
         FROM link_parse l WHERE true ON CONFLICT DO NOTHING",
        [LINK],
    )?;
    index.execute(
        "INSERT INTO temp.fill_names SELECT ?1 || document_id FROM document_parse
         WHERE true ON CONFLICT DO NOTHING",
        [DOCUMENT],
    )?;
    index.execute(
        "WITH stated(id) AS MATERIALIZED (
             SELECT session_id FROM session_parse UNION SELECT session_id FROM message_parse
             UNION SELECT session_id FROM event_parse WHERE session_id IS NOT NULL
             UNION SELECT id FROM session
         )
         INSERT INTO temp.fill_names
         SELECT ?1 || id FROM stated
         UNION SELECT ?1 || b.session_id FROM session_binding b JOIN stated s ON s.id=b.alias",
        [SESSION],
    )?;
    Ok(())
}
