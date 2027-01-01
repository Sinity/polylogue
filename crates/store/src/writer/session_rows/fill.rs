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
pub(in crate::writer) fn freeze_names(index: &Connection, after: &str) -> Result<()> {
    index.execute_batch(
        "DROP TABLE IF EXISTS temp.fill_names;
         CREATE TEMP TABLE fill_names(name TEXT PRIMARY KEY) WITHOUT ROWID, STRICT;",
    )?;
    if after < DOCUMENT {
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
    }
    if after < SESSION {
        index.execute(
            "INSERT INTO temp.fill_names SELECT ?1 || document_id FROM document_parse
             WHERE document_id>?2 ON CONFLICT DO NOTHING",
            [DOCUMENT, after.strip_prefix(DOCUMENT).unwrap_or_default()],
        )?;
    }
    // Jump to the next distinct ID using the two statement indexes.
    // The temp primary key deduplicates all sources. A binding target can
    // be after the checkpoint even when the alias itself was settled.
    index.execute(
        "WITH RECURSIVE messages(id) AS (
             SELECT min(session_id) FROM message_parse WHERE session_id>?2
             UNION ALL
             SELECT (SELECT min(session_id) FROM message_parse WHERE session_id>messages.id)
             FROM messages WHERE id IS NOT NULL
         ), events(id) AS (
             SELECT min(session_id) FROM event_parse WHERE session_id>?2
             UNION ALL
             SELECT (SELECT min(session_id) FROM event_parse WHERE session_id>events.id)
             FROM events WHERE id IS NOT NULL
         ), remaining(id) AS (
             SELECT session_id FROM session_parse WHERE session_id>?2
             UNION ALL SELECT id FROM messages
             UNION ALL SELECT id FROM events
             UNION ALL SELECT id FROM session WHERE id>?2
             UNION ALL SELECT b.session_id FROM session_binding b WHERE b.session_id>?2 AND (
                 EXISTS (SELECT 1 FROM session_parse WHERE session_id=b.alias)
                 OR EXISTS (SELECT 1 FROM message_parse WHERE session_id=b.alias)
                 OR EXISTS (SELECT 1 FROM event_parse WHERE session_id=b.alias)
                 OR EXISTS (SELECT 1 FROM session WHERE id=b.alias))
         )
         INSERT INTO temp.fill_names
         SELECT ?1 || id FROM remaining WHERE id IS NOT NULL ON CONFLICT DO NOTHING",
        [SESSION, after.strip_prefix(SESSION).unwrap_or_default()],
    )?;
    Ok(())
}

#[test]
fn settlement_selects_names_without_reading_every_statement() {
    use crate::fixture::writer::{WriterArchive, event, prose};
    fn cost(count: u32) -> (u64, u64) {
        let mut w = WriterArchive::unread();
        w.events = (1..=count)
            .map(|n| event("claude-code:e", "notice", i64::from(n), None))
            .collect();
        w.write(
            "a",
            (1..=count)
                .flat_map(|n| prose("b", n, i64::from(n), "test"))
                .collect(),
        );
        assert!(w.writer.flush().unwrap().errors.is_empty());
        let db = Connection::open(w.archive.index_db()).unwrap();
        let tx = db.unchecked_transaction().unwrap();
        // An early stated alias can bind to a name beyond the resume key.
        tx.execute(
            "INSERT INTO session_alias(input_pk,chain,session_id,alias)
             SELECT input_pk, chain, 'claude-code:z', 'claude-code:a' FROM session_parse LIMIT 1",
            [],
        )
        .unwrap();
        let freeze = |after: &str| {
            let (_, steps) = crate::fixture::steps(&*tx, |_| freeze_names(&tx, after).unwrap());
            let keys = tx
                .prepare("SELECT name FROM temp.fill_names WHERE name>?1 ORDER BY name")
                .unwrap()
                .query_map([after], |row| row.get::<_, String>(0))
                .unwrap()
                .collect::<rusqlite::Result<Vec<_>>>()
                .unwrap();
            (keys, steps)
        };
        let (all, full) = freeze("");
        assert_eq!(
            all,
            [
                "3:claude-code:a",
                "3:claude-code:b",
                "3:claude-code:e",
                "3:claude-code:z"
            ]
        );
        let (suffix, resumed) = freeze("3:claude-code:e");
        assert_eq!(suffix, &all[3..]);
        (full, resumed)
    }
    let small = cost(16);
    let large = cost(1024);
    eprintln!(
        "settlement (full,resumed), 16 and 1024 statements of each kind: {small:?}, {large:?}"
    );
    assert!(large.0 <= small.0 + 100 && large.1 <= small.1 + 100);
}

#[test]
fn settlement_probes_only_its_stub_and_links_share_one_copy_scan() {
    use crate::fixture::writer::{WriterArchive, event, prose};
    let mut w = WriterArchive::new();
    w.events = vec![event("claude-code:stub", "notice", 0, None)];
    w.write(
        "a",
        (0..1024)
            .flat_map(|i| prose("a", i, i64::from(i), "test"))
            .collect(),
    );
    let db = Connection::open(w.archive.index_db()).unwrap();
    let tx = db.unchecked_transaction().unwrap();
    let session = |id| {
        tx.query_row("SELECT pk FROM session WHERE id=?1", [id], |r| {
            r.get::<_, i64>(0)
        })
        .unwrap()
    };
    let stub = session("claude-code:stub");
    let a = session("claude-code:a");
    let probe = |pk| {
        crate::fixture::steps(&*tx, |_| {
            tx.exists(super::SESSION_SHOWS_COPY, [pk]).unwrap()
        })
    };
    assert!(!probe(a).0);
    let (present, empty) = probe(stub);
    assert!(!present);
    tx.execute(
        "UPDATE message SET copy_of='source-'||id WHERE session_pk=?1",
        [a],
    )
    .unwrap();
    assert!(probe(a).0);
    let (present, full) = probe(stub);
    assert!(!present);
    assert_eq!(empty, full);

    let origins = |ids: &[i64]| {
        crate::fixture::steps(&*tx, |_| {
            let mut rows = Vec::new();
            super::visit_copy_origins(&tx, ids, |id| rows.push(id)).unwrap();
            rows
        })
    };
    let (none, single) = origins(&[stub]);
    assert!(none.is_empty());
    let (none, pair) = origins(&[stub, -1]);
    assert!(none.is_empty());
    assert!(pair <= 2 * single);
    // Additional endpoints with no copies must not each rescan the index.
    let mut affected: Vec<_> = (1..=64).map(|id| -id).collect();
    affected.push(stub);
    let (none, many) = origins(&affected);
    assert!(none.is_empty());
    eprintln!("link origins {single} {pair} {many}");
    assert!(many < 3 * single);
    let one = origins(&[a]).0;
    assert_eq!(one.len(), 1024);
    assert_eq!(origins(&[a, stub]).0, one);
    affected.push(a);
    assert_eq!(origins(&affected).0, one);
}

#[test]
fn a_delayed_result_seeks_the_copied_call_without_walking_the_original() {
    use crate::fixture::writer::{WriterArchive, bash, link, prose};
    use polylogue_model::{Block, LinkKind};
    let mut w = WriterArchive::new();
    let mut origin = bash("a", 1, 1000, "original", true, "done");
    let result = origin.pop().unwrap();
    origin[0].blocks.push(Block::Text {
        text: "original".into(),
    });
    let mut copy = bash("b", 1, 1000, "copy", true, "unused").remove(0);
    copy.id = origin[0].id.clone();
    copy.blocks.push(Block::Text {
        text: "copy".into(),
    });
    w.write("a", origin);
    w.links
        .push(link(LinkKind::Fork, "claude-code:a", "claude-code:b"));
    w.write("b", vec![copy]);
    w.write("c", bash("c", 1, 1000, "same call ID", true, "other"));
    let a = w.session_pk("claude-code:a");
    let b = w.session_pk("claude-code:b");
    let c = w.session_pk("claude-code:c");
    let db = Connection::open(w.archive.index_db()).unwrap();
    let probe = || {
        let mut calls = BTreeSet::from([(a, "t1".to_owned()), (c, "t2".to_owned())]);
        let (_, steps) = crate::fixture::steps(&db, |tx| {
            super::include_copied_calls(tx, &mut calls).unwrap();
        });
        assert_eq!(
            calls,
            BTreeSet::from([
                (a, "t1".to_owned()),
                (b, "t1".to_owned()),
                (c, "t2".to_owned())
            ])
        );
        steps
    };
    let mut unrelated = BTreeSet::from([(c, "t1".to_owned())]);
    super::include_copied_calls(&db, &mut unrelated).unwrap();
    assert_eq!(unrelated.len(), 1);
    let small = probe();
    w.write(
        "a",
        (0..1024)
            .flat_map(|i| prose("a", i, 2000 + i64::from(i), "later"))
            .collect(),
    );
    let large = probe();
    assert!(large <= small + 100, "{small} to {large}");
    let paired = "SELECT result_message_id FROM tool_call t
                  JOIN block b ON b.pk=t.call_block_pk JOIN message m ON m.pk=b.message_pk
                  WHERE m.copy_of IS NOT NULL";
    assert_eq!(
        w.rows(paired),
        [serde_json::json!({"result_message_id":null})]
    );
    w.write("a", vec![result]);
    assert_eq!(
        w.rows(paired),
        [serde_json::json!({"result_message_id":"claude-code:a-r1"})]
    );
}
