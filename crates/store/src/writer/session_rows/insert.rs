//! Writing message rows with their block and tool call rows: the one place
//! they are inserted. A message goes in whole, with multi-row inserts and
//! row IDs assigned here.
//!
//! New single-source rows can be inserted together at publication.
//! A call and its first result can pair here if their session holds no
//! other block of that call ID. Composition handles the remaining calls.

use super::*;
use crate::content::ContentPiece;
use crate::summary::Key;
use polylogue_model::read::IndexEntry;

/// One block of a message to write.
#[derive(Debug)]
pub(in crate::writer) struct NewBlock {
    pub facts: BlockFacts,
    pub text_id: Option<i64>,
    pub piece: ContentPiece,
    pub call: Option<CallFacts>,
    /// For a tool result, what it says of its call's outcome.
    pub result: Option<Option<ResultOutcome>>,
    /// Its original position, where that is not its position here.
    pub source_position: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub(in crate::writer) struct MarkerLocation {
    pub block: usize,
    pub offset: usize,
    pub id: String,
    pub problem: Option<String>,
}
impl From<polylogue_model::markup::Marker> for MarkerLocation {
    fn from(marker: polylogue_model::markup::Marker) -> Self {
        Self {
            block: marker.block,
            offset: marker.offset,
            id: marker.id,
            problem: marker.body.err(),
        }
    }
}

/// One message to write: a new row, or the blocks of the row `pk`, whose
/// own columns the caller has written.
#[derive(Debug)]
pub(in crate::writer) struct NewMessage {
    pub turn: Option<String>,
    pub pk: Option<i64>,
    pub id: String,
    /// Its session's row, once it is placed ([`Self::place`]).
    pub session_pk: i64,
    pub parent: Option<String>,
    pub at: Option<i64>,
    pub order: Vec<u8>,
    /// Its row ([`MESSAGE_COLUMNS`]), consumed by the insert.
    pub row: Vec<Value>,
    pub blocks: Vec<NewBlock>,
    pub markers: Vec<MarkerLocation>,
    /// The entries of its transcript lines, where the transaction
    /// publishes them.
    pub entries: Option<Vec<IndexEntry>>,
}

impl NewMessage {
    /// Places the message in the session of row `session_pk`.
    pub(super) fn place(&mut self, session_pk: i64) {
        self.session_pk = session_pk;
        self.row[0] = Value::Integer(session_pk);
    }
}

/// What else must be composed after messages are written.
pub(in crate::writer) struct Dependents<'a, 'b> {
    /// Calls whose pairing reads stored rows: (session row, call ID).
    pub calls: &'a mut BTreeSet<(i64, String)>,
    /// Events that follow one of the messages, by stated ID.
    pub events: &'a mut BTreeSet<String>,
    /// The copies each session records, which state outcomes under their
    /// own names for its calls.
    pub ids: &'a mut crate::writer::identity::Identities<'b>,
}

/// A tool result block among the messages written, as its call's pairing
/// reads it.
struct WrittenResult<'a> {
    order: &'a [u8],
    message: &'a str,
    position: i64,
    outcome: &'a Option<ResultOutcome>,
    at: Option<i64>,
}

impl WrittenResult<'_> {
    fn place(&self) -> (&[u8], &str, i64) {
        (self.order, self.message, self.position)
    }
}

/// Keys listed per statement: a statement's list is one JSON parameter.
const KEYS_PER_QUERY: usize = 10_000;

/// The rows of `sql` for `keys`, which it takes as the JSON list `?1`,
/// with `session` as `?2`.
fn for_keys<T>(
    tx: &Connection,
    sql: &str,
    keys: &[&str],
    session: i64,
    mut row: impl FnMut(&rusqlite::Row<'_>) -> rusqlite::Result<T>,
) -> Result<Vec<T>> {
    let mut found = Vec::new();
    for chunk in keys.chunks(KEYS_PER_QUERY) {
        let list = serde_json::to_string(chunk)?;
        let mut statement = tx.prepare_cached(sql)?;
        let mut rows = statement.query(params![list, session])?;
        while let Some(found_row) = rows.next()? {
            found.push(row(found_row)?);
        }
    }
    Ok(found)
}

/// Writes `messages`. With `alone` they are new messages with one
/// statement, already bound to their final sessions: what their
/// sessions hold for their calls and parents is read once for all of them,
/// calls are paired among them, and the events that were waiting for one of
/// them are named in `dependents`. Otherwise every call is left to
/// composition's pairing, and the caller sees to the events.
pub(in crate::writer) fn write_messages(
    tx: &Connection,
    changes: &ChangeSummary,
    messages: &mut [NewMessage],
    alone: bool,
    dependents: Dependents<'_, '_>,
) -> Result<Vec<i64>> {
    if messages.is_empty() {
        return Ok(Vec::new());
    }
    let mut written = Vec::with_capacity(messages.len());
    let mut markers = Vec::new();
    let mut next_message: i64 = tx.scalar("SELECT coalesce(max(pk), 0) FROM message", [])?;
    let mut next_block: i64 = tx.scalar("SELECT coalesce(max(pk), 0) FROM block", [])?;
    let mut rows = Vec::with_capacity(messages.len());
    let mut blocks = Vec::with_capacity(messages.iter().map(|m| m.blocks.len()).sum());
    let mut calls =
        BTreeMap::<(i64, &str, Option<&str>), Vec<(i64, &CallFacts, Option<i64>)>>::new();
    let mut results = BTreeMap::<(i64, &str, Option<&str>), WrittenResult<'_>>::new();
    let mut unnamed_calls = Vec::new();
    let int = |n: Option<i64>| n.map_or(Value::Null, Value::Integer);
    for message in messages.iter_mut() {
        let pk = match message.pk {
            Some(pk) => pk,
            None => {
                next_message += 1;
                message.row.push(Value::Integer(next_message));
                message.row.push(Value::Text(message.id.clone()));
                rows.push(message.row.as_slice());
                if alone {
                    changes.inserted_message(
                        message.session_pk,
                        Key::message(&message.order, &message.id),
                    );
                } else {
                    changes.new_message(next_message);
                }
                next_message
            }
        };
        written.push(pk);
        if message.pk.is_some() {
            update_markers(tx, pk, &message.markers)?;
        } else {
            markers.extend(message.markers.iter().map(|marker| (pk, marker)));
        }
        for (position, block) in message.blocks.iter().enumerate() {
            next_block += 1;
            let call_id = block.facts.call_id.as_deref();
            let [hash, media, file, size, url, direction, encrypted, other] =
                block.facts.tail.clone();
            blocks.push([
                Value::Integer(next_block),
                Value::Integer(pk),
                Value::Integer(message.session_pk),
                Value::Integer(position as i64),
                Value::Text(block.facts.kind.to_owned()),
                int(block.text_id),
                Value::Integer(block.piece.group),
                Value::Integer(block.piece.start),
                Value::Integer(block.piece.length),
                int(block.piece.data_length),
                block.facts.call_id.clone().map_or(Value::Null, Value::Text),
                hash,
                media,
                file,
                size,
                url,
                direction,
                encrypted,
                other,
                block
                    .source_position
                    .clone()
                    .map_or(Value::Null, Value::Text),
            ]);
            if let Some(call) = &block.call {
                match call_id {
                    Some(id) => calls
                        .entry((message.session_pk, id, message.turn.as_deref()))
                        .or_default()
                        .push((next_block, call, message.at)),
                    None => unnamed_calls.push((message.session_pk, next_block, call, message.at)),
                }
            }
            if let (Some(outcome), Some(id)) = (&block.result, call_id) {
                let candidate = WrittenResult {
                    order: &message.order,
                    message: &message.id,
                    position: position as i64,
                    outcome,
                    at: message.at,
                };
                let key = (message.session_pk, id, message.turn.as_deref());
                if results
                    .get(&key)
                    .is_none_or(|r| candidate.place() < r.place())
                {
                    results.insert(key, candidate);
                }
            }
        }
        changes.session(message.session_pk);
    }
    // Look for earlier calls and results before inserting any blocks.
    let mut open = BTreeSet::<(i64, String)>::new();
    if alone {
        let mut by_session = BTreeMap::<i64, BTreeSet<&str>>::new();
        for &(session, call, _) in calls.keys().chain(results.keys()) {
            by_session.entry(session).or_default().insert(call);
        }
        for (session, named) in by_session {
            let named: Vec<&str> = named.into_iter().collect();
            for call in for_keys(
                tx,
                "SELECT DISTINCT call_id FROM block
                 WHERE session_pk=?2 AND call_id IN (SELECT value FROM json_each(?1))
                 UNION SELECT o.call_id FROM background_outcome o
                 WHERE o.session_id=(SELECT id FROM session WHERE pk=?2)
                   AND o.call_id IN (SELECT value FROM json_each(?1))",
                &named,
                session,
                |row| row.get::<_, String>(0),
            )? {
                open.insert((session, call));
            }
            // An outcome a copy of this session states names the call as
            // the copy does; composition pairs the call with it
            // (`CompositionWork::background_outcome`), whichever arrived first.
            let shown: String = tx.scalar("SELECT id FROM session WHERE pk=?1", [session])?;
            let copies = dependents.ids.copies(&shown)?;
            if copies.is_empty() {
                continue;
            }
            let origin = shown.split_once(':').map_or("", |(origin, _)| origin);
            for copy in &copies {
                for &call in &named {
                    let as_stated = dependents
                        .ids
                        .call_as_stated(&shown, copy, origin, call)?
                        .unwrap_or_else(|| call.to_owned());
                    if tx.exists(
                        "SELECT EXISTS(SELECT 1 FROM background_outcome
                         WHERE session_id=?1 AND call_id IN (?2, ?3))",
                        params![copy, call, as_stated],
                    )? {
                        open.insert((session, call.to_owned()));
                    }
                }
            }
        }
    }
    let mut call_rows = Vec::with_capacity(unnamed_calls.len() + calls.len());
    let mut call_row = |session_pk: i64,
                        block_pk: i64,
                        call_id: Option<&str>,
                        at: Option<i64>,
                        facts: &CallFacts,
                        pairing: &Pairing| {
        let text = |value: &Option<String>| value.clone().map_or(Value::Null, Value::Text);
        call_rows.push([
            Value::Integer(session_pk),
            Value::Integer(block_pk),
            call_id.map_or(Value::Null, |id| Value::Text(id.to_owned())),
            int(at),
            text(&facts.tool),
            Value::Text(facts.action.to_owned()),
            text(&facts.directory),
            text(&facts.command),
            text(&facts.path),
            Value::Text(pairing.outcome.clone()),
            text(&pairing.reason),
            Value::Integer(i64::from(facts.run_by_script)),
            text(&facts.command_norm),
            pairing
                .message()
                .map_or(Value::Null, |id| Value::Text(id.to_owned())),
            int(pairing.position()),
            int(pairing.exit),
            int(pairing.result_at),
            int(pairing.duration),
            Value::Integer(i64::from(pairing.background)),
            Value::Integer(i64::from(facts.poll)),
        ]);
    };
    for (session_pk, block_pk, facts, at) in unnamed_calls {
        call_row(session_pk, block_pk, None, at, facts, &Pairing::unpaired());
    }
    let deferred =
        |session_pk: i64, call: &str| !alone || open.contains(&(session_pk, call.to_owned()));
    // A result whose call ID the session's stored rows hold answers a
    // stored call, or is not that call's first result.
    for &(session_pk, call, _) in results.keys() {
        if deferred(session_pk, call) {
            dependents.calls.insert((session_pk, call.to_owned()));
        }
    }
    for ((session_pk, call, turn), written) in calls {
        let pairing = if deferred(session_pk, call) {
            dependents.calls.insert((session_pk, call.to_owned()));
            Pairing::unpaired()
        } else {
            let first = results.get(&(session_pk, call, turn));
            Pairing::of(
                first.map(|result| {
                    (
                        result.message.to_owned(),
                        result.position,
                        result.outcome.clone(),
                        result.at,
                    )
                }),
                None,
            )
        };
        for (block_pk, facts, at) in written {
            call_row(session_pk, block_pk, Some(call), at, facts, &pairing);
        }
    }
    parses::insert_rows(
        tx,
        &format!("INSERT INTO message({},pk,id)", MESSAGE_COLUMNS.join(",")),
        MESSAGE_COLUMNS.len() + 2,
        &rows,
    )?;
    for (pk, marker) in markers {
        insert_marker(tx, pk, marker)?;
    }
    parses::insert_rows(
        tx,
        "INSERT INTO block(pk, message_pk, session_pk, position, kind, text_id, content_group,
             content_start, content_length, data_length, call_id, blob_hash, media_type,
             file_name, size, url, direction, encrypted, other_type, source_position)",
        20,
        &blocks,
    )?;
    parses::insert_rows(
        tx,
        "INSERT INTO tool_call(session_pk, call_block_pk, call_id, at, tool, action,
             directory, command, path, outcome, outcome_reason, run_by_script, command_norm,
             result_message_id, result_position, exit_code, result_at, reported_duration_ms,background,poll)",
        20,
        &call_rows,
    )?;
    if alone {
        // These are the new direct projections assigned IDs in this batch.
        // Associate each statement through the explicit selection key.
        tx.prepare_cached(
            "UPDATE message_parse AS p SET message_pk=m.pk, apart=NULL FROM message m
             WHERE m.pk>=?1 AND m.pk<=?2 AND p.pk=m.statement_pk",
        )?
        .execute(params![written[0], next_message])?;

        // Each inserted key already reaches its own summary position.
        // Only an older parent can move the starting point farther back.
        let ids: HashSet<_> = messages.iter().map(|m| m.id.as_str()).collect();
        let mut parents = BTreeMap::<i64, BTreeSet<&str>>::new();
        for message in messages.iter().filter(|_| changes.records_rows()) {
            if let Some(parent) = message.parent.as_deref()
                && !ids.contains(parent)
            {
                parents
                    .entry(message.session_pk)
                    .or_default()
                    .insert(parent);
            }
        }
        for (session, parents) in parents {
            for key in for_keys(
                tx,
                "SELECT p.session_order,p.id FROM message p INDEXED BY message_id
                 WHERE p.session_pk=?2 AND p.id IN (SELECT value FROM json_each(?1))
                   AND EXISTS (SELECT 1 FROM message c INDEXED BY message_parent
                         WHERE c.session_pk=?2 AND c.parent_id=p.id AND c.duplicate_of IS NULL
                         LIMIT 1 OFFSET 1)",
                &parents.into_iter().collect::<Vec<_>>(),
                session,
                |row| {
                    Ok(Key::message(
                        &row.get::<_, Vec<u8>>(0)?,
                        &row.get::<_, String>(1)?,
                    ))
                },
            )? {
                changes.reached(session, key);
            }
        }
        for (pk, event) in for_keys(
            tx,
            "SELECT e.pk,e.id FROM event e
             WHERE e.after_message_id IN (SELECT value FROM json_each(?1)) AND ?2",
            &ids.into_iter().collect::<Vec<_>>(),
            1,
            |row| Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?)),
        )? {
            changes.event(tx, pk)?;
            dependents.events.insert(event);
        }
    }
    Ok(written)
}

fn insert_marker(tx: &Connection, pk: i64, marker: &MarkerLocation) -> Result<()> {
    tx.prepare_cached(
        "INSERT INTO message_marker(message_pk,block,offset,id,problem) VALUES(?1,?2,?3,?4,?5)",
    )?
    .execute(rusqlite::params![
        pk,
        marker.block,
        marker.offset,
        marker.id,
        marker.problem
    ])?;
    Ok(())
}

/// A change of placement or completion can change the markers even when
/// every block stays. Compare by source position, independently of moves.
pub(super) fn update_markers(tx: &Connection, pk: i64, markers: &[MarkerLocation]) -> Result<()> {
    let mut previous = tx
        .prepare_cached("SELECT block,offset,id,problem FROM message_marker WHERE message_pk=?1")?
        .query_map([pk], |row| {
            Ok((
                (row.get::<_, usize>(0)?, row.get::<_, usize>(1)?),
                (row.get::<_, String>(2)?, row.get::<_, Option<String>>(3)?),
            ))
        })?
        .collect::<rusqlite::Result<BTreeMap<_, _>>>()?;
    for marker in markers {
        let key = (marker.block, marker.offset);
        if let Some((id, problem)) = previous.remove(&key) {
            if id == marker.id && problem == marker.problem {
                continue;
            }
            tx.prepare_cached("UPDATE message_marker SET id=?4,problem=?5 WHERE message_pk=?1 AND block=?2 AND offset=?3")?
                .execute(params![pk, marker.block, marker.offset, marker.id, marker.problem])?;
        } else {
            insert_marker(tx, pk, marker)?;
        }
    }
    for (block, offset) in previous.keys() {
        tx.prepare_cached(
            "DELETE FROM message_marker WHERE message_pk=?1 AND block=?2 AND offset=?3",
        )?
        .execute(params![pk, block, offset])?;
    }
    Ok(())
}
