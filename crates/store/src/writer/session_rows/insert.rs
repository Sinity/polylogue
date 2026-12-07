//! Writing message rows with their block and tool call rows: the one place
//! they are inserted. A message goes in whole, with multi-row inserts and
//! row IDs counted here, and nothing is read back for it.
//!
//! Messages a parse step states that nothing else states go in as their own
//! statements show them. A call among them is paired with its result here
//! when both are among them and their session holds no other block of that
//! call ID; any other call is left for composition's pairing.

use super::*;
use crate::content::ContentPiece;
use crate::summary::Key;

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

/// One message to write: a new row, or the blocks of the row `pk`, whose
/// own columns the caller has written.
#[derive(Debug)]
pub(in crate::writer) struct NewMessage {
    pub pk: Option<i64>,
    pub id: String,
    pub session_pk: i64,
    pub parent: Option<String>,
    pub at: Option<i64>,
    pub order: Vec<u8>,
    /// Its row ([`MESSAGE_COLUMNS`]).
    pub row: Vec<Value>,
    pub blocks: Vec<NewBlock>,
}

/// What else must be composed after messages are written.
pub(in crate::writer) struct Dependents<'a> {
    /// Calls whose pairing reads stored rows: (session row, call ID).
    pub calls: &'a mut BTreeSet<(i64, String)>,
    /// Events that follow one of the messages, by stated ID.
    pub events: &'a mut BTreeSet<String>,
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

/// Writes `messages`. With `alone` they are new messages of sessions shown
/// under their own IDs, each shown from its own statement: what their
/// sessions hold for their calls and parents is read once for all of them,
/// calls are paired among them, and the events that were waiting for one of
/// them are named in `dependents`. Otherwise every call is left to
/// composition's pairing, and the caller sees to the events.
pub(in crate::writer) fn write_messages(
    tx: &Connection,
    changes: &ChangeSummary,
    messages: &[NewMessage],
    alone: bool,
    dependents: Dependents<'_>,
) -> Result<Vec<i64>> {
    if messages.is_empty() {
        return Ok(Vec::new());
    }
    let mut written = Vec::with_capacity(messages.len());
    let mut next_message: i64 = tx.scalar("SELECT coalesce(max(pk), 0) FROM message", [])?;
    let mut next_block: i64 = tx.scalar("SELECT coalesce(max(pk), 0) FROM block", [])?;
    let mut rows = Vec::new();
    let mut blocks = Vec::new();
    // Calls and results written, by (session row, call ID).
    let mut calls = BTreeMap::<(i64, &str), Vec<(i64, &CallFacts, Option<i64>)>>::new();
    let mut results = BTreeMap::<(i64, &str), Vec<WrittenResult<'_>>>::new();
    let mut unnamed_calls = Vec::new();
    // How many replies written each parent has, and each written message's
    // order.
    let mut orders = HashMap::<(i64, &str), &[u8]>::new();
    let mut replies = HashMap::<(i64, &str), i64>::new();
    for message in messages {
        let pk = match message.pk {
            Some(pk) => pk,
            None => {
                next_message += 1;
                let mut row = Vec::with_capacity(message.row.len() + 2);
                row.push(Value::Integer(next_message));
                row.push(Value::Text(message.id.clone()));
                row.extend(message.row.iter().cloned());
                rows.push(row);
                if alone {
                    changes.inserted_message(
                        message.session_pk,
                        Key::message(&message.order, &message.id),
                    );
                    if let Some(parent) = &message.parent {
                        *replies.entry((message.session_pk, parent)).or_default() += 1;
                    }
                    orders.insert((message.session_pk, &message.id), &message.order);
                } else {
                    changes.new_message(next_message);
                }
                next_message
            }
        };
        written.push(pk);
        for (position, block) in message.blocks.iter().enumerate() {
            next_block += 1;
            let call_id = block.facts.call_id.as_deref();
            let mut row = vec![
                Value::Integer(next_block),
                Value::Integer(pk),
                Value::Integer(message.session_pk),
                Value::Integer(position as i64),
                Value::Text(block.facts.kind.to_owned()),
                block.text_id.map_or(Value::Null, Value::Integer),
                Value::Integer(block.piece.group),
                Value::Integer(block.piece.start),
                Value::Integer(block.piece.length),
                block.piece.data_length.map_or(Value::Null, Value::Integer),
                call_id.map_or(Value::Null, |id| Value::Text(id.to_owned())),
            ];
            row.extend(block.facts.tail.iter().cloned());
            row.push(
                block
                    .source_position
                    .clone()
                    .map_or(Value::Null, Value::Text),
            );
            blocks.push(row);
            if let Some(call) = &block.call {
                match call_id {
                    Some(id) => calls
                        .entry((message.session_pk, id))
                        .or_default()
                        .push((next_block, call, message.at)),
                    None => unnamed_calls.push((message.session_pk, next_block, call, message.at)),
                }
            }
            if let (Some(outcome), Some(id)) = (&block.result, call_id) {
                results
                    .entry((message.session_pk, id))
                    .or_default()
                    .push(WrittenResult {
                        order: &message.order,
                        message: &message.id,
                        position: position as i64,
                        outcome,
                        at: message.at,
                    });
            }
        }
        changes.session(message.session_pk);
    }
    // The call IDs the sessions' stored rows name already, and what the
    // sessions hold of the parents these messages reply to.
    let mut open = BTreeSet::<(i64, String)>::new();
    if alone {
        let mut by_session = BTreeMap::<i64, BTreeSet<&str>>::new();
        for &(session, call) in calls.keys().chain(results.keys()) {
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
        }
        let mut by_session = BTreeMap::<i64, Vec<&str>>::new();
        for &(session, parent) in replies.keys() {
            by_session.entry(session).or_default().push(parent);
        }
        for (session, parents) in by_session {
            let stored: HashMap<String, i64> = for_keys(
                tx,
                "SELECT parent_id, count(*) FROM message INDEXED BY message_parent
                 WHERE session_pk=?2 AND parent_id IN (SELECT value FROM json_each(?1))
                   AND duplicate_of IS NULL GROUP BY parent_id",
                &parents,
                session,
                |row| Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?)),
            )?
            .into_iter()
            .collect();
            // A parent with a second reply may have become a branch point:
            // the change reaches its row.
            let branching: Vec<&str> = parents
                .iter()
                .copied()
                .filter(|parent| {
                    stored.get(*parent).copied().unwrap_or(0) + replies[&(session, *parent)] >= 2
                })
                .collect();
            let held: Vec<&str> = branching
                .iter()
                .copied()
                .filter(|parent| !orders.contains_key(&(session, *parent)))
                .collect();
            let held: HashMap<String, Vec<u8>> = for_keys(
                tx,
                "SELECT id, session_order FROM message
                 WHERE session_pk=?2 AND id IN (SELECT value FROM json_each(?1))",
                &held,
                session,
                |row| Ok((row.get::<_, String>(0)?, row.get::<_, Vec<u8>>(1)?)),
            )?
            .into_iter()
            .collect();
            for parent in branching {
                let order = orders
                    .get(&(session, parent))
                    .copied()
                    .or_else(|| held.get(parent).map(Vec::as_slice));
                if let Some(order) = order {
                    changes.reached(session, Key::message(order, parent));
                }
            }
        }
        // An event that arrived before the message it follows is placed
        // again now that the message is here.
        let ids: Vec<&str> = orders.keys().map(|(_, id)| *id).collect();
        for (pk, event) in for_keys(
            tx,
            "SELECT pk, coalesce(stated_id, id) FROM event
             WHERE after_message_id IN (SELECT value FROM json_each(?1)) AND ?2",
            &ids,
            1,
            |row| Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?)),
        )? {
            changes.event(tx, pk)?;
            dependents.events.insert(event);
        }
    }
    let mut call_rows = Vec::new();
    let mut call_row = |session_pk: i64,
                        block_pk: i64,
                        call_id: Option<&str>,
                        at: Option<i64>,
                        facts: &CallFacts,
                        pairing: &Pairing| {
        let text = |value: &Option<String>| value.clone().map_or(Value::Null, Value::Text);
        let int = |value: Option<i64>| value.map_or(Value::Null, Value::Integer);
        call_rows.push(vec![
            Value::Integer(session_pk),
            Value::Integer(block_pk),
            call_id.map_or(Value::Null, |id| Value::Text(id.to_owned())),
            int(at),
            text(&facts.tool),
            Value::Text(facts.action.to_owned()),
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
        ]);
    };
    for (session_pk, block_pk, facts, at) in unnamed_calls {
        call_row(session_pk, block_pk, None, at, facts, &Pairing::unpaired());
    }
    let deferred =
        |session_pk: i64, call: &str| !alone || open.contains(&(session_pk, call.to_owned()));
    // A result whose call ID the session's stored rows hold answers a
    // stored call, or is not that call's first result.
    for &(session_pk, call) in results.keys() {
        if deferred(session_pk, call) {
            dependents.calls.insert((session_pk, call.to_owned()));
        }
    }
    for ((session_pk, call), written) in calls {
        let pairing = if deferred(session_pk, call) {
            dependents.calls.insert((session_pk, call.to_owned()));
            Pairing::unpaired()
        } else {
            let first = results.get(&(session_pk, call)).and_then(|found| {
                found.iter().min_by(|a, b| {
                    (a.order, a.message, a.position).cmp(&(b.order, b.message, b.position))
                })
            });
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
        &format!("INSERT INTO message(pk,id,{})", MESSAGE_COLUMNS.join(",")),
        MESSAGE_COLUMNS.len() + 2,
        &rows,
    )?;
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
             command, path, outcome, outcome_reason, run_by_script, command_norm,
             result_message_id, result_position, exit_code, result_at, reported_duration_ms)",
        17,
        &call_rows,
    )?;
    Ok(written)
}
