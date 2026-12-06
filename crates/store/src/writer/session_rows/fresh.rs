//! Inserting the messages a plan composed from their own parse alone
//! ([`crate::writer::plan`]): their message, block and tool call rows go in
//! with multi-row inserts and row IDs counted here, and nothing is read
//! back for them. They go in as their part's parse rows do, before the next
//! part is written, so a plan made for a later part of the transaction
//! reads them. A call is paired with its result in memory when both are
//! among the part's fresh blocks and the session holds no other block of
//! that call ID; any other call is named for composition's pairing.

use super::*;
use crate::content::ContentRange;
use crate::summary::Key;
use crate::writer::plan::{FreshMessage, PartPlan};
use std::collections::HashMap;
use std::sync::Arc;

/// A part's fresh messages, with what writing its parse rows settled.
#[derive(Debug)]
pub(crate) struct FreshPart<'a> {
    pub plan: Arc<PartPlan>,
    pub prepared: &'a [crate::encoding::PreparedMessage],
    pub input: String,
    pub input_pk: i64,
    pub chain: i64,
    /// The key of each text the part's parse rows hold, by hash.
    pub texts: HashMap<[u8; 32], i64>,
    pub placed: Vec<Placed>,
}

/// One fresh message's parse row, as written.
#[derive(Debug)]
pub(crate) struct Placed {
    /// Its index in the plan's fresh messages.
    pub fresh: usize,
    pub content: ContentRange,
    pub order_time: Option<i64>,
    pub position: i64,
    pub record_position: i64,
}

/// A fresh tool result block, as its call's pairing reads it.
struct FreshResult<'a> {
    order: Vec<u8>,
    message: &'a str,
    position: i64,
    outcome: &'a Option<ResultOutcome>,
    at: Option<i64>,
}

/// Inserts a part's fresh messages. Their sessions, and the calls whose
/// pairing reads stored rows, are named in `touched` for composition.
pub(crate) fn insert(
    tx: &Connection,
    changes: &ChangeSummary,
    part: FreshPart<'_>,
    touched: &mut ChangedNames,
) -> Result<()> {
    {
        let plan = &part.plan;
        let counter = touched.planning.counter;
        let mut sessions = BTreeMap::<&str, i64>::new();
        let mut session_of = HashMap::<i64, &str>::new();
        for placed in &part.placed {
            let session = plan.fresh[placed.fresh].session.as_str();
            if !sessions.contains_key(session) {
                let pk = match session_pk(tx, session)? {
                    Some(pk) => pk,
                    None => insert_session(tx, session, counter)?,
                };
                sessions.insert(session, pk);
                session_of.insert(pk, session);
            }
        }
        let mut next_message: i64 = tx.scalar("SELECT coalesce(max(pk), 0) FROM message", [])?;
        let mut next_block: i64 = tx.scalar("SELECT coalesce(max(pk), 0) FROM block", [])?;
        let mut messages = Vec::with_capacity(part.placed.len());
        let mut blocks = Vec::new();
        // Fresh calls and results by (session row, call ID as stated).
        let mut calls = BTreeMap::<(i64, &str), Vec<(i64, &CallFacts, Option<i64>)>>::new();
        let mut results = BTreeMap::<(i64, &str), Vec<FreshResult<'_>>>::new();
        let mut unnamed_calls = Vec::new();
        // Each session's fresh messages by ID, with their order, and how
        // many fresh replies each parent has.
        let mut orders = HashMap::<(i64, &str), Vec<u8>>::new();
        let mut replies = HashMap::<(i64, &str), i64>::new();
        for placed in &part.placed {
            let message: &FreshMessage = &plan.fresh[placed.fresh];
            let session_pk = sessions[message.session.as_str()];
            let order = crate::encoding::message_order_key(
                placed.order_time,
                &part.input,
                placed.position,
                placed.record_position,
            );
            next_message += 1;
            let mut row = Vec::with_capacity(message.columns.len() + 2);
            row.push(Value::Integer(next_message));
            row.push(Value::Text(message.id.clone()));
            row.extend(message.columns.iter().cloned());
            row[2 + SESSION_COLUMN] = Value::Integer(session_pk);
            row[2 + ORDER_COLUMN] = Value::Blob(order.clone());
            row[2 + INPUT_COLUMN] = Value::Integer(part.input_pk);
            row[2 + CHAIN_COLUMN] = Value::Integer(part.chain);
            messages.push(row);
            let pieces = &part.prepared[message.index].pieces;
            for (position, (block, piece)) in message.blocks.iter().zip(pieces).enumerate() {
                next_block += 1;
                let text = match &block.text {
                    Some(hash) => Value::Integer(*part.texts.get(hash).ok_or_else(|| {
                        StoreError::internal("a planned block's text is not among its part's")
                    })?),
                    None => Value::Null,
                };
                let call_id = block.facts.call_id.as_deref();
                let mut row = vec![
                    Value::Integer(next_block),
                    Value::Integer(next_message),
                    Value::Integer(session_pk),
                    Value::Integer(position as i64),
                    Value::Text(block.facts.kind.to_owned()),
                    text,
                    Value::Integer(placed.content.group),
                    Value::Integer(placed.content.start + piece.start as i64),
                    Value::Integer(piece.length as i64),
                    piece
                        .data_length
                        .map_or(Value::Null, |n| Value::Integer(n as i64)),
                    call_id.map_or(Value::Null, |id| Value::Text(id.to_owned())),
                ];
                row.extend(block.facts.tail.iter().cloned());
                row.push(Value::Text(block.source_position.clone()));
                blocks.push(row);
                if let Some(call) = &block.call {
                    match call_id {
                        Some(id) => calls
                            .entry((session_pk, id))
                            .or_default()
                            .push((next_block, call, message.at)),
                        None => unnamed_calls.push((session_pk, next_block, call, message.at)),
                    }
                }
                if let (Some(outcome), Some(id)) = (&block.result, call_id) {
                    results
                        .entry((session_pk, id))
                        .or_default()
                        .push(FreshResult {
                            order: order.clone(),
                            message: &message.id,
                            position: position as i64,
                            outcome,
                            at: match &message.columns[AT_COLUMN] {
                                Value::Integer(at) => Some(*at),
                                _ => None,
                            },
                        });
                }
            }
            if let Some(parent) = &message.parent {
                *replies.entry((session_pk, parent)).or_default() += 1;
            }
            changes.inserted_message(session_pk, Key::message(&order, &message.id));
            orders.insert((session_pk, &message.id), order);
        }
        // A parent with a second reply may have become a branch point: the
        // change reaches its row.
        for ((session_pk, parent), fresh) in &replies {
            let facts = plan.sessions.get(session_of[session_pk]);
            let stored = facts
                .and_then(|facts| facts.replies.get(*parent))
                .copied()
                .unwrap_or(0);
            if stored + fresh < 2 {
                continue;
            }
            let order = orders
                .get(&(*session_pk, *parent))
                .or_else(|| facts.and_then(|facts| facts.parents.get(*parent)));
            if let Some(order) = order {
                changes.reached(*session_pk, Key::message(order, parent));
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
        let open = |session_pk: i64, call: &str| {
            plan.sessions
                .get(session_of[&session_pk])
                .is_some_and(|facts| facts.open_calls.contains(call))
        };
        // A result whose call ID the session's stored rows hold answers a
        // stored call, or is not that call's first result.
        for &(session_pk, call) in results.keys() {
            if open(session_pk, call) {
                touched
                    .calls
                    .insert((session_of[&session_pk].to_owned(), call.to_owned()));
            }
        }
        for ((session_pk, call), rows) in calls {
            let pairing = if open(session_pk, call) {
                touched
                    .calls
                    .insert((session_of[&session_pk].to_owned(), call.to_owned()));
                Pairing::unpaired()
            } else {
                let first = results.get(&(session_pk, call)).and_then(|found| {
                    found.iter().min_by(|a, b| {
                        (&a.order, a.message, a.position).cmp(&(&b.order, b.message, b.position))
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
            for (block_pk, facts, at) in rows {
                call_row(session_pk, block_pk, Some(call), at, facts, &pairing);
            }
        }
        parses::insert_rows(
            tx,
            &format!("INSERT INTO message(pk,id,{})", MESSAGE_COLUMNS.join(",")),
            MESSAGE_COLUMNS.len() + 2,
            &messages,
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
        touched.planned += messages.len() as u64;
        crate::writer::record::planned(messages.len() as u64);
        for (session, session_pk) in &sessions {
            changes.session(*session_pk);
            touched.sessions.insert((*session).to_owned());
        }
    }
    Ok(())
}

/// An event only its step states, with where its parse row lies.
#[derive(Debug)]
pub(crate) struct FreshEvent {
    pub id: String,
    pub session: String,
    /// Its place in its input.
    pub position: i64,
    pub after: Option<String>,
    pub kind: String,
    /// Its time as the event row holds it.
    pub at: Option<i64>,
    pub until: Option<i64>,
    pub precision: Option<String>,
    /// Its time as its parse states it.
    pub stated_at: Option<i64>,
    pub start: i64,
    pub length: i64,
    pub hash: [u8; 32],
    /// Its fields, then its data.
    pub content: crate::content::ContentPiece,
    /// The time it is placed by: its own, else that of the message it
    /// follows.
    pub order_time: Option<i64>,
}

/// Inserts a step's fresh events: their parse rows and the rows their
/// sessions show, with nothing read back. Their sessions are named in
/// `touched` for composition to settle.
pub(crate) fn insert_events(
    tx: &Connection,
    chain: &parses::Chain<'_>,
    events: Vec<FreshEvent>,
    touched: &mut ChangedNames,
) -> Result<()> {
    if events.is_empty() {
        return Ok(());
    }
    let counter = touched.planning.counter;
    let mut sessions = BTreeMap::<&str, i64>::new();
    for event in &events {
        if !sessions.contains_key(event.session.as_str()) {
            let pk = match session_pk(tx, &event.session)? {
                Some(pk) => pk,
                None => insert_session(tx, &event.session, counter)?,
            };
            sessions.insert(&event.session, pk);
        }
    }
    let text = |value: &Option<String>| value.clone().map_or(Value::Null, Value::Text);
    let int = |value: Option<i64>| value.map_or(Value::Null, Value::Integer);
    let mut parse_rows = Vec::with_capacity(events.len());
    let mut rows = Vec::with_capacity(events.len());
    for event in &events {
        let session_pk = sessions[event.session.as_str()];
        let order = crate::encoding::message_order_key(
            event.order_time,
            chain.input,
            event.position,
            event.start,
        );
        let piece = [
            Value::Integer(event.content.group),
            Value::Integer(event.content.start),
            Value::Integer(event.content.length),
            int(event.content.data_length),
        ];
        let mut parse_row = vec![
            Value::Integer(chain.input_pk),
            Value::Integer(chain.chain),
            Value::Text(event.id.clone()),
            Value::Text(event.session.clone()),
            Value::Text(chain.route.as_str().to_owned()),
            Value::Integer(event.position),
            Value::Integer(event.start),
            Value::Integer(event.length),
            text(&event.after),
            Value::Text(event.kind.clone()),
            int(event.stated_at),
            Value::Blob(event.hash.to_vec()),
            Value::Text("[]".to_owned()),
        ];
        parse_row.extend(piece.iter().cloned());
        parse_rows.push(parse_row);
        let mut row = vec![
            Value::Text(event.id.clone()),
            Value::Integer(session_pk),
            Value::Integer(event.position),
            text(&event.after),
            Value::Text(event.kind.clone()),
            int(event.at),
            Value::Integer(chain.input_pk),
            Value::Integer(chain.chain),
            Value::Integer(event.start),
            Value::Integer(event.length),
        ];
        row.extend(piece);
        row.push(Value::Blob(order.clone()));
        row.push(int(event.until));
        row.push(text(&event.precision));
        rows.push(row);
        chain.changes.inserted_event(
            session_pk,
            Key::event(&order, &event.id),
            crate::summary::is_path_marker(&event.kind),
        );
    }
    parses::insert_rows(
        tx,
        "INSERT INTO event_parse(input_pk,chain,event_id,session_id,route,position,source_start,
             source_length,after_message_id,kind,at,hash,imported_sources,
             content_group,content_start,content_length,data_length)",
        17,
        &parse_rows,
    )?;
    parses::insert_rows(
        tx,
        "INSERT INTO event(id,session_pk,position,after_message_id,kind,at,input_pk,source_chain,
             source_start,source_length,content_group,content_start,content_length,data_length,
             session_order,at_until,at_precision)",
        17,
        &rows,
    )?;
    crate::writer::record::planned_events(events.len() as u64);
    for (session, session_pk) in &sessions {
        chain.changes.session(*session_pk);
        touched.sessions.insert((*session).to_owned());
    }
    Ok(())
}
