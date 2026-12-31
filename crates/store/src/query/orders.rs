//! The `orders` unit: one row for each instruction a subagent was given, up
//! to the next one (docs/query.md, units).
//!
//! An instruction is a message another agent or a person wrote to the
//! subagent, except one from a peer: a sibling, or an agent the subagent
//! started itself (`pl_from_peer`). What precedes the first instruction
//! belongs to it, and a session with none is one order from its first
//! message, so the orders of a session cover its messages once and their
//! costs add up to its own.
//!
//! A row is the instruction's message. Each field looks up where the order
//! ends, so a page reads only the sessions it shows. Most sessions are one
//! order, whose cost is the session's own.
use super::fields::Aliases;
use crate::session_sql;

/// Whether the message `m` is an instruction to its session's agent.
fn instruction(m: &str) -> String {
    // Keep the predicate of message_told. Only model turns can be peer
    // messages. A person may quote the very same notification verbatim.
    let text = format!(
        "(SELECT pl_text_at(pl_group_body(og.body,og.at,og.length),ot.start,ot.length)
          FROM block ob JOIN text ot ON ot.id=ob.text_id JOIN content_group og ON og.id=ot.group_id
          WHERE ob.message_pk={m}.pk AND ob.kind='text' ORDER BY ob.position LIMIT 1)"
    );
    let parties = format!(
        "(SELECT {} FROM block pb WHERE pb.message_pk={m}.pk AND pb.other_type='agent_message' ORDER BY pb.position LIMIT 1)",
        crate::content::sql_for(crate::content::BODY_SQL, "pb")
    );
    format!(
        "({m}.role='user' AND {m}.written_by IN ('human','model') AND {m}.duplicate_of IS NULL AND CASE WHEN {m}.written_by='human' THEN 1 ELSE NOT pl_from_peer({text},{parties}) END)"
    )
}

/// The orders of a session are found from its instructions, so its other
/// messages are not read. The archive keeps no statistics: `+` and the
/// likelihood make SQLite start from the sessions, or from the message when
/// its ID is given, and never from every message.
pub(super) fn from(a: &Aliases) -> String {
    format!(
        "message {r} JOIN session {s} ON {s}.pk=+{r}.session_pk AND likelihood({s}.kind='subagent',0.001) AND {r}.pk IN (
           SELECT oi.pk FROM message oi INDEXED BY message_told WHERE oi.session_pk={s}.pk AND {told}
           UNION ALL
           SELECT of.pk FROM (SELECT f.pk FROM message f WHERE f.session_pk={s}.pk AND f.duplicate_of IS NULL
                              ORDER BY f.session_order,f.id LIMIT 1) of
           WHERE NOT EXISTS (SELECT 1 FROM message oi INDEXED BY message_told WHERE oi.session_pk={s}.pk AND {told}))",
        r = a.row,
        s = a.s,
        told = instruction("oi"),
    )
}

/// `select` over the messages `m` of the order whose instruction is the
/// row, duplicates left out. The bounds are found once, before the scan.
fn over(a: &Aliases, select: &str) -> String {
    messages(a, select, "")
}

fn messages(a: &Aliases, select: &str, rest: &str) -> String {
    format!(
        "(WITH bounds AS MATERIALIZED (SELECT
            EXISTS (SELECT 1 FROM message oe INDEXED BY message_told WHERE oe.session_pk={r}.session_pk
              AND (oe.session_order,oe.id)<({r}.session_order,{r}.id) AND {earlier}) AS told_before,
            (SELECT ol.pk FROM message ol INDEXED BY message_told WHERE ol.session_pk={r}.session_pk
              AND (ol.session_order,ol.id)>({r}.session_order,{r}.id) AND {later}
              ORDER BY ol.session_order,ol.id LIMIT 1) AS next_pk)
          SELECT {select} FROM bounds LEFT JOIN message onext ON onext.pk=bounds.next_pk
          CROSS JOIN message m WHERE m.session_pk={r}.session_pk AND m.duplicate_of IS NULL
            AND (m.session_order,m.id)>=(iif(bounds.told_before,{r}.session_order,X''),iif(bounds.told_before,{r}.id,''))
            AND (m.session_order,m.id)<(coalesce(onext.session_order,X'FF'),coalesce(onext.id,'')) {rest})",
        r = a.row,
        earlier = instruction("oe"),
        later = instruction("ol"),
    )
}

/// `session`, a figure of the whole session, when the row is its only
/// order, else `part`, summed over the order's own messages.
fn whole_or(a: &Aliases, session: &str, part: &str) -> String {
    format!(
        "(CASE WHEN NOT EXISTS (SELECT 1 FROM message ot INDEXED BY message_told
           WHERE ot.session_pk={r}.session_pk AND ot.pk<>{r}.pk AND {told})
         THEN {session} ELSE {part} END)",
        r = a.row,
        told = instruction("ot"),
    )
}

fn tokens(a: &Aliases, kind: &str) -> String {
    let part = session_sql::response_value(&format!("m.{kind}"));
    over(a, &format!("sum({part})"))
}

pub(super) fn end(a: &Aliases) -> String {
    over(a, "max(m.at)")
}
pub(super) fn cost(a: &Aliases) -> String {
    let part = session_sql::response_value(crate::cost::EXACT_COST);
    whole_or(
        a,
        &session_sql::cost_of(&format!("{}.pk", a.s)),
        &format!("pl_nusd({})", over(a, &format!("sum({part})"))),
    )
}
pub(super) fn cost_complete(a: &Aliases) -> String {
    let part = format!("NOT max({})", session_sql::response_cost_unknown());
    whole_or(a, &session_sql::cost_complete(&a.s), &over(a, &part))
}
pub(super) fn unpriced_responses(a: &Aliases) -> String {
    let part = format!("sum({})", session_sql::response_unpriced());
    whole_or(
        a,
        &session_sql::unpriced_in(&format!("{}.pk", a.s)),
        &over(a, &part),
    )
}
pub(super) fn input_tokens(a: &Aliases) -> String {
    tokens(a, "input_tokens")
}
pub(super) fn output_tokens(a: &Aliases) -> String {
    tokens(a, "output_tokens")
}
pub(super) fn reasoning_tokens(a: &Aliases) -> String {
    tokens(a, "reasoning_tokens")
}
/// The model of its latest response.
pub(super) fn model(a: &Aliases) -> String {
    latest(a, "m.model", "m.model IS NOT NULL")
}
/// Its latest response that says something.
pub(super) fn answer(a: &Aliases) -> String {
    latest(
        a,
        "m.id",
        "EXISTS (SELECT 1 FROM block oa WHERE oa.message_pk=m.pk AND oa.kind='text')",
    )
}
/// `value` of the order's latest response that meets `condition`.
fn latest(a: &Aliases, value: &str, condition: &str) -> String {
    let rest = format!(
        "AND {} AND {condition} ORDER BY m.session_order DESC,m.id DESC LIMIT 1",
        session_sql::own_responses()
    );
    messages(a, value, &rest)
}
pub(super) fn tool_calls(a: &Aliases) -> String {
    calls(a, "")
}
pub(super) fn errors(a: &Aliases) -> String {
    calls(a, " AND oc.outcome='error'")
}
fn calls(a: &Aliases, condition: &str) -> String {
    over(
        a,
        &format!(
            "sum((SELECT count(*) FROM tool_call oc JOIN block ocb ON ocb.pk=oc.call_block_pk WHERE ocb.message_pk=m.pk{condition}))"
        ),
    )
}
/// The session whose agent started this one.
pub(super) fn from_session(a: &Aliases) -> String {
    format!(
        "(SELECT op.parent_id FROM session_link op WHERE op.child_id={}.id AND op.kind='spawn' ORDER BY op.parent_id LIMIT 1)",
        a.s
    )
}
