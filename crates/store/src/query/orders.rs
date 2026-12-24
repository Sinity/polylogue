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
//! ends, so a page reads only the sessions it shows.
use super::fields::Aliases;
use crate::session_sql;

/// Whether the message `m` is an instruction to its session's agent.
fn instruction(m: &str) -> String {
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
        "({m}.role='user' AND {m}.written_by IN ('human','model') AND {m}.duplicate_of IS NULL AND NOT pl_from_peer({text},{parties}))"
    )
}

pub(super) fn from(a: &Aliases) -> String {
    format!(
        "message {r} JOIN session {s} ON {s}.pk={r}.session_pk AND {s}.kind='subagent' AND ({told} OR (
           {r}.pk=(SELECT of.pk FROM message of WHERE of.session_pk={r}.session_pk AND of.duplicate_of IS NULL
                   ORDER BY of.session_order,of.id LIMIT 1)
           AND NOT EXISTS (SELECT 1 FROM message oi WHERE oi.session_pk={r}.session_pk AND {any})))",
        r = a.row,
        s = a.s,
        told = instruction(&a.row),
        any = instruction("oi"),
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
            EXISTS (SELECT 1 FROM message oe WHERE oe.session_pk={r}.session_pk
              AND (oe.session_order,oe.id)<({r}.session_order,{r}.id) AND {earlier}) AS told_before,
            (SELECT ol.pk FROM message ol WHERE ol.session_pk={r}.session_pk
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

fn response_sum(a: &Aliases, value: &str) -> String {
    over(a, &format!("sum({})", session_sql::response_value(value)))
}

pub(super) fn end(a: &Aliases) -> String {
    over(a, "max(m.at)")
}
pub(super) fn cost(a: &Aliases) -> String {
    response_sum(a, crate::cost::COST)
}
pub(super) fn cost_complete(a: &Aliases) -> String {
    over(
        a,
        &format!("NOT max({})", session_sql::response_cost_unknown()),
    )
}
pub(super) fn unpriced_responses(a: &Aliases) -> String {
    over(a, &format!("sum({})", session_sql::response_unpriced()))
}
pub(super) fn input_tokens(a: &Aliases) -> String {
    response_sum(a, "m.input_tokens")
}
pub(super) fn output_tokens(a: &Aliases) -> String {
    response_sum(a, "m.output_tokens")
}
pub(super) fn reasoning_tokens(a: &Aliases) -> String {
    response_sum(a, "m.reasoning_tokens")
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
