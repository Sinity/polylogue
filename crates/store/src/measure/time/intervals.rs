//! One row per call or adjacent message gap, before wall-time allocation.
use super::*;
use crate::content::ContentRange;
use serde_json::Value;

use crate::summary::span::{ClockCall, ClockMessages};

/// Only a published append can retain the timing inputs of prior messages.
/// Recompute intervals with the snapshot's current clocks on every replay.
/// Content ranges have a separate proof: group IDs never repeat in an index.
#[derive(Default)]
pub(crate) struct ReplayData {
    pieces: Vec<(ContentRange, Box<[u8]>)>,
    bytes: usize,
    // Membership is reusable only across the ordered fold's published cut.
    // The byte ranges above have their own, independent identity check.
    members: Option<Vec<i64>>,
    reuse: Reuse,
    pub(crate) messages: ClockMessages,
}

#[derive(Default)]
enum Reuse {
    #[default]
    Neither,
    Messages,
    MessagesAndClocks,
}

impl ReplayData {
    pub(crate) fn size(&self) -> usize {
        self.events_size() + self.messages.size()
    }

    fn events_size(&self) -> usize {
        self.bytes
            + self
                .members
                .as_ref()
                .map_or(0, |ids| ids.capacity() * size_of::<i64>())
            + self.pieces.capacity() * std::mem::size_of::<(ContentRange, Box<[u8]>)>()
    }

    /// The caller folded precisely the rows following this publication.
    /// No earlier timing input disappeared, moved, or changed kind.
    pub(crate) fn resume(&mut self, tail: Option<&[i64]>) {
        self.reuse = Reuse::Neither;
        if let (Some(ids), Some(tail)) = (&mut self.members, tail) {
            if ids.len() + tail.len() <= Self::MAX_MEMBERS {
                ids.extend_from_slice(tail);
                self.reuse = Reuse::MessagesAndClocks;
            } else {
                self.members = None;
            }
        }
    }

    /// A change after the last published message can still precede a
    /// published clock. Rediscover events, including removals and new links.
    pub(crate) fn resume_messages(&mut self) {
        self.members = None;
        self.reuse = Reuse::Messages;
    }

    pub(crate) const MAX_MEMBERS: usize = 1 << 17;

    pub(crate) fn take_messages(&mut self) -> Option<ClockMessages> {
        self.members.as_ref()?;
        Some(std::mem::take(&mut self.messages))
    }

    fn truncate(&mut self, count: usize) {
        while self.pieces.len() > count {
            self.bytes -= self.pieces.pop().unwrap().1.len();
        }
    }

    fn read(
        &mut self,
        i: usize,
        range: ContentRange,
        content: &mut crate::content::Reader,
        conn: &Connection,
    ) -> Result<Value> {
        if let Some((at, bytes)) = self.pieces.get(i)
            && *at == range
        {
            return crate::encoding::read_json(bytes);
        }
        let bytes = content.bytes(conn, range)?;
        let value = crate::encoding::read_json(bytes)?;
        self.truncate(i);
        // Keep only a prefix, charging these bytes to the end states of
        // this index. One very large record must not displace every session.
        if self.pieces.len() == i && self.events_size() + bytes.len() <= 8 << 20 {
            self.pieces.push((range, bytes.into()));
            self.bytes += bytes.len();
        }
        Ok(value)
    }
}

#[derive(Default)]
pub(crate) struct Events {
    items: BTreeMap<(Option<String>, String), Vec<Value>>,
    pub(crate) completed: BTreeMap<String, i64>,
}
impl Events {
    pub(crate) fn read(
        conn: &Connection,
        pk: i64,
        mut saved: Option<&mut ReplayData>,
    ) -> Result<Self> {
        let mut events = Self::default();
        let mut content = crate::content::Reader::with_group_cache();
        // A task can name a message which arrived later. Even on an append,
        // resolve that link, its turn and every statement in this snapshot.
        let members =
            saved
                .as_deref_mut()
                .and_then(|cache| match std::mem::take(&mut cache.reuse) {
                    Reuse::MessagesAndClocks => cache.members.as_deref(),
                    Reuse::Messages => None,
                    Reuse::Neither => {
                        cache.messages = ClockMessages::default();
                        None
                    }
                });
        let (source, order) = if members.is_some() {
            (
                "json_each(?2) ids CROSS JOIN event e ON e.pk=ids.value",
                "ids.key",
            )
        } else {
            ("event e", "e.session_order,e.id")
        };
        let mut statement = conn.prepare_cached(&format!(
            "SELECT e.kind,e.after_message_id,e.at,p.content_group,
                    p.content_start+p.content_length,p.data_length,
                    CASE WHEN e.kind='task_complete' THEN (
                        SELECT json_extract(m.attrs_json,'$.attrs.turn_id')
                        FROM message m WHERE m.id=e.after_message_id AND m.session_pk=e.session_pk
                    ) END,e.pk
             FROM {source} JOIN event_parse p ON p.pk=e.statement_pk
             WHERE e.session_pk=?1 AND e.kind IN ('item_time','task_complete')
             ORDER BY {order}"
        ))?;
        let mut rows = match members {
            Some(ids) => statement.query(rusqlite::params![pk, serde_json::to_string(ids)?])?,
            None => statement.query([pk])?,
        };
        let discover = members.is_none();
        let mut found = (discover && saved.is_some()).then(Vec::new);
        let mut count = 0;
        while let Some(row) = rows.next()? {
            if let Some(ids) = &mut found {
                if ids.len() < ReplayData::MAX_MEMBERS {
                    ids.push(row.get(7)?);
                } else {
                    found = None;
                }
            }
            let range = ContentRange {
                group: row.get(3)?,
                start: row.get(4)?,
                length: row.get(5)?,
            };
            let data: Value = match &mut saved {
                Some(cache) => cache.read(count, range, &mut content, conn)?,
                None => content.json(conn, range)?,
            };
            count += 1;
            if row.get::<_, String>(0)? == "task_complete" {
                if let (Some(stated), Some(after)) =
                    (data["turn_id"].as_str(), row.get::<_, Option<String>>(6)?)
                    && stated != after
                {
                    continue;
                }
                let completed = match data.get("completed_at") {
                    Some(raw) if !raw.is_null() => query_language::time::epoch_seconds(raw)
                        .map(|time| time.at.as_millisecond()),
                    _ => row.get(2)?,
                };
                if let (Some(message), Some(at)) = (row.get(1)?, completed) {
                    events.completed.insert(message, at);
                }
                continue;
            }
            if let Some(id) = data["item_id"].as_str() {
                let turn = data["turn_id"].as_str().map(str::to_owned);
                events
                    .items
                    .entry((turn, id.into()))
                    .or_default()
                    .push(data);
            }
        }
        if let Some(cache) = saved {
            cache.truncate(count);
            if discover {
                cache.members = found;
            }
        }
        Ok(events)
    }

    pub(crate) fn has_items(&self) -> bool {
        !self.items.is_empty()
    }

    pub(crate) fn item(
        &self,
        turn: Option<String>,
        call: &ClockCall,
        message: &str,
    ) -> Option<&Value> {
        let items = self.items.get(&(turn, call.call_id.clone()?))?;
        let mut matching = items
            .iter()
            .filter(|v| v["message_id"].as_str().is_none_or(|id| id == message));
        let item = matching.next()?;
        matching.all(|v| v == item).then_some(item)
    }
}

pub(crate) struct Rows {
    pub(crate) messages: Vec<Message>,
    pub(crate) tools: Vec<Tool>,
    pub(crate) facts: Vec<Interval>,
    pub(crate) completed: bool,
}

pub(crate) fn check(command: &str) -> bool {
    polylogue_model::command::effective_commands(command)
        .iter()
        .any(|stage| match stage.program.as_str() {
            "cargo" | "go" | "npm" | "pnpm" | "yarn" | "nix" => matches!(
                stage.subcommand(),
                Some("test" | "check" | "clippy" | "nextest" | "lint")
            ),
            "pytest" | "ruff" | "mypy" | "shellcheck" => true,
            _ => false,
        })
}

pub(crate) fn gap(
    previous: &Message,
    next: &Message,
    tokens: Option<i64>,
    completed: Option<i64>,
) -> Interval {
    let explicit = completed.filter(|at| {
        next.human_prompt()
            && previous.at.is_some_and(|start| start <= *at)
            && next.at.is_some_and(|end| *at <= end)
    });
    let party = if explicit.is_some() {
        Party::Human
    } else {
        previous.waiting_party()
    };
    Interval {
        message: previous.id.clone(),
        mode: None,
        position: None,
        call: None,
        party,
        activity: match party {
            Party::Human => "awaiting_input",
            Party::Model => "awaiting_model",
            _ => "unobserved",
        }
        .into(),
        start: explicit.or(previous.at),
        end: next.at,
        evidence: if explicit.is_some() {
            "task_complete"
        } else {
            "message_gap"
        }
        .into(),
        cause: Some(next.id.clone()),
        tokens: if party == Party::Model { tokens } else { None },
        censored: false,
        next_check: None,
    }
}

pub(crate) fn call_fact(
    message: &Message,
    tool: &mut Tool,
    call: &ClockCall,
    item: Option<&Value>,
) -> Interval {
    let evidence = if call.background {
        if let Some(start) = item.and_then(|v| v["started_at_ms"].as_i64()) {
            tool.start = Some(start);
        }
        "background_outcome"
    } else if let Some(item) = item {
        tool.start = item["started_at_ms"].as_i64();
        tool.end = item["completed_at_ms"].as_i64();
        tool.paired |= tool.end.is_some();
        "item_time"
    } else if call.result_at && tool.end.is_some() {
        "result_at"
    } else {
        "message_pair"
    };
    Interval {
        message: message.id.clone(),
        position: Some(call.position),
        call: call.call_id.clone(),
        party: Party::Tool,
        activity: tool.key.clone(),
        mode: Some(
            if call.background {
                "background"
            } else if call.poll {
                "poll"
            } else {
                "foreground"
            }
            .into(),
        ),
        start: tool.start,
        end: tool.end,
        evidence: evidence.into(),
        cause: call.result.clone(),
        tokens: None,
        censored: !tool.paired,
        next_check: None,
    }
}
impl Rows {
    pub(super) fn timeline(&self) -> Timeline {
        let mut timeline = Timeline {
            tools: vec![],
            waiting: vec![],
            stop_reported: self.completed
                || self
                    .messages
                    .iter()
                    .any(|m| m.author == "model" && m.stop.is_some()),
        };
        for fact in &self.facts {
            if let (Some(a), Some(b)) = (fact.start, fact.end)
                && fact.duration_ms().is_some()
            {
                if fact.party == Party::Tool {
                    timeline.tools.push((a, b, fact.activity.clone()));
                } else {
                    timeline.waiting.push((a, b, fact.party));
                }
            }
        }
        timeline
    }
}

pub(crate) type Derived = ((Span, Vec<PartyTime>), Vec<Interval>);
pub(crate) fn derive(
    conn: &Connection,
    pk: i64,
    gap_ms: i64,
    saved: Option<&mut ReplayData>,
) -> Result<Derived> {
    let rows = crate::summary::span::replay_rows(conn, pk, saved)?;
    let (span, parties) = if rows.messages.is_empty() {
        from_events(conn, pk)?.finish()
    } else {
        calculate_with(&rows.messages, &rows.tools, gap_ms, Some(&rows.facts))
    };
    Ok(((span, parties), rows.facts))
}

const COLUMNS: &str = "message,position,call,party,activity,started_at,ended_at,evidence,cause,tokens,coverage='censored',next_check,mode";

fn stored_interval(r: &rusqlite::Row<'_>) -> rusqlite::Result<Interval> {
    Ok(Interval {
        message: r.get(0)?,
        position: r.get(1)?,
        call: r.get(2)?,
        party: r.name(3)?,
        activity: r.get(4)?,
        start: r.get(5)?,
        end: r.get(6)?,
        evidence: r.get(7)?,
        cause: r.get(8)?,
        tokens: r.get(9)?,
        censored: r.get(10)?,
        next_check: r.get(11)?,
        mode: r.get(12)?,
    })
}

/// A resumed fold starts at a checkpoint that can precede the change by
/// hundreds of intervals. Walk the matching prefix once instead of running
/// a conflicting insert for every row. Ordinals can have gaps during a fill.
fn unchanged(conn: &Connection, pk: i64, first: usize, facts: &[Interval]) -> Result<usize> {
    if facts.len() < 2 {
        return Ok(0);
    }
    let mut statement = conn.prepare_cached(&format!(
        "SELECT {COLUMNS},ordinal,coverage FROM session_interval
         WHERE session_pk=? AND ordinal>=? ORDER BY ordinal"
    ))?;
    let mut rows = statement.query(params![pk, first])?;
    let mut same = 0;
    for fact in facts {
        let Some(row) = rows.next()? else { break };
        if row.get::<_, usize>(13)? != first + same
            || stored_interval(row)? != *fact
            || row.get_ref(14)? != rusqlite::types::ValueRef::from(fact.coverage())
        {
            break;
        }
        same += 1;
    }
    Ok(same)
}

/// Compare a full replay while the worker still holds the session and its
/// read snapshot. Only the changed suffix needs to cross to the writer.
pub(crate) fn changed_suffix(
    conn: &Connection,
    pk: i64,
    mut facts: Vec<Interval>,
) -> Result<(usize, Vec<Interval>)> {
    let first = unchanged(conn, pk, 0, &facts)?;
    if first == 0 {
        return Ok((0, facts));
    }
    Ok((first, facts.split_off(first)))
}

/// Replaces the session's intervals from ordinal `first` on.
pub(crate) fn write_intervals(
    conn: &Connection,
    pk: i64,
    first: usize,
    facts: &[Interval],
    links: &[(usize, Option<String>)],
) -> Result<()> {
    conn.prepare_cached("DELETE FROM session_interval WHERE session_pk=?1 AND ordinal>=?2")?
        .execute(params![pk, first + facts.len()])?;
    let same = unchanged(conn, pk, first, facts)?;
    // A check can still resolve an earlier edit in the matching prefix.
    put_intervals(conn, pk, first + same, &facts[same..], links)
}

/// Writes these intervals and leaves the session's others as they are.
pub(crate) fn put_intervals(
    conn: &Connection,
    pk: i64,
    first: usize,
    facts: &[Interval],
    links: &[(usize, Option<String>)],
) -> Result<()> {
    let mut statement=conn.prepare_cached("INSERT INTO session_interval(session_pk,ordinal,message,position,call,party,activity,started_at,ended_at,evidence,cause,tokens,coverage,next_check,mode)
        VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(session_pk,ordinal) DO UPDATE SET
        (message,position,call,party,activity,started_at,ended_at,evidence,cause,tokens,coverage,next_check,mode)=
        (excluded.message,excluded.position,excluded.call,excluded.party,excluded.activity,excluded.started_at,excluded.ended_at,excluded.evidence,excluded.cause,excluded.tokens,excluded.coverage,excluded.next_check,excluded.mode)
        WHERE (message,position,call,party,activity,started_at,ended_at,evidence,cause,tokens,coverage,next_check,mode) IS NOT
        (excluded.message,excluded.position,excluded.call,excluded.party,excluded.activity,excluded.started_at,excluded.ended_at,excluded.evidence,excluded.cause,excluded.tokens,excluded.coverage,excluded.next_check,excluded.mode)")?;
    for (i, v) in facts.iter().enumerate() {
        statement.execute(params![
            pk,
            first + i,
            v.message,
            v.position,
            v.call,
            v.party.as_str(),
            v.activity,
            v.start,
            v.end,
            v.evidence,
            v.cause,
            v.tokens,
            v.coverage(),
            v.next_check,
            v.mode
        ])?;
    }
    let mut link=conn.prepare_cached("UPDATE session_interval SET next_check=?3 WHERE session_pk=?1 AND ordinal=?2 AND next_check IS NOT ?3")?;
    for (ordinal, target) in links {
        link.execute(params![pk, ordinal, target])?;
    }
    Ok(())
}

pub fn session_intervals(reader: &Reader<'_>, session: &str) -> Result<Vec<Interval>> {
    load(reader, session, None)
}
pub(super) fn load(
    reader: &Reader<'_>,
    session: &str,
    latest: Option<usize>,
) -> Result<Vec<Interval>> {
    let conn = reader.conn()?;
    let Some(pk) = conn
        .prepare_cached("SELECT pk FROM session WHERE id=?")?
        .query_row([session], |r| r.get::<_, i64>(0))
        .optional()?
    else {
        return Ok(vec![]);
    };
    if !crate::summary::is_current(conn, "session_span", pk)? {
        let facts = read_rows(conn, pk)?.facts;
        return Ok(match latest {
            None => facts,
            Some(n) => facts
                .into_iter()
                .rev()
                .filter(|v| v.party == Party::Tool)
                .take(n)
                .collect(),
        });
    }
    let order = if latest.is_some() {
        "AND party='tool' ORDER BY ordinal DESC"
    } else {
        "ORDER BY ordinal"
    };
    let mut query = conn.prepare_cached(&format!(
        "SELECT {COLUMNS} FROM session_interval WHERE session_pk=? {order} LIMIT ?"
    ))?;
    Ok(query
        .query_map(
            [pk, latest.and_then(|n| i64::try_from(n).ok()).unwrap_or(-1)],
            stored_interval,
        )?
        .collect::<rusqlite::Result<_>>()?)
}
