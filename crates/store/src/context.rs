//! Reads for context assembly: what a listed
//! session did, whether sessions are hidden, a session's own prompts, what
//! it left open, earlier deliveries and settings.

use crate::ConnExt as _;
use crate::row::Columns;
use crate::{Reader, Result};
use polylogue_model::Timestamp;

use rusqlite::OptionalExtension;
use serde::Serialize;
use std::rc::{Rc, Weak};

/// The bodies of a message's text blocks in order; `check` runs once per
/// block so a caller can cancel a long read.
fn message_text_parts(
    conn: &rusqlite::Connection,
    message_pk: i64,
    mut check: impl FnMut() -> Result<()>,
) -> Result<Vec<String>> {
    let mut stmt = conn.prepare_cached(
        "SELECT pl_group_body(g.body,g.at,g.length), t.start, t.length FROM block b JOIN text t ON t.id = b.text_id
           JOIN content_group g ON g.id = t.group_id
          WHERE b.message_pk = ?1 AND b.kind = 'text' ORDER BY b.position",
    )?;
    let mut parts = Vec::new();
    for text in stmt.query_and_then([message_pk], |r| crate::text_rows::joined(r, 0))? {
        check()?;
        parts.push(text?);
    }
    Ok(parts)
}

/// Only deliveries accepted here may inform live control or a brief.
/// A recent notice: its delivery, its text and its outlets' receipts.
pub type RecentNotice = (
    DeliveryRow,
    String,
    Vec<polylogue_model::notice::EventRecord>,
);

const ACCEPTED_HERE: &str = "(SELECT * FROM authored.delivery WHERE execution = 'live')";

/// `col` of the event that decides delivery `r`'s state
/// ([`polylogue_model::authored::DeliveryRecord::deciding_event`]): highest precedence, then the
/// latest and the last request, so equal times still give one row.
pub(crate) fn deciding_delivery_event(r: &str, col: &str) -> String {
    use polylogue_model::DeliveryOutcome;
    let rank: String = DeliveryOutcome::ALL
        .iter()
        .filter_map(|outcome| {
            Some(format!(
                " WHEN '{}' THEN {}",
                outcome.as_str(),
                outcome.precedence()?
            ))
        })
        .collect();
    format!(
        "(SELECT e.{col} FROM authored.delivery_event e WHERE e.delivery = {r}.id \
         AND (CASE e.outcome{rank} END) IS NOT NULL \
         ORDER BY (CASE e.outcome{rank} END) DESC, e.at DESC, e.request DESC LIMIT 1)"
    )
}

/// The newest earlier answer to `request` of `session` (standing or
/// not, as `standing` says) that still counts: one known not to have
/// been sent does not.
pub(crate) fn earlier_answer(
    conn: &rusqlite::Connection,
    session: &str,
    request: &str,
    standing: bool,
) -> Result<Option<String>> {
    let outcome = deciding_delivery_event("d", "outcome");
    conn.scalar_optional(
        &format!(
            "SELECT d.id FROM {ACCEPTED_HERE} d
                  WHERE d.recipient_id = ?1 AND d.event = 'control'
                    AND json_extract(d.control, '$.act') = 'answer'
                    AND json_extract(d.control, '$.request') = ?2
                    AND json_extract(d.control, '$.standing') = ?3
                    AND {outcome} IS NOT ?4
                  ORDER BY d.commit_number DESC LIMIT 1"
        ),
        rusqlite::params![
            session,
            request,
            standing,
            polylogue_model::DeliveryOutcome::NotSent.as_str(),
        ],
    )
}

/// A session Polylogue started, from its first turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StartedSession {
    /// The `first_turn` delivery's ID.
    pub first_turn: String,
    pub session: String,
    /// The directory it was started in.
    pub cwd: Option<String>,
}

/// A delivery as stored, without its text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeliveryRow {
    pub id: String,
    pub event: polylogue_model::DeliveryEvent,
    pub sender: polylogue_model::DeliverySender,
    pub recipient_id: Option<String>,
    pub at: Timestamp,
    pub bytes: u64,
    /// The authored.db commit number of the transaction that wrote it.
    pub seq: i64,
    /// The read position its content was read at, when the sender
    /// recorded one.
    pub read_position: Option<polylogue_model::ReadPosition>,
    /// Observed event names, in chronological order, for the notice history.
    pub events: Vec<String>,
    /// The deciding event's outcome, absent while the delivery is prepared.
    pub outcome: Option<polylogue_model::DeliveryOutcome>,
}

/// What a session left open: what a resumable session is ranked
/// on, rather than how its text ended.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OpenItems {
    /// The last message was a person's prompt with no answer after it.
    pub unanswered_prompt: bool,
    /// A tool call started and never finished.
    pub open_tool_call: bool,
    /// The harness's in-progress todo item.
    pub todo: Option<String>,
    /// What the session's hooks say it waits on: permission, question, plan, input.
    pub waiting_on: Option<String>,
}

impl OpenItems {
    pub fn any(&self) -> bool {
        self.unanswered_prompt
            || self.open_tool_call
            || self.todo.is_some()
            || self.waiting_on.is_some()
    }

    /// What is open, one phrase per item; every surface words it the same way.
    pub fn phrases(&self) -> Vec<String> {
        let mut open = Vec::new();
        if self.unanswered_prompt {
            open.push("the last prompt has no answer".to_owned());
        }
        if self.open_tool_call {
            open.push("a tool call never finished".to_owned());
        }
        if let Some(todo) = &self.todo {
            open.push(format!("todo in progress: {todo}"));
        }
        if let Some(waiting) = &self.waiting_on {
            open.push(format!("waiting on {waiting}"));
        }
        open
    }
}

/// One prompt a person typed, for re-grounding after compaction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Prompt {
    /// Recorded classification, not independently verified person identity.
    pub written_by: String,
    pub message_id: String,
    pub at: Option<Timestamp>,
    pub text: String,
}

/// A message as a recall entry quotes it: who wrote it, when, and its prose.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Passage {
    pub message: String,
    pub session: String,
    pub role: String,
    pub written_by: String,
    pub at: Option<Timestamp>,
    /// The message's text blocks, joined; empty for a message without any.
    pub text: String,
}

/// Which message of a session to read from another one's place.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Neighbour {
    /// The nearest earlier turn of prose: a prompt or a model's text.
    Before,
    /// The nearest later turn of prose.
    After,
    /// The nearest earlier prompt a person submitted.
    PromptBefore,
}

/// How many changed files a brief names; the rest are counted.
const RECENT_FILES: usize = 4;

/// What a session did, for briefs: the outcome a brief reports, rather than
/// its title. Composed when read, from the session's rows.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SessionSummary {
    /// The last model message with nonblank text, and its citation.
    pub last_answer: Option<LastAnswer>,
    /// How many files it wrote or edited successfully.
    pub files_changed: u64,
    /// The most recently changed of them, newest first.
    pub recent_files: Vec<String>,
    /// Commits (hashes) and pull requests (`owner/repo#n`) its commands made.
    pub commits: Vec<String>,
    pub pull_requests: Vec<String>,
    pub issues: Vec<String>,
    /// Its last message is a person's prompt with no answer after it.
    pub unanswered_prompt: bool,
    /// Calls on the shown path with no recorded result, in transcript order.
    pub unfinished_calls: Vec<polylogue_model::Reference>,
    /// Failures in the most recent exchange on the shown path.
    pub failed_calls: Vec<(polylogue_model::Reference, String)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LastAnswer {
    pub message: polylogue_model::MessageId,
    pub text: String,
}

impl Reader<'_> {
    /// The latest plan submitted on the session's shown path. A later
    /// plan replaces the whole list, including when it clears all steps.
    pub fn latest_plan(
        &self,
        id: &polylogue_model::SessionId,
    ) -> Result<Option<(polylogue_model::Reference, serde_json::Value)>> {
        use polylogue_model::{Block, MessageId, Reference};
        let Some(pk) = self.session_pk(id)? else {
            return Ok(None);
        };
        // Plans have no shared tool action. These tools replace the whole plan.
        let location: Option<(String, String)> = self.conn()?.prepare_cached(&format!(
            "SELECT m.id, coalesce(b.source_position,cast(b.position AS TEXT)) AS ordinal
             FROM tool_call t JOIN block b ON b.pk=t.call_block_pk
             JOIN message m ON m.pk=b.message_pk
             WHERE t.session_pk=?1 AND {} AND t.tool IN ('TodoWrite','update_plan') AND t.outcome='ok'
             ORDER BY m.session_order DESC, m.id DESC, b.position DESC LIMIT 1",
            crate::session_sql::own_messages("m", Some("=?1"))
        ))?.query_row([pk.0], |row| Ok((row.get("id")?, row.get("ordinal")?))).optional()?;
        let Some((message, ordinal)) = location else {
            return Ok(None);
        };
        let message = MessageId::parse(&message)
            .map_err(|error| crate::StoreError::stored_data(error.to_string()))?;
        let ordinal = ordinal.parse::<u64>().map_err(|error| {
            crate::StoreError::stored_data(format!("plan block in {message}: {error}"))
        })?;
        if let Some(pair) = self.message_tool_pair(&message, ordinal)?
            && let Block::ToolCall { call_id, input, .. } = pair.call.block
        {
            let reference = call_id.map_or_else(
                || Reference::Message(message.clone()),
                |call| Reference::ToolCall(id.clone(), call),
            );
            return Ok(Some((reference, input)));
        }
        Err(crate::StoreError::NotFound(format!("plan in {message}")))
    }

    /// What the recorded session did; `None` for no such session.
    pub fn session_summary(
        &self,
        id: &polylogue_model::SessionId,
    ) -> Result<Option<SessionSummary>> {
        let Some(pk) = self.session_pk(id)? else {
            return Ok(None);
        };
        let pk = pk.0;
        let conn = self.conn()?;
        let last_answer = self.last_answer_of(pk)?;
        let files: Vec<String> = conn
            .prepare_cached(
                "SELECT path FROM tool_call
                  WHERE session_pk = ?1 AND action IN ('file_write', 'file_edit')
                    AND outcome = 'ok' AND path IS NOT NULL
                  GROUP BY path ORDER BY max(at) DESC, path",
            )?
            .query_map([pk], |r| r.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        let commits: Vec<String> = conn
            .prepare_cached(
                "SELECT commit_hash FROM commit_link WHERE session_pk = ?1 ORDER BY commit_hash",
            )?
            .query_map([pk], |r| r.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        let references = |table: &str| -> rusqlite::Result<Vec<String>> {
            conn.prepare_cached(&format!(
                "SELECT repo,number FROM {table} WHERE session_pk=?1 ORDER BY repo,number"
            ))?
            .query_map([pk], |r| {
                Ok(format!(
                    "{}#{}",
                    r.get::<_, String>(0)?,
                    r.get::<_, i64>(1)?
                ))
            })?
            .collect()
        };
        let pull_requests = references("pull_request_link")?;
        let issues = references("issue_link")?;
        let unanswered_prompt = conn.query_row(
            &format!(
                "SELECT {} FROM session s WHERE s.pk = ?1",
                crate::session_sql::unanswered_prompt("s")
            ),
            [pk],
            |r| r.get(0),
        )?;
        let unfinished = crate::session_sql::unfinished_call_on_path("?1");
        let failures = crate::session_sql::failed_calls("t", "m");
        let own_prompts = crate::session_sql::own_messages("u", Some("= ?1"));
        let mut statement = conn.prepare_cached(&format!(
            "SELECT t.call_id, m.id AS message, coalesce(t.tool, t.action, 'unnamed tool') AS tool, t.exit_code, t.result_message_id IS NULL AS unfinished
               FROM tool_call t JOIN block b ON b.pk=t.call_block_pk
               JOIN message m ON m.pk=b.message_pk
              WHERE t.session_pk = ?1 AND (({unfinished}) OR ({failures}
                AND m.session_order >= coalesce((
                    SELECT u.session_order FROM message u WHERE {own_prompts}
                      AND u.written_by='human' AND coalesce(u.prompt_kind,'prose') <> 'command'
                     ORDER BY u.session_order DESC LIMIT 1
                ), X'')))
              ORDER BY m.session_order, m.id, b.position"
        ))?;
        let mut unfinished_calls = Vec::new();
        let mut failed_calls = Vec::new();
        let mut rows = statement.query([pk])?;
        while let Some(row) = rows.next()? {
            let call: Option<String> = row.get("call_id")?;
            let message: String = row.get("message")?;
            let reference = match call {
                Some(call) => polylogue_model::Reference::ToolCall(id.clone(), call),
                None => polylogue_model::Reference::Message(
                    polylogue_model::MessageId::parse(&message)
                        .map_err(|error| crate::StoreError::stored_data(error.to_string()))?,
                ),
            };
            if row.get::<_, bool>("unfinished")? {
                unfinished_calls.push(reference);
                continue;
            }
            let tool: String = row.get("tool")?;
            let exit: Option<i64> = row.get("exit_code")?;
            let description = exit.map_or_else(
                || format!("{tool} failed"),
                |code| format!("{tool} exited with status {code}"),
            );
            failed_calls.push((reference, description));
        }
        Ok(Some(SessionSummary {
            last_answer,
            files_changed: files.len() as u64,
            recent_files: files.into_iter().take(RECENT_FILES).collect(),
            commits,
            pull_requests,
            issues,
            unanswered_prompt,
            unfinished_calls,
            failed_calls,
        }))
    }

    /// The text of the session's newest model message whose text is not
    /// blank. Messages are read newest first, through the session's order
    /// index, until that one: the work grows with how far back it is, not
    /// with the session.
    fn last_answer_of(&self, pk: i64) -> Result<Option<LastAnswer>> {
        let conn = self.conn()?;
        // The answer the session's conversation ends with: on its active
        // path, as its last prompt is, not one on an abandoned branch.
        let mut candidates = conn.prepare_cached(&format!(
            "SELECT m.pk, m.id FROM message m INDEXED BY message_session
              WHERE m.session_pk = ?1 AND m.written_by = 'model' AND {}
                AND EXISTS (SELECT 1 FROM block b WHERE b.message_pk = m.pk AND b.kind = 'text')
              ORDER BY m.session_order DESC, m.id DESC",
            crate::session_sql::own_messages("m", None)
        ))?;
        let mut rows = candidates.query([pk])?;
        while let Some(row) = rows.next()? {
            let text = message_text_parts(conn, row.get(0)?, || self.check())?.join("\n");
            if !text.trim().is_empty() {
                let id: String = row.get(1)?;
                let message = polylogue_model::MessageId::parse(&id)
                    .map_err(|error| crate::StoreError::stored_data(error.to_string()))?;
                return Ok(Some(LastAnswer { message, text }));
            }
        }
        Ok(None)
    }

    /// Prompts people typed in a session, oldest first: the messages
    /// [`Self::latest_prompt`] chooses from (own active path, no duplicate
    /// copies, harness text and slash commands left out), a user message of
    /// unknown authorship kept and said so.
    pub fn prompts(&self, session: &str) -> Result<Vec<Prompt>> {
        let conn = self.conn()?;
        let mut stmt = conn.prepare_cached(&format!(
            "SELECT m.id, m.at, pl_group_body(g.body,g.at,g.length), t.start, t.length, m.written_by
               FROM session s
               JOIN message m ON m.session_pk = s.pk
               JOIN block b ON b.message_pk = m.pk AND b.kind = 'text'
               JOIN text t ON t.id = b.text_id
               JOIN content_group g ON g.id = t.group_id
              WHERE s.id = ?1 AND {}
                AND (m.written_by = 'human' OR (m.role = 'user' AND m.written_by = 'unknown'))
                AND coalesce(m.prompt_kind, 'prose') = 'prose'
              ORDER BY m.session_order, m.id, b.position",
            crate::session_sql::own_messages("m", None)
        ))?;
        let rows = stmt.query_and_then([session], |r| {
            Ok::<_, crate::StoreError>((
                r.get::<_, String>(0)?,
                r.optional_time_ms(1)?,
                crate::text_rows::joined(r, 2)?,
                r.get::<_, String>(5)?,
            ))
        })?;
        let mut out: Vec<Prompt> = Vec::new();
        for row in rows {
            let (message_id, at, text, written_by) = row?;
            match out.last_mut() {
                // Several text blocks of one message are one prompt.
                Some(last) if last.message_id == message_id => {
                    last.text.push('\n');
                    last.text.push_str(&text);
                }
                _ => out.push(Prompt {
                    written_by,
                    message_id,
                    at,
                    text,
                }),
            }
        }
        Ok(out)
    }

    /// Latest observed request on the session's own active path. The ordering
    /// lookup uses the existing session-message index; only the selected
    /// message's text blocks are read. Harness injections and commands are not
    /// requests. A user role with unknown authorship stays explicitly unknown.
    pub fn latest_prompt(&self, session: &str) -> Result<Option<Prompt>> {
        let conn = self.conn()?;
        let selected = conn.prepare_cached(&format!(
            "SELECT m.pk,m.id,m.at,m.written_by FROM session s JOIN message m INDEXED BY message_session ON m.session_pk=s.pk WHERE s.id=?1 AND NOT {} AND {} AND (m.written_by='human' OR (m.role='user' AND m.written_by='unknown')) AND COALESCE(m.prompt_kind,'prose')='prose' ORDER BY m.session_order DESC,m.id DESC LIMIT 1",
            crate::query::fields::hidden("s"),
            crate::session_sql::own_messages("m", None)
        ))?.query_row([session], |row| Ok((row.get::<_,i64>(0)?,row.get::<_,String>(1)?,row.optional_time_ms(2)?,row.get::<_,String>(3)?))).optional()?;
        let Some((pk, message_id, at, written_by)) = selected else {
            return Ok(None);
        };
        let parts = message_text_parts(conn, pk, || self.check())?;
        self.check()?;
        Ok(Some(Prompt {
            written_by,
            message_id,
            at,
            text: parts.join("\n"),
        }))
    }

    /// What a session left open; `None` for an unknown session.
    pub fn open_items(&self, session: &str) -> Result<Option<OpenItems>> {
        let conn = self.conn()?;
        let row = conn
            .prepare_cached(&format!(
                "SELECT json_extract(s.live_facts, '$.open_call') IS NOT NULL,
                        json_extract(s.live_facts, '$.todo'),
                        json_extract(s.live_facts, '$.hook_waiting_on.value'), {}, {}
                   FROM session s WHERE s.id = ?1",
                crate::session_sql::unanswered_prompt("s"),
                crate::session_sql::unfinished_tool_call("s"),
            ))?
            .query_row([session], |r| {
                <(bool, Option<String>, Option<String>, bool, bool)>::try_from(r)
            })
            .optional()?;
        Ok(row.map(
            |(live_tool, todo, waiting_on, unanswered_prompt, unpaired)| OpenItems {
                unanswered_prompt,
                open_tool_call: live_tool || unpaired,
                todo,
                waiting_on,
            },
        ))
    }

    /// Deliveries prepared for a session, newest first.
    #[cfg(any(test, feature = "fixture"))]
    pub fn deliveries_to(&self, session: &str) -> Result<Vec<DeliveryRow>> {
        self.deliveries("WHERE d.recipient_id = ?1", session)
    }

    /// Newest committed handover of one of the requested kinds accepted in
    /// this archive. A restored handover's read position counts another
    /// archive's commits, so it cannot start a local delta. Apply the
    /// deciding outcome before limiting, and expand only the selected record.
    pub fn last_handover(
        &self,
        session: &str,
        events: &[polylogue_model::DeliveryEvent],
    ) -> Result<Option<DeliveryRow>> {
        let kinds = serde_json::to_string(
            &events
                .iter()
                .map(|event| event.as_str())
                .collect::<Vec<_>>(),
        )?;
        let handed_over = polylogue_model::DeliveryOutcome::ALL
            .iter()
            .filter(|outcome| outcome.handed_over())
            .map(|outcome| format!("'{}'", outcome.as_str()))
            .collect::<Vec<_>>()
            .join(",");
        let id: Option<String> = self.conn()?.scalar_optional(
            &format!(
                "SELECT d.id FROM {ACCEPTED_HERE} d WHERE d.recipient_id=?1
             AND d.event IN (SELECT value FROM json_each(?2)) AND {} IN ({handed_over})
             ORDER BY d.commit_number DESC LIMIT 1",
                deciding_delivery_event("d", "outcome")
            ),
            [session, &kinds],
        )?;
        match id {
            Some(id) => Ok(self.deliveries("WHERE d.id = ?1", &id)?.pop()),
            None => Ok(None),
        }
    }

    pub fn delivery_recorded_for(&self, id: &str, session: &str) -> Result<bool> {
        self.conn()?.scalar(
            "SELECT EXISTS(SELECT 1 FROM authored.delivery WHERE id=?1 AND recipient_id=?2)",
            [id, session],
        )
    }

    pub fn delivery(&self, id: &str) -> Result<Option<(DeliveryRow, String)>> {
        let Some(row) = self.deliveries("WHERE d.id = ?1", id)?.pop() else {
            return Ok(None);
        };
        let body: Vec<u8> = self
            .conn()?
            .scalar("SELECT body FROM authored.delivery WHERE id = ?1", [id])?;
        let text = crate::encoding::unpack_text(&body)?;
        Ok(Some((row, text)))
    }

    /// Whether another archive accepted this delivery: it is history here.
    pub fn delivery_is_history(&self, id: &str) -> Result<bool> {
        Ok(self
            .conn()?
            .prepare_cached("SELECT 1 FROM authored.delivery WHERE id=?1 AND execution=?2")?
            .exists([id, polylogue_model::authored::RunsHere::Historical.as_str()])?)
    }

    /// The references recorded with a delivery, without reading its body.
    pub fn delivery_refs(&self, id: &str) -> Result<Option<Vec<String>>> {
        let refs: Option<String> = self
            .conn()?
            .scalar_optional("SELECT refs_json FROM authored.delivery WHERE id=?1", [id])?;
        refs.map(|refs| serde_json::from_str(&refs).map_err(crate::StoreError::from))
            .transpose()
    }

    fn deliveries(&self, filter: &str, arg: &str) -> Result<Vec<DeliveryRow>> {
        self.deliveries_from("authored.delivery", filter, arg)
    }

    fn deliveries_from(&self, source: &str, filter: &str, arg: &str) -> Result<Vec<DeliveryRow>> {
        let conn = self.conn()?;
        let outcome = deciding_delivery_event("d", "outcome");
        let mut stmt = conn.prepare_cached(&format!(
            "SELECT d.id, d.event, d.sender, d.recipient_id, d.at, d.bytes, d.commit_number,
                    (SELECT group_concat(e.outcome, ',') FROM
                        (SELECT outcome FROM authored.delivery_event e WHERE e.delivery = d.id ORDER BY at, request) e),
                    d.read_position, {outcome}
               FROM {source} d {filter}
              ORDER BY d.commit_number DESC"
        ))?;
        let rows = stmt.query_map([arg], |r| {
            Ok(DeliveryRow {
                id: r.get(0)?,
                event: r.name(1)?,
                sender: r.name(2)?,
                recipient_id: r.get(3)?,
                at: r.time_ms(4)?,
                bytes: r.get(5)?,
                seq: r.get(6)?,
                events: r
                    .get::<_, Option<String>>(7)?
                    .map(|list| list.split(',').map(str::to_owned).collect())
                    .unwrap_or_default(),
                outcome: r.optional_name(9)?,
                read_position: r
                    .get::<_, Option<String>>(8)?
                    .map(|text| {
                        polylogue_model::ReadPosition::parse(&text).ok_or_else(|| {
                            rusqlite::Error::FromSqlConversionFailure(
                                8,
                                rusqlite::types::Type::Text,
                                format!("unreadable delivery read position {text:?}").into(),
                            )
                        })
                    })
                    .transpose()?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// The sessions Polylogue started whose first turn (a `first_turn`
    /// delivery) refers to `reference`, such as `role:reviewer`, newest
    /// first.
    pub fn sessions_started_with(&self, reference: &str) -> Result<Vec<StartedSession>> {
        let conn = self.conn()?;
        let mut stmt = conn.prepare_cached(&format!(
            "SELECT d.id, d.recipient_id, d.cwd FROM {ACCEPTED_HERE} d
              WHERE d.event = 'first_turn' AND d.recipient_id IS NOT NULL
                AND EXISTS (SELECT 1 FROM json_each(d.refs_json) r WHERE r.value = ?1)
              ORDER BY d.at DESC, d.id DESC"
        ))?;
        Ok(stmt
            .query_map([reference], |r| {
                Ok(StartedSession {
                    first_turn: r.get(0)?,
                    session: r.get(1)?,
                    cwd: r.get(2)?,
                })
            })?
            .collect::<rusqlite::Result<_>>()?)
    }

    /// One catalog-checked value. Defaults and the mode a setting applies in are resolved
    /// by the declared catalog, rather than by each consumer.
    pub fn setting_value(
        &self,
        key: &str,
        machine: &str,
    ) -> Result<Option<polylogue_model::settings::Value>> {
        let current = self.setting_current(key, machine)?;
        if !current.conflicts.is_empty() {
            return Err(crate::StoreError::Ambiguous {
                reference: format!("setting {key}"),
                candidates: current.conflicts.iter().map(ToString::to_string).collect(),
            });
        }
        Ok(current.value)
    }

    pub fn settings_catalog(
        &self,
        machine: &str,
    ) -> Result<Vec<polylogue_model::settings::SettingValue>> {
        let mut keys: Vec<String> = polylogue_model::settings::CATALOG
            .iter()
            .filter(|spec| !spec.key.ends_with('*'))
            .map(|spec| spec.key.to_string())
            .collect();
        let stored_keys = self
            .conn()?
            .prepare(
                "SELECT DISTINCT key FROM authored.annotation WHERE kind='setting' ORDER BY key",
            )?
            .query_map([], |row| row.get::<_, String>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        for key in stored_keys {
            if polylogue_model::settings::declaration(&key).is_ok() && !keys.contains(&key) {
                keys.push(key);
            }
        }
        keys.sort();
        keys.iter()
            .map(|key| self.setting_current(key, machine))
            .collect()
    }

    pub fn settings_snapshot(&self, machine: &str) -> Result<polylogue_model::settings::Snapshot> {
        Ok(polylogue_model::settings::Snapshot::new(
            self.settings_catalog(machine)?,
        ))
    }

    /// Direct submissions matching at least the requested number of
    /// distinct phrases in one text block. Use the same pinned entries and
    /// visibility as a message search.
    pub fn matching_prompts(
        &self,
        words: &[String],
        minimum: usize,
        excluded: &[polylogue_model::SessionId],
        limit: usize,
    ) -> Result<Vec<(String, String)>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let terms = words
            .iter()
            .filter_map(|word| polylogue_model::text::fts_phrase(word))
            .collect::<Vec<_>>();
        let expression = format!("{minimum} OF {}", terms.join(" OR "));
        // The prose table streams in rank order. Once enough distinct
        // visible submissions qualify, finish that rank only: ties need
        // stable message identities, not physical block numbers.
        let source = crate::search::prose_source(
            crate::search::prose::Kind::Text,
            "?1",
            "CROSS JOIN message m ON m.pk=prose_hit.message
             CROSS JOIN session s ON s.pk=m.session_pk",
        );
        let conn = self.conn()?;
        // One ranked cursor lets SQLite build the hidden and excluded
        // sets once, even when a large tie has to be read to its end.
        // Project visibility rather than filtering away the next rank.
        // Its first hit ends a full page even if every later hit is hidden.
        let mut stmt = conn.prepare_cached(&format!(
            "SELECT prose_hit.rank,prose_hit.message,
                    CASE WHEN m.written_by='human' AND NOT ({})
                         AND s.id NOT IN (SELECT value FROM json_each(?2))
                         THEN s.id END, m.id, m.at
             {source} AND prose_hit.own=1 AND prose_hit.eligible=1
             ORDER BY {}",
            crate::query::fields::hidden("s"),
            crate::search::PROSE_ORDER
        ))?;
        let mut rows = stmt.query(rusqlite::params![
            expression,
            serde_json::to_string(excluded)?
        ])?;
        let mut seen = std::collections::HashSet::new();
        let mut ids = Vec::new();
        let mut last = None;
        while let Some(row) = rows.next()? {
            self.check()?;
            let rank: f64 = row.get("rank")?;
            if ids.len() >= limit && last != Some(rank) {
                break;
            }
            let key: i64 = row.get("message")?;
            if !seen.insert(key) {
                continue;
            }
            let Some(session) = row.get::<_, Option<String>>(2)? else {
                continue;
            };
            let id: String = row.get(3)?;
            let at: Option<i64> = row.get(4)?;
            last = Some(rank);
            ids.push((rank, std::cmp::Reverse(at), id, session));
        }
        ids.sort_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        Ok(ids
            .into_iter()
            .take(limit)
            .map(|(_, _, id, session)| (session, id))
            .collect())
    }

    /// Cut the brief's tool excerpts from the blocks ranked for these words
    /// on the same snapshot. A plan without a source block searches by message.
    pub fn output_snippets(
        &self,
        words: &[String],
        messages: &[(&str, Option<crate::query::execute::OutputBlock>)],
    ) -> Result<std::collections::HashMap<String, String>> {
        use crate::search::{HitScope, SnippetIndex, SnippetQuery};
        if messages.is_empty() {
            return Ok(Default::default());
        }
        let index = SnippetIndex::Output;
        let terms = words
            .iter()
            .map(|text| polylogue_query::search::SnippetTerms::Word {
                text: text.clone(),
                index,
            })
            .collect::<Vec<_>>();
        let query = SnippetQuery {
            index,
            terms: &terms,
        };
        let snippets = if let Some(blocks) = messages
            .iter()
            .map(|(_, block)| block.map(|b| b.0))
            .collect::<Option<Vec<_>>>()
        {
            self.snippets_from_blocks(&query, &blocks)?
        } else {
            let mut lookup = self
                .conn()?
                .prepare_cached("SELECT pk FROM message WHERE id=?1")?;
            let scopes = messages
                .iter()
                .map(|(message, _)| {
                    lookup.query_row([message], |r| Ok(HitScope::Message(r.get(0)?)))
                })
                .collect::<rusqlite::Result<Vec<_>>>()?;
            self.snippets(&[query], &scopes)?
        };
        Ok(snippets
            .into_iter()
            .flatten()
            .map(|s| (s.message, s.text))
            .collect())
    }

    /// The message with its prose; `None` for an unknown message.
    pub fn passage(&self, message: &str) -> Result<Option<Rc<Passage>>> {
        self.passage_where("message_id", "m.id = ?1", "", message)
    }

    /// The turn next to `message` in its session, in session order: tool
    /// results, harness notices and commands between them are passed over.
    /// The walk follows the session's message order index and reads only
    /// the text of the message it stops at.
    pub fn neighbouring_passage(
        &self,
        message: &str,
        which: Neighbour,
    ) -> Result<Option<Rc<Passage>>> {
        let (side, order, index, written) = match which {
            Neighbour::Before => (
                "<",
                "DESC",
                "message_session",
                "m.written_by IN ('human','model','unknown') AND COALESCE(m.prompt_kind,'prose') IN ('prose','model')",
            ),
            Neighbour::After => (
                ">",
                "ASC",
                "message_session",
                "m.written_by IN ('human','model','unknown') AND COALESCE(m.prompt_kind,'prose') IN ('prose','model')",
            ),
            Neighbour::PromptBefore => (
                "<",
                "DESC",
                "message_told",
                // Human prose is a user turn. State the partial index's
                // predicate explicitly so the seek skips model responses.
                "m.role = 'user' AND m.written_by IN ('human','model')
                 AND m.written_by = 'human' AND COALESCE(m.prompt_kind,'prose') = 'prose'",
            ),
        };
        self.passage_where(
            index,
            &format!(
                "m.session_pk = (SELECT session_pk FROM message WHERE id = ?1) \
                 AND (m.session_order, m.id) {side} (SELECT session_order, id FROM message WHERE id = ?1) \
                 AND m.duplicate_of IS NULL AND {written} \
                 AND EXISTS (SELECT 1 FROM block b WHERE b.message_pk = m.pk AND b.kind = 'text')"
            ),
            &format!("ORDER BY m.session_order {order}, m.id {order} LIMIT 1"),
            message,
        )
    }

    fn passage_where(
        &self,
        index: &str,
        condition: &str,
        order: &str,
        message: &str,
    ) -> Result<Option<Rc<Passage>>> {
        let conn = self.conn()?;
        let row = conn
            .prepare_cached(&format!(
                "SELECT m.pk, m.id, s.id, m.role, m.written_by, m.at \
                   FROM message m INDEXED BY {index} JOIN session s ON s.pk = m.session_pk \
                  WHERE {condition} {order}"
            ))?
            .query_row([message], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, String>(4)?,
                    r.optional_time_ms(5)?,
                ))
            })
            .optional()?;
        self.check()?;
        let Some((pk, message, session, role, written_by, at)) = row else {
            return Ok(None);
        };
        if let Some(passage) = self.live_passages.borrow().get(&pk).and_then(Weak::upgrade) {
            return Ok(Some(passage));
        }
        let text = message_text_parts(conn, pk, || self.check())?.join("\n");
        let passage = Rc::new(Passage {
            message,
            session,
            role,
            written_by,
            at,
            text,
        });
        self.live_passages
            .borrow_mut()
            .insert(pk, Rc::downgrade(&passage));
        Ok(Some(passage))
    }

    /// The text of a message's text blocks, joined.
    pub fn message_text(&self, message: &str) -> Result<Option<String>> {
        let conn = self.conn()?;
        let Some(pk) =
            conn.scalar_optional::<i64>("SELECT pk FROM message WHERE id = ?1", [message])?
        else {
            return Ok(None);
        };
        let parts = message_text_parts(conn, pk, || Ok(()))?;
        Ok((!parts.is_empty()).then(|| parts.join("\n")))
    }

    /// Unacknowledged signal metadata in this directory scope or addressed
    /// to this session. No delivery body is loaded until its entry is fitted.
    /// Any outcome excludes a notice, including an uncertain or failed send.
    /// The second value counts signal deliveries this read cannot place: no
    /// scope at all, or signal metadata the notice worker owns. A NULL scope
    /// never proves a global target.
    pub fn pending_notice_candidates(
        &self,
        directories: &[String],
        session: Option<&str>,
    ) -> Result<(Vec<DeliveryRow>, u64)> {
        let selection = serde_json::to_string(
            &serde_json::json!({"directories":directories,"session":session}),
        )?;
        let candidates = self.deliveries_from(
            ACCEPTED_HERE,
            &format!("WHERE d.sender='notice' AND d.notice IS NULL AND NOT EXISTS (SELECT 1 FROM authored.delivery_event e WHERE e.delivery=d.id) AND (d.recipient_id=json_extract(?1,'$.session') OR (d.recipient_id IS NULL AND d.cwd IS NOT NULL AND (EXISTS (SELECT 1 FROM json_each(?1,'$.directories') scope WHERE {}))))", crate::session_sql::path_under_column("d.cwd", "scope.value")),
            &selection,
        )?;
        let inspect_count: i64 = self.conn()?.scalar(&format!("SELECT count(*) FROM {ACCEPTED_HERE} d WHERE d.sender='notice' AND ((d.recipient_id IS NULL AND d.cwd IS NULL) OR d.notice IS NOT NULL) AND NOT EXISTS (SELECT 1 FROM authored.delivery_event e WHERE e.delivery=d.id)"), [])?;
        self.check()?;
        Ok((
            candidates,
            u64::try_from(inspect_count).map_err(|error| {
                crate::StoreError::stored(0, format!("negative inspection count: {error}"))
            })?,
        ))
    }

    /// Signal notices recorded since `since` (Unix ms), newest first, with
    /// their text and what happened to each: the delivery's events and the
    /// receipts of the notice's own outlets, such as the desktop.
    pub fn notices_since(&self, since: i64, latest: usize) -> Result<(u64, Vec<RecentNotice>)> {
        let conn = self.conn()?;
        let count = conn.scalar(
            "SELECT count(*) FROM authored.delivery WHERE sender='notice' AND at >= ?1",
            [since],
        )?;
        let ids: Vec<String> = conn
            .prepare_cached(
                "SELECT id FROM authored.delivery WHERE sender = 'notice' AND at >= ?1
                  ORDER BY at DESC, commit_number DESC LIMIT ?2",
            )?
            .query_map(rusqlite::params![since, latest as i64], |r| r.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        let mut out = Vec::new();
        for id in ids {
            if let Some((row, text)) = self.delivery(&id)? {
                let events = crate::notices::events(conn, &id)?;
                out.push((row, text, events));
            }
        }
        Ok((count, out))
    }
}

#[cfg(test)]
mod tests;
