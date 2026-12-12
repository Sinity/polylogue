//! Reads for context assembly: what a listed
//! session did, whether sessions are hidden, a session's own prompts, what
//! it left open, earlier deliveries and settings.

use crate::ConnExt as _;
use crate::row::Columns;
use crate::{Reader, Result};
use polylogue_model::Timestamp;

use rusqlite::OptionalExtension;
use serde::Serialize;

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

/// The deliveries this host may act on or put in a brief: those it accepted
/// itself. Every read of deliveries that feeds an act (a claim, a standing
/// answer, the sweep of ended sessions, a role's instances) or a brief (its
/// notices) selects from this, never from the table, so a delivery a bundle
/// restored is history and runs nowhere.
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

/// An act accepted on this host that is still waiting for its channel: a
/// message or notice for a session's mailbox, or an answer given ahead.
/// Only the reads that select live, unresolved deliveries make one, so a
/// delivery a bundle restored (history) can never be handed to a channel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingAct {
    id: String,
    text: String,
}

impl PendingAct {
    pub fn id(&self) -> &str {
        &self.id
    }

    /// The text the channel hands over (for an answer, its JSON body).
    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn into_parts(self) -> (String, String) {
        (self.id, self.text)
    }
}

/// An answer given ahead (`answer --standing`), accepted here and not yet
/// taken: its delivery ID and its act.
#[derive(Debug, Clone, PartialEq)]
pub struct StandingAnswer {
    pub id: String,
    pub control: polylogue_model::delivery::Control,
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
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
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
#[derive(
    Debug, Clone, Default, PartialEq, Eq, Serialize, serde::Deserialize, schemars::JsonSchema,
)]
#[serde(deny_unknown_fields)]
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
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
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
    /// Its last message is a person's prompt with no answer after it.
    pub unanswered_prompt: bool,
    /// Its newest tool call has no result.
    pub unfinished_tool_call: bool,
    /// Failures in the most recent exchange on the shown path.
    pub failed_calls: Vec<(polylogue_model::Reference, String)>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LastAnswer {
    pub message: polylogue_model::MessageId,
    pub text: String,
}

impl Reader<'_> {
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
        let pull_requests: Vec<String> = conn
            .prepare_cached(
                "SELECT repo, number FROM pull_request_link WHERE session_pk = ?1 ORDER BY repo, number",
            )?
            .query_map([pk], |r| {
                Ok(format!(
                    "{}#{}",
                    r.get::<_, String>(0)?,
                    r.get::<_, i64>(1)?
                ))
            })?
            .collect::<rusqlite::Result<_>>()?;
        let unanswered_prompt = conn.query_row(
            &format!("SELECT {}", crate::session_sql::unanswered_prompt("?1")),
            [pk],
            |r| r.get(0),
        )?;
        let unfinished_tool_call = conn.query_row(
            &format!("SELECT {}", crate::session_sql::unfinished_tool_call("?1")),
            [pk],
            |r| r.get(0),
        )?;
        let failures = crate::session_sql::failed_calls("t", "m");
        let own_prompts = crate::session_sql::own_messages("u", Some("= ?1"));
        let mut statement = conn.prepare_cached(&format!(
            "SELECT t.call_id, m.id, coalesce(t.tool, t.action, 'unnamed tool'), t.exit_code
               FROM tool_call t JOIN block b ON b.pk=t.call_block_pk
               JOIN message m ON m.pk=b.message_pk
              WHERE t.session_pk = ?1 AND {failures}
                AND m.session_order >= coalesce((
                    SELECT u.session_order FROM message u WHERE {own_prompts}
                      AND u.written_by='human' AND coalesce(u.prompt_kind,'prose') <> 'command'
                     ORDER BY u.session_order DESC LIMIT 1
                ), X'')
              ORDER BY m.session_order, b.position"
        ))?;
        let mut failed_calls = Vec::new();
        for row in statement.query_map([pk], |row| {
            Ok((
                row.get::<_, Option<String>>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, Option<i64>>(3)?,
            ))
        })? {
            let (call, message, tool, exit) = row?;
            let reference = match call {
                Some(call) => polylogue_model::Reference::ToolCall(id.clone(), call),
                None => polylogue_model::Reference::Message(
                    polylogue_model::MessageId::parse(&message)
                        .map_err(|error| crate::StoreError::stored_data(error.to_string()))?,
                ),
            };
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
            unanswered_prompt,
            unfinished_tool_call,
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

    /// Which of these sessions a current `hidden` note hides.
    pub fn hidden_sessions(&self, ids: &[String]) -> Result<Vec<String>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let conn = self.conn()?;
        let mut stmt = conn.prepare_cached(&format!(
            "SELECT {} FROM (SELECT ?1 AS id) s",
            crate::query::fields::hidden("s")
        ))?;
        let mut out = Vec::new();
        for id in ids {
            if stmt.query_row([id], |r| r.get::<_, bool>(0))? {
                out.push(id.clone());
            }
        }
        Ok(out)
    }

    /// Prompts people typed in a session, oldest first (harness text and
    /// slash commands left out).
    pub fn prompts(&self, session: &str) -> Result<Vec<Prompt>> {
        let conn = self.conn()?;
        let mut stmt = conn.prepare_cached(
            "SELECT m.id, m.at, pl_group_body(g.body,g.at,g.length), t.start, t.length
               FROM session s
               JOIN message m ON m.session_pk = s.pk
               JOIN block b ON b.message_pk = m.pk AND b.kind = 'text'
               JOIN text t ON t.id = b.text_id
               JOIN content_group g ON g.id = t.group_id
              WHERE s.id = ?1 AND m.written_by = 'human'
                AND coalesce(m.prompt_kind, 'prose') = 'prose'
              ORDER BY m.session_order, m.id, b.position",
        )?;
        let rows = stmt.query_and_then([session], |r| {
            Ok::<_, crate::StoreError>((
                r.get::<_, String>(0)?,
                r.optional_time_ms(1)?,
                crate::text_rows::joined(r, 2)?,
            ))
        })?;
        let mut out: Vec<Prompt> = Vec::new();
        for row in rows {
            let (message_id, at, text) = row?;
            match out.last_mut() {
                // Several text blocks of one message are one prompt.
                Some(last) if last.message_id == message_id => {
                    last.text.push('\n');
                    last.text.push_str(&text);
                }
                _ => out.push(Prompt {
                    written_by: "human".into(),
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
        if !self.hidden_sessions(&[session.to_owned()])?.is_empty() {
            return Ok(None);
        }
        let conn = self.conn()?;
        let selected = conn.prepare_cached(&format!(
            "SELECT m.pk,m.id,m.at,m.written_by FROM session s JOIN message m INDEXED BY message_session ON m.session_pk=s.pk WHERE s.id=?1 AND {} AND (m.written_by='human' OR (m.role='user' AND m.written_by='unknown')) AND COALESCE(m.prompt_kind,'prose')='prose' ORDER BY m.session_order DESC,m.id DESC LIMIT 1",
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
                crate::session_sql::unanswered_prompt("s.pk"),
                crate::session_sql::unfinished_tool_call("s.pk"),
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
    pub fn deliveries_to(&self, session: &str) -> Result<Vec<DeliveryRow>> {
        self.deliveries("WHERE d.recipient_id = ?1", session)
    }

    /// Newest committed handover of one of the requested kinds. Apply the
    /// deciding outcome before limiting, and expand only the winning record.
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
                "SELECT d.id FROM authored.delivery d WHERE d.recipient_id=?1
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

    /// Messages and notices to `session` that were accepted here and have
    /// no outcome yet, oldest first, with their text: what its next
    /// context-accepting hook event takes.
    pub fn pending_hook_deliveries(&self, session: &str) -> Result<Vec<PendingAct>> {
        self.pending_acts(
            "WHERE d.recipient_id = ?1 AND d.event IN ('message', 'notice') AND d.sender <> 'act'
                AND NOT EXISTS (SELECT 1 FROM authored.delivery_event e WHERE e.delivery = d.id)
              ORDER BY d.at, d.id",
            session,
        )
    }

    /// Answers given ahead (`answer --standing`) to `session` that were
    /// accepted here and not yet taken, oldest first.
    pub fn standing_answers(&self, session: &str) -> Result<Vec<StandingAnswer>> {
        let conn = self.conn()?;
        let mut stmt = conn.prepare_cached(&format!(
            "SELECT d.id, d.control FROM {ACCEPTED_HERE} d
              WHERE d.recipient_id = ?1 AND d.event = 'control' AND d.sender = 'act'
                AND json_extract(d.control, '$.standing')
                AND NOT EXISTS (SELECT 1 FROM authored.delivery_event e WHERE e.delivery = d.id)
              ORDER BY d.at, d.id"
        ))?;
        let rows = stmt.query_map([session], |r| <(String, String)>::try_from(r))?;
        let mut out = Vec::new();
        for row in rows {
            let (id, control) = row?;
            out.push(StandingAnswer {
                id,
                control: serde_json::from_str(&control)?,
            });
        }
        Ok(out)
    }

    /// The newest earlier answer to `request` of `session` (standing or
    /// not, as `standing` says) that still counts: one known not to have
    /// been sent does not.
    pub fn earlier_answer(
        &self,
        session: &str,
        request: &str,
        standing: bool,
    ) -> Result<Option<String>> {
        let outcome = deciding_delivery_event("d", "outcome");
        self.conn()?.scalar_optional(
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

    /// Deliveries accepted here that `filter` selects, oldest first, with
    /// their text.
    fn pending_acts(&self, filter: &str, session: &str) -> Result<Vec<PendingAct>> {
        let conn = self.conn()?;
        let mut stmt = conn.prepare_cached(&format!(
            "SELECT d.id, d.body FROM {ACCEPTED_HERE} d {filter}"
        ))?;
        let rows = stmt.query_map([session], |r| <(String, Vec<u8>)>::try_from(r))?;
        let mut out = Vec::new();
        for row in rows {
            let (id, body) = row?;
            out.push(PendingAct {
                id,
                text: crate::encoding::unpack_text(&body)?,
            });
        }
        Ok(out)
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

    /// The sessions with messages or notices accepted here that have no
    /// outcome yet.
    pub fn sessions_with_pending_hook_deliveries(&self) -> Result<Vec<String>> {
        let conn = self.conn()?;
        let mut stmt = conn.prepare_cached(&format!(
            "SELECT DISTINCT d.recipient_id FROM {ACCEPTED_HERE} d
              WHERE d.recipient_id IS NOT NULL AND d.event IN ('message', 'notice') AND d.sender <> 'act'
                AND NOT EXISTS (SELECT 1 FROM authored.delivery_event e WHERE e.delivery = d.id)
              ORDER BY d.recipient_id"
        ))?;
        Ok(stmt
            .query_map([], |r| r.get::<_, String>(0))?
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

    /// The message with its prose; `None` for an unknown message.
    pub fn passage(&self, message: &str) -> Result<Option<Passage>> {
        self.passage_where("m.id = ?1", "", message)
    }

    /// The turn next to `message` in its session, in session order: tool
    /// results, harness notices and commands between them are passed over.
    /// The walk follows the session's message order index and reads only
    /// the text of the message it stops at.
    pub fn neighbouring_passage(&self, message: &str, which: Neighbour) -> Result<Option<Passage>> {
        let (side, order, written) = match which {
            Neighbour::Before => (
                "<",
                "DESC",
                "m.written_by IN ('human','model','unknown') AND COALESCE(m.prompt_kind,'prose') IN ('prose','model')",
            ),
            Neighbour::After => (
                ">",
                "ASC",
                "m.written_by IN ('human','model','unknown') AND COALESCE(m.prompt_kind,'prose') IN ('prose','model')",
            ),
            Neighbour::PromptBefore => (
                "<",
                "DESC",
                "m.written_by = 'human' AND COALESCE(m.prompt_kind,'prose') = 'prose'",
            ),
        };
        self.passage_where(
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
        condition: &str,
        order: &str,
        message: &str,
    ) -> Result<Option<Passage>> {
        let conn = self.conn()?;
        let row = conn
            .prepare_cached(&format!(
                "SELECT m.pk, m.id, s.id, m.role, m.written_by, m.at \
                   FROM message m INDEXED BY {} JOIN session s ON s.pk = m.session_pk \
                  WHERE {condition} {order}",
                if order.is_empty() {
                    "message_id"
                } else {
                    "message_session"
                }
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
        let text = message_text_parts(conn, pk, || self.check())?.join("\n");
        Ok(Some(Passage {
            message,
            session,
            role,
            written_by,
            at,
            text,
        }))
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
            u64::try_from(inspect_count)
                .map_err(|_| crate::StoreError::stored(0, "negative inspection count"))?,
        ))
    }

    /// Signal notices recorded since `since` (Unix ms), newest first, with
    /// their text and what happened to each.
    pub fn notices_since(
        &self,
        since: i64,
        latest: usize,
    ) -> Result<(u64, Vec<(DeliveryRow, String)>)> {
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
            if let Some(found) = self.delivery(&id)? {
                out.push(found);
            }
        }
        Ok((count, out))
    }
}

#[cfg(test)]
mod tests;
