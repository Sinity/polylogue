//! Native records of the shell assistant receiver. Provider bodies are kept
//! in the original record. Only claims made by the local assistant are
//! projected here.
use crate::parse::{Parse, Parser};
use crate::{RecordOutcome, Records};
use base64::Engine as _;
use polylogue_model::authorship::Authorship;
use polylogue_model::{
    BlobHash, Block, Event, IdKind, Message, MessageRow, Output, Precision, PromptKind,
    ReadPosition, Reference, Role, Session, SessionId, SessionKind, TimeQuality, Timestamp, Usage,
};
use serde::{Deserialize, Serialize};

pub const ORIGIN: &str = "shell-assistant";
pub const PART: crate::origin::ParserPart = crate::origin::ParserPart::new(ORIGIN, 1);
pub const MAX_FRAME: usize = 512 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Frame {
    pub version: u8,
    pub session: String,
    pub turn: String,
    pub attempt: String,
    pub sequence: u64,
    pub at: Option<Timestamp>,
    pub event: EventKind,
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum EventKind {
    Request {
        prompt: String,
        cwd: Option<String>,
        provider: String,
        model: Option<String>,
        raw_base64: String,
        #[serde(default)]
        evidence: Vec<Evidence>,
        retry_of: Option<PriorAttempt>,
    },
    Chunk {
        raw_base64: String,
    },
    Outcome {
        status: Outcome,
        raw_base64: Option<String>,
        result: Option<AssistantResult>,
        model: Option<String>,
        usage: Option<Usage>,
        cost_usd: Option<serde_json::Number>,
    },
    ProposalAccepted,
    Escalated {
        session: SessionId,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "owner", rename_all = "snake_case", deny_unknown_fields)]
pub enum Evidence {
    Polylogue {
        reference: Reference,
        position: ReadPosition,
        source_version: Option<BlobHash>,
    },
    Sinex {
        reference: String,
        position: u64,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PriorAttempt {
    pub attempt: String,
    pub sequence: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    Completed,
    Failed,
    Refused,
    Incomplete,
    Cancelled,
}

impl Outcome {
    fn name(self) -> &'static str {
        match self {
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Refused => "refused",
            Self::Incomplete => "incomplete",
            Self::Cancelled => "cancelled",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum AssistantResult {
    Command { command: String },
    Answer { text: String },
    NeedContext { text: String },
}

fn identifier(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
}

impl Frame {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.version != 1 {
            return Err("unsupported assistant event version");
        }
        if ![&self.session, &self.turn, &self.attempt]
            .into_iter()
            .all(|id| identifier(id))
        {
            return Err("assistant session, turn, and attempt must be stable identifiers");
        }
        if (self.sequence == 0) != matches!(self.event, EventKind::Request { .. }) {
            return Err("only an assistant request belongs at sequence zero");
        }
        let raw = match &self.event {
            EventKind::Request {
                provider,
                raw_base64,
                evidence,
                retry_of,
                ..
            } => {
                if provider.is_empty()
                    || retry_of.as_ref().is_some_and(|prior| {
                        !identifier(&prior.attempt)
                            || prior.attempt == self.attempt
                            || prior.sequence == 0
                    })
                {
                    return Err("invalid assistant provider or retry identity");
                }
                if evidence.iter().any(|item| matches!(item, Evidence::Sinex { reference, position }
                    if *position == 0 || reference.strip_prefix("sinex:ev/").is_none_or(str::is_empty)))
                {
                    return Err("a Sinex event needs a citation and positive read position");
                }
                Some(raw_base64)
            }
            EventKind::Chunk { raw_base64 } => Some(raw_base64),
            EventKind::Outcome {
                status,
                raw_base64,
                result,
                ..
            } => {
                if (*status == Outcome::Completed) != result.is_some() {
                    return Err("only a completed assistant outcome carries a result");
                }
                raw_base64.as_ref()
            }
            _ => None,
        };
        if let Some(raw) = raw {
            if raw.len() > MAX_FRAME
                || base64::engine::general_purpose::STANDARD
                    .decode(raw)
                    .is_err()
            {
                return Err("assistant original bytes must be bounded standard base64");
            }
        }
        Ok(())
    }
}

impl EventKind {
    pub fn follows(&self, previous: &Self) -> bool {
        match self {
            Self::Request { .. } => false,
            Self::Chunk { .. } | Self::Outcome { .. } => {
                matches!(previous, Self::Request { .. } | Self::Chunk { .. })
            }
            Self::ProposalAccepted => matches!(
                previous,
                Self::Outcome {
                    status: Outcome::Completed,
                    result: Some(AssistantResult::Command { .. }),
                    ..
                }
            ),
            Self::Escalated { .. } => {
                matches!(previous, Self::Outcome { .. } | Self::ProposalAccepted)
            }
        }
    }

    pub fn terminal(&self) -> bool {
        matches!(self, Self::Outcome { .. })
    }
}

/// The receiver fixes this namespace and the author before admitting bytes.
#[derive(Serialize, Deserialize)]
pub struct Original {
    pub scope: String,
    pub author: Authorship,
    pub frame: Frame,
}

impl Original {
    pub fn session(&self) -> SessionId {
        crate::document::session_id(ORIGIN, &format!("{}:{}", self.scope, self.frame.session))
            .expect("a validated native assistant session")
    }

    pub fn input(&self) -> String {
        self.session().to_string()
    }

    pub fn event_id(&self, attempt: &str, sequence: u64) -> String {
        let key = format!(
            "{}:{}:{}:{attempt}:{sequence}",
            self.scope, self.frame.session, self.frame.turn,
        );
        format!("native-assistant/{}", BlobHash::of(key.as_bytes()))
    }

    fn message_id(&self, sequence: u64) -> polylogue_model::MessageId {
        crate::document::message_id(
            ORIGIN,
            &format!(
                "{}:{}:{}:{}:{sequence}",
                self.scope, self.frame.session, self.frame.turn, self.frame.attempt,
            ),
        )
        .expect("a validated native assistant message")
    }
}

pub(crate) fn open(_: &std::path::Path) -> Option<Parse> {
    Some(Parse::Lines(Box::new(Assistant)))
}

struct Assistant;

impl Parser for Assistant {
    type ParserState = ();

    fn kind(&self, _: &polylogue_model::Json) -> String {
        ORIGIN.into()
    }

    fn parse_record(
        &self,
        _state: &mut (),
        record: crate::lines::Record<'_>,
        value: &polylogue_model::Json,
        out: &mut Output,
        records: &mut Records,
    ) -> RecordOutcome {
        let Ok(original) = Original::deserialize(value) else {
            return RecordOutcome::unreadable("invalid assistant frame");
        };
        // Serde checks this native schema. The full frame stays in its extent,
        // with provider bytes intentionally outside the search projection.
        static FRAME: crate::fields::Fields = crate::fields::Fields::new(
            ORIGIN,
            &[("", crate::fields::Rule::ReadWhole("native frame"))],
        );
        records.fields(ORIGIN, value, &FRAME);
        let frame = &original.frame;
        if let Err(reason) = frame.validate() {
            return RecordOutcome::unreadable(reason);
        }
        let end = record.offset + record.bytes.len() as u64;
        let session_id = original.session();
        let mut session = Session::new(session_id.clone(), SessionKind::Main);
        let request_message = original.message_id(0);
        let at = frame.at;
        let quality = if at.is_some() {
            TimeQuality::Intrinsic
        } else {
            TimeQuality::Unknown
        };
        let (kind, data, message) = match &frame.event {
            EventKind::Request {
                prompt,
                cwd,
                provider,
                model,
                evidence,
                retry_of,
                ..
            } => {
                session.cwd.extend(cwd.iter().cloned());
                (
                    "assistant_request",
                    serde_json::json!({ "provider": provider, "model": model, "evidence": evidence, "retry_of": retry_of }),
                    Some((
                        Role::User,
                        prompt.clone(),
                        model.clone(),
                        Usage::default(),
                        None,
                        None,
                    )),
                )
            }
            EventKind::Chunk { .. } => ("assistant_chunk", serde_json::json!({}), None),
            EventKind::Outcome {
                status,
                result,
                model,
                usage,
                cost_usd,
                ..
            } => {
                let text = match result {
                    Some(AssistantResult::Command { command }) => command.clone(),
                    Some(
                        AssistantResult::Answer { text } | AssistantResult::NeedContext { text },
                    ) => text.clone(),
                    None => format!("Model attempt {}", status.name()),
                };
                (
                    "assistant_outcome",
                    serde_json::json!({ "status": status, "result": result.as_ref().map(|result| match result {
                        AssistantResult::Command { .. } => "command",
                        AssistantResult::Answer { .. } => "answer",
                        AssistantResult::NeedContext { .. } => "need_context",
                    }) }),
                    Some((
                        Role::Assistant,
                        text,
                        model.clone(),
                        usage.clone().unwrap_or_default(),
                        Some(status.name().into()),
                        cost_usd.clone(),
                    )),
                )
            }
            EventKind::ProposalAccepted => {
                ("assistant_proposal_accepted", serde_json::json!({}), None)
            }
            EventKind::Escalated { session } => (
                "assistant_escalated",
                serde_json::json!({"session": session}),
                None,
            ),
        };
        out.sessions.push(session);
        if let Some((role, text, model, usage, stop_reason, reported_cost_usd)) = message {
            out.messages.push(MessageRow {
                offset: record.offset,
                end,
                id_kind: IdKind::Native,
                page_text: false,
                response: None,
                message: Message {
                    id: original.message_id(frame.sequence),
                    session: session_id.clone(),
                    parent: (frame.sequence != 0).then_some(request_message.clone()),
                    role,
                    at,
                    at_quality: quality,
                    at_precision: at.map(|_| Precision::Instant),
                    at_until: None,
                    model,
                    prompt_kind: (role == Role::User).then_some(PromptKind::Prose),
                    blocks: vec![Block::Text { text }],
                    usage,
                    stop_reason,
                    reported_cost_usd,
                    duration_ms: None,
                    production: Default::default(),
                    attrs: Default::default(),
                },
                attributes: Default::default(),
            });
        }
        out.events.push(
            Event {
                session: Some(session_id),
                kind: kind.into(),
                at,
                at_quality: quality,
                at_precision: at.map(|_| Precision::Instant),
                at_until: None,
                after: Some(request_message),
                range: Some((record.offset, end)),
                data: serde_json::json!({
                    "session": frame.session, "turn": frame.turn, "attempt": frame.attempt,
                    "sequence": frame.sequence, "author": original.author, "detail": data,
                }),
            }
            .into(),
        );
        RecordOutcome::Used
    }
}
