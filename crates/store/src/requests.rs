//! Request attribution from Claude Code's physical response records.
//! The harness's request reference and the API server's ID are distinct.
use crate::events::{SESSION_EVENT_COLUMNS, session_event};
use crate::{Reader, Result, StoreError};
use polylogue_model::bundle::InputEventRecord;
use polylogue_model::{MessageId, SessionId, Timestamp};
use rusqlite::{OptionalExtension as _, params};
use serde::{Deserialize, de::IgnoredAny};
use serde_json::Value;
use serde_json::value::RawValue;
use std::io::BufReader;
use std::sync::Arc;

mod history;
pub use history::{DigestMatch, History, Instruction, InstructionRevision, RequestMessage};

const CLAUDE_CODE: &str = polylogue_sources::claude_code::ORIGIN;

#[derive(Debug)]
pub enum RequestAttribution {
    NotRecorded,
    OriginalUnavailable,
    Missing {
        request_ref: String,
    },
    Conflict {
        request_ref: Option<String>,
        conflicting: [String; 2],
    },
    ConflictingParts([String; 2]),
    Recorded(Box<RecordedRequest>),
}

/// The request edge and block count of one native Claude record. Claude's
/// parser keeps one block per content array member and one for a scalar.
#[derive(Deserialize)]
struct Part {
    #[serde(rename = "requestRef", default)]
    request: Value,
    #[serde(default)]
    timestamp: Value,
    message: PartMessage,
}

#[derive(Deserialize)]
struct PartMessage {
    #[serde(default)]
    content: Option<Box<RawValue>>,
}

impl Part {
    fn blocks(&self) -> serde_json::Result<u64> {
        match self.message.content.as_deref().map(RawValue::get) {
            None => Ok(0),
            Some(content) if content.starts_with('[') => {
                serde_json::from_str::<Vec<IgnoredAny>>(content).map(|blocks| blocks.len() as u64)
            }
            Some(_) => Ok(1),
        }
    }

    fn time(&self) -> Option<i64> {
        Timestamp::parse_rfc3339(self.timestamp.as_str()?).map(Timestamp::unix_ms)
    }
}

struct Original {
    session_pk: i64,
    input_pk: i64,
    input: String,
    chain: i64,
    start: u64,
    end: u64,
    name: String,
    user_side: bool,
    native: bool,
}

enum Membership {
    Known {
        request: Option<String>,
        at: Option<i64>,
    },
    Unavailable,
    Conflict([String; 2]),
}

/// A recorded request and the evidence for its named shape.
#[derive(Debug)]
pub struct RecordedRequest {
    pub request: InputEventRecord,
    pub shape: ShapeEvidence,
    pub history: History,
    pub attribution: RequestMatch,
}

#[derive(Debug, Clone, Copy)]
pub enum RequestMatch {
    Reference,
    Time,
}

#[derive(Debug)]
pub enum ShapeEvidence {
    Missing,
    Conflict([String; 2]),
    Recorded(Box<InputEventRecord>),
}

enum Selection {
    Missing,
    Conflict([String; 2]),
    Found(String),
}

enum Lookup<'a> {
    Request(&'a str),
    Shape(&'a str),
    Before(i64),
}

impl Lookup<'_> {
    fn kind(&self) -> &'static str {
        match self {
            Self::Request(_) | Self::Before(_) => "api_request",
            Self::Shape(_) => "api_request_shape",
        }
    }

    fn cutoff(&self) -> Option<i64> {
        match self {
            Self::Before(at) => Some(*at),
            _ => None,
        }
    }

    fn claim(&self, mut data: Value) -> Option<Value> {
        match self {
            Self::Request(id) if data["id"].as_str() != Some(id) => return None,
            Self::Shape(hash) => {
                return (data["shapeHash"].as_str() == Some(hash)).then(|| data["shape"].take());
            }
            _ => {}
        }
        // The clock is not part of the request payload. Equivalent copies
        // can carry different timestamps or follow different transcript rows.
        if let Some(fields) = data.as_object_mut() {
            fields.remove("timestamp");
        }
        Some(data)
    }
}

impl Reader<'_> {
    /// The message shown for a native record. A joined response part keeps
    /// its own reference even though the transcript has one response message.
    pub fn canonical_message_id(&self, id: &MessageId) -> Result<MessageId> {
        crate::chain_names::resolved_message(self.conn()?, id)
    }

    /// Attribute the original message record in the composed physical session.
    /// An explicit reference is authoritative even when clocks are absent or
    /// reversed. Only user-side anchors without that edge may use a clock.
    pub fn recorded_request(
        &self,
        session: &SessionId,
        message: &MessageId,
        selected_part: Option<&MessageId>,
        block: Option<u64>,
    ) -> Result<RequestAttribution> {
        use RequestAttribution::{Conflict, Missing, NotRecorded, Recorded};
        if session.origin().as_str() != CLAUDE_CODE {
            return Ok(NotRecorded);
        }
        let conn = self.conn()?;
        let anchor = conn
            .prepare_cached(
                "SELECT m.session_pk,p.input_pk,i.id,p.chain,p.source_start,
                        p.source_start+p.source_length,p.message_id,
                        m.written_by IN ('human','tool'),i.origin=?3
                 FROM message m JOIN message_parse p ON p.pk=m.statement_pk
                 JOIN session s ON s.pk=m.session_pk JOIN input_key i ON i.pk=p.input_pk
                 WHERE m.id=?1 AND s.id=?2 AND m.duplicate_of IS NULL",
            )?
            .query_row(
                params![message.to_string(), session.to_string(), CLAUDE_CODE],
                |r| {
                    Ok(Original {
                        session_pk: r.get(0)?,
                        input_pk: r.get(1)?,
                        input: r.get(2)?,
                        chain: r.get(3)?,
                        start: r.get(4)?,
                        end: r.get(5)?,
                        name: r.get(6)?,
                        user_side: r.get(7)?,
                        native: r.get(8)?,
                    })
                },
            )
            .optional()?;
        let Some(original) = anchor else {
            return Ok(NotRecorded);
        };
        let (request_ref, at) = match self.request_membership(&original, selected_part, block)? {
            Membership::Known { request, at } => (request, at),
            Membership::Unavailable => return Ok(RequestAttribution::OriginalUnavailable),
            Membership::Conflict(conflicting) => {
                return Ok(RequestAttribution::ConflictingParts(conflicting));
            }
        };
        let (lookup, attribution) = match (request_ref.as_deref(), at) {
            (Some(reference), _) => (Lookup::Request(reference), RequestMatch::Reference),
            (None, Some(at)) if original.user_side => (Lookup::Before(at), RequestMatch::Time),
            _ => return Ok(NotRecorded),
        };
        let event_id = match self.select_request_record(original.session_pk, lookup)? {
            Selection::Missing => {
                return Ok(request_ref.map_or(NotRecorded, |request_ref| Missing { request_ref }));
            }
            Selection::Conflict(conflicting) => {
                return Ok(Conflict {
                    request_ref,
                    conflicting,
                });
            }
            Selection::Found(event) => event,
        };
        let request = self.request_record(&event_id)?;
        let shape = match request.event.data["shapeHash"].as_str() {
            Some(hash) => {
                match self.select_request_record(original.session_pk, Lookup::Shape(hash))? {
                    Selection::Missing => ShapeEvidence::Missing,
                    Selection::Conflict(conflicting) => ShapeEvidence::Conflict(conflicting),
                    Selection::Found(event) => {
                        ShapeEvidence::Recorded(Box::new(self.request_record(&event)?))
                    }
                }
            }
            None => ShapeEvidence::Missing,
        };
        Ok(Recorded(Box::new(RecordedRequest {
            history: self.request_history(&event_id, &request.event.data, &shape)?,
            request,
            shape,
            attribution,
        })))
    }

    fn request_membership(
        &self,
        source: &Original,
        selected: Option<&MessageId>,
        block: Option<u64>,
    ) -> Result<Membership> {
        use Membership::{Conflict, Known, Unavailable};
        if !source.native {
            return Ok(Unavailable);
        }
        let selected = selected.map(ToString::to_string);
        let conn = self.conn()?;
        let mut statement = conn.prepare_cached(
            "SELECT name, source_start, source_start+source_length FROM message_alias
             WHERE input_pk=?1 AND chain=?2 AND target=?3
               AND source_start>=?4 AND source_start+source_length<=?5
             ORDER BY source_start,name",
        )?;
        let aliases = statement.query_map(
            params![
                source.input_pk,
                source.chain,
                source.name,
                source.start,
                source.end
            ],
            |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, u64>(1)?,
                    r.get::<_, u64>(2)?,
                ))
            },
        )?;
        let aliases =
            std::iter::once(Ok((source.name.clone(), source.start, source.end))).chain(aliases);
        let store = Arc::new(self.blob_reader()?);
        let catalog = self.archive().paths.inputs_db();
        let mut blocks = 0;
        let mut at = None;
        let mut first: Option<(String, String)> = None;
        for coordinates in aliases {
            let (name, start, end) = coordinates?;
            if selected.as_ref().is_some_and(|selected| selected != &name) {
                continue;
            }
            // The first statement's range can span later, interleaved
            // records. Deserialize exactly its first value, not the range.
            let chain = crate::blobs::StoredChain::load_on(
                conn,
                &catalog,
                &source.input,
                source.chain,
                start..end,
            )?;
            let bytes = BufReader::new(chain.reader_from(Arc::clone(&store), start)?);
            let part = serde_json::Deserializer::from_reader(bytes)
                .into_iter::<Part>()
                .next();
            let Some(Ok(part)) = part else {
                self.check()?;
                return Ok(Unavailable);
            };
            let request = part.request.as_str().filter(|id| !id.is_empty());
            if selected.is_some() {
                return Ok(Known {
                    request: request.map(str::to_owned),
                    at: part.time(),
                });
            }
            if let Some(ordinal) = block {
                let Ok(count) = part.blocks() else {
                    return Ok(Unavailable);
                };
                let end = blocks + count;
                if (blocks..end).contains(&ordinal) {
                    return Ok(Known {
                        request: request.map(str::to_owned),
                        at: part.time(),
                    });
                }
                blocks = end;
                continue;
            }
            if start == source.start {
                at = part.time();
            }
            if let Some(id) = request {
                match &first {
                    Some((part, held)) if held != id => {
                        return Ok(Conflict([
                            format!("message:{part}"),
                            format!("message:{name}"),
                        ]));
                    }
                    None => first = Some((name, id.to_owned())),
                    _ => {}
                }
            }
        }
        if selected.is_some() || block.is_some() {
            return Ok(Unavailable);
        }
        Ok(Known {
            request: first.map(|(_, id)| id),
            at,
        })
    }

    fn request_record(&self, id: &str) -> Result<InputEventRecord> {
        self.event_record(id)?
            .ok_or_else(|| StoreError::stored(0, "selected event disappeared"))
    }

    /// Decode candidate metadata in the reader's snapshot. Only a selected
    /// record needs its citations and any payload left in the original input.
    fn select_request_record(&self, session_pk: i64, lookup: Lookup<'_>) -> Result<Selection> {
        let conn = self.conn()?;
        let mut reader = crate::content::Reader::default();
        let cutoff = lookup.cutoff();
        let mut statement = conn.prepare_cached(&format!(
            "SELECT e.id,e.at,{SESSION_EVENT_COLUMNS}
             FROM event e INDEXED BY event_session JOIN event_parse p ON p.pk=e.statement_pk
             JOIN session s ON s.pk=e.session_pk
             WHERE e.session_pk=?1 AND e.kind=?2 AND (?3 IS NULL OR e.at<=?3)
             ORDER BY e.at DESC,e.id"
        ))?;
        let mut rows = statement.query(params![session_pk, lookup.kind(), cutoff])?;
        let mut first: Option<(String, Option<i64>, Value)> = None;
        while let Some(row) = rows.next()? {
            let at: Option<i64> = row.get(1)?;
            if let Some((_, first_at, _)) = &first
                && cutoff.is_some()
                && at != *first_at
            {
                break;
            }
            let event = session_event(conn, &mut reader, row, 2)?;
            let Some(claim) = lookup.claim(event.data) else {
                continue;
            };
            let id: String = row.get(0)?;
            match &first {
                None => first = Some((id, at, claim)),
                Some((earlier, _, held))
                    if held != &claim || (cutoff.is_some() && !claim["id"].is_string()) =>
                {
                    return Ok(Selection::Conflict([
                        format!("event:{earlier}"),
                        format!("event:{id}"),
                    ]));
                }
                Some(_) => {}
            }
        }
        Ok(first.map_or(Selection::Missing, |(id, _, _)| Selection::Found(id)))
    }
}
