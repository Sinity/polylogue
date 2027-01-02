//! The reader's JSON API under `/api/v1/`: the same data as `--json`, one
//! route per command the table offers over HTTP, at its words joined by `/`
//! (`/api/v1/dev/sql`). A POST carries a JSON object body; a GET carries its
//! arguments as query parameters (a list argument repeats its name) and runs
//! only a request whose policy reads and leaves the archive unchanged.
//!
//! Each request is answered by the daemon's one `answer`, in a blocking
//! task. A reply with no events is one `application/json` body with the
//! answer's HTTP status; a reply whose first event was written is
//! `text/event-stream` with the shared frames, ending with its `answer`.

use super::{Lifetime, Web, json_answer};
use crate::commands::{COMMANDS, Command};
use crate::daemon::output::{Output, Sink, Spill, answer_frame};
use axum::Router;
use axum::extract::{Extension, Query, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response as HttpResponse};
use command_surface::{Answer, Failure, FailureKind, RunnableRequest};
use serde_json::Value;
use std::sync::Arc;
use tokio::sync::mpsc;

/// The commands offered over HTTP.
pub fn http_commands() -> impl Iterator<Item = &'static Command> {
    COMMANDS.iter().filter(|c| c.http)
}

pub fn routes() -> Router<Arc<Web>> {
    let mut router = Router::new();
    for c in http_commands() {
        let methods = axum::routing::post(
            move |State(web): State<Arc<Web>>,
                  Extension(lifetime): Extension<Lifetime>,
                  headers: HeaderMap,
                  body: String| async move {
                if !super::access::content_type(&headers, "application/json") {
                    return (
                        StatusCode::UNSUPPORTED_MEDIA_TYPE,
                        "a POST body is application/json",
                    )
                        .into_response();
                }
                let authorship = lifetime.authorship(&web.daemon.callers, c.writes);
                match body_request(c, &body, &authorship.author) {
                    Ok((request, claimed)) => {
                        respond(&web, request, lifetime.caller(&claimed, authorship)).await
                    }
                    Err(error) => json_answer(
                        &web,
                        crate::daemon::service::error(polylogue_model::Code::BadRequest, error),
                    ),
                }
            },
        )
        .get(
            move |State(web): State<Arc<Web>>,
                  Extension(lifetime): Extension<Lifetime>,
                  Query(pairs): Query<Vec<(String, String)>>| async move {
                match get_request(c, &pairs) {
                    Ok(request) => {
                        let caller = lifetime.caller(
                            &Default::default(),
                            lifetime.authorship(&web.daemon.callers, false),
                        );
                        respond(&web, request, caller).await
                    }
                    Err(failure) => json_answer(&web, Answer::error(failure)),
                }
            },
        );
        router = router.route(&c.http_path(), methods);
    }
    router.layer(axum::extract::DefaultBodyLimit::disable())
}

/// A POST takes the shared request or the operation's arguments. The calling
/// session belongs to the transport, outside those arguments.
fn body_request(
    c: &Command,
    body: &str,
    author: &command_surface::Author,
) -> Result<
    (
        command_surface::RunnableRequest,
        command_surface::CallerEvidence,
    ),
    String,
> {
    use serde_json::{Map, json};
    let mut object: Map<String, Value> = if body.trim().is_empty() {
        Map::new()
    } else {
        serde_json::from_str(body)
            .map_err(|error| format!("the body is not a JSON object: {error}"))?
    };
    let mut caller = command_surface::CallerEvidence::default();
    if let Some(session) = object.remove("session") {
        let session = session.as_str().ok_or("session must be text")?;
        caller.session = Some(
            command_surface::AgentSession::parse(session)
                .ok_or("session must name a harness and its session")?,
        );
    }
    if !object.contains_key("arguments") {
        let mut call = Map::new();
        for name in [
            "operation",
            "request_id",
            "deadline",
            "budget_tokens",
            "cursor",
            "fresh",
            "format",
        ] {
            if let Some(value) = object.remove(name) {
                call.insert(name.into(), value);
            }
        }
        call.insert("arguments".into(), Value::Object(object));
        object = call;
    }
    object.entry("operation").or_insert_with(|| json!(c.name));
    let derived = !object.contains_key("request_id");
    let mut request = crate::commands::declarations()
        .parse_http_call(Value::Object(object), author)
        .map_err(|failure| failure.message)?;
    // The calling session binds `self`, so a request without its own ID is
    // a different request in each session: the same body sent to another
    // session must not repeat the first session's write.
    if derived && let Some(session) = &caller.session {
        request.request_id = canonical_json::canonical_hash(
            "polylogue-http-session-request",
            &(&request.request_id, session.to_string()),
        )
        .map_err(|error| error.to_string())?
        .to_hex()
        .to_string();
    }
    if request.operation != c.name {
        return Err("route does not match operation".into());
    }
    Ok((request, caller))
}

/// A GET runs only what needs read access, as the declarations say, and
/// leaves the archive unchanged, as its policy says.
pub(super) fn get_request(
    c: &Command,
    pairs: &[(String, String)],
) -> Result<command_surface::RunnableRequest, Failure> {
    let request = query_request(c, pairs, None)?;
    read_request(c, request)
}

/// A stable route supplies exactly one selection and one read verb. It can
/// carry request options and read arguments, never another line or envelope.
pub(super) fn object_request(
    target: String,
    pairs: &[(String, String)],
) -> Result<RunnableRequest, Failure> {
    let row = super::line_row();
    let request = query_request(row, pairs, Some(target))?;
    read_request(row, request)
}

pub(super) fn read_request(
    c: &Command,
    request: RunnableRequest,
) -> Result<RunnableRequest, Failure> {
    if request.operation != c.name {
        return Err(Failure::new(
            FailureKind::BadRequest,
            "route does not match operation",
        ));
    }
    let policy = crate::daemon::handler::policy(
        c,
        &request.arguments,
        polylogue_model::authorship::Channel::Web,
    )
    .map_err(|failure| failure.error)?;
    let reads = crate::commands::declarations().request_access(&request)
        == Some(command_surface::Access::Read);
    // A canonical envelope and flat query fields have the same GET boundary.
    let read_steps = request.arguments["steps"].as_array().is_none_or(|steps| {
        steps
            .iter()
            .all(|step| matches!(step["verb"].as_str(), Some("read" | "brief")))
    });
    if !reads || !read_steps || policy.changes_archive {
        return Err(Failure::new(
            FailureKind::BadRequest,
            format!("use POST /api/v1{}", c.http_path()),
        ));
    }
    Ok(request)
}

/// A request from query pairs. A row with declared steps takes one step's
/// arguments as query values under their own names, beside the row's own
/// and the envelope's; `steps` names its verb.
fn query_request(
    c: &Command,
    pairs: &[(String, String)],
    target: Option<String>,
) -> Result<RunnableRequest, Failure> {
    let declarations = crate::commands::declarations();
    let id = polylogue_store::user_writes::new_request_id();
    let bad = |message| Failure::new(FailureKind::BadRequest, message);
    let mut verbs = pairs.iter().filter(|(name, _)| name == "steps");
    let verb = match (target.as_ref(), verbs.next()) {
        (Some(_), None) => "read",
        (None, Some((_, verb))) if verbs.next().is_none() => verb.as_str(),
        (None, None) => return declarations.parse_http_query(c.name, pairs, id),
        (None, Some(_)) => {
            return Err(bad(format!(
                "a GET carries one step; use POST /api/v1{} for several",
                c.http_path()
            )));
        }
        (Some(_), Some(_)) => return Err(bad("the route already supplies the read step".into())),
    };
    let steps = declarations
        .steps(c.name, "steps")
        .filter(|_| matches!(verb, "read" | "brief"))
        .ok_or_else(|| {
            bad(format!(
                "a GET carries only the read and brief steps, not {verb}; use POST /api/v1{}",
                c.http_path()
            ))
        })?;
    let fields = declarations.spec_named(c.name).expect("declared row");
    let mut line_pairs = Vec::new();
    let mut step_pairs = Vec::new();
    for (name, value) in pairs {
        if name == "steps" {
            continue;
        }
        if matches!(name.as_str(), "operation" | "arguments")
            || target.is_some()
                && (fields.argument(name).is_some()
                    || matches!(name.as_str(), "target" | "fixed_run"))
        {
            return Err(bad(format!(
                "the route already supplies the operation and step; unexpected {name}"
            )));
        }
        if fields.argument(name).is_some()
            || matches!(
                name.as_str(),
                "request_id" | "deadline" | "budget_tokens" | "fresh"
            )
        {
            line_pairs.push((name.clone(), value.clone()));
        } else {
            step_pairs.push((name.clone(), value.clone()));
        }
    }
    let step = steps.parse_http_step(verb, &step_pairs)?;
    let mut request = declarations.parse_http_query(c.name, &line_pairs, id)?;
    if let Some(target) = target {
        request.arguments["selection"] = target.into();
    }
    request.arguments["steps"] = Value::Array(vec![step]);
    Ok(request)
}

/// One piece of a reply on its way from the blocking task to the response.
enum ReplyPiece {
    Bytes(Vec<u8>),
    /// A reply with no events.
    Answer(Box<Answer<Value>>),
}

/// The response side of a reply as a [`Sink`].
struct Channel(mpsc::Sender<ReplyPiece>);

impl Sink for Channel {
    fn try_send(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        match self.0.try_send(ReplyPiece::Bytes(bytes.to_vec())) {
            Ok(()) => Ok(bytes.len()),
            Err(mpsc::error::TrySendError::Full(_)) => Ok(0),
            Err(mpsc::error::TrySendError::Closed(_)) => Err(gone()),
        }
    }
    fn send(&mut self, bytes: &[u8], until: Option<std::time::Instant>) -> std::io::Result<()> {
        let piece = match self.0.try_send(ReplyPiece::Bytes(bytes.to_vec())) {
            Ok(()) => return Ok(()),
            Err(mpsc::error::TrySendError::Closed(_)) => return Err(gone()),
            Err(mpsc::error::TrySendError::Full(piece)) => piece,
        };
        let Some(until) = until else {
            return self
                .0
                .blocking_send(piece)
                .map_err(|mpsc::error::SendError(_)| gone());
        };
        // Past the deadline the client gets only what it took at once.
        let until = tokio::time::Instant::from_std(until);
        match tokio::runtime::Handle::current()
            .block_on(tokio::time::timeout_at(until, self.0.send(piece)))
        {
            Ok(sent) => sent.map_err(|mpsc::error::SendError(_)| gone()),
            Err(_) => Err(std::io::ErrorKind::TimedOut.into()),
        }
    }
}

fn gone() -> std::io::Error {
    std::io::ErrorKind::BrokenPipe.into()
}

/// One HTTP reply: until its first event it may still be a JSON answer.
struct Reply {
    spill: Option<Spill<Channel>>,
    streaming: bool,
}

impl Output for Reply {
    fn events(&mut self, frames: &[u8]) -> std::io::Result<()> {
        self.streaming = true;
        self.spill.as_mut().ok_or_else(gone)?.write(frames)
    }

    fn flush(&mut self, until: Option<std::time::Instant>) -> std::io::Result<()> {
        self.spill.as_mut().ok_or_else(gone)?.flush(until)
    }

    fn answer(
        &mut self,
        answer: Answer<Value>,
        until: Option<std::time::Instant>,
    ) -> std::io::Result<()> {
        let mut spill = self.spill.take().ok_or_else(gone)?;
        if self.streaming {
            spill.write(&answer_frame(&answer)?)?;
            spill.finish(until).map(drop)
        } else {
            let Channel(sender) = spill.finish(until)?;
            sender
                .blocking_send(ReplyPiece::Answer(Box::new(answer)))
                .map_err(|mpsc::error::SendError(_)| gone())
        }
    }
}

/// A complete answer or the stream already in progress.
pub(super) enum HttpReply {
    Answer(Box<Answer<Value>>),
    Stream(HttpResponse),
}

/// Answers one request in a blocking task. Dropping the response before
/// the reply ends cancels the request.
pub(super) async fn execute(
    web: &Arc<Web>,
    request: command_surface::RunnableRequest,
    caller: crate::operation::Caller,
) -> HttpReply {
    let (sender, mut pieces) = mpsc::channel(16);
    let cancel = polylogue_store::cancellation::CancelOnDrop::new(caller.stop.clone());
    let daemon = Arc::clone(&web.daemon);
    let staging = daemon.archive.staging_dir();
    tokio::task::spawn_blocking(move || {
        let mut reply = Reply {
            spill: Some(Spill::new(Channel(sender), staging)),
            streaming: false,
        };
        crate::daemon::handler::answer(&daemon, &request, &caller, &mut reply);
    });
    match pieces.recv().await {
        Some(ReplyPiece::Answer(answer)) => {
            let mut cancel = cancel;
            cancel.disarm();
            HttpReply::Answer(answer)
        }
        Some(ReplyPiece::Bytes(first)) => HttpReply::Stream(
            (
                [
                    (header::CONTENT_TYPE, "text/event-stream"),
                    (header::CACHE_CONTROL, "no-cache"),
                ],
                axum::body::Body::from_stream(tokio_util::io::ReaderStream::new(EventBody {
                    pieces,
                    pending: first,
                    offset: 0,
                    _cancel: cancel,
                })),
            )
                .into_response(),
        ),
        None => HttpReply::Answer(Box::new(
            crate::daemon::Failure::internal("the request ended without an answer").answer(),
        )),
    }
}

pub(super) async fn respond(
    web: &Arc<Web>,
    mut request: command_surface::RunnableRequest,
    caller: crate::operation::Caller,
) -> HttpResponse {
    // The program endpoint always serves JSON. Browser listings go through
    // the reader and can include discovery links beside an exact query.
    if request.operation == "rows"
        && request.arguments["steps"]
            .as_array()
            .is_none_or(Vec::is_empty)
    {
        request.format = command_surface::Format::Json;
    }
    match execute(web, request, caller).await {
        HttpReply::Answer(answer) => {
            let (status, bytes) = super::prepare_json_answer(web, *answer);
            (status, [(header::CONTENT_TYPE, "application/json")], bytes).into_response()
        }
        HttpReply::Stream(response) => response,
    }
}

/// The body of a streamed response; dropping it, as when the browser goes
/// away, cancels the request.
struct EventBody {
    pieces: mpsc::Receiver<ReplyPiece>,
    pending: Vec<u8>,
    offset: usize,
    _cancel: polylogue_store::cancellation::CancelOnDrop,
}

impl tokio::io::AsyncRead for EventBody {
    fn poll_read(
        self: std::pin::Pin<&mut Self>,
        context: &mut std::task::Context<'_>,
        buffer: &mut tokio::io::ReadBuf<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        let this = self.get_mut();
        loop {
            if this.offset < this.pending.len() {
                let end = this
                    .pending
                    .len()
                    .min(this.offset.saturating_add(buffer.remaining()));
                buffer.put_slice(&this.pending[this.offset..end]);
                this.offset = end;
                return std::task::Poll::Ready(Ok(()));
            }
            match std::task::ready!(this.pieces.poll_recv(context)) {
                Some(ReplyPiece::Bytes(bytes)) => {
                    this.pending = bytes;
                    this.offset = 0;
                }
                Some(ReplyPiece::Answer(..)) | None => return std::task::Poll::Ready(Ok(())),
            }
        }
    }
}

#[cfg(test)]
mod tests;
