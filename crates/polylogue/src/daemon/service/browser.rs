//! What the browser extension and the operator ask about web chats: chat
//! actions (`send`, `start --in` and `answer` make them, the extension
//! claims and reports), import jobs (`import PROVIDER` starts and stops
//! them, the extension claims and reports), and what the archive holds of
//! captured conversations. Every change goes through the one writer
//! ([`polylogue_store::chat_actions`], [`polylogue_store::import_jobs`]).

use super::{Daemon, browser_refusal, store_error};
use crate::browser::{actions, import_job};
use crate::cli::print;
use crate::daemon::Failure;
use crate::daemon::handler::{Call, Operation, Policy};
use crate::protocol::browser as protocol;
use base64::Engine as _;
use command_surface::{Answer, TextStyle};
use polylogue_model::authored::RunsHere;
use polylogue_model::user::{
    ChatClaim as Claim, ChatUpdate, ImportJobStatus, UserOutcome, UserWrite,
};
use polylogue_model::{MessageId, Reference};
use polylogue_reading::operation::Invocation;
use polylogue_store::{Reader, StoreError, user_writes};

fn refused(e: &StoreError) -> Failure {
    match e {
        StoreError::ChatAction(code) | StoreError::ImportJob(code) => {
            let Some(code) = polylogue_model::Code::from_name(code) else {
                return crate::protocol::protocol_mismatch(
                    "browser action",
                    format!("unknown failure code {code:?}"),
                )
                .into();
            };
            Failure::new(code, actions::ChatActionRefusal(code).message())
        }
        other => Failure::store(other),
    }
}

pub(super) fn enabled(invocation: &Invocation, reader: &Reader<'_>) -> Result<bool, Failure> {
    match reader.setting_value("browser.actions", &invocation.machine) {
        Ok(Some(polylogue_model::settings::Value::Boolean(value))) => Ok(value),
        Ok(_) => Err(Failure::invalid(
            "browser.actions has no typed boolean value",
        )),
        Err(error) => Err(Failure::store(&error)),
    }
}

/// Writes `write`; `None` when it found nothing to claim. Callers pass an
/// ID when the writer's receipt owns the operation's retry identity.
fn apply(
    d: &Daemon,
    invocation: &Invocation,
    write: UserWrite,
    request_id: Option<&str>,
) -> Result<Option<UserOutcome>, Failure> {
    let writes = &d.writer();
    invocation.check_parent_lifetime()?;
    let request = invocation.request(
        request_id.map_or_else(user_writes::new_request_id, str::to_owned),
        write,
    );
    let preparation = user_writes::PreparationContext::for_submission(
        &d.state_dir.join(polylogue_sources::browser_capture::ORIGIN),
        &request,
    )
    .map_err(|error| refused(&error))?;
    let result = writes
        .archive()
        .user(polylogue_store::writer::CheckedRequest {
            request,
            scope: None,
            preparation,
            parent: invocation.parent_lifetime(),
        });
    match result {
        Ok(outcome) => Ok(Some(outcome)),
        Err(StoreError::NotFound(_)) => Ok(None),
        Err(e) => Err(refused(&e)),
    }
}

/// Writes `write`, then answers with the chat action it names.
pub(super) fn chat_then_view(
    d: &Daemon,
    invocation: &Invocation,
    write: UserWrite,
    request_id: Option<&str>,
) -> Answer<protocol::ChatAnswer> {
    let grant = match &write {
        UserWrite::ChatClaim { by } => request_id.map(|generation| protocol::ChatGrant::Prepare {
            claim: Claim {
                by: by.clone(),
                generation: generation.into(),
            },
        }),
        UserWrite::ChatUpdate { claim, update, .. } => match update.as_ref() {
            ChatUpdate::BeginSubmit { binding } => Some(protocol::ChatGrant::Submit {
                claim: claim.clone(),
                binding: binding.clone(),
            }),
            _ => None,
        },
        _ => None,
    };
    let outcome = match apply(d, invocation, write, request_id) {
        Ok(Some(outcome)) => outcome,
        Ok(None) => {
            return Answer::ok(protocol::ChatAnswer::Current(protocol::ChatCurrent {
                enabled: None,
                grant: None,
                action: None,
            }));
        }
        Err(failure) => return failure.answer(),
    };
    let reader = match d.reads.reader() {
        Ok(reader) => reader,
        Err(e) => return store_error(&e),
    };
    match reader.chat_action(&outcome.id) {
        Ok(Some(action)) => match actions::view(&action, invocation.at.unix_ms()) {
            Ok(action) => {
                let answer = Answer::ok(protocol::ChatAnswer::Current(protocol::ChatCurrent {
                    enabled: None,
                    grant: if outcome.repeat { None } else { grant },
                    action: Some(Box::new(action)),
                }));
                if outcome.repeat && request_id.is_some() {
                    answer.with_note("repeats the decision this request ID already recorded")
                } else {
                    answer
                }
            }
            Err(error) => unreadable_request(&error).answer(),
        },
        Ok(None) => browser_refusal(actions::ChatActionRefusal(
            polylogue_model::Code::UnknownChatAction,
        )),
        Err(e) => store_error(&e),
    }
}

/// `request` is the caller's request ID when its receipt owns the retry of
/// this write. A claim always starts a generation of its own.
fn import_job_then_view(
    d: &Daemon,
    invocation: &Invocation,
    write: UserWrite,
    request: Option<&str>,
) -> Answer<protocol::ImportJobAnswer> {
    let generation =
        matches!(write, UserWrite::ImportJobClaim { .. }).then(user_writes::new_request_id);
    // A request ID with a receipt replays that receipt, however long ago it
    // was accepted; the answer says so rather than acting again.
    let earlier = match request.map(|id| d.writer().archive().committed_for(id)) {
        Some(Ok(receipt)) => receipt.map(|receipt| receipt.request.at),
        Some(Err(e)) => return refused(&e).answer(),
        None => None,
    };
    let outcome = match apply(d, invocation, write, generation.as_deref().or(request)) {
        Ok(Some(outcome)) => outcome,
        Ok(None) => {
            return Answer::ok(protocol::ImportJobAnswer::Current(
                protocol::ImportJobCurrent {
                    job: None,
                    claim: None,
                    repeat: false,
                },
            ));
        }
        Err(failure) => return failure.answer(),
    };
    let reader = match d.reads.reader() {
        Ok(reader) => reader,
        Err(e) => return store_error(&e),
    };
    let claim = match generation
        .map(|id| reader.import_claim(&outcome.id, &id))
        .transpose()
    {
        Ok(claim) => claim,
        Err(e) => return refused(&e).answer(),
    };
    match reader.current_import_job(&outcome.id) {
        Ok(Some(job)) => {
            let answer = Answer::ok(protocol::ImportJobAnswer::Current(
                protocol::ImportJobCurrent {
                    job: Some(Box::new(import_job::view(&job, invocation.at.unix_ms()))),
                    claim,
                    repeat: earlier.is_some(),
                },
            ));
            match earlier {
                Some(at) => answer.with_note(format!(
                    "repeats the request this request ID already recorded at {at}; \
                     a new request ID acts again"
                )),
                None => answer,
            }
        }
        Ok(None) => browser_refusal(actions::ChatActionRefusal(
            polylogue_model::Code::UnknownImportJob,
        )),
        Err(e) => store_error(&e),
    }
}

/// `import PROVIDER`: starts the provider's import job, or answers the one
/// that has not ended; `cancel` stops that one; `wait` returns once the job
/// finishes, fails, is cancelled or paused, or the time passes.
pub(super) fn import_provider(
    call: &Call<'_>,
    arguments: &crate::protocol::import::Arguments,
    provider: &str,
) -> Result<Answer<protocol::ImportJobAnswer>, Failure> {
    let (d, invocation) = (call.daemon, call.invocation);
    if arguments.origin.is_some() || arguments.dry_run {
        return Err(Failure::bad_request(
            "--origin and --dry-run read files; a provider import takes --since, --cancel and --wait",
        ));
    }
    if let Some(id) = &arguments.job {
        if arguments.since.is_some() || (arguments.cancel && arguments.wait.is_some()) {
            return Err(Failure::bad_request(
                "--job observes or cancels an accepted import, without --since",
            ));
        }
        let now = d.clock.now_ms();
        let job = read_import_job(call, id, provider)?;
        return if arguments.cancel {
            Ok(import_job_then_view(
                d,
                invocation,
                UserWrite::ImportJobCancel { job: job.id },
                Some(call.request_id),
            ))
        } else if let Some(wait) = &arguments.wait {
            wait_for_job(call, arguments, id, provider, wait)
        } else {
            Ok(Answer::ok(import_job_answer(&job, now)))
        };
    }
    if !arguments.cancel {
        let answer =
            match import_job::new_job(call.request_id, provider, arguments.since.as_deref()) {
                Ok(new) => import_job_then_view(
                    d,
                    invocation,
                    UserWrite::ImportJobStart(new),
                    Some(call.request_id),
                ),
                Err(refusal) => return Ok(browser_refusal(refusal)),
            };
        let started = match &answer.outcome {
            command_surface::Outcome::Ok(protocol::ImportJobAnswer::Current(current)) => {
                current.job.as_ref().map(|job| job.id.clone())
            }
            _ => None,
        };
        return match (&arguments.wait, started) {
            (Some(wait), Some(job)) => wait_for_job(call, arguments, &job, provider, wait),
            _ => Ok(answer),
        };
    }
    if arguments.wait.is_some() || arguments.since.is_some() {
        return Err(Failure::bad_request(
            "--cancel takes neither --wait nor --since",
        ));
    }
    // A retry stops the job its first attempt chose, not whichever job is
    // running now.
    let chosen = match d.writer().archive().committed_for(call.request_id) {
        Ok(Some(receipt)) => match receipt.request.write {
            UserWrite::ImportJobCancel { job }
                if call
                    .reader()?
                    .import_job(&job)?
                    .is_some_and(|stopped| stopped.provider == provider) =>
            {
                Some(job)
            }
            _ => return Err(Failure::conflict(call.request_id)),
        },
        Ok(None) => None,
        Err(e) => return Err(refused(&e)),
    };
    let job = match chosen {
        Some(job) => job,
        None => {
            let now = invocation.at.unix_ms();
            let running = call.reader()?.import_jobs()?.into_iter().rev().find(|job| {
                job.provider == provider
                    && job.execution == RunsHere::Live
                    && !job.status(now).0.ended()
            });
            let Some(job) = running else {
                return Err(Failure::not_found(format!(
                    "no import of {provider} is running; start one with `polylogue import {provider}`"
                )));
            };
            job.id
        }
    };
    Ok(import_job_then_view(
        d,
        invocation,
        UserWrite::ImportJobCancel { job },
        Some(call.request_id),
    ))
}

/// Waits for an import job to stop running. A wait that runs out of time
/// answers `empty` with the job as it stands and an exact-job observation
/// as its next call.
fn wait_for_job(
    call: &Call<'_>,
    arguments: &crate::protocol::import::Arguments,
    id: &str,
    provider: &str,
    wait: &str,
) -> Result<Answer<protocol::ImportJobAnswer>, Failure> {
    let duration = super::line::listing_wait(wait, call.caller.channel())?;
    let commits = super::wait::Commits::every(call.daemon);
    let until = super::wait::until(duration, commits.limit());
    loop {
        commits.check(call.daemon)?;
        let now = call.daemon.clock.now_ms();
        let job = read_import_job(call, id, provider)?;
        let status = job.status(now).0;
        let current = import_job_answer(&job, now);
        if status.ended() || status == ImportJobStatus::Paused {
            return Ok(Answer::ok(current));
        }
        if std::time::Instant::now() >= until {
            let mut observation = arguments.clone();
            observation.job = Some(id.into());
            observation.since = None;
            let arguments = serde_json::to_value(observation).map_err(Failure::internal)?;
            let again = match call.context()?.invocation().accepted_request() {
                Some(request) => command_surface::RunnableRequest {
                    arguments,
                    ..request.clone()
                },
                None => command_surface::RunnableRequest {
                    operation: "import".into(),
                    arguments,
                    request_id: call.request_id.into(),
                    deadline: Default::default(),
                    budget_tokens: call.budget,
                    cursor: None,
                    fresh: false,
                    format: Default::default(),
                },
            };
            return Ok(Answer::empty(current).with_next("wait again", again));
        }
        commits.next(Some(until), "import wait");
    }
}

fn read_import_job(
    call: &Call<'_>,
    id: &str,
    provider: &str,
) -> Result<polylogue_model::user::ImportJob, Failure> {
    call.reader()?
        .current_import_job(id)?
        .filter(|job| job.provider == provider && job.execution == RunsHere::Live)
        .ok_or_else(|| {
            Failure::new(
                polylogue_model::Code::UnknownImportJob,
                format!("no local {provider} import job {id}"),
            )
        })
}

fn import_job_answer(
    job: &polylogue_model::user::ImportJob,
    now: i64,
) -> protocol::ImportJobAnswer {
    protocol::ImportJobAnswer::Current(protocol::ImportJobCurrent {
        job: Some(Box::new(import_job::view(job, now))),
        claim: None,
        repeat: false,
    })
}

/// A stored chat action whose request is not a [`actions::ChatRequest`].
pub(super) fn unreadable_request(error: &serde_json::Error) -> Failure {
    Failure::new(
        polylogue_model::Code::Internal,
        format!("a stored chat action request is unreadable: {error}"),
    )
}

/// Stores each file's bytes as a blob and makes its attachment row.
pub(super) fn store_files(
    d: &Daemon,
    files: &[actions::ChatFile],
) -> Result<Vec<polylogue_model::user::ChatAttachment>, Failure> {
    let mut attachments = Vec::with_capacity(files.len());
    let mut bodies = Vec::with_capacity(files.len());
    for file in files {
        let body = d
            .archive
            .prepare_bytes(file.bytes.as_slice())
            .map_err(Failure::from)?;
        attachments.push(actions::attachment(file, body.hash()));
        bodies.push(body);
    }
    d.writer()
        .archive()
        .store_blobs(bodies)
        .map_err(Failure::from)?;
    Ok(attachments)
}

/// The browser handlers: each answers with the JSON view the extension reads.
macro_rules! browser {
    ($(#[$doc:meta])* $name:ident, $arguments:ty, $answer:ty, $print:expr, $policy:expr, |$args:ident, $call:ident| $body:expr) => {
        $(#[$doc])*
        pub(crate) struct $name;
        impl Operation for $name {
            type Arguments = $arguments;
            type Reply = $answer;
            const PRINT: fn(&Self::Reply, TextStyle) -> String = $print;
            fn policy(_: &Self::Arguments, _: polylogue_model::authorship::Channel) -> Result<Policy, Failure> {
                Ok($policy)
            }
            fn run($args: Self::Arguments, $call: &Call<'_>) -> Result<Answer<Self::Reply>, Failure> {
                Ok($body)
            }
        }
    };
}

browser!(
    /// The extension instance `by` takes the oldest queued chat action.
    ChatClaim,
    protocol::ChatClaim,
    protocol::ChatAnswer,
    print::json,
    Policy::WRITE,
    |a, call| {
        let reader = call.reader()?;
        let on = enabled(call.invocation, &reader)?;
        drop(reader);
        if !on {
            return Ok(Answer::ok(protocol::ChatAnswer::Current(protocol::ChatCurrent {enabled: Some(false), grant: None, action: None})));
        }
        chat_then_view(
            call.daemon,
            call.invocation,
            UserWrite::ChatClaim { by: a.by },
            Some(call.request_id),
        )
    }
);

browser!(
    ChatReport,
    protocol::ChatReport,
    protocol::ChatAnswer,
    print::json,
    Policy::WRITE,
    |a, call| {
        chat_then_view(
            call.daemon,
            call.invocation,
            UserWrite::ChatUpdate {
                action: a.id,
                claim: a.claim,
                update: Box::new(a.update),
            },
            Some(call.request_id),
        )
    }
);

browser!(
    /// The popup's Allow or Deny: the operator's answer to a held turn,
    /// through the same path as `answer allow|deny`.
    HeldTurnAnswer,
    protocol::HeldTurnAnswer,
    protocol::ChatAnswer,
    print::json,
    Policy::WRITE,
    |a, call| super::acts::web_chat::answer_action(call, &a.id, &a.value, a.reason)?
);

browser!(
    ChatAttachment,
    protocol::ChatAttachment,
    protocol::ChatAttachmentBytes,
    print::json,
    Policy::READ,
    |a, call| {
        let reader = call.reader()?;
        match reader.chat_attachment(
            &a.id,
            &a.attachment,
            &a.claim,
            &call.invocation.authorship,
            &call.invocation.machine,
            call.invocation.at.unix_ms(),
        ) {
            Ok((attachment, bytes)) => Answer::ok(protocol::ChatAttachmentBytes {
                media_type: attachment.media_type,
                bytes: base64::engine::general_purpose::STANDARD.encode(bytes),
            }),
            Err(e) => refused(&e).answer(),
        }
    }
);

browser!(
    ImportJobClaim,
    protocol::ImportJobClaim,
    protocol::ImportJobAnswer,
    print::json,
    Policy::WRITE,
    |a, call| {
        import_job_then_view(
            call.daemon,
            call.invocation,
            UserWrite::ImportJobClaim {
                by: a.by,
                deferred: a.deferred,
            },
            None,
        )
    }
);

browser!(
    /// A read-only check before each provider request, so cancellation or a
    /// successor's claim stops the import without appending an event.
    ImportJobCheck,
    protocol::ImportJobCheck,
    protocol::ImportJobHeld,
    print::json,
    Policy::READ,
    |a, call| {
        let reader = call.reader()?;
        let at = call.invocation.at.unix_ms();
        match reader.import_claim_held(&a.id, &a.by, &a.generation, at) {
            Ok(expires) => Answer::ok(protocol::ImportJobHeld { expires_in_ms: expires - at }),
            Err(e) => refused(&e).answer(),
        }
    }
);

browser!(
    ImportJobReport,
    protocol::ImportJobReport,
    protocol::ImportJobAnswer,
    print::json,
    Policy::WRITE,
    |a, call| {
        import_job_then_view(
            call.daemon,
            call.invocation,
            UserWrite::ImportJobReport {
                job: a.id,
                by: a.by,
                report: polylogue_model::user::ImportJobReport {
                    generation: a.report.generation,
                    kind: a.report.kind,
                    scope: a.report.scope,
                    counts: a.report.counts,
                    detail: a.report.detail,
                    historical_position: None,
                },
            },
            None,
        )
    }
);

browser!(
    Conversations,
    protocol::Conversations,
    protocol::ConversationsAnswer,
    print::json,
    Policy::READ,
    |a, call| {
        let reader = call.reader()?;
        let sessions: Vec<_> = a
            .ids
            .iter()
            .map(|id| polylogue_sources::browser_capture::session_for(&a.provider, id))
            .collect();
        let known: Vec<_> = sessions.iter().flatten().cloned().collect();
        let mut found = match reader.captured_sessions(&known) {
            Ok(found) => found.into_iter(),
            Err(e) => return Ok(store_error(&e)),
        };
        let conversations: Vec<_> = a
            .ids
            .iter()
            .zip(&sessions)
            .map(|(id, session)| {
                let held = session.as_ref().and_then(|_| found.next().flatten());
                protocol::ConversationState {
                    id: id.clone(),
                    session: session.as_ref().map(ToString::to_string),
                    messages: held.as_ref().map(|h| h.messages),
                    downloading: held.as_ref().map(|h| h.downloading),
                    files_missing: held.as_ref().map(|h| h.files_missing),
                    rendered_turns: held.as_ref().and_then(|h| h.rendered_turns.then_some(true)),
                    last_captured_at: held.and_then(|h| h.last_captured_at),
                }
            })
            .collect();
        Answer::ok(protocol::ConversationsAnswer {
            provider: a.provider,
            conversations,
        })
    }
);

browser!(
    ReaderUrl,
    protocol::ReaderUrl,
    protocol::ReaderAddress,
    print::json,
    Policy::READ,
    |_a, call| {
        let directory = call
            .daemon
            .config
            .paths
            .runtime_dir(&call.daemon.archive.root);
        let url =
            crate::web::access::reader_url_in(&directory).map_err(|error| match error.kind() {
                std::io::ErrorKind::NotFound | std::io::ErrorKind::NotConnected => {
                    Failure::refusal(polylogue_model::Reason::ReaderNotRunning {})
                }
                _ => Failure::io(error),
            })?;
        Answer::ok(protocol::ReaderAddress { url })
    }
);

impl protocol::SelectionNote {
    pub(crate) fn references(&self, request_id: &str) -> Result<(Reference, MessageId), Failure> {
        let source = self;
        if uuid::Uuid::parse_str(request_id).is_err()
            || self.body.trim().is_empty()
            || self.quote.trim().is_empty()
            || source.conversation_id.is_empty()
            || source.message_id.is_empty()
            || source.selected_at.parse::<jiff::Timestamp>().is_err()
        {
            return Err(Failure::refusal(polylogue_model::Reason::BadAnnotation {
                problem: "the note needs a request ID, a body, a selection and its source".into(),
            }));
        }
        let Ok(url) = reqwest::Url::parse(&source.page_url) else {
            return Err(Failure::refusal(polylogue_model::Reason::BadAnnotation {
                problem: "the source page URL is invalid".into(),
            }));
        };
        let Some((origin, chat)) = polylogue_sources::origin::by_extension_name(&source.provider)
            .and_then(|origin| origin.web.as_ref().map(|chat| (origin, chat)))
        else {
            return Err(Failure::refusal(polylogue_model::Reason::BadAnnotation {
                problem: "this provider has no selection-note target".into(),
            }));
        };
        let parts: Vec<_> = url.path().split('/').filter(|s| !s.is_empty()).collect();
        if url.scheme() != "https"
            || !url
                .host_str()
                .is_some_and(|host| chat.hosts.contains(&host))
            || !url.username().is_empty()
            || url.password().is_some()
            || url.port().is_some()
            || parts.len() != 2
            || parts[0] != chat.path
            || parts[1] != source.conversation_id
        {
            return Err(Failure::refusal(polylogue_model::Reason::BadAnnotation {
                problem: "the source page does not identify the supplied provider conversation"
                    .into(),
            }));
        }
        let Some(session) = polylogue_sources::browser_capture::session_for(
            &source.provider,
            &source.conversation_id,
        ) else {
            return Err(Failure::refusal(polylogue_model::Reason::BadAnnotation {
                problem: "the supplied conversation ID is invalid".into(),
            }));
        };
        let Ok(message) = MessageId::parse(&format!("{}:{}", origin.name, source.message_id))
        else {
            return Err(Failure::refusal(polylogue_model::Reason::BadAnnotation {
                problem: "the supplied message ID is invalid".into(),
            }));
        };
        Ok((Reference::Session(session), message))
    }
    pub(crate) fn annotation(
        &self,
        session: Reference,
        message: Reference,
    ) -> polylogue_model::annotation::NewAnnotation {
        use polylogue_model::annotation::{
            AnnotationKind, LinkRole, NewAnnotation, NewAnnotationLink,
        };
        NewAnnotation {
            kind: AnnotationKind::Note,
            key: None,
            value: Some(serde_json::Value::String(format!(
                "{}\n\nQuoted selection:\n{}\n\nSource: {}\nSelected at: {}",
                self.body, self.quote, self.page_url, self.selected_at
            ))),
            valid_until: None,
            links: [session, message]
                .into_iter()
                .map(|reference| NewAnnotationLink {
                    role: LinkRole::About,
                    reference,
                })
                .collect(),
        }
    }
}
