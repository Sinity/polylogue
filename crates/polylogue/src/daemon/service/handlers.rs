//! The handlers of the archive's own commands: reads of state, authored
//! writes, imports and the advisory. The verbs of a line are in
//! `daemon::verbs`, acts on live sessions in `acts`, the browser extension's
//! in `browser`.
use super::{
    Failure, advisory_silence, context, delivery_event, error, query_targets_in, repeated_request,
    status, store_error, write, write_from_read,
};
use crate::brief::BriefRequest;
use crate::daemon::handler::{
    Call, ConnectionClass, DeadlineAnswer, Operation, Policy, ReadTimeLimit,
};
use crate::print;
use crate::protocol;
use crate::protocol::ProductCode as _;
use command_surface::{Answer, JsonSchema, TextStyle};
use polylogue_model::authorship::Channel;
use polylogue_model::user::UserWrite;
use polylogue_store::{archive::writer::Committed, user_writes::WriteResult};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::sync::mpsc::sync_channel;

/// The answer when the engine loop no longer takes requests.
fn loop_stopped<T>() -> Answer<T> {
    error(polylogue_model::Code::Internal, "the loop has stopped")
}

pub(crate) struct RebuildIndex;
impl Operation for RebuildIndex {
    type Arguments = crate::protocol::NoArguments;
    type Reply = polylogue_store::archive::writer::Position;

    fn policy(_: &Self::Arguments, _: Channel) -> Result<Policy, Failure> {
        Ok(Policy {
            bound: ReadTimeLimit::CallerOnly,
            class: ConnectionClass::Background,
            ..Policy::DERIVED_WRITE
        })
    }

    fn run(_: Self::Arguments, call: &Call<'_>) -> Result<Answer<Self::Reply>, Failure> {
        let daemon = call.daemon;
        let (reply, result) = sync_channel(1);
        let sent = daemon.loop_tx.lock().is_ok_and(|sender| {
            sender
                .send(polylogue_engine::LoopMsg::NewIndex {
                    parent: call.invocation.parent_lifetime(),
                    reply,
                })
                .is_ok()
        });
        if !sent {
            return Ok(loop_stopped());
        }
        match result.recv() {
            Ok(Ok(selected)) => Ok(match selected.sync {
                Ok(()) => Answer::ok(selected.through),
                Err(error) => Answer::error_after(selected.through, Failure::store(&error).error)
                    .with_note("The new index is serving. Directory sync failed, so its selection may not survive a crash."),
            }),
            Ok(Err(polylogue_engine::EngineError::Store(error))) => Ok(store_error(&error)),
            Ok(Err(failure)) => Ok(error(polylogue_model::Code::Io, failure)),
            Err(_) => Ok(loop_stopped()),
        }
    }
}

/// The operator's one action that has a held archive take authored writes.
pub(crate) struct AcceptWrites;
impl Operation for AcceptWrites {
    type Arguments = protocol::NoArguments;
    type Reply = protocol::status::WritesAccepted;
    const PRINT: fn(&Self::Reply, TextStyle) -> String = print::writes_accepted;

    fn policy(_: &Self::Arguments, _: Channel) -> Result<Policy, Failure> {
        Ok(Policy::DERIVED_WRITE)
    }

    fn run(_: Self::Arguments, call: &Call<'_>) -> Result<Answer<Self::Reply>, Failure> {
        if call.invocation.authorship.author != polylogue_model::Author::Operator {
            return Err(polylogue_model::Reason::AcceptWritesNeedsOperator {}.into());
        }
        let daemon = call.daemon;
        let were_held = daemon
            .archive
            .accept_authored_writes(|| super::start::resume_acts(daemon))?;
        if were_held {
            // The loop applies the markers it left; `status` drops the hold.
            if let Ok(sender) = daemon.loop_tx.lock() {
                sender.send(polylogue_engine::LoopMsg::Changed).ok();
            }
            daemon.status.changed();
        }
        Ok(Answer::ok(protocol::status::WritesAccepted { were_held }))
    }
}

pub(crate) struct Sql;
impl Operation for Sql {
    type Arguments = protocol::query::Sql;
    type Reply = protocol::query::SqlRows;
    fn policy(_: &Self::Arguments, _: Channel) -> Result<Policy, Failure> {
        Ok(Policy::READ)
    }
    fn run(arguments: Self::Arguments, call: &Call<'_>) -> Result<Answer<Self::Reply>, Failure> {
        let mut reader = call.reader()?;
        Ok(
            // Compiled under a read-only authorizer: a statement that writes,
            // creates temporary objects, attaches databases or sets pragmas is
            // refused before it runs.
            match reader.query_untrusted(&arguments.statement) {
                Ok(rows) if rows.is_empty() => Answer::empty(rows),
                Ok(rows) => Answer::ok(rows),
                Err(e) => error(polylogue_model::Code::Sql, e),
            },
        )
    }
}

/// Where `dev input` reads from.
enum Stored {
    /// A version of an input.
    Chain(i64),
    /// A body no input is named after; it has no versions.
    Body(polylogue_model::BlobHash),
}

pub(crate) struct StoredInput;
impl Operation for StoredInput {
    type Arguments = protocol::input::Arguments;
    type Reply = protocol::input::Page;

    fn policy(_: &Self::Arguments, _: Channel) -> Result<Policy, Failure> {
        Ok(Policy::READ)
    }

    fn run(arguments: Self::Arguments, call: &Call<'_>) -> Result<Answer<Self::Reply>, Failure> {
        use base64::Engine as _;
        let protocol::input::Arguments {
            input,
            offset,
            length,
            chain,
        } = arguments;
        let reader = call.reader()?;
        let source = match (reader.stored_input(&input, chain)?, chain) {
            (Some((chain, size)), _) => Some((Stored::Chain(chain), size)),
            (None, None) => match polylogue_model::BlobHash::parse(&input) {
                Ok(hash) => reader
                    .stored_body(&hash)?
                    .map(|size| (Stored::Body(hash), size)),
                Err(_) => None,
            },
            (None, Some(_)) => None,
        };
        let Some((source, size)) = source else {
            return Ok(error(
                polylogue_model::Code::NotFound,
                format!("the archive holds no such input or stored body: {input}"),
            ));
        };
        if offset > size {
            return Err(Failure::bad_request(format!(
                "the input holds {size} bytes"
            )));
        }
        let most = protocol::input::RANGE_BYTES;
        let length = length.unwrap_or(most).min(most);
        if length == 0 {
            return Err(Failure::bad_request("ask for at least one byte"));
        }
        let end = size.min(offset.saturating_add(length));
        let bytes = match &source {
            _ if end == offset => Vec::new(),
            Stored::Chain(chain) => {
                reader.stored_range(&input, *chain, offset, end, &reader.blob_reader()?)?
            }
            Stored::Body(hash) => reader.stored_body_range(hash, offset, end)?,
        };
        Ok(Answer::ok(protocol::input::Page {
            input,
            chain: match source {
                Stored::Chain(chain) => Some(chain),
                Stored::Body(_) => None,
            },
            size,
            offset,
            content_base64: base64::engine::general_purpose::STANDARD.encode(bytes),
            next_offset: (end < size).then_some(end),
        }))
    }
}

pub(crate) struct ImportStatus;
impl Operation for ImportStatus {
    type Arguments = protocol::import::StatusArguments;
    type Reply = protocol::import::Status;

    fn policy(_: &Self::Arguments, _: Channel) -> Result<Policy, Failure> {
        Ok(Policy::READ)
    }

    fn run(arguments: Self::Arguments, call: &Call<'_>) -> Result<Answer<Self::Reply>, Failure> {
        use polylogue_model::chain::{ChainFacts, ChainStatus, status};
        use polylogue_store::ParserContract;
        use polylogue_store::assets::ImportAssetState;

        if arguments.inputs.is_empty() {
            return Err(Failure::bad_request("name at least one imported input"));
        }
        let reader = call.reader()?;
        let position = reader.read_position()?;
        let input_names = arguments
            .inputs
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>();
        let summaries_pending = reader.import_inputs_with_pending_summaries(&input_names)?;
        let contracts = polylogue_engine::parser_contracts();
        let mut inputs = Vec::with_capacity(input_names.len());
        for (input, name) in arguments.inputs.into_iter().zip(input_names) {
            let stored = if let Some(input) = reader.imported_input(&name)? {
                let polylogue_store::ImportedInput {
                    origin,
                    not_expanded,
                    chain,
                } = input;
                let parser_version = contracts.iter().find_map(|contract| match contract {
                    ParserContract::Expected {
                        origin: expected,
                        version,
                    } if origin == *expected => Some(version.clone()),
                    _ => None,
                });
                let reads = reader.reads_input(&name, &origin)?;
                let parser_version = parser_version.filter(|_| reads);
                let state = status(
                    &chain.state,
                    &ChainFacts {
                        not_expanded,
                        stored: chain.stored,
                        parser: parser_version.clone(),
                        finished: true,
                    },
                );
                let assets = reader.imported_input_assets(&name)?;
                let counts = chain.state.counts();
                let records = reader.import_record_outcomes(&name, chain.chain, counts)?;
                Some(protocol::import::StoredInputStatus {
                    origin,
                    chain: chain.chain,
                    bytes: chain.stored,
                    parser_version,
                    checkpoint_version: chain.state.version().map(str::to_owned),
                    readable: matches!(state, ChainStatus::Done | ChainStatus::NoParser)
                        && matches!(assets, ImportAssetState::Ready)
                        && counts.unreadable == 0
                        && !summaries_pending.contains(&name),
                    state: state.name(),
                    assets: match assets {
                        ImportAssetState::Ready => None,
                        ImportAssetState::Pending => Some("pending".into()),
                        ImportAssetState::Failed(error) => Some(error),
                    },
                    records,
                })
            } else {
                None
            };
            inputs.push(protocol::import::InputStatus { input, stored });
        }
        Ok(Answer::ok(protocol::import::Status { position, inputs }))
    }
}

/// Completions at a UTF-8 byte offset in the full query text, with the
/// archive's values; or a setting's keys or values.
pub(crate) struct CompleteOperation;
impl Operation for CompleteOperation {
    type Arguments = protocol::complete::Arguments;
    type Reply = protocol::complete::Answer;
    fn policy(_: &Self::Arguments, _: Channel) -> Result<Policy, Failure> {
        Ok(Policy {
            class: ConnectionClass::Interactive,
            ..Policy::READ
        })
    }
    fn run(arguments: Self::Arguments, call: &Call<'_>) -> Result<Answer<Self::Reply>, Failure> {
        let text = arguments.text;
        let position = match arguments.position.map(usize::try_from).transpose() {
            Ok(position) => position.unwrap_or(text.len()),
            Err(_) => {
                return Ok(error(
                    polylogue_model::Code::BadRequest,
                    "completion position cannot be represented on this host",
                ));
            }
        };
        if position > text.len() || !text.is_char_boundary(position) {
            return Ok(error(
                polylogue_model::Code::BadRequest,
                "completion position must be a UTF-8 byte boundary within the query",
            ));
        }
        let reader = call.reader()?;
        let candidates = if arguments.setting {
            let machine = call.daemon.config.requests.machine();
            let authored = match reader.completion_setting_keys() {
                Ok(keys) => keys,
                Err(error) => return Ok(store_error(&error)),
            };
            match crate::completion::settings(arguments.key.as_deref(), &text, &authored, |key| {
                reader.setting_current(key, machine).map(Some)
            }) {
                Ok(candidates) => candidates,
                Err(error) => return Ok(store_error(&error)),
            }
        } else {
            match crate::completion::complete(&reader, &text, position) {
                Ok(candidates) => candidates,
                Err(error) => return Ok(store_error(&error)),
            }
        };
        Ok(if candidates.is_empty() {
            Answer::empty(candidates)
        } else {
            Answer::ok(candidates)
        })
    }
}

/// Whether a status request reads vector counts or runs verification: slow
/// work that takes the background class and no default deadline.
fn status_is_deep(arguments: &protocol::status::Arguments) -> bool {
    arguments.verify || arguments.vectors
}

pub(crate) struct Status;
impl Operation for Status {
    type Arguments = protocol::status::Arguments;
    type Reply = protocol::status::Answer;
    /// Status reads the daemon's snapshot and its own state and takes the
    /// reserved reader if any; vector counts and verification are slow work
    /// at idle priority with no default deadline, and so is a wait.
    fn policy(arguments: &Self::Arguments, channel: Channel) -> Result<Policy, Failure> {
        if arguments.manifest.is_some() && !arguments.verify {
            return Err(Failure::bad_request("--manifest requires --verify"));
        }
        if arguments.index && !arguments.verify {
            return Err(Failure::bad_request("--index requires --verify"));
        }
        if arguments.index && arguments.manifest.is_some() {
            return Err(Failure::bad_request(
                "--manifest lists stored revisions and cannot be combined with --index",
            ));
        }
        if arguments.line && status_is_deep(arguments) {
            return Err(Failure::bad_request(
                "--line cannot be combined with --verify or --vectors",
            ));
        }
        if arguments.wait.is_some() && (arguments.watch || arguments.verify) {
            return Err(Failure::bad_request(
                "--wait cannot be combined with --watch or --verify",
            ));
        }
        if arguments.after_changes.is_some() && arguments.wait.is_none() {
            return Err(Failure::bad_request("--after-changes needs --wait"));
        }
        if arguments.watch && (arguments.line || arguments.verify) {
            return Err(Failure::bad_request(
                "--watch cannot be combined with --line or --verify",
            ));
        }
        if arguments.watch && !crate::operation::command_line(channel) {
            return Err(Failure::bad_request(
                "--watch redraws a terminal and is available only on the command line",
            ));
        }
        if arguments.verify && !crate::operation::command_line(channel) {
            return Err(Failure::bad_request(
                "archive verification is available only on the command line",
            ));
        }
        Ok(if status_is_deep(arguments) {
            Policy {
                bound: ReadTimeLimit::CallerOnly,
                class: ConnectionClass::Background,
                ..Policy::READ
            }
        } else if arguments.wait.is_some() {
            Policy {
                bound: ReadTimeLimit::CallerOnly,
                pin_scope: false,
                class: ConnectionClass::Interactive,
                ..Policy::READ
            }
        } else {
            Policy {
                class: ConnectionClass::Interactive,
                ..Policy::READ
            }
        })
    }
    fn run(arguments: Self::Arguments, call: &Call<'_>) -> Result<Answer<Self::Reply>, Failure> {
        let manifest = arguments
            .manifest
            .as_deref()
            .map(|path| call.path(path, "manifest path"))
            .transpose()?;
        // Only vector counts take a reader, dropped before waiting for
        // idle-priority verification; everything else is the daemon's
        // snapshot and its own state.
        let vectors = status_is_deep(&arguments).then(|| {
            call.reader()
                .map_err(|failure| failure.error.message)
                .and_then(|reader| {
                    reader
                        .vectors()
                        .and_then(|vectors| vectors.status())
                        .map_err(|error| error.to_string())
                })
        });
        let status = match &arguments.wait {
            Some(wait) => {
                let wait = super::line::listing_wait(wait, call.caller.channel())?;
                status::wait(call, wait, arguments.after_changes, || {
                    status::answer(
                        call.daemon,
                        vectors.clone(),
                        arguments.log,
                        arguments.details,
                    )
                })?
            }
            None => status::answer(call.daemon, vectors, arguments.log, arguments.details),
        };
        if !arguments.verify || status.value().is_none() {
            return Ok(status);
        }
        let checked = if arguments.index {
            super::super::verify::run_index(call.daemon)
        } else {
            super::super::verify::run(call.daemon, manifest.as_deref())
        };
        Ok(status::with_verification(call.daemon, status, checked))
    }
}

/// Pages of the language, a verb's fields, or the full reference.
pub(crate) struct Help;
impl Operation for Help {
    type Arguments = protocol::help::Arguments;
    type Reply = crate::explain::HelpPage;
    fn policy(_: &Self::Arguments, _: Channel) -> Result<Policy, Failure> {
        Ok(Policy {
            pages: true,
            ..Policy::READ
        })
    }
    const PRINT: fn(&Self::Reply, TextStyle) -> String = crate::explain::print;
    fn run(arguments: Self::Arguments, call: &Call<'_>) -> Result<Answer<Self::Reply>, Failure> {
        crate::explain::page(arguments, call.cursor).map(Answer::ok)
    }
}

/// Observes stored wire structure at idle priority.
pub(crate) struct SchemaInfer;
impl Operation for SchemaInfer {
    type Arguments = protocol::schema::InferArguments;
    type Reply = super::super::schema::Inference;
    fn policy(_: &Self::Arguments, _: Channel) -> Result<Policy, Failure> {
        Ok(Policy {
            bound: ReadTimeLimit::CallerOnly,
            class: ConnectionClass::Background,
            ..Policy::READ
        })
    }
    fn run(arguments: Self::Arguments, call: &Call<'_>) -> Result<Answer<Self::Reply>, Failure> {
        let protocol::schema::InferArguments {
            origin,
            all,
            input,
            since,
            revision,
            field,
        } = arguments;
        if origin.is_some() && all {
            return Ok(error(
                polylogue_model::Code::BadRequest,
                "choose an origin or --all",
            ));
        }
        let Ok(revision) = revision.map(i64::try_from).transpose() else {
            return Ok(error(
                polylogue_model::Code::BadRequest,
                "revision exceeds signed range",
            ));
        };
        Ok(super::super::schema::infer(
            call.daemon,
            super::super::schema::InferArguments {
                origin,
                inputs: input.into_iter().collect(),
                revision,
                since,
                fields: field.into_iter().collect(),
            },
        ))
    }
}

/// Stored wire fields no parser reads.
pub(crate) struct SchemaUnread;
impl Operation for SchemaUnread {
    type Arguments = protocol::schema::UnreadArguments;
    type Reply = polylogue_store::unexpected_fields::Report;
    fn policy(_: &Self::Arguments, _: Channel) -> Result<Policy, Failure> {
        Ok(Policy::READ)
    }
    fn run(arguments: Self::Arguments, call: &Call<'_>) -> Result<Answer<Self::Reply>, Failure> {
        if arguments.origin.is_some() && arguments.all {
            return Ok(error(
                polylogue_model::Code::BadRequest,
                "choose an origin or --all",
            ));
        }
        Ok(match call.reader() {
            Ok(reader) => super::super::schema::unread(&reader, arguments.origin.as_deref()),
            Err(failure) => failure.answer(),
        })
    }
}

pub(crate) struct AssistantEvent;
impl Operation for AssistantEvent {
    type Arguments = polylogue_sources::assistant::Frame;
    type Reply = polylogue_engine::StoredAssistantEvent;

    fn policy(_: &Self::Arguments, channel: Channel) -> Result<Policy, Failure> {
        if channel != Channel::Cli {
            return Err(Failure::bad_request(
                "storing an assistant event requires the local producer",
            ));
        }
        Ok(Policy::DERIVED_WRITE)
    }

    fn run(frame: Self::Arguments, call: &Call<'_>) -> Result<Answer<Self::Reply>, Failure> {
        call.invocation.check_parent_lifetime()?;
        let (reply, received) = sync_channel(1);
        let message = polylogue_engine::LoopMsg::AssistantEvent {
            frame: Box::new(frame),
            author: call.invocation.authorship.clone(),
            parent: call.invocation.parent_lifetime(),
            reply,
        };
        let sent = call
            .daemon
            .loop_tx
            .lock()
            .is_ok_and(|sender| sender.send(message).is_ok());
        if !sent {
            return Ok(loop_stopped());
        }
        Ok(match received.recv() {
            Ok(Ok(receipt)) => Answer::ok(receipt),
            Ok(Err(error)) => store_error(&error),
            Err(_) => loop_stopped(),
        })
    }
}

pub(crate) struct Pack;
impl Operation for Pack {
    type Arguments = protocol::pack::Arguments;
    type Reply = protocol::pack::Written;
    const PRINT: fn(&Self::Reply, TextStyle) -> String = crate::print::pack;

    /// It reads the whole archive, at idle priority and with no deadline
    /// but the caller's.
    fn policy(_: &Self::Arguments, _: Channel) -> Result<Policy, Failure> {
        Ok(Policy {
            bound: ReadTimeLimit::CallerOnly,
            class: ConnectionClass::Background,
            ..Policy::READ
        })
    }

    fn run(arguments: Self::Arguments, call: &Call<'_>) -> Result<Answer<Self::Reply>, Failure> {
        let file = call.path(&arguments.file, "pack path")?;
        if file.exists() {
            return Err(Failure::bad_request(format!(
                "{} exists; name a new file",
                file.display()
            )));
        }
        let selection = polylogue_store::pack::Selection {
            since: arguments
                .since
                .iter()
                .map(|path| call.path(path, "pack path"))
                .collect::<Result<_, _>>()?,
            external_from: arguments
                .external_from
                .as_ref()
                .map(|path| call.path(path, "ordinary source home"))
                .transpose()?,
            ..polylogue_store::pack::Selection::default()
        };
        let d = call.daemon;
        let written = d.requests.background().and_then(|_turn| {
            d.archive.export_pack(
                &file,
                &selection,
                crate::protocol::wire::revision().unwrap_or("not recorded"),
                d.clock.now_ms(),
                &|| {
                    d.requests.idle()?;
                    call.limit.check()
                },
            )
        });
        Ok(match written {
            Ok(written) => Answer::ok(protocol::pack::Written::new(file, written)),
            Err(error) => store_error(&error),
        })
    }
}

pub(crate) struct Import;
impl Operation for Import {
    type Arguments = protocol::import::Arguments;
    type Reply = protocol::import::Answer;
    const PRINT: fn(&Self::Reply, TextStyle) -> String = crate::print::import;
    /// Files are imported at idle priority. Waiting for a provider job is
    /// bounded by the caller's deadline and cancellation after acceptance.
    fn policy(arguments: &Self::Arguments, _: Channel) -> Result<Policy, Failure> {
        if arguments.provider().is_none() {
            return Ok(Policy {
                class: ConnectionClass::Background,
                ..Policy::DERIVED_WRITE
            });
        }
        let mut policy = if arguments.job.is_some() && !arguments.cancel {
            Policy {
                pin_scope: false,
                ..Policy::READ
            }
        } else {
            Policy::WRITE
        };
        if arguments.wait.is_some() {
            policy.bound = ReadTimeLimit::CallerOnly;
        }
        Ok(policy)
    }
    fn run(arguments: Self::Arguments, call: &Call<'_>) -> Result<Answer<Self::Reply>, Failure> {
        if let Some(named) = &arguments.provider {
            if !arguments.paths.is_empty() {
                return Err(Failure::bad_request(
                    "an import takes paths or a provider, not both",
                ));
            }
            if arguments.provider().is_none() {
                return Ok(error(
                    polylogue_model::Code::UnsupportedProvider,
                    format!("{named} is not a web chat the browser extension knows"),
                ));
            }
        }
        if let Some(provider) = arguments.provider() {
            return super::browser::import_provider(call, &arguments, provider)
                .map(|answer| answer.map(protocol::import::Answer::Provider));
        }
        let answer = import_files(arguments, call).unwrap_or_else(Failure::answer);
        if let Some(error) = answer.failure() {
            let code = error.code.as_deref().unwrap_or(error.kind.name());
            polylogue_store::log!(
                error,
                "import failed ({code}): {}",
                error.message.replace('\n', " | ")
            );
        }
        Ok(answer)
    }
}

fn import_files(
    arguments: protocol::import::Arguments,
    call: &Call<'_>,
) -> Result<Answer<protocol::import::Answer>, Failure> {
    if let Some((_, option)) = [
        (arguments.since.is_some(), "--since"),
        (arguments.cancel, "--cancel"),
        (arguments.wait.is_some(), "--wait"),
        (arguments.job.is_some(), "--job"),
    ]
    .into_iter()
    .find(|(used, _)| *used)
    {
        return Err(Failure::bad_request(format!(
            "{option} is for a provider import (`polylogue import chatgpt {option}`), not for files"
        )));
    }
    if let Some(origin) = &arguments.origin {
        use polylogue_sources::origin::ORIGINS;
        let importable = ORIGINS.iter().filter(|spec| spec.importable());
        if !importable.clone().any(|spec| spec.name == origin.as_str()) {
            let known = importable.map(|spec| spec.name).collect();
            return Err(Failure::refusal(polylogue_model::Reason::UnknownChoice {
                field: "--origin".into(),
                value: origin.clone(),
                known,
            }));
        }
    }
    let paths = arguments
        .paths
        .iter()
        .map(|path| call.path(path, "import path"))
        .collect::<Result<Vec<_>, _>>()?;
    if arguments.origin.is_none()
        && let Some((mut rows, notes)) = crate::daemon::verbs::page::markdown_import(
            &paths,
            &super::line::step_request(call.request_id, 0),
        )?
    {
        rows.dry_run = arguments.dry_run;
        let mut answer = super::line::Line::run(rows, call)?
            .map(|page| protocol::import::Answer::Page(Box::new(page)));
        for note in notes {
            answer = answer.with_note(note);
        }
        return Ok(answer);
    }
    let d = call.daemon;
    let invocation = call.invocation;
    let Ok(inbox) = d.loop_tx.lock().map(|tx| tx.clone()) else {
        return Ok(loop_stopped());
    };
    let importer = polylogue_engine::FileImport {
        archive: d.archive.clone(),
        machine: d.config.identity.machine.clone(),
        host: d.config.identity.host.clone(),
        clock: d.clock.clone(),
        writer: d.writer().archive().clone(),
    };
    let options = polylogue_engine::ImportOptions {
        origin: arguments.origin,
        dry_run: arguments.dry_run,
        refuse_links: d.config.paths.corpus.is_some(),
        authorship: Some(invocation.authorship.clone()),
    };
    // Preparation holds no serving reader or engine lock. Give foreground
    // requests priority at every group boundary, before submitting new work.
    let accepted = call.waiting(|| -> Result<_, polylogue_engine::EngineError> {
        invocation.check_parent_lifetime()?;
        let _turn = d.requests.background()?;
        importer.submit(&paths, &options, &inbox, || {
            d.requests.idle()?;
            invocation.check_parent_lifetime()
        })
    });
    Ok(match accepted {
        Ok(import) => super::import_answer(observe_file_import(import, call))
            .map(|report| protocol::import::Answer::Files(Box::new(report))),
        Err(polylogue_engine::EngineError::Store(error)) => store_error(&error),
        Err(polylogue_engine::EngineError::Stopped) => {
            store_error(&polylogue_store::StoreError::Stopped)
        }
        Err(error) => {
            use polylogue_model::{Code, HasCause};
            let code = match &error {
                polylogue_engine::EngineError::Io(io)
                    if io.kind() == std::io::ErrorKind::NotFound =>
                {
                    Code::NotFound
                }
                _ => error.code(),
            };
            super::error(code, error)
        }
    })
}

/// Give the normal scheduler a short chance to make these exact inputs
/// readable. Only the caller waits for the commit result.
fn observe_file_import(
    mut import: polylogue_engine::AcceptedImport,
    call: &Call<'_>,
) -> polylogue_engine::ImportReport {
    use std::time::{Duration, Instant};

    if import.has_members() {
        let until = super::wait::until(Duration::from_secs(2), Some(call.limit));
        let limit = call.limit.child_until(until);
        limit.scope(|| {
            let commits = super::wait::Commits::every(call.daemon);
            loop {
                let ready = call
                    .reader()
                    .and_then(|reader| Ok(import.observe_for_reply(&reader)?));
                if !matches!(ready, Ok(false)) || Instant::now() >= until {
                    break;
                }
                call.waiting(|| commits.next(Some(until), "waiting for imported inputs"));
            }
        });
    }
    import.into_report()
}

/// Submit the complete Save as one authored write and one retry receipt.
pub(crate) fn save_selection(
    step: protocol::steps::SaveStep,
    query: String,
    selection: &crate::daemon::verbs::Selection,
    call: &Call<'_>,
) -> Result<Answer<Committed<WriteResult>>, Failure> {
    let reader = call.reader()?;
    let selected_scope = reader.scope_token();
    let mut save = polylogue_model::user::Save {
        origin: None,
        name: step.name.clone(),
        query,
        denominator: step.denominator.clone(),
        rows_json: String::new(),
        read_position: String::new(),
        outcomes: None,
        watch: step.watch.then_some(polylogue_model::user::SaveWatch {
            hold: step.hold.clone(),
            notify: step.notify,
        }),
    };
    let context = call.context()?;
    let mut kept = super::super::query::save_selected(
        &reader,
        &save.query,
        &context,
        selection
            .retained
            .as_deref()
            .ok_or_else(|| Failure::internal("Save ran without its accepted selection"))?,
        selection.resolved.as_deref(),
    )?;
    if let Some(run) = selection
        .retained
        .as_ref()
        .and_then(|selection| selection.run.clone())
    {
        if let Some(selected) = &selection.retained {
            kept["output_metadata"]["question"] =
                serde_json::json!(selected.binding.replay.context.query.to_string());
        }
        kept["run"] = serde_json::json!(polylogue_model::Reference::Run(run));
    }
    crate::daemon::verbs::save::arms::deal(&step, &mut kept)?;
    drop(reader);
    let read_position =
        serde_json::json!({ "now": kept["now"], "position":kept["read_position"] }).to_string();
    save.rows_json = kept.to_string();
    save.read_position = read_position;
    Ok(submit_save(save, selected_scope, call))
}

pub(crate) fn submit_save(
    save: polylogue_model::user::Save,
    scope: polylogue_store::ReadScopeToken,
    call: &Call<'_>,
) -> Answer<Committed<WriteResult>> {
    super::answers::submit_step_result(call, UserWrite::Save(Box::new(save)), Some(scope))
}

/// A setting request with a value writes; without one it reads.
fn setting_writes(arguments: &protocol::setting::Arguments) -> bool {
    arguments.value.is_some()
}

/// Reads a setting or the catalog without a value; writes one with a value.
pub(crate) struct Setting;
impl Operation for Setting {
    type Arguments = protocol::setting::Arguments;
    type Reply = protocol::setting::Answer;
    fn policy(arguments: &Self::Arguments, _: Channel) -> Result<Policy, Failure> {
        Ok(if setting_writes(arguments) {
            Policy::WRITE
        } else {
            Policy::READ
        })
    }
    fn run(arguments: Self::Arguments, call: &Call<'_>) -> Result<Answer<Self::Reply>, Failure> {
        let protocol::setting::Arguments {
            key,
            value,
            machine,
        } = arguments;
        let invocation = call.invocation;
        if let Some(value) = value {
            let Some(key) = key else {
                return Ok(error(
                    polylogue_model::Code::BadRequest,
                    "a value requires a setting key",
                ));
            };
            call.reader()?;
            return Ok(write(
                call.daemon,
                invocation,
                call.request_id.into(),
                UserWrite::SetSetting {
                    key,
                    value,
                    machine,
                },
            )
            .map(protocol::setting::Answer::Outcome));
        }
        let reader = call.reader()?;
        let selected = machine.as_deref().unwrap_or(&invocation.machine);
        if let Some(key) = key {
            if let Err(e) = polylogue_model::settings::target_machine(
                &key,
                machine.as_deref(),
                &invocation.machine,
            ) {
                return Ok(error(polylogue_model::Code::BadValue, e));
            }
            return Ok(match reader.setting_details(&key, selected) {
                Ok(current) => Answer::ok(protocol::setting::Answer::Current(Box::new(current))),
                Err(e) => store_error(&e),
            });
        }
        for spec in polylogue_model::settings::CATALOG
            .iter()
            .filter(|spec| spec.scope == polylogue_model::settings::Scope::Host)
        {
            if let Err(e) = polylogue_model::settings::target_machine(
                spec.key,
                machine.as_deref(),
                &invocation.machine,
            ) {
                return Ok(error(polylogue_model::Code::BadValue, e));
            }
        }
        Ok(match reader.settings_catalog(selected) {
            Ok(catalog) => Answer::ok(protocol::setting::Answer::Catalog(catalog)),
            Err(e) => store_error(&e),
        })
    }
}

/// Previews embedding work, or builds it when the caller confirms.
pub(crate) struct Embed;
impl Operation for Embed {
    type Arguments = protocol::embed::Arguments;
    type Reply = crate::embeddings::Answer;
    /// A confirmed build writes vectors; a preview reads.
    fn policy(arguments: &Self::Arguments, _: Channel) -> Result<Policy, Failure> {
        Ok(if arguments.yes {
            Policy::DERIVED_WRITE
        } else {
            Policy::READ
        })
    }
    fn run(arguments: Self::Arguments, call: &Call<'_>) -> Result<Answer<Self::Reply>, Failure> {
        let reader = call.reader()?;
        let context = call.context()?;
        let d = call.daemon;
        let settings = match reader.settings_snapshot(d.config.requests.machine()) {
            Ok(settings) => settings,
            Err(e) => return Ok(store_error(&e)),
        };
        Ok(crate::embeddings::handle(
            &reader,
            arguments.query.as_deref(),
            arguments.yes,
            crate::embeddings::Context {
                clock: &d.clock,
                settings: &settings,
                credentials: &d.config.embedding_credentials,
                operation: &context,
                spending: d.warm.spending(),
            },
        ))
    }
}

/// Prepared context only reads: a hook's brief becomes a delivery with the
/// hook's receipt ([`DeliveryEvent`]).
fn context_policy(_: Channel) -> Policy {
    Policy::READ
}

/// The context rows; a hook's answer carries the delivery it becomes.
pub(crate) fn prepare_context(
    call: &Call<'_>,
    ask: BriefRequest,
) -> Result<Answer<crate::brief::BriefReply>, Failure> {
    use polylogue_store::read::limit::ReadLimit;
    let advisory = matches!(ask, BriefRequest::Advisory { .. });
    let reserve = matches!(
        ask,
        BriefRequest::SessionStart { .. } | BriefRequest::Compact { .. }
    )
    .then(ReadLimit::current)
    .flatten()
    .and_then(|limit| {
        let deadline = limit.deadline()?;
        let left = deadline.saturating_duration_since(std::time::Instant::now());
        Some(
            limit.child_until(
                deadline
                    .checked_sub(super::answer_reserve(left))
                    .unwrap_or(deadline),
            ),
        )
    });
    // These forms have an explicit directory, and their internal queries
    // never use `here`. In particular, advisory must make no Git probes.
    let invocation = call.invocation.clone().with_working_directory(None);
    let direct = Call {
        invocation: &invocation,
        ..*call
    };
    match selected_context(&direct, reserve.as_ref(), |_, _| Ok(ask)) {
        Err(error)
            if advisory
                && matches!(
                    error.product_code(),
                    Some(
                        polylogue_model::Code::Cancelled
                            | polylogue_model::Code::DeadlineExceeded
                            | polylogue_model::Code::ScopeChanged
                            | polylogue_model::Code::Busy
                            | polylogue_model::Code::IndexBuilding
                    )
                ) =>
        {
            Ok(advisory_silence())
        }
        result => result,
    }
}

/// Capture the accepted commit results before checkout, then keep this class's pinned
/// reader through selection, expansion and the delivery's supplying position.
pub(crate) fn selected_context(
    call: &Call<'_>,
    reserve: Option<&polylogue_store::read::limit::ReadLimit>,
    select: impl FnOnce(
        &polylogue_store::Reader<'_>,
        &std::sync::Arc<polylogue_reading::operation::Context>,
    ) -> Result<BriefRequest, Failure>,
) -> Result<Answer<crate::brief::BriefReply>, Failure> {
    let pending = call.daemon.writer().archive().pending_deliveries();
    let operation = call.context()?;
    let read = || {
        let reader = call.reader()?;
        let ask = select(&reader, &operation)?;
        Ok::<_, Failure>((reader, ask))
    };
    let (reader, ask) = match reserve {
        Some(limit) => limit.scope(read),
        None => read(),
    }?;
    Ok(context(
        call.daemon,
        call.request_id.into(),
        &ask,
        call.invocation.authorship.via == Channel::Hook,
        call.budget,
        &operation,
        super::ContextRead {
            reader,
            pending: &pending,
            reserve,
        },
    ))
}

/// What `internal advisory` asks about: the prompt a session is about to
/// run.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct AdvisoryArguments {
    /// The prompt naming a file
    #[schemars(extend("argument_form" = "words"))]
    pub prompt: String,
    /// The directory (default: the caller's working directory)
    pub cwd: Option<std::path::PathBuf>,
    /// The receiving session
    pub session: polylogue_model::SessionId,
}

/// One operator-judged file pointer, silent when unavailable within its cap.
pub(crate) struct Advisory;
impl Operation for Advisory {
    type Arguments = AdvisoryArguments;
    type Reply = crate::brief::BriefReply;
    const PRINT: fn(&Self::Reply, TextStyle) -> String = print::brief;
    fn policy(_: &Self::Arguments, channel: Channel) -> Result<Policy, Failure> {
        Ok(Policy {
            late: DeadlineAnswer::AnswerEmpty,
            ..context_policy(channel)
        })
    }
    fn run(arguments: Self::Arguments, call: &Call<'_>) -> Result<Answer<Self::Reply>, Failure> {
        let cwd = call.directory(arguments.cwd.as_deref())?;
        prepare_context(
            call,
            BriefRequest::Advisory {
                prompt: arguments.prompt,
                cwd,
                session: arguments.session,
            },
        )
    }
}

/// What a hook reports about a delivery it was handed.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct DeliveryEventArguments {
    pub delivery: String,
    pub outcome: polylogue_model::DeliveryOutcome,
    pub detail: Option<String>,
    /// The record of context prepared for the hook, handed back once the
    /// hook has written it: the delivery is recorded only then
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub record: Option<polylogue_model::user::Delivery>,
}

/// What happened to a delivery after it was handed out; queued at once.
pub(crate) struct DeliveryEvent;
impl Operation for DeliveryEvent {
    type Arguments = DeliveryEventArguments;
    type Reply = Value;
    fn policy(_: &Self::Arguments, _: Channel) -> Result<Policy, Failure> {
        Ok(Policy::WRITE)
    }
    fn run(arguments: Self::Arguments, call: &Call<'_>) -> Result<Answer<Self::Reply>, Failure> {
        Ok(delivery_event(
            call.daemon,
            call.invocation,
            call.request_id.into(),
            arguments.delivery,
            arguments.outcome,
            arguments.detail,
            arguments.record,
        ))
    }
}

/// A browser selection saved as the operator's note on its message.
pub(crate) struct SelectionNote;
impl Operation for SelectionNote {
    type Arguments = protocol::browser::SelectionNote;
    type Reply = polylogue_model::user::UserOutcome;
    fn policy(_: &Self::Arguments, _: Channel) -> Result<Policy, Failure> {
        Ok(Policy {
            bound: ReadTimeLimit::Whole,
            ..Policy::WRITE
        })
    }
    fn run(arguments: Self::Arguments, call: &Call<'_>) -> Result<Answer<Self::Reply>, Failure> {
        let (d, invocation) = (call.daemon, call.invocation);
        let input = arguments;
        let (session, message_id) = input.references(call.request_id)?;
        let reader = call.reader()?;
        let message = polylogue_model::Reference::Message(message_id.clone());
        let intended = UserWrite::Assert {
            annotations: vec![input.annotation(session.clone(), message.clone())],
        };
        let selected_scope = reader.scope_token();
        match repeated_request(&reader, call.request_id, &intended, invocation) {
            Ok(Some(previous)) => {
                drop(reader);
                return Ok(write_from_read(
                    d,
                    invocation,
                    call.request_id.into(),
                    previous,
                    selected_scope,
                ));
            }
            Ok(None) => {}
            Err(failure) => return Err(failure),
        }
        // A message reference names exactly one message whatever its
        // reachability; `id:` takes the native ID, not the reference text.
        let query = format!(
            "messages where message:{}",
            polylogue_query::quoted(&message_id.to_string())
        );
        let targets = query_targets_in(d, &reader, &query, invocation, Some(&session))?;
        if targets.as_slice() != [message] {
            return Ok(error(
                polylogue_model::Code::Conflict,
                "the supplied message is missing, ambiguous or belongs to another conversation; capture the conversation and retry",
            ));
        }
        drop(reader);
        Ok(write_from_read(
            d,
            invocation,
            call.request_id.into(),
            intended,
            selected_scope,
        ))
    }
}

/// The table groups `dev recompute` refills: those with a recompute step
/// (docs/architecture.md, the index's table groups). `base` and `parse` (which holds the session rows)
/// are refilled by starting the index empty and by `dev reparse`.
const RECOMPUTED: &[&str] = &["summary", "live", "capture_facts", "search"];

/// `dev recompute GROUP`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct RecomputeArguments {
    /// The table group: summary, live, capture_facts or search
    #[schemars(extend("argument_form" = "positional"))]
    pub group: String,
}

/// `dev reparse ORIGIN`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct ReparseArguments {
    /// The origin whose stored inputs are parsed again
    #[schemars(extend("argument_form" = "positional"))]
    pub origin: String,
}

/// How work asked for again ended: its stage, what it did and how long it took.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub(crate) struct AgainReply {
    pub stage: String,
    /// `finished`, or `stopped` when the daemon stopped or the deadline came.
    pub outcome: String,
    /// Steps of the recompute's rows, or chains parsed again.
    pub done: u64,
    pub seconds: f64,
}

/// Runs `work` as the stage `name` (shown by `status`, recorded when it
/// ends) and answers how it ended.
fn again_stage(
    name: String,
    reason: &str,
    work: impl FnOnce(&polylogue_store::activity::StageHandle) -> Result<u64, Failure>,
) -> Result<Answer<AgainReply>, Failure> {
    let started = std::time::Instant::now();
    let stage = polylogue_store::activity::StageHandle::start(name.clone());
    stage.reason(reason);
    let result = work(&stage);
    let seconds = started.elapsed().as_secs_f64();
    let (outcome, done) = match result {
        Ok(done) => ("finished", done),
        Err(failure)
            if matches!(
                failure.product_code(),
                Some(
                    polylogue_model::Code::ShuttingDown
                        | polylogue_model::Code::DeadlineExceeded
                        | polylogue_model::Code::Cancelled
                )
            ) =>
        {
            ("stopped", 0)
        }
        Err(failure) => {
            stage.fail(&failure.error.message);
            return Err(failure);
        }
    };
    stage.finish();
    Ok(Answer::ok(AgainReply {
        stage: name,
        outcome: outcome.into(),
        done,
        seconds,
    }))
}

/// A table group recomputed now, as when its rule moves.
pub(crate) struct Recompute;
impl Operation for Recompute {
    type Arguments = RecomputeArguments;
    type Reply = AgainReply;
    fn policy(_: &Self::Arguments, _: Channel) -> Result<Policy, Failure> {
        Ok(Policy {
            bound: ReadTimeLimit::CallerOnly,
            class: ConnectionClass::Background,
            ..Policy::DERIVED_WRITE
        })
    }
    fn run(arguments: Self::Arguments, call: &Call<'_>) -> Result<Answer<AgainReply>, Failure> {
        const STEP_ROWS: usize = 2_000;
        let group = arguments.group;
        if !RECOMPUTED.contains(&group.as_str()) {
            return Err(Failure::refusal(polylogue_model::Reason::UnknownChoice {
                field: "GROUP".into(),
                value: group,
                known: RECOMPUTED.iter().copied().collect(),
            }));
        }
        let writes = &call.daemon.writer();
        writes.again(polylogue_store::writer::Again::Group(group.clone()))?;
        again_stage(
            format!("recomputing the {group} tables"),
            "requested by `dev recompute`",
            |stage| {
                // The loop may take steps of the same queue; the group is done
                // when the queue moves past it or empties.
                let (mut seen, mut done) = (false, 0);
                loop {
                    super::accepting(call.daemon)?;
                    call.limit.check()?;
                    match writes.recompute_step(STEP_ROWS)? {
                        Some(step) if step.group == group => {
                            seen = true;
                            done = step.done;
                            stage.set_done(done);
                        }
                        Some(_) if !seen => {}
                        _ => return Ok(done),
                    }
                }
            },
        )
    }
}

/// Every stored input of an origin parsed again, newest first.
pub(crate) struct Reparse;
impl Operation for Reparse {
    type Arguments = ReparseArguments;
    type Reply = AgainReply;
    fn policy(_: &Self::Arguments, _: Channel) -> Result<Policy, Failure> {
        Ok(Policy {
            bound: ReadTimeLimit::CallerOnly,
            class: ConnectionClass::Background,
            ..Policy::DERIVED_WRITE
        })
    }
    fn run(arguments: Self::Arguments, call: &Call<'_>) -> Result<Answer<AgainReply>, Failure> {
        use polylogue_sources::origin::{ORIGINS, Support};
        use polylogue_store::writer::Again;
        let origin = arguments.origin;
        let parsed = || {
            ORIGINS
                .iter()
                .filter(|spec| spec.support == Support::Parsed || spec.documents_only())
        };
        if !parsed().any(|spec| spec.name == origin) {
            return Err(Failure::refusal(polylogue_model::Reason::UnknownChoice {
                field: "ORIGIN".into(),
                value: origin,
                known: parsed().map(|spec| spec.name).collect(),
            }));
        }
        let d = call.daemon;
        // Subscribed before the chains go pending, so no commit is missed.
        let writer = d.writer();
        let commits = super::wait::Commits::of(writer.completion_commits());
        // A replacement has its own force flags. A zero count there says
        // nothing about work accepted here. Check after each writer reply,
        // including retirement while a request was in the queue.
        let again = |request| -> Result<u64, Failure> {
            let result = writer.again(request);
            if !writer.same_index(&d.writer()) {
                return Err(Failure::new(
                    polylogue_model::Code::Stale,
                    format!("the index changed during reparse. Run `dev reparse {origin}` again"),
                ));
            }
            Ok(result?)
        };
        let total = again(Again::Origin(origin.clone()))?;
        // Only the loop's catch-up sweep can complete these pending chains.
        if total > 0
            && !d
                .loop_tx
                .lock()
                .is_ok_and(|sender| sender.send(polylogue_engine::LoopMsg::WalkAgain).is_ok())
        {
            return Ok(loop_stopped());
        }
        again_stage(
            format!("parsing {origin} again"),
            "requested by `dev reparse`",
            |stage| {
                stage.total(total);
                loop {
                    commits.check(d)?;
                    let waiting = again(Again::OriginWaiting(origin.clone()))?;
                    stage.set_done(total - waiting.min(total));
                    if waiting == 0 {
                        return Ok(total);
                    }
                    commits.next(None, "reparse wait");
                }
            },
        )
    }
}

#[cfg(test)]
mod tests;
