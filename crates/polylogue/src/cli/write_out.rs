//! Client output of the same finite reading. Files and directories publish
//! only after a validated completion; staged failures keep their diagnosis.
pub(super) mod attachment;
pub(crate) mod bundle;

#[cfg(test)]
mod tests;

use super::Stop;
use crate::client::Connection;
use crate::protocol::ProductCode as _;
use crate::protocol::wire::Displayed;
use base64::Engine as _;
use polylogue_model::{bundle::Counts, read::*};
use std::io::{self, BufWriter, Seek, Write};
use std::sync::Arc;

/// Writes one page of a line; `last_step` is whether it is the line's final step,
/// which shows the whole reading on a terminal.
pub(crate) fn line_page(
    client: &crate::config::Client,
    page: &ReadPage,
    state: &mut super::run_line::OutputState,
    index: usize,
    last_step: bool,
    destination: Option<&super::line::Destination>,
    step_format: Option<&str>,
) -> Result<(), command_surface::Failure> {
    use super::line::Destination;
    let display = (state.connection.clone(), index);
    let daemon = crate::client::Address::of(&client.paths, &client.archive);
    let format = step_format
        .map(polylogue_render::Format::parse)
        .unwrap_or(Some(polylogue_render::Format::Terminal))
        .ok_or_else(|| {
            crate::protocol::failure(polylogue_model::Code::BadValue, "unknown read format")
        })?;
    let result = match destination {
        Some(Destination::File(_) | Destination::Dir(_)) => {
            return Err(crate::protocol::failure(
                polylogue_model::Code::BadRequest,
                "file destination requires a streamed reading",
            ));
        }
        Some(Destination::Pager) => paged(&daemon, client, page, format, display, state, true),
        None if last_step && client.output.stdout_terminal => {
            paged(&daemon, client, page, format, display, state, false)
        }
        _ => {
            let terminal = client.output.stdout_terminal
                && matches!(destination, None | Some(Destination::Stdout));
            one_page(
                client,
                page,
                format,
                step_format.is_none(),
                terminal.then_some(display),
            )
        }
    };
    result.map_err(|stop| {
        stop.answer(polylogue_model::Code::ReadOutput)
            .failure()
            .cloned()
            .unwrap_or_else(|| crate::protocol::protocol_mismatch("rows", "missing reading"))
    })
}
pub(super) fn default_format(to: Option<&super::line::Destination>) -> Format {
    use super::line::Destination;
    match to {
        Some(Destination::File(path)) => Format::for_file(path),
        Some(Destination::Dir(_)) | Some(Destination::Clipboard) => Format::Markdown,
        Some(Destination::Browser) => Format::Html,
        _ => Format::Terminal,
    }
}

pub(crate) fn line_stream(
    client: &crate::config::Client,
    delivery: &super::run_line::Delivery<'_>,
    state: &mut super::run_line::OutputState,
) -> u8 {
    let daemon = crate::client::Address::of(&client.paths, &client.archive);
    // Reconnect at most once, using the exact admitted request. The daemon
    // journal owns the resolution and every completed effect. Suppress only
    // reports already delivered, and never splice two candidate transfers.
    let mut retry = delivery.reconnect();
    let mut progress = Publication::default();
    let result = loop {
        let connection = state.connection.clone();
        let result = progress.receive(client, delivery, state, &mut io::stdout(), |callback| {
            connection
                .exchange(delivery.request)
                .stream(&daemon, callback)
        });
        if retry
            && state.local_exit.is_none()
            && matches!(&result, Err(Stop::Refused(answer))
            if answer.failure().is_some_and(|failure| failure.is(polylogue_model::Code::NotRunning)))
        {
            retry = false;
            state.connection = Arc::default();
            if state.spool.is_some() {
                state.spool =
                    match super::picker::Spool::new(&client.paths.runtime_dir(&client.archive)) {
                        Ok(spool) => Some(spool),
                        Err(error) => break Err(Stop::Local(error.to_string())),
                    };
            }
            continue;
        }
        break result;
    };
    match result {
        Ok(code) => code,
        Err(error) => {
            let answer = error.answer(polylogue_model::Code::ReadOutput);
            super::fail_answer(client.output, delivery.json, &answer);
            let code = answer.exit_code();
            state.local_exit.get_or_insert(code);
            code
        }
    }
}

fn display_options(client: &crate::config::Client) -> polylogue_render::EncodeOptions<'static> {
    polylogue_render::EncodeOptions {
        commands: Some(crate::commands::declarations()),
        terminal_color: client.output.stdout_color(),
        ..Default::default()
    }
}

/// Not a terminal: the page on standard output, then its notes and the
/// command that continues it on standard error. The continuation is printed
/// with the caller's own format: a read that named none was sent as the
/// terminal format its cursor was sealed with, and so is its next page, which
/// names none either.
fn one_page(
    client: &crate::config::Client,
    page: &ReadPage,
    format: polylogue_render::Format,
    format_unnamed: bool,
    display: Option<(Arc<Connection>, usize)>,
) -> Result<(), Stop> {
    let mut encoded = Vec::new();
    polylogue_render::encode_document(
        &page.document,
        format,
        display_options(client),
        &mut encoded,
    )?;
    let mut next = page
        .document
        .footer
        .next
        .as_ref()
        .map(|call| std::borrow::Cow::Borrowed(&call.request));
    if format_unnamed
        && let Some(next) = next.as_mut()
        && let Some(steps) = next.to_mut().arguments["steps"].as_array_mut()
    {
        for step in steps {
            if step["verb"] == "read"
                && let Some(step) = step.as_object_mut()
            {
                step.remove("format");
            }
        }
    }
    let mut stdout = io::stdout().lock();
    stdout.write_all(&encoded).and_then(|()| stdout.flush())?;
    if let Some((connection, index)) = display {
        connection.displayed(Displayed::Step(index));
    }
    if let Some(next) = next {
        eprintln!(
            "continue: {}",
            polylogue_render::terminal::escape(&polylogue_render::commands::cli_command(
                crate::commands::declarations(),
                &next
            )?)
        );
    }
    Ok(())
}

/// On a terminal: every page of the reading, following each page's `next`,
/// encoded as one document as the pages arrive, so the whole read is shown
/// once, under one header, through the pager when it does not fit the
/// screen or `always`.
fn paged(
    daemon: &crate::client::Address,
    client: &crate::config::Client,
    first: &ReadPage,
    format: polylogue_render::Format,
    (mut connection, mut index): (Arc<Connection>, usize),
    state: &mut super::run_line::OutputState,
    always: bool,
) -> Result<(), Stop> {
    let mut input = super::paged::Paged::new(client, always)?;
    // Pages written but still held back from the screen.
    let mut held = Vec::new();
    let shown = (|| -> Result<bool, Stop> {
        // A pager closed before the end has shown what its reader wanted.
        let closed = |error: &io::Error| error.kind() == io::ErrorKind::BrokenPipe;
        let mut encoder = match polylogue_render::Encoder::new(
            &first.document.header,
            format,
            display_options(client),
            &mut input,
        ) {
            Ok(encoder) => encoder,
            Err(error) if closed(&error) => return Ok(false),
            Err(error) => return Err(error.into()),
        };
        let mut page = first;
        let mut continued;
        loop {
            for item in &page.document.items {
                match encoder.push(item) {
                    Ok(()) => {}
                    Err(error) if closed(&error) => return Ok(false),
                    Err(error) => return Err(error.into()),
                }
            }
            let Some(next) = page.document.footer.next.as_ref() else {
                return match encoder.finish(&page.document.footer) {
                    Ok(_) => Ok(true),
                    Err(error) if closed(&error) => Ok(false),
                    Err(error) => Err(error.into()),
                };
            };
            held.push((std::mem::take(&mut connection), index));
            // The encoder writes directly to the unbuffered pager stream. The
            // page is complete even if a later continuation hits EPIPE.
            match encoder.get_ref().streaming() {
                Ok(true) => acknowledge(&mut held),
                Ok(false) => {}
                Err(error) if closed(&error) => return Ok(false),
                Err(error) => return Err(error.into()),
            }
            index = 0;
            let answer = connection.call(daemon, &next.request)?;
            state.accept(&answer);
            let notes: Vec<_> = crate::protocol::notes(&answer).cloned().collect();
            super::notes(&notes, client.output);
            continued = super::run_line::reading(answer)?;
            page = &continued;
        }
    })();
    // What was held is shown even when a later page failed.
    let ended = input.finish().map_err(|e| e.to_string());
    let finished = shown?;
    ended?;
    if finished {
        held.push((connection, index));
        acknowledge(&mut held);
    }
    Ok(())
}

/// Tells the daemon which pages of steps their reader has been shown.
fn acknowledge(held: &mut Vec<(Arc<Connection>, usize)>) {
    for (connection, index) in held.drain(..) {
        connection.displayed(Displayed::Step(index));
    }
}

enum Sink {
    Directory(Box<bundle::Bundle>),
    Encoded {
        encoder: Option<Box<polylogue_render::Encoder<'static, BufWriter<DocumentOutput>>>>,
        received: Counts,
    },
}

enum DocumentOutput {
    File(super::staged_file::StagedFile),
    Stdout(std::fs::File),
}

impl Write for DocumentOutput {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        match self {
            Self::File(file) => file.write(bytes),
            Self::Stdout(file) => file.write(bytes),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            Self::File(file) => file.flush(),
            Self::Stdout(file) => file.flush(),
        }
    }
}

/// Only publication survives a lost connection. A new attempt starts with
/// fresh staging and replays receipts up to the last acknowledged step.
#[derive(Default)]
struct Publication {
    transfer: Transfer,
    code: Option<u8>,
}

#[derive(Default)]
enum Transfer {
    #[default]
    Ready,
    Published,
    ReplayingPublication,
    Candidates,
    Follow,
    Reading {
        sink: Sink,
        citations: Option<Box<polylogue_render::Citations>>,
        incomplete: bool,
    },
}

impl Transfer {
    fn published(&self) -> bool {
        matches!(self, Self::Published | Self::ReplayingPublication)
    }

    fn begin(
        &mut self,
        delivery: &super::run_line::Delivery<'_>,
        offset: usize,
        data: &str,
        json_output: &mut dyn Write,
    ) -> io::Result<()> {
        use super::line::Destination;
        let json = delivery.json;
        let read = delivery
            .read(offset)
            .ok_or_else(|| io::Error::other("read stream has no declared step"))?;
        let to = delivery.destination(offset);
        let format = match read.format.as_deref() {
            Some(name) => {
                Format::parse(name).ok_or_else(|| io::Error::other("unknown read format"))?
            }
            None => default_format(to),
        };

        let citations =
            (json && format == Format::Citation).then(Box::<polylogue_render::Citations>::default);
        if !matches!(self, Self::Ready) {
            return Err(invalid("the read repeated its header"));
        }
        let mut header: ReadHeader = serde_json::from_str(data).map_err(invalid)?;
        let (Some(snapshot), Some(options)) = (&header.snapshot, &header.options) else {
            return Err(invalid(
                "the read stream's header has no snapshot or options",
            ));
        };
        options.validate().map_err(invalid)?;
        let incomplete =
            !snapshot.incomplete.is_empty() || polylogue_model::missing::gaps(&snapshot.missing);
        let event = json.then(|| event_line("begin", &header, &[]));
        let sink = if let Some(Destination::Dir(path)) = to {
            use polylogue_model::bundle::Format as BundleFormat;
            let package_format = match format {
                Format::Json => BundleFormat::Json,
                Format::Jsonl => BundleFormat::Jsonl,
                Format::Markdown => BundleFormat::Markdown,
                Format::Html => BundleFormat::Html,
                Format::Terminal | Format::Csv | Format::Citation => {
                    return Err(invalid("a bundle needs json, jsonl, markdown or html"));
                }
            };
            Sink::Directory(Box::new(
                bundle::Bundle::new(path, header, package_format).map_err(invalid)?,
            ))
        } else {
            let output = if let Some(Destination::File(path)) = to {
                Some(DocumentOutput::File(super::staged_file::StagedFile::new(
                    path,
                )?))
            } else if !json || matches!(to, Some(Destination::Browser | Destination::Clipboard)) {
                // Document stdout stays silent until the stream is validated.
                Some(DocumentOutput::Stdout(tempfile::tempfile()?))
            } else {
                None
            };
            // A fixed selection tells HTML which sessions will have
            // local headings. Structured documents omit transfer metadata.
            if format != Format::Html {
                header.snapshot = None;
                header.options = None;
            }
            let encoder = output
                .map(|output| {
                    polylogue_render::Encoder::new(
                        &header,
                        format,
                        polylogue_render::EncodeOptions {
                            // A written HTML document is a whole page.
                            standalone_html: true,
                            commands: Some(crate::commands::declarations()),
                            ..Default::default()
                        },
                        BufWriter::with_capacity(64 * 1024, output),
                    )
                })
                .transpose()?
                .map(Box::new);
            Sink::Encoded {
                encoder,
                received: Counts::default(),
            }
        };
        *self = Self::Reading {
            sink,
            citations,
            incomplete,
        };
        if let Some(line) = event {
            emit(json_output, &line)?;
        }
        Ok(())
    }
    fn record(&mut self, data: &str, json: bool, json_output: &mut dyn Write) -> io::Result<()> {
        let Transfer::Reading {
            sink, citations, ..
        } = self
        else {
            return Err(invalid("the read omitted its header"));
        };
        let mut event = None;
        let record: ReadRecord = serde_json::from_str(data).map_err(invalid)?;
        if json {
            let mut quotes = Vec::new();
            if let Some(citations) = citations {
                for part in record.parts() {
                    if let ReadPart::Item(item) = part
                        && let Some(quote) = citations.push(item)
                    {
                        quotes.push(quote);
                    }
                }
            }
            event = Some(event_line("record", &record, &quotes));
        }
        match sink {
            Sink::Directory(bundle) => bundle.push(record).map_err(invalid)?,
            Sink::Encoded { encoder, received } => {
                if let Some(record) = record.record() {
                    record.validate().map_err(invalid)?;
                    received.count_output(record).map_err(invalid)?;
                }
                if let Some(encoder) = encoder {
                    for part in record.parts() {
                        if let ReadPart::Item(item) = part {
                            encoder.push(item)?;
                        }
                    }
                }
            }
        }
        if let Some(line) = event {
            emit(json_output, &line)?;
        }
        Ok(())
    }
    fn complete(
        &mut self,
        delivery: &super::run_line::Delivery<'_>,
        offset: usize,
        data: &str,
        json_output: &mut dyn Write,
    ) -> io::Result<u8> {
        use super::line::Destination;
        let json = delivery.json;
        let Transfer::Reading {
            sink, incomplete, ..
        } = std::mem::replace(self, Self::Ready)
        else {
            return Err(invalid("the read completed before its header"));
        };
        let footer: ReadFooter = serde_json::from_str(data).map_err(invalid)?;
        let code = if incomplete || footer.coverage.iter().any(|coverage| coverage.omitted > 0) {
            5
        } else if footer.shown == 0 && footer.counts.is_empty() {
            1
        } else {
            0
        };
        let event = json.then(|| event_line("complete", &footer, &[]));
        match sink {
            Sink::Directory(bundle) => {
                let summary = bundle.finish(footer).map_err(invalid)?;
                if let Some(line) = event {
                    emit(json_output, &line)?;
                    written(
                        json_output,
                        serde_json::json!({"written":summary.destination,"counts":summary.counts,"previous":summary.previous}),
                        code,
                    )?;
                }
                eprintln!("polylogue: wrote {}", summary.destination.display());
                if let Some(previous) = summary.previous {
                    eprintln!("polylogue: previous bundle kept at {}", previous.display());
                }
            }
            Sink::Encoded { encoder, received } => {
                if footer.counts != received {
                    return Err(invalid("read completion counts disagree with its records"));
                }
                if let Some(line) = event {
                    emit(json_output, &line)?;
                }
                if let Some(encoder) = encoder {
                    let document_footer = ReadFooter {
                        counts: Default::default(),
                        ..footer.clone()
                    };
                    let output = encoder
                        .finish(&document_footer)?
                        .into_inner()
                        .map_err(io::IntoInnerError::into_error)?;
                    match output {
                        DocumentOutput::File(output) => {
                            let path = output.commit()?;
                            if json {
                                written(
                                    json_output,
                                    serde_json::json!({"written":path,"counts":footer.counts}),
                                    code,
                                )?;
                            }
                            eprintln!("polylogue: wrote {}", path.display());
                        }
                        DocumentOutput::Stdout(mut output) => {
                            output.rewind()?;
                            if let Some(to @ (Destination::Browser | Destination::Clipboard)) =
                                delivery.destination(offset)
                            {
                                let html = delivery
                                    .read(offset)
                                    .and_then(|read| read.format.as_deref())
                                    .map_or(matches!(to, Destination::Browser), |f| f == "html");
                                super::destination::preview(
                                    to,
                                    output,
                                    if html { ".html" } else { ".txt" },
                                )?;
                            } else {
                                io::copy(&mut output, &mut io::stdout().lock())?;
                            }
                        }
                    }
                }
            }
        }
        Ok(code)
    }

    fn directory(&mut self) -> Option<&mut bundle::Bundle> {
        match self {
            Self::Reading {
                sink: Sink::Directory(bundle),
                ..
            } => Some(bundle),
            _ => None,
        }
    }
}

impl Publication {
    fn receive(
        &mut self,
        client: &crate::config::Client,
        delivery: &super::run_line::Delivery<'_>,
        state: &mut super::run_line::OutputState,
        json_output: &mut dyn Write,
        run: impl FnOnce(
            &mut dyn FnMut(command_surface::SseEvent) -> io::Result<bool>,
        ) -> io::Result<Option<command_surface::Answer<serde_json::Value>>>,
    ) -> Result<u8, Stop> {
        let json = delivery.json;
        let transfer = &mut self.transfer;
        *transfer = if transfer.published() {
            Transfer::ReplayingPublication
        } else {
            Transfer::Ready
        };
        let mut replay = state.offset;
        let mut consume = |frame: command_surface::SseEvent| {
            if replay > 0 || matches!(transfer, Transfer::ReplayingPublication) {
                match frame.event.as_str() {
                    "begin" | "record" | "blob" | "complete" => return Ok(false),
                    "steps" => {}
                    _ => return Err(invalid("missing replayed step receipts")),
                }
            }
            if frame.event == "steps" {
                if matches!(transfer, Transfer::Reading { .. }) {
                    return Err(invalid("step receipts interrupted a read"));
                }
                let answer = serde_json::from_str(&frame.data).map_err(invalid)?;
                if replay > 0 {
                    let crate::protocol::line::LineAnswer::Steps(batch) =
                        super::run_line::decoded(&answer)
                            .map_err(|error| invalid(error.message))?
                    else {
                        return Err(invalid("invalid replayed step receipts"));
                    };
                    replay = replay
                        .checked_sub(batch.steps.len())
                        .ok_or_else(|| invalid("unexpected replayed step count"))?;
                    return Ok(false);
                }
                reports(
                    client,
                    delivery,
                    state,
                    json_output,
                    answer,
                    "steps",
                    transfer.published(),
                )?;
                *transfer = Transfer::Ready;
                return Ok(false);
            }
            if transfer.published() {
                return Err(invalid("missing step receipts after publication"));
            }
            if frame.event == "candidate"
                && matches!(transfer, Transfer::Ready | Transfer::Candidates)
            {
                *transfer = Transfer::Candidates;
                state
                    .spool
                    .as_mut()
                    .ok_or_else(|| invalid("unexpected picker transfer"))?
                    .append(&frame.data)?;
                return Ok(false);
            }
            if let Some(read) = delivery.read(state.offset).filter(|read| read.follow) {
                if frame.event != "record"
                    || !matches!(transfer, Transfer::Ready | Transfer::Follow)
                {
                    return Err(invalid("unexpected follow event"));
                }
                *transfer = Transfer::Follow;
                super::follow::record(client, &read.options, &frame.data, json)?;
                return Ok(false);
            }
            match frame.event.as_str() {
                "begin" => {
                    transfer.begin(delivery, state.offset, &frame.data, json_output)?;
                }
                "record" => {
                    transfer.record(&frame.data, json, json_output)?;
                }
                "blob" => {
                    let chunk: ReadBlobChunk =
                        serde_json::from_str(&frame.data).map_err(invalid)?;
                    let bytes = base64::engine::general_purpose::STANDARD
                        .decode(&chunk.base64)
                        .map_err(invalid)?;
                    transfer
                        .directory()
                        .ok_or_else(|| invalid("blob transfer requires directory delivery"))?
                        .blob_chunk(chunk.hash, chunk.offset, &bytes)
                        .map_err(invalid)?;
                    if json {
                        json_event(json_output, "blob", &chunk)?;
                    }
                }
                "complete" => {
                    let code =
                        transfer.complete(delivery, state.offset, &frame.data, json_output)?;
                    *transfer = Transfer::Published;
                    self.code = Some(match (self.code, code) {
                        (Some(5), _) | (_, 5) => 5,
                        (Some(0), _) | (_, 0) => 0,
                        _ => 1,
                    });
                }
                _ => {
                    return Err(invalid("unknown read stream event"));
                }
            }
            Ok(false)
        };
        // Even a broken stdout pipe is a local failure and cannot be retried.
        let result = match run(&mut |frame| consume(frame).map_err(invalid)) {
            Ok(Some(mut answer)) => {
                if delivery.reconnect()
                    && answer
                        .failure()
                        .is_some_and(|failure| failure.is(polylogue_model::Code::NotRunning))
                {
                    return Err(Stop::Refused(Box::new(answer)));
                }
                if let Transfer::Reading { sink: pending, .. } = transfer {
                    if answer.is_error() {
                        if let Sink::Directory(bundle) = pending {
                            answer
                                .envelope
                                .notes
                                .push(bundle.error("bundle incomplete").to_string());
                        }
                    } else {
                        return Err("line ended inside a read".into());
                    }
                }
                // Only the complete event publishes a file. A refusal may
                // still carry earlier receipts and the remaining step reports.
                let published = transfer.published();
                *transfer = Transfer::Ready;
                reports(
                    client,
                    delivery,
                    state,
                    json_output,
                    answer,
                    crate::protocol::stream::ANSWER_EVENT,
                    published,
                )
                .map_err(|error| error.to_string())?;
                let exit = state.exit_code();
                return Ok(match (exit, self.code) {
                    (0 | 1, Some(5)) => 5,
                    (0, Some(1)) if delivery.rows.steps.len() == 1 => 1,
                    _ => exit,
                });
            }
            Ok(None) => return Err("the read stream stopped before validated completion".into()),
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
                ) =>
            {
                // The daemon did not say what it ran. A line that selects by a
                // query (or a verb's usual rows) may rank its rows, and is not
                // offered again without a deadline; references and commands are.
                let failure = crate::protocol::store_failure(
                    &polylogue_store::StoreError::ReadDeadlineExceeded,
                );
                let one_session = delivery
                    .rows
                    .selection
                    .as_deref()
                    .is_some_and(crate::daemon::execution::names_session)
                    || matches!(delivery.rows.references.as_slice(), [name] if crate::daemon::execution::names_session(name));
                let hint = crate::daemon::execution::timeout_hint(!delivery.may_rank, one_session);
                let mut answer = command_surface::Answer::error(failure.with_hint(hint));
                if !delivery.may_rank {
                    let mut lifted = delivery.request.clone();
                    lifted.deadline = command_surface::Deadline::None;
                    answer = answer.with_next("complete without a deadline", lifted);
                }
                if let Some(bundle) = transfer.directory() {
                    answer
                        .envelope
                        .notes
                        .push(bundle.error("read deadline exceeded").to_string());
                }
                Stop::Refused(Box::new(answer))
            }
            Err(error) if delivery.reconnect() && super::run_line::lost_connection(&error) => {
                Stop::Refused(Box::new(command_surface::Answer::error(
                    crate::protocol::failure(polylogue_model::Code::NotRunning, error.to_string()),
                )))
            }
            Err(error) => Stop::Local(match transfer.directory() {
                Some(bundle) => bundle.error(error.to_string()).to_string(),
                _ => error.to_string(),
            }),
        };
        Err(result)
    }
}

fn json_event(stdout: &mut dyn Write, event: &str, data: &impl serde::Serialize) -> io::Result<()> {
    emit(stdout, &event_line(event, data, &[]))
}

fn event_line(
    event: &str,
    data: &impl serde::Serialize,
    citations: &[polylogue_render::Quotation<'_>],
) -> String {
    #[derive(serde::Serialize)]
    struct Event<'a, T> {
        event: &'a str,
        data: &'a T,
        #[serde(skip_serializing_if = "<[_]>::is_empty")]
        citations: &'a [polylogue_render::Quotation<'a>],
    }
    let frame = Event {
        event,
        data,
        citations,
    };
    polylogue_render::terminal::json(&frame, false)
}
fn emit(stdout: &mut dyn Write, line: &str) -> io::Result<()> {
    writeln!(stdout, "{line}")?;
    stdout.flush()
}

/// A steps event carries only completed reports. The separate terminal
/// answer can also be a refusal with or without a partial value.
fn reports(
    client: &crate::config::Client,
    delivery: &super::run_line::Delivery<'_>,
    state: &mut super::run_line::OutputState,
    json_output: &mut dyn Write,
    answer: command_surface::Answer<serde_json::Value>,
    event: &str,
    published: bool,
) -> io::Result<()> {
    use crate::protocol::line::{LineAnswer, StepAnswer, StepOutcome};
    if event == "steps" && (answer.is_error() || answer.value().is_none()) {
        return Err(invalid("a steps event must contain completed reports"));
    }
    if answer.value().is_none() {
        state.accept(&answer);
        if delivery.json {
            json_event(json_output, event, &answer)?;
        } else {
            super::fail_answer(client.output, false, &answer);
        }
        return Ok(());
    }
    let line = super::run_line::decoded(&answer).map_err(|error| invalid(error.message))?;
    let LineAnswer::Steps(steps) = &line else {
        return Err(invalid("expected step reports"));
    };
    if event == "steps" && steps.steps.is_empty() {
        return Err(invalid("empty step receipt"));
    }
    if published
        && !answer.is_error()
        && !matches!(
            steps.steps.first().map(|step| &step.outcome),
            Some(StepOutcome::Done {
                reply: StepAnswer::Streamed(_),
                ..
            })
        )
    {
        return Err(invalid("missing receipt for the published read"));
    }
    if event == crate::protocol::stream::ANSWER_EVENT
        && !answer.is_error()
        && let Some(spool) = state.spool.as_mut()
    {
        spool.confirm(steps.resolved.as_ref().map(|summary| summary.count))?;
    }
    if delivery.json {
        let shown = crate::actions::Target::local(client)
            .json(answer)
            .map_err(|e| invalid(e.message))?;
        json_event(json_output, event, &shown)?;
        state.accept(&shown);
        if client.output.stdout_terminal {
            for (index, step) in steps.steps.iter().enumerate() {
                if matches!(
                    step.outcome,
                    StepOutcome::Done {
                        reply: StepAnswer::Read(_),
                        ..
                    }
                ) {
                    state
                        .connection
                        .displayed(Displayed::Step(state.offset + index));
                }
            }
        }
        state.offset += steps.steps.len();
    } else {
        super::run_line::output(delivery, &line, &answer, client, state);
    }
    Ok(())
}

fn written(json_output: &mut dyn Write, value: serde_json::Value, code: u8) -> io::Result<()> {
    let answer = if code == 5 {
        command_surface::Answer {
            outcome: command_surface::Outcome::Degraded {
                value,
                missing: vec!["the reading has incomplete coverage or a stale index".into()],
            },
            envelope: command_surface::Envelope {
                next: vec![],
                ..Default::default()
            },
        }
    } else if code == 1 {
        command_surface::Answer {
            outcome: command_surface::Outcome::Empty(value),
            envelope: command_surface::Envelope {
                notes: vec![],
                next: vec![],
                ..Default::default()
            },
        }
    } else {
        command_surface::Answer::ok(value)
    };
    json_event(json_output, "written", &answer)
}

/// A stream that does not hold what the read promised.
fn invalid(error: impl std::fmt::Display) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, error.to_string())
}
