//! Client output of the same finite reading. Files and directories publish
//! only after a validated completion; staged failures keep their diagnosis.
pub(crate) mod bundle;

#[cfg(test)]
mod tests;

use crate::client::Connection;
use crate::protocol::wire::Displayed;
use base64::Engine as _;
use polylogue_model::{bundle::Counts, read::*};
use std::io::{self, BufWriter, Seek, Write};
use std::sync::Arc;

#[derive(Debug)]
enum OutputError {
    Text(String),
    Answer(Box<command_surface::Answer<serde_json::Value>>),
}
impl From<String> for OutputError {
    fn from(value: String) -> Self {
        Self::Text(value)
    }
}
impl From<&str> for OutputError {
    fn from(value: &str) -> Self {
        Self::Text(value.into())
    }
}

fn output_failure(error: OutputError, client: &crate::config::Client, json: bool) -> u8 {
    let answer = match error {
        OutputError::Text(error) => command_surface::Answer::error(crate::protocol::failure(
            polylogue_model::Code::ReadOutput,
            error,
        )),
        OutputError::Answer(answer) => *answer,
    };
    super::fail_answer(client.output, json, &answer);
    answer.exit_code()
}

fn page_of(answer: &command_surface::Answer<serde_json::Value>) -> Result<ReadPage, OutputError> {
    if answer.is_error() {
        return Err(OutputError::Answer(Box::new(answer.clone())));
    }
    let Some(value) = answer.value() else {
        return Err(OutputError::Answer(Box::new(answer.clone())));
    };
    let line: crate::protocol::line::LineAnswer =
        serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
    match line {
        crate::protocol::line::LineAnswer::Steps(steps) => steps
            .steps
            .into_iter()
            .find_map(|step| match step.outcome {
                crate::protocol::line::StepOutcome::Done {
                    reply: crate::protocol::line::StepAnswer::Read(page),
                    ..
                } => Some(*page),
                _ => None,
            })
            .ok_or_else(|| OutputError::Text("the line returned no reading".into())),
        _ => Err("the line returned no reading".into()),
    }
}
/// Writes one page of a line; `last_step` is whether it is the line's final step,
/// which sends terminal output through the pager.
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
        Some(Destination::Pager) => through_pager(&daemon, client, page, format, display, state),
        None if last_step && client.output.stdout_terminal => {
            through_pager(&daemon, client, page, format, display, state)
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
    result.map_err(|error| match error {
        OutputError::Text(text) => {
            crate::protocol::failure(polylogue_model::Code::ReadOutput, text)
        }
        OutputError::Answer(answer) => answer
            .failure()
            .cloned()
            .unwrap_or_else(|| crate::protocol::protocol_mismatch("rows", "missing reading")),
    })
}
pub(crate) fn line_stream(
    client: &crate::config::Client,
    delivery: &super::run_line::Delivery<'_>,
    state: &mut super::run_line::OutputState,
) -> u8 {
    let mut call = delivery.request.clone();
    for (index, wire) in call.arguments["steps"]
        .as_array_mut()
        .expect("line steps")
        .iter_mut()
        .enumerate()
    {
        let to = delivery.destination(index);
        if wire["follow"] == true {
            wire.as_object_mut()
                .expect("read step")
                .remove("until_idle");
        }
        if wire["verb"] == "read"
            && matches!(
                to,
                Some(super::line::Destination::File(_) | super::line::Destination::Dir(_))
            )
        {
            // Bundles carry the bytes of their attachments, and preserve
            // inherited prefixes unless explicitly hidden.
            let directory = match to {
                Some(super::line::Destination::Dir(_)) => true,
                Some(super::line::Destination::File(path)) => path.is_dir(),
                _ => false,
            };
            wire["delivery"] = serde_json::json!(if directory { "bundle" } else { "stream" });
            if directory {
                let hidden = wire["hide"]
                    .as_array()
                    .is_some_and(|words| words.iter().any(|word| word == "inherited"));
                if !hidden {
                    let show = wire
                        .as_object_mut()
                        .expect("read step")
                        .entry("show")
                        .or_insert_with(|| serde_json::json!([]))
                        .as_array_mut()
                        .expect("typed read show words");
                    if !show.iter().any(|word| word == "inherited") {
                        show.push(serde_json::json!("inherited"));
                    }
                }
            }
            if wire["format"].is_null() {
                let format = match to {
                    Some(super::line::Destination::File(path)) if !directory => {
                        polylogue_render::Format::for_file(path)
                    }
                    _ => polylogue_render::Format::Markdown,
                };
                wire["format"] = serde_json::json!(format.name());
            }
        }
    }
    let daemon = crate::client::Address::of(&client.paths, &client.archive);
    // Reconnect at most once, using the exact admitted request. The daemon
    // journal owns the resolution and every completed effect. Suppress only
    // reports already delivered, and never splice two candidate transfers.
    let mut retry = state.spool.is_some()
        && serde_json::from_value::<crate::protocol::line::Rows>(call.arguments.clone())
            .is_ok_and(|rows| rows.access() > crate::commands::ToolAccess::Read);
    let result = loop {
        let connection = state.connection.clone();
        let mut delivered = state.offset;
        let result = write_read_stream(client, delivery, state, &mut io::stdout(), |callback| {
            crate::client::Exchange {
                connection: Some(&connection),
                ..crate::client::Exchange::new(&call)
            }
            .stream(&daemon, |frame| {
                if delivered > 0 {
                    if frame.event != "steps" {
                        if matches!(
                            frame.event.as_str(),
                            "begin" | "record" | "blob" | "complete"
                        ) {
                            return Ok(false);
                        }
                        return Err(invalid("missing replayed step receipts"));
                    }
                    let answer = serde_json::from_str(&frame.data).map_err(invalid)?;
                    let crate::protocol::line::LineAnswer::Steps(batch) =
                        super::run_line::decoded(&answer)
                            .map_err(|error| invalid(error.message))?
                    else {
                        return Err(invalid("invalid replayed step receipts"));
                    };
                    delivered = delivered
                        .checked_sub(batch.steps.len())
                        .ok_or_else(|| invalid("unexpected replayed step count"))?;
                    return Ok(false);
                }
                callback(frame)
            })
        });
        if retry
            && state.local_exit.is_none()
            && matches!(&result, Err(OutputError::Answer(answer))
            if answer.failure().and_then(|error| error.code.as_deref()) == Some(polylogue_model::Code::NotRunning.as_str()))
        {
            retry = false;
            state.connection = Arc::default();
            state.spool =
                match super::picker::Spool::new(&client.paths.runtime_dir(&client.archive)) {
                    Ok(spool) => Some(spool),
                    Err(error) => break Err(OutputError::Text(error.to_string())),
                };
            continue;
        }
        break result;
    };
    match result {
        Ok(code) => code,
        Err(error) => {
            let code = output_failure(error, client, delivery.json);
            state.local_exit.get_or_insert(code);
            code
        }
    }
}

/// One page as `format`, the first line bold on a colour terminal.
fn encode_page(
    client: &crate::config::Client,
    page: &ReadPage,
    format: polylogue_render::Format,
) -> Result<(Vec<u8>, Option<ReadyCall>), OutputError> {
    let mut encoded = Vec::new();
    polylogue_render::encode_document(
        &page.document,
        format,
        polylogue_render::EncodeOptions {
            commands: Some(crate::commands::declarations()),
            ..Default::default()
        },
        &mut encoded,
    )
    .map_err(|e| e.to_string())?;
    if format == polylogue_render::Format::Terminal {
        let text = String::from_utf8(encoded).map_err(|e| e.to_string())?;
        encoded = polylogue_render::terminal::bold_first_line(&text, client.output.stdout_color())
            .into_bytes();
    }
    Ok((encoded, page.document.footer.next.clone()))
}

/// Notes and degraded parts of an answer, on standard error.
fn page_notes(client: &crate::config::Client, answer: &command_surface::Answer<serde_json::Value>) {
    for note in crate::protocol::notes(answer) {
        eprint!(
            "{}",
            super::print::diagnostic("note", note, None, client.output.stderr_color())
        );
    }
}

/// Not a terminal: the page on standard output, then its notes and the
/// command that continues it on standard error. The continuation is printed
/// with the caller's own format: a read that named none is rendered here from
/// the daemon's JSON, so its next page names none either (the daemon reads
/// JSON for an absent format, the format its cursor was sealed with).
fn one_page(
    client: &crate::config::Client,
    page: &ReadPage,
    format: polylogue_render::Format,
    format_unnamed: bool,
    display: Option<(Arc<Connection>, usize)>,
) -> Result<(), OutputError> {
    let (encoded, mut next) = encode_page(client, page, format)?;
    if format_unnamed
        && let Some(next) = next.as_mut()
        && let Some(steps) = next.request.arguments["steps"].as_array_mut()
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
    stdout
        .write_all(&encoded)
        .and_then(|()| stdout.flush())
        .map_err(|e| e.to_string())?;
    if let Some((connection, index)) = display {
        connection.displayed(Displayed::Step(index));
    }
    if let Some(next) = next {
        eprintln!(
            "continue: {}",
            polylogue_render::terminal::escape(
                &crate::commands::declarations()
                    .cli_command(&next.request)
                    .map_err(|e| e.to_string())?
            )
        );
    }
    Ok(())
}

/// On a terminal: every page of the reading, following each page's `next`,
/// encoded as one document into the pager as the pages arrive, so the
/// whole read is shown once, under one header.
fn through_pager(
    daemon: &crate::client::Address,
    client: &crate::config::Client,
    first: &ReadPage,
    format: polylogue_render::Format,
    (mut connection, mut index): (Arc<Connection>, usize),
    state: &mut super::run_line::OutputState,
) -> Result<(), OutputError> {
    let (mut pager, out) = start_pager(client).map_err(|e| e.to_string())?;
    let mut input = BoldFirstLine {
        out,
        state: if format == polylogue_render::Format::Terminal && client.output.stdout_color() {
            FirstLineBold::Before
        } else {
            FirstLineBold::Done
        },
    };
    let shown = (|| -> Result<bool, OutputError> {
        // A pager closed before the end has shown what its reader wanted.
        let closed = |error: &io::Error| error.kind() == io::ErrorKind::BrokenPipe;
        let mut encoder = match polylogue_render::Encoder::new(
            &first.document.header,
            format,
            polylogue_render::EncodeOptions {
                commands: Some(crate::commands::declarations()),
                ..Default::default()
            },
            &mut input,
        ) {
            Ok(encoder) => encoder,
            Err(error) if closed(&error) => return Ok(false),
            Err(error) => return Err(error.to_string().into()),
        };
        let mut page = first;
        let mut continued;
        loop {
            for item in &page.document.items {
                match encoder.push(item) {
                    Ok(()) => {}
                    Err(error) if closed(&error) => return Ok(false),
                    Err(error) => return Err(error.to_string().into()),
                }
            }
            let Some(next) = page.document.footer.next.clone() else {
                return match encoder.finish(&page.document.footer) {
                    Ok(_) => Ok(true),
                    Err(error) if closed(&error) => Ok(false),
                    Err(error) => Err(error.to_string().into()),
                };
            };
            // The encoder writes directly to the unbuffered pager pipe. The
            // page is complete even if a later continuation hits EPIPE.
            connection.displayed(Displayed::Step(index));
            index = 0;
            connection = Arc::default();
            let answer = connection
                .call(daemon, &next.request)
                .map_err(|e| e.to_string())?;
            state.accept(&answer);
            page_notes(client, &answer);
            continued = page_of(&answer)?;
            page = &continued;
        }
    })();
    drop(input);
    let status = pager.wait().map_err(|e| e.to_string())?;
    let finished = shown?;
    if !status.success() {
        return Err(format!("pager exited with {status}").into());
    }
    if finished {
        connection.displayed(Displayed::Step(index));
    }
    Ok(())
}

/// Starts the configured pager (`$PAGER`, default `less -FRX`) with its
/// standard input piped.
pub(crate) fn start_pager(
    client: &crate::config::Client,
) -> io::Result<(std::process::Child, std::process::ChildStdin)> {
    let mut command = std::process::Command::new("sh");
    if !client.output.stdout_terminal && std::io::IsTerminal::is_terminal(&io::stderr()) {
        // An interactive picker's standard output may be a shell capture.
        use std::os::fd::AsFd as _;
        command.stdout(io::stderr().as_fd().try_clone_to_owned()?);
    }
    let mut pager = command
        .arg("-c")
        .arg(&client.pager)
        .stdin(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| {
            io::Error::new(
                e.kind(),
                format!("starting the pager `{}`: {e}", client.pager),
            )
        })?;
    let input = pager.stdin.take().expect("piped pager input");
    Ok((pager, input))
}

/// Where a stream is in bolding its first line.
enum FirstLineBold {
    Before,
    Inside,
    Done,
}

/// Writes through, with the first line in bold, as
/// [`polylogue_render::terminal::bold_first_line`] does for a whole text.
struct BoldFirstLine<W> {
    out: W,
    state: FirstLineBold,
}

impl<W: Write> Write for BoldFirstLine<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.is_empty() {
            return Ok(0);
        }
        if let FirstLineBold::Before = self.state {
            self.out.write_all(b"\x1b[1m")?;
            self.state = FirstLineBold::Inside;
        }
        if let FirstLineBold::Inside = self.state
            && let Some(end) = bytes.iter().position(|&b| b == b'\n')
        {
            self.out.write_all(&bytes[..end])?;
            self.out.write_all(b"\x1b[0m")?;
            self.out.write_all(&bytes[end..])?;
            self.state = FirstLineBold::Done;
            return Ok(bytes.len());
        }
        self.out.write_all(bytes)?;
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        self.out.flush()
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

fn write_read_stream(
    client: &crate::config::Client,
    delivery: &super::run_line::Delivery<'_>,
    state: &mut super::run_line::OutputState,
    json_output: &mut dyn Write,
    run: impl FnOnce(
        &mut dyn FnMut(command_surface::SseEvent) -> io::Result<bool>,
    ) -> io::Result<Option<command_surface::Answer<serde_json::Value>>>,
) -> Result<u8, OutputError> {
    use super::line::Destination;
    let json = delivery.json;
    let mut sink = None;
    let mut stopped_early = false;
    let mut code = 0_u8;

    let mut on_frame = |frame: command_surface::SseEvent| {
        let follow_record = frame.event == "record"
            && delivery
                .steps
                .get(state.offset)
                .is_some_and(|step| step["follow"] == true);
        if frame.event == "candidate" {
            state
                .spool
                .as_mut()
                .ok_or_else(|| invalid("unexpected picker transfer"))?
                .append(&frame.data)?;
            return Ok(false);
        }
        if frame.event == "steps" {
            let answer = serde_json::from_str(&frame.data).map_err(invalid)?;
            reports(client, delivery, state, json_output, &answer, "steps")?;
            return Ok(false);
        }
        if json && !follow_record {
            let data: serde_json::Value = serde_json::from_str(&frame.data).map_err(invalid)?;
            json_event(json_output, &frame.event, &data)?;
        }
        if follow_record {
            let step = &delivery.steps[state.offset];
            if super::follow::record(client, step, &frame.data, json)? {
                stopped_early = true;
                return Ok(true);
            }
            return Ok(false);
        }
        match frame.event.as_str() {
            "begin" => {
                let step = delivery
                    .steps
                    .get(state.offset)
                    .ok_or_else(|| io::Error::other("read stream has no declared step"))?;
                let to = delivery.destination(state.offset);
                let destination = match to {
                    Some(Destination::File(path) | Destination::Dir(path)) => Some(path.as_path()),
                    _ => None,
                };
                let directory = matches!(to, Some(Destination::Dir(_)))
                    || destination.is_some_and(|path| path.is_dir());
                let format = match (step["format"].as_str(), destination) {
                    (Some(name), _) => polylogue_render::Format::parse(name)
                        .ok_or_else(|| io::Error::other("unknown read format"))?,
                    (None, Some(path)) if !directory => polylogue_render::Format::for_file(path),
                    (None, Some(_)) => polylogue_render::Format::Markdown,
                    (None, None) => polylogue_render::Format::Terminal,
                };
                let package_format = match format {
                    polylogue_render::Format::Json => Some(polylogue_model::bundle::Format::Json),
                    polylogue_render::Format::Jsonl => Some(polylogue_model::bundle::Format::Jsonl),
                    polylogue_render::Format::Markdown => {
                        Some(polylogue_model::bundle::Format::Markdown)
                    }
                    polylogue_render::Format::Html => Some(polylogue_model::bundle::Format::Html),
                    polylogue_render::Format::Terminal => None,
                };

                if sink.is_some() {
                    return Err(invalid("the read repeated its header"));
                }
                let mut header: ReadHeader = serde_json::from_str(&frame.data).map_err(invalid)?;
                let (Some(snapshot), Some(options)) = (&header.snapshot, &header.options) else {
                    return Err(invalid(
                        "the read stream's header has no snapshot or options",
                    ));
                };
                options.validate().map_err(invalid)?;
                if !snapshot.incomplete.is_empty()
                    || polylogue_model::missing::degrades(&snapshot.missing)
                {
                    code = 5;
                }
                sink = Some(if directory {
                    Sink::Directory(Box::new(
                        bundle::Bundle::new(
                            destination.ok_or_else(|| invalid("directory destination missing"))?,
                            header,
                            package_format.ok_or_else(|| invalid("directory format missing"))?,
                            true,
                        )
                        .map_err(invalid)?,
                    ))
                } else {
                    let output = if let Some(path) = destination {
                        Some(DocumentOutput::File(super::staged_file::StagedFile::new(
                            path,
                        )?))
                    } else if !json {
                        // Document stdout stays silent until the stream is validated.
                        Some(DocumentOutput::Stdout(tempfile::tempfile()?))
                    } else {
                        None
                    };
                    // The snapshot and options describe the transfer, not the document.
                    header.snapshot = None;
                    header.options = None;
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
                });
            }
            "record" => {
                let record: ReadRecord = serde_json::from_str(&frame.data).map_err(invalid)?;
                match sink
                    .as_mut()
                    .ok_or_else(|| invalid("the read omitted its header"))?
                {
                    Sink::Directory(bundle) => bundle.push(record).map_err(invalid)?,
                    Sink::Encoded { encoder, received } => {
                        if let Some(record) = record.record() {
                            record.validate().map_err(invalid)?;
                            count_record(received, record)?;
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
            }
            "blob" => {
                let chunk: ReadBlobChunk = serde_json::from_str(&frame.data).map_err(invalid)?;
                let bytes = base64::engine::general_purpose::STANDARD
                    .decode(chunk.base64)
                    .map_err(invalid)?;
                match sink
                    .as_mut()
                    .ok_or_else(|| invalid("blob preceded the read header"))?
                {
                    Sink::Directory(bundle) => bundle
                        .blob_chunk(chunk.hash, chunk.offset, &bytes)
                        .map_err(invalid)?,
                    Sink::Encoded { .. } => {
                        return Err(invalid("blob transfer requires directory delivery"));
                    }
                }
            }
            "complete" => {
                let footer: ReadFooter = serde_json::from_str(&frame.data).map_err(invalid)?;
                if footer.coverage.iter().any(|coverage| coverage.omitted > 0) {
                    code = 5;
                }
                if code == 0 && footer.shown == 0 && footer.counts.is_empty() {
                    code = 1;
                }
                let finished_sink = sink
                    .take()
                    .ok_or_else(|| invalid("the read completed before its header"))?;
                match finished_sink {
                    Sink::Directory(bundle) => {
                        let summary = bundle.finish(footer).map_err(invalid)?;
                        if json {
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
                            return Err(invalid(
                                "read completion counts disagree with its records",
                            ));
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
                                    io::copy(&mut output, &mut io::stdout().lock())?;
                                }
                            }
                        }
                    }
                }
                return Ok(false);
            }
            _ => {
                return Err(invalid("unknown read stream event"));
            }
        }
        Ok(false)
    };
    let result = match run(&mut on_frame) {
        Ok(Some(mut answer)) => {
            if state.spool.is_some()
                && answer.failure().and_then(|error| error.code.as_deref())
                    == Some(polylogue_model::Code::NotRunning.as_str())
            {
                return Err(OutputError::Answer(Box::new(answer)));
            }
            if let Some(pending) = sink.as_mut() {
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
            drop(sink);
            reports(
                client,
                delivery,
                state,
                json_output,
                &answer,
                crate::protocol::stream::ANSWER_EVENT,
            )
            .map_err(|error| error.to_string())?;
            return Ok(
                if state.local_exit.is_some() || answer.is_error() || code != 5 {
                    state.exit_code()
                } else {
                    5
                },
            );
        }
        Ok(None) if stopped_early => return Ok(state.local_exit.unwrap_or(code)),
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
            let failure =
                crate::protocol::store_failure(&polylogue_store::StoreError::ReadDeadlineExceeded);
            let answer = if delivery.may_rank {
                command_surface::Answer::error(
                    failure.with_hint(crate::daemon::execution::RANKED_HINT),
                )
            } else {
                let mut lifted = delivery.request.clone();
                lifted.deadline = command_surface::Deadline::None;
                command_surface::Answer::error(
                    failure.with_hint("rerun with `--deadline none`, or narrow to one session"),
                )
                .with_next("complete without a deadline", lifted)
            };
            let mut answer = answer;
            if let Some(Sink::Directory(bundle)) = sink.as_mut() {
                answer
                    .envelope
                    .notes
                    .push(bundle.error("read deadline exceeded").to_string());
            }
            OutputError::Answer(Box::new(answer))
        }
        Err(error)
            if state.spool.is_some()
                && matches!(
                    error.kind(),
                    io::ErrorKind::ConnectionReset
                        | io::ErrorKind::UnexpectedEof
                        | io::ErrorKind::ConnectionAborted
                ) =>
        {
            OutputError::Answer(Box::new(command_surface::Answer::error(
                crate::protocol::failure(polylogue_model::Code::NotRunning, error.to_string()),
            )))
        }
        Err(error) => OutputError::Text(match sink.as_mut() {
            Some(Sink::Directory(bundle)) => bundle.error(error.to_string()).to_string(),
            _ => error.to_string(),
        }),
    };
    Err(result)
}

fn json_event(stdout: &mut dyn Write, event: &str, data: &impl serde::Serialize) -> io::Result<()> {
    writeln!(
        stdout,
        "{}",
        polylogue_render::terminal::json(&serde_json::json!({"event":event,"data":data}), false)
    )?;
    stdout.flush()
}

/// A steps event carries only completed reports. The separate terminal
/// answer can also be a refusal with or without a partial value.
fn reports(
    client: &crate::config::Client,
    delivery: &super::run_line::Delivery<'_>,
    state: &mut super::run_line::OutputState,
    json_output: &mut dyn Write,
    answer: &command_surface::Answer<serde_json::Value>,
    event: &str,
) -> io::Result<()> {
    use crate::protocol::line::{LineAnswer, StepAnswer, StepOutcome};
    if event == "steps" && answer.is_error() {
        return Err(invalid("a steps event must contain completed reports"));
    }
    if delivery.json {
        json_event(json_output, event, answer)?;
    }
    if answer.value().is_none() {
        state.accept(answer);
        if !delivery.json {
            super::fail_answer(client.output, false, answer);
        }
        return Ok(());
    }
    let line = super::run_line::decoded(answer).map_err(|error| invalid(error.message))?;
    let LineAnswer::Steps(steps) = &line else {
        return Err(invalid("expected step reports"));
    };
    if event == crate::protocol::stream::ANSWER_EVENT
        && !answer.is_error()
        && let Some(spool) = state.spool.as_mut()
    {
        spool.confirm(steps.resolved.as_ref().map(|summary| summary.count))?;
    }
    if delivery.json {
        state.accept(answer);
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
        super::run_line::output(delivery, &line, answer, client, state);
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

fn count_record(counts: &mut Counts, record: &polylogue_model::bundle::Record) -> io::Result<()> {
    use polylogue_model::bundle::Record;
    let value = match record {
        Record::Session(_) => &mut counts.sessions,
        Record::Message(_) => &mut counts.messages,
        Record::Document(_) => &mut counts.documents,
        Record::Event(_) => &mut counts.events,
        Record::Link(_) => &mut counts.links,
        Record::Authored(_) => &mut counts.authored,
        Record::Annotation(_) => &mut counts.annotations,
        Record::Alternate(_) => &mut counts.alternates,
        Record::AlternatePart(_) => &mut counts.alternate_parts,
        Record::TextFragment(_) => return Err(invalid("text fragment records are import-only")),
        Record::Blob(_) => &mut counts.blobs,
        Record::Manifest(_) => {
            return Err(invalid("a read cannot contain an embedded manifest"));
        }
    };
    *value = value
        .checked_add(1)
        .ok_or_else(|| invalid("read count overflow"))?;
    Ok(())
}
