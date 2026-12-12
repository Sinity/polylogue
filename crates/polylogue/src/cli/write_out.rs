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
    display: (Arc<Connection>, usize),
    last_step: bool,
    destination: Option<&super::line::Destination>,
    step_format: Option<&str>,
) -> Result<(), command_surface::Failure> {
    use super::line::Destination;
    use crate::protocol::line::{LineAnswer, StepAnswer, StepOutcome, StepReport, StepsAnswer};
    let line = LineAnswer::Steps(StepsAnswer {
        resolved: None,
        steps: vec![StepReport {
            verb: "read".into(),
            request_id: None,
            outcome: StepOutcome::Done {
                reply: StepAnswer::Read(Box::new(page.clone())),
                undo: vec![],
            },
        }],
    });
    let answer = command_surface::Answer::ok(
        serde_json::to_value(line).expect("a typed reading serializes"),
    );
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
        Some(Destination::Pager) => through_pager(&daemon, client, answer, format, display),
        None if last_step && client.output.stdout_terminal => {
            through_pager(&daemon, client, answer, format, display)
        }
        _ => {
            let terminal = client.output.stdout_terminal
                && matches!(destination, None | Some(Destination::Stdout));
            one_page(
                client,
                answer,
                format,
                step_format.is_none(),
                terminal.then_some(display),
            )
        }
    };
    result.map(|_| ()).map_err(|error| {
        crate::protocol::failure(
            polylogue_model::Code::ReadOutput,
            match error {
                OutputError::Text(text) => text,
                OutputError::Answer(answer) => serde_json::to_string(&answer).unwrap_or_default(),
            },
        )
    })
}
pub(crate) fn line_stream(
    client: &crate::config::Client,
    accepted: &command_surface::RunnableRequest,
    parsed: &super::line::ParsedLine,
    state: &mut super::run_line::OutputState,
) -> u8 {
    let mut call = accepted.clone();
    for (wire, step) in call.arguments["steps"]
        .as_array_mut()
        .expect("line steps")
        .iter_mut()
        .zip(&parsed.steps)
    {
        if step.step["follow"] == true {
            wire.as_object_mut()
                .expect("read step")
                .remove("until_idle");
        }
        if step.verb == "read"
            && matches!(
                step.to,
                Some(super::line::Destination::File(_) | super::line::Destination::Dir(_))
            )
        {
            // Bundles carry the bytes of their attachments, and preserve
            // inherited prefixes unless explicitly hidden.
            let directory = match &step.to {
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
                let format = match &step.to {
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
    let connection = state.connection.clone();
    let result = write_read_stream(client, parsed, state, |callback| {
        crate::client::Exchange {
            connection: Some(&connection),
            ..crate::client::Exchange::new(&call)
        }
        .stream(&daemon, callback)
    });
    match result {
        Ok(code) => code,
        Err(error) => output_failure(error, client, parsed.line.json),
    }
}

/// One page as `format`, the first line bold on a colour terminal.
fn encode_page(
    client: &crate::config::Client,
    answer: &command_surface::Answer<serde_json::Value>,
    format: polylogue_render::Format,
) -> Result<(Vec<u8>, Option<ReadyCall>), OutputError> {
    let page = page_of(answer)?;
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
    Ok((encoded, page.document.footer.next))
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
    answer: command_surface::Answer<serde_json::Value>,
    format: polylogue_render::Format,
    format_unnamed: bool,
    display: Option<(Arc<Connection>, usize)>,
) -> Result<u8, OutputError> {
    let (encoded, mut next) = encode_page(client, &answer, format)?;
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
    page_notes(client, &answer);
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
    Ok(answer.exit_code())
}

/// On a terminal: every page of the reading, following each page's `next`,
/// encoded as one document into the pager as the pages arrive, so the
/// whole read is shown once, under one header.
fn through_pager(
    daemon: &crate::client::Address,
    client: &crate::config::Client,
    mut answer: command_surface::Answer<serde_json::Value>,
    format: polylogue_render::Format,
    (mut connection, mut index): (Arc<Connection>, usize),
) -> Result<u8, OutputError> {
    let first = page_of(&answer)?;
    let (mut pager, out) = start_pager(client).map_err(|e| e.to_string())?;
    let mut input = BoldFirstLine {
        out,
        state: if format == polylogue_render::Format::Terminal && client.output.stdout_color() {
            FirstLineBold::Before
        } else {
            FirstLineBold::Done
        },
    };
    let mut code = answer.exit_code();
    let shown = (|| -> Result<bool, OutputError> {
        // A pager closed before the end has shown what its reader wanted.
        let closed = |error: &io::Error| error.kind() == io::ErrorKind::BrokenPipe;
        page_notes(client, &answer);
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
            answer = connection
                .call(daemon, &next.request)
                .map_err(|e| e.to_string())?;
            code = code.max(answer.exit_code());
            page_notes(client, &answer);
            page = page_of(&answer)?;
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
    Ok(code)
}

/// Starts the configured pager (`$PAGER`, default `less -FRX`) with its
/// standard input piped.
pub(crate) fn start_pager(
    client: &crate::config::Client,
) -> io::Result<(std::process::Child, std::process::ChildStdin)> {
    let mut pager = std::process::Command::new("sh")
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
    parsed: &super::line::ParsedLine,
    state: &mut super::run_line::OutputState,
    run: impl FnOnce(
        &mut dyn FnMut(command_surface::SseEvent) -> io::Result<bool>,
    ) -> io::Result<Option<command_surface::Answer<serde_json::Value>>>,
) -> Result<u8, OutputError> {
    use super::line::Destination;
    let json = parsed.line.json;
    let mut sink = None;
    let mut completed = false;
    let mut code = 0_u8;
    let mut failed = None;
    let mut on_frame = |frame: command_surface::SseEvent| {
        let follow_record = frame.event == "record"
            && parsed
                .steps
                .get(state.offset)
                .is_some_and(|step| step.step["follow"] == true);
        if json && !follow_record {
            let data: serde_json::Value =
                serde_json::from_str(&frame.data).map_err(io::Error::other)?;
            writeln!(
                io::stdout().lock(),
                "{}",
                polylogue_render::terminal::json(
                    &serde_json::json!({"event":frame.event,"data":data}),
                    false
                )
            )?;
        }
        if matches!(
            frame.event.as_str(),
            "steps" | crate::protocol::stream::ANSWER_EVENT
        ) {
            let answer: command_surface::Answer<crate::protocol::line::LineAnswer> =
                serde_json::from_str(&frame.data).map_err(io::Error::other)?;
            if let Some(crate::protocol::line::LineAnswer::Steps(steps)) = answer.value() {
                for step in &steps.steps {
                    if let crate::protocol::line::StepOutcome::Failed { error } = &step.outcome {
                        failed.get_or_insert(error.kind.exit_code());
                    }
                }
            }
            if !json {
                let reported = super::run_line::stream_steps(&frame.data, parsed, client, state)?;
                match reported {
                    std::ops::ControlFlow::Continue(5) => code = 5,
                    std::ops::ControlFlow::Break(failure) => {
                        failed.get_or_insert(failure);
                    }
                    _ => {}
                }
            } else if let Some(crate::protocol::line::LineAnswer::Steps(steps)) = answer.value() {
                state.accept(&answer);
                if client.output.stdout_terminal {
                    io::stdout().flush()?;
                    for (index, step) in steps.steps.iter().enumerate() {
                        if matches!(
                            step.outcome,
                            crate::protocol::line::StepOutcome::Done {
                                reply: crate::protocol::line::StepAnswer::Read(_),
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
            }
            if frame.event == crate::protocol::stream::ANSWER_EVENT {
                if sink.is_some() {
                    return Err(io::Error::other("line ended inside a read"));
                }
                completed = true;
                // A read this stream delivered degraded stays degraded; an
                // empty read defers to the line, which other steps may
                // have answered.
                code = failed.unwrap_or_else(|| if code == 5 { 5 } else { state.exit_code() });
                return Ok(true);
            }
            return Ok(false);
        }
        if follow_record {
            let step = &parsed.steps[state.offset].step;
            if super::follow::record(client, step, &frame.data, json)? {
                completed = true;
                return Ok(true);
            }
            return Ok(false);
        }
        match frame.event.as_str() {
            "begin" => {
                let step = parsed
                    .steps
                    .get(state.offset)
                    .ok_or_else(|| io::Error::other("read stream has no declared step"))?;
                let destination = match &step.to {
                    Some(Destination::File(path) | Destination::Dir(path)) => Some(path.as_path()),
                    _ => None,
                };
                let directory = matches!(&step.to, Some(Destination::Dir(_)))
                    || destination.is_some_and(|path| path.is_dir());
                let format = match (step.step["format"].as_str(), destination) {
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
                completed = false;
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
    // The final answer ends the line like its `steps` events; a failure
    // after events have arrived is that answer's error.
    let result = match run(&mut on_frame) {
        Ok(Some(answer)) if !answer.is_error() => serde_json::to_string(&answer)
            .map_err(io::Error::other)
            .and_then(|data| {
                on_frame(command_surface::SseEvent {
                    id: None,
                    event: crate::protocol::stream::ANSWER_EVENT.into(),
                    data,
                    retry: None,
                })
            })
            .map(drop)
            .map_err(Refusal::Io),
        Ok(Some(answer)) => Err(Refusal::Answer(Box::new(answer))),
        Ok(None) => Ok(()),
        Err(error)
            if matches!(
                error.kind(),
                io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
            ) =>
        {
            // The daemon did not say what it ran. A line that selects by a
            // query (or a verb's usual rows) may rank its rows, and is not
            // offered again without a deadline; references and commands are.
            use super::line::FirstWord;
            let failure =
                crate::protocol::store_failure(&polylogue_store::StoreError::ReadDeadlineExceeded);
            let answer = if !matches!(
                parsed.first,
                FirstWord::Nothing
                    | FirstWord::Stdin
                    | FirstWord::Command
                    | FirstWord::Reference
                    | FirstWord::RowNumbers
            ) {
                command_surface::Answer::error(
                    failure.with_hint(crate::daemon::execution::RANKED_HINT),
                )
            } else {
                let mut lifted = super::run_line::request(parsed).map_err(|error| error.message)?;
                lifted.deadline = command_surface::Deadline::None;
                command_surface::Answer::error(
                    failure.with_hint("rerun with `--deadline none`, or narrow to one session"),
                )
                .with_next("complete without a deadline", lifted)
            };
            Err(Refusal::Answer(Box::new(answer)))
        }
        Err(error) => Err(Refusal::Io(error)),
    };
    if let Err(error) = result {
        let kept = if let Some(Sink::Directory(bundle)) = sink.as_mut() {
            Some(bundle.error(error.to_string()).to_string())
        } else {
            None
        };
        return Err(match error {
            Refusal::Answer(mut answer) => {
                if let (
                    Some(note),
                    command_surface::Answer {
                        outcome: command_surface::Outcome::Error(_),
                        envelope: command_surface::Envelope { notes, .. },
                        ..
                    },
                ) = (kept, answer.as_mut())
                {
                    notes.push(note);
                }
                OutputError::Answer(answer)
            }
            Refusal::Io(other) => OutputError::Text(kept.unwrap_or_else(|| other.to_string())),
        });
    }
    if !completed {
        return Err("the read stream stopped before validated completion".into());
    }
    Ok(code)
}
/// How a streamed line ended without completing.
enum Refusal {
    Answer(Box<command_surface::Answer<serde_json::Value>>),
    Io(io::Error),
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Answer(answer) => match answer.failure() {
                Some(failure) => formatter.write_str(&failure.message),
                None => formatter.write_str("the line failed"),
            },
            Self::Io(error) => error.fmt(formatter),
        }
    }
}

fn written(value: serde_json::Value, code: u8) -> io::Result<()> {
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
    let event = serde_json::json!({"event":"written", "data":answer});
    writeln!(
        io::stdout().lock(),
        "{}",
        polylogue_render::terminal::json(&event, false)
    )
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
