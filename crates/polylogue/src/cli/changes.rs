//! Printing the change feed. A completion line is forwarded only after every
//! preceding line has been written, then stdout is flushed.
use super::fail;
use crate::protocol::feed::Line;
use serde::Deserialize;
use std::io::{self, Write};
use std::process::ExitCode;

/// `dev feed`: writes one finite batch to stdout, ending with its
/// completion line.
pub fn run(
    values: &command_surface::ParsedCommand,
    client: &crate::config::Client,
    call: &command_surface::RunnableRequest,
) -> ExitCode {
    let timeout = call
        .deadline
        .duration(Some(crate::daemon::execution::default_read_deadline()));
    let daemon = crate::client::Address::of(&client.paths, &client.archive);
    let mut request = call.clone();
    // The feed's arguments: only the last applied position.
    request.arguments = values.request.arguments.clone();
    match send(&daemon, &request, &mut io::stdout().lock(), timeout) {
        Ok(code) => ExitCode::from(code),
        Err(e)
            if matches!(
                e.kind(),
                io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
            ) =>
        {
            fail(
                client.output,
                true,
                polylogue_model::Code::DeadlineExceeded,
                &e.to_string(),
            )
        }
        Err(e) => fail(
            client.output,
            true,
            polylogue_model::Code::Io,
            &e.to_string(),
        ),
    }
}

fn send(
    daemon: &crate::client::Address,
    request: &command_surface::RunnableRequest,
    output: &mut impl Write,
    timeout: Option<std::time::Duration>,
) -> io::Result<u8> {
    consume(output, |callback| {
        crate::client::call_streaming(daemon, request, timeout, callback)
    })
}

#[cfg(test)]
fn receive(mut input: &[u8], output: &mut impl Write) -> io::Result<u8> {
    consume(output, |callback| {
        crate::client::receive(&mut input, None, callback)
    })
}

/// The daemon is of this build, so its lines are forwarded as they are.
/// What can happen to them is a cut stream: only the completion line makes
/// the batch a success.
fn consume(
    output: &mut impl Write,
    run: impl FnOnce(
        &mut dyn FnMut(command_surface::SseEvent) -> io::Result<bool>,
    ) -> io::Result<Option<command_surface::Answer<serde_json::Value>>>,
) -> io::Result<u8> {
    let result = run(&mut |frame| {
        let value: serde_json::Value =
            serde_json::from_str(&frame.data).map_err(io::Error::other)?;
        let complete = matches!(
            Line::deserialize(&value).map_err(io::Error::other)?,
            Line::Complete { .. }
        );
        output.write_all(polylogue_render::terminal::json(&value, false).as_bytes())?;
        output.write_all(b"\n")?;
        if complete {
            output.flush()?;
        }
        Ok(complete)
    });
    match result? {
        None => Ok(0),
        Some(answer) if answer.is_error() => {
            let code = answer.exit_code();
            serde_json::to_writer(&mut *output, &answer)?;
            output.write_all(b"\n")?;
            output.flush()?;
            Ok(code)
        }
        Some(_) => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "the change feed answered without completing its batch",
        )),
    }
}

#[cfg(test)]
mod tests;
