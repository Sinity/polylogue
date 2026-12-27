//! Text on its way to a person's terminal: written there when it fits the
//! screen, through the configured pager when it does not.

use std::io::{self, Write};
use std::os::unix::net::UnixStream;
use std::process::Child;

/// Holds what it is given until that no longer fits the screen, then starts
/// the pager and streams into it.
pub(crate) struct Paged<'a> {
    client: &'a crate::config::Client,
    out: Out,
}

enum Out {
    Held {
        bytes: Vec<u8>,
        screen: polylogue_render::ScreenRows,
        rows: usize,
    },
    Pager(Child, UnixStream),
}

impl<'a> Paged<'a> {
    /// With `always`, the pager was asked for and starts whatever the length.
    pub(crate) fn new(client: &'a crate::config::Client, always: bool) -> io::Result<Self> {
        let out = if always {
            let (pager, input) = start_pager(client)?;
            Out::Pager(pager, input)
        } else {
            // A terminal that does not know its size reports none.
            let (columns, rows) = rustix::termios::tcgetwinsize(io::stdout())
                .ok()
                .map(|size| (size.ws_col, size.ws_row))
                .filter(|&(columns, rows)| columns > 0 && rows > 0)
                .unwrap_or((80, 24));
            Out::Held {
                bytes: Vec::new(),
                screen: polylogue_render::ScreenRows::new(columns.into()),
                rows: rows.into(),
            }
        };
        Ok(Self { client, out })
    }

    /// Check for a reader that left before requesting a continuation.
    /// No new page is needed to discover an already closed socket.
    pub(crate) fn streaming(&self) -> io::Result<bool> {
        use rustix::event::{PollFd, PollFlags, Timespec, poll};
        let Out::Pager(_, input) = &self.out else {
            return Ok(false);
        };
        let mut fds = [PollFd::new(input, PollFlags::empty())];
        poll(&mut fds, Some(&Timespec::default()))?;
        if fds[0].revents().intersects(PollFlags::HUP | PollFlags::ERR) {
            return Err(io::ErrorKind::BrokenPipe.into());
        }
        Ok(true)
    }

    /// Writes out what fits the screen, or waits for the reader to leave
    /// the pager. A pager that fails is an error; one its reader closed
    /// early is not.
    pub(crate) fn finish(self) -> io::Result<()> {
        match self.out {
            Out::Held { bytes, .. } => {
                let mut stdout = io::stdout().lock();
                stdout.write_all(&bytes)?;
                stdout.flush()
            }
            Out::Pager(mut pager, input) => {
                drop(input);
                let status = pager.wait()?;
                if status.success() {
                    Ok(())
                } else {
                    Err(io::Error::other(format!("pager exited with {status}")))
                }
            }
        }
    }
}

impl Write for Paged<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        match &mut self.out {
            Out::Pager(_, input) => input.write(bytes),
            Out::Held {
                bytes: held,
                screen,
                rows,
            } => {
                // Reserve the last row for the shell prompt.
                if screen.push(bytes) < *rows {
                    held.extend_from_slice(bytes);
                    return Ok(bytes.len());
                }
                let (pager, mut input) = start_pager(self.client).inspect_err(|_| {
                    // On spawn failure finish still shows everything received so far.
                    held.extend_from_slice(bytes);
                })?;
                let written = input.write_all(held).and_then(|()| input.write(bytes));
                // Even on a broken pipe finish must reap the child.
                self.out = Out::Pager(pager, input);
                written
            }
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match &mut self.out {
            Out::Held { .. } => Ok(()),
            Out::Pager(_, input) => input.flush(),
        }
    }
}

/// Shows a whole text; answers whether its reader got to the end of it.
pub(crate) fn show(text: &str, client: &crate::config::Client, always: bool) -> io::Result<bool> {
    let mut paged = Paged::new(client, always)?;
    let written = paged.write_all(text.as_bytes());
    paged.finish()?;
    match written {
        Ok(()) => Ok(true),
        Err(error) if error.kind() == io::ErrorKind::BrokenPipe => Ok(false),
        Err(error) => Err(error),
    }
}

/// Starts the configured pager (`$PAGER`, default `less -FRX`) with its
/// standard input connected to a local stream. The CLI uses the default
/// SIGPIPE disposition for shell pipelines. UnixStream writes suppress
/// that signal for this descriptor alone, so we can reap a pager that quit.
fn start_pager(client: &crate::config::Client) -> io::Result<(Child, UnixStream)> {
    let mut command = std::process::Command::new("sh");
    if !client.output.stdout_terminal && std::io::IsTerminal::is_terminal(&io::stderr()) {
        // An interactive picker's standard output may be a shell capture.
        use std::os::fd::AsFd as _;
        command.stdout(io::stderr().as_fd().try_clone_to_owned()?);
    }
    let (input, reader) = UnixStream::pair()?;
    let pager = command
        .arg("-c")
        .arg(&client.pager)
        .stdin(std::os::fd::OwnedFd::from(reader))
        .spawn()
        .map_err(|e| {
            io::Error::new(
                e.kind(),
                format!("starting the pager `{}`: {e}", client.pager),
            )
        })?;
    Ok((pager, input))
}
