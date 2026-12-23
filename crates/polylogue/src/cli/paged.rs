//! Text on its way to a person's terminal: written there when it fits the
//! screen, through the configured pager when it does not.

use std::cell::Cell;
use std::io::{self, Write};
use std::process::{Child, ChildStdin};
use std::rc::Rc;

/// Holds what it is given until that no longer fits the screen, then starts
/// the pager and streams into it.
pub(crate) struct Paged<'a> {
    client: &'a crate::config::Client,
    out: Out,
    rows: usize,
    columns: usize,
    streaming: Rc<Cell<bool>>,
}

enum Out {
    Held(Vec<u8>),
    Pager(Child, ChildStdin),
}

impl<'a> Paged<'a> {
    /// With `always`, the pager was asked for and starts whatever the length.
    pub(crate) fn new(client: &'a crate::config::Client, always: bool) -> io::Result<Self> {
        // A terminal that does not know its size reports none.
        let (columns, rows) = rustix::termios::tcgetwinsize(io::stdout())
            .ok()
            .map(|size| (size.ws_col, size.ws_row))
            .filter(|&(columns, rows)| columns > 0 && rows > 0)
            .unwrap_or((80, 24));
        let mut paged = Self {
            client,
            out: Out::Held(Vec::new()),
            rows: usize::from(rows),
            columns: usize::from(columns),
            streaming: Rc::default(),
        };
        if always {
            paged.start()?;
        }
        Ok(paged)
    }

    /// Whether the pager runs, so that what is written is shown at once.
    pub(crate) fn streaming(&self) -> Rc<Cell<bool>> {
        Rc::clone(&self.streaming)
    }

    fn start(&mut self) -> io::Result<()> {
        let (pager, mut input) = start_pager(self.client)?;
        let held = match &mut self.out {
            Out::Held(held) => std::mem::take(held),
            Out::Pager(..) => return Ok(()),
        };
        self.streaming.set(true);
        let written = input.write_all(&held);
        self.out = Out::Pager(pager, input);
        written
    }

    /// Writes out what fits the screen, or waits for the reader to leave
    /// the pager. A pager that fails is an error; one its reader closed
    /// early is not.
    pub(crate) fn finish(self) -> io::Result<()> {
        match self.out {
            Out::Held(held) => {
                let mut stdout = io::stdout().lock();
                stdout.write_all(&held)?;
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
            Out::Pager(_, input) => return input.write(bytes),
            Out::Held(held) => held.extend_from_slice(bytes),
        }
        if let Out::Held(held) = &self.out
            // The shell's prompt takes the last row.
            && polylogue_render::screen_rows(&String::from_utf8_lossy(held), self.columns)
                >= self.rows
        {
            self.start()?;
        }
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        match &mut self.out {
            Out::Held(_) => Ok(()),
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
/// standard input piped.
fn start_pager(client: &crate::config::Client) -> io::Result<(Child, ChildStdin)> {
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
