//! The one HTTP exchange the vendor server needs: a JSON POST to a loopback
//! port, answered with a `Content-Length`, chunked or close-delimited body.
//! No proxy, redirect or TLS applies. Every socket wait is cut into short
//! slices that check the collector's stop flag, so a stop ends a request the
//! server accepted and never answered within one slice.
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// How long the connection itself may take.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
/// How long one socket wait lasts before the stop flag is checked again.
const SLICE: Duration = Duration::from_millis(100);
/// A status line or header longer than this is not the vendor server.
const LINE_LIMIT: u64 = 64 * 1024;

#[derive(Debug)]
pub(super) enum Error {
    /// The collector's stop flag was set while the request ran.
    Stopped,
    /// No connection, a broken one, or no reply within the bound.
    Unavailable(String),
    /// The server answered, but not with a usable success.
    Refused(String),
}

/// A request's socket with its deadline and the stop it observes.
struct Exchange<'a> {
    stream: TcpStream,
    deadline: Instant,
    stop: &'a AtomicBool,
}

impl Exchange<'_> {
    /// The next socket wait: at most one slice, ending at the deadline.
    /// The stop is checked only when a wait went unanswered, so a reply
    /// already sent is read in full.
    fn slice(&self) -> io::Result<Duration> {
        let left = self.deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(io::Error::new(io::ErrorKind::TimedOut, "timeout"));
        }
        Ok(left.min(SLICE))
    }
}

/// Marks an I/O error as the stop rather than a socket failure.
#[derive(Debug)]
struct Stopped;

impl std::fmt::Display for Stopped {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("stopped")
    }
}

impl std::error::Error for Stopped {}

fn waiting(e: &io::Error) -> bool {
    matches!(
        e.kind(),
        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
    ) && e.get_ref().is_none()
}

impl Read for Exchange<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        loop {
            self.stream.set_read_timeout(Some(self.slice()?))?;
            match self.stream.read(buf) {
                Err(e) if waiting(&e) => {
                    if self.stop.load(Ordering::Relaxed) {
                        return Err(io::Error::other(Stopped));
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                other => return other,
            }
        }
    }
}

impl Write for Exchange<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        loop {
            self.stream.set_write_timeout(Some(self.slice()?))?;
            match self.stream.write(buf) {
                Err(e) if waiting(&e) => {
                    if self.stop.load(Ordering::Relaxed) {
                        return Err(io::Error::other(Stopped));
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                other => return other,
            }
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        self.stream.flush()
    }
}

fn io_error(e: io::Error) -> Error {
    if e.get_ref().is_some_and(|inner| inner.is::<Stopped>()) {
        Error::Stopped
    } else if e.kind() == io::ErrorKind::TimedOut {
        Error::Unavailable("timeout".into())
    } else {
        Error::Unavailable(e.to_string())
    }
}

/// POSTs `body` to `path` on the loopback `port` and returns the reply body
/// of a 2xx answer, within `timeout` from the start, connection included.
pub(super) fn post(
    port: u16,
    path: &str,
    headers: &[(&str, &str)],
    body: &[u8],
    timeout: Duration,
    stop: &AtomicBool,
) -> Result<Vec<u8>, Error> {
    let deadline = Instant::now() + timeout;
    if stop.load(Ordering::Relaxed) {
        return Err(Error::Stopped);
    }
    let address = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    let stream = TcpStream::connect_timeout(&address, CONNECT_TIMEOUT.min(timeout))
        .map_err(|e| Error::Unavailable(format!("connection failed: {e}")))?;
    // Nagle only affects latency. Keep the connection if tuning is unavailable.
    stream.set_nodelay(true).ok();
    let mut exchange = Exchange {
        stream,
        deadline,
        stop,
    };
    let mut head = format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Length: {}\r\nConnection: close\r\n",
        body.len()
    );
    for (name, value) in headers {
        head.push_str(&format!("{name}: {value}\r\n"));
    }
    head.push_str("\r\n");
    exchange.write_all(head.as_bytes()).map_err(io_error)?;
    exchange.write_all(body).map_err(io_error)?;
    let mut reader = BufReader::new(exchange);
    let status = loop {
        let line = read_line(&mut reader)?;
        let status: u16 = line
            .strip_prefix("HTTP/1.")
            .and_then(|rest| rest.get(2..5))
            .and_then(|code| code.parse().ok())
            .ok_or_else(|| Error::Refused(format!("malformed status line {line:?}")))?;
        let mut length = None;
        let mut chunked = false;
        loop {
            let line = read_line(&mut reader)?;
            if line.is_empty() {
                break;
            }
            let Some((name, value)) = line.split_once(':') else {
                return Err(Error::Refused(format!("malformed header {line:?}")));
            };
            let value = value.trim();
            if name.eq_ignore_ascii_case("content-length") {
                length = Some(value.parse::<u64>().map_err(|error| {
                    Error::Refused(format!("malformed Content-Length: {error}"))
                })?);
            } else if name.eq_ignore_ascii_case("transfer-encoding") {
                chunked = value.to_ascii_lowercase().ends_with("chunked");
            }
        }
        // An interim answer (100 Continue) precedes the real one.
        if !(100..200).contains(&status) {
            break (status, length, chunked);
        }
    };
    let (status, length, chunked) = status;
    if !(200..300).contains(&status) {
        return Err(Error::Refused(format!("http status: {status}")));
    }
    let mut bytes = Vec::new();
    if chunked {
        loop {
            let line = read_line(&mut reader)?;
            let size = line.split(';').next().unwrap_or("").trim();
            let size = u64::from_str_radix(size, 16)
                .map_err(|error| Error::Refused(format!("malformed chunk size: {error}")))?;
            if size == 0 {
                while !read_line(&mut reader)?.is_empty() {}
                break;
            }
            read_exact(&mut reader, size, &mut bytes)?;
            if !read_line(&mut reader)?.is_empty() {
                return Err(Error::Refused("malformed chunk end".into()));
            }
        }
    } else if let Some(length) = length {
        read_exact(&mut reader, length, &mut bytes)?;
    } else {
        reader.read_to_end(&mut bytes).map_err(io_error)?;
    }
    Ok(bytes)
}

/// One CRLF-terminated line without its terminator.
fn read_line(reader: &mut BufReader<Exchange<'_>>) -> Result<String, Error> {
    let mut line = Vec::new();
    reader
        .by_ref()
        .take(LINE_LIMIT)
        .read_until(b'\n', &mut line)
        .map_err(io_error)?;
    if line.last() != Some(&b'\n') {
        return Err(Error::Unavailable("connection closed mid-reply".into()));
    }
    line.pop();
    if line.last() == Some(&b'\r') {
        line.pop();
    }
    String::from_utf8(line).map_err(|error| {
        Error::Refused(format!("reply header is not UTF-8: {}", error.utf8_error()))
    })
}

fn read_exact(
    reader: &mut BufReader<Exchange<'_>>,
    length: u64,
    bytes: &mut Vec<u8>,
) -> Result<(), Error> {
    let read = reader
        .by_ref()
        .take(length)
        .read_to_end(bytes)
        .map_err(io_error)?;
    if (read as u64) < length {
        return Err(Error::Unavailable("connection closed mid-reply".into()));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
