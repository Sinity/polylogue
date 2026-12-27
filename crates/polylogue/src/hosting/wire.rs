//! One typed, ordered exchange per daemon connection. A lost synchronous
//! reply ends the connection, so it cannot satisfy a later request.
use super::*;
use crate::live_acts::{Report, Reports};
use crate::protocol::acts::AnswerCancellation;
use std::io::{self, Read};
use std::sync::mpsc;

#[derive(Serialize, Deserialize)]
pub(super) struct Join {
    pub protocol: StdioProtocol,
    pub resume: Option<(String, String)>,
}

/// A provider ID can be reused, even with the same request body.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Question {
    pub incarnation: String,
    pub ordinal: u64,
    /// An already running host may not have supplied the native question.
    #[serde(default)]
    pub request: Option<Value>,
}

#[derive(Serialize, Deserialize)]
pub(super) enum Call {
    View,
    Queued(String),
    Send {
        delivery: String,
        text: String,
        first: bool,
        before: Option<polylogue_model::Timestamp>,
    },
    Answer {
        question: Question,
        approve: bool,
        text: Option<String>,
    },
    Interrupt {
        turn: Option<String>,
    },
    StopEmpty,
}

#[derive(Debug, Serialize, Deserialize)]
pub(super) struct View {
    pub question: Option<Question>,
    pub waiting: usize,
    pub busy: bool,
    pub turn: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct HostHello {
    pub(super) protocol: StdioProtocol,
    pub(super) session: String,
    pub(super) incarnation: String,
    pub(super) view: View,
    pub active: Option<String>,
    pub submitted: u64,
}

#[derive(Debug, Serialize, Deserialize)]
pub(super) enum Reply {
    View(View),
    Queued(bool),
    Sent(bool),
    Answered(Option<AnswerCancellation>),
    Done,
    FirstFailed(String),
}

#[derive(Debug, Serialize, Deserialize)]
pub(super) enum Event {
    Hello(HostHello),
    Reply(Result<Reply, SendFailure>),
    Sent(String, Result<(), SendFailure>),
    Failed(String, String),
    Ended(String),
}

pub(super) fn check_peer(socket: &UnixStream) -> io::Result<()> {
    let peer = crate::socket::credentials(socket)?;
    if peer.uid != rustix::process::geteuid().as_raw() {
        return Err(io::ErrorKind::PermissionDenied.into());
    }
    Ok(())
}

pub(super) fn frame(value: &impl Serialize) -> io::Result<Vec<u8>> {
    let mut bytes = vec![0; 4];
    serde_json::to_writer(&mut bytes, value)?;
    let size = u32::try_from(bytes.len() - 4).map_err(io::Error::other)?;
    bytes[..4].copy_from_slice(&size.to_be_bytes());
    Ok(bytes)
}

fn remaining(until: Instant) -> io::Result<Duration> {
    until
        .checked_duration_since(Instant::now())
        .filter(|d| !d.is_zero())
        .ok_or_else(|| io::ErrorKind::TimedOut.into())
}

/// Idle sessions have no lifetime limit. After the first byte the whole
/// frame shares one deadline. Never allocate a peer-declared size up front.
pub(super) fn receive<T: serde::de::DeserializeOwned>(
    mut socket: &UnixStream,
    until: Option<Instant>,
) -> io::Result<T> {
    let mut header = [0; 4];
    socket.set_read_timeout(until.map(remaining).transpose()?)?;
    socket.read_exact(&mut header[..1])?;
    let until = until.unwrap_or_else(|| Instant::now() + HOST_WAIT);
    let mut read = |mut dst: &mut [u8]| -> io::Result<()> {
        while !dst.is_empty() {
            socket.set_read_timeout(Some(remaining(until)?))?;
            match socket.read(dst) {
                Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
                Ok(n) => dst = &mut dst[n..],
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(error),
            }
        }
        Ok(())
    };
    read(&mut header[1..])?;
    let size = u32::from_be_bytes(header) as usize;
    let mut bytes = Vec::new();
    while bytes.len() < size {
        let at = bytes.len();
        bytes.resize(size.min(at + 65536), 0);
        read(&mut bytes[at..])?;
    }
    Ok(serde_json::from_slice(&bytes)?)
}

/// Only transport state lives here. The sole reader hands late receipts
/// straight to this daemon run's revocable report sender.
pub(crate) struct HostedStdio {
    socket: UnixStream,
    open: Arc<AtomicBool>,
    replies: Mutex<mpsc::Receiver<Result<Reply, SendFailure>>>,
    ended: Arc<Mutex<Option<String>>>,
}

impl HostedStdio {
    pub(super) fn connected(
        socket: UnixStream,
        join: Join,
        reports: Reports,
        until: Instant,
    ) -> io::Result<(Self, HostHello)> {
        check_peer(&socket)?;
        crate::socket::send_until(&socket, &frame(&join)?, until)?;
        let hello = match receive(&socket, Some(until))? {
            Event::Hello(hello)
                if hello.protocol == join.protocol
                    && join.resume.as_ref().is_none_or(|(session, incarnation)| {
                        session == &hello.session && incarnation == &hello.incarnation
                    }) =>
            {
                hello
            }
            Event::Ended(detail) => return Err(io::Error::other(detail)),
            _ => return Err(io::Error::other("host session or incarnation mismatch")),
        };
        let (sender, replies) = mpsc::sync_channel(1);
        let open = Arc::new(AtomicBool::new(true));
        let ended = Arc::new(Mutex::new(None));
        let client = Self {
            socket: socket.try_clone()?,
            open: Arc::clone(&open),
            ended: Arc::clone(&ended),
            replies: Mutex::new(replies),
        };
        polylogue_model::spawn_named("polylogue-hosted", move || {
            while let Ok(event) = receive(&socket, None) {
                match event {
                    Event::Reply(reply) => {
                        if sender.try_send(reply).is_err() {
                            break;
                        }
                    }
                    Event::Sent(delivery, sent) => {
                        reports.send(Report::Sent { delivery, sent });
                    }
                    Event::Failed(delivery, detail) => {
                        reports.send(Report::Failed { delivery, detail });
                    }
                    Event::Ended(reason) => {
                        *ended.locked() = Some(reason);
                        break;
                    }
                    Event::Hello(_) => break,
                }
            }
            open.store(false, Ordering::Release);
            // The reader may have exited because the host already closed the socket.
            socket.shutdown(std::net::Shutdown::Both).ok();
        })?;
        Ok((client, hello))
    }

    pub(super) fn exchange(
        &self,
        call: Call,
        check: Option<&BeforeSend<'_>>,
    ) -> Result<Reply, SendFailure> {
        let replies = self.replies.locked();
        let until = Instant::now()
            + if matches!(call, Call::Send { first: true, .. }) {
                HOST_WAIT * 2
            } else {
                HOST_WAIT
            };
        let bytes = frame(&call).map_err(|e| SendFailure::NotSent(e.to_string()))?;
        if !self.open() {
            return Err(SendFailure::NotSent(
                self.ended
                    .locked()
                    .clone()
                    .unwrap_or_else(|| "the hosted session's host is gone".into()),
            ));
        }
        if let Some(check) = check {
            check().map_err(|e| SendFailure::NotSent(e.to_string()))?;
        }
        if let Err(error) = crate::socket::send_until(&self.socket, &bytes, until) {
            // An early harness exit may already have queued its diagnostic.
            // Let the reader take it before shutting down this half too.
            // A disconnected socket or absent reply leaves the original send error authoritative.
            self.socket.shutdown(std::net::Shutdown::Write).ok();
            replies
                .recv_timeout(until.saturating_duration_since(Instant::now()))
                .ok();
            self.close();
            return Err(SendFailure::Unknown(
                self.ended
                    .locked()
                    .clone()
                    .unwrap_or_else(|| error.to_string()),
            ));
        }
        match replies.recv_timeout(until.saturating_duration_since(Instant::now())) {
            Ok(reply) => reply,
            Err(error) => {
                self.close();
                Err(SendFailure::Unknown(
                    self.ended
                        .locked()
                        .clone()
                        .unwrap_or_else(|| format!("host reply lost: {error}")),
                ))
            }
        }
    }

    pub(super) fn view(&self) -> Result<View, SendFailure> {
        match self.exchange(Call::View, None)? {
            Reply::View(view) => Ok(view),
            _ => Err(self.unexpected()),
        }
    }

    pub(crate) fn request(&self) -> Result<Option<Question>, SendFailure> {
        Ok(self.view()?.question)
    }

    pub(crate) fn turn(&self) -> Result<Option<String>, SendFailure> {
        Ok(self.view()?.turn)
    }

    pub(crate) fn queued(&self, delivery: &str) -> bool {
        matches!(
            self.exchange(Call::Queued(delivery.into()), None),
            Ok(Reply::Queued(true))
        )
    }

    pub(crate) fn send_before(
        &self,
        text: &str,
        delivery: &str,
        before: Option<(polylogue_model::Timestamp, &BeforeSend<'_>)>,
    ) -> Result<bool, SendFailure> {
        let call = Call::Send {
            delivery: delivery.into(),
            text: text.into(),
            before: before.map(|(deadline, _)| deadline),
            first: false,
        };
        match self.exchange(call, before.map(|(_, check)| check))? {
            Reply::Sent(sent) => Ok(sent),
            _ => Err(self.unexpected()),
        }
    }

    pub(crate) fn answer(
        &self,
        question: &Question,
        approve: bool,
        text: Option<&str>,
    ) -> Result<Option<AnswerCancellation>, SendFailure> {
        match self.exchange(
            Call::Answer {
                question: question.clone(),
                approve,
                text: text.map(str::to_owned),
            },
            None,
        )? {
            Reply::Answered(cancellation) => Ok(cancellation),
            _ => Err(self.unexpected()),
        }
    }

    pub(crate) fn interrupt(&self, turn: Option<String>) -> Result<(), SendFailure> {
        match self.exchange(Call::Interrupt { turn }, None)? {
            Reply::Done => Ok(()),
            _ => Err(self.unexpected()),
        }
    }

    pub(crate) fn stop(&self) {
        // The host can refuse this cleanup if a first prompt arrived concurrently.
        self.exchange(Call::StopEmpty, None).ok();
    }

    pub(crate) fn open(&self) -> bool {
        self.open.load(Ordering::Acquire)
    }

    pub(super) fn unexpected(&self) -> SendFailure {
        self.close();
        SendFailure::Unknown("unexpected reply from hosted session".into())
    }

    fn close(&self) {
        self.open.store(false, Ordering::Release);
        // The reader may have closed the same socket first.
        self.socket.shutdown(std::net::Shutdown::Both).ok();
    }
}

impl Drop for HostedStdio {
    fn drop(&mut self) {
        self.close();
    }
}
