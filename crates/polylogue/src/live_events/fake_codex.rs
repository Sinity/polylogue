//! A Codex app-server for tests: a WebSocket JSON-RPC server on a Unix
//! socket in this process, speaking the transport of Codex's
//! `app-server --listen unix://`. Each connection is served on its own
//! thread; a handler answers each request.
use serde_json::{Value, json};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// What the server says to a request: its result or JSON-RPC error, then
/// any notifications that follow it.
pub(crate) struct Reply {
    pub answer: Result<Value, Value>,
    pub then: Vec<Value>,
    /// The server closes the connection after these.
    pub close: bool,
}

impl From<Value> for Reply {
    fn from(result: Value) -> Self {
        Self {
            answer: Ok(result),
            then: Vec::new(),
            close: false,
        }
    }
}

type Handler = dyn Fn(&Value) -> Reply + Send + Sync;

pub(crate) struct FakeCodex {
    pub(crate) socket: PathBuf,
    stopping: Arc<AtomicBool>,
    streams: Arc<Mutex<Vec<UnixStream>>>,
}

impl FakeCodex {
    /// Listens at `socket`. `handler` gives each request's result;
    /// `notifications` are sent on each connection once its client says
    /// `initialized`.
    pub(crate) fn start<R>(
        socket: &Path,
        notifications: Vec<Value>,
        handler: impl Fn(&Value) -> R + Send + Sync + 'static,
    ) -> Self
    where
        R: Into<Reply>,
    {
        let listener = UnixListener::bind(socket).expect("bind the fixture socket");
        let stopping = Arc::new(AtomicBool::new(false));
        let streams = Arc::new(Mutex::new(Vec::new()));
        let handler: Arc<Handler> = Arc::new(move |request: &Value| handler(request).into());
        {
            let (stopping, streams) = (Arc::clone(&stopping), Arc::clone(&streams));
            std::thread::spawn(move || {
                for stream in listener.incoming() {
                    if stopping.load(Ordering::Acquire) {
                        return;
                    }
                    let Ok(stream) = stream else { continue };
                    if let Ok(clone) = stream.try_clone() {
                        polylogue_model::unpoisoned(streams.lock()).push(clone);
                    }
                    let (handler, notifications) = (Arc::clone(&handler), notifications.clone());
                    std::thread::spawn(move || serve(stream, &*handler, &notifications));
                }
            });
        }
        Self {
            socket: socket.to_owned(),
            stopping,
            streams,
        }
    }

    /// Closes every connection, as an app-server that went away does.
    pub(crate) fn close_connections(&self) {
        for stream in polylogue_model::unpoisoned(self.streams.lock()).drain(..) {
            // The fixture keeps clones of streams that the client may already have closed.
            stream.shutdown(std::net::Shutdown::Both).ok();
        }
    }
}

impl Drop for FakeCodex {
    fn drop(&mut self) {
        self.stopping.store(true, Ordering::Release);
        self.close_connections();
        // Wakes the accept loop so it sees the stop.
        // A failed connect is harmless when the listener is already gone.
        UnixStream::connect(&self.socket).ok();
    }
}

fn serve(stream: UnixStream, handler: &Handler, notifications: &[Value]) {
    let Ok(mut websocket) = tungstenite::accept(stream) else {
        return;
    };
    loop {
        let Ok(message) = websocket.read() else {
            return;
        };
        let tungstenite::Message::Text(text) = message else {
            continue;
        };
        let Ok(request) = serde_json::from_str::<Value>(text.as_str()) else {
            continue;
        };
        if request["method"] == "initialized" {
            for notification in notifications {
                if websocket
                    .send(tungstenite::Message::text(notification.to_string()))
                    .is_err()
                {
                    return;
                }
            }
            continue;
        }
        // Notifications, and answers to requests the server sent, need no
        // answer.
        let Some(id) = request.get("id").cloned() else {
            continue;
        };
        if request.get("method").is_none() {
            continue;
        }
        let reply = handler(&request);
        let answer = match reply.answer {
            Ok(result) => json!({"jsonrpc": "2.0", "id": id, "result": result}),
            Err(error) => json!({"jsonrpc": "2.0", "id": id, "error": error}),
        };
        for message in std::iter::once(answer).chain(reply.then) {
            if websocket
                .send(tungstenite::Message::text(message.to_string()))
                .is_err()
            {
                return;
            }
        }
        if reply.close {
            websocket
                .get_mut()
                .shutdown(std::net::Shutdown::Both)
                .unwrap();
            return;
        }
    }
}

/// A socket that answers each line with a JSON line, as a JSON-lines
/// app-server would: the transport this Polylogue does not speak.
pub(crate) fn json_lines_server(socket: &Path) {
    use std::io::{BufRead as _, Write as _};
    let listener = UnixListener::bind(socket).expect("bind the fixture socket");
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let Ok(reader) = stream.try_clone() else {
                continue;
            };
            for line in std::io::BufReader::new(reader).lines() {
                let Ok(_) = line else { break };
                if stream.write_all(b"{\"id\":1,\"result\":{}}\n").is_err() {
                    break;
                }
            }
        }
    });
}

/// An app-server that answers `initialize`, then stops reading once the
/// client says `initialized`, until [`StallingServer::resume`]; from then on
/// it reads to the end of the connection. `received` gives the method of
/// every whole message it read, and ends with the connection.
pub(crate) struct StallingServer {
    resume: std::sync::mpsc::Sender<()>,
    pub(crate) received: std::sync::mpsc::Receiver<String>,
}

impl StallingServer {
    pub(crate) fn start(socket: &Path) -> Self {
        let listener = UnixListener::bind(socket).expect("bind the fixture socket");
        let (resume, resumed) = std::sync::mpsc::channel();
        let (seen, received) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let Ok((stream, _)) = listener.accept() else {
                return;
            };
            let Ok(mut websocket) = tungstenite::accept(stream) else {
                return;
            };
            while let Ok(message) = websocket.read() {
                let tungstenite::Message::Text(text) = message else {
                    continue;
                };
                let Ok(request) = serde_json::from_str::<Value>(text.as_str()) else {
                    continue;
                };
                let method = request["method"].as_str().unwrap_or_default().to_owned();
                if method == "initialize" {
                    let answer = json!({"jsonrpc": "2.0", "id": request["id"], "result": {}});
                    if websocket
                        .send(tungstenite::Message::text(answer.to_string()))
                        .is_err()
                    {
                        return;
                    }
                    continue;
                }
                if seen.send(method.clone()).is_err() {
                    return;
                }
                if method == "initialized" && resumed.recv().is_err() {
                    return;
                }
            }
        });
        Self { resume, received }
    }

    pub(crate) fn resume(&self) {
        self.resume
            .send(())
            .expect("server still waiting to resume");
    }
}

/// What one connection to a [`ScriptedServer`] does, in the order the
/// client's connections arrive.
#[derive(Default)]
pub(crate) struct Script {
    /// Sent once the client says `initialized`.
    pub(crate) notifications: Vec<Value>,
    /// Raw bytes written on the stream after those notifications.
    pub(crate) raw: Vec<u8>,
    /// After answering this method the connection reads nothing more.
    pub(crate) stall_after: Option<&'static str>,
}

/// An app-server that serves each connection by its [`Script`] and reports
/// every message it reads as (connection number, message), then
/// (connection number, `null`) when that connection ends.
pub(crate) struct ScriptedServer {
    pub(crate) received: std::sync::mpsc::Receiver<(usize, Value)>,
}

impl ScriptedServer {
    pub(crate) fn start(
        socket: &Path,
        scripts: Vec<Script>,
        handler: impl Fn(&Value) -> Value + Send + Sync + 'static,
    ) -> Self {
        use std::io::Write as _;
        let listener = UnixListener::bind(socket).expect("bind the fixture socket");
        let (seen, received) = std::sync::mpsc::channel();
        let handler: Arc<dyn Fn(&Value) -> Value + Send + Sync> = Arc::new(handler);
        std::thread::spawn(move || {
            for (number, script) in scripts.into_iter().enumerate() {
                let Ok((stream, _)) = listener.accept() else {
                    return;
                };
                let (seen, handler) = (seen.clone(), Arc::clone(&handler));
                std::thread::spawn(move || {
                    let Ok(mut websocket) = tungstenite::accept(stream) else {
                        return;
                    };
                    'messages: while let Ok(message) = websocket.read() {
                        let tungstenite::Message::Text(text) = message else {
                            continue;
                        };
                        let Ok(message) = serde_json::from_str::<Value>(text.as_str()) else {
                            continue;
                        };
                        if seen.send((number, message.clone())).is_err() {
                            return;
                        }
                        let method = message["method"].as_str().unwrap_or_default();
                        if method == "initialized" {
                            for notification in &script.notifications {
                                if websocket
                                    .send(tungstenite::Message::text(notification.to_string()))
                                    .is_err()
                                {
                                    break 'messages;
                                }
                            }
                            if websocket.get_mut().write_all(&script.raw).is_err() {
                                break;
                            }
                            continue;
                        }
                        if method.is_empty() || message.get("id").is_none() {
                            continue;
                        }
                        let result = if method == "initialize" {
                            json!({})
                        } else {
                            handler(&message)
                        };
                        let answer =
                            json!({"jsonrpc": "2.0", "id": message["id"], "result": result});
                        if websocket
                            .send(tungstenite::Message::text(answer.to_string()))
                            .is_err()
                        {
                            break;
                        }
                        if script.stall_after == Some(method) {
                            // Holds the connection open and reads nothing.
                            loop {
                                std::thread::park();
                            }
                        }
                    }
                    // A completed test may drop its observer before the final close.
                    seen.send((number, Value::Null)).ok();
                });
            }
        });
        Self { received }
    }

    /// Every message connection `number` read, until it ended.
    pub(crate) fn read_by(&self, number: usize) -> Vec<Value> {
        let mut messages = Vec::new();
        while let Ok((from, message)) = self.received.recv() {
            if from != number {
                continue;
            }
            if message.is_null() {
                break;
            }
            messages.push(message);
        }
        messages
    }
}
