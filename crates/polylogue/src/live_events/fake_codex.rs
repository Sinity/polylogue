//! A Codex app-server for tests: a WebSocket JSON-RPC server on a Unix
//! socket in this process, speaking the transport of Codex's
//! `app-server --listen unix://`. Each connection is served on its own
//! thread; a handler answers each request.
use serde_json::{Value, json};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Answers a request with its result.
type Handler = dyn Fn(&Value) -> Value + Send + Sync;

pub(crate) struct FakeCodex {
    pub(crate) socket: PathBuf,
    stopping: Arc<AtomicBool>,
    streams: Arc<Mutex<Vec<UnixStream>>>,
}

impl FakeCodex {
    /// Listens at `socket`. `handler` gives each request's result;
    /// `notifications` are sent on each connection once its client says
    /// `initialized`.
    pub(crate) fn start(
        socket: &Path,
        notifications: Vec<Value>,
        handler: impl Fn(&Value) -> Value + Send + Sync + 'static,
    ) -> Self {
        let listener = UnixListener::bind(socket).expect("bind the fixture socket");
        let stopping = Arc::new(AtomicBool::new(false));
        let streams = Arc::new(Mutex::new(Vec::new()));
        let handler: Arc<Handler> = Arc::new(handler);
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
            let _ = stream.shutdown(std::net::Shutdown::Both);
        }
    }
}

impl Drop for FakeCodex {
    fn drop(&mut self) {
        self.stopping.store(true, Ordering::Release);
        self.close_connections();
        // Wakes the accept loop so it sees the stop.
        let _ = UnixStream::connect(&self.socket);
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
                let _ = websocket.send(tungstenite::Message::text(notification.to_string()));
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
        let answer = json!({"jsonrpc": "2.0", "id": id, "result": handler(&request)});
        if websocket
            .send(tungstenite::Message::text(answer.to_string()))
            .is_err()
        {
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
                    let _ = websocket.send(tungstenite::Message::text(answer.to_string()));
                    continue;
                }
                let _ = seen.send(method.clone());
                if method == "initialized" && resumed.recv().is_err() {
                    return;
                }
            }
        });
        Self { resume, received }
    }

    pub(crate) fn resume(&self) {
        let _ = self.resume.send(());
    }
}
