//! Deterministic vectors and a local query embedding endpoint for synthetic archives.
use super::*;
use std::io::{Read, Write};

/// Reads one request from `peer`, answers it with `status` and `body`, and
/// returns the request's JSON body: the exact inputs submitted.
pub(crate) fn serve_request(
    peer: std::net::TcpStream,
    status: u16,
    body: &str,
) -> serde_json::Value {
    serve_answer(peer, |_| (status, body.to_owned()))
}

/// Reads one request from `peer`, answers it with the status and body
/// `answer` gives for its JSON body, and returns that body.
pub(crate) fn serve_answer(
    mut peer: std::net::TcpStream,
    answer: impl FnOnce(&serde_json::Value) -> (u16, String),
) -> serde_json::Value {
    peer.set_read_timeout(Some(std::time::Duration::from_secs(10)))
        .unwrap();
    let mut bytes = Vec::new();
    let mut chunk = [0; 1024];
    let body_start = loop {
        let n = peer.read(&mut chunk).unwrap();
        assert!(n > 0);
        bytes.extend_from_slice(&chunk[..n]);
        if let Some(end) = bytes.windows(4).position(|v| v == b"\r\n\r\n") {
            let headers = String::from_utf8_lossy(&bytes[..end]).to_ascii_lowercase();
            let size: usize = headers
                .lines()
                .find_map(|l| l.strip_prefix("content-length:"))
                .unwrap()
                .trim()
                .parse()
                .unwrap();
            if bytes.len() >= end + 4 + size {
                break end + 4;
            }
        }
    };
    let request: serde_json::Value = serde_json::from_slice(&bytes[body_start..]).unwrap();
    let (status, body) = answer(&request);
    let reply = format!(
        "HTTP/1.1 {status} Synthetic\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    peer.write_all(reply.as_bytes()).unwrap();
    request
}

/// A synthetic embedding provider: it answers every request until dropped
/// and keeps each request's JSON body, answered or refused. A text's vector
/// has four values:
/// whether it holds `river`, whether it holds `garden`, whether it starts
/// with `y`, and a small value that differs with its length. It reports
/// one token for every four bytes of an input, and one more.
pub(crate) struct SyntheticProvider {
    pub origin: String,
    requests: std::sync::Arc<std::sync::Mutex<Vec<serde_json::Value>>>,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    server: Option<std::thread::JoinHandle<()>>,
}

impl SyntheticProvider {
    pub(crate) fn start() -> Self {
        Self::answering(|_| 200)
    }

    /// A provider that answers a request with the status `status` gives for
    /// its inputs: 200 with their vectors, anything else with an empty body.
    pub(crate) fn answering(status: fn(&[&str]) -> u16) -> Self {
        Self::with_usage(status, Self::tokens)
    }

    pub(crate) fn with_usage(status: fn(&[&str]) -> u16, usage: fn(&str) -> u64) -> Self {
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        listener.set_nonblocking(true).unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        let requests = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (kept, stopped) = (requests.clone(), stop.clone());
        let server = std::thread::spawn(move || {
            while !stopped.load(std::sync::atomic::Ordering::Acquire) {
                match listener.accept() {
                    Ok((peer, _)) => {
                        peer.set_nonblocking(false).unwrap();
                        serve_answer(peer, |request| {
                            // Kept before the answer is written: a caller
                            // that has its answer finds its request here.
                            kept.lock().unwrap().push(request.clone());
                            let inputs = request["input"].as_array().unwrap();
                            let texts: Vec<&str> =
                                inputs.iter().map(|input| input.as_str().unwrap()).collect();
                            let status = status(&texts);
                            if status != 200 {
                                return (status, "{}".to_owned());
                            }
                            let data: Vec<_> = inputs
                                .iter()
                                .enumerate()
                                .map(|(index, input)| {
                                    serde_json::json!({
                                        "index": index,
                                        "embedding": Self::vector(input.as_str().unwrap()),
                                    })
                                })
                                .collect();
                            let tokens: u64 = inputs
                                .iter()
                                .map(|input| usage(input.as_str().unwrap()))
                                .sum();
                            (
                                200,
                                serde_json::json!({"data": data, "usage": {"total_tokens": tokens}})
                                    .to_string(),
                            )
                        });
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(std::time::Duration::from_millis(1))
                    }
                    Err(error) => panic!("the synthetic provider cannot accept: {error}"),
                }
            }
        });
        Self {
            origin,
            requests,
            stop,
            server: Some(server),
        }
    }

    pub(crate) fn vector(text: &str) -> [f64; 4] {
        [
            f64::from(u8::from(text.contains("river"))),
            f64::from(u8::from(text.contains("garden"))),
            f64::from(u8::from(text.starts_with('y'))),
            0.1 + (text.len() % 7) as f64 * 0.05,
        ]
    }

    pub(crate) fn tokens(text: &str) -> u64 {
        text.len() as u64 / 4 + 1
    }

    /// Every request received so far, in order.
    pub(crate) fn requests(&self) -> Vec<serde_json::Value> {
        self.requests.lock().unwrap().clone()
    }
}

impl Drop for SyntheticProvider {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Release);
        if let Some(server) = self.server.take() {
            let joined = server.join();
            if !std::thread::panicking() {
                joined.unwrap();
            }
        }
    }
}

impl TestDaemon {
    /// Serves one query vector; later reads reuse the daemon's warm vector.
    pub fn local_embeddings(&self) -> std::thread::JoinHandle<()> {
        let listener = self.embedding_endpoint();
        std::thread::spawn(move || {
            let (peer, _) = listener.accept().unwrap();
            serve_request(peer, 200, r#"{"data":[{"index":0,"embedding":[1.0,0.0]}]}"#);
        })
    }

    /// Points the daemon's local embedding provider at the returned
    /// listener and stores a vector for every text: high for
    /// `claude-code:s1`'s texts, low for the rest.
    pub(crate) fn embedding_endpoint(&self) -> std::net::TcpListener {
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        self.set(
            "embed.endpoint",
            &format!("http://{}", listener.local_addr().unwrap()),
        );
        self.set("embed.provider", "local");
        self.set("embed.calls", "on");
        self.set("embed.model", "synthetic");
        {
            let reader = self.daemon.reads.reader().unwrap();
            let rows = reader.query("SELECT hex(t.hash) AS h, EXISTS(SELECT 1 FROM block b JOIN session s ON s.pk=b.session_pk WHERE b.text_id=t.id AND s.id='claude-code:s1') AS high FROM text t",&[]).unwrap();
            let vectors = rows
                .iter()
                .map(|row| {
                    let h = row["h"].as_str().unwrap();
                    polylogue_store::vectors::Vector {
                        text_hash: (0..h.len())
                            .step_by(2)
                            .map(|i| u8::from_str_radix(&h[i..i + 2], 16).unwrap())
                            .collect(),
                        chunk: 0,
                        values: if row["high"] == 1 {
                            vec![1.0, 0.0]
                        } else {
                            vec![0.0, 1.0]
                        },
                    }
                })
                .collect::<Vec<_>>();
            reader
                .vectors_writer()
                .unwrap()
                .put(
                    "local/synthetic/2/document/unit",
                    &vectors,
                    &polylogue_model::WallClock::new(jiff::Timestamp::now),
                )
                .unwrap();
        }
        listener
    }
}

/// A ranked command stopped at its vector-store read until dropped.
pub(crate) struct VectorLoad(
    Option<std::thread::JoinHandle<command_surface::Answer<serde_json::Value>>>,
);

pub(crate) fn vector_query() -> super::Call {
    let mut call = super::Call::new(
        "rows",
        serde_json::json!({"selection": "messages where similar:parser"}),
    );
    call.request.deadline = command_surface::Deadline::None;
    call
}

impl VectorLoad {
    pub(crate) fn start(daemon: &TestDaemon) -> Self {
        Self::start_call(daemon, vector_query())
    }

    pub(crate) fn start_call(daemon: &TestDaemon, call: Call) -> Self {
        use polylogue_store::fault::{self, Action};
        drop(daemon.embedding_endpoint());
        let reader = daemon.daemon.reads.reader().unwrap();
        reader
            .vectors_writer()
            .unwrap()
            .put_query_vector(
                "local/synthetic/2/query/unit",
                "parser",
                &[1., 0.],
                &daemon.daemon.clock,
            )
            .unwrap();
        drop(reader);
        fault::clear();
        fault::arm("vectors.read", "local/synthetic/", Action::Hold, 0, 1);
        let daemon = std::sync::Arc::clone(&daemon.daemon);
        let thread = std::thread::spawn(move || call.answer(&daemon));
        let loading = Self(Some(thread));
        assert!(
            fault::wait_held_within(std::time::Duration::from_secs(10)),
            "request did not reach the vector store"
        );
        loading
    }
}

impl VectorLoad {
    pub(crate) fn finish(mut self) -> command_surface::Answer<serde_json::Value> {
        polylogue_store::fault::release();
        let answer = self.0.take().unwrap().join().unwrap();
        polylogue_store::fault::clear();
        answer
    }
}

impl Drop for VectorLoad {
    fn drop(&mut self) {
        if let Some(thread) = self.0.take() {
            polylogue_store::fault::release();
            let joined = thread.join();
            polylogue_store::fault::clear();
            if !std::thread::panicking() {
                joined.unwrap();
            }
        }
    }
}
