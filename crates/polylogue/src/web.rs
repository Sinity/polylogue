//! The daemon's HTTP port: the web reader and its JSON API, for the
//! browser only. It binds loopback unless configured otherwise, and serves
//! TLS when a certificate and key are configured (required off loopback).
//! Every route answers through the same `answer` as the Unix socket, in a
//! blocking task, so a page and a command cannot drift apart. Other programs use the socket; the extension
//! uses its native messaging host (`crate::browser`).

pub mod access;
mod api;
mod connection;
pub mod pages;
mod reader;
pub(crate) mod tls;

use crate::daemon::service::Daemon;
use crate::protocol::line::Rows;
use axum::Router;
use axum::extract::{Extension, Form, Path as UrlPath, Query, Request as HttpRequest, State};
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{Html, IntoResponse, Redirect, Response as HttpResponse};
use axum::routing::get;
use command_surface::Answer;
use command_surface::RunnableRequest;
use polylogue_model::LockExt as _;
use serde::Deserialize;
use serde_json::Value;
use std::sync::Arc;

/// What every handler shares.
pub struct Web {
    pub daemon: Arc<Daemon>,
    pub key: String,
    /// The access token every route but sign-in and the assets asks for.
    /// Only a listener off loopback has one: on loopback the listener
    /// admits only the operator's own processes, which is the same guard.
    pub token: Option<String>,
    pub port: u16,
}

/// The listener as `status` reports it, set while the web reader serves.
pub type Listening = Arc<std::sync::Mutex<Option<crate::protocol::status::WebListener>>>;

/// Owns the HTTP runtime. Stopping it stops accepting connections and lets
/// requests in progress send their replies until the daemon's one stop
/// deadline; then it aborts network input still in progress and joins
/// blocking application handlers before the application itself stops.
pub struct Server {
    /// What a browser opens, without the token.
    pub origin: access::Origin,
    listening: Listening,
    stop: tokio::sync::watch::Sender<Option<std::time::Instant>>,
    thread: Option<std::thread::JoinHandle<std::io::Result<()>>>,
    directory: std::path::PathBuf,
    token: Option<String>,
}

impl Server {
    /// Stops accepting connections without waiting for those in progress.
    pub fn request_stop(&self) {
        self.stop_by(std::time::Instant::now() + crate::daemon::service::STOP_WAIT);
    }

    fn stop_by(&self, deadline: std::time::Instant) {
        self.stop.send_if_modified(|current| {
            if current.is_some_and(|prior| prior <= deadline) {
                return false;
            }
            *current = Some(deadline);
            true
        });
    }

    pub fn shutdown(&mut self) -> std::io::Result<()> {
        self.request_stop();
        let mut result = self.thread.take().map_or(Ok(()), |thread| {
            thread
                .join()
                .unwrap_or_else(|_| Err(std::io::Error::other("HTTP worker panicked")))
        });
        // The record is what `status` shows; a stop does not wait for it. A
        // request that ignored cancellation while holding it is left to the
        // process's end, and the stop goes on.
        match self.listening.try_lock() {
            Ok(mut listening) => *listening = None,
            Err(std::sync::TryLockError::Poisoned(poisoned)) => *poisoned.into_inner() = None,
            Err(std::sync::TryLockError::WouldBlock) => {
                polylogue_store::log!(
                    warning,
                    "HTTP drain left the listener's record with a request that holds it"
                );
            }
        }
        // Another daemon may have written the files since; leave its own.
        let ours = std::fs::read_to_string(self.directory.join("origin"))
            .is_ok_and(|origin| origin == self.origin.to_string())
            && std::fs::read_to_string(self.directory.join("token")).ok() == self.token;
        if ours {
            // A local reader may not have a token. Attempt every removal, reporting the first failure.
            for file in ["token", "port", "origin"] {
                if let Err(error) = std::fs::remove_file(self.directory.join(file))
                    && error.kind() != std::io::ErrorKind::NotFound
                {
                    result = result.and(Err(error));
                }
            }
            if let Err(error) = std::fs::remove_dir(&self.directory)
                && !matches!(
                    error.kind(),
                    std::io::ErrorKind::NotFound | std::io::ErrorKind::DirectoryNotEmpty
                )
            {
                result = result.and(Err(error));
            }
        }
        result
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        if let Err(error) = self.shutdown() {
            polylogue_store::log!(error, "HTTP shutdown: {error}");
        }
    }
}

/// The longest wait between two attempts to bind an address that is taken.
const BIND_RETRY_LIMIT: std::time::Duration = std::time::Duration::from_secs(4);

/// The web reader: serving, or waiting for its address to come free.
/// Dropping it stops the wait or the server.
pub struct Reader {
    serving: Arc<std::sync::Mutex<Option<Server>>>,
    stop: Option<std::sync::mpsc::Sender<()>>,
    waiting: Option<std::thread::JoinHandle<()>>,
}

impl Reader {
    /// Stops waiting for the address and stops the server accepting
    /// connections, without waiting for requests in progress.
    pub fn request_stop(&mut self) {
        drop(self.stop.take());
        if let Some(server) = self.serving.locked().as_ref() {
            server.request_stop();
        }
    }

    pub fn shutdown(&mut self) -> std::io::Result<()> {
        drop(self.stop.take());
        if let Some(thread) = self.waiting.take()
            && thread.join().is_err()
        {
            return Err(std::io::Error::other("web reader bind thread panicked"));
        }
        let server = self.serving.locked().take();
        server.map_or(Ok(()), |mut server| server.shutdown())
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        if let Err(error) = self.shutdown() {
            polylogue_store::log!(error, "HTTP shutdown: {error}");
        }
    }
}

/// Starts the web reader on the configured address, and says so in the log.
/// While another program holds the address, or it is not yet on this host,
/// the reader waits for it, retrying with a backoff up to
/// [`BIND_RETRY_LIMIT`], and `status` says why. Returns `None` when the
/// reader is turned off or cannot start; the socket serves either way.
pub fn start(daemon: Arc<Daemon>) -> Option<Reader> {
    let Some(address) = daemon.config.http.listen else {
        polylogue_store::log!(info, "web reader off");
        return None;
    };
    let error = match start_on(Arc::clone(&daemon), address.port()) {
        Ok(server) => {
            polylogue_store::log!(info, "web reader on {}/", server.origin);
            return Some(Reader {
                serving: Arc::new(std::sync::Mutex::new(Some(server))),
                stop: None,
                waiting: None,
            });
        }
        Err(error) if address_unavailable(&error) => error,
        Err(error) => {
            polylogue_store::log!(warning, "web reader not started: {error}");
            return None;
        }
    };
    let reason = format!("waiting for {address} to come free ({error})");
    *daemon.web_waiting.locked() = Some(reason.clone());
    polylogue_store::log!(warning, "web reader {reason}");
    let serving = Arc::new(std::sync::Mutex::new(None));
    let (stop, stopped) = std::sync::mpsc::channel::<()>();
    let slot = Arc::clone(&serving);
    let waiting = polylogue_model::spawn_named("polylogue-http-bind", move || {
        let mut delay = std::time::Duration::from_millis(250);
        // A send or a dropped sender is the request to stop.
        while let Err(std::sync::mpsc::RecvTimeoutError::Timeout) = stopped.recv_timeout(delay) {
            match start_on(Arc::clone(&daemon), address.port()) {
                Ok(server) => {
                    *daemon.web_waiting.locked() = None;
                    polylogue_store::log!(info, "web reader on {}/", server.origin);
                    *slot.locked() = Some(server);
                    return;
                }
                Err(error) if address_unavailable(&error) => {
                    delay = (delay * 2).min(BIND_RETRY_LIMIT);
                }
                Err(error) => {
                    polylogue_store::log!(warning, "web reader not started: {error}");
                    *daemon.web_waiting.locked() = None;
                    return;
                }
            }
        }
    });
    match waiting {
        Ok(waiting) => Some(Reader {
            serving,
            stop: Some(stop),
            waiting: Some(waiting),
        }),
        Err(error) => {
            polylogue_store::log!(warning, "web reader not started: {error}");
            None
        }
    }
}

/// A bind that can succeed later: another program holds the address, or
/// the interface that carries it is not up yet.
fn address_unavailable(error: &std::io::Error) -> bool {
    matches!(
        error.kind(),
        std::io::ErrorKind::AddrInUse | std::io::ErrorKind::AddrNotAvailable
    )
}

fn start_on(daemon: Arc<Daemon>, port: u16) -> std::io::Result<Server> {
    use std::future::IntoFuture;
    access::verify_platform()?;
    let key = crate::runtime_dir::archive_path_hash(&daemon.archive.root);
    let bind = daemon
        .config
        .http
        .listen
        .ok_or_else(|| std::io::Error::other("the web reader is turned off"))?
        .ip();
    let listener = std::net::TcpListener::bind(std::net::SocketAddr::new(bind, port))?;
    listener.set_nonblocking(true)?;
    let port = listener.local_addr()?.port();
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?;
    let listener = {
        let _entered: tokio::runtime::EnterGuard<'_> = runtime.enter();
        tokio::net::TcpListener::from_std(listener)?
    };
    // Off loopback the configuration requires a token file
    // (`config::OFF_LOOPBACK`); on loopback the peer check guards instead.
    let token = if bind.is_loopback() {
        None
    } else {
        let token = daemon
            .config
            .http
            .token
            .as_ref()
            .ok_or_else(|| std::io::Error::other(crate::config::OFF_LOOPBACK))?;
        Some(token.expose().to_owned())
    };
    let directory = daemon.config.paths.runtime_dir(&daemon.archive.root);
    let uid = access::my_uid().ok_or_else(|| std::io::Error::other("cannot read this uid"))?;
    let stop_request = daemon.archive.stop().clone();
    let listening = Arc::clone(&daemon.web);
    let (certificates, names) = match &daemon.config.http.tls {
        Some(files) => {
            let (certificates, names) =
                tls::Certificates::load(files.clone(), Arc::clone(&listening))
                    .map_err(std::io::Error::other)?;
            (Some(certificates), Some(names))
        }
        None => (None, None),
    };
    let acceptor = certificates
        .as_ref()
        .map(|certificates| {
            certificates
                .server_config()
                .map(tokio_rustls::TlsAcceptor::from)
        })
        .transpose()
        .map_err(std::io::Error::other)?;
    let origin = access::Origin::of(bind, port, names.as_deref());
    let web = Arc::new(Web {
        daemon,
        key,
        token: token.clone(),
        port,
    });
    let (stop, stopped) = tokio::sync::watch::channel(None);
    let mut server = Server {
        origin: origin.clone(),
        listening: Arc::clone(&listening),
        stop,
        thread: None,
        directory,
        token,
    };
    access::write_access_files(&server.directory, server.token.as_deref(), &origin)?;
    *listening.locked() = Some(crate::protocol::status::WebListener {
        origin: origin.to_string(),
        tls: origin.tls,
        certificate_problem: None,
    });
    let requests = web.daemon.requests.clone();
    server.thread = Some(polylogue_model::spawn_named("polylogue-http", move || {
        let deadline = stopped.clone();
        let stop_deadline = || {
            let local = deadline.borrow().unwrap_or_else(std::time::Instant::now);
            requests.stop_deadline().map_or(local, |at| at.min(local))
        };
        let stop_signal = {
            let mut stopped = stopped.clone();
            async move {
                if stopped.wait_for(Option::is_some).await.is_err() {
                    polylogue_store::log!(warning, "HTTP server owner dropped before shutdown");
                }
            }
        };
        let result = runtime.block_on(async move {
            let serve = axum::serve(
                OwnerListener::start(
                    listener,
                    std::net::SocketAddr::new(bind, port),
                    uid,
                    stop_request,
                    acceptor,
                    certificates,
                ),
                router(web).into_make_service_with_connect_info::<connection::Peer>(),
            )
            .with_graceful_shutdown(stop_signal)
            .into_future();
            let mut stopped = stopped;
            // After the stop, connections in progress send their replies
            // (a request the stop cancelled answers `shutting_down`) until
            // the deadline the socket drain and the wait for running
            // requests share.
            let past_deadline = async move {
                // A closed channel has no owner left to wait for a drain.
                if stopped.wait_for(Option::is_some).await.is_ok() {
                    tokio::time::sleep_until(tokio::time::Instant::from_std(stop_deadline())).await;
                }
            };
            tokio::select! {
                result = serve => result,
                () = past_deadline => Ok(()),
            }
        });
        // Network tasks still running at the deadline are aborted; blocking
        // handlers, cancelled by the daemon's stop, get what is left of it.
        runtime
            .shutdown_timeout(stop_deadline().saturating_duration_since(std::time::Instant::now()));
        result
    })?);
    Ok(server)
}

/// Accepts only connections whose peer socket belongs to the operator's
/// uid on a loopback bind; others are closed unanswered. A peer whose owner
/// cannot be read is refused too. The check runs before any TLS handshake,
/// and each handshake runs in its own task under [`tls::HANDSHAKE_LIMIT`],
/// so a slow client never holds up the next.
struct OwnerListener {
    incoming: tokio::sync::mpsc::Receiver<(connection::Connection, std::net::SocketAddr)>,
    local: std::net::SocketAddr,
}

/// What the accept loop needs.
struct Accepting {
    inner: tokio::net::TcpListener,
    /// The address bound; the same-user check applies on loopback only.
    bind: std::net::IpAddr,
    uid: u32,
    /// The archive's stop request; each connection's requests derive from it.
    stop: polylogue_store::cancellation::Cancellation,
    acceptor: Option<tokio_rustls::TlsAcceptor>,
    ready: tokio::sync::mpsc::Sender<(connection::Connection, std::net::SocketAddr)>,
}

impl OwnerListener {
    /// Starts the accept loop, and under TLS the periodic check of the
    /// certificate files, on the current runtime.
    fn start(
        inner: tokio::net::TcpListener,
        local: std::net::SocketAddr,
        uid: u32,
        stop: polylogue_store::cancellation::Cancellation,
        acceptor: Option<tokio_rustls::TlsAcceptor>,
        certificates: Option<Arc<tls::Certificates>>,
    ) -> Self {
        let (ready, incoming) = tokio::sync::mpsc::channel(64);
        tokio::spawn(
            Accepting {
                inner,
                bind: local.ip(),
                uid,
                stop,
                acceptor,
                ready,
            }
            .run(),
        );
        if let Some(certificates) = certificates {
            tokio::spawn(async move {
                loop {
                    tokio::time::sleep(tls::CHECK_EVERY).await;
                    certificates.current();
                }
            });
        }
        Self { incoming, local }
    }
}

impl Accepting {
    async fn run(self) {
        loop {
            let (stream, peer) = match self.inner.accept().await {
                Ok(pair) => pair,
                Err(error) => {
                    polylogue_store::log!(warning, "web reader accept failed: {error}");
                    tokio::time::sleep(std::time::Duration::from_secs(1)).await;
                    continue;
                }
            };
            let Ok(server) = stream.local_addr() else {
                continue;
            };
            if !access::admits(self.bind, || access::socket_owner(peer, server), self.uid) {
                continue;
            }
            let stop = self.stop.child();
            match &self.acceptor {
                None => {
                    if let Ok(connection) =
                        connection::Connection::new(connection::Stream::Plain(stream), stop)
                        && self.ready.send((connection, peer)).await.is_err()
                    {
                        return;
                    }
                }
                Some(acceptor) => {
                    let acceptor = acceptor.clone();
                    let ready = self.ready.clone();
                    tokio::spawn(async move {
                        let Ok(Ok(stream)) =
                            tokio::time::timeout(tls::HANDSHAKE_LIMIT, acceptor.accept(stream))
                                .await
                        else {
                            return;
                        };
                        if let Ok(connection) = connection::Connection::new(
                            connection::Stream::Tls(Box::new(stream)),
                            stop,
                        ) {
                            // Closing the accept loop cancels handshakes still in flight.
                            ready.send((connection, peer)).await.ok();
                        }
                    });
                }
            }
        }
    }
}

impl axum::serve::Listener for OwnerListener {
    type Io = connection::Connection;
    type Addr = std::net::SocketAddr;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        match self.incoming.recv().await {
            Some(accepted) => accepted,
            // The accept loop ended with the runtime.
            None => std::future::pending().await,
        }
    }

    fn local_addr(&self) -> std::io::Result<Self::Addr> {
        Ok(self.local)
    }
}

pub fn router(web: Arc<Web>) -> Router {
    Router::new()
        .route("/", get(home))
        .fallback(unknown_page)
        .route("/search", get(search))
        .route("/cost", get(cost))
        .route("/day/{date}", get(day))
        .route("/rows", get(reader::rows))
        .route("/s/{id}", get(reader::session))
        .route("/d/{id}", get(reader::document))
        .route("/m/{id}", get(reader::message))
        .route("/a/{reference}", get(reader::annotation))
        .route("/auth", get(auth_page).post(auth_exchange))
        .route("/assets/auth.js", get(auth_js))
        .route("/assets/{*path}", get(asset))
        .nest("/api/v1", api::routes())
        .layer(middleware::from_fn_with_state(Arc::clone(&web), guard))
        .with_state(web)
}

/// The sign-in page and the static assets are open; everything else needs
/// the token where the listener has one.
fn open_route(path: &str) -> bool {
    path == "/auth" || path.starts_with("/assets/")
}

/// The credential of an `Authorization: Bearer` header. The scheme name is
/// case-insensitive and one or more spaces may follow it (RFC 9110).
fn bearer_token(headers: &HeaderMap) -> Option<&str> {
    let value = headers.get(header::AUTHORIZATION)?.to_str().ok()?;
    let (scheme, credential) = value.split_once(' ')?;
    scheme
        .eq_ignore_ascii_case("Bearer")
        .then(|| credential.trim_start_matches(' '))
}

/// Whether a GET is someone opening a page. A browser says what a request
/// is for in `Sec-Fetch-Dest`; one that sends none says what it accepts,
/// and a page is asked for as HTML. A client that says neither is taken
/// at its word.
fn opens_a_page(headers: &HeaderMap) -> bool {
    let text = |name: &str| headers.get(name).and_then(|value| value.to_str().ok());
    match (text("sec-fetch-dest"), text("accept")) {
        (Some(destination), _) => destination == "document",
        (None, Some(accept)) => accept.contains("text/html"),
        (None, None) => true,
    }
}

fn has_token(web: &Web, headers: &HeaderMap) -> bool {
    let Some(token) = &web.token else {
        return true;
    };
    let bearer = bearer_token(headers);
    let cookie = access::cookie_token(
        headers.get(header::COOKIE).and_then(|v| v.to_str().ok()),
        &access::cookie_name(&web.key),
    );
    bearer
        .or(cookie)
        .is_some_and(|t| access::same_secret(t, token))
}

/// Host check, credentials, POST origin check, and the headers every
/// response carries. No CORS headers are ever sent.
async fn guarded(web: Arc<Web>, req: HttpRequest, next: Next) -> HttpResponse {
    let headers = req.headers();
    let path = req.uri().path().to_owned();
    let api = path.starts_with("/api/");
    let host = headers.get(header::HOST).and_then(|v| v.to_str().ok());
    // The reader serves only on a configured address.
    let bind = web.daemon.config.http.listen.map_or(
        std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST),
        |listen| listen.ip(),
    );
    let listen = std::net::SocketAddr::new(bind, web.port);
    let tls = web.daemon.config.http.tls.is_some();
    if !access::host_allowed(host, listen, tls) {
        return http_refusal(
            &web,
            StatusCode::MISDIRECTED_REQUEST,
            api,
            polylogue_model::Code::BadRequest,
            "unknown host",
        );
    }
    let origin = headers.get(header::ORIGIN).and_then(|v| v.to_str().ok());
    if !open_route(&path) && !has_token(&web, headers) {
        return if req.method() == Method::GET && !api {
            let mut response = Redirect::to("/auth").into_response();
            // Only the page the person asked for is where sign-in returns
            // to: a request the browser makes beside it (the favicon, an
            // image) must not replace it.
            if opens_a_page(headers) {
                let next = web_shell::encode_url_component(
                    req.uri().path_and_query().map_or("/", |uri| uri.as_str()),
                );
                let cookie = format!(
                    "{}_page={next}; Path=/auth; HttpOnly; SameSite=Strict{}",
                    access::cookie_name(&web.key),
                    secure(&web)
                );
                if let Ok(cookie) = HeaderValue::from_str(&cookie) {
                    response.headers_mut().insert(header::SET_COOKIE, cookie);
                }
            }
            response
        } else {
            http_refusal(
                &web,
                StatusCode::UNAUTHORIZED,
                api,
                polylogue_model::Code::Refused,
                "the access token is missing or stale",
            )
        };
    }
    // A write from a page must come from the reader's own origin.
    if req.method() == Method::POST {
        // Off loopback the reader's origin is the name the request reached;
        // under TLS its scheme is https.
        let scheme = if tls { "https://" } else { "http://" };
        let ok = origin
            .and_then(|o| o.strip_prefix(scheme))
            .is_some_and(|o| {
                access::host_allowed(Some(o), listen, tls)
                    && (listen.ip().is_loopback() || access::same_authority(o, host, tls))
            });
        // A browser always sends the origin of a POST; a client that is
        // not a browser sends none and is admitted by the peer check on
        // loopback, or by its bearer header.
        let bearer_only =
            origin.is_none() && (web.token.is_none() || bearer_token(headers).is_some());
        if !ok && !bearer_only {
            return http_refusal(
                &web,
                StatusCode::FORBIDDEN,
                api,
                polylogue_model::Code::Refused,
                "writes come from the reader's own pages",
            );
        }
    }
    next.run(req).await
}

/// A request refused before it reaches an operation: on the JSON API the
/// shared error envelope with its typed code, on a page plain text, under
/// the HTTP status that names the cause.
fn http_refusal(
    web: &Web,
    status: StatusCode,
    api: bool,
    code: polylogue_model::Code,
    message: &str,
) -> HttpResponse {
    if !api {
        return (status, message.to_owned()).into_response();
    }
    let (_, bytes) = prepare_json_answer(web, crate::daemon::service::error(code, message));
    (status, [(header::CONTENT_TYPE, "application/json")], bytes).into_response()
}

/// What bounds one HTTP request's life: its connection's cancellation,
/// itself a child of the daemon's stop, and the `x-polylogue-deadline-ms`
/// bound when the caller sent one.
#[derive(Clone)]
pub(crate) struct Lifetime {
    stop: polylogue_store::cancellation::Cancellation,
    outer_deadline: Option<std::time::Instant>,
    /// The connection's ends (the peer's, then this listener's).
    ends: Option<(std::net::SocketAddr, std::net::SocketAddr)>,
}

impl Lifetime {
    /// Who sends a request on this connection, as `author_of` decides it
    /// from the process at the connection's other end and the open tool
    /// call of its harness. TCP carries no peer credential, so for a request
    /// that writes the process holding the peer's socket is found
    /// ([`access::peer_process`]) and its evidence gathered as the Unix
    /// socket gathers its peer's. A peer that cannot be found or read, and a
    /// request that only reads (nothing records its author), carry no
    /// evidence and are unattributed; nothing the request itself says
    /// counts (docs/annotations.md#how-each-channel-decides).
    pub(crate) fn authorship(
        &self,
        callers: &crate::hook::open_calls::OpenCalls,
        writes: bool,
    ) -> command_surface::Authorship {
        let evidence = self
            .ends
            .filter(|_| writes)
            .and_then(|(peer, server)| access::peer_process(peer, server))
            .and_then(|pid| crate::daemon::server::process_evidence(pid).ok())
            .unwrap_or_default();
        callers
            .author(&evidence, command_surface::Via::Web)
            .authorship
    }

    /// The caller of one request carried by this connection, written by
    /// `authorship`. `claimed` holds the calling session a request body
    /// names, which binds `self` and nothing else.
    pub(crate) fn caller(
        &self,
        claimed: &command_surface::CallerEvidence,
        authorship: command_surface::Authorship,
    ) -> crate::operation::Caller {
        let mut caller =
            crate::operation::Caller::local(command_surface::Via::Web, self.stop.child());
        caller.authorship = authorship.into();
        caller.calling_session = claimed.session.as_ref().map(ToString::to_string);
        caller.outer_deadline = self.outer_deadline;
        caller
    }
}

async fn guard(State(web): State<Arc<Web>>, mut req: HttpRequest, next: Next) -> HttpResponse {
    let peer = req
        .extensions()
        .get::<axum::extract::ConnectInfo<connection::Peer>>()
        .map(|peer| peer.0.clone());
    let ends = peer.as_ref().and_then(|peer| peer.1);
    let stop = peer.map_or_else(|| web.daemon.archive.stop().child(), |peer| peer.0.child());
    let deadline_ms = match req.headers().get("x-polylogue-deadline-ms") {
        Some(value) => match value
            .to_str()
            .ok()
            .and_then(|value| value.parse::<i64>().ok())
        {
            Some(value) => Some(value),
            None => {
                return web_shell::assets::secure(json_answer(
                    &web,
                    crate::daemon::service::error(
                        polylogue_model::Code::BadRequest,
                        "x-polylogue-deadline-ms must be Unix milliseconds",
                    ),
                ));
            }
        },
        None => None,
    };
    // The outer wall-clock header becomes one instant for the whole request.
    let outer_deadline = deadline_ms.and_then(|deadline| {
        std::time::Instant::now().checked_add(crate::daemon::execution::remaining(deadline))
    });
    req.extensions_mut().insert(Lifetime {
        stop,
        outer_deadline,
        ends,
    });
    let is_asset = req.uri().path().starts_with("/assets/");
    let mut response = guarded(web, req, next).await;
    if !is_asset {
        response
            .headers_mut()
            .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    }
    web_shell::assets::secure(response)
}

/// What one operation answered for a view, with the lines that repeat it.
struct Asked {
    pub answer: Answer<Value>,
    /// The command line a person runs for the request, as the operation
    /// table writes it; empty for a request refused before it had a form.
    pub command: String,
    /// The MCP call of the same request.
    pub tool_call: Option<String>,
}

/// The blocking task returns one answer directly. Only a built-in status
/// read or a line proven finite by its operation enters here. Dropping the
/// view cancels the same child request as a disconnected HTTP client.
async fn finite(
    web: &Arc<Web>,
    request: RunnableRequest,
    caller: crate::operation::Caller,
) -> Answer<Value> {
    let mut cancel = polylogue_store::cancellation::CancelOnDrop::new(caller.stop.clone());
    let daemon = Arc::clone(&web.daemon);
    let answer = tokio::task::spawn_blocking(move || {
        let (events, answer) = crate::daemon::handler::answer_collected(&daemon, &request, &caller);
        if events.is_empty() {
            answer
        } else {
            crate::daemon::Failure::internal("a finite view answered with a stream").answer()
        }
    })
    .await;
    cancel.disarm();
    answer.unwrap_or_else(|_| {
        crate::daemon::Failure::internal("the request ended without an answer").answer()
    })
}

fn read_caller(web: &Web, lifetime: &Lifetime) -> crate::operation::Caller {
    lifetime.caller(
        &Default::default(),
        lifetime.authorship(&web.daemon.callers, false),
    )
}

enum ViewRequest {
    Status,
    Listing(Rows),
}

async fn ask(web: &Arc<Web>, lifetime: &Lifetime, view: ViewRequest) -> Asked {
    let (row, arguments) = match view {
        ViewRequest::Status => (
            crate::daemon::handler::row_of::<crate::daemon::service::handlers::Status>()
                .expect("status has a row"),
            serde_json::to_value(crate::protocol::status::Arguments::default()),
        ),
        ViewRequest::Listing(rows) => {
            if crate::daemon::service::line::streams(&rows) || rows.wait.is_some() {
                return Asked {
                    answer: crate::daemon::Failure::bad_request("a view requires a finite listing")
                        .answer(),
                    command: String::new(),
                    tool_call: None,
                };
            }
            (line_row(), serde_json::to_value(rows))
        }
    };
    let request = RunnableRequest::new(
        row.name,
        arguments.expect("view arguments serialize"),
        polylogue_store::user_writes::new_request_id(),
    );
    let (answer, mut request) = match api::read_request(row, request) {
        Ok(request) => (
            finite(web, request.clone(), read_caller(web, lifetime)).await,
            request,
        ),
        Err(failure) => {
            return Asked {
                answer: Answer::error(failure),
                command: String::new(),
                tool_call: None,
            };
        }
    };
    let root = &web.daemon.archive.root;
    access::scrub_value(&mut request.arguments, root);
    Asked {
        answer: browser_response(answer, root),
        command: crate::protocol::person_line(&request),
        tool_call: polylogue_render::web::tool_call(crate::commands::declarations(), &request),
    }
}

impl Asked {
    fn listed(&self) -> pages::Listed<'_> {
        pages::Listed {
            answer: &self.answer,
            command: &self.command,
        }
    }
}

fn line_row() -> &'static crate::commands::Command {
    crate::daemon::handler::row_of::<crate::daemon::service::line::Line>()
        .expect("the line has a row")
}

fn listing(selection: impl Into<String>, page_size: Option<u64>, fields: &[&str]) -> ViewRequest {
    ViewRequest::Listing(Rows {
        selection: Some(selection.into()),
        page_size: page_size.and_then(std::num::NonZeroU64::new),
        fields: fields.iter().map(|name| (*name).to_owned()).collect(),
        ..Rows::default()
    })
}

/// Archive paths never reach a browser, in values, failures or notes: the
/// reply's `archive` field is dropped and the path is replaced everywhere.
fn hide_archive(answer: &mut Value, root: &std::path::Path) {
    if let Some(object) = answer.get_mut("value").and_then(Value::as_object_mut) {
        object.remove("archive");
    }
    access::scrub_value(answer, root);
}

/// An answer as a browser may see it ([`hide_archive`]).
fn browser_response<T: serde::Serialize + serde::de::DeserializeOwned>(
    answer: Answer<T>,
    root: &std::path::Path,
) -> Answer<T> {
    let mut value = serde_json::to_value(answer).expect("answer serializes");
    hide_archive(&mut value, root);
    serde_json::from_value(value).expect("scrubbed answer deserializes")
}

/// The status strip of every view: the words of `status --line`, as a
/// status bar on the command line shows them.
pub(crate) async fn status_strip(web: &Arc<Web>, lifetime: &Lifetime) -> maud::Markup {
    pages::status_strip(&status(web, lifetime).await.answer)
}

async fn status(web: &Arc<Web>, lifetime: &Lifetime) -> Asked {
    ask(web, lifetime, ViewRequest::Status).await
}

/// All answer details appear together before the view's content.
fn answer_page<T>(
    strip: &maud::Markup,
    answers: &[(&Answer<T>, &str)],
    render: impl FnOnce() -> pages::Page,
) -> HttpResponse {
    answer_page_keeping(strip, answers, "", "", render)
}

/// [`answer_page`] for a view the user asked with a query: a failure page
/// keeps that query in the search field and the view's own controls
/// (`recovery`), so the user can narrow the request and try again.
fn answer_page_keeping<T>(
    strip: &maud::Markup,
    answers: &[(&Answer<T>, &str)],
    query: &str,
    recovery: &str,
    render: impl FnOnce() -> pages::Page,
) -> HttpResponse {
    let failure = answers
        .iter()
        .find_map(|(answer, cli)| match &answer.outcome {
            command_surface::Outcome::Error(failure) => Some((failure, *cli)),
            _ => None,
        });
    let status = answers
        .iter()
        .find(|(answer, _)| answer.is_error())
        .map(|(answer, _)| {
            answer
                .http_status()
                .and_then(|code| StatusCode::from_u16(code).ok())
                .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR)
        })
        .unwrap_or(StatusCode::OK);
    let content = pages::answer_content(answers);
    let page = if let Some((_, cli)) = failure {
        pages::layout("Read failed", query, cli, &format!("{content}{recovery}"))
    } else {
        let mut page = render();
        page.body = maud::html! { (maud::PreEscaped(content)) (page.body) };
        page
    };
    (status, Html(page.render(strip))).into_response()
}

async fn unknown_page(
    State(web): State<Arc<Web>>,
    Extension(lifetime): Extension<Lifetime>,
    request: HttpRequest,
) -> HttpResponse {
    failed(
        &status_strip(&web, &lifetime).await,
        StatusCode::NOT_FOUND,
        "Page not found",
        &format!(
            "{} is not a page. Use Home, Search or Cost in the navigation.",
            request.uri().path()
        ),
    )
}

fn failed(strip: &maud::Markup, status: StatusCode, kind: &str, message: &str) -> HttpResponse {
    (status, Html(pages::error_page(kind, message).render(strip))).into_response()
}

/// Home asks the status and its three built-in queries together; a query
/// that fails says so in its own section.
async fn home(
    State(web): State<Arc<Web>>,
    Extension(lifetime): Extension<Lifetime>,
) -> HttpResponse {
    let page = Some(pages::RECENT_SESSIONS);
    let one = |query| ask(&web, &lifetime, listing(query, page, &[]));
    let (status, waiting, running, recent) = tokio::join!(
        status(&web, &lifetime),
        one(pages::WAITING),
        one(pages::RUNNING),
        one(pages::RECENT)
    );
    answer_page(
        &pages::status_strip(&status.answer),
        &[(&status.answer, &status.command)],
        || {
            pages::home(
                status.answer.value().unwrap(),
                &waiting.listed(),
                &running.listed(),
                &recent.listed(),
            )
        },
    )
}

/// The cost measure is not paged, so the form sends only the selection.
#[derive(Deserialize)]
struct CostQuery {
    #[serde(default)]
    q: String,
}

/// What the search page adds to a unit's own columns. A session's cost
/// reads every response of the session until sessions keep it, which on a
/// page of large sessions runs past the search deadline; a line that names
/// `+cost` still gets it.
const SEARCH_FIELDS: [&str; 1] = ["+messages"];

/// `/search?q=QUERY` is the line `QUERY` with no steps: the reader route's
/// request under the query field's name, with every option of that request
/// (`page_size`, `why`, `deadline`, `fresh`, …) under its own.
async fn search(
    State(web): State<Arc<Web>>,
    Extension(lifetime): Extension<Lifetime>,
    Query(pairs): Query<Vec<(String, String)>>,
) -> HttpResponse {
    let query = pairs
        .iter()
        .find(|(name, _)| name == "q")
        .map_or("", |(_, value)| value.as_str());
    if query.trim().is_empty() {
        return Redirect::to("/").into_response();
    }
    let mut values = pairs;
    for (name, _) in &mut values {
        if name == "q" {
            *name = "selection".into();
        }
    }
    // A search that names no columns asks for a row's message count beside
    // the unit's own columns; a unit without one leaves it out. It is
    // worked out for the page's rows only. Explicit cursors keep the
    // columns of the original listing.
    if !values
        .iter()
        .any(|(name, _)| name == "fields" || name == "cursor")
    {
        values.extend(SEARCH_FIELDS.map(|field| ("fields".to_owned(), field.to_owned())));
    }
    reader::render(&web, &lifetime, api::get_request(line_row(), &values)).await
}

/// Cost asks its three queries over one session scope together: usage,
/// known cost by day and the sessions by cost. A query that fails says so
/// in its own part.
async fn cost(
    State(web): State<Arc<Web>>,
    Extension(lifetime): Extension<Lifetime>,
    Query(p): Query<CostQuery>,
) -> HttpResponse {
    let scope = if p.q.trim().is_empty() {
        pages::DEFAULT_SCOPE
    } else {
        p.q.trim()
    };
    let [usage, daily, expensive] = pages::cost_queries(scope);
    let one = |view| ask(&web, &lifetime, view);
    let (strip, usage, daily, expensive) = tokio::join!(
        status_strip(&web, &lifetime),
        one(listing(usage, None, &[])),
        one(listing(daily, None, &[])),
        one(listing(
            expensive,
            Some(pages::MOST_EXPENSIVE),
            &pages::EXPENSIVE_FIELDS
        ))
    );
    let scope = access::scrub(scope, &web.daemon.archive.root);
    let scope = scope.as_str();
    answer_page_keeping(
        &strip,
        &[(&usage.answer, &usage.command)],
        "",
        &pages::cost_form(scope),
        || {
            pages::cost(scope, &usage.listed(), &daily.listed(), &expensive.listed())
                .with_tool_call(usage.tool_call.clone())
        },
    )
}

/// One logical day as queries: its sessions, their usage during the day,
/// its month by day and the same day in other years, asked together.
async fn day(
    State(web): State<Arc<Web>>,
    Extension(lifetime): Extension<Lifetime>,
    UrlPath(date): UrlPath<String>,
) -> HttpResponse {
    let Ok(date) = date.parse::<jiff::civil::Date>() else {
        return failed(
            &status_strip(&web, &lifetime).await,
            StatusCode::BAD_REQUEST,
            "bad_request",
            "a day is written YYYY-MM-DD",
        );
    };
    let [sessions, usage, month, years] = pages::day_queries(date);
    let one = |query| ask(&web, &lifetime, listing(query, None, &[]));
    let (strip, sessions, usage, month, years) = tokio::join!(
        status_strip(&web, &lifetime),
        one(sessions),
        one(usage),
        one(month),
        one(years)
    );
    let asked = [sessions, usage, month, years];
    let details = asked
        .iter()
        .map(|asked| (&asked.answer, asked.command.as_str()))
        .collect::<Vec<_>>();
    answer_page(&strip, &details, || {
        let replies = std::array::from_fn(|i| &asked[i].answer.value().unwrap()["reply"]);
        let commands = std::array::from_fn(|i| asked[i].command.as_str());
        let next = std::array::from_fn(|i| asked[i].answer.envelope.next.as_slice());
        pages::day(date, &replies, &next, &commands).with_tool_call(asked[0].tool_call.clone())
    })
}

/// Sign-in is answered before any credential: its frame says nothing of
/// the daemon. A listener without a token has nothing to sign in to.
async fn auth_page(State(web): State<Arc<Web>>) -> HttpResponse {
    if web.token.is_none() {
        return Redirect::to("/").into_response();
    }
    Html(pages::auth().render(&maud::html! {})).into_response()
}

#[derive(Deserialize)]
struct SignIn {
    #[serde(default)]
    token: String,
}

/// The cookie attribute that keeps a cookie set over TLS off plain HTTP.
fn secure(web: &Web) -> &'static str {
    if web.daemon.config.http.tls.is_some() {
        "; Secure"
    } else {
        ""
    }
}

/// Exchanges the token for the archive's cookie. The page posts the token
/// from its URL fragment; the cookie is `SameSite=Strict` and `HttpOnly`,
/// and `Secure` under TLS.
async fn auth_exchange(
    State(web): State<Arc<Web>>,
    headers: HeaderMap,
    form: Result<Form<SignIn>, axum::extract::rejection::FormRejection>,
) -> HttpResponse {
    if !access::content_type(&headers, "application/x-www-form-urlencoded") {
        return (
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "sign-in requires application/x-www-form-urlencoded",
        )
            .into_response();
    }
    let token = form.map(|Form(form)| form.token).unwrap_or_default();
    let Some(expected) = &web.token else {
        return (StatusCode::NOT_FOUND, "this reader needs no sign-in").into_response();
    };
    if !access::same_secret(&token, expected) {
        return (
            StatusCode::UNAUTHORIZED,
            "the access token is missing or stale",
        )
            .into_response();
    }
    let cookie = format!(
        "{}={}; Path=/; HttpOnly; SameSite=Strict{}",
        access::cookie_name(&web.key),
        expected,
        secure(&web)
    );
    let mut r = StatusCode::NO_CONTENT.into_response();
    if let Ok(v) = HeaderValue::from_str(&cookie) {
        r.headers_mut().insert(header::SET_COOKIE, v);
    }
    let page_cookie = format!("{}_page", access::cookie_name(&web.key));
    if let Some(page) = access::cookie_token(
        headers
            .get(header::COOKIE)
            .and_then(|value| value.to_str().ok()),
        &page_cookie,
    ) && let Ok(page) = HeaderValue::from_str(page)
    {
        r.headers_mut().insert("x-polylogue-return-to", page);
    }
    if let Ok(cookie) = HeaderValue::from_str(&format!(
        "{page_cookie}=; Path=/auth; HttpOnly; SameSite=Strict; Max-Age=0{}",
        secure(&web)
    )) {
        r.headers_mut().append(header::SET_COOKIE, cookie);
    }
    r
}

async fn asset(request: HttpRequest) -> HttpResponse {
    let (parts, _) = request.into_parts();
    let request = axum::http::Request::from_parts(parts, ());
    let theme = web_shell::theme::Theme {
        stylesheet: Some(include_str!("web/assets/theme.css").into()),
        fallback_reason: None,
    };
    web_shell::assets::serve_with_theme(&request, Some(&theme)).map(axum::body::Body::from)
}
async fn auth_js() -> HttpResponse {
    (
        [
            (header::CONTENT_TYPE, "text/javascript; charset=utf-8"),
            (header::CACHE_CONTROL, "no-store"),
        ],
        include_str!("web/assets/auth.js"),
    )
        .into_response()
}

/// Admission failures also cross the browser boundary, including any
/// request fields quoted in a diagnostic.
fn failed_with(web: &Web, strip: &maud::Markup, failure: command_surface::Failure) -> HttpResponse {
    let answer = browser_response(Answer::<Value>::error(failure), &web.daemon.archive.root);
    answer_page(strip, &[(&answer, "")], no_view)
}

/// The view of an answer that failed: its page is the failure alone.
fn no_view() -> pages::Page {
    unreachable!("a failed answer renders no view")
}

/// The data as the socket gives it, or a typed error with its HTTP status.
pub(crate) fn prepare_json_answer(
    web: &Web,
    response: impl Into<command_surface::Answer<serde_json::Value>>,
) -> (StatusCode, Vec<u8>) {
    let answer = response.into();
    let status = answer
        .http_status()
        .and_then(|status| StatusCode::from_u16(status).ok())
        .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    let mut value = serde_json::to_value(answer).expect("answer serializes");
    hide_archive(&mut value, &web.daemon.archive.root);
    (
        status,
        serde_json::to_vec(&value).expect("answer serializes"),
    )
}

pub fn json_answer(
    web: &Web,
    response: impl Into<command_surface::Answer<serde_json::Value>>,
) -> HttpResponse {
    let (status, bytes) = prepare_json_answer(web, response);
    (
        status,
        [(axum::http::header::CONTENT_TYPE, "application/json")],
        bytes,
    )
        .into_response()
}

#[cfg(test)]
mod tests;
