//! A real daemon over a temporary archive and home for in-process tests:
//! its loop reads only the temporary home, and its socket is served on a
//! thread of its own.

use crate::daemon::{
    server,
    service::{self, Daemon},
};
use polylogue_engine::Config;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

/// Loop and request workers of a test daemon unless a test asks for others.
const DEFAULT_WORKERS: usize = 2;

/// `request`, a shared request or one with its caller details, as a line
/// of this build's socket protocol, without its newline.
pub(crate) fn request_line(request: &impl serde::Serialize) -> String {
    let mut line = serde_json::to_value(request).unwrap();
    line["protocol"] = crate::protocol::wire::identity().into();
    line.to_string()
}

pub(crate) fn engine_config(home: PathBuf) -> Config {
    Config::new(
        polylogue_engine::Roots::new(home),
        "synthetic-machine".into(),
        "synthetic-host".into(),
        DEFAULT_WORKERS,
        polylogue_model::WallClock::new(jiff::Timestamp::now),
    )
    .expect("valid fixture configuration")
}

/// Settings for a loop that reads only `home`, with none of the tools'
/// default directories, and `workers` loop and request workers.
pub(crate) fn empty_home(home: impl Into<PathBuf>, workers: usize) -> Config {
    let mut config = engine_config(home.into());
    config.roots.tool_dirs.clear();
    config.workers = workers;
    config
}

pub(crate) fn start_runtime(
    root: &std::path::Path,
    engine: Config,
) -> std::io::Result<service::Runtime> {
    let deployment = crate::config::Config::for_test(&engine, root);
    start_with_deployment(deployment, engine)
}

/// Starts a fixture runtime and waits for its first status snapshot, which
/// the index serves during catch-up.
pub(crate) fn start_with_deployment(
    deployment: Arc<crate::config::Config>,
    engine: Config,
) -> std::io::Result<service::Runtime> {
    let runtime = service::start(
        deployment,
        engine,
        polylogue_engine::Lifetime::UntilStopped,
        Vec::new(),
        &Default::default(),
    )?;
    let until = std::time::Instant::now() + Duration::from_secs(60);
    let mut seen = runtime.daemon.status.changes();
    while !runtime.daemon.status_snapshot.is_read() {
        if std::time::Instant::now() >= until {
            return Err(std::io::Error::other(
                "the test daemon's first status snapshot was not read within a minute",
            ));
        }
        seen = runtime.daemon.status.wait_past(seen, until, None);
    }
    Ok(runtime)
}

/// Waits until the daemon's loop has finished a pass and is idle, asking the
/// writer after each finished pass for the summaries of every session marked
/// so far, as a caller waiting for all summaries does (docs/measures.md,
/// changes arriving together); without that the loop stays busy through the
/// quiet interval before background changes are summarized. A loop that never idles is ended by the test
/// runner's timeout.
pub(crate) fn wait_until_idle(daemon: &Daemon) {
    let status = &daemon.status;
    let mut summarized_after = 0;
    loop {
        let seen = status.changes();
        let state = status.get();
        if state.times_idle > 0 && !state.busy {
            return;
        }
        if state.times_idle > summarized_after {
            summarized_after = state.times_idle;
            daemon.writer().summarize().unwrap();
            continue;
        }
        status.wait_past(
            seen,
            std::time::Instant::now() + Duration::from_secs(60),
            None,
        );
    }
}

pub(crate) struct TestDaemon {
    pub(crate) home: PathBuf,
    /// The loop's settings the daemon was started with.
    pub(crate) config: Config,
    pub(crate) daemon: Arc<Daemon>,
    server: server::Server,
    runtime: service::Runtime,
    /// The temporary root holding the home and archive. Declared last, so it
    /// is removed only after both holders above have joined their workers.
    pub(crate) dir: tempfile::TempDir,
}

/// A daemon whose loop has parsed one Claude Code session, `claude-code:s1`,
/// holding `text`, with its first derivation pass finished and socket served.
pub(crate) fn start(text: &str) -> TestDaemon {
    start_with_workers(text, DEFAULT_WORKERS)
}

pub(crate) fn start_with_workers(text: &str, workers: usize) -> TestDaemon {
    start_with_clock_and_workers(
        text,
        workers,
        polylogue_model::WallClock::new(jiff::Timestamp::now),
        None,
        NO_SEED,
    )
}

/// Starts with `workers` loop and request workers over a home where `seed`
/// has also written sources holding `messages` more messages, so the
/// daemon's initial catch-up reads them as it reads an existing home.
pub(crate) fn start_with_sources_and_workers(
    text: &str,
    seed: &dyn Fn(&Path),
    messages: u64,
    workers: usize,
) -> TestDaemon {
    start_with_clock_and_workers(
        text,
        workers,
        polylogue_model::WallClock::new(jiff::Timestamp::now),
        None,
        (seed, Some(messages)),
    )
}

/// A daemon over the Morrow example's main set and the files `extra`
/// writes into the same home, once it has caught up.
pub(crate) fn start_over_morrow(extra: &dyn Fn(&Path)) -> TestDaemon {
    let seed = |home: &Path| {
        polylogue_testkit::Morrow::lay_out_in(polylogue_testkit::MorrowSet::Main, home);
        extra(home);
    };
    start_with_clock_and_workers(
        "small session",
        DEFAULT_WORKERS,
        polylogue_model::WallClock::new(jiff::Timestamp::now),
        None,
        (&seed, None),
    )
}

/// Writes sources into the home before the daemon starts, and how many
/// messages they hold; `None`: the start waits for the daemon to catch up.
type SourceSeed<'a> = (&'a dyn Fn(&Path), Option<u64>);
const NO_SEED: SourceSeed<'static> = (&|_| {}, Some(0));

pub(crate) fn start_with_clock(text: &str, clock: polylogue_model::WallClock) -> TestDaemon {
    start_with_clock_and_workers(text, DEFAULT_WORKERS, clock, None, NO_SEED)
}

pub(crate) fn start_with_clock_and_day(
    text: &str,
    clock: polylogue_model::WallClock,
    day: query_language::time::DaySetting,
) -> TestDaemon {
    start_with_clock_and_workers(text, DEFAULT_WORKERS, clock, Some(day), NO_SEED)
}

fn start_with_clock_and_workers(
    text: &str,
    workers: usize,
    clock: polylogue_model::WallClock,
    day: Option<query_language::time::DaySetting>,
    seed: SourceSeed<'_>,
) -> TestDaemon {
    start_deployed(text, workers, clock, day, seed, &|_| {})
}

/// A daemon whose Voyage key goes to a synthetic provider at `origin`
/// instead of Voyage, over a home where `seed` wrote more sources holding
/// `messages` messages. `background` also runs the embedding fill's thread;
/// without it a test takes the fill's turns itself.
pub(crate) fn start_with_synthetic_voyage(
    text: &str,
    seed: &dyn Fn(&Path),
    messages: u64,
    clock: polylogue_model::WallClock,
    origin: &str,
    background: bool,
) -> TestDaemon {
    start_deployed(
        text,
        DEFAULT_WORKERS,
        clock,
        None,
        (seed, Some(messages)),
        &|deployment| {
            deployment.embedding_credentials =
                crate::embeddings::Credentials::for_synthetic_voyage(origin);
            deployment.embeds_in_background = background;
        },
    )
}

pub(crate) fn start_with_outlets(outlets: signal_delivery::outlets::Outlets) -> TestDaemon {
    start_deployed(
        "synthetic",
        DEFAULT_WORKERS,
        polylogue_model::WallClock::new(jiff::Timestamp::now),
        None,
        NO_SEED,
        &|config| config.notices = outlets.clone(),
    )
}

fn start_deployed(
    text: &str,
    workers: usize,
    clock: polylogue_model::WallClock,
    day: Option<query_language::time::DaySetting>,
    seed: SourceSeed<'_>,
    deploy: &dyn Fn(&mut crate::config::Config),
) -> TestDaemon {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let project = home.join(".claude/projects/-p");
    std::fs::create_dir_all(&project).unwrap();
    std::fs::write(
        project.join("s1.jsonl"),
        polylogue_testkit::claude_user("u1", "s1", text),
    )
    .unwrap();
    (seed.0)(&home);
    let mut config = engine_config(home.clone());
    config.clock = clock;
    config.workers = workers;
    let root = dir.path().join("archive");
    let mut deployment = crate::config::Config::for_test(&config, &root);
    if let Some(day) = day {
        deployment = deployment.standalone_for_archive(root, day).unwrap();
    }
    deploy(Arc::make_mut(&mut deployment));
    let runtime = start_with_deployment(deployment, config.clone()).unwrap();
    let daemon = Arc::clone(&runtime.daemon);
    let server = server::Server::start(Arc::clone(&daemon)).unwrap();
    let daemon = TestDaemon {
        dir,
        home,
        config,
        daemon,
        server,
        runtime,
    };
    daemon.wait_for(|data| {
        data["store"]["search_pending"].as_u64() == Some(0)
            && match seed.1 {
                Some(messages) => data["store"]["messages"].as_u64() == Some(1 + messages),
                None => data["caught_up"] == true,
            }
    });
    daemon
}

impl TestDaemon {
    pub(crate) fn worker_events(&self) -> tokio::sync::watch::Receiver<Option<&'static str>> {
        self.runtime.worker_events()
    }

    pub(crate) fn pause_notices(&mut self) {
        self.runtime.pause_notices().unwrap();
    }

    /// Waits until a caught-up `status` satisfies `ok`, as `status --wait`
    /// does: it looks again after each change to what status reports
    /// (`after_changes`), so nothing is polled. After each pass the loop
    /// finishes it asks the writer for the summaries of every session marked
    /// so far, as a caller waiting for all summaries does
    /// (docs/measures.md, changes arriving together); otherwise background
    /// changes wait for a quiet interval before they are summarized and every
    /// test start would wait that long. Once `ok` holds it asks once more, so
    /// the rows of the pass that made it hold are derived too. A state that
    /// never comes is ended by
    /// the test runner's timeout.
    pub(crate) fn wait_for(&self, ok: impl Fn(&serde_json::Value) -> bool) {
        let mut summarized_after = None;
        loop {
            let seen = self.daemon.status.changes();
            let passes = self.daemon.status.get().times_idle;
            if passes > 0 && summarized_after != Some(passes) {
                summarized_after = Some(passes);
                self.daemon.writer().summarize().unwrap();
            }
            let mut request = Call::new("status", serde_json::json!({}));
            request.request.deadline = command_surface::Deadline::None;
            let status = crate::protocol::into_value(request.answer(&self.daemon))
                .unwrap_or_else(|failure| panic!("status failed: {failure:?}"));
            if status["caught_up"] == true && ok(&status) {
                // The pass that made `ok` hold may have committed rows after
                // the last summary request; summarize them before returning.
                self.daemon.writer().summarize().unwrap();
                return;
            }
            self.daemon.status.wait_past(
                seen,
                std::time::Instant::now() + Duration::from_secs(60),
                None,
            );
        }
    }

    /// Restarts the daemon over the same synthetic archive and home.
    pub(crate) fn restart(&mut self) {
        self.restart_after_stop(|| {});
    }

    /// Stops the daemon the way SIGTERM does: no new requests, the socket
    /// closed, then every worker joined.
    pub(crate) fn stop(&mut self) -> std::io::Result<()> {
        self.runtime.stop_accepting();
        self.server.shutdown()?;
        self.runtime.shutdown()
    }

    /// Stops the daemon, runs `reset` over its stopped archive, and starts it
    /// again, ready as a first start is: its first status snapshot read and
    /// its socket served. Catch-up is awaited separately ([`Self::wait_for`]),
    /// since `reset` may hold it at a fault point.
    pub(crate) fn restart_after_stop(&mut self, reset: impl FnOnce()) {
        self.stop().unwrap();
        reset();
        self.runtime =
            start_with_deployment(Arc::clone(&self.daemon.config), self.config.clone()).unwrap();
        self.daemon = Arc::clone(&self.runtime.daemon);
        self.server = server::Server::start(Arc::clone(&self.daemon)).unwrap();
    }

    pub(crate) fn stop_server(&mut self) -> std::io::Result<()> {
        self.server.shutdown()
    }

    pub(crate) fn wait_for_a_read(&self) {
        assert!(
            self.daemon
                .reads
                .wait_for_checkouts(1.., Duration::from_secs(10)),
            "request never took a reader"
        );
    }

    pub(crate) fn assert_reads_released(&self) {
        assert!(
            self.daemon
                .reads
                .wait_for_checkouts(..=0, Duration::from_secs(10)),
            "request retained a reader"
        );
    }

    /// Sets an archive setting through the daemon, as the operator (some
    /// keys are his alone).
    pub(crate) fn set(&self, key: &str, value: &str) {
        crate::test_answers::ok(
            Call::new("set", serde_json::json!({ "key": key, "value": value }))
                .by_operator()
                .answer(&self.daemon),
        );
    }
}

impl Drop for TestDaemon {
    fn drop(&mut self) {
        self.runtime.stop_accepting();
        if let Err(error) = self.server.shutdown() {
            eprintln!("test daemon socket: {error}");
        }
        if let Err(error) = self.runtime.shutdown() {
            eprintln!("test daemon runtime: {error}");
        }
    }
}

pub(crate) mod assets;
pub(crate) mod embeddings;

/// Answers one request on the calling thread as the daemon's own caller,
/// with the default read deadline and a new request ID.
pub(crate) fn call(
    daemon: &crate::daemon::service::Daemon,
    operation: &str,
    arguments: serde_json::Value,
) -> command_surface::Answer<serde_json::Value> {
    Call::new(operation, arguments).answer(daemon)
}

/// One request as a test sends it; the defaults are the daemon's own
/// caller, a new request ID and the default deadline.
#[derive(Clone)]
pub(crate) struct Call {
    pub request: command_surface::RunnableRequest,
    pub caller: crate::operation::Caller,
}

impl Call {
    pub(crate) fn new(operation: &str, arguments: serde_json::Value) -> Self {
        Self {
            request: command_surface::RunnableRequest::new(
                operation,
                arguments,
                polylogue_store::user_writes::new_request_id(),
            ),
            caller: Self::local_caller(),
        }
    }

    fn local_caller() -> crate::operation::Caller {
        crate::operation::Caller::local(command_surface::Via::Daemon, Default::default())
    }

    /// Serve the entire accepted envelope of a generated request.
    pub(crate) fn from_request(request: &command_surface::RunnableRequest) -> Self {
        Self {
            request: request.clone(),
            caller: Self::local_caller(),
        }
    }
    pub(crate) fn id(mut self, request_id: &str) -> Self {
        self.request.request_id = request_id.into();
        self
    }
    pub(crate) fn cursor(mut self, cursor: Option<&str>) -> Self {
        self.request.cursor = cursor.map(str::to_owned);
        self
    }
    pub(crate) fn caller(mut self, caller: crate::operation::Caller) -> Self {
        self.caller = caller;
        self
    }
    /// The channel the request comes by, keeping its author.
    pub(crate) fn channel(mut self, via: command_surface::Via) -> Self {
        let channel: polylogue_model::authorship::Authorship =
            command_surface::author_of(&Default::default(), via, None).into();
        self.caller.authorship.via = channel.via;
        self
    }
    pub(crate) fn authorship(
        mut self,
        authorship: polylogue_model::authorship::Authorship,
    ) -> Self {
        self.caller.authorship = authorship;
        self
    }
    /// Whether the caller may wake or start a session, as the transport
    /// would establish it from the calling process.
    pub(crate) fn wake(mut self, wake: polylogue_reading::operation::Wake) -> Self {
        self.caller.wake = wake;
        self
    }
    /// Sent by the operator: the author the daemon computes for a command
    /// line with a controlling terminal and no harness identity.
    pub(crate) fn by_operator(self) -> Self {
        self.authorship(operator())
    }
    /// The moment the request is accepted, in place of the daemon's clock.
    pub(crate) fn at(mut self, at: polylogue_model::Timestamp) -> Self {
        self.caller.accepted_at = Some(at);
        self
    }
    pub(crate) fn calling_session(mut self, session: &str) -> Self {
        self.caller.calling_session = Some(session.into());
        self
    }
    pub(crate) fn cwd(mut self, cwd: PathBuf) -> Self {
        self.caller.cwd = Some(cwd);
        self
    }
    /// The request's read limit, which the test can observe: its bound,
    /// cancellation and stages.
    pub(crate) fn within(mut self, limit: &polylogue_store::read::limit::ReadLimit) -> Self {
        self.caller.stop = limit.cancellation.clone();
        self.caller.outer_deadline = limit.deadline();
        self.caller.read_limit = Some(limit.clone());
        self
    }
    /// The answer, through the daemon's one `answer`.
    pub(crate) fn answer(
        self,
        daemon: &crate::daemon::service::Daemon,
    ) -> command_surface::Answer<serde_json::Value> {
        self.answer_with_events(daemon).1
    }
    /// The events and the answer.
    pub(crate) fn answer_with_events(
        self,
        daemon: &crate::daemon::service::Daemon,
    ) -> (Vec<u8>, command_surface::Answer<serde_json::Value>) {
        crate::daemon::handler::answer_collected(daemon, &self.request, &self.caller)
    }
}

/// A read through the declared line, retaining its typed cursor and options.
pub(crate) fn read_call(request: polylogue_reading::ReadRequest) -> Call {
    let step = crate::daemon::verbs::read::step_from(&request, request.cursor.clone());
    let rows = crate::protocol::line::Rows {
        selection: request.references.is_none().then_some(request.target),
        references: request
            .references
            .unwrap_or_default()
            .iter()
            .map(ToString::to_string)
            .collect(),
        steps: vec![crate::protocol::verbs::Step::Read(Box::new(step))],
        ..Default::default()
    };
    Call::new(
        "rows",
        serde_json::to_value(rows).expect("read line serializes"),
    )
}

/// The operator's authorship, as the daemon's own rule gives it: a command
/// line process with a controlling terminal and no harness identity.
pub(crate) fn operator() -> polylogue_model::authorship::Authorship {
    let evidence = command_surface::CallerEvidence {
        controlling_terminal: true,
        process_identified: true,
        ..Default::default()
    };
    let authorship: polylogue_model::authorship::Authorship =
        command_surface::author_of(&evidence, command_surface::Via::Cli, None).into();
    assert_eq!(authorship.author, polylogue_model::Author::Operator);
    authorship
}
