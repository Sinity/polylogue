//! How every client describes a daemon it cannot use (operations.md, the
//! daemon's states): by the one reason the daemon's published phase gives,
//! and, for a client of another socket protocol, by the daemon's refusal
//! naming the builds and what replaces the older.

use super::query_surfaces::Mcp;
use super::*;
use serde_json::{Value, json};

/// This test process as a phase record names its publisher.
fn this_process() -> Value {
    let boot = std::fs::read_to_string("/proc/sys/kernel/random/boot_id").unwrap();
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap();
    let start: u64 = stat
        .rsplit_once(')')
        .unwrap()
        .1
        .split_whitespace()
        .nth(19)
        .unwrap()
        .parse()
        .unwrap();
    json!({"boot": boot.trim(), "pid": std::process::id(), "start": start})
}

fn publish(env: &crate::Fixture, record: Value) {
    let socket = env.socket();
    std::fs::create_dir_all(socket.parent().unwrap()).unwrap();
    std::fs::write(socket.with_file_name("phase"), record.to_string()).unwrap();
}

/// The failure a CLI run printed as JSON.
fn cli_failure(out: &Output) -> Value {
    let answer: Value = serde_json::from_slice(&out.stdout)
        .unwrap_or_else(|e| panic!("{e}: {}", String::from_utf8_lossy(&out.stdout)));
    answer["error"].clone()
}

/// The CLI, the MCP server (its text and its structured content) and the
/// browser host give the same code and reason for each state.
fn agree(env: &crate::Fixture, mcp: &mut Mcp, reason: Value, sentence: &str) {
    let out = cli(env, &["--json", "status"]);
    assert_eq!(out.status.code(), Some(6), "{out:?}");
    let failure = cli_failure(&out);
    assert_eq!(failure["code"], "not_running", "{failure}");
    assert_eq!(failure["reason"], reason);
    assert_eq!(failure["message"], sentence);

    let reply = mcp.request(
        "tools/call",
        json!({"name":"polylogue_read","arguments":{"operation":"status","arguments":{},"format":"json"}}),
    );
    let structured = &reply["result"]["structuredContent"]["error"];
    assert_eq!(structured["code"], "not_running", "{reply}");
    assert_eq!(structured["reason"], reason);
    assert_eq!(reply["result"]["isError"], true);
    let text = reply["result"]["content"][0]["text"].as_str().unwrap();
    assert!(text.contains(sentence), "{text}");

    let answer = crate::browser_host::native(
        env,
        &json!({"version":2,"type":"call","operation":"status","arguments":{},"request_id":"state-check"}),
    );
    assert_eq!(answer["error"]["code"], "not_running", "{answer}");
    assert_eq!(answer["error"]["reason"], reason);
}

#[test]
fn every_client_describes_a_daemon_it_cannot_reach_by_its_published_phase() {
    let dir = tempfile::tempdir().unwrap();
    let env = crate::Fixture::new(
        &dir.path().join("archive"),
        &dir.path().join("home"),
        &dir.path().join("config"),
    );
    let socket = env.socket().display().to_string();
    let mut mcp = Mcp::start(&env);
    agree(
        &env,
        &mut mcp,
        json!({"name":"daemon_not_running","fields":{"socket":socket}}),
        &format!(
            "no daemon answers on {socket}; start it with `polylogue daemon`, or start its service"
        ),
    );
    // A record whose publisher runs (here, this test) is current.
    publish(
        &env,
        json!({"phase":"stopping","step":"writer drain","process":this_process()}),
    );
    agree(
        &env,
        &mut mcp,
        json!({"name":"daemon_stopping","fields":{"step":"writer drain"}}),
        "the daemon is stopping (writer drain); try again once it, or the daemon after it, serves",
    );
    // A storage failure holds for the boot it happened in, whoever ran.
    let failed = json!({"boot": this_process()["boot"], "pid": 1, "start": 1});
    publish(
        &env,
        json!({"phase":"stopped_for_storage","process":failed,"failure":"archive.db: disk sync failed"}),
    );
    agree(
        &env,
        &mut mcp,
        json!({"name":"daemon_stopped_for_storage","fields":{"failure":"archive.db: disk sync failed"}}),
        "the daemon stopped for a storage failure and does not start again until the machine reboots: archive.db: disk sync failed",
    );
    // A daemon started now refuses, and says why.
    let out = command(&env).arg("daemon").output().unwrap();
    assert!(!out.status.success());
    assert!(
        String::from_utf8_lossy(&out.stderr).contains(
            "archive.db: disk sync failed; refusing to start until the machine has rebooted"
        ),
        "{out:?}"
    );
}

/// A client waiting for a daemon that is opening answers at its deadline
/// with the step the daemon was at, not a bare timeout.
#[test]
fn a_deadline_passed_while_the_daemon_opens_names_its_step() {
    let dir = tempfile::tempdir().unwrap();
    let env = crate::Fixture::new(
        &dir.path().join("archive"),
        &dir.path().join("home"),
        &dir.path().join("config"),
    );
    // The daemon's order: the archive lock first, the socket last.
    let (_, _lock) = polylogue_store::Archive::open_or_create(env.archive()).unwrap();
    publish(
        &env,
        json!({"phase":"opening","step":"opening the readers","process":this_process()}),
    );
    let out = cli(&env, &["--deadline", "300", "--json", "sessions"]);
    let failure = cli_failure(&out);
    assert_eq!(failure["code"], "deadline_exceeded", "{failure}");
    let message = failure["message"].as_str().unwrap();
    assert!(
        message.starts_with(
            "the daemon did not serve before the deadline: the daemon is still opening the archive (opening the readers)"
        ),
        "{message}"
    );
}

/// A managed MCP server reaches the daemon through `POLYLOGUE_MCP_SOCKET`,
/// a link to the daemon's socket that stays when the daemon stops, as the
/// installed launcher sets it (installing.md, managed MCP); it reads the
/// phase published beside the socket the link names.
#[test]
fn a_managed_mcp_server_reads_the_phase_beside_the_socket_its_link_names() {
    let dir = tempfile::tempdir().unwrap();
    let env = crate::Fixture::new(
        &dir.path().join("archive"),
        &dir.path().join("home"),
        &dir.path().join("config"),
    );
    let endpoint = dir.path().join("runtime").join("polylogue-mcp.sock");
    std::fs::create_dir_all(endpoint.parent().unwrap()).unwrap();
    std::os::unix::fs::symlink(env.socket(), &endpoint).unwrap();
    publish(
        &env,
        json!({"phase":"stopping","step":"writer drain","process":this_process()}),
    );
    let mut command = env.native_command();
    command.env("POLYLOGUE_MCP_SOCKET", &endpoint);
    let mut mcp = Mcp::start_command(command);
    let reply = mcp.request(
        "tools/call",
        json!({"name":"polylogue_read","arguments":{"operation":"status","arguments":{},"format":"json"}}),
    );
    assert_eq!(
        reply["result"]["structuredContent"]["error"]["reason"],
        json!({"name":"daemon_stopping","fields":{"step":"writer drain"}}),
        "{reply}"
    );
}

/// The answer the daemon gives to `line`, written on its socket.
fn socket_answer_to(env: &crate::Fixture, line: &Value) -> Value {
    use std::io::Write as _;
    let mut socket = std::os::unix::net::UnixStream::connect(env.socket()).unwrap();
    writeln!(socket, "{line}").unwrap();
    serde_json::to_value(super::socket_answer(socket)).unwrap()
}

/// The daemon serves its own socket protocol. It refuses another
/// protocol before decoding the request, naming both revisions, and a
/// request naming none as an older client's (interfaces.md, the socket
/// protocol). No sentence asks anyone to restart the daemon.
#[test]
fn the_daemon_refuses_a_client_of_another_protocol_by_its_identity() {
    let dir = tempfile::tempdir().unwrap();
    let env = crate::Fixture::new(
        &dir.path().join("archive"),
        &dir.path().join("home"),
        &dir.path().join("config"),
    );
    let _daemon: crate::cli::Daemon = start_daemon(&env);
    let status = |protocol: Option<&str>| {
        let mut line = json!({"operation":"status","arguments":{},"request_id":"protocol-check"});
        if let Some(protocol) = protocol {
            line["protocol"] = protocol.into();
        }
        line
    };
    let refusal = |answer: &Value| {
        let error = &answer["error"];
        assert_eq!(error["code"], "daemon_protocol_mismatch", "{answer}");
        (
            error["reason"].clone(),
            error["message"].as_str().unwrap().to_owned(),
        )
    };
    assert_eq!(
        refusal(&socket_answer_to(&env, &status(None))),
        (
            json!({"name":"client_older_than_daemon","fields":{}}),
            "this client is an older build than the daemon; start the client again: reconnect the MCP server (in Claude Code, /mcp), or run the command again".to_owned()
        )
    );
    // Another build's request need not decode as this build's.
    let other = json!({"protocol": "0123456789abcdef", "revision": "a1b2c3d", "operation": {"another shape": true}});
    let (reason, sentence) = refusal(&socket_answer_to(&env, &other));
    let daemon = reason["fields"]["daemon"].as_str().unwrap().to_owned();
    assert_eq!(
        (reason, sentence),
        (
            json!({"name":"other_build","fields":{"client":"a1b2c3d","daemon":daemon}}),
            format!(
                "this client (revision a1b2c3d) and the daemon (revision {daemon}) are different builds whose requests and replies differ; run the installed client again (an MCP server: reconnect it, in Claude Code with /mcp), and if this is the installed client, the daemon is replaced at the operator's next activation"
            ),
        )
    );
    let (reason, _) = refusal(&socket_answer_to(
        &env,
        &status(Some("ignores_unknown_fields")),
    ));
    assert_eq!(reason["name"], "other_build");
    let served = socket_answer_to(&env, &status(Some(super::protocol(&env))));
    assert_eq!(
        served["value"]["archive"],
        env.archive().to_str().unwrap(),
        "{served}"
    );
}

/// A stand-in for a daemon of another build than its clients: it passes
/// each connection to the real daemon, dropping the protocol from the
/// request lines it is told to, so the daemon takes them for an earlier
/// build's. A client reaches it through `POLYLOGUE_MCP_SOCKET`.
struct Downgrading {
    socket: std::path::PathBuf,
    /// Requests downgraded so far.
    downgraded: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl Downgrading {
    /// Downgrades the first `count` requests.
    fn start(env: &crate::Fixture, dir: &std::path::Path, count: usize) -> Self {
        use std::io::{BufRead as _, Write as _};
        use std::sync::atomic::Ordering;
        let socket = dir.join("downgrading.sock");
        let listener = std::os::unix::net::UnixListener::bind(&socket).unwrap();
        let downgraded = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let daemon = env.socket();
        let counter = downgraded.clone();
        std::thread::spawn(move || {
            for client in listener.incoming() {
                let Ok(client) = client else { return };
                let (daemon, counter) = (daemon.clone(), counter.clone());
                std::thread::spawn(move || {
                    let mut lines = std::io::BufReader::new(client.try_clone().unwrap());
                    let mut upstream = std::os::unix::net::UnixStream::connect(&daemon).unwrap();
                    let mut answers = upstream.try_clone().unwrap();
                    let mut back = client;
                    let copier = std::thread::spawn(move || std::io::copy(&mut answers, &mut back));
                    let mut line = String::new();
                    while lines.read_line(&mut line).unwrap_or(0) > 0 {
                        let mut request: Value = serde_json::from_str(&line).unwrap();
                        if counter.fetch_add(1, Ordering::SeqCst) < count {
                            request.as_object_mut().unwrap().remove("protocol");
                        } else {
                            counter.fetch_sub(1, Ordering::SeqCst);
                        }
                        if writeln!(upstream, "{request}").is_err() {
                            break;
                        }
                        line.clear();
                    }
                    // Either peer can go away during the deliberate client restart.
                    upstream.shutdown(std::net::Shutdown::Write).ok();
                    if let Err(error) = copier.join().unwrap() {
                        assert!(matches!(
                            error.kind(),
                            std::io::ErrorKind::BrokenPipe | std::io::ErrorKind::ConnectionReset
                        ));
                    }
                });
            }
        });
        Self { socket, downgraded }
    }

    fn downgraded(&self) -> usize {
        self.downgraded.load(std::sync::atomic::Ordering::SeqCst)
    }
}

/// A managed MCP server through `downgrading`; `installed`, when given, is
/// what `polylogue` on its `PATH` runs.
fn managed_command(
    env: &crate::Fixture,
    downgrading: &Downgrading,
    installed: Option<&std::path::Path>,
) -> Command {
    let mut command = env.native_command();
    command.env("POLYLOGUE_MCP_SOCKET", &downgrading.socket);
    if let Some(installed) = installed {
        let bin = downgrading.socket.with_file_name("installed");
        std::fs::create_dir_all(&bin).unwrap();
        std::os::unix::fs::symlink(installed, bin.join("polylogue")).unwrap();
        command.env("PATH", std::env::join_paths([bin, env.tools()]).unwrap());
    }
    command
}

fn call(id: u64, method: &str, params: Value) -> String {
    format!(
        "{}\n",
        json!({"jsonrpc":"2.0","id":id,"method":method,"params":params})
    )
}

fn status_call(id: u64) -> String {
    call(
        id,
        "tools/call",
        json!({"name":"polylogue_read","arguments":{"operation":"status","arguments":{},"format":"json"}}),
    )
}

/// `status_call` in the default text format, as agents call it.
fn text_status_call(id: u64) -> String {
    call(
        id,
        "tools/call",
        json!({"name":"polylogue_read","arguments":{"operation":"status","arguments":{}}}),
    )
}

fn relaunched(pid: u32) -> bool {
    std::fs::read(format!("/proc/{pid}/environ"))
        .unwrap()
        .split(|byte| *byte == 0)
        .any(|variable| variable.starts_with(b"POLYLOGUE_MCP_RELAUNCHED=/"))
}

/// An MCP server older than the daemon (one an agent session started
/// before an activation) replaces itself with the installed program inside
/// its session. Every request is answered once: those the old process
/// answered itself while the refused call was in flight, whose replies were
/// still being written when the refusal came, the refused call, and a
/// request the client was half-way through writing. The client is told the
/// tool list may have changed. The refused call is in text format, whose
/// reply carries no structured part to recognize the refusal by.
#[test]
fn an_mcp_server_older_than_the_daemon_relaunches_and_answers_each_request_once() {
    let dir = tempfile::tempdir().unwrap();
    let env = crate::Fixture::new(
        &dir.path().join("archive"),
        &dir.path().join("home"),
        &dir.path().join("config"),
    );
    let _daemon: crate::cli::Daemon = start_daemon(&env);
    let downgrading = Downgrading::start(&env, dir.path(), 1);
    let installed = std::fs::canonicalize(crate::BIN).unwrap();
    let mut mcp = Mcp::start_command(managed_command(&env, &downgrading, Some(&installed)));
    let pid = mcp.pid();
    // Tool lists answered without the daemon, more than the output pipe
    // holds, the call the daemon refuses and the start of the next request
    // in one write; the rest of that one arrives after the relaunch.
    let local: Vec<u64> = (1..=16).collect();
    let half = status_call(103);
    let (head, tail) = half.split_at(half.len() / 2);
    let mut input: String = local
        .iter()
        .map(|id| call(*id, "tools/list", json!({})))
        .collect();
    input.push_str(&text_status_call(102));
    input.push_str(head);
    mcp.write_raw(input.as_bytes());
    // The refusal comes while the tool lists wait to be written.
    let until = Instant::now() + READY_DEADLINE;
    while downgrading.downgraded() == 0 {
        assert!(Instant::now() < until, "the call never reached the daemon");
        std::thread::yield_now();
    }
    std::thread::sleep(std::time::Duration::from_millis(300));
    let mut messages = Vec::new();
    while !messages.iter().any(|message: &Value| message["id"] == 102) {
        messages.push(mcp.next_message());
    }
    mcp.write_raw(tail.as_bytes());
    // A second reply to a tool list would come before the reply to a ping
    // read after it.
    mcp.write_raw(call(104, "ping", json!({})).as_bytes());
    while ![103, 104]
        .iter()
        .all(|id| messages.iter().any(|message: &Value| message["id"] == *id))
    {
        messages.push(mcp.next_message());
    }
    let replies = |id: u64| {
        messages
            .iter()
            .filter(|message| message["id"] == id)
            .count()
    };
    for id in local.iter().chain(&[102, 103, 104]) {
        assert_eq!(replies(*id), 1, "{id}: {messages:#?}");
    }
    assert_eq!(downgrading.downgraded(), 1);
    let text = messages
        .iter()
        .find(|message| message["id"] == 102)
        .unwrap();
    assert_eq!(text["result"]["isError"], false, "{text}");
    assert!(text["result"].get("structuredContent").is_none(), "{text}");
    let reply = messages
        .iter()
        .find(|message| message["id"] == 103)
        .unwrap();
    assert_eq!(
        reply["result"]["structuredContent"]["value"]["archive"],
        env.archive().to_str().unwrap(),
        "{reply}"
    );
    let tools = messages.iter().find(|message| message["id"] == 1).unwrap();
    assert!(tools["result"]["tools"].as_array().is_some(), "{tools}");
    assert!(
        messages
            .iter()
            .any(|message| message["method"] == "notifications/tools/list_changed"),
        "{messages:#?}"
    );
    // The same process, now the relaunched program.
    assert_eq!(mcp.pid(), pid);
    assert!(relaunched(pid));
}

#[test]
fn a_custom_mcp_launcher_keeps_the_explicit_archive() {
    use std::os::unix::fs::PermissionsExt as _;
    let dir = tempfile::tempdir().unwrap();
    let archive = dir.path().join("archive");
    let env = crate::Fixture::new(
        &archive,
        &dir.path().join("home"),
        &dir.path().join("config"),
    );
    let _daemon: crate::cli::Daemon = start_daemon(&env);
    let relay = Downgrading::start(&env, dir.path(), 1);
    let client = crate::Fixture::new(
        &archive,
        &dir.path().join("home"),
        &dir.path().join("config"),
    )
    .with_runtime(dir.path().join("client"));
    std::fs::create_dir_all(client.socket().parent().unwrap()).unwrap();
    std::os::unix::fs::symlink(&relay.socket, client.socket()).unwrap();
    let launcher = dir.path().join("installed");
    std::fs::write(&launcher, "#!/bin/sh\nexec \"$BINARY\" mcp \"$@\"\n").unwrap();
    std::fs::set_permissions(&launcher, std::fs::Permissions::from_mode(0o755)).unwrap();
    // Explicit selectors take precedence over a managed default socket.
    // This must remain true when a wrapper already supplies the verb.
    let mut command = client.command();
    command
        .env("POLYLOGUE_MCP_COMMAND", launcher)
        .env("POLYLOGUE_MCP_SOCKET", dir.path().join("other.sock"))
        .env("BINARY", std::fs::canonicalize(crate::BIN).unwrap());
    let mut mcp = Mcp::start_command(command);
    let reply = mcp.request(
        "tools/call",
        json!({"name":"polylogue_read","arguments":{"operation":"status","arguments":{},"format":"json"}}),
    );
    assert_eq!(
        reply["result"]["structuredContent"]["value"]["archive"],
        archive.to_str().unwrap(),
        "{reply}"
    );
    assert_eq!(relay.downgraded(), 1);
}

#[test]
fn legacy_handoff_cannot_replay_into_an_unverified_archive() {
    refuses_other_socket(std::path::Path::new("1"));
}

#[test]
fn a_handoff_to_a_different_endpoint_stops_before_replay() {
    refuses_other_socket(std::path::Path::new("/another/daemon.sock"));
}

fn refuses_other_socket(previous: &std::path::Path) {
    let dir = tempfile::tempdir().unwrap();
    let env = crate::Fixture::new(
        &dir.path().join("archive"),
        &dir.path().join("home"),
        &dir.path().join("config"),
    );
    let out = env
        .native_command()
        .arg("mcp")
        .env("POLYLOGUE_MCP_RELAUNCHED", previous)
        .env("POLYLOGUE_MCP_HANDOFF", "987")
        .stdin(Stdio::piped())
        .output()
        .unwrap();
    assert!(!out.status.success(), "{out:?}");
    assert!(out.stdout.is_empty(), "{out:?}");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("cannot continue the session against a different daemon"),
        "{stderr}"
    );
}

/// An inline client sends its version with each request. There is no
/// initialize exchange to repeat when the daemon changes.
#[test]
fn an_inline_mcp_call_survives_a_daemon_upgrade() {
    let dir = tempfile::tempdir().unwrap();
    let env = crate::Fixture::new(
        &dir.path().join("archive"),
        &dir.path().join("home"),
        &dir.path().join("config"),
    );
    let _daemon: crate::cli::Daemon = start_daemon(&env);
    let downgrading = Downgrading::start(&env, dir.path(), 1);
    let installed = std::fs::canonicalize(crate::BIN).unwrap();
    let mut mcp = Mcp::spawn(managed_command(&env, &downgrading, Some(&installed)));
    let meta = json!({
        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientCapabilities": {},
    });
    let discover = mcp.request("server/discover", json!({"_meta":meta}));
    assert_eq!(discover["result"]["resultType"], "complete");
    let reply = mcp.request(
        "tools/call",
        json!({
            "_meta":meta, "name":"polylogue_read",
            "arguments":{"operation":"status","arguments":{},"format":"json"}
        }),
    );
    assert_eq!(reply["result"]["isError"], false, "{reply}");
    assert_eq!(reply["result"]["resultType"], "complete");
    assert_eq!(
        reply["result"]["structuredContent"]["value"]["archive"],
        env.archive().to_str().unwrap()
    );
    assert!(relaunched(mcp.pid()));
    assert_eq!(downgrading.downgraded(), 1);
    // Handing over an invented initialize would make this request legal.
    let rejected = mcp.request("tools/list", json!({}));
    assert_eq!(rejected["error"]["code"], -32602);
    let list = mcp.request("tools/list", json!({"_meta":meta}));
    assert!(list["result"]["tools"].is_array());
}

/// A completion is refused by an upgraded daemon as a JSON-RPC error, not
/// a tool result; the server still relaunches once and the installed
/// program answers the same request.
#[test]
fn a_first_completion_after_a_daemon_upgrade_relaunches() {
    let dir = tempfile::tempdir().unwrap();
    let env = crate::Fixture::new(
        &dir.path().join("archive"),
        &dir.path().join("home"),
        &dir.path().join("config"),
    );
    let _daemon: crate::cli::Daemon = start_daemon(&env);
    let downgrading = Downgrading::start(&env, dir.path(), 1);
    let installed = std::fs::canonicalize(crate::BIN).unwrap();
    let mut mcp = Mcp::spawn(managed_command(&env, &downgrading, Some(&installed)));
    let meta = json!({
        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientCapabilities": {},
    });
    let reply = mcp.request(
        "completion/complete",
        json!({
            "_meta":meta,
            "ref":{"type":"ref/prompt","name":"query"},
            "argument":{"name":"query","value":"sess"}
        }),
    );
    assert!(reply.get("error").is_none(), "{reply}");
    assert!(
        reply["result"]["completion"]["values"].is_array(),
        "{reply}"
    );
    assert!(relaunched(mcp.pid()));
    assert_eq!(downgrading.downgraded(), 1);
}

#[test]
fn mcp_request_ids_belong_to_the_client() {
    let dir = tempfile::tempdir().unwrap();
    let env = crate::Fixture::new(
        &dir.path().join("archive"),
        &dir.path().join("home"),
        &dir.path().join("config"),
    );
    let mut mcp = Mcp::start(&env);
    mcp.write_raw(b"{\"jsonrpc\":\"2.0\",\"id\":\"polylogue-relaunch\",\"method\":\"ping\"}\n");
    let reply = mcp.next_message();
    assert_eq!(reply["id"], "polylogue-relaunch", "{reply}");
    assert_eq!(reply["result"], json!({}));
}

/// An older MCP server that finds no program to relaunch writes the
/// daemon's refusal, which names the older side and asks for the client to
/// be started again. Never a deadline.
#[test]
fn an_older_mcp_server_that_cannot_relaunch_writes_the_refusal() {
    let dir = tempfile::tempdir().unwrap();
    let env = crate::Fixture::new(
        &dir.path().join("archive"),
        &dir.path().join("home"),
        &dir.path().join("config"),
    );
    let _daemon: crate::cli::Daemon = start_daemon(&env);
    let downgrading = Downgrading::start(&env, dir.path(), usize::MAX);
    // No `polylogue` on its PATH.
    let mut older = Mcp::start_command(managed_command(&env, &downgrading, None));
    let reply = older.request(
        "tools/call",
        json!({"name":"polylogue_read","arguments":{"operation":"status","arguments":{},"format":"json"}}),
    );
    let structured = &reply["result"]["structuredContent"]["error"];
    assert_eq!(structured["code"], "daemon_protocol_mismatch", "{reply}");
    assert_eq!(structured["reason"]["name"], "client_older_than_daemon");
    let text = reply["result"]["content"][0]["text"].as_str().unwrap();
    assert!(
        text.contains("this client is an older build than the daemon"),
        "{text}"
    );
    assert!(!relaunched(older.pid()));
}

/// A relaunch that brings up a program the daemon still refuses happens
/// once: the relaunched server, now the installed program, says the daemon
/// is not the installed build, on every later call too. Once another program
/// is installed it relaunches again, in the same session.
#[test]
fn an_mcp_server_relaunches_once_as_each_installed_program() {
    let dir = tempfile::tempdir().unwrap();
    let env = crate::Fixture::new(
        &dir.path().join("archive"),
        &dir.path().join("home"),
        &dir.path().join("config"),
    );
    let _daemon: crate::cli::Daemon = start_daemon(&env);
    let downgrading = Downgrading::start(&env, dir.path(), usize::MAX);
    let installed = std::fs::canonicalize(crate::BIN).unwrap();
    let mut older = Mcp::start_command(managed_command(&env, &downgrading, Some(&installed)));
    for _ in 0..2 {
        let reply = older.request(
            "tools/call",
            json!({"name":"polylogue_read","arguments":{"operation":"status","arguments":{},"format":"json"}}),
        );
        let error = &reply["result"]["structuredContent"]["error"];
        assert_eq!(
            error["reason"],
            json!({"name":"daemon_not_installed","fields":{"daemon":"not recorded"}}),
            "{reply}"
        );
        let text = reply["result"]["content"][0]["text"].as_str().unwrap();
        assert!(
            text.contains(
                "is not the installed build; it is replaced at the operator's next activation"
            ),
            "{text}"
        );
    }
    // Relaunched once, then refused twice by the relaunched server.
    assert!(relaunched(older.pid()));
    assert_eq!(downgrading.downgraded(), 3);

    // The next activation installs another file under the same name.
    let next = dir.path().join("next-polylogue");
    std::fs::copy(&installed, &next).unwrap();
    let link = downgrading
        .socket
        .with_file_name("installed")
        .join("polylogue");
    std::fs::remove_file(&link).unwrap();
    std::os::unix::fs::symlink(&next, &link).unwrap();
    let reply = older.request(
        "tools/call",
        json!({"name":"polylogue_read","arguments":{"operation":"status","arguments":{},"format":"json"}}),
    );
    assert_eq!(
        reply["result"]["structuredContent"]["error"]["reason"]["name"], "daemon_not_installed",
        "{reply}"
    );
    assert_eq!(
        std::fs::read_link(format!("/proc/{}/exe", older.pid())).unwrap(),
        next
    );
    // Refused once as the program replaced, and once as the new one.
    assert_eq!(downgrading.downgraded(), 5);
}

/// A relaunched server that cannot read what was handed over exits at once
/// with the reason on standard error; its client sees the server stop
/// instead of waiting on requests nobody will answer.
#[test]
fn a_relaunched_server_without_its_handed_over_session_exits() {
    let dir = tempfile::tempdir().unwrap();
    let env = crate::Fixture::new(
        &dir.path().join("archive"),
        &dir.path().join("home"),
        &dir.path().join("config"),
    );
    let out = env
        .native_command()
        .arg("mcp")
        .env("POLYLOGUE_MCP_HANDOFF", "987")
        .env("POLYLOGUE_MCP_RELAUNCHED", env.socket())
        .stdin(Stdio::piped())
        .output()
        .unwrap();
    assert!(!out.status.success(), "{out:?}");
    assert!(out.stdout.is_empty(), "{out:?}");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains(
            "relaunched, but cannot continue the session: POLYLOGUE_MCP_HANDOFF names descriptor 987, which is not open"
        ),
        "{stderr}"
    );
}

/// Status shows how the daemon's previous run ended: `unknown` after one
/// that was killed, `clean` after one stopped by a signal; and the build
/// revision beside the version (operations.md, how each run ended).
#[test]
fn status_shows_how_the_previous_run_ended() {
    let dir = tempfile::tempdir().unwrap();
    let env = crate::Fixture::new(
        &dir.path().join("archive"),
        &dir.path().join("home"),
        &dir.path().join("config"),
    );
    let previous = |env: &crate::Fixture| {
        let out = cli(env, &["--json", "status"]);
        assert!(out.status.success(), "{out:?}");
        let answer: Value = serde_json::from_slice(&out.stdout).unwrap();
        answer["value"]["previous_run"].clone()
    };
    let first = start_daemon(&env);
    assert_eq!(previous(&env), Value::Null);
    // Killed: it recorded no end.
    drop(first);
    let mut second = start_daemon(&env);
    assert_eq!(previous(&env), json!({"end": "unknown"}));
    // SAFETY: kill takes scalar arguments.
    #[allow(unsafe_code)]
    let signalled = unsafe { libc::kill(second.0.id() as libc::pid_t, libc::SIGTERM) };
    assert_eq!(signalled, 0);
    assert!(second.0.wait().unwrap().success());
    let _third: crate::cli::Daemon = start_daemon(&env);
    assert_eq!(previous(&env), json!({"end": "clean"}));
    let out = cli(&env, &["status"]);
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains(" · previous run clean · "), "{text}");
}

/// A harness that starts the MCP server while no daemon serves the archive
/// (stopped, or not yet listening) still sees every tool: the server answers
/// `initialize` and `tools/list` itself and stays open for the calls that
/// will reach the daemon once it serves (agents.md, MCP server).
#[test]
fn mcp_tools_list_answers_with_daemon_stopped() {
    let dir = tempfile::tempdir().unwrap();
    let env = crate::Fixture::new(
        &dir.path().join("archive"),
        &dir.path().join("home"),
        &dir.path().join("config"),
    );
    assert!(!env.socket().exists(), "no daemon serves this archive");
    let mut mcp = Mcp::start(&env);
    let list = mcp.request("tools/list", json!({}));
    let tools = list["result"]["tools"]
        .as_array()
        .unwrap_or_else(|| panic!("{list}"));
    let names: Vec<_> = tools
        .iter()
        .filter_map(|tool| tool["name"].as_str())
        .collect();
    assert!(names.contains(&"polylogue_read"), "{list}");
    // The server stays open: a call answers the daemon's state.
    let status = mcp.request(
        "tools/call",
        json!({"name":"polylogue_read","arguments":{"operation":"status","arguments":{},"format":"json"}}),
    );
    assert!(status["result"].is_object(), "{status}");
}
