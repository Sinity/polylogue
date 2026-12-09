//! How every client describes a daemon it cannot use (operations.md, the
//! daemon's states): by the one reason the daemon's published phase gives,
//! and, for a Polylogue process of another build, by the daemon's refusal
//! naming which side to restart.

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
        json!({"name":"polylogue_read","arguments":{"operation":"status","arguments":{}}}),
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

/// A fixture, and a copy of the program as another build: another
/// executable file named `polylogue`.
fn with_another_build(dir: &std::path::Path) -> (crate::Fixture, std::path::PathBuf) {
    let env = crate::Fixture::new(&dir.join("archive"), &dir.join("home"), &dir.join("config"));
    let other = dir.join("other-build").join("polylogue");
    std::fs::create_dir_all(other.parent().unwrap()).unwrap();
    std::fs::copy(crate::BIN, &other).unwrap();
    (env, std::fs::canonicalize(&other).unwrap())
}

/// `binary` run with the fixture's arguments; `installed`, when given, is
/// what `polylogue` on its `PATH` runs.
fn run_as(
    env: &crate::Fixture,
    binary: &std::path::Path,
    installed: Option<&std::path::Path>,
) -> Command {
    let arguments: Vec<_> = env.command().get_args().map(ToOwned::to_owned).collect();
    let mut command = Command::new(binary);
    env.environment(&mut command);
    if let Some(installed) = installed {
        let bin = binary.parent().unwrap().parent().unwrap().join("installed");
        std::fs::create_dir_all(&bin).unwrap();
        let _ = std::os::unix::fs::symlink(installed, bin.join("polylogue"));
        command.env("PATH", std::env::join_paths([bin, env.tools()]).unwrap());
    }
    command.args(arguments);
    command
}

fn status_call(id: u64) -> String {
    format!(
        "{}\n",
        json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{
            "name":"polylogue_read","arguments":{"operation":"status","arguments":{}}}})
    )
}

fn file_of(pid: u32) -> (u64, u64) {
    use std::os::unix::fs::MetadataExt as _;
    let meta = std::fs::metadata(format!("/proc/{pid}/exe")).unwrap();
    (meta.dev(), meta.ino())
}

/// An MCP server older than the daemon (one an agent session started
/// before an activation) replaces itself with the installed program inside
/// its session and answers the call the daemon refused, and a request the
/// client was half-way through writing, as the newer build.
#[test]
fn an_mcp_server_older_than_the_daemon_relaunches_and_answers() {
    let dir = tempfile::tempdir().unwrap();
    let (env, other) = with_another_build(dir.path());
    let installed = std::fs::canonicalize(crate::BIN).unwrap();
    let mut mcp = Mcp::start_command(run_as(&env, &other, Some(&installed)));
    let _daemon = start_daemon(&env);
    // A whole request and the start of the next in one write; the rest of
    // that one arrives after the relaunch.
    let second = status_call(102);
    let (head, tail) = second.split_at(second.len() / 2);
    mcp.write_raw(format!("{}{head}", status_call(101)).as_bytes());
    let first = mcp.reply(101);
    mcp.write_raw(tail.as_bytes());
    let second = mcp.reply(102);
    for reply in [&first, &second] {
        assert_eq!(
            reply["result"]["structuredContent"]["value"]["archive"],
            env.archive().to_str().unwrap(),
            "{reply}"
        );
    }
    // The server is now the installed program.
    use std::os::unix::fs::MetadataExt as _;
    let installed_file = std::fs::metadata(&installed).unwrap();
    assert_eq!(
        file_of(mcp.pid()),
        (installed_file.dev(), installed_file.ino())
    );
}

/// An older MCP server that finds no program to relaunch writes the
/// daemon's refusal, which says which side is older and what to restart;
/// so does a command of another build started after the daemon. Never a
/// deadline.
#[test]
fn a_process_of_another_build_that_cannot_relaunch_is_told_which_side_to_restart() {
    let dir = tempfile::tempdir().unwrap();
    let (env, other) = with_another_build(dir.path());
    // No `polylogue` on its PATH.
    let mut older = Mcp::start_command(run_as(&env, &other, None));
    let daemon_exe = std::fs::canonicalize(crate::BIN).unwrap();
    let _daemon = start_daemon(&env);
    let reply = older.request(
        "tools/call",
        json!({"name":"polylogue_read","arguments":{"operation":"status","arguments":{}}}),
    );
    let structured = &reply["result"]["structuredContent"]["error"];
    assert_eq!(structured["code"], "daemon_protocol_mismatch", "{reply}");
    assert_eq!(
        structured["reason"],
        json!({"name":"client_older_than_daemon","fields":{
            "client": other, "daemon": daemon_exe,
        }})
    );
    let text = reply["result"]["content"][0]["text"].as_str().unwrap();
    assert!(
        text.contains(
            "started before the daemon was replaced and runs an older build than the daemon"
        ),
        "{text}"
    );
    let out = run_as(&env, &other, None)
        .args(["--json", "status"])
        .output()
        .unwrap();
    let failure = cli_failure(&out);
    assert_eq!(out.status.code(), Some(6), "{out:?}");
    assert_eq!(
        failure["reason"],
        json!({"name":"daemon_older_than_client","fields":{
            "client": other, "daemon": daemon_exe,
        }})
    );
    let out = cli(&env, &["--json", "status"]);
    assert!(out.status.success(), "{out:?}");
}

/// A relaunch that brings up a program the daemon still refuses happens
/// once: the relaunched server writes the refusal, on every later call too.
#[test]
fn an_mcp_server_relaunches_at_most_once() {
    let dir = tempfile::tempdir().unwrap();
    let (env, other) = with_another_build(dir.path());
    // `polylogue` on its PATH is the older copy again.
    let mut older = Mcp::start_command(run_as(&env, &other, Some(&other)));
    let pid = older.pid();
    let _daemon = start_daemon(&env);
    let reply = older.request(
        "tools/call",
        json!({"name":"polylogue_read","arguments":{"operation":"status","arguments":{}}}),
    );
    // It relaunched once (exec keeps the process and its start time) and
    // the relaunched server wrote the refusal.
    assert_eq!(
        reply["result"]["structuredContent"]["error"]["reason"]["name"], "client_older_than_daemon",
        "{reply}"
    );
    assert_eq!(older.pid(), pid);
    let environment = std::fs::read(format!("/proc/{pid}/environ")).unwrap();
    assert!(
        environment
            .split(|byte| *byte == 0)
            .any(|variable| variable == b"POLYLOGUE_MCP_RELAUNCHED=1")
    );
    let reply = older.request(
        "tools/call",
        json!({"name":"polylogue_read","arguments":{"operation":"status","arguments":{}}}),
    );
    assert_eq!(
        reply["result"]["structuredContent"]["error"]["reason"]["name"],
        "client_older_than_daemon"
    );
}
