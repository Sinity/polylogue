"""The installed aliases, archive command and MCP reach the owned user unit,
a second declared archive's unit serves beside it from its own state
directory, and an installed hook records a repository's identity using the
caller's git."""
import json
import os
from pathlib import Path
import select
import shutil
import subprocess
import sys
import time
import tomllib

profile, expected_pid, second_pid = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
expected = json.loads(Path(sys.argv[4]).read_text())
git_fixture = Path(sys.argv[5])
process = Path("/proc") / str(expected_pid)
environment = dict(
    entry.split(b"=", 1)
    for entry in (process / "environ").read_bytes().split(b"\0") if entry
)
for name, path in expected.items():
    if name not in ("archive", "second"):
        assert environment[name.encode()].decode() == path, (name, environment)
argv = (process / "cmdline").read_bytes().split(b"\0")
assert argv[1:-1] == [b"daemon"], argv
# The open installs an empty index at index/index.db (docs/archive.md); it
# can appear after the unit reports ready.
deadline = time.monotonic() + 30
while not Path(expected["archive"], "index", "index.db").is_file():
    assert time.monotonic() < deadline, sorted(os.listdir(expected["archive"]))
    time.sleep(0.1)
config = Path(expected["XDG_CONFIG_HOME"], "polylogue/polylogue.toml")
deployment = tomllib.loads(config.read_text())
assert deployment["archive"] == expected["archive"], deployment
# The default archive keeps the state home it has always used.
main_state = Path(expected["XDG_STATE_HOME"])
assert "state_home" not in deployment, deployment


def holder(state_home):
    """The archive recorded by the daemon that holds this state directory."""
    return (state_home / "polylogue" / "daemon.lock").read_text().splitlines()[1]


second_state = Path(expected["XDG_STATE_HOME"], "polylogue-archives", "polylogue-second")
deadline = time.monotonic() + 30
while not ((main_state / "polylogue" / "daemon.lock").is_file() and (second_state / "polylogue" / "daemon.lock").is_file()):
    assert time.monotonic() < deadline, list(Path(expected["XDG_STATE_HOME"]).rglob("*"))
    time.sleep(0.1)
assert holder(main_state) == expected["archive"], holder(main_state)
assert holder(second_state) == expected["second"], holder(second_state)
second = subprocess.run(
    [str(profile / "polylogue-second"), "--json", "status"],
    check=True, capture_output=True, timeout=30,
)
answer = json.loads(second.stdout)
assert answer["outcome"] == "ok" and answer["value"]["pid"] == second_pid, answer
assert answer["value"]["archive"] == expected["second"], answer


def existing_state_is_read():
    """The token, collector progress and unread hook line placed before the
    first start, in the state directory earlier versions used, are what
    the default archive's daemon reads."""
    deadline = time.monotonic() + 60
    while True:
        status = json.loads(subprocess.run(
            [str(profile / "polylogue"), "--json", "status"],
            check=True, capture_output=True, timeout=30,
        ).stdout)
        counts = status["value"]["files"]["counts"] if status["value"].get("files") else []
        read = [c for c in counts if c["origin"] == "hook-spool" and c["state"] == "read"]
        if read and read[0]["count"] >= 1:
            break
        assert time.monotonic() < deadline, status
        time.sleep(0.5)
    notes = status["notes"]
    assert not any("not authorized" in note for note in notes), notes
    assert "Drive declined to serve 1 AI Studio prompt revision" in notes, notes


existing_state_is_read()
for name in ("polylogue", "plg", "plog", "polylogue-main"):
    status = subprocess.run(
        [str(profile / name), "--json", "status"],
        check=True, capture_output=True, timeout=30,
    )
    answer = json.loads(status.stdout)
    assert answer["outcome"] == "ok" and answer["value"]["pid"] == expected_pid, answer
    registration = subprocess.run(
        [str(profile / name)], env=dict(os.environ, COMPLETE="bash"),
        check=True, capture_output=True, timeout=30,
    ).stdout.decode()
    targets = [line for line in registration.splitlines() if line.lstrip().startswith("complete ")]
    assert targets and all(line.endswith(" " + name) for line in targets), registration
initialize = {
    "jsonrpc": "2.0", "id": 1, "method": "initialize",
    "params": {
        "protocolVersion": "2024-11-05", "capabilities": {},
        "clientInfo": {"name": "user-service-smoke", "version": "1"},
    },
}
status_call = {
    "jsonrpc": "2.0", "id": 2, "method": "tools/call",
    "params": {"name": "polylogue_read", "arguments": {"operation": "status", "arguments": {}}},
}


def mcp_status(env, *flags):
    process = subprocess.Popen(
        [str(profile / "polylogue"), *flags, "mcp"],
        env=env, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    )
    def send(request):
        process.stdin.write(json.dumps(request) + "\n")
        process.stdin.flush()

    def response(request_id):
        assert select.select([process.stdout], [], [], 30)[0], request_id
        reply = json.loads(process.stdout.readline())
        assert reply["id"] == request_id and "error" not in reply, reply
        return reply["result"]

    try:
        send(initialize)
        initialized = response(1)
        assert initialized["serverInfo"]["name"] == "polylogue", initialized
        send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        send(status_call)
        answer = response(2)["structuredContent"]
        assert answer["outcome"] == "ok", answer
        process.stdin.close()
        assert process.wait(timeout=30) == 0
        return answer
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


endpoint = Path(expected["XDG_RUNTIME_DIR"], "polylogue-mcp.sock")
assert endpoint.is_socket(), endpoint
mcp_env = dict(os.environ, POLYLOGUE_MCP_SOCKET=str(endpoint))
# Change the client's runtime root so only the installed MCP link can answer.
managed = mcp_status(dict(mcp_env, XDG_RUNTIME_DIR=str(main_state / "other-runtime")))
assert managed["value"]["pid"] == expected_pid, managed
secondary = Path(expected["XDG_CONFIG_HOME"], "polylogue/archives/polylogue-second/polylogue.toml")
for args in (("--archive", expected["second"]), ("--config", str(secondary))):
    named = mcp_status(mcp_env, *args)
    assert named["value"]["pid"] == second_pid, named


def session_start_records_repo():
    """An unbound client sees the user's git while a hook records identity."""
    hook_env = dict(os.environ, PATH=f"{profile}:{os.environ['PATH']}")
    assert shutil.which("git", path=hook_env["PATH"]) == str(profile / "git")
    repo = Path(expected["HOME"], "work", "morrow")
    repo.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cp", "-r", "--no-preserve=mode", str(git_fixture / "repo"), str(repo)], check=True)
    session = "6f1c2a8e-3b4d-4e5f-8a9b-0c1d2e3f4a5b"
    payload = {"session_id": session, "hook_event_name": "SessionStart", "source": "startup", "cwd": str(repo)}
    subprocess.run(
        [str(profile / "polylogue"), "internal", "hook", "SessionStart", "--harness", "claude-code"],
        input=json.dumps(payload).encode(), env=hook_env, cwd=repo, check=True, capture_output=True, timeout=30,
    )
    lines = [
        json.loads(line)
        for spool in Path(expected["XDG_STATE_HOME"]).rglob("*.ndjson")
        for line in spool.read_text().splitlines()
    ]
    starts = [line for line in lines if line.get("payload", {}).get("session_id") == session]
    assert len(starts) == 1, lines
    start = starts[0]
    assert "unstated" not in start, start
    assert start["git_identity"]["root_commits"] == [(git_fixture / "root").read_text().strip()], start
    assert start["git_identity"]["branch"] == "main", start
    assert start["repository"] == "https://example.invalid/morrow.git", start


session_start_records_repo()
