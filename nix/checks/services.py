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
config = Path(expected["XDG_CONFIG_HOME"], "polylogue/polylogue.toml")
deployment = tomllib.loads(config.read_text())
assert deployment["archive"] == expected["archive"], deployment
# The default archive keeps the state home it has always used.
main_state = Path(expected["XDG_STATE_HOME"])
assert "state_home" not in deployment, deployment


def holder(state_home):
    """The archive recorded by the daemon that holds this state directory."""
    return (state_home / "polylogue" / "daemon.lock").read_text().splitlines()[1]


def outcome_is(answer, problem):
    """Nothing is wrong, or `problem` alone is, up to its last detail."""
    problems = answer["value"]["headline"].get("problems", [])
    if problem is None:
        assert answer["outcome"] == "ok" and not problems, answer
    else:
        assert answer["outcome"] == "degraded", answer
        assert len(problems) == 1 and problems[0].startswith(problem), answer


def service_status(name, pid, archive, *, wait=False, problem=None):
    # A ready unit can still be opening its index or reading its sources.
    command = [str(profile / name), "--json", "status"]
    if wait:
        command.extend(["--wait", "60s"])
    # A collector works beside catching up, so its problem can come later.
    deadline = time.monotonic() + 60
    while True:
        result = subprocess.run(
            command, capture_output=True, timeout=70 if wait else 30,
        )
        if problem is None or result.returncode != 0 or time.monotonic() > deadline:
            break
        time.sleep(0.2)
    assert result.returncode == (0 if problem is None else 5), result
    answer = json.loads(result.stdout)
    outcome_is(answer, problem)
    assert answer["value"]["pid"] == pid, answer
    assert answer["value"]["archive"] == archive, answer
    if wait:
        assert answer["value"]["caught_up"], answer
    return answer


def existing_state_is_read(status):
    """The token, collector progress and unread hook line placed before the
    first start, in the state directory earlier versions used, are what
    the default archive's daemon reads."""
    counts = status["value"]["files"]["counts"]
    assert any(
        c["origin"] == "hook-spool" and c["state"] == "read" and c["count"] >= 1
        for c in counts
    ), counts
    sources = status["value"]["sources"]
    assert sources["drive_authorization_needed"] is False, sources
    assert sources["drive_revisions"] == {"state": "observed", "undownloadable": 1}, sources
    notes = status["notes"]
    assert not any("not authorized" in note for note in notes), notes
    assert "Drive declined to serve 1 historical AI Studio prompt revision" in notes, notes


# The token placed before the first start is no usable one. Only a daemon that
# reads it from there can say so.
token_problem = f"ai-studio collector: Drive token {main_state}/polylogue/drive/token.json: "
main = service_status(
    "polylogue", expected_pid, expected["archive"], wait=True, problem=token_problem,
)
service_status("polylogue-second", second_pid, expected["second"], wait=True)
assert Path(expected["archive"], "index", "index.db").is_file(), expected["archive"]
second_state = Path(expected["XDG_STATE_HOME"], "polylogue-archives", "polylogue-second")
assert holder(main_state) == expected["archive"], holder(main_state)
assert holder(second_state) == expected["second"], holder(second_state)
existing_state_is_read(main)
for name in ("polylogue", "plg", "plog", "polylogue-main"):
    service_status(name, expected_pid, expected["archive"], problem=token_problem)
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
    "params": {"name": "polylogue_read", "arguments": {"operation": "status", "arguments": {}, "format": "json"}},
}


def mcp_status(env, *flags, problem=None):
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
        outcome_is(answer, problem)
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
managed = mcp_status(
    dict(mcp_env, XDG_RUNTIME_DIR=str(main_state / "other-runtime")), problem=token_problem,
)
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
