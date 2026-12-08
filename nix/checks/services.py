"""The installed aliases, archive command and MCP reach the owned user unit,
a second declared archive's unit serves beside it from its own state
directory, and an installed hook records a repository's identity without the
user's git."""
import json
import os
from pathlib import Path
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
# The wrapper leaves XDG_STATE_HOME to its caller; each archive's
# polylogue.toml names its own state home under it.
for name, path in expected.items():
    if name not in ("archive", "second", "XDG_STATE_HOME"):
        assert environment[name.encode()].decode() == path, (name, environment)
argv = (process / "cmdline").read_bytes().split(b"\0")
assert argv[argv.index(b"--archive") + 1].decode() == expected["archive"], argv
# The open installs an empty index at index/index.db (docs/archive.md); it
# can appear after the unit reports ready.
deadline = time.monotonic() + 30
while not Path(expected["archive"], "index", "index.db").is_file():
    assert time.monotonic() < deadline, sorted(os.listdir(expected["archive"]))
    time.sleep(0.1)
config = Path(os.fsdecode(argv[argv.index(b"--config") + 1]))
deployment = tomllib.loads(config.read_text())
assert deployment["archive"] == expected["archive"], deployment
# The default archive keeps the state home it has always used.
main_state = Path(expected["XDG_STATE_HOME"])
assert deployment["state_home"] == str(main_state), deployment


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
request = {
    "jsonrpc": "2.0", "id": 1, "method": "initialize",
    "params": {
        "protocolVersion": "2024-11-05", "capabilities": {},
        "clientInfo": {"name": "user-service-smoke", "version": "1"},
    },
}
response = subprocess.run(
    [str(profile / "polylogue"), "mcp"],
    input=(json.dumps(request) + "\n").encode(),
    check=True, capture_output=True, timeout=30,
)
answer = json.loads(response.stdout.splitlines()[0])
assert answer["id"] == 1 and answer["result"]["serverInfo"]["name"] == "polylogue", answer


def session_start_records_git_without_git_on_path():
    """The wrapper's fallback git answers when the user's PATH has none."""
    assert shutil.which("git") is None, shutil.which("git")
    repo = Path(expected["HOME"], "work", "morrow")
    repo.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cp", "-r", "--no-preserve=mode", str(git_fixture / "repo"), str(repo)], check=True)
    session = "6f1c2a8e-3b4d-4e5f-8a9b-0c1d2e3f4a5b"
    payload = {"session_id": session, "hook_event_name": "SessionStart", "source": "startup", "cwd": str(repo)}
    subprocess.run(
        [str(profile / "polylogue"), "internal", "hook", "SessionStart", "--harness", "claude-code"],
        input=json.dumps(payload).encode(), cwd=repo, check=True, capture_output=True, timeout=30,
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


session_start_records_git_without_git_on_path()
