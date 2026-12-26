#!/bin/sh
# Exercise the native executable and daemon without reading the operator's home.
set -eu
exec python3 - "$@" <<'PY'
import json
import os
from pathlib import Path
import platform
import plistlib
import re
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time


SESSION = "session:claude-code:darwin-smoke"
UNAUTHORIZED_SESSION = "session:claude-code:darwin-unauthorized"
WAIT = 30


def require(condition, evidence):
    if not condition:
        raise RuntimeError(evidence)


def checked(result):
    require(result.returncode == 0, (result.args, result.returncode, result.stdout, result.stderr))
    return result.stdout


def answer(result):
    return json.loads(result.stdout)


class Archive:
    def __init__(self, root, binary, revision, archive=None):
        self.root = root
        self.archive = archive if archive is not None else root / "archive"
        self.revision = revision
        self.runtime = root / "run"
        self.home = root / "home"
        self.claude = root / "claude"
        self.process = None
        self.socket = None
        for directory in (self.runtime, self.home, self.claude):
            directory.mkdir(parents=True, mode=0o700)
        config = root / "polylogue.toml"
        config.write_text('[day]\nzone = "UTC"\n', encoding="utf-8")
        # A child receives only the declared source root and scratch paths.
        self.env = {
            "PATH": os.environ["PATH"],
            "HOME": str(self.home),
            "XDG_CONFIG_HOME": str(root / "config"),
            "XDG_DATA_HOME": str(root / "data"),
            "XDG_STATE_HOME": str(root / "state"),
            "XDG_CACHE_HOME": str(root / "cache"),
            "XDG_RUNTIME_DIR": str(self.runtime),
            "CLAUDE_CONFIG_DIR": str(self.claude),
            "TMPDIR": str(root),
            "TZ": "UTC",
            "NO_COLOR": "1",
        }
        self.command = [
            str(binary), "--config", str(config), "--archive", str(self.archive),
            "--state-home", str(root / "state"), "--listen", "off",
        ]

    def run(self, *args):
        return subprocess.run(
            [*self.command, *args], cwd=self.root, env=self.env, capture_output=True,
            text=True, timeout=WAIT + 5,
        )

    def seed(self, body):
        path = self.claude / "projects" / "-synthetic" / "darwin-smoke.jsonl"
        path.parent.mkdir(parents=True)
        write_transcript(path, "darwin-smoke", body)
        return path

    def start(self, *, sources):
        self.socket = None
        with (self.root / "daemon.log").open("ab") as log:
            args = [] if sources else ["--no-sources"]
            self.process = subprocess.Popen(
                [*self.command, "daemon", *args], cwd=self.root, env=self.env,
                stdin=subprocess.DEVNULL, stdout=log, stderr=log,
            )
        deadline = time.monotonic() + WAIT
        while time.monotonic() < deadline:
            require(self.process.poll() is None, f"daemon quit during startup: {self.root}")
            sockets = list(self.runtime.glob("polylogue/*/daemon.sock"))
            if sockets and sockets[0].is_socket():
                require(len(sockets) == 1, sockets)
                self.socket = sockets[0]
                require(self.socket.resolve().is_relative_to(self.runtime), self.socket)
                require(stat.S_IMODE(self.socket.parent.stat().st_mode) == 0o700, self.socket)
                require((self.archive / "archive" / "inputs.db").is_file(), self.archive)
                return
            time.sleep(0.05)
        raise RuntimeError(f"no socket published under {self.runtime}")

    def caught_up(self):
        args = ("--deadline", "none", "--json", "status", "--wait", f"{WAIT}s")
        result = self.run(*args)
        checked(result)
        status = answer(result)["value"]
        require(status["caught_up"] is True, status)
        require(Path(status["archive"]).resolve() == self.archive, status)
        require(Path(status["socket"]).resolve() == self.socket, status)
        require(status["pid"] == self.process.pid, status)
        require(status["version"]["revision"] == self.revision, status["version"])
        require(status.get("web") is None, status)
        stored = sum(files["count"] for files in status["files"]["counts"])
        require(status["store"]["messages"] == 1 and stored == 1, status)
        phase = json.loads(self.socket.with_name("phase").read_text(encoding="utf-8"))
        require(phase["phase"] == "serving", phase)
        require(phase["process"]["pid"] == self.process.pid, phase)
        return status

    def half_close(self, identity):
        # A client may finish writing a request while still waiting for its reply.
        request = {
            "operation": "status",
            "request_id": "darwin-smoke-half-close",
            "arguments": {},
            "caller": {},
            "protocol": identity,
            "revision": self.revision,
        }
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as stream:
            stream.settimeout(WAIT)
            stream.connect(str(self.socket))
            stream.sendall((json.dumps(request) + "\n").encode("utf-8"))
            stream.shutdown(socket.SHUT_WR)
            with stream.makefile("rb") as reader:
                event = reader.readline()
                data = reader.readline()
                require(event == b"event: answer\n" and data.startswith(b"data: "),
                        (event, data))
                require(reader.readline() == b"\n", "answer frame has no terminator")
                status = json.loads(data.removeprefix(b"data: "))["value"]
        require(status["pid"] == self.process.pid, status)
        require(status["version"]["revision"] == self.revision, status["version"])

    def read_and_search(self, body, other):
        read = checked(self.run(SESSION, "read", "--view", "dialogue"))
        require(body in read and other not in read, read)
        match = checked(self.run(f"messages where {body}", "--fields", "session"))
        require("message:claude-code:synthetic-prompt" in match and body in match, match)
        miss = self.run(f"messages where {other}", "--fields", "session")
        require(miss.returncode == 1 and "message:claude-code:synthetic-prompt" not in miss.stdout,
                (miss.returncode, miss.stdout, miss.stderr))

    def stop(self):
        process = self.process
        require(process is not None and process.poll() is None, f"daemon already exited: {self.root}")
        process.terminate()
        require(process.wait(timeout=WAIT) == 0, f"daemon failed during shutdown: {self.root}")
        phase = json.loads(self.socket.with_name("phase").read_text(encoding="utf-8"))
        require(phase["phase"] == "ended" and phase["process"]["pid"] == process.pid, phase)
        require(phase["end"] == {"end": "clean"}, phase)

    def cleanup(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)


def write_transcript(path, session, body):
    record = {
        "type": "user", "uuid": "synthetic-prompt", "sessionId": session,
        "timestamp": "2026-03-01T10:00:00Z",
        "message": {"role": "user", "content": body},
    }
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")


def stop_smoke(signum, _frame):
    raise SystemExit(128 + signum)


def main():
    if len(sys.argv) != 3 or re.fullmatch(r"[0-9a-f]{40}", sys.argv[2]) is None:
        raise SystemExit("usage: dev/darwin-smoke.sh PATH-TO-RAW-POLYLOGUE FULL-GIT-SHA")
    binary = Path(sys.argv[1]).resolve(strict=True)
    revision = sys.argv[2]
    darwin = platform.system() == "Darwin"
    signal.signal(signal.SIGTERM, stop_smoke)
    os.umask(0o077)
    # The socket's staging name must also fit in Darwin's Unix address.
    temporary_parent = Path(tempfile.gettempdir()).resolve()
    staged_socket = "pl-smoke-abcdefgh/a/run/polylogue/0123456789ab/daemon.sock.binding"
    if len(os.fsencode(temporary_parent / staged_socket)) > 103:
        temporary_parent = Path("/tmp").resolve()
    with tempfile.TemporaryDirectory(prefix="pl-smoke-", dir=temporary_parent) as directory:
        root = Path(directory).resolve()
        first = Archive(root / "a", binary, revision)
        second = Archive(root / "b", binary, revision)
        contender = Archive(root / "c", binary, revision, archive=first.archive)
        archives = (first, second, contender)
        try:
            version = checked(first.run("--version")).strip()
            require(f"(revision {revision})" in version, version)
            print(version, flush=True)
            if darwin:
                volume = checked(subprocess.run(
                    ["/bin/df", "-P", str(root)], capture_output=True, text=True, timeout=15,
                )).splitlines()[-1].split()[0]
                disk = subprocess.run(
                    ["/usr/sbin/diskutil", "info", "-plist", volume],
                    capture_output=True, timeout=15,
                )
                info = plistlib.loads(checked(disk))
                require(info.get("FilesystemType") == "apfs", info.get("FilesystemType"))
                print("Scratch filesystem is APFS", flush=True)

            original = first.seed("cedarquartz")
            second.seed("maplezircon")
            first.start(sources=True)
            second.start(sources=True)
            current = first.caught_up()
            second.caught_up()
            first.half_close(current["version"]["protocol"])
            print("A client that closes its write half still receives status", flush=True)
            first.read_and_search("cedarquartz", "maplezircon")
            second.read_and_search("maplezircon", "cedarquartz")
            print("Independent sourced archives read and search their own inputs", flush=True)

            locked = contender.run("daemon", "--no-sources")
            require(locked.returncode != 0
                    and f"archive {first.archive} is held by another process" in locked.stderr,
                    (locked.returncode, locked.stdout, locked.stderr))
            require(not list(contender.runtime.glob("polylogue/*/daemon.sock")), contender.runtime)
            first.read_and_search("cedarquartz", "maplezircon")
            print("Competing daemon refused archive ownership", flush=True)

            if darwin:
                attempt = first.root / "unauthorized.jsonl"
                write_transcript(attempt, "darwin-unauthorized", "forbiddenopal")
                rejected = first.run("--json", "import", "--origin", "claude-code", str(attempt))
                failure = answer(rejected)["error"]
                require(rejected.returncode != 0 and failure["code"] == "refused"
                        and "requires process attribution" in failure["message"], failure)
                first.caught_up()
            absent = first.run("--json", UNAUTHORIZED_SESSION, "read", "--view", "dialogue")
            require(absent.returncode != 0 and answer(absent)["error"]["code"] == "not_found",
                    (absent.returncode, absent.stdout, absent.stderr))
            if darwin:
                print("Socket import refused without admitting source rows", flush=True)

            first.stop()
            original.rename(first.root / "original.jsonl")
            first.start(sources=False)
            reopened = first.caught_up()
            require(reopened.get("previous_run") == {"end": "clean"}, reopened)
            first.read_and_search("cedarquartz", "maplezircon")
            second.read_and_search("maplezircon", "cedarquartz")
            first.stop()
            second.stop()
            print("Graceful reopen reads and searches the stored copy", flush=True)
        except Exception:
            for archive in archives:
                log = archive.root / "daemon.log"
                if log.exists():
                    print(f"{archive.root.name} daemon log:\n{log.read_text(errors='replace')}",
                          file=sys.stderr)
            raise
        finally:
            for archive in archives:
                archive.cleanup()


main()
PY
