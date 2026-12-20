"""Real package transports in a guest OS, with private XDG and archive paths."""
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time

binary, revision = sys.argv[1:]
with tempfile.TemporaryDirectory(prefix="polylogue-package-") as raw:
    root = Path(raw)
    env = {"PATH": os.environ["PATH"], "LANG": "C.UTF-8", "HOME": str(root / "home")}
    for key, name in [("XDG_CONFIG_HOME", "config"), ("XDG_DATA_HOME", "data"),
                      ("XDG_STATE_HOME", "state"), ("XDG_CACHE_HOME", "cache"),
                      ("XDG_RUNTIME_DIR", "runtime")]:
        path = root / name
        path.mkdir(mode=0o700)
        env[key] = str(path)
    Path(env["HOME"]).mkdir()
    archive = root / "archive"
    default_config = Path(env["XDG_CONFIG_HOME"]) / "polylogue/polylogue.toml"
    default_config.parent.mkdir()
    default_config.write_text("invalid = [")
    config = root / "deployment.toml"
    config.write_text("invalid = [")
    command = [binary, "--archive", str(archive), "--config", str(config)]

    def run(args, **kwargs):
        return subprocess.run(command + args, env=env, check=True, capture_output=True, timeout=30, **kwargs)

    version = run(["--version"]).stdout.decode()
    assert revision in version, version
    run(["--help"])
    config.write_text(f'archive = {json.dumps(str(archive))}\n[http]\nlisten = "127.0.0.1:0"\n')
    with (root / "daemon.log").open("wb") as log:
        daemon = subprocess.Popen(command + ["daemon"], env=env, stdout=log, stderr=log)
        try:
            deadline = time.monotonic() + 30
            while True:
                assert daemon.poll() is None, (root / "daemon.log").read_text()
                status = subprocess.run(command + ["--json", "status"], env=env, capture_output=True, timeout=30)
                if status.returncode == 0:
                    answer = json.loads(status.stdout)
                    assert answer["outcome"] == "ok" and answer["value"]["pid"] == daemon.pid, answer
                    break
                if time.monotonic() >= deadline:
                    raise AssertionError((root / "daemon.log").read_text())
                time.sleep(0.1)

            initialize = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
                "protocolVersion": "2024-11-05", "capabilities": {},
                "clientInfo": {"name": "package-smoke", "version": "1"}}}
            mcp = run(["mcp"], input=(json.dumps(initialize) + "\n").encode())
            reply = json.loads(mcp.stdout.splitlines()[0])
            assert reply["id"] == 1 and reply["result"]["serverInfo"]["name"] == "polylogue", reply

            request = {"version": 2, "type": "call", "operation": "internal conversations",
                       "arguments": {"provider": "chatgpt", "ids": ["not-captured"]},
                       "request_id": "package-smoke"}
            encoded = json.dumps(request).encode()
            wire = struct.pack("=I", len(encoded)) + encoded
            host = subprocess.run(command + ["chrome-extension://abcdefghijklmnopabcdefghijklmnop/"],
                                  env=env, input=wire, check=True, capture_output=True, timeout=30)
            assert len(host.stdout) >= 4, host.stderr
            size = struct.unpack("=I", host.stdout[:4])[0]
            assert len(host.stdout) == size + 4, host.stdout
            reply = json.loads(host.stdout[4:])
            assert reply["version"] == 2 and reply["type"] == "answer", reply
            answer = reply["answer"]
            assert answer["outcome"] == "ok", answer
            assert answer["value"] == {"provider": "chatgpt", "conversations": [{
                "id": "not-captured", "session": "chatgpt:not-captured", "messages": None,
                "downloading": None, "files_missing": None, "last_captured_at": None}]}, answer
        finally:
            daemon.terminate()
            try:
                daemon.wait(timeout=30)
            except subprocess.TimeoutExpired as error:
                daemon.kill()
                daemon.wait()
                raise AssertionError("the owned daemon did not stop") from error
