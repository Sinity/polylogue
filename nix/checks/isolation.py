"""Exercise sourced capture with and without the synthetic account's home."""

import argparse
import json
import os
from pathlib import Path
import pwd
import shutil
import subprocess
import tempfile
from uuid import UUID


def capture(binary, root, account_home=None):
    directories = {
        "HOME": root / "home",
        "XDG_CONFIG_HOME": root / "config",
        "XDG_DATA_HOME": root / "data",
        "XDG_STATE_HOME": root / "state",
        "XDG_CACHE_HOME": root / "cache",
        "XDG_RUNTIME_DIR": root / "runtime",
        "TMPDIR": root / "tmp",
    }
    for path in directories.values():
        path.mkdir(parents=True, mode=0o700)
    if account_home is not None:
        directories["HOME"] = account_home
    result = subprocess.run(
        [str(binary), "--archive", str(root / "archive"), "--listen", "off",
         "--json", "daemon", "--until-idle"],
        env=directories, cwd=root, text=True, capture_output=True, timeout=60,
    )
    assert result.returncode == 0, result
    work = json.loads(result.stdout)["work"]
    assert work["full_scans"] > 0 and not work["errors"] and not work["unreadable_roots"], work
    return work


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("disposable_home", type=Path, help="the test account's passwd home")
    parser.add_argument("fixture", type=Path, help="a synthetic Claude Code session JSONL")
    args = parser.parse_args()
    uid = os.getuid()
    account_home = Path(pwd.getpwuid(uid).pw_dir)
    if uid == 0 or uid != os.geteuid() or args.disposable_home != account_home:
        parser.error("run as the disposable non-root account and name its passwd home")

    binary = args.binary.resolve(strict=True)
    with args.fixture.open(encoding="utf-8") as fixture:
        session_id = UUID(json.loads(fixture.readline())["sessionId"])
    claude = account_home / ".claude"
    # Refuse to reuse or remove an existing provider tree.
    claude.mkdir(mode=0o700)
    try:
        marker = claude / "projects" / "-morrow" / f"{session_id}.jsonl"
        marker.parent.mkdir(parents=True)
        shutil.copyfile(args.fixture, marker)

        with tempfile.TemporaryDirectory(prefix="polylogue-isolation-") as directory:
            root = Path(directory)
            isolated = capture(binary, root / "isolated")
            assert isolated["inputs_seen"] == isolated["inputs_changed"] == 0, isolated

            control = capture(binary, root / "control", account_home)
            assert control["inputs_changed"] == 1 and control["messages_written"] > 0, control
    finally:
        shutil.rmtree(claude)


if __name__ == "__main__":
    main()
