"""A newcomer's steps from docs/installing.md on a clean account: the lines
of "Getting started" and "Running the daemon without Nix", run as written,
then every line the demo printed against the demo archive, and a second
install that changes no byte."""
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

binary, guide = sys.argv[1], Path(sys.argv[2]).read_text()
home = Path(os.environ["HOME"])
env = dict(os.environ)


def section(title):
    """The text of one `## title` or `### title` section of the guide."""
    match = re.search(rf"^#+ {re.escape(title)}\n(.*?)(?=^#+ |\Z)", guide, re.S | re.M)
    assert match, title
    return match.group(1)


def blocks(text, language):
    return re.findall(rf"^```{language}\n(.*?)^```", text, re.S | re.M)


def lines(text):
    """The command lines of the `sh` blocks, without comments."""
    for block in blocks(text, "sh"):
        for line in block.splitlines():
            line = line.split("  #")[0].strip()
            if line and not line.startswith("#"):
                yield line


def run(line, **kwargs):
    result = subprocess.run(["bash", "-c", line], env=env, cwd=home, capture_output=True,
                            text=True, timeout=600, **kwargs)
    assert result.returncode == 0, (line, result.stdout, result.stderr)
    return result.stdout


def files(root, skip=()):
    """Every file under `root` with its bytes, except under `skip`."""
    return {
        path: path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file() and not any(part in skip for part in path.relative_to(root).parts)
    }


# Getting started, as written: the demo, the preview and the install.
started = list(lines(section("Getting started")))
assert any(line.startswith("polylogue demo ") for line in started), started
assert "polylogue install claude-code --dry-run" in started, started
before_install = files(home)
for line in started:
    if line == "polylogue install claude-code":
        preview = json.loads(run("polylogue --json install claude-code --dry-run"))
        assert files(home) == before_install, "the preview wrote"
    run(line)

# The preview named every file the install wrote, with its bytes, and the
# skill is the manual.
for file in preview["files"]:
    assert Path(file["path"]).read_text() == file["content"], file["path"]
skill = next(file["content"] for file in preview["files"] if file["role"] == "skill")
assert skill.endswith(run("polylogue help --all")), "skill_is_help_all"

# install_claude_code_is_idempotent: a second run changes no byte.
installed = files(home, skip={"morrow"})
run("polylogue install claude-code")
assert files(home, skip={"morrow"}) == installed, "install_claude_code_is_idempotent"

# newcomer_demo_lines_run: every line the demo printed exits 0 against the
# demo archive, through a daemon of its own.
demo = next(line for line in started if line.startswith("polylogue demo "))
tour = home / shlex.split(demo)[2].removeprefix("~/")
archive = tour / "archive"
transcript = (tour / "transcript.md").read_text()
printed = [line for line in transcript.splitlines() if line.startswith("polylogue ")]
assert len(printed) == 10, transcript
selected = f"polylogue --archive {shlex.quote(str(archive))} "
daemon = subprocess.Popen(shlex.split(selected) + ["--listen", "off", "daemon", "--no-sources"],
                          env=env, cwd=tour, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    deadline = time.monotonic() + 60
    while subprocess.run(shlex.split(selected) + ["status"], env=env,
                         capture_output=True).returncode != 0:
        assert daemon.poll() is None and time.monotonic() < deadline, "the demo daemon did not start"
        time.sleep(0.2)
    for line in printed:
        result = subprocess.run(["bash", "-c", selected + line.removeprefix("polylogue ")],
                                env=env, cwd=tour, capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, ("newcomer_demo_lines_run", line, result.stderr)
finally:
    daemon.terminate()
    daemon.wait(timeout=60)

# Running the daemon without Nix: the unit as printed, then its lines. The
# unit names a Cargo install; the guest has the package's binary there.
cargo = home / ".cargo/bin"
cargo.mkdir(parents=True, exist_ok=True)
(cargo / "polylogue").symlink_to(binary)
without_nix = section("Running the daemon without Nix")
unit = blocks(without_nix, "ini")
assert len(unit) == 1, without_nix
units = home / ".config/systemd/user"
units.mkdir(parents=True, exist_ok=True)
(units / "polylogue.service").write_text(unit[0])
for line in lines(without_nix):
    run(line)
answer = json.loads(run("polylogue --json status --wait 60s"))
assert answer["outcome"] == "ok", answer
pid = run("systemctl --user show --value --property=MainPID polylogue.service").strip()
assert answer["value"]["pid"] == int(pid), (answer, pid)
