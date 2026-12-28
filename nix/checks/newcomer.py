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
def changed(before):
    """The paths whose bytes differ from `before`: a preview writes none."""
    after = files(home)
    return sorted(str(path) for path in before.keys() | after.keys() if before.get(path) != after.get(path))


for line in started:
    if line == "polylogue install claude-code":
        before = files(home)
        preview = json.loads(run("polylogue --json install claude-code --dry-run"))
        assert not changed(before), ("the preview wrote", changed(before))
    before = files(home)
    run(line)
    if "--dry-run" in line:
        assert not changed(before), ("the preview wrote", line, changed(before))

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
# Each of the ten steps is `## title`, its description and its command line;
# a step's output can print further command lines (a continuation), which a
# newcomer may run too.
steps = re.findall(r"^## .+\n\n.+\n\n(polylogue .+)\n\n", transcript, re.M)
assert len(steps) == 10, transcript
printed = [line for line in transcript.splitlines() if line.startswith("polylogue ")]
assert set(steps) <= set(printed), (steps, printed)
selected = f"polylogue --archive {shlex.quote(str(archive))} "
daemon = subprocess.Popen(shlex.split(selected) + ["--listen", "off", "daemon", "--no-sources"],
                          env=env, cwd=tour, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    deadline = time.monotonic() + 60
    while True:
        # A status names work still to do and exits 0, but a read over it
        # is degraded: the lines below need a daemon with nothing to do.
        status = subprocess.run(shlex.split(selected) + ["--json", "status"], env=env,
                                capture_output=True, text=True)
        if status.returncode == 0 and json.loads(status.stdout)["value"]["caught_up"]:
            break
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
# unit names a Cargo install; without one, the package's binary stands there.
cargo = home / ".cargo/bin"
cargo.mkdir(parents=True, exist_ok=True)
if not (cargo / "polylogue").exists():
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
assert answer["outcome"] == "ok" and answer["value"]["caught_up"], answer
pid = run("systemctl --user show --value --property=MainPID polylogue.service").strip()
assert answer["value"]["pid"] == int(pid), (answer, pid)
