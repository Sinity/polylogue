"""Python access through Polylogue's installed CLI."""

import json
import os
import subprocess
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path

from .models import Answer, _copy

__all__ = ["Client", "Refused"]

# The exit status the CLI gives each outcome that is not a refusal.
_EXIT_STATUS = {"ok": 0, "empty": 1, "degraded": 5}


class Refused(RuntimeError):
    """The complete refusal, including a corrected query when supplied."""

    def __init__(self, answer, returncode):
        self.answer = Answer(answer)
        self.returncode = returncode
        error = answer["error"]
        self.kind = error["kind"]
        super().__init__(error.get("message", str(answer)))


def _checked(answer, code, *, continuation=False):
    """Only the outer answer decides the outcome, including partial failures."""
    outcome = answer.get("outcome") if isinstance(answer, dict) else None
    if outcome == "error" and isinstance(answer.get("error"), dict):
        if code == 0:
            raise RuntimeError("Polylogue returned an error with a successful exit status")
        raise Refused(answer, None if continuation else code)
    if outcome not in _EXIT_STATUS:
        raise RuntimeError("Polylogue returned an invalid shared answer")
    if code != _EXIT_STATUS[outcome]:
        raise RuntimeError(f"Polylogue's {outcome} answer disagrees with exit {code}")


@contextmanager
def _streaming(arguments):
    """Popen closes stdout and reaps on exit. Stop a producer left mid-stream."""
    with subprocess.Popen(arguments, stdout=subprocess.PIPE) as process:
        try:
            yield process
        except BaseException:
            # Includes GeneratorExit when the caller closes the iterator.
            if process.poll() is None:
                process.terminate()
            raise


def _absolute(path):
    return str(Path(path).expanduser().absolute())


class Client:
    """Use the installed CLI; an explicit archive is passed only to its process.

    Writes are never retried here. A caller that retries a write must keep its
    request ID and pass it again through the declared command's arguments.
    """

    def __init__(self, archive=None, *, executable="polylogue", socket=None):
        # A path is fixed now, so a later change of directory changes nothing;
        # aliases are kept. A bare program name is still found on PATH.
        executable = os.fspath(executable)
        self.executable = _absolute(executable) if os.sep in executable else executable
        self.archive = None if archive is None else _absolute(archive)
        # Only read continuations can select an explicit socket.
        self.socket = None if socket is None else _absolute(socket)

    def _arguments(self, *arguments):
        command = [self.executable]
        if self.archive is not None:
            command.extend(["--archive", self.archive])
        return [*command, *arguments]

    def call(self, *arguments):
        """One declared command, with the same arguments and answer as CLI JSON."""
        return self._call(arguments)

    def _call(self, arguments, *, payload=None):
        result = subprocess.run(
            self._arguments("--json", *arguments), input=payload,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
        )
        try:
            answer = json.loads(result.stdout)
        except (ValueError, UnicodeDecodeError) as error:
            said = result.stderr.decode("utf-8", "replace").strip()
            raise RuntimeError(
                f"Polylogue returned no JSON answer (exit {result.returncode})"
                + (f": {said}" if said else "")
            ) from error
        _checked(answer, result.returncode, continuation=payload is not None)
        return Answer(answer)

    def stream(self, *arguments):
        """Yield the finite line events, as plain dicts, through the final answer.

        Use call() or read() for a page. A file export with read --to
        streams events. The command runs once, even on a mode mismatch.
        Each read completes independently. The final answer ends the line;
        failures retain their earlier step reports and undo lines.
        Closing the iterator terminates and reaps the child process.
        """
        final = None
        started = False
        with _streaming(self._arguments("--json", *arguments)) as process:
            for line in process.stdout:
                if final is not None:
                    raise RuntimeError("Polylogue emitted an event after its final answer")
                event = json.loads(line)
                if not isinstance(event, dict):
                    raise RuntimeError("Polylogue returned an invalid line event")
                if "event" not in event:
                    if started:
                        raise RuntimeError("Polylogue returned an unframed answer mid-stream")
                    # An ordinary answer can also be a pre-stream refusal.
                    # Check the exit status before diagnosing a mode mismatch.
                    final = event
                    continue
                started = True
                if event["event"] == "answer":
                    # Callers may edit the yielded event before resuming.
                    final = _copy(event["data"])
                yield event
        if final is None:
            raise RuntimeError("Polylogue's line stopped before its final answer")
        _checked(final, process.returncode)
        if not started:
            raise RuntimeError(
                "Polylogue already ran this command and returned one JSON answer. "
                "Use client.call() or client.read() for pages and client.stream() "
                "for streaming commands such as read --to."
            )

    def status(self):
        return self.call("status")

    def query(self, text, *, cursor=None, page_size=None):
        arguments = ["--", text]
        if page_size is not None:
            arguments.extend(["--page-size", str(page_size)])
        if cursor is not None:
            arguments.extend(["--cursor", cursor])
        return self.call(*arguments)

    def read(self, identity, *, view="transcript", page_tokens=None):
        arguments = ["--", identity, "read", "--view", view]
        if page_tokens is not None:
            arguments.extend(["--budget", str(page_tokens)])
        return self.call(*arguments)

    def follow_read(self, request):
        """Run one finite read-only rows envelope through the installed CLI."""
        if not isinstance(request, Mapping) or request.get("operation") != "rows":
            raise ValueError("a read follow-up must be a rows request")
        arguments = ["--request", "-", "--read-only"]
        if self.socket is not None:
            arguments.extend(["--socket", self.socket])
        payload = json.dumps(_copy(request), ensure_ascii=False, allow_nan=False).encode("utf-8")
        return self._call(arguments, payload=payload)

    def feed(self, after=None):
        """Yield a finite feed. Save only the position on its completion line.

        The CLI validates framing and counts before forwarding completion.
        Closing the iterator early terminates and reaps the child process.
        """
        arguments = self._arguments("dev", "feed")
        if after is not None:
            arguments.extend(["--after", after])
        refusal = None
        with _streaming(arguments) as process:
            for line in process.stdout:
                if refusal is not None:
                    raise RuntimeError("Polylogue emitted a feed record after its refusal")
                answer = json.loads(line)
                if answer.get("outcome") == "error":
                    refusal = answer
                else:
                    yield Answer(answer)
        if refusal is not None:
            _checked(refusal, process.returncode)
        if process.returncode:
            raise RuntimeError(f"Polylogue's change feed failed (exit {process.returncode})")
