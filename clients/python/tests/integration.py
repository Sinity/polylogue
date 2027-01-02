"""Public client contracts against a real synthetic daemon, started by e2e."""

import base64
import json
import os
import socket
import subprocess
import sys
import threading
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

from polylogue.models import Answer
from polylogue.client import Client, Refused

ARCHIVE, EXECUTABLE = sys.argv[1:3]
del sys.argv[1:3]

PYTHON_SESSION = "session:claude-code:python"
PYTHON_TEXT = "a synthetic Python client session"


def text_items(items):
    return [item["kind"]["text"] for item in items if item["kind"]["kind"] == "text"]


def read_page(answer):
    return answer["value"]["reply"]["steps"][0]["outcome"]["reply"]["reply"]


def attachment_bytes(answer):
    return read_page(answer)["content_base64"]


class ClientTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.capture = Path(directory.name) / "answer.json"
        self.arguments = Path(directory.name) / "arguments.json"
        proxy = Path(directory.name) / "polylogue"
        proxy.write_text(
            "#!/usr/bin/env python3\n"
            "import json, subprocess, sys\nfrom pathlib import Path\n"
            f"Path({str(self.arguments)!r}).write_text(json.dumps(sys.argv[1:]))\n"
            f"result = subprocess.run([{EXECUTABLE!r}, *sys.argv[1:]], capture_output=True)\n"
            f"Path({str(self.capture)!r}).write_bytes(result.stdout)\n"
            "sys.stdout.buffer.write(result.stdout)\n"
            "sys.stderr.buffer.write(result.stderr)\n"
            "raise SystemExit(result.returncode)\n"
        )
        proxy.chmod(0o700)
        self.archive_alias = Path(directory.name) / "a"
        self.archive_alias.symlink_to(Path(ARCHIVE), target_is_directory=True)
        self.client = Client(self.archive_alias, executable=proxy)
        self.direct = Client(self.archive_alias, executable=EXECUTABLE)
        self.assertEqual(self.client.archive, str(self.archive_alias.absolute()))

    def checked(self, call):
        answer = call().json()
        # Compare the complete output of this very execution, including its
        # own captured clock, saved Run identity and observed archive position.
        self.assertEqual(answer, json.loads(self.capture.read_bytes()))
        self.assertEqual(json.loads(self.arguments.read_text())[:2], ["--archive", str(self.archive_alias.absolute())])
        return answer

    def checked_follow(self, request):
        # Record CLI output, without interposing a different socket peer.
        try:
            answer = self.client.follow_read(request).json()
        except Refused as error:
            self.assertEqual(error.answer.json(), json.loads(self.capture.read_bytes()))
            raise
        self.assertEqual(answer, json.loads(self.capture.read_bytes()))
        self.assertEqual(json.loads(self.arguments.read_text())[2:],
                         ["--json", "--request", "-", "--read-only"])
        return answer

    def test_relative_paths_are_fixed_when_the_client_is_made(self):
        here = Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                client = Client("archive", executable="./bin/polylogue", socket="s.sock")
            finally:
                os.chdir(here)
            self.assertEqual(client.socket, str(Path(directory).absolute() / "s.sock"))
            self.assertEqual(client.executable, str(Path(directory).absolute() / "bin" / "polylogue"))
            self.assertEqual(client.archive, str(Path(directory).absolute() / "archive"))
        self.assertEqual(Client(executable="polylogue").executable, "polylogue")

    def test_ready_envelopes_reach_the_explicit_socket_without_rewriting_options(self):
        protocol = self.direct.status().json()["value"]["version"]["protocol"]
        request = {
            "operation": "rows", "request_id": "fb419d18-41fd-434b-89bf-d0d27f140a7d",
            "cursor": "outer",
            "arguments": {
                "selection": "sessions\nread --help " + "λ" * 131072,
                "page_size": 2**64 - 1,
                "steps": [{"verb": "read", "budget": 600, "cursor": "inner"}],
            },
        }
        answer = {"outcome": "ok", "value": {"kind": "listing", "reply": {"rows": []}}}
        with tempfile.TemporaryDirectory() as directory, socket.socket(socket.AF_UNIX) as listener:
            target = str(Path(directory) / "chosen.sock")
            listener.bind(target)
            listener.listen()
            listener.settimeout(10)
            client = Client(self.archive_alias, executable=EXECUTABLE, socket=target)
            for options in [{}, {"deadline": None, "budget_tokens": None},
                            {"deadline": 30000, "budget_tokens": 17, "format": "json"}]:
                original = {**request, **options}
                observed = []
                def serve():
                    with listener.accept()[0] as connection:
                        with connection.makefile("rb") as incoming:
                            observed.append(json.loads(incoming.readline()))
                        connection.sendall(b"id: reply-one\nevent: answer\ndata: " + json.dumps(answer).encode() + b"\n\n")
                        connection.settimeout(10)
                        observed.append(connection.recv(1))
                worker = threading.Thread(target=serve, daemon=True)
                worker.start()
                self.assertEqual(client.follow_read(Answer(original).data).json(), answer)
                worker.join(10)
                self.assertFalse(worker.is_alive())
                wire, acknowledgement = observed
                self.assertEqual(acknowledgement, b"", "piped answers are not displays")
                self.assertEqual(wire.pop("protocol"), protocol)
                self.assertIsInstance(wire.pop("caller"), dict)
                wire.pop("revision", None)
                self.assertEqual(wire, original)

    def test_ready_admission_precedes_connection_on_both_routes(self):
        request = {"operation": "rows", "arguments": {}, "request_id": "mcp-derived:test"}
        for invalid in [None, [], {}, {"operation": "set"}]:
            with self.assertRaises(ValueError):
                self.direct.follow_read(invalid)
        # Both endpoints are absent. Connecting before admission would
        # report not_running instead of a request error.
        with tempfile.TemporaryDirectory() as directory:
            for path in [None, Path(directory) / "absent.sock"]:
                client = Client(directory, executable=EXECUTABLE, socket=path)
                with self.assertRaises(Refused) as down:
                    client.follow_read(request)
                self.assertEqual(down.exception.answer.data["error"]["code"], "not_running")
                self.assertIsNone(down.exception.returncode)
                for fields in [
                    {"request_id": ""}, {"caller": {}}, {"protocol": "other"},
                    {"parent_deadline_ms": 1}, {"revision": "other"}, {"fresh": True},
                    {"arguments": {"wait": "1s"}},
                    {"arguments": {"steps": [{"verb": "read", "follow": True}]}},
                    {"arguments": {"steps": [{"verb": "read", "delivery": "stream"}]}},
                    {"arguments": {"steps": [{"verb": "read", "delivery": "bundle"}]}},
                    {"arguments": {"dry_run": True, "steps": [{"verb": "send", "text": "preview"}]}},
                    {"arguments": {"steps": [{"verb": "read"}, {"verb": "note", "text": "write"}]}},
                ]:
                    with self.subTest(fields=fields, socket=path), self.assertRaises(Refused) as refused:
                        client.follow_read({**request, **fields})
                    self.assertEqual(refused.exception.kind, "bad_request")
                    self.assertIsNone(refused.exception.returncode)

    def test_stdin_is_one_envelope_and_row_local_request_is_still_arguments(self):
        raw = b'{"operation":"rows","arguments":{},"request_id":"one"}'
        result = subprocess.run(self.direct._arguments("--request", "-", "--json"),
                                input=raw + b"\n{}", capture_output=True)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(json.loads(result.stdout)["error"]["kind"], "bad_request")
        status = self.direct.call("status", "--request", "{}")
        self.assertIn("version", status.data["value"])

    def test_read_page_is_not_an_event_stream(self):
        words = ("--", PYTHON_SESSION, "read", "--last", "1")
        page = self.checked(lambda: self.client.call(*words))
        self.assertEqual(text_items(read_page(page)["document"]["items"]), [PYTHON_TEXT])
        with self.assertRaisesRegex(RuntimeError, r"client\.call.*client\.read.*read --to"):
            next(self.client.stream(*words))
        self.assertEqual(json.loads(self.capture.read_bytes())["outcome"], "ok")

        with self.assertRaises(Refused) as refused:
            next(self.client.stream("--", "session:claude-code:missing", "read"))
        self.assertEqual(refused.exception.kind, "not_found")
        self.assertEqual(refused.exception.answer.json(), json.loads(self.capture.read_bytes()))

    def test_read_to_stream_reports_the_written_file_before_the_final_answer(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reading.json"
            events = list(self.direct.stream(
                "--", PYTHON_SESSION, "read", "--to", str(path), "--format", "json"))
            self.assertEqual(text_items(json.loads(path.read_bytes())["items"]), [PYTHON_TEXT])
            names = [event["event"] for event in events]
            self.assertEqual([name for name in names if name != "record" and name != "steps"],
                             ["begin", "complete", "written", "answer"])
            self.assertIn("record", names)
            self.assertEqual(events[names.index("written")]["data"]["value"]["written"], str(path))
            self.assertEqual(events[-1]["data"]["outcome"], "ok")

    def test_ready_stream_finishes_once(self):
        request = {"operation": "rows", "request_id": "stream-ready",
                   "arguments": {"selection": PYTHON_SESSION,
                                 "steps": [{"verb": "read", "delivery": "stream", "format": "json"}]}}
        events = list(self.direct.stream("--request=" + json.dumps(request)))
        names = [event["event"] for event in events]
        self.assertEqual(names.count("complete"), 1)
        self.assertEqual(names.count("answer"), 1)
        self.assertEqual(names[-1], "answer")

    def test_outer_failure_retains_partial_answer_and_only_the_terminal_event_decides(self):
        refusal = {"kind": "bad_request", "message": "failed step"}
        reports = {"kind": "steps", "reply": {"steps": [
            {"outcome": {"status": "done", "undo": ["undo one"]}},
            {"outcome": {"status": "failed", "error": refusal}},
            {"outcome": {"status": "not_run"}},
        ]}}
        partial = {"outcome": "error", "error": refusal, "value": reports, "notes": ["retained"]}
        prefix = {"event": "steps", "data": {"outcome": "ok", "value": reports}}
        preview = {"outcome": "ok", "value": {"kind": "steps", "reply": {"steps": [
            {"outcome": {"status": "would_do", "refusal": refusal}}
        ]}}}
        with tempfile.TemporaryDirectory() as directory:
            fake = Path(directory) / "polylogue"
            client = Client(directory, executable=fake)
            def reply(*lines, code):
                fake.write_text("#!/usr/bin/env python3\n" + "".join(
                    f"print({json.dumps(line)!r})\n" for line in lines) + f"raise SystemExit({code})\n")
                fake.chmod(0o700)
            reply(prefix, code=0)
            with self.assertRaisesRegex(RuntimeError, "before its final answer"):
                list(client.stream())
            reply(prefix, preview, code=0)
            with self.assertRaisesRegex(RuntimeError, "unframed answer"):
                list(client.stream())
            reply(partial, code=2)
            with self.assertRaises(Refused) as caught:
                client.follow_read({"operation": "rows"})
            self.assertEqual(caught.exception.answer.json(), partial)
            self.assertIsNone(caught.exception.returncode)
            with self.assertRaises(Refused) as caught:
                list(client.stream())
            self.assertEqual(caught.exception.returncode, 2)
            for answer, code in [(partial, 2), (preview, 0)]:
                terminal = {"event": "answer", "data": answer}
                reply(prefix, terminal, code=code)
                events = client.stream()
                self.assertEqual(next(events), prefix)
                delivered = next(events)
                self.assertEqual(delivered, terminal)
                delivered["data"].clear()
                if code:
                    with self.assertRaises(Refused) as caught:
                        next(events)
                    self.assertEqual(caught.exception.answer.json(), partial)
                    self.assertEqual(caught.exception.returncode, 2)
                else:
                    self.assertEqual(list(events), [])

    def test_closing_either_iterator_reaps_a_producer_still_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            fake = Path(directory) / "polylogue"
            fake.write_text(
                "#!/usr/bin/env python3\n"
                "import json, os, time\n"
                "print(json.dumps(dict(event='record', data=os.getpid())), flush=True)\n"
                "time.sleep(10)\n"
            )
            fake.chmod(0o700)
            client = Client(directory, executable=fake)
            for events in [client.stream(), client.feed()]:
                event = next(events)
                pid = (event.json() if isinstance(event, Answer) else event)["data"]
                events.close()
                with self.assertRaises(ChildProcessError):
                    os.waitpid(pid, os.WNOHANG)

    def test_a_feed_refusal_ends_the_stream(self):
        with tempfile.TemporaryDirectory() as directory:
            fake = Path(directory) / "polylogue"
            fake.write_text(
                "#!/usr/bin/env python3\n"
                "import json\n"
                "print(json.dumps(dict(outcome='error', error=dict(kind='bad_request'))))\n"
                "print(json.dumps(dict(type='complete')))\n"
                "raise SystemExit(2)\n"
            )
            fake.chmod(0o700)
            with self.assertRaisesRegex(RuntimeError, "after its refusal"):
                list(Client(directory, executable=fake).feed())

    def test_declared_archive_alias_is_preserved_for_calls_and_feeds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / ("long-archive-target-" * 8)
            target.mkdir()
            alias = root / "short"
            alias.symlink_to(target, target_is_directory=True)
            client = Client(alias, executable=EXECUTABLE)
            declared = str(alias.absolute())
            self.assertNotEqual(declared, str(alias.resolve()))
            self.assertEqual(client.archive, declared)
            self.assertEqual(client._arguments("status"), [EXECUTABLE, "--archive", declared, "status"])
            self.assertEqual(
                client._arguments("dev", "feed"),
                [EXECUTABLE, "--archive", declared, "dev", "feed"],
            )

    def test_ordered_line_stream_reads_every_step_and_finishes_once(self):
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first.json"
            second = Path(directory) / "second.json"
            events = list(self.direct.stream(
                "--request-id", "python-ordered", "--", PYTHON_SESSION,
                "note", "Python first line note",
                "read", "--to", str(first), "--format", "json",
                "tag", "python-later",
                "read", "--to", str(second), "--format", "json"))
            for path in [first, second]:
                document = json.loads(path.read_bytes())
                self.assertEqual(text_items(document["items"]), [PYTHON_TEXT])

        self.assertEqual([event["event"] for event in events].count("complete"),2)
        self.assertEqual(events[-1]["event"],"answer")
        reports = [report for event in events if event["event"] in {"steps","answer"}
            for report in event["data"]["value"]["reply"]["steps"]]
        self.assertEqual([report["verb"] for report in reports],["note","read","tag","read"])
        self.assertEqual([report["request_id"] for report in reports],
            ["python-ordered-1","python-ordered-2","python-ordered-3","python-ordered-4"])

    def test_query_and_read_match_cli_json(self):
        query = self.checked(lambda: self.client.query("sessions"))
        self.assertEqual(query["outcome"], "ok")
        self.assertEqual(
            sorted(row["id"] for row in query["value"]["reply"]["rows"]),
            ["claude-code:python", "claude-code:python-image", "claude-code:python-pages"],
        )
        read = self.checked(lambda: self.client.read(PYTHON_SESSION))
        self.assertEqual(read["outcome"], "ok")
        self.assertTrue(read_page(read)["document"]["items"])
        self.assertIn("read_position", read_page(read)["snapshot"])
        self.assertEqual(text_items(read_page(read)["document"]["items"]), [PYTHON_TEXT])

    def test_generated_read_calls_continue_without_losing_their_envelope(self):
        target = "session:claude-code:python-pages"
        whole = read_page(self.direct.call(target, "read", "--budget", "100000").json())["document"]["items"]
        answer = self.checked(lambda: self.client.read(target, page_tokens=600))
        snapshot = read_page(answer)["snapshot"]
        complete, partial, seen_calls = [], {}, set()
        count = 0
        while True:
            page = read_page(answer)
            # Every executed page writes its own run, which records when it
            # ran and the archive files' commits its run rows advanced;
            # everything else continues the first page's question and index
            # read position (docs/query.md, Runs and Paging).
            ran = dict(page["snapshot"])
            first = dict(snapshot)
            self.assertIsInstance(ran.pop("ran_at"), str)
            first.pop("ran_at")
            ran["read_position"], first["read_position"] = dict(ran["read_position"]), dict(first["read_position"])
            for part in ("inputs", "authored", "queries"):
                self.assertGreaterEqual(ran["read_position"].pop(part), first["read_position"].pop(part))
            self.assertEqual(ran, first)
            for read_item in page["document"]["items"]:
                item = read_item["kind"]
                if item["kind"] not in ("fragment", "text_piece"):
                    self.assertNotIn(read_item, complete)
                    complete.append(read_item)
                    continue
                position = item["position"]
                # The row counts from each page's first.
                key = json.dumps([position["selection"]["record"], position["item"], position["item_hash"]], sort_keys=True)
                text, length = partial.get(key, ("", 0))
                self.assertEqual(position["character"], length)
                self.assertEqual(item["until"] - length, len(item["text"]))
                text += item["text"]
                self.assertLessEqual(item["until"], item["total"])
                if item["until"] == item["total"]:
                    # A text piece joins to the text of an item with the
                    # piece's source; a fragment to the item's JSON encoding.
                    decoded = ({"source": read_item["source"], "kind": {"kind": "text", "text": text}}
                        if item["kind"] == "text_piece" else json.loads(text))
                    self.assertNotIn(decoded, complete)
                    complete.append(decoded)
                    partial.pop(key, None)
                else:
                    partial[key] = (text, item["until"])
            ready = page["document"]["footer"].get("next")
            if ready is None:
                break
            cursor = ready["arguments"]["steps"][0]["cursor"]
            self.assertNotIn(cursor, seen_calls)
            seen_calls.add(cursor)
            answer = self.checked_follow(ready)
            self.assertEqual(ready["operation"], "rows")
            self.assertNotIn("deadline", ready)
            self.assertNotIn("budget_tokens", ready)
            count += 1
            self.assertLess(count, 100)
        self.assertGreater(count, 0)
        self.assertFalse(partial)
        self.assertEqual(complete, whole)
        self.assertEqual(text_items(complete), ["Python λ🙂 continuation. " * 300])

    def test_read_follow_ups_preserve_nulls_and_previous_pages(self):
        first = read_page(self.direct.call("session:claude-code:python-pages", "read", "--budget", "600", "--deadline", "none").json())
        next_request = first["document"]["footer"]["next"]
        self.assertIsNone(next_request["deadline"])
        second = read_page(self.checked_follow(next_request))
        previous = second["document"]["footer"]["previous"]
        restored = read_page(self.checked_follow(previous))
        self.assertEqual(restored["document"]["items"], first["document"]["items"])
        # The request budget belongs to the listing; the read step's own
        # budget and cursor remain unchanged.
        for budget in [None, 37]:
            request = {**next_request, "budget_tokens": budget}
            followed = read_page(self.checked_follow(request))
            self.assertEqual(followed["document"]["items"], second["document"]["items"])
            self.assertEqual(request["arguments"]["steps"][0]["budget"], 600)

    def test_rows_follow_up_preserves_the_listing_request(self):
        request = {"operation": "rows", "arguments": {"selection": "sessions", "page_size": 1},
                   "request_id": "python-rows-follow", "deadline": None}
        answer = self.checked_follow(request)
        self.assertEqual(answer["value"]["kind"], "listing")
        self.assertEqual(len(answer["value"]["reply"]["rows"]), 1)

    def test_generated_attachment_action_and_unsupported_operations(self):
        page = read_page(self.direct.read("session:claude-code:python-image").json())
        attachment = next(item["kind"] for item in page["document"]["items"]
                          if item["kind"]["kind"] == "attachment")
        request = attachment["open"]
        self.assertEqual(request["operation"], "rows")
        self.assertTrue(request["arguments"]["selection"].startswith("attachment:"))
        answer = self.checked_follow(request)
        self.assertEqual(base64.b64decode(attachment_bytes(answer)), b"synthetic Python attachment")
        for operation in ["query", "set"]:
            with self.assertRaises(ValueError):
                self.client.follow_read({**request, "operation": operation})
        with self.assertRaises(Refused) as raised:
            self.checked_follow({**request, "fresh": True})
        self.assertEqual(raised.exception.kind, "bad_request")
        self.assertIsNone(raised.exception.returncode)
        formatted = self.checked_follow({**request, "format": "json"})
        self.assertEqual(base64.b64decode(attachment_bytes(formatted)), b"synthetic Python attachment")

    def test_command_and_selection_refusals_are_typed(self):
        for words, kind in [
            (("status", "--misspelt"), "bad_request"),
            (("messages where invalid:x", "--explain"), "unknown_field"),
        ]:
            with self.assertRaises(Refused) as raised:
                self.client.call(*words)
            self.assertEqual(raised.exception.kind, kind)
            self.assertEqual(raised.exception.returncode, 2)
        self.assertIn("entries", self.client.call("help", "rows").data["value"])

    def test_refusals_keep_the_whole_answer(self):
        with self.assertRaises(Refused) as raised:
            self.client.read("session:claude-code:missing")
        self.assertEqual(raised.exception.kind, "not_found")
        self.assertEqual(raised.exception.answer.json(), json.loads(self.capture.read_bytes()))

    def test_error_answer_with_a_successful_exit_status_is_a_protocol_error(self):
        with tempfile.TemporaryDirectory() as directory:
            fake = Path(directory) / "polylogue"
            fake.write_text(
                "#!/bin/sh\n"
                """echo '{"outcome":"error","error":{"kind":"bad_request","message":"no"}}'\n"""
            )
            fake.chmod(0o700)
            client = Client(directory, executable=fake)
            with self.assertRaises(RuntimeError) as raised:
                client.status()
            self.assertNotIsInstance(raised.exception, Refused)
            with self.assertRaises(RuntimeError) as raised:
                list(client.stream("status"))
            self.assertNotIsInstance(raised.exception, Refused)
            with self.assertRaises(RuntimeError) as raised:
                list(client.feed())
            self.assertNotIsInstance(raised.exception, Refused)

    def test_empty_answers_keep_their_payload_and_exit_contract(self):
        answer = self.checked(lambda: self.client.query('sessions where repo:"python-missing"'))
        self.assertEqual(answer["outcome"], "empty")
        self.assertEqual(answer["value"]["reply"]["rows"], [])

    def test_answers_are_frozen_without_changing_json_values(self):
        value = {"unknown": None, "zero": 0, "id": "a:b:c", "large": 2**62, "rows": [{"x": "ż"}]}
        answer = Answer(value)
        value["rows"][0]["x"] = "changed"
        self.assertEqual(answer.data["rows"][0]["x"], "ż")
        with self.assertRaises(TypeError):
            answer.data["rows"][0]["x"] = "changed"
        with self.assertRaises(FrozenInstanceError):
            answer.data = None
        self.assertEqual(hash(answer), hash(Answer(answer.json())))
        self.assertEqual({answer: 1}[Answer(answer.json())], 1)
        copy = answer.json()
        self.assertIsNone(copy["unknown"])
        self.assertEqual(copy["large"], 2**62)
        copy["rows"].clear()
        self.assertEqual(len(answer.data["rows"]), 1)

    def test_resent_write_is_idempotent(self):
        arguments = ("set", "notice.interrupts_per_hour", "9", "--request-id", "python-write")
        first = self.checked(lambda: self.client.call(*arguments))["value"]
        request = {"operation": "set", "request_id": "python-write", "format": "json",
                   "arguments": {"key": "notice.interrupts_per_hour", "value": "9"}}
        again = self.checked(lambda: self.client.call("--request", json.dumps(request)))["value"]
        self.assertEqual(first["id"], again["id"])
        self.assertFalse(first["repeat"])
        self.assertTrue(again["repeat"])
        current = self.checked(lambda: self.client.call("set", "notice.interrupts_per_hour"))["value"]
        self.assertEqual(current["value"], {"type": "interrupt_budget", "value": 9})
        self.assertEqual(first["id"], "python-write")
        self.assertEqual(current["authored"]["reference"], "annotation:python-write@python-write")

    def test_change_feed_can_continue_from_its_completion(self):
        first = [line.json() for line in self.direct.feed()]
        self.assertEqual(first[0]["type"], "begin")
        self.assertEqual(first[-1]["type"], "complete")
        self.assertTrue(first[-1]["replacement"])
        following = [line.json() for line in self.direct.feed(first[-1]["position"])]
        self.assertEqual(following[0]["position"], first[-1]["position"])
        self.assertEqual(following[-1]["type"], "complete")
        self.assertFalse(following[-1]["replacement"])
        index_instance = first[-1]["position"].split(":")[0]
        with self.assertRaises(Refused) as raised:
            ahead = ":".join(["9223372036854775807"] * 4)
            list(self.direct.feed(f"{index_instance}:{ahead}"))
        self.assertEqual(raised.exception.kind, "bad_request")


if __name__ == "__main__":
    unittest.main()
