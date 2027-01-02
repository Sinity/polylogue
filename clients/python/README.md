# Python client

Install with `pip install ./clients/python`, beside an installed `polylogue`
CLI. The client needs only Python's standard library at runtime. It invokes
CLI JSON with an argument list. Generated continuation requests go to the CLI as JSON on standard input.

```python
from polylogue.client import Client, Refused

client = Client()  # Or Client("/path/to/archive", executable="/path/to/polylogue")
page = client.query("messages where parser", page_size=100)
rows = page.data["value"]["reply"]["rows"]
if page.data["value"]["reply"].get("next") is not None:
    following = client.query("messages where parser", cursor=page.data["value"]["reply"]["next"], page_size=100)

try:
    session = client.read("session:claude-code:example")
    report = session.json()["value"]["reply"]["steps"][0]
    page = report["outcome"]["reply"]["reply"]
    ready = page["document"]["footer"].get("next")
    if ready is not None:
        following = client.follow_read(ready)
except Refused as error:
    print(error.kind, error.answer.json())
```

`polylogue.models.Answer` is frozen, including its nested maps and lists.
`answer.json()` returns an independent plain JSON value. All fields, nulls,
integer precision and complete refusals survive. Regular calls keep the whole
shared `outcome`/`value` envelope. Empty and degraded answers keep their payloads;
refusals expose the complete error answer. Query cursors belong to query pages.
A listing is the `rows` reply with `kind: "listing"`.

A read page's next and previous calls are generated `rows` requests;
`client.follow_read(request)` passes one to `polylogue --json --request - --read-only`.
The CLI keeps the arguments, request ID, cursors, format and omitted or null
deadlines and budgets. It accepts finite reads and listings. Writes, actions,
waits, follows and streams are refused before connection, including in previews.
A different operation raises `ValueError`. A refused continuation raises
`Refused` with `returncode=None`. Other commands keep the process exit code.
Use `client.read(identity, page_tokens=600)` to choose the number of tokens transferred in one page.

`client.call(*arguments)` takes the same words as a CLI command, without
`polylogue --json`. It covers the other declared operations. A write is sent
once. For retries, give the same `--request-id` and identical arguments; the
client never invents a second write after a lost answer. An explicit archive is
passed as the CLI's `--archive` argument. For continuations only,
`Client(socket=...)` selects a socket directly. Both routes use the installed
CLI's protocol and the daemon's usual peer identity checks.
Relative paths are made absolute when `Client` is constructed; declared path
aliases are preserved, including short aliases used for Unix sockets. An
executable given as a path is made absolute too; a bare name is found on `PATH`.

## Reading a page and exporting a document

This example uses the first visible session in your archive. A normal read
returns one JSON answer. Use `client.read()` for a page or `client.call()`
to pass CLI options such as `--last`. A read with `--to` exports the document
and emits a stream of events. The example uses a temporary directory and
deletes the export when it exits.

```python
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from polylogue import Client

client = Client()
rows = client.query("sessions", page_size=1).json()["value"]["reply"]["rows"]
if not rows:
    raise SystemExit("No visible sessions")
target = "session:" + rows[0]["id"]

answer = client.call("--", target, "read", "--last", "2").json()
page = answer["value"]["reply"]["steps"][0]["outcome"]["reply"]["reply"]
print("Page items", len(page["document"]["items"]))

with TemporaryDirectory() as directory:
    path = Path(directory) / "reading.json"
    for event in client.stream("--", target, "read", "--to", str(path), "--format", "json"):
        if event["event"] == "written":
            print("Exported", event["data"]["value"]["written"])
    document = json.loads(path.read_bytes())
    print("Document items", len(document["items"]))
```

Consume the iterator to the end so the client can check the final answer
and process exit status. A `written` receipt covers one destination. Later
steps can still fail. Passing a normal page to `client.stream()` raises
`RuntimeError` without yielding events. The CLI has already run the command.
The client never retries it. A refusal before streaming raises `Refused`.

`client.stream(*arguments)` yields the CLI's finite line events as plain dicts with
`event` and `data` keys. Each requested read has its own `begin`, `record` and
`complete`; a file or directory delivery also emits a `written` receipt after its validated completion. `steps` carries typed step reports and undo lines once, and `answer`
ends the whole line. Only an outer error raises `Refused`, after delivery of
the events. Its `answer` retains any partial reports and undo information.
Preview advice does not turn a successful answer into a failure.
Editing a yielded event cannot change the final outcome or refusal. Closing either iterator terminates and reaps the CLI process.

## Following changes

```python
for line in client.feed(previous_position):
    record = line.data
    if record["type"] == "begin" and record["replacement"]:
        # The index was rebuilt (or this is the first read): its side comes
        # whole; the authored side continues from the position.
        clear_local_index_view()
    elif record["type"] == "change":
        apply_change(record["component"], record["change"])
    elif record["type"] == "complete":
        save_position(record["position"])
```

Save a position only after applying the earlier lines in that batch. An error
or interrupted iterator leaves the previous position in force; a new index
instance asks the consumer to replace its local view. Breaking out early
requires closing the iterator (for example with `contextlib.closing`).

Contract tests run through the repository's `check` operation: a real daemon
and CLI over a temporary archive are compared with the Python client.

`status` returns source coverage under `sources`. When `sources.walks.state` is `observed`, `sources.walks.machines` holds the per-machine walks and their root summaries. Call `client.call("status", "--details")` for pattern entries and unread field details. `client.call("status", "--log")` also includes grouped `slow_statements`; `--wait D --after-changes N` waits beyond an earlier reply's `changes` count.
