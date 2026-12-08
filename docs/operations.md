# Operations

Running Polylogue: the daemon's lifetime, its idle and steady-state work, the halt state, latency classes and deadlines, the daemon's cache, `status` with its stages and time left, the check of every stored byte, notices, and the change feed. Setting up and keeping an archive (installing, configuration and `set`, `embed`, `demo`, deployment, upgrades, backup and restore) is [installing.md](installing.md).

Neighbouring facts live elsewhere: the durability order and pipeline are [architecture.md#durability](architecture.md#durability) and [architecture.md#pipeline](architecture.md#pipeline); the command forms and exit codes are [interfaces.md](interfaces.md#commands); the start screen is [terminal.md](terminal.md#the-start-screen); the schema tools are [archive.md#schema-tools](archive.md#schema-tools); Polylogue on Sinex is in [primary mode](primary-mode.md); the notice rule schema and its evaluator are common's [signals](https://github.com/Sinity/polylogue-sinex-common/blob/master/crates/signals/README.md); the web views of status, notices and settings are [web.md](web.md).

No command checks for a terminal or harness variables to decide whether it may run. Every authored write records its computed author ([annotations.md](annotations.md#authorship)), and commands show stored text as it is. See [rebuilding the index](installing.md#rebuilding-the-index) for replacing the installed index while the daemon serves.

## The daemon

Polylogue runs as one resident daemon per archive, `polylogue daemon [--until-idle] [--no-sources]`. The daemon is the only process that opens the archive; every client (CLI, MCP, hooks, the web UI, the browser host) is a thin client of its socket, for reads as well as writes. It exists so that Polylogue replies at interactive speed and so that what should be happening can be seen happening.

**Start.** `polylogue daemon` runs in the foreground under a service manager (a systemd user unit on Linux). In order, it:
1. raises the open-file limit;
2. takes the archive lock, an exclusive `flock` on `<archive>/lock` opened through the resolved directory path, and writes its pid into it; a second daemon on the same archive, by any path, exits 1 naming the pid of the daemon that has the lock;
3. reads `archive/archive.json` and opens `inputs.db`, `authored.db`, `queries.db` and `vectors.db`, adding to each the tables added since its format number, or refuses with exit 78 when a file is newer than this build or differs from every declared schema, naming the file and what differs; the refused file is left exactly as it was, and a home in an earlier layout is refused the same way ([archive.md#evolution](archive.md#evolution));
4. opens `index/index.db` at its saved commit numbers, emptying the table groups whose tables or rules changed, or creates the empty current index when there is none ([the index file](architecture.md#durability));
5. opens the newest segment at its last recorded blob, or stops when the segment holds more than an unfinished store past it ([restoring one archive file](#restoring-one-archive-file));
6. binds the socket, serves requests, then starts its work.

Format checks leave every archive file intact; the only changes an open makes to an archive file are declared additions.

**Readiness.** With `Type=notify` the daemon signals readiness once the socket responds to a liveness request, before catching up. The connection's thread responds without a reader or any cache, so a vector load or a full reader pool never delays readiness or the watchdog. Catching up is shown as work in `status`, never as unavailability.

**Stages.** Opening and stopping each run as named stages. Each stage's end is logged with its duration (`opening: starting the writer took 0.412 s`), and the service manager's status line names the stage in progress (`Opening: starting the writer`, `Stopping: engine drain`); while serving it reads `Serving`, followed by the headline of `status` while work runs or something needs attention. A stage still running after 10 s is logged every 10 s with what each busy thread is doing and the statements it has run for more than a second, which names what the stage waits on. While opening, the daemon extends the service manager's start timeout by 60 s every 10 s, so a long open never times out while the process reports, and one that stops reporting does. Every logged duration is in seconds with three decimals.

The daemon and hosted-session sockets appear at their public paths only after they listen. Clients waiting for archive opening observe socket publication and closure of the archive's writer lock, bounded by the caller's deadline. A failed open releases that wait even without a deadline. Hosted-session startup observes socket publication or child exit; its deadline stops the pending host's process group, and the same reaper owns the child through startup and the running session. These waits use filesystem and process notifications rather than timed connection retries.

**Stop.** On `SIGTERM` or `SIGINT` the daemon stops accepting connections, refuses new requests with `shutting_down` (a stream the stop cuts ends with that as its final answer), and makes its one stop request, which the archive it opened carries. Everything that reads or waits observes that request by how it is made, not by a check at each site:

- Every reader the store hands out checks it in its SQLite progress handler, so a read in progress (a client's, the loop's planning) ends within a thousand SQLite steps, and a wait for a reader slot or for the write lock wakes. A request's own cancellation (its client hanging up, its stream dropped) is a child of the stop request, so the stop also wakes the request's other waits: for room in the writer's queue, for the next commit, for a warm cache. A read the stop ended replies `shutting_down`.
- The loop and its shared parse pool workers run under the stop request, so the connections the store opens there observe it too, source files and stored bytes are read in 64 KiB parts with a check before each, and parsing stops between steps. A stopped parse makes no private reading visible, advances no checkpoint and records no failure; the source bytes it already prepared go through the writer and commit as usual. Queued jobs do not start, and a submitter waiting for room in the parse pool returns. The request wakes a loop waiting between passes.
- The summary worker and the search writer end after their transaction in progress. A parse of a stored chain, a replacement or an export delivery rolls back its unfinished index transaction, keeping earlier committed batches. A recorded parse refusal or failure still commits its diagnosis. Captures of new bytes and writes already handed to a writer finish and reply: the stop never withdraws a write its producer handed over.
- The signal worker joins the desktop worker. A receipt whose read is interrupted by the stop stays unacknowledged, so the desktop worker performs no further effect.

Running requests get 5 s from the stop request to end, one deadline shared by the socket's drain and the wait after the transports stop; the daemon stops without any that ignore their cancellation and logs how many it left. No step of the stop waits on a lock a request may hold: the HTTP drain clears the listener's record only when it is free, and says so when a request still holds it. It leaves committed SQLite write-ahead logs for the next open, records how the run ended and releases the lock. A second signal ends the process at once, which is safe because the next open continues from every state a crash can leave; it is logged with the stage it cut short. Committed progress stays; the next start continues parsing, session summaries and search from their commits. Target: a stop within 5 s. The stop's stages (see Stages above) are request intake, the socket, HTTP, running requests, each application worker, the engine and the writer.

**How each run ended:** `clean` (with the signal), `refused` (exit 78, with the reason), `failed` (with the error kind), or `unknown` (no record: killed or crashed). `status` shows it. An `unknown` end is never given a cause by closeness in time to another event.

A continuous application worker that ends unexpectedly fails the run after cleanup. The notices worker keeps genuine delivery failures through its join. The storage watcher stays subscribed through the writer drain, then exits with that daemon runtime. Checkpoint or delivery-record failures do not discard the existing state or bypass writer and archive-lock teardown.

Daemon and hosted-session messages carry service-journal priorities: errors for lost work or a stopped worker, warnings for work kept for retry or degraded operation, and information for lifecycle events and recovery. CLI and hook diagnostics remain plain text. A failed spool write logs once when it fails and once when it recovers. So does every failure a pass of the loop ends with: a file, location or step that failed is a warning naming it, with what ends the failure (`transient`, `content`, `request`, `environment`, `stored_data`, `bug`, `stopping`) and its code; a whole pass that failed is an error. The same subject failing again for the same cause and code is not logged again, whatever its message says, until a pass reads that file (or walks every source, or for a failed pass, completes) without meeting it; that clearing is logged once. A panic no request or parser catches is one error record naming its thread, with its location, and its backtrace on the journal lines after it.

**Liveness.** With `WatchdogSec`, the daemon sends a liveness request to its own socket on a timer, at half the watchdog period, and feeds the watchdog when the socket answers, so a process that no longer serves its own socket is restarted by the service manager. Slow or stuck work is not a liveness failure: it is reported as stalled, never restarted away, because a restart would hide the defect that caused it.

**Restart** continues from committed state; it does not rescan the archive, re-read tool databases or re-read history. Target: socket ready within 2 s of start.

**Imports while catch-up runs.** An import is stored as capture work beside catch-up and is never queued behind it. Its reply comes once its bytes are committed and it has waited up to `live_every` for their parse, with a position the client can wait on ([capture.md](capture.md#import)).

**Batch mode.** `polylogue daemon --until-idle` runs the same pipeline and exits when no unit has work, printing a summary (as JSON with `--json`) and exiting 0, or 1 when the loop or an import met an error: the imports it took and everything done added together (inputs seen and changed, bytes read and stored, messages written, sessions derived, unreadable roots and errors). "No work" means capture has nothing found or in flight, catch-up has nothing pending, no request is queued and no change waits from the watcher. Tests, benchmarks and the restore drill use it; it is not a second engine.

**Without sources.** `polylogue daemon --no-sources` reads none of its sources: no root is scanned or watched, no spool or tool database is read, no collector runs, no repository lookup is written and the live event writers (processes, harness registries, commits, Codex status) write nothing into the hook spool, so no input, observation or coverage is recorded from the machine. It parses and summarizes what the archive already stores (an index behind its archive catches up, a parser-version change re-parses) and serves every request, `import` included. A file that has gone from its location is not observed as gone, because nothing looked. With `--until-idle` it processes what is stored and exits. An archive that receives another archive's contents (`import`) is started this way, so that none of its locations is watched before the import, and the restore drill uses it to check a restored copy without touching the machine's live files.

**Exits:** 0 clean stop; 1 a run that failed, or the lock held; any other failure to start serving by its failure kind ([interfaces.md](interfaces.md#exit-codes)), 4 for an archive directory it cannot create or open; 74 storage failure (the disk failed a sync of an archive file; [storage failure](#storage-failure)); 78 refused archive (an archive file in another format, a home in an earlier layout, or a `sinex.toml` that cannot be read or asks for primary mode, which is not built in this version; an index never causes it). The service sets `RestartPreventExitStatus=74 78` and restarts after any other end with a growing delay (5 s, up to 5 min). A notification is sent after every end the service manager did not ask for, restarted or not, since no daemon is running to send a notice.

### Storage failure

Each writer of an archive file syncs its log after each commit ([architecture.md#durability](architecture.md#durability)). When that sync, or the sync a writer makes when it starts, fails, the daemon stops writing for the rest of the boot:

- **It stops.** The writer stops at once, so no request gets a reply after the failure, not even a retry that would find its rows already stored. The journal names the file and the operating system's error number (`storage I/O error syncing …/archive/authored.db-wal: … (errno 5); writing stopped for this boot`), and the daemon exits 74 however the run ends: a stop signal or an idle end that arrives with the failure still exits 74 and keeps the failure. The service does not restart it.
- **It stays stopped until the machine reboots.** The failure is kept in the archive's runtime directory with the boot's identifier, and a daemon started again in the same boot refuses with the same message and exit 74 (a machine without a boot identifier keeps nothing, and only the stopped process refuses). After a failed sync the kernel may have marked the unwritten pages clean, and they stay in the page cache across a process restart, so no later sync in that boot can show that they reached the disk. A reboot drops the page cache.

Recovery:

1. Check the device and the filesystem: `dmesg` for I/O errors; on btrfs, `btrfs device stats` and `btrfs scrub`. Replace or repair the device before writing to it again.
2. Reboot.
3. Start the daemon. Opening the archive recovers it as after a crash: SQLite's log recovery keeps only the frames whose checksums hold, ending at the last complete commit, and a segment tail past its last recorded blob is cut.
4. Run `polylogue status --verify` ([operations.md#checking-every-stored-byte](operations.md#checking-every-stored-byte)) and restore from backup if it names a problem.
5. What the lost commits held is read again where its source still has it. Files that tools keep where they wrote them (session logs, the hook spools, which are never deleted, and the browser host's capture logs) are re-read from their source positions, which are saved only for committed rows. Not re-readable from the machine: a tool database row the tool has since deleted; a file a tool has since pruned or rewritten; an AI Studio prompt revision whose spooled body the Drive collector removed after delivery (only Drive itself or a Takeout has it); an export, which is stored again only by importing it again. Records written through Polylogue itself (notes, tags, judgments, settings and other annotations, and query runs) have no other source; one whose commit was lost is gone, and the client that wrote it was not told it was stored, because the writer stopped before replying.

### Restoring one archive file

Putting back an older copy of `inputs.db` beside the segments of a later run can leave blobs the older file does not name. Before recovering an unfinished append, the daemon checks that completed segments match their recorded lengths and that no file follows the segment selected for writing. It also checks that segment against `segments/committed-length`. It stops on a mismatch and preserves the segment bytes. To go on from the older file, put back the segments from the same copy, or restore the newer `inputs.db`. The archive files are backed up together ([backup and restore](installing.md#backup-and-restore)); a copy of `authored.db` or `queries.db` from another time opens, holding what it held then. An index that has taken in commits an archive file lacks is set aside and rebuilt, with the reason `ahead_of_archive` in `status`. An index built from another archive is set aside with `other_archive`.

## Idle and steady-state work

Workers following commits log a failure once at error priority, a changed error once more, and the return to successful work once at information priority. A transient failure waits for the next commit before another attempt. Other causes halt the work until restart. A failing or halted worker stays in the thread activity and appears under status problems with its name and error.

An idle daemon reads and writes about as much as changes:
- With every chain's parse current, a look that finds no changed input reads no stored input bytes and walks nothing. Startup and parser upgrades go on from each chain's committed state; completed chains stay finished across restarts. With sources off and stored work finished, the loop blocks for a request or stop.
- Discovery is event-scoped. A full scan of the declared locations runs only at start and after a watcher error or overflow, never on a schedule.
- Busy tool databases are captured on the tool's own change signal (its write-ahead log, its modification time) or a minimum interval, never in a zero-delay loop.
- Idle, the daemon truncates its SQLite write-ahead logs; `journal_size_limit` is set.
- The accept loop blocks; nothing polls.

**Targets:** with nothing changing, under 1 MB/h read, no writes and under one wakeup per second; with live agents writing, compare each changed mutable file's stored prefix once, then spend reading and parsing work proportional to the new bytes; memory idle and caught up under 1 GB excluding vectors (a target, not a cap). `status` shows the daemon's own I/O over the last minute and hour and the time and reason of the last full scan.

**Interactive work never waits behind bulk work.** Requests that need the whole archive (schema inference, the storage check, imports) run at idle priority. Each request runs on the thread of the transport that accepted it, and what bounds running work is the store's: the read pool for reads and the writer's queue for writes. The read pool has one connection per configured worker and one for idle-priority work, and one more that only interactive replies (status, completion and `brief`) may take; idle-priority work (schema inference, the storage check, imports, vector counts) holds readers from one request at a time. `status` without `--vectors` or `--verify` takes no reader: it reads only the daemon's snapshot and its own state. A request that waits for something other than its own computation (the next commit, for `read --follow`; a provider's query vector) holds no reader while it waits, and a follow waiting for its next commit does not hold back idle-priority work. An authored write waits at most one writer group. A read whose client has gone stops at its next step: one watcher thread notices every client's hang-up and cancels that client's reads, without cancelling work another reader needs.

**Sending never holds a reader.** A finite reply is computed, released from its reader and then sent. A stream's producer writes into a buffer that keeps up to 1 MiB in memory and the rest in a temporary file in the staging directory, so its read transaction lasts as long as producing takes, never as long as a slow client takes to read; a client that stops reading holds only its connection and the buffered bytes, and the write-ahead logs still checkpoint. Every send follows one rule: it waits for the client until the request's deadline (a send past it takes only what the socket accepts at once) or until the client hangs up or the daemon stops, and the access scope is checked before each piece sent. Each connection has one thread, which reads its requests and sends their replies.

**The halt state.** Every declared unit of work (a source location, a parser module, a session summary, the embedder, the sampler, the notice evaluator, the primary-mode sender) has exactly one halt state, read from one place:
- **unschedulable:** a halted unit is left out when work is selected, so nothing downstream of it takes the writer, forms a group or spends a budget;
- **reported:** the halt is saved, with its typed reason and the input or step that produced it; `status` names every halted unit, and a daemon with one is `degraded`.

A halt survives a restart and clears only when what it depends on changes: a new revision of the input, a new parse version of the parser, a configuration change, or a new binary. No command clears a halt.

**Stalled** is distinct from halted and from busy: work pending and no committed step for 10 minutes. `status` keeps idle, busy, stalled and halted apart.

## Latency classes and deadlines

Every operation in the [operation table](interfaces.md#operation-table) declares a latency class. This section owns the classes and their budgets, deadlines, the daemon's states as the command line sees them, and the cache that keeps the budgets.

### Latency classes

Each table row declares a latency class, and the class applies on every surface (CLI, MCP, HTTP, web). Budgets are end to end (process start to the last byte of the first screen, through the real binary and socket), with a warm daemon and a real-shaped archive under typical load, at p95. The deadline each request carries comes from its class, in the `command-surface` request envelope. What each class reads is computed before the keystroke ([the daemon's cache](#the-daemons-cache)).

| Class | Members | Budget (p95) | Deadline sent |
|---|---|---|---|
| **local** | `help`, `--help`, `--version`, grammar refusals, `--explain` of a line's grammar, `install SHELL --dry-run` | ≤ 15 ms | none (no socket) |
| **completion** | Tab in any shell, MCP `completion/complete`, the web query box | ≤ 50 ms per keystroke, process start and one socket round trip included | the CLI waits 250 ms, then offers the grammar alone; 30 ms for the count preview, omitted when late |
| **picker** | first candidates, a keystroke, the preview | 50 ms, 16 ms, 100 ms | the read class for candidates; 100 ms for the preview |
| **status** | bare `polylogue`, `status`, `status --line` | ≤ 100 ms; `status --line` ≤ 30 ms, because it runs in status bars | 80 ms |
| **read** | the first screen of a one-row read, the first page of an indexed listing (`origin:`, `repo:`, `since:`, `tag:`, a built-in saved query), a page turn, `resume` | ≤ 100 ms | 250 ms |
| **write** | one annotation acknowledged as committed | ≤ 100 ms | none ([below](#writes-and-deadlines)) |
| **search** | the first page of a word search, `similar:` with a stored vector | ≤ 250 ms | 2,000 ms |
| **brief** | every form of `brief` | ≤ 300 ms warm, ≤ 1 s cold | 2,000 ms; the session-start hook narrows it to one shared 1.5 s ([agent-context.md](agent-context.md)) |
| **aggregate** | `group by`, `\| measure`, `\| agg`, facet counts, the count `--dry-run` reports | ≤ 400 ms | 400 ms |

A missed budget is a defect in the code, not a reason to relax the number. Budgets are measured by the benchmark ([testing.md](testing.md#benchmarks)); no test asserts elapsed time.

An MCP `_meta.deadline_ms` absolute bound travels separately from the unchanged shared request as the transport's own `parent_deadline_ms`; the daemon intersects it with the operation lifetime. An HTTP `x-polylogue-deadline-ms` header bounds the whole request; a stream ends at the earlier of that bound and its operation's deadline, and without the header a `null` deadline has no limit. A request already past its bound starts no new write; a write the writer has accepted keeps its effects and acknowledgment.

The read-class `internal advisory` operation has a stricter preparation cap of 20 ms, intersected with its caller's bound on every surface. Hooks send a 20 ms request and emit nothing on failure; `--deadline none` does not lift this optional-advisory cap.

### Writes and deadlines

Pure writes, including imports, await their committed result without a read deadline. Mixed operations keep deadlines for their read preparation and end that phase when they hand the mutation to the writer: a preparation that has run out refuses the handoff, and a handed-over write replies with its committed result however long the commit takes, never a timeout. Classification follows the accepted arguments, so showing a setting stays bounded while writing it keeps its result. In a line each step has its own class and shares the original read deadline. After a write step, a reader waits for the index to take in that write before opening its snapshot. If the wait runs out, the line reports the read's timeout alongside the completed write.

**A listing's count** runs after its page, on the request's own reader, and never holds a ready page past its class. Under the default deadline it runs until the listing's page budget is spent (250 ms, less the fifth the reply needs), and for 25 ms at least, so a late page still gets a count that is cached or cheap; under a deadline the caller chose, or when `--why` asked for explanation counts, until that deadline less the time the reply needs (a fifth of what is left, at most a second); with the deadline lifted, to its end. A count that runs out answers the page with `count deferred` and the command that counts without a deadline.

**Deadlines are interactive defaults.** A read whose row declares no latency class, called with the default deadline, stops after 30 seconds; `--deadline none` lifts it. The CLI's socket timeout is the deadline plus 50 ms, so a hung daemon never hangs a shell. Any caller lifts a deadline (`--deadline MS`, `--deadline none`; `deadline: null` over MCP and HTTP); cancellation is in [query.md](query.md#deadlines).

A stopped read names the stage that ran out and reports elapsed time for the named stages it reached. A page or similarity stage suggests a shorter query only when the query has no top-level time bound on its unit's main time field. Other stages, and queries already bounded in time, say "rerun with `--deadline none`, or narrow to one session". Recall and briefs give that same hint without a query-shaped suggestion, including when an inner page or similarity stage stopped.

When a finite paged read takes a second or more to prepare a successful reply, the daemon writes a slow read record to its journal and recent log (`polylogue status --log`). The record gives the operation, request identifier or a short hash of a caller-supplied identifier, whether the reply was degraded, daemon preparation time, SQLite steps and up to eight of the longest named stages. Checkout includes taking a reader and opening its connection. Opening the snapshot is measured at its first use. Query history acknowledgements include waiting for the query writer to accept and commit the record. The time ends before encoding and sending the reply. SQLite steps count virtual machine work. Stage times include any waits within the stage and do not identify their cause.

### The daemon's states

| Daemon | Command line |
|---|---|
| busy with catch-up or re-parse | interactive replies keep their budgets on the reserved read connection; replies over incomplete data are `degraded` (exit 5) and name what is missing on standard error, in sentences such as "21 codex files are stored but not read yet; they are being read now, newest first (about 9 min left)". Capture can be pending before the archive knows how many files remain. Inputs that can be read no further (an origin with no parser, a file of no bytes, a failed or refused parse) do not make a reply degraded ([interfaces.md](interfaces.md#exit-codes)) |
| starting (lock held, socket not bound) | waits up to the class deadline, printing "polylogue: waiting for the daemon to finish opening the archive" once on standard error, then exit 7 if the deadline passes |
| down | the local class works, and completion offers the grammar alone; everything else exits 6 with one line naming the archive and `polylogue daemon`. Nothing starts a daemon implicitly |
| hung | the socket timeout ends the command, exit 7 |

Because one daemon assembly answers every transport, the same line gives identical rows, totals and refusals through CLI `--json`, the socket, HTTP and MCP.

### The daemon's cache

The daemon keeps derived state in memory so the classes hold. Each item is keyed by what it depends on, so no reply from before a write is served after it; none is a second archive, and each is rebuilt from the archive after a restart: until the status snapshot is read, `status` answers that its figures are not read yet, and status says whether the map of sessions by directory is built ([status](#status)). An LRU may evict items; it never limits replies.

| Cached item | Serves | Keyed by | Refreshed |
|---|---|---|---|
| status snapshot | bare `polylogue`, `status`, `status --line` | index instance and content or authored commits | follows commits affecting the displayed state, at most every five seconds; totals, counts and newest activity by origin, and open roots follow changed sessions, recent reads seek by time, and unchanged sessions reuse their embedded quota samples. A reply reads the latest snapshot and never waits for the next |
| counts of side files by origin and kind | `status` | index instance and side-file classifications | after a capture first identifies a side file or changes its classification |
| counts of stored files read and pending | read replies and status | index instance, inputs commits and parser versions | counted once after a start, then updated for changed inputs. Each parse commit publishes its affected inputs together with its new position. Until the first count is in, the count stored before the restart is used, marked as from the previous run |
| exact counts | footers, count previews, `--dry-run` | compiled count and its inputs, logical day, index instance and revisions of the index and archive files | a query-history write only affects counts that read query history |
| loaded vectors (a compact form in memory and in a file beside the index, f32 in `vectors.db`) | `similar:` | embedding space and its revision | at start from the file, after each turn of the embedding fill, and when a request needs that revision |
| query vectors | `similar:TEXT` | embedding key and NFC text | on first use |
| the map of sessions by working directory, and session summaries | `brief` | index instance and changes to sessions or authored titles | batch delta and each hook event |
| resident sessions: the decoded transcript lines of likely reads, and the decoded content groups of their latest 64 messages | reading a session: its pages, page turns, its context and its messages | lines: the set of index files and the session's line state (the counters cursors bind and the line count); groups: the set of index files and the group | between requests, in the order below |

**Resident sessions.** The daemon keeps the sessions most likely to be read next prepared in memory, so reading one answers from memory rather than from the index. A session's lines are used only when the line state the request's own read sees equals the state they were read at; otherwise the request reads the index, so a late or missed refresh costs time and never changes an answer. Content groups never change, so a held group is always the group's bytes. Everything held belongs to one set of index files and goes with them.

- **What is held, in order:** sessions with live events, latest first; then sessions active in the last seven days, latest first, until they take three quarters of the lines' share; then sessions named in the last seven days' query runs (by a reference to them or to one of their messages, or by ID), most recently named first; then the rest of the seven days. A daemon that restarts finds the same named sessions in the run record.
- **Budget:** the host setting `daemon.resident_memory` (default `1GiB`, [installing](installing.md#configuration)), capped at an eighth of the process's memory budget. Content groups take at most a quarter, lines the rest. A session that does not fit beside those before it is passed over for later ones that do. Lowering the budget gives memory back before anything is read; nothing evicts what this order selects to make room for what it does not.
- **While stored files are still being read** (catch-up, a re-parse after a parser change, an index being filled, sessions put together again), the set holds live sessions only, within a quarter of the budget. The full budget returns a minute after that work is done. A live file's new lines do not count as catch-up.
- **Filling** runs between requests in turns of at most 150 ms that end when a foreground request starts. A session's lines are read in stretches of 2,048, and a load cut short continues on the next turn. A session that grew without a rewrite is extended from its last message, since only that message can change in place. A turn follows each content or authored commit, at most one every two seconds, and otherwise every 30 seconds.
- `status --json` reports the set under `cache.resident`: its budget, sessions and bytes, groups and bytes, and the reads found in memory and read from the index, once per read and session.

A request needing vectors extends the newest held set to its snapshot revision itself, reading appended rows or loading the whole set after a replacement or metadata change; a snapshot older than the held set sees that set's first records. The first load after a start reads the space's search file ([search.md](search.md#what-is-embedded)) and then the rows stored since. Loading and quantization do not hold the cache mutex. Requests for the same space and revision share that load and its result or failure; each waiting request observes its own deadline and cancellation, including daemon stop. The cache holds the two newest sets; older snapshots load their own without replacing them. Clearing the daemon's cache disconnects loads already in progress from the cache, while their requesting callers still receive their results. Query vectors keep the 256 most recently used texts.

## Status

`polylogue status [--line] [--vectors] [--verify [--index | --manifest FILE]] [--log] [--details] [--watch] [--wait D [--after-changes N]]` is the health of the daemon and the archive, and what the daemon is doing now. Without `--verify` or `--vectors` it replies in the status latency class from the daemon's status snapshot, its stage records and its own state, and reads nothing from the archive while answering, so a reply never waits for a read connection or the writer, whatever catch-up is doing. It takes each of the daemon's locks for one read and holds none while it takes another, so a reply that is held up holds up nothing else: no other status request, and no stop. The snapshot is read again five seconds after its last read ended once commits have come since, not after each commit, each of its parts in a read of its own; the responses of unknown cost in it are read at most every ten minutes. So a reply shows the archive as it was at most five seconds plus two reads' length after the last commit, and the reply says when its figures were read. For the first moments after a start, the figures stored before the restart are shown, marked as from the previous run, until the new count is in.

### What it shows

The view prints a headline and then sections, each left out when it has nothing to say. The daemon composes the headline once and the reply carries it as `headline`, so the terminal's start screen, `status --line`, the web's Home, an agent reading `status` over MCP and the service manager's status line say the same thing and none works it out from the sections: `state` (`up_to_date`, `working`, `problem` or `not_read_yet`), `words` (the first problem, the work running with its time left, why there are no figures yet, or `up to date`), `problems` (what needs attention: the reply's degraded reasons and notes less the unfinished work, which `missing` and `work` report with their progress) and `line` (the one-line form below). A view adds only what depends on its reader: the terminal appends when the folders were last checked in its zone and `(+N more under PROBLEMS)`. The sections' facts are the reply's own fields (`work`, `time_left`, `missing`, `running`, `quota`, `notices`, `store`, `files`, `origins`).

| Section | What it answers |
|---|---|
| headline | the one thing to know: `✓ up to date · checked 14:02, nothing new`, `◐ catching up · about 25 min left`, `✖ codex folder cannot be read since 13:40: permission denied`; with the daemon's pid, uptime, version, the price catalog's hash (its first twelve hex digits) and the archive path on the line below |
| `NOW` | each running stage with its bar, count, rate and time left, and where the walk has reached ("latest batch reached files observed on 3 Oct") |
| `PROBLEMS` | everything that needs the operator, each once: files that could not be read (with the most common reason), files of an origin this build does not know, a failing source with since when and how many checks saw it, a stalled stage, halted units, annotation conflicts, markup that failed to write, accepted claims whose check now fails, rules and settings written by anyone but the operator that he has not judged, archive permissions wider than 0700/0600, responses of the last seven days whose cost is unknown, by model and why ([unpriced responses](measures.md#unpriced-responses)), stored bytes whose hash did not match |
| `ARCHIVE` | sessions (logical, with the physical count when it differs), messages, tool calls and documents, the newest activity among readable sessions, and whether session details or search are still filling |
| `FILES` | every stored file accounted for: how many are parsed out of the files that can be parsed now, with copies, trailing partial records and failures counted separately, and the side files stored as they are, by tool and kind (`claude-code 31,240: tool output 18,410 · file history 9,102 · todo list 1,904 · task 311 …`), with the ones linked to their sessions counted under them; origins with no reader yet (`pi`, `llm`) on a line of their own |
| `SOURCES` | each watched folder, whether it could be read, and the files discovered on the last walk. Discovery counts are independent of what has been stored or parsed |
| `RUNNING`, `NOTICES`, `RULES`, `CONTEXT` | running and waiting sessions with the longest wait; notices in the last day and the latest three; enabled watches and rules with their author and last firing; installed harnesses with their hooks and MCP entry and the last hook line seen |
| `RECENT` | the newest five warnings and errors from the daemon's log |
| with `--details` | `THREADS` (also shown by default when a thread has made no progress for 10 s), `SLOW SQL`, the twenty most frequent unread fields, each stage's measurements, the times of the phases the loop last worked through |

The JSON reply carries the same: `caught_up` (true once actionable work for everything found so far is converged: the watched folders have been checked, no import is being taken and the loop is idle, and a complete snapshot at the latest commit confirms that parsing, session details and search have caught up. Files waiting for changed bytes or a reader, and source gaps, are reported separately), `missing` (the work still missing, each item with its `kind`, `origin`, `count`, `at_least` and `left_seconds`; absent when empty), `work` (the stages: `name`, `reason`, `unit`, `done`, `total`, `started`, `ended`, `last_progress`, `subject`, `reached`, `per_second`, `rate_seconds`, `left_seconds`, `estimate_from` and `children`; without `--details`, a stage that ended in the last minute appears once per name, without its children), `files` (`counts`: each origin's files by `state`: `read`, `not_read`, `read_again`, `new_lines`, `repeated`, `growing`, `side`, `no_reader`, `refused`, `failed`, `unknown_origin`; `from_previous_run` while the counts are the ones stored before a restart), `side_files` (`origin`, `kind`, `count`, `in_sessions`), `origins` (each origin's `sessions` and `newest_active`), `store` (the archive totals), `figures_from`, `version` (`polylogue`, `revision`, and with `--details` `parsers`: each origin's parser version), `prices` (the price catalog in force: `hash`, `label`, and `error` when `prices.toml` was refused, which is also a problem), `sources`, `running`, `notices`, `recent_log` (the newest warnings and errors; with `--details` the newest records, with `--log` every kept one), `threads`, `socket` (the daemon's socket, where a client sends an answer's generated requests), and the daemon's pid and uptime. The problems are the degraded reply's `missing` texts. I/O rates per stage are not built.

### Stages and time left

A piece of long work is a **stage**, named in plain words: "reading stored files" (catch-up, newest first), "computing titles, counts and transcript lines" (session summaries), "filling search, newest first", "putting every session together again" and the other recomputes of a table group after an upgrade, an "import of" a file, the daemon's "opening" and "stopping". The same record feeds `status`, the log (one line when a stage starts, one when it ends with its time, count and rate, and for stages over a minute one progress line a minute to the journal) and the benchmark.

Routine watched-folder checks keep their timings in status. Checks that run for a minute report progress and completion to the journal. Set `POLYLOGUE_LOG_PERFORMANCE=1` for detailed timings from these checks.

Each stage keeps its count done and its total in its own unit (files, bytes, sessions, texts, records), samples of its count at most every 10 s for 15 minutes, its rate over the last 5 minutes and over each half of that window, and, for newest-first work, the activity time it has reached. When a stage finishes, its count and time are stored in the index (`stage_run`, the last 20 runs of each stage), so later runs have earlier rates to judge by.

| Situation | Time left |
|---|---|
| total known, a minute of samples, both halves of the window within a fifth of the rate | `about 25 min left` |
| both halves moving but further apart | `20 to 45 min left`, at the faster and the slower rate |
| no recent rate, earlier runs stored | `about 40 min, judging by earlier runs` (a range when they differ by more than a fifth) |
| no rate and no earlier run | `no estimate yet (started 40 s ago)` |
| total not known yet | `total not known yet` |
| no progress over the window | `no progress for 14 min` |

Stages that run at once (catch-up, session summaries, search) are judged by the longest; the headline's time is that one. A stage that counts its work is **stalled** when that count has not advanced for 10 minutes. The headline and `PROBLEMS` name the stage, and the stage lists the file or session it last worked on when known. A total that grows while the stage runs (new files arriving during catch-up) is raised in place.

**Time left for the pending work.** Status measures conversation parsing by messages written and hook event parsing by files read in the origin census. Session details count sessions, search counts texts and a table recompute counts its rows. The conversation estimate applies the run's ratio of messages written to stored conversation bytes read. Until the run has a measured ratio, it uses the archive's. The line labels the estimated message count.

Status refreshes the pending counts after commits and samples the rate at most every five seconds. It measures the last five minutes in three equal parts. It needs at least a minute of history and three samples. Status shows observed throughput and gives a time range from the fastest and slowest rates when each part shows progress. Parsing also requires the counted file queue to shrink. Hook event estimates use the net change in pending files, including arrivals. A flat parsing rate names the count that stayed flat. Session details and search use the net change in their queues. A queue that stops shrinking says so. A capped search count reports its lower bound without a rate.

The overall estimate takes the longest of the overlapping stages, soonest against soonest and latest against latest. A queue without an estimate leaves the overall time unknown. Discovery and ongoing imports can add work. The `NOW` section gives the overall estimate and one line per kind, such as `about 12 to 18 min left for parsing conversation files (an estimated 520,000 messages in 34,800 files, 600/s)`. The headline carries the overall estimate. JSON returns `time_left {kinds: [{kind, pending, unit, estimated, at_least, per_second, rate_seconds, left_seconds, words}], left_seconds, words}` while work is pending.

### Lines, waits and figures

**`--watch`** redraws the view every two seconds until interrupted, each frame a new request; the daemon keeps nothing between them. It needs a color terminal and cannot be combined with `--line`, `--verify` or `--json`; MCP and HTTP refuse it.

`--line` cannot be combined with `--vectors` or `--verify`. `--manifest` and `--index` require `--verify` and exclude each other. MCP and HTTP accept ordinary status and explicit vector counts, but refuse verification before reading stored bytes or creating a manifest.

**`--line`** prints one line for status bars, within its 30 ms budget and with no read at answer time: the headline's words (with `(+N more)` after the first of several problems), the running and waiting counts with the longest wait, and each measured subscription window grouped by tool (`up to date · 2 running · 1 waiting 7m · claude-code 5h 61% 7d 20%`). It is the reply's `headline.line`, which every surface's status reply carries. A window not measured is left out of the line; `--json` carries it with its reason.

**`--wait D`** returns once the reply's `missing` list is empty or the time passes; `--after-changes N` first waits for N committed changes.

**Quota.** Each subscription limit's current window, from the snapshot: `measured` with its `used_percent`, when it was measured and its reset, or `not_measured` with the reason (`no_sample` within the window's length, `no_percent` when the newest sample gives a state but no percent, `window_reset` when the window of the newest sample has ended).

**Vectors.** `status --vectors` counts stored vectors per embedding key, including distinct texts, chunks, dimensions and failures, at idle priority outside the short status deadline. Ordinary status does not recount them.

**Embedding.** Ordinary status shows what the embedding fill last reported (`embedding` in JSON): the provider and model; whether it is `off`, `embedding`, `current`, `paused`, `failed` or `stopped`, with the reason; the vectors stored and tokens sent since the daemon started; and, for a paid provider, each model's tokens sent since the archive began against its free allowance, whether that allowance is stated or assumed, and the month's spending against the monthly limit ([search.md](search.md#spending)). A stopped fill is a problem and makes the verdict `degraded` ([search.md](search.md#model-calls)).

**Figures.** `sessions` counts each visible logical session with a transcript once, as the default `sessions` listing does; `sessions_physical` counts each separately. The message and tool-call totals sum each visible session's own counts, excluding copied rows and messages off the active path. Stored file and byte totals are counted from `inputs.db`. Figures that could not be measured are absent, including ratios with a zero denominator.

**Exit code.** `status`, with or without `--line` or `--json`, exits with its reply's code: 0 for a current reply, 5 when the reply is degraded (work still missing, a halted unit or a figure not measured), as every other command does ([interfaces.md](interfaces.md#exit-codes)).

**Edge cases.** A new archive's status is `up to date` once its first sources are read, with zero counts and its sources watched. An archive whose index cannot be read answers degraded, naming why. With the daemon down, the CLI prints one line naming the service to start and exits 6. A starting daemon makes the client wait within its deadline and say so. Transport failures over HTTP and MCP carry no local paths; watched-folder status identifies the paths it reports.

### Checking every stored byte

- **At read time,** every read of stored bytes checks the frame's hash; a mismatch fails that read with a named error (the segment, the extent and the citing input) and records a problem, which fires `stored bytes mismatch`.
- **On demand,** `polylogue status --verify` asks the daemon for a full check at idle priority, read-only, with progress in `status`: every segment frame against its hash (the one scan in common's [hashed-blobs](https://github.com/Sinity/polylogue-sinex-common/blob/master/crates/hashed-blobs/README.md)), every blob's catalog sizes against its stored descriptor, every extent cited by a row present in its blob, every chain's extents contiguous from its start and covering its longest revision, each archive file's schema against its declared format, and `quick_check` of each SQLite database: the four archive files and the index. Page checksums are not computed yet: each archive file is created with 8 bytes free in every page for them, so they can be added without rewriting a file. Its reply is the status block followed by the check's counts: inputs, revisions, extents, observations and blobs, inputs, revisions and bytes per input format, observations per kind and revisions per kind, and every problem by name; with problems the reply is `degraded` (exit 5). The blob scan covers the append-only catalog through the last row visible when the counts were read. It visits each bounded page in segment and byte-offset order. The status answer’s `verification` field reports elapsed milliseconds for checking rows, checking database pages (also per database), checking stored bytes, and writing a requested manifest. These wall times include waits for foreground work. Completed stages appear in the daemon log. The check changes no row. Only the command line offers `--verify`: the check reads the whole archive, which no agent call should start by the way.
- **Manifest.** `status --verify --manifest FILE` also reads every revision's bytes through its chain (each chain once) and writes one line per revision, `input<TAB>number<TAB>length<TAB>blake3`, ordered by input and then number, to a new file on the daemon's host; a relative path is the caller's. The file appears complete or not at all: when a revision cannot be read the check names it and writes no manifest. An existing file is never replaced. A manifest computed independently from another copy of the same inputs (an older archive, a backup) compares byte for byte.
- **Index only.** `status --verify --index` runs `quick_check` of the index and its full-text files alone, reading no archive file and no stored byte.
- **Recovery** from a mismatch is a restore from backup ([installing.md#backup-and-restore](installing.md#backup-and-restore)).
- The check has no schedule; a drill or periodic check is something someone runs.

## Notices

Polylogue's notices use the common [signals](https://github.com/Sinity/polylogue-sinex-common/blob/master/crates/signals/README.md) rule schema, evaluator, interrupt budget and desktop notifications.

What is Polylogue's:
- **Storage.** A rule is an annotation of kind `notice_rule` ([annotations.md#kinds](annotations.md#kinds)); each firing is a delivery naming the rule and revision, the triggering occurrences with their observation, the time, the channel, and the route decision with its holds and the attention it was decided under ([agent-context.md#deliveries](agent-context.md#deliveries)). Deliveries are archive rows (`authored.db`): they survive any rebuilding of the index and reach Sinex in primary mode.
- **Rules.** `query` is a `query:<hash>` or saved name over Polylogue's catalog; `target` and `command` name entries of the deployment's notice configuration ([installing.md#configuration](installing.md#configuration)), so a rule can run only what the deployment configured; `scope` routes notices to the session-start brief of a repository or session. A rule is written with `note --as notice_rule` on the selection whose query it watches (`polylogue query:waiting note '{"for":"20m","notify":true}' --as notice_rule`), changed with `edit` and taken back with `withdraw`; every author may write, edit, enable and withdraw rules, and the author is computed.
- **A watch is a rule** with `fires: on_change` and `deliver: notice`, written by `save NAME --watch` (`polylogue 'tool_calls where outcome:error since:7d' save failing --watch`; [saved-queries.md](saved-queries.md#watches)); there is no second watch mechanism.
- **A page watch** is a watch named after its page, written by `polylogue page:flaky-ci save --watch` over what the page places ([pages.md](pages.md#time-and-checkpoints)). Its notices are those of any watch, and like every notice it never starts or resumes an agent.
- **Occurrences** follow lineage: for rows about sessions, the occurrence is the logical session ([sessions.md#logical-sessions](sessions.md#logical-sessions)), so a waiting episode carried across a fork, resume or continuation fires once. Repeats of the same note (same kind, target and value) are one occurrence.
- **Injected text** (`injected_context`) and deliveries are excluded from every rule's input.
- **Imports only:** a rule whose query reads only imported exports can fire no earlier than the next import, and writing it says so.
- **Incomplete:** a rule is `incomplete` while `status` does not say "up to date" for the data it reads.
- **Outlets:** `status` (count and latest), the next session-start brief whose scope the notice concerns, a desktop notification for interrupting notices, the change feed, and the built-in saved query `notices` (`polylogue notices`). Notices addressed to sessions reach them at their next context-accepting hook event ([session-control.md#notices-to-sessions](session-control.md#notices-to-sessions)).
- **One deliverer per host.** Standalone, Polylogue's daemon shows its own desktop notifications. In primary mode its evaluator sends its reports (firings, cleared conditions, rule revisions and progress) to Sinex, whose deliverer routes them under the one interrupt budget and quiet hours; Polylogue notifies directly only for `Sinex blocked`.
- **Value and action deliveries** run only targets and commands the deployment configured. No rule starts or resumes an agent session ([session-control.md](session-control.md#send)).

**What interrupts.** A notice interrupts only when the operator would want to stop what he is doing for it; everything else is passive (status, briefs, the feed). "Agent waiting on you" is passive unless the operator makes it interrupting.

**Built-in rules.** Built-in rules are data in the code, listed and read like authored rules, with no author record; they count as the operator's for the interrupt budget. An authored rule with the same name replaces the built-in one, withdrawing it brings the built-in one back, and disabling is an authored revision with `enabled: false`.

| Rule | Condition | Fires | Default channel |
|---|---|---|---|
| daemon stalled | a unit has work pending and no committed step | `on_new`, `for: 10m` | interrupting |
| source unreadable | a declared location cannot be read | `on_new`, `for: 1h` | interrupting |
| capture stalled | a watched input has appended bytes not committed | `on_new`, `for: 10m` | interrupting |
| Sinex blocked | primary mode: Sinex unreachable or refusing this producer | `on_new`, `for: 10m` | interrupting |
| agent waiting on you | a session in live state `waiting` | `on_new`, `for: 5m` | passive |
| unit halted | a unit entered its halt state | `on_new` | passive |
| stored bytes mismatch | a read or `status --verify` found a hash mismatch | `on_new` | passive |
| new parse failures | chains failing that did not fail at the previous parser version | `on_change` (`membership`) | passive |
| Claude Code cleanup short | Claude Code's transcript cleanup period would delete transcripts before collection | `on_new` | passive |
| brief lost | a prepared brief ended `not_sent` | `on_new` | passive, and to the session at its next hook |

Sinex's own notices are Sinex's and reach the operator through Sinex's deliverer; Polylogue does not repeat them. A refused archive (exit 78) and a dead process are reported by the service manager's failure notification.

## The change feed

`polylogue dev feed --after POSITION` is the position-based stream of changes programs read to stay current with an archive: the web's live views, the daemon's map of sessions by directory, outside mirrors. It sits under `dev` because no person types it as an everyday act ([interfaces.md#discipline](interfaces.md#discipline)).

- **One call is one finite batch** in the shared server-sent-event framing ([interfaces.md#operation-table](interfaces.md#operation-table)): a begin line, a record line per change, and a completion line with the new position and the count; the command line prints each as one JSON line.
- **A change is a reference and its commit number**, never content: on the authored side, annotations written or revised; on the index side, sessions whose rows or session summaries changed and sessions no longer shown. The two sides are separate components, each in its own commit order, never one chronology.
- **The position** is an opaque string from the completion line. A program saves it only after applying the whole batch and passes it as `--after` next time; the first call omits `--after`. Record lines carry the previous completed position, so a program stopped mid-batch starts that batch again. A position ahead of the archive is refused (exit 2).
- **A full listing** comes when there is no position: every current reference on both sides. When the index was rebuilt since the position was written, the begin line says `replacement: true` and the index side is listed whole, so the program discards the index-side references it held; the authored side continues from the position, because an index rebuild does not renumber authored commits. The unit `feed` follows the same rule: `after:POSITION` from an earlier index names every current session and the authored changes after the position.
- **Over HTTP** the feed resumes by position, not page cursor, and refuses token budgets and paging options; the web's stream uses the position as its event ID ([web.md](web.md#live-behaviour)).
- **As rows**, the same changes are the unit `feed` (`polylogue 'feed where kind:session'`), with filters, fields and pages; `changes` is the reading view of what a session changed ([reading.md](reading.md#views)).
