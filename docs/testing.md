# Testing

How Polylogue is tested: the test archives (Morrow and independent goldens), the test layout, the properties tested, fault points and crash tests, end-to-end scenarios, fuzzing, benchmarks and their figures, and the row dictionary.

The commands that run all of this, and the standard every test is held to, are in [AGENTS.md](../AGENTS.md). The parser contract that goldens check is [archive.md#parsing](archive.md#parsing).

## Test data

Tests use synthetic data only: the Morrow archive and hand-written golden cases. Real data appears only in counts-only measurements; tests never read anyone's real archive or home, and a test daemon dies with its test.

## Morrow

Morrow is a synthetic archive: a week of work (2026-10-01 to 10-07) on a fictional Rust library, in Claude Code, Codex, ChatGPT and claude.ai, plus a Claude-Code-only parents set, a live set, hook spools and an annotation session. It lives in `examples/morrow/`; `FACTS.md` there owns its message identities, counting rules and cost interpretation, and `expected/` holds the query examples with their expected replies. Paths inside it use the synthetic home `/home/op`.

- `polylogue-testkit` lays Morrow out in a temporary home where each tool writes, runs the real engine over it and imports its exports, so tests read an archive built by the real parsers and writer: `Morrow::build(Set::Main)`, with `view()` and `stored_bytes()` giving what tests compare.
- `parents_set_lineage_matches_morrow_facts` builds `Morrow::build(Set::Parents)` and checks the parents set's sessions, copied messages and provider links against `FACTS.md` and the input records. Every own cost must be known and complete; exact tree costs sum the hand-listed spawn descendants as [measures.md](measures.md#catalog) specifies. Dollar figures await a loadable example price table.
- The files are edited directly; nothing regenerates them. A new behaviour that Morrow cannot show is added to Morrow, with its facts in `FACTS.md`, rather than to a one-off fixture.
- The same archive is what `polylogue demo DIR` builds ([installing.md#demo](installing.md#demo)); the lines it prints and the examples in the [README](../README.md) are checked against it by a public CLI test.

## Goldens

A golden is the expected parse of an input, written by hand from knowledge of the format, never produced by running the parser and saving its output, and never re-blessed when the parser changes. A changed format gets a new input and a new golden; the old pair stays, since old formats stay readable. End-to-end goldens of CLI and MCP replies follow the same rule.

A parser fixture's `expected.json` checks its full output and record counts. Its `facts.json`, when present, checks the source facts independently of that snapshot. Write these from the input and the format rules. State sessions and links, messages in source order with roles, text, times and parents, and tool calls with the results named by their call IDs. Use `null` for a content-named message ID and its one-based position when another message names it as parent. Include documents, events or repository lookups when the fixture states them. `parser_outputs_match_the_hand_written_facts` compares the parse with each supplied fact file and names the differing fields.

For an export whose session ID is the content address of the complete file, use `null` for the session ID. The test computes the expected name directly from the input bytes.

For a Claude Code sidechain whose first record has no UUID, give its session or link endpoint as `{"sidechain_of":"claude-code:main-session","first_record":13}` with the one-based line number. The expected name comes from that record's canonical content.

## Test layout

- A module's unit tests are in `name/tests.rs` (more files in `name/tests/`), declared last with `#[cfg(test)] mod tests;`.
- Integration tests share one binary per crate, with areas as modules so the dependency graph links once. The engine's `tests/engine/main.rs` contains `passes`, `properties` and `faults`; the application's `tests/e2e/main.rs` contains CLI, browser-host, onboarding, deadline and completion cases. Each area's other files stay beside its module; the sources use `tests/formats/main.rs`.
- Examples with unit tests set `test = true` in their Cargo manifest. Test commands select runnable test targets by default; examples without tests are compiled by Clippy.
- Helpers that need a crate's private items stay in that crate behind its test feature. CLI and MCP behaviour is tested through the public commands.

**Waiting, never timing.** No test asserts elapsed time. A test of a deadline makes the peer stay silent until the client gives up, so only the deadline can end the wait; other tests wait for an event (a reply, a file, a closed connection). An import's reply means its rows are readable. A test that reads what the daemon found itself (at its start, or in a file the test wrote) first waits with `status --wait` until the daemon has caught up, and with `--after-changes` for a change it has not seen yet; no test polls. nextest's slow timeout ends a hung test.

## Properties

A test sits in the module of the area that owns its behaviour. The query language's shared tests live in common's [query-language](https://github.com/Sinity/polylogue-sinex-common/blob/master/crates/query-language/README.md) and run against Polylogue's catalog; the signal evaluator's conformance cases are in common's [signals](https://github.com/Sinity/polylogue-sinex-common/blob/master/crates/signals/README.md) and run against Polylogue's occurrence keys.

These properties are required for every input; named tests identify existing coverage. A verification result states which cases ran:

- Appending to an input in steps gives the same rows as reading it whole (`append_equivalence`).
- The order in which inputs arrive does not change the result (`order_independence`, `session_facts_do_not_depend_on_arrival_order`).
- A crash after each of append, sync and commit leaves only a state the open path resumes (it truncates an uncommitted segment tail), with no repair step (`crash_leaves_only_a_tail_at_each_product_commit_boundary`).
- Rebuilding the index from stored bytes gives the same replies (`a_deliberate_index_rebuild_keeps_authored_rows_and_vectors`; in primary mode `the_morrow_example_rebuilt_from_sinex_gives_the_same_answers`).
- An export imported into a fresh archive gives the same sessions, IDs and user state (`an_export_imported_into_a_fresh_archive_gives_the_same_sessions_ids_and_user_state`, `read_to_bundle_import_round_trip_preserves_structured_values_and_unknown_tool_fields`).
- The current revision of an authored record is a pure function of its revision links (`current_revisions`, `annotation_revision_state`).
- Budgeted pages concatenate to the whole read (`fused_pages_concatenate_to_the_whole_reply`).
- Archived text renders inert in every format (`archived_html_and_dangerous_urls_stay_inert`, `archive_quotes_escape_roles_and_controls_without_changing_source`).
- Writes between pages neither repeat nor skip rows, and a rebuild retires the cursor (`writes_between_pages_neither_refuse_nor_repeat_rows`).
- Re-parsing the same bytes twice yields identical rows; the same question gives identical replies over CLI, socket, HTTP and MCP; every writer-kept counter equals the count it stands for.

The generated Claude Code activity tests compare stored sessions and their inherited reads to a view computed independently from the activity. A fixed seed reaches equal timestamps, backwards time, split assistant responses, multiple text blocks, parent links, copied history, tools and results, compaction, sidechain records and UTF-8 cut inside a line. The engine reads those inputs whole and across arbitrary byte cuts, changes in arrival order, restarts and rebuilds. The smaller legacy-shaped session generator also retains its previously failing seeds.

## Fault points and crash tests

Crash tests stop the writer after each of append, sync and commit, and check that the next open resumes each state a crash can leave, losing only the uncommitted group ([architecture.md#durability](architecture.md#durability) owns the states).

The store and engine have a `faults` feature that adds a fault registry. Only a test's own call to arm a named point activates it, in that process. The names checked by product code are declared in `crates/store/src/fault.rs`; arming or checking an undeclared name is an error. Points sit at write steps (between commits, inside a group, during migration and catch-up) and at readers whose deadlines a test exercises. Shipped builds never enable the feature. Tests that check durability use a real filesystem, not a memory one.

## Scenarios

One end-to-end harness: the real `polylogue` binary runs as a daemon over a temporary archive built from a seeded template, driven through the CLI, MCP and the browser extension's native-messaging host, with replies compared to goldens. Harness behaviour is tested with fixture harnesses: stub binaries on `PATH` that record their argv, cwd and stdin, so sends, resumes and installs are checked without a real agent.

`the_daemon_reopens_the_archive_after_sigterm_and_sigkill` checks through the CLI that a standalone daemon lists and reads the original session after restart and lists a new session from a file written while the daemon was stopped.

**Isolation.** A run over synthetic data finds its inputs under a synthetic home and nowhere else, because discovery roots come from `HOME` and the tools' own root variables (`CLAUDE_CONFIG_DIR`, `CODEX_HOME`, `HERMES_HOME`, `XDG_STATE_HOME`, and whichever the origins declare). The run command sets them, never its caller: every daemon and CLI a scenario, `cargo xtask run` or `bench tails` spawns runs in the testkit's sandbox, which clears the environment, points `HOME`, the XDG directories, every declared root variable and `TMPDIR` under its root, and names a free web port ([development](development.md#a-daemon-to-probe)). `polylogue demo` and the first-build bench construct their engine configuration with the synthetic home and no root overrides, so the environment is not consulted (the bench's sample listing alone reads the root variables, to find the real inputs). The `sandbox` cases check it through the real binary: under a parent whose `HOME`, XDG directories, tool variables and `POLYLOGUE_LISTEN` point at a marker directory full of the tools' files, the daemon records only the sandbox's session and leaves the marker untouched, also while the default web port is taken, where its web reader listens on the sandbox's port; and `cargo xtask run` answers `status` from its scratch archive and leaves no process once stopped.

**Primary mode** uses a real Sinex stack (PostgreSQL with TimescaleDB, NATS and
`sinexd` at the revision Polylogue pins). Morrow converged in primary mode
must reply as standalone does, and again after rebuilding from the confirmed
stream; backup and restore must preserve the same observations
([primary-mode.md](primary-mode.md)). A result shows these laws hold only when
those real-stack cases ran. Test selection and service preparation belong to
[development](development.md); generated command help describes the available
runner options.

The native binary-recovery case uses `SINEXD` and `SINEXD_BEFORE`, with
`SINEXD_REVISION` and `SINEXD_BEFORE_REVISION` naming their verified source
revisions. It keeps one seeded PostgreSQL database, NATS server and content
store through normal stops and starts. It checks the older binary's explicit
refusal of a new declaration, then the newer binary's ordinary reads and
producer admission over the same originals. Its event payload and material
identity/hash/length checks do not alone verify original-byte retrieval.
PostgreSQL runs with fsync,
synchronous commits and full-page writes enabled. This is a normal-restart
recovery check; it does not establish crash or full-corpus restore behavior.

## Fuzzing

Fuzzing runs as tests. Each fuzz target's corpus is replayed, bounded, by the default test run; longer runs are a test profile over the same harness, and a host may queue them through its own job runner.

## Benchmarks

A change to the write path is judged by a paired comparison: the base and the change measured in turn over one fixed sample of real inputs on the same host, under one memory limit, each figure compared by its range over the repetitions. Neither build's figure is compared with a run from another time, and no figure is scaled up to predict a full build; a full archive rebuild is measured directly, from the product's own phase record.

`cargo xtask bench --root PATH ...` keeps manifests, sample homes, archives and the benchmark lock under one directory; without the flag it uses `POLYLOGUE_BENCH_HOME`, then `$XDG_DATA_HOME/polylogue-bench`. The lock is held for a whole command, so draws and runs that share a root exclude one another.

**The sample.** `bench sample [--name N] [--mb 3000] [--seed 1]` lists the inputs with the engine's own discovery (`first_build --list-inputs`, which reads home and the tools' own root variables and starts no daemon), so it holds what a build would read, compressed rollouts, hook spools and side files included; exports, which enter through `polylogue import`, are not discovered and not sampled. A Claude Code session is drawn whole with its subagents, workflows and tool results; every other file is drawn alone. Strata are the origin and year of each group, and the draw keeps each stratum's share of bytes and spread of sizes (devkit's draw). The chosen files are copied into `<root>/<name>/home` at the paths a home with default tool directories would have, SQLite databases in one read transaction so committed WAL rows are included, and the manifest records each copy's size and BLAKE3. The sample is drawn once and reused, as the corpus for iteration and for comparisons, until it is drawn again; a run refuses a home that no longer matches its manifest.

Save the JSON output from `bench sample`. The existing strata compare origin and year by byte share. `input_distribution` also compares actual file counts, byte totals and largest files by origin and container format, and counts and bytes by origin and power-of-two file size. Compare both counts and bytes before using a draw as a proxy for first capture. Small files drive discovery and per-input work. Large files drive parser, archive and search work. A large input that cannot fit needs its own measured case. Imported exports need an explicit import workload and a full-source run, since native discovery never lists them. A sample from source files describes capture. A replay benchmark must also match the archive cut and parser and derivation versions.

**Runs.** `bench run [--name N] [--repetitions 3] [--memory-max 4G] [--storage disk|memory]` measures this checkout's release `first_build` (or `--binary PATH --build LABEL`), and `bench pair --a LABEL=PATH --b LABEL=PATH` with the same options measures two builds in turn, A B A B. Each repetition is a first build from nothing over the sample home into a fresh archive, run as its own transient systemd unit with `MemoryMax` and no swap. Before timing starts, the runner reads the sample once to check its hashes and warm the input files. Under AgentCTL's `measure` operation the unit sits beside the job's own, in the job's slice and bound to it, since the job's unit also holds the cargo build and the other repetitions; the default limit of 4 GiB fits inside that operation's memory admission. A build killed at the limit ends the run with its outcome (`oom-kill`) and peak memory. Without a systemd user manager (a hosted runner, a cloud session) the builds run directly, and the result says that no limit was applied. A single build keeps its last archive in `<name>/out` for `bench tails`; a pair keeps one per label in `out-<label>`.

If a build fails or its result is invalid, its output directory contains a private `failure` directory with the complete stdout, stderr and process accounting. A retry with the same sample and build label replaces that output directory. Keep the diagnostic directory and any needed archive before retrying.

**Figures.** Each repetition gives work figures, what the build did, before time figures. Work: CPU-seconds and peak memory (page cache included) from the unit, the same CPU from the process's own counters, block-device bytes written and read per input byte from the unit and bytes written per input byte from the process, peak resident memory, index and stored bytes per input byte, and messages written. Time: wall seconds from the unit, ingest and checkpoint seconds, and seconds per stage (pool stages in thread-seconds). `first_build` does not count syncs, so syncs per writer group are not reported. For a pair, every figure gives both builds' medians and ranges and either "no difference", when the ranges overlap, or the second build's median over the first's with the range that ratio can take; a figure with an unknown reading is unknown. The host's load, sampled every second, is recorded with each repetition and decides nothing. A run refuses a build with ingestion errors, unreadable locations or no message writes. The result is recorded in devkit's history store (`bench runs`, `bench show [ID]`) and its headline printed.

Besides the first build, the measured behaviour is interactive reads, the CLI latency classes end to end ([latency.md#latency-classes](latency.md#latency-classes)), incremental updates, daemon start and restart, idle I/O over 10 minutes and the append-to-view latency of live sessions.

**Tails.** `bench tails` serves a single run's archive from a scratch deployment with a cleared environment and times the last two pages of the largest sessions, and of named ones, on the first request after a restart and three times more.

**Reads.** The read benchmark generates one 16 MiB session and eight small ones with the testkit builders, checks that a complete read holds every message once in order, that windows at the first, middle and last positions match it, and that repeated windows render the same bytes, then reports daemon start, the first request after each restart and later requests (median and p95), page counts and daemon memory.

**Real client workload.** `bench reads --manifest PATH --build BASE=PATH --build CHANGE=PATH --browser PATH` serves two differently sized offline archive cuts through the exact named binaries. Each client gets a fresh reflink on the same filesystem using managed scratch, with a new daemon and empty client configuration. The private manifest has a `corpora` array. Each corpus gives a `name`, an absolute `archive` path, and `scenarios`. A scenario gives its `name`, explicit `selection`, browser-relative `web` path, an `expect` text or reference witness, and `budgetMs` from the latency table. Use `webBudgetMs` for a browser paint target. A transcript case uses `kind: "read"` and optionally `tokens`. `page: 2` measures the actual continuation after loading the first page. Recent cases use fixed time bounds so the arms see the same inputs. Keep the manifest and exact witnesses private.

The report times daemon startup separately and gives a cold archive up to two minutes to open its socket. The first scenario's first request measures the new process before deliberate warm-up. The report includes pre-start index residency so process startup is not mistaken for evicted file pages. Every later scenario primes its request before measuring 20 warm repetitions by default. A percentile requires the full set of verified replies; incomplete runs still show every attempt and failure. CLI and MCP compare the ordered typed content as well as the exact witness. The headless Chrome run follows the rendered navigation and checks that the visible page contains the witness. Reports keep sample timings, outcomes, answer digests, misses, host load, and both executable revisions in native benchmark history. On Linux the report records daemon and status-worker I/O and CPU over each timed request and the arm as a whole. Those counters can include overlapping background work. The status log's completed slow statements give additional worker context. Run through the existing `measure` operation on isolated cuts while leaving the live daemon undisturbed.

When the hosted check selects Rust tests, four nextest shards run in parallel ([development](development.md)). The shards' stages (setup, build, run) are recorded per job in the run's summary lines. A pull request whose changes select every test took 8.8 minutes end to end on 26 November 2026, each shard 2 to 3 minutes of setup, 2 to 3.5 minutes of building and 2 to 3 minutes of running. Selected tests take less; recorded runs give the current figures (`gh run list --workflow check`).

## Row dictionary

`crates/store/src/encoding/rows.dict` compresses index rows. It is generated only from the synthetic samples in `crates/store/examples/row_dictionary/samples.rs`, and `row_dictionary_rebuilds_from_its_samples` confirms that it reproduces from them; `cargo run -p polylogue-store --example row_dictionary PATH` regenerates it. Changing it is an index format change. Archive records never depend on it.

`first_build` uses the same process allowance as the daemon. `--workers N`
can lower the worker count for a controlled build. The JSON result records
the effective worker count and memory budget in bytes alongside build timings.

The `first_build` example includes the final archive and index WAL checkpoints
in its elapsed time and I/O totals. A busy reader or nonempty final WAL makes
the measurement fail; engine shutdown timing remains separate.
