# Testing

How Polylogue is tested: the test archives (Morrow and independent goldens), the test layout, the properties tested, fault points and crash tests, end-to-end scenarios, fuzzing, benchmarks and their figures, and the row dictionary.

The commands that run all of this, and the standard every test is held to, are in [AGENTS.md](../AGENTS.md). The parser contract that goldens check is [archive.md#parsing](archive.md#parsing).

## Test data

Tests use synthetic data only: the Morrow archive and hand-written golden cases. Real data appears only in counts-only measurements; tests never read anyone's real archive or home, and a test daemon dies with its test.

## Morrow

Morrow is a synthetic archive: a week of work (2026-10-01 to 10-07) on a fictional Rust library, in Claude Code, Codex, ChatGPT and claude.ai, plus a Claude-Code-only parents set, a live set, hook spools and an annotation session. It lives in `examples/morrow/`; `FACTS.md` there owns its message identities, counting rules and cost interpretation, and `expected/` holds the query examples with their expected replies. Paths inside it use the synthetic home `/home/op`.

- `polylogue-testkit` lays Morrow out in a temporary home where each tool writes, runs the real engine over it and imports its exports, so tests read an archive built by the real parsers and writer: `Morrow::build(Set::Main)`, with `view()` and `stored_bytes()` giving what tests compare.
- `parents_set_lineage_matches_morrow_facts` builds `Morrow::build(Set::Parents)` and checks the parents set's sessions, copied messages and provider links against `FACTS.md` and the input records. The reader loads `examples/morrow/prices.json` and checks complete own, spawn-tree and subagent costs in nano-USD against the independent totals in `FACTS.md`.
- The files are edited directly; nothing regenerates them. A new behaviour that Morrow cannot show is added to Morrow, with its facts in `FACTS.md`, rather than to a one-off fixture.
- The same archive is what `polylogue demo DIR` builds ([installing.md#demo](installing.md#demo)); the lines it prints and the examples in the [README](../README.md) are checked against it by a public CLI test.

## Goldens

A golden is the expected parse of an input, written by hand from knowledge of the format, never produced by running the parser and saving its output, and never re-blessed when the parser changes. A changed format gets a new input and a new golden; the old pair stays, since old formats stay readable. End-to-end goldens of CLI and MCP replies follow the same rule.

Each parser fixture in `examples/sources/<origin>/<case>/` holds its input, the path it would have under a home directory, and a hand-written `facts.json`. Write the facts from the input and the format rules. State sessions and links, messages in source order with roles, text, times and parents, and tool calls with the results named by their call IDs. Use `null` for a content-named message ID and its one-based position when another message names it as parent. Include documents, events or repository lookups when the fixture states them, and the record accounting under `counts`: the number of records and, by record kind, those used, skipped (with the reason) and unreadable. `parser_outputs_match_the_hand_written_facts` parses each input whole, requires every byte consumed, compares the parse with its facts and names the differing fields. There is no snapshot of the full parser output.

For an export whose session ID is the content address of the complete file, use `null` for the session ID. The test computes the expected name directly from the input bytes.

For a Claude Code sidechain whose first record has no UUID, give its session or link endpoint as `{"sidechain_of":"claude-code:main-session","first_record":13}` with the one-based line number. The expected name comes from that record's canonical content.

## Test layout

- A module's unit tests are in `name/tests.rs` (more files in `name/tests/`), declared last with `#[cfg(test)] mod tests;`.
- Integration tests share one binary per crate, with areas as modules so the dependency graph links once. The engine's `tests/engine/main.rs` includes `passes`, `properties`, `faults` and `store`. The last exercises store queries over archives built by the engine. The application's `tests/e2e/main.rs` contains CLI, browser-host, onboarding, deadline and completion cases. Each area's other files stay beside its module. The sources use `tests/formats/main.rs`. The store's often-edited public-contract cases (the query compiler's, through `polylogue_store::query::compile` and the `fixture` feature) are in `tests/contract/main.rs`: editing one relinks that small binary instead of the store's 1,700-test unit binary. Tests that need private items stay unit tests.
- Examples with unit tests set `test = true` in their Cargo manifest. Test commands select runnable test targets by default; examples without tests are compiled by Clippy.
- Helpers that need a crate's private items stay in that crate behind its test feature. CLI and MCP behaviour is tested through the public commands.

**Waiting, never timing.** No test asserts elapsed time. A test of a deadline makes the peer stay silent until the client gives up, so only the deadline can end the wait; other tests wait for an event (a reply, a file, a closed connection). An import's reply means its rows are readable. A test that reads what the daemon found itself (at its start, or in a file the test wrote) first waits with `status --wait` until the daemon has caught up, and with `--after-changes` for a change it has not seen yet. Where the product offers no event to wait for (a background worker's progress, a file time that must advance), a test checks the observable condition repeatedly with a short sleep between checks; it still asserts no elapsed time. nextest's slow timeout ends a hung test.

## Properties

A test sits in the module of the area that owns its behaviour. The query language's shared tests live in common's [query-language](https://github.com/Sinity/polylogue-sinex-common/blob/master/crates/query-language/README.md) and run against Polylogue's catalog; the signal evaluator's conformance cases are in common's [signals](https://github.com/Sinity/polylogue-sinex-common/blob/master/crates/signals/README.md) and run against Polylogue's occurrence keys.

Generated cases use a fixed seed in the gate (`PROPTEST_RNG_SEED` in `.cargo/config.toml`), so a check passes or fails the same way on every run; a seed already in the environment overrides it. The scheduled `properties` workflow explores new cases with a random seed it prints, so a failure there can be rerun exactly. A counterexample worth keeping becomes a named example test beside the property (as in `arrival_orders.rs`'s `saved_cases`), not only a regressions-file seed.

These properties are required for every input; named tests identify existing coverage. A verification result states which cases ran:

- Appending to an input in steps gives the same rows as reading it whole (`append_equivalence`).
- The order in which inputs arrive, newest first or any other, does not change the result (`order_independence`, `session_facts_do_not_depend_on_arrival_order`).
- Every schedule of the same files gives the same stored view: Claude Code files, Codex rollouts and an export, written in any order and cut anywhere, with a restart, a rebuild, a capture interrupted before or after its commit, an index commit that fails, a parse that fails once, an append while the file is parsed, a file cut back, written again or gone, a rollout replaced by its compressed form, a new parser version, a new index built while a file is captured, rows committed to a tool database, and an export whose parse stops after its first delivery, beside a file whose parse always fails (`the_stored_view_is_the_expected_view`, `every_schedule_gives_the_view_of_a_whole_delivery`; `the_generator_reaches_every_listed_case` and `mixed_deliveries_reach_every_schedule_case` check that the generator produces each case).
- Two builds of the same files hold the same index rows, whatever the workers, the division into parts and the order of arrival; `polylogue_store::index_rows` compares two indexes table by table and lists each value it leaves out with the reason (`the_example_archive_built_twice_holds_the_same_rows`, `generated_sessions_built_twice_hold_the_same_rows`).
- The statements of several inputs about the same sessions give the same index rows in any order of arrival and division into transactions, with summaries derived or a table group recomputed on the way, a chain parsed again (also by a parser that fails) and a file rewritten and saved back (`any_arrival_order_and_division_gives_the_same_rows`, 32 generated worlds in the suite; particular sequences are tests of their own in `crates/store/src/writer/tests/arrival_orders/sequences.rs`). The same property runs over twenty thousand worlds when asked for by name: `cargo run -p xtask -- test -p polylogue-store --lib --run-ignored only --test-threads 1 -E 'test(twenty_thousand_generated_worlds)'`.
- A crash after each of append, sync and commit leaves only a state the open path resumes (it truncates an uncommitted segment tail), with no repair step (`crash_leaves_only_a_tail_at_each_product_commit_boundary`).
- Rebuilding the index (catch-up from an empty index) gives the same replies, and keeps authored records and paid vectors (`a_deleted_index_keeps_authored_rows_and_vectors`).
- An export imported into a fresh archive gives the same sessions, IDs and user state (`an_export_imported_into_a_fresh_archive_gives_the_same_sessions_ids_and_user_state`, `read_to_bundle_import_round_trip_preserves_structured_values_and_unknown_tool_fields`).
- The current revision of an authored record is a pure function of its revision links (`current_revisions`, `revision_standing`).
- Budgeted pages concatenate to the whole read (`fused_pages_concatenate_to_the_whole_answer`, `pages_of_every_size_concatenate_to_the_whole_answer`).
- Archived text renders inert in every format (`archived_html_and_dangerous_urls_stay_inert`, `archive_quotes_escape_roles_and_controls_without_changing_source`).
- Writes between pages neither repeat nor skip rows, and a rebuild retires the cursor (`writes_between_pages_neither_refuse_nor_repeat_rows`).
- Re-parsing the same bytes twice yields identical rows; the same query gives identical replies over CLI, socket, HTTP and MCP.

The generated Claude Code activity tests compare stored sessions and their inherited reads to a view computed independently from the activity. A fixed seed reaches equal timestamps, backwards time, split assistant responses, multiple text blocks, parent links, copied history, tools and results, compaction, sidechain records and UTF-8 cut inside a line. The engine reads those inputs whole and across arbitrary byte cuts, changes in arrival order, restarts and rebuilds. The smaller legacy-shaped session generator also retains its previously failing seeds.

## Fault points and crash tests

Crash tests stop the writer after each of append, sync and commit, and check that the next open resumes each state a crash can leave, losing only the uncommitted group ([architecture.md#durability](architecture.md#durability) owns the states).

Store unit tests always include the fault registry. The `faults` feature exposes it to tests in other crates. Only a test's own call to arm a named point activates it, in that process. The names checked by product code are declared in `crates/store/src/fault.rs`. Arming or checking an undeclared name is an error. Points sit at write steps (between commits, inside a group, during migration and catch-up) and at readers whose deadlines a test exercises. Shipped builds never enable the feature. Tests that check durability use a real filesystem.

## Scenarios

One end-to-end harness: the real `polylogue` binary runs as a daemon over a temporary archive built from a seeded template, driven through the CLI, MCP and the browser extension's native-messaging host, with replies compared to goldens. Harness behaviour is tested with fixture harnesses: stub binaries on `PATH` that record their argv, cwd and stdin, so sends, resumes and installs are checked without a real agent.

`the_daemon_reopens_the_archive_after_sigterm_and_sigkill` checks through the CLI that a standalone daemon lists and reads the original session after restart and lists a new session from a file written while the daemon was stopped.

**Isolation.** A run over synthetic data finds its inputs under a synthetic home. Every daemon and CLI a scenario, `cargo xtask run` or `bench tails` spawns runs in the `polylogue-sandbox` environment. It clears the inherited environment, points `HOME`, the XDG directories and `TMPDIR` under its root, and names a free web port. Its `PATH` starts with a directory of stand-ins for every declared harness program, each failing as a missing program does, so no sandboxed process runs a harness installed on the host. The tools discover inputs in their default locations within that environment ([development](development.md#a-daemon-to-probe)). `polylogue demo` and the first-build bench construct their engine configuration with the synthetic home and no root overrides, so the environment is not consulted (the bench's sample listing alone reads the root variables, to find the real inputs). The `sandbox` cases check it through the real binary: under a parent whose `HOME`, XDG directories, tool variables and `POLYLOGUE_LISTEN` point at a marker directory full of the tools' files, the daemon records only the sandbox's session and leaves the marker untouched, also while the default web port is taken, where its web reader listens on the sandbox's port; and `cargo xtask run` answers `status` from its scratch archive and leaves no process once stopped. The end-to-end tests go one step further than the sandbox, which passes the rest of `PATH` through: every process of a test's fixture, the daemon and its clients alike, has as its whole `PATH` a directory of links to the tools the tests name (Git, the shells whose completion is tested, and the few programs their shell lines and stand-in harness scripts run), with a test's stand-in harness directory before it when it has one. No harness is among them, so a test can start only a harness it stands in for, never one installed on the host with its real sessions and quota; starting one with no stand-in fails as not found, and a test holds that.

**Primary mode** is not built in this version, so no test runs against Sinex. The daemon tests check that start refuses a primary configuration or archive (`a_sinex_toml_asking_for_primary_mode_refuses_the_start`). When primary mode is built, its tests run Morrow against a real Sinex stack: the replies must equal standalone's, again after a rebuild from Sinex, and through backup and restore ([primary-mode.md](primary-mode.md)).

## Fuzzing

Mutation replay runs as an ordinary test: every golden case's input, changed by a fixed seeded set of byte edits (structural bytes replaced or inserted, cuts, deleted and repeated ranges), must parse to an outcome or a typed refusal without a panic and without claiming more bytes than it was given (`crates/sources/tests/formats/mutations.rs`). A failure names the case and the edit's seed.

Coverage-guided fuzz targets live in the workspace member `fuzz/` (`polylogue-fuzz`). Each asserts only that its input causes no panic and that a refusal is an error value:

- `import_bytes`: the first byte picks a file name from a fixed list of the golden cases' locations (and an export package), the rest is written there and imported into a new archive, through recognition, every origin's parser and bundle import. A parse failure reported as a bug fails the target.
- `reference`: text through the reference parser; a reference that parses prints and parses back to an equal one.
- `line`: words (one per line, standard input after a NUL) through the command line's parser; a request it makes prints as its command line, which reads back to the same request.

Seeds under `fuzz/seeds/<target>/` come from the neutral golden inputs and the parsers' tests; `seeds_replay_without_panic` replays them in the ordinary suite. `cargo xtask fuzz list` names the targets, `cargo xtask fuzz run TARGET --seconds N --memory-mb M --output DIR` runs one from its seeds through cargo-fuzz and keeps the corpus and any crash under `DIR`, and `cargo xtask fuzz replay TARGET INPUT --output DIR` runs one input. The scheduled `fuzz` workflow runs each target for a fixed time twice a day and uploads a crashing input; a crash becomes a fix with its input as a seed.

## Benchmarks

A change to the write path is judged by paired runs: the base and the change, run in alternation on one fixed sample of real inputs on one host under one memory limit and CPU set, compared by the median of their per-pair ratios with an interval. The benchmark drives the shipped `polylogue` binary through its command line. It records status and import replies, the writer's shutdown figures, and unit accounting. A full-size prediction comes from samples of three sizes, not from scaling one.

**The population.** `bench inventory ROOT (--discover POLYLOGUE | --listing FILE) [--imports FILE] [--message-counts TSV] --out DIR` reads a population root holding `home/` (a home with the tools' default directories) and `exports/` (provider export files), plus import items anywhere: `--imports` names a file with one absolute path (a file or a directory) per line, `#` starting a comment, each offered to `polylogue import` as it is. Use `--discover POLYLOGUE` to list the files the shipped binary discovers. `--listing` reads saved output from `polylogue dev discover ROOT/home --json`. With `--message-counts`, supply an index listing of origin, native session ID and message count, as tab-separated columns, to report and sample by session length. Each file gets its origin, its group (a Claude Code session with its subagents and tool results is one group), its format era (the half-year of the first date in its name or its first 4 KiB, else its modification time) and its compression. Exports are read from their zip directories, and each export lists the bytes of members identical (name, CRC-32, size) to an earlier export of the same provider. `DIR` gets `inventory.jsonl` (one row per file), `population.json` and `summary.json`: files and bytes by origin, era, origin and era, size band and compression, the five largest groups per origin, and the exports.

**Samples.** `bench sample --inventory DIR --size 1G|5G|20G --seed N --out DIR [--name NAME] [--trace FILE]` copies a draw into `OUT/NAME` in the population's layout (reflinks where the filesystem allows; databases through SQLite's online backup) and writes `manifest.json`: every entry with its part, group, origin, era, size and BLAKE3, the manifest hash, and a report of the sample against the population by stratum and size band. Entries come in four parts:
- **Body.** Groups get a share of the sample by origin and format era, or by origin, session-length band and year when message counts are available. Each size band draws groups in a seeded order within the remaining share.
- **Tail.** Groups of at least 64 MiB and sessions with more than 10,000 messages. With message counts, the selected tail groups spend their own stratum's share before the body is drawn. When an origin's long sessions all exceed their share, the smallest eligible long session is included and the report names the excess. The report also lists omitted large groups.
- **Exports.** Packages in order from oldest to newest, up to 15% of the target size per provider and 30% overall. Explicit import paths keep their original basenames under separate directories because format recognition can depend on the name.
- **Traced files.** The groups an append trace names for `bench appends`.

A workload checks the manifest hash and each input's length and BLAKE3 hash before launching the daemon. A sample is drawn once into a new directory.

**Workloads.** Each run reflinks the sample's home and exports into its own run directory, so the daemon may write into its home without changing the sample. This isolates the files but does not flush system caches. When the benchmark creates an archive or a separate index directory it requests the daemon's usual Btrfs setting before the copy. Compare `conditions.no_cow_flag` for the actual archive and index databases across runs. A null flag means the filesystem or host did not report it. Failed read probes keep the reply's diagnostic notes, including the stage of a timeout when known. The daemon runs as `polylogue --archive RUN/archive --state-home RUN/home/.local/state daemon` in a transient systemd user unit with `--memory-max` (`MemoryMax`, no swap) and `--cpus` (process affinity). Its priority is set for the run only, by `--io-weight` (default 100), `--io-class` (`best-effort`, `realtime`, `idle`; default `best-effort`), `--io-level` (0 to 7; default 4), `--cpu-weight` (default 100) and `--nice` (default 0), so a measurement runs at normal priority while its job and the running daemon keep their low one; the values are recorded in each result's `conditions.priority`. Under AgentCTL the unit joins the job's slice and is bound to it. Its environment is cleared except for the run's home, whose XDG data and state directories stay at their defaults. The unit's accounting gives CPU-seconds, block-device bytes read and written, and peak memory. When `perf` is installed, the daemon runs under `perf stat` for its user-space instruction count.
- `bench cold --sample DIR --binary PATH`: a fresh archive. The exports are offered at the start, in order. Every `--poll-seconds` (default 10) the run records `status --details`, the count and latest activity of visible sessions for every origin in one query (`sessions | group by origin | agg count(), max(last_active)`) in `progress.jsonl`. It also records the size of each top-level entry of the archive directory, for write rates per file. Milestones come from status's `missing` list: parsed when nothing unread is missing (`files_not_read`, `new_lines_not_read`, `files_read_again`, `index_building`, and `folders_being_checked` until the first check of the watched folders has ended), search complete without `search_text`, summaries complete without `session_details`. Once the imports have returned, each poll is a `status --wait` that answers as soon as the daemon has caught up, and the run ends at the first status whose `caught_up` holds (its index has taken in the archive's latest commit and nothing is pending), at the requested measurement window, or at `--timeout-seconds`. Three consecutive missing status replies, a resource sampling failure or daemon exit stop the run early. Only `caught_up` establishes convergence and the milestones before it are measurements. An export is offered again only when no reply came. Every attempt's exit status and standard error are recorded, along with the final reply's failure or missing work. An import that fails, refuses inputs, or reports unreadable records makes the run `imports_incomplete` after the accepted work is done. If the walk falls short of the sample's file or byte counts for any watched origin, the report lists the gaps and withholds the convergence time. The totals can reveal omissions but cannot prove individual file identity. `--reads-per-minute N` alternates a listing, a session read when available and a search. Search uses a word from the first title or `test` when the title supplies none.
- `bench cold --population --sample INVENTORY ...`: the whole population a `bench inventory` directory lists, read where it lies: no draw, export caps or copies. The population's home must already be read-only, such as a read-only bind mount of a live home; the run refuses a writable one. The daemon keeps its own state and data in the run, so a live home's spools are not read as sources. Its exports are offered from the population root. Files that change during the run are part of what it reports.
- `bench reindex --archive DIR <cold options>`: a whole index rebuild. There is no source walk to wait for. Parsing and search can finish while session summaries still have work. The driver copies the stored record, excluding entries matching `--index` (by default `index`, `index.db*` and `search-*`); an archive kept without its index is copied whole. The daemon rebuilds from the stored originals with source discovery off. The input-byte ratios use the archive’s logical stored bytes. Repeat `--at CONDITION` to exercise restart during this same stored replay. `--in-place` runs on the `--archive` home itself instead of a copy: a disposable writable home without an index, such as a filesystem snapshot made for the run; the driver never removes it. `bench reparse --in-place` likewise runs on a disposable home that holds its index. Client probes run with their normal request deadlines.
- `bench reparse --archive DIR <cold options>`: opens a copy of a converged archive with its index. Use `--upgrade` with an index the previous release finished to let the candidate's actual version and schema rules select the work. To isolate the cost of replacement at one version, omit `--upgrade`. The driver then marks the copy's chains as parsed by another version. Repeat `--origin NAME` to limit that forced work to selected formats. The daemon starts with source discovery off and follows ordinary catch-up. The run records its mode and selected origins, and `reparse.chains` counts forced invalidations where requested. The input-byte ratios use all logical stored bytes. Report the affected chains and their logical bytes separately for a release upgrade.
- `bench restart --at CONDITION ... <cold options>`: a cold run whose daemon is killed (SIGKILL) when a condition first holds, and started again on the same archive. Conditions: `seconds:N`, `stored:FRACTION` (of the sample's bytes), `messages:N`, `doing:TEXT` (a daemon thread's current work). Each stop records the first status answer, the first measured stored-byte and message counts, and the cost to reach the counts observed before the kill. When the first answer has no counts, whether it already shows the previous counts is unknown.
- `bench trace HOME --out FILE --seconds N` records, for N seconds, every size change of a file under a home: times, paths and sizes, never content. `bench appends --sample DIR --trace FILE [--speed X]` cuts each traced file in the run's home to its size when the trace began, lets the daemon converge, then replays the changes at their recorded times from the sample's own copies. A write counts as read at the first status poll (every `--poll-milliseconds`, default 250) after it that shows the daemon caught up at a later index position. The result records the visible message counts before and after the trace, and the daemon's work during the trace, including source bytes stored and prefix bytes compared. Dirty pages are written back before the I/O counters are read at the start of the replay and again at its end, so the replay is charged with its own writes and not with what the load left unwritten. Exports are not imported in this workload. `--reads-per-minute N` times reads during the replay as `bench cold` does. Besides the replay's resource figures it reports the messages made readable per second from the first write until the last write was read (`messages_per_second`), the writer's [append cost](operations.md#append-cost) the replay added by session size (`append_cost.BUCKET.{batches,messages}`, and for VM steps, pages read and rows written the mean per message and the median over its batches, `append_cost.BUCKET.vm_steps_per_message[_median]`), the batches it could not attribute, and the process's `counters` at the end.
- `bench appends --settle-only` and `bench appends --base`: the serving path on a full-size base. A cost that grows with what is already indexed is invisible in a sample converged from empty, so the same replay runs on a settled base. `bench appends --sample DIR --trace FILE --settle-only` converges on the sample with the traced files cut to their sizes when the trace began (the suffixes the trace will append are held back), keeps the run directory and replays nothing: that directory is the base, built once per sample, trace and index generation; a full-size base comes from a full-size sample. `bench appends --sample DIR --trace FILE --base RUN_DIRECTORY [--speed X] [--reads-per-minute N]` then clones the base's archive and index by reflink into the run (refused where the filesystem cannot clone or the run directory is on another one, never copied), uses the base's home where it lies because the archive names each file by its path there, cuts the traced files back to their start sizes in place, and replays the trace on the ordinary serving path. A base serves one run at a time. The results separate the clone (`clone_seconds`), the first status answer (`ready_seconds`) and the settle before the replay (`initial_converged_seconds`) from the replay itself; `conditions` record the base, the memory limit and CPU set, the copy-on-write attribute of the copied databases and the extent count of `index.db` at the end. The quantum is the trace: its length divided by `--speed` sets the run's time.
- `bench start --archive DIR --out DIR --binary PATH`: a reflink copy of an existing archive, opened twice with no sources, cold then warm. Each start is timed to its first status answer and its first read, and the daemon's own opening steps are copied from its log.

`--out` defaults to `SAMPLE/runs` for measurements that take a sample. The daemon uses a short, private runtime directory for its socket, separate from the report path. The directory is removed when the run finishes. For cold, restart, reindex, append and startup measurements, `--index-root DIR` puts each private index on the filesystem of the existing directory `DIR`. The run directory holds the archive and source copies while the benchmark runs. It keeps the logs and results. `--keep-archive` also retains the copies and the private index for a later reindex, startup or tail measurement.

**Results files.** Every run writes `OUT/RUN.json` in schema `polylogue-bench-result/1`. Its keys are `workload`, `run`, `finished_unix`, `binary` (path, BLAKE3, version), `sample` (name, manifest hash, files, bytes, or the archive for `start`), `conditions` (memory limit, CPU set, wrapper, and the workload's options), `outcome` (`completed`, `window`, `imports_incomplete`, `timeout`, `daemon_exited`, `missing_status`, `aborted`), `figures` (each with `kind` `work` or `time` and its `value`, null when unknown) and `detail` (the workload's own record: imports with their times and session counts, restarts, the final status, the daemon's opening steps, the lines it logged after being asked to stop, and host load). Work figures count what was done: CPU-seconds, instructions, bytes read and written per input byte, peak memory, how often the daemon's memory reached the unit's limits (`memory.max_events`, `memory.high_events`, `memory.oom_kills`, from the cgroup's `memory.events`), CPU-seconds per kind of daemon thread (`thread.writer_cpu_seconds` for the index writer, `thread.parse_cpu_seconds` for the parse workers) and the process's CPU-seconds, resident anonymous and file memory, swap and peak resident set (`process.*`), all from the `counters` of the last status, archive bytes per input byte and per archive entry (`files.NAME_per_input_byte`), sessions and messages, the daemon's own counters since it started (`product.*`, from status's `since_start`), and the writer's shutdown counts (`writer.*`). Writer pages, statements, database steps and content decodes are normalized by messages processed by the writer. Unit writes per stored message use the final logical message count. Time figures follow: seconds per pipeline stage as the daemon timed them (`stage.NAME_seconds`, from the same `counters`), first status answer, parsed, search complete, summaries complete, converged, first listed session and first listing of the session that is newest at the end, per origin, each import, read latency by class (p50, p95, largest), and wall time.

**Pairs and comparison.** `bench pair --before LABEL=PATH --after LABEL=PATH --out DIR [--pairs 6] WORKLOAD <workload options>` runs the workload for both builds in alternation, starting with a different build on alternate pairs. It writes each build's runs under `DIR/pair-ID/LABEL/` and the comparison to `DIR/pair-ID/comparison.json`. `bench compare A B` compares two results files, or two directories whose runs are paired in name order. For each figure, work figures first, it gives both medians, the median of the per-pair ratios B/A, and an interval for that median taken from the order statistics of the ratios, with the interval's coverage. Six pairs give [smallest, largest] at 96.9%; five or fewer reach less than 95%, and the coverage says so. The comparison reports "B lower" or "B higher" when the interval excludes 1, else "no difference shown". Runs need the same sample and conditions, with no profiler. Both must complete or both must reach the same requested measurement window. The comparison runs after each pair so a failure stops further runs. CPU-seconds and instructions vary far less between repetitions than wall time (0.6% against 21% over three repetitions of one 3 GB build on 29 November 2026), so they detect small changes first.

**What a sample size predicts.** A 1 GB run takes minutes and catches changes in work per byte and in which origin becomes readable first. Larger draws can include more long sessions and overlapping exports, and can grow an index beyond what the index writer's page cache holds. Check each sample's population report before drawing a scaling conclusion. Fitting each stage's figure against the three sizes (`a * bytes^b`) predicts the full population and shows which stages grow faster than their input. A stage's exponent above about 1.1 is a scaling problem in itself.

Besides these, the measured behaviour is interactive reads, the CLI latency classes end to end ([latency classes](operations.md#latency-classes)) and idle I/O over 10 minutes. No command measures idle I/O yet, nor recomputing one group of derived tables.

**Readers.** `bench readers --side LABEL=BINARY=ARCHIVE --side LABEL=BINARY=ARCHIVE --out DIR [--sessions N] [--every-session] [--message ID]…` compares what two builds answer over the same inputs, each from the archive it converged itself (`bench cold --keep-archive`), so the two indexes may be laid out differently. It compares the status counts; `v1_sessions` and `v1_links` whole; the chosen sessions (the largest and those in the middle by size) read to their end page by page, and their rows in `v1_messages` and `v1_tool_calls` (`--every-session`: every session's); session listings; queries, measurements and aggregates; word searches with their snippets; and substring searches over tool call commands and paths. Request and run identities, clocks, cursors and store positions are left out of the comparison. Each call is then timed on both builds: once right after the daemon starts on an archive whose files were dropped from the file cache, then three times more, with the SQLite steps the daemon spent ([development](development.md#profiling)) and the budget of the call's latency class ([operations](operations.md#latency-classes)). Each `--message ID` selects a message whose full reading and source trace must match page by page. A failed timed call on either build, cold or warm, also fails the comparison. With an index on a second filesystem, pass `--index-root DIR` on that filesystem so both private index copies can share blocks with their sources. The report is written to `readers.json`. The comparison keeps this report and its daemon logs and releases both private copies.

**Tails.** `bench tails --archive DIR --binary PATH` serves a private copy of an archive, made beside it so the copy shares its blocks, without sources and with a cleared environment, and times the last two pages of the largest sessions, and of named ones, on the first request after a restart (once the daemon has caught up) and three times more. A read that continues from a cursor it gave before, a request that is not answered, and a daemon that exits other than successfully when asked to stop fail the run. The copy is removed when the run ends.

**Reads.** The read benchmark generates one 16 MiB session and eight small ones with the testkit builders, checks that a complete read holds every message once in order, that windows at the first, middle and last positions match it, and that repeated windows render the same bytes, then reports daemon start, the first request after each restart and later requests (median and p95), page counts and daemon memory.

**Real client workload.** `bench reads --manifest PATH --build BASE=PATH --build CHANGE=PATH --browser PATH` serves two differently sized offline archive copies through the exact named binaries. Each client gets a fresh reflink on the same filesystem using managed scratch, with a new daemon and empty client configuration. The private manifest has a `corpora` array. Each corpus gives a `name`, an absolute `archive` path, and `scenarios`. A scenario gives its `name`, explicit `selection`, browser-relative `web` path, an `expect` text or reference that the reply must contain, and `budgetMs` from the latency table. Use `webBudgetMs` for a browser paint target. A transcript case uses `kind: "read"` and optionally `tokens`. `page: 2` measures the actual continuation after loading the first page. Recent cases use fixed time bounds so the arms see the same inputs. Keep the manifest and its expected texts private.

The report times daemon startup separately and gives a cold archive up to two minutes to open its socket. The first scenario's first request measures the new process before deliberate warm-up. The report includes pre-start index residency so process startup is not mistaken for evicted file pages. Every later scenario primes its request before measuring 20 warm repetitions by default. A percentile requires the full set of verified replies; incomplete runs still show every attempt and failure. CLI and MCP compare the ordered typed content as well as the expected text. The headless Chrome run follows the rendered navigation and checks that the visible page contains it. Reports keep sample timings, outcomes, answer digests, misses, host load, and both executable revisions in native benchmark history. On Linux the report records daemon and status-worker I/O and CPU over each timed request and the arm as a whole. Those counters can include overlapping background work. The status log's completed slow statements give additional worker context. Run through the existing `measure` operation on isolated copies while leaving the live daemon undisturbed.

The [landing queue](development.md#landing) runs the merge check (lint,
build and affected tests) on the host before merge. The scheduled `check`
workflow runs the whole `cargo xtask check` on master four times a day and
uploads available JUnit reports as `junit-test`. Use
`gh run list --workflow check.yml` to find those runs.

### Measuring a stored archive

Use `bench pair` and `bench compare` for two builds, including builds on
a disposable snapshot. With `reindex` or `reparse --upgrade`, use `--stored`
and point both `--archive` and `--sample` at that one archive root. The two
runs work on separate copies. In an isolated service use `--within-unit`
to inherit its resource limits and network isolation. Use absolute paths
to the executables and keep the reports private.

For a short comparison run `bench pair --before old=PATH --after new=PATH
--pairs 1 --out DIR reparse --upgrade --stored --within-unit --sample ROOT
--archive ROOT --window-seconds 15 --poll-seconds 2`. The interval starts
at launch. The archive identity, input catalog and its log identify the stored sample. Only windows of the same duration are comparable. A slow
writer statement is logged after one second. Its longest execution plus
one second for each other logged execution gives a lower bound. A window
fails when one statement occupies at least a third of it and that bound
is more than 1.5 times the largest bound in the earlier build. The error
names the statement. Nested calls can overlap, so do not sum them.
This is a stop condition for an expensive rebuild. One pair can show that
a statement already occupied the time budget, even under load. It cannot
establish a speed difference. The same lower bound is reported as a time
figure with the usual quiet-run and interval rules. With inherited limits
the amount of unrelated host activity is unknown.

Stored archives already contain their original bytes. A restart at `stored:FRACTION` requires a capture workload.

Compare a smaller cut to completion with the same pair command using
`reindex` without a window. Use the full cut and a 60-second window for
reads under load with `reparse --upgrade --reads-per-minute 12`.
For a complete rebuild run `bench profile --tool perf reindex --stored
--within-unit --sample ROOT --archive ROOT --binary PATH --out DIR
--writer-profile --expected-messages N --timeout-seconds 3600 --keep-archive`. Supply the
independent count for that cut. Check search, summaries, composition and
common reads before adopting the index. An interval cannot establish
convergence.

The progress file tracks visible messages and pending work. Three missing
status replies end a run. In the enclosing service, `resources.jsonl`
records scheduler time and wait channels by thread, memory, CPU and I/O.
With `--writer-profile`, instrumented daemons write `writer.json` from the writer's SQLite trace,
including execution counts, VM and full-scan steps, busy waits, log frames
and query plans. The `sqlite.*` figures cover the entire writer connection, with rates per visible message on a completed rebuild. The `writer.*` figures still cover the work of the writer per message it processed. Earlier builds lack the SQLite profile. A complete profiled
run with an expected count requires writer measurements.

### Convergence release acceptance

Before queueing a release, note what it makes Polylogue compute again: for a
parser change, the origins and stored chains the new version reaches; for an
index rule or schema change, the groups that are emptied and the groups that
depend on them. When that reaches a large part of the archive or noticeably
changes how long catch-up takes, measure it before release on a bounded,
representative sample on the reference host, and hold the pull request
while the result is pending. A measurement of the same code, the same work
and the same sample can be reused.

Run `bench cold` (sources read into an empty archive), `bench reindex` (the
same sample's stored originals into an empty index, discovery off) and, for
an upgrade, `bench reparse --upgrade` from the previous release's finished
index. Compare the results with the ordinary reader against what the change
should produce.

Report the time until messages are visible, search is complete and
summaries are computed; the logical bytes affected; disk reads and writes;
CPU; peak memory; and the stage that limits the rate. Cover the main
affected origins and long or overlapping chains. Check source ranges, which
statement supplies each field, foreground latency and reads of recent
sessions. Add files during the run and check that they are kept once and
caught up. Where the change can affect them, check a read pinned to an
older position and a restart at the changed boundary. Report the fixed
sample and files added during the run separately.

Link the private measurement from the release evidence and apply the
[targets](architecture.md#targets). A run stopped early shows only the work
done by then. Scaling claims need several sample sizes; keep a full run for
a structural change that needs it.

## Row dictionary

`crates/store/src/encoding/rows.dict` compresses index rows. It is generated only from the synthetic samples in `crates/store/examples/row_dictionary/samples.rs`, and `row_dictionary_rebuilds_from_its_samples` confirms that it reproduces from them; `cargo run -p polylogue-store --example row_dictionary PATH` regenerates it. Changing it is an index format change. Archive records never depend on it.

## Disposable Codex connection

To check reuse and recovery with the native app-server, set `native` to the
absolute path of a Codex executable supporting `app-server --listen unix://`.
Use the executable itself so no package launcher tries to install software in
the empty home. The test starts no turn and uses no account.

```sh
agentctl job start --project "$PWD" exec -- env POLYLOGUE_TEST_CODEX="$native" \
  cargo xtask test -p polylogue --lib --run-ignored all -E 'test(a_disposable_codex_app_server)'
```
