# Testing

How Polylogue is tested: the test archives (Morrow and independent goldens), the test layout, the properties tested, fault points and crash tests, end-to-end scenarios, fuzzing, benchmarks and their figures, and the row dictionary.

The commands that run all of this, are in [development.md](development.md); the standard every test is held to is in [AGENTS.md](../AGENTS.md). The parser contract that goldens check is [archive.md#parsing](archive.md#parsing).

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

Each parser fixture in `examples/sources/<origin>/<case>/` holds its input, the path it would have under a home directory, and a hand-written `facts.json`. Write the facts from the input and the format rules. State sessions and links, messages in source order with roles, text, times and parents, and tool calls with the results named by their call IDs. Use `null` for a content-named message ID and its one-based position when another message names it as parent. Include documents, events or repository lookups when the fixture states them, and the record accounting under `counts`: the number of records and, by record kind, those used, skipped (with the reason) and unreadable. Optional `aliases` lists the names of other sessions that each session claims, and `unknown_kinds` checks the total number of unrecognized discriminator values. `parser_outputs_match_the_hand_written_facts` parses each input whole, requires every byte consumed, compares the parse with its facts and names the differing fields. There is no snapshot of the full parser output.

For an export whose session ID is the content address of the complete file, use `null` for the session ID. The test computes the expected name directly from the input bytes.

For a Claude Code sidechain whose first record has no UUID, give its session or link endpoint as `{"sidechain_of":"claude-code:main-session","first_record":13}` with the one-based line number. The expected name comes from that record's canonical content.

## Test layout

- A module's unit tests are in `name/tests.rs` (more files in `name/tests/`), declared last with `#[cfg(test)] mod tests;`.
- Integration tests share one binary per crate, with areas as modules so the dependency graph links once. The engine's `tests/engine/main.rs` includes `passes`, `properties`, `faults` and `store`. The last exercises store queries over archives built by the engine. The application's `tests/e2e/main.rs` contains CLI, browser-host, onboarding, deadline and completion cases. Each area's other files stay beside its module. The sources use `tests/formats/main.rs`. The query compiler’s public tests share one small binary in `crates/store-contract/tests/contract`. That package asks for the store’s `fixture` feature. A self-dependency in the store would build the store library again for every unit-test build that changes its implementation. Tests that need private items stay unit tests.
- Examples with unit tests set `test = true` in their Cargo manifest. Test commands select runnable test targets by default; examples without tests are compiled by Clippy.
- Helpers that need a crate's private items stay in that crate behind its test feature. CLI and MCP behaviour is tested through the public commands.

**Cases.** A test of what a reader is shown is a case: an input and the answer, written by hand. The checker of its door brings the input to the archive in several ways, requires the same index rows of each and asks the reader every time, so a case says nothing about order, restarts or rebuilds. Several promises over one input are one case.

- `polylogue_store::fixture::arrivals::check` takes what parsers said (a `World` of inputs, their earlier contents and parses) and builds it once from empty, in its own order committed after each arrival, and in reverse committed once. A case about order asks for more (`Orders::Every` for all orders of a small world), one about restarts for a restart, and `Case::after` states what is shown when only some have arrived. For the rules of composition.
- `polylogue_testkit::check` takes tools' files (`FileCase`) and gives them to the real engine whole, in reverse and cut in two, by any extra `Schedule`, and again from an empty index with the files gone. Archives that hold the same revisions must have the same index rows; one that stored a file in other pieces has other chains, and must show and find the same. A path that occurs again is the file saved with other contents. For parsers and capture.
- `examples/cases/NAME.toml` is a `FileCase` written as data: files, ways to deliver them, among them a store that fails, is killed or is held at a declared fault point, or an archive left for an empty one, and the facts a reader is shown. An edit to one needs no build. `cargo xtask scenarios --case NAME` runs it and names the line of the first fact that differs; its [README](../examples/cases/README.md) has the format. Prefer it to a `FileCase` in Rust unless the case generates its files or checks something its facts cannot state.

What a case cannot say stays a test of its own: how much work a step does, a transaction that fails, what a cursor held across a write reads.

**Waiting for behaviour.** Check process exit by observing the exit and reattachment by sending the next prompt. Measure latency bounds in benchmarks. A test may check that a configured waiting period did not end early or use a timeout to stop a hung fixture. A test that bounds work compares the SQLite steps at a small and a large size, from `store::fixture::steps` or a request's `ReadLimit::sqlite_steps`, and pins no exact count. A test of a deadline makes the peer stay silent until the client gives up, so only the deadline can end the wait; other tests wait for an event (a reply, a file, a closed connection). An import's reply means its rows are readable. A test that reads what the daemon found itself (at its start, or in a file the test wrote) first waits with `status --wait` until the daemon has caught up, and with `--after-changes` for a change it has not seen yet. Where the product offers no event to wait for (a background worker's progress, a file time that must advance), a test checks the observable condition repeatedly with a short sleep between checks; the assertion concerns the observed condition. nextest's slow timeout ends a hung test.

## Properties

A test sits in the module of the area that owns its behaviour. The query language's shared tests live in common's [query-language](https://github.com/Sinity/polylogue-sinex-common/blob/master/crates/query-language/README.md) and run against Polylogue's catalog; the signal evaluator's conformance cases are in common's [signals](https://github.com/Sinity/polylogue-sinex-common/blob/master/crates/signals/README.md) and run against Polylogue's occurrence keys.

Generated cases use a fixed seed in the gate (`PROPTEST_RNG_SEED` in `.cargo/config.toml`), so a check passes or fails the same way on every run; a seed already in the environment overrides it. The scheduled `properties` workflow explores new cases with a random seed it prints, so a failure there can be rerun exactly. A counterexample worth keeping becomes a named example test beside the property (as in `arrival_orders.rs`'s `saved_cases`), not only a regressions-file seed.

The fresh seed also exercises the application library’s generated query and composition tests and the read-option round trip. The generator coverage test checks a fixed sample for all boundary kinds. Individual random samples need not include every kind.

The scheduled arrival-order jobs draw independent cases on each thread and print the failing case. They share one nextest archive of the store library tests. Each runner checks out the same revision for the nextest timeouts and runs one ignored test in the pinned shell. To rerun one part locally, use the twenty-thousand-world command below with the part name appended inside the filter, for example `test(twenty_thousand_generated_worlds::seventh)`. This draws fresh cases.

These properties are required for every input; named tests identify existing coverage. A verification result states which cases ran:

- Appending to an input in steps gives the same rows as reading it whole (`append_equivalence`).
- The order in which inputs arrive, newest first or any other, does not change the result (`order_independence`, `session_facts_do_not_depend_on_arrival_order`).
- Every schedule of the same files gives the same stored view: Claude Code files, Codex rollouts and an export, written in any order and cut anywhere, with a restart, a rebuild, a capture interrupted before or after its commit, an index commit that fails, a parse that fails once, an append while the file is parsed, a file cut back, written again or gone, a rollout replaced by its compressed form, a new parser version, a new index built while a file is captured, rows committed to a tool database, and an export whose parse stops after its first delivery, beside a file whose parse always fails (`the_stored_view_is_the_expected_view`, `every_schedule_gives_the_view_of_a_whole_delivery`; `the_generator_reaches_every_listed_case` and `mixed_deliveries_reach_every_schedule_case` check that the generator produces each case). The last property is seven tests that draw the same cases and check a seventh each, so they run side by side.
  Schedules with a tool database end with two observations of the unchanged files so capture includes the final committed rows before the rebuild comparison (`delivery_includes_the_last_database_rows`).
- Two builds of the same files hold the same index rows, whatever the workers, the division into parts and the order of arrival; `polylogue_store::index_rows` compares two indexes table by table and lists each value it leaves out with the reason. Two indexes of one archive must name the same chain and revision numbers (`an_index_built_again_from_its_archive_holds_the_same_numbers`); between two archives, which number their own entries, a chain is compared by its place among its input's chains. The comparison says which it did (`the_example_archive_built_twice_holds_the_same_rows`, `generated_sessions_built_twice_hold_the_same_rows`). For prose and tool output, the comparison streams each entry’s indexed terms and positions into a digest beside its stable owner. Swapping equal-length postings or changing phrase order changes those rows even when the vocabulary totals agree.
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

The mixed generator records Codex answer IDs and text, copied answers in prefix order, token counts and the IDs kept by compaction before delivery. It checks them against physical sessions, inherited reads and events on whole and scheduled deliveries and after rebuild. `copied_answer_then_first_child_reply` cuts after the copied token report and tries both parent and child first. `fork_across_an_append` checks the first compaction point on a plain fork and hook spool events delivered together or in appends.

`rollout_retraction` rewrites a legacy rollout as paginated history, delivers the continuation page first and last, and also starts with only the rewritten history. It checks the child’s own turns, copied prefix, rollback event, older bytes and rebuilt view. `export_swap` checks both import orders after each ChatGPT export. The newer export revises one shared prompt and includes a branch with a tool result listed before its call, a cycle in the child lists and an image.

`delivery_includes_the_last_database_rows` compares every archived ID and body with the committed rows before reopening. Sorting both lists retains duplicates, so a repeated row cannot stand in for a missing one.

## Fault points and crash tests

Crash tests stop the writer after each of append, sync and commit, and check that the next open resumes each state a crash can leave, losing only the uncommitted group ([architecture.md#durability](architecture.md#durability) owns the states).

A crash test arms `Action::StopProcess` in the child and calls `fault::kill_at` in the parent. The parent must witness the stop, kill the child and confirm its exit by signal before reopening the archive. A child that finishes the action calls `fault::missed_stop`. That fails a named case and is distinct from a child that panicked. The restart tests use `fault::kill_on_stop` to collect the points their scenario actually reaches and compare that set with the expected points.

Store unit tests always include the fault registry. The `faults` feature exposes it to tests in other crates. Only a test's own call to arm a named point activates it, in that process. The names checked by product code are declared in `crates/store/src/fault.rs`. Arming or checking an undeclared name is an error. Points sit at write steps (between commits, inside a group, during migration and catch-up) and at readers whose deadlines a test exercises. Shipped builds never enable the feature. Tests that check durability use a real filesystem.

## Scenarios

One end-to-end harness: the real `polylogue` binary runs as a daemon over a temporary archive built from a seeded template, driven through the CLI, MCP and the browser extension's native-messaging host, with replies compared to goldens. Harness behaviour is tested with fixture harnesses: stub binaries on `PATH` that record their argv, cwd and stdin, so sends, resumes and installs are checked without a real agent.

`the_daemon_reopens_the_archive_after_sigterm_and_sigkill` checks through the CLI that a standalone daemon lists and reads the original session after restart and lists a new session from a file written while the daemon was stopped.

**Isolation.** A run over synthetic data finds its inputs under a synthetic home. Every daemon and CLI a scenario, `cargo xtask run` or `bench readers` spawns runs in the `polylogue-sandbox` environment. It clears the inherited environment, points `HOME`, the XDG directories and `TMPDIR` under its root, and lets the daemon bind an ephemeral loopback port. Its `PATH` starts with a directory of stand-ins for every declared harness program, each failing as a missing program does, so no sandboxed process runs a harness installed on the host. The tools discover inputs in their default locations within that environment ([development](development.md#a-daemon-to-probe)). `polylogue demo` and the first-build bench construct their engine configuration with the synthetic home and no root overrides, so the environment is not consulted (the bench's sample listing alone reads the root variables, to find the real inputs). The `sandbox` cases check it through the real binary: under a parent whose `HOME`, XDG directories, tool variables and `POLYLOGUE_LISTEN` point at a marker directory full of the tools' files, the daemon records only the sandbox's session and leaves the marker untouched, also while the default web port is taken, where its web reader serves the address it reported; and `cargo xtask run` answers `status` from its scratch archive and leaves no process once stopped. The end-to-end tests go one step further than the sandbox, which passes the rest of `PATH` through: every process of a test's fixture, the daemon and its clients alike, has as its whole `PATH` a directory of links to the tools the tests name (Git, the shells whose completion is tested, and the few programs their shell lines and stand-in harness scripts run), with a test's stand-in harness directory before it when it has one. No harness is among them, so a test can start only a harness it stands in for, never one installed on the host with its real sessions and quota; starting one with no stand-in fails as not found, and a test holds that.

**Primary mode** is not built in this version, so no test runs against Sinex. The daemon tests check that start refuses a primary configuration or archive (`a_sinex_toml_asking_for_primary_mode_refuses_the_start`). When primary mode is built, its tests run Morrow against a real Sinex stack: the replies must equal standalone's, again after a rebuild from Sinex, and through backup and restore ([primary-mode.md](primary-mode.md)).

## Fuzzing

Mutation replay runs as an ordinary test: every golden case's input, changed by a fixed seeded set of byte edits (structural bytes replaced or inserted, cuts, deleted and repeated ranges), must parse to an outcome or a typed refusal without a panic and without claiming more bytes than it was given (`crates/sources/tests/formats/mutations.rs`). A failure names the case and the edit's seed.

Coverage-guided fuzz targets live in the workspace member `fuzz/` (`polylogue-fuzz`). Each asserts only that its input causes no panic and that a refusal is an error value:

- `import_bytes`: the first byte picks a file name from a fixed list of the golden cases' locations (and an export package), the rest is written there and imported into a new archive, through recognition, every origin's parser and bundle import. A parse failure reported as a bug fails the target.
- `reference`: text through the reference parser; a reference that parses prints and parses back to an equal one.
- `line`: words (one per line, standard input after a NUL) through the command line's parser; a request it makes prints as its command line, which reads back to the same request.

Seeds under `fuzz/seeds/<target>/` come from the neutral golden inputs and the parsers' tests; `seeds_replay_without_panic` replays them in the ordinary suite. `cargo xtask fuzz list` names the targets, `cargo xtask fuzz run TARGET --seconds N --memory-mb M --output DIR` runs one from its seeds through cargo-fuzz and keeps the corpus and any crash under `DIR`, and `cargo xtask fuzz replay TARGET INPUT --output DIR` runs one input. Ordinary builds include all three targets. Sanitizer runs and replays use each binary’s `required-features` so only the line target compiles the CLI. The scheduled `fuzz` workflow runs each target for a fixed time twice a day and uploads a crashing input; a crash becomes a fix with its input as a seed. To check a fix on a new revision, select just the affected target in the manual workflow. Hosted fuzz builds use 64 codegen units with local ThinLTO off, line tables and optimization level 1 to reduce compiler work on large instrumented crates. The release package keeps its own profile.

## Benchmarks

A change to the write path is judged by paired runs: the base and the change, run in alternation on one fixed sample of real inputs on one host under one memory limit and CPU set, compared by the median of their per-pair ratios with an interval. The benchmark drives the shipped `polylogue` binary through its command line. It records status and import replies, the writer's shutdown figures, and unit accounting. A full-size prediction comes from samples of three sizes, not from scaling one.

**The population.** `bench inventory ROOT (--discover POLYLOGUE | --listing FILE) [--imports FILE] [--message-counts TSV] --out DIR` reads a population root holding `home/` (a home with the tools' default directories) and `exports/` (provider export files), plus import items anywhere: `--imports` names a file with one absolute path (a file or a directory) per line, `#` starting a comment, each offered to `polylogue import` as it is. Use `--discover POLYLOGUE` to list the files the shipped binary discovers. `--listing` reads saved output from `polylogue dev discover ROOT/home --json`. With `--message-counts`, supply an index listing of origin, native session ID and message count, as tab-separated columns, to report and sample by session length. Each file gets its origin, its group (a Claude Code session with its subagents and tool results is one group), its format era (the half-year of the first date in its name or its first 4 KiB, else its modification time) and its compression. Exports are read from their zip directories, and each export lists the bytes of members identical (name, CRC-32, size) to an earlier export of the same provider. `DIR` gets `inventory.jsonl` (one row per file), `population.json` and `summary.json`: files and bytes by origin, era, origin and era, size band and compression, the five largest groups per origin, and the exports.

**Samples.** `bench sample --inventory DIR --size 1G|5G|20G --seed N --out DIR [--name NAME] [--trace FILE]` copies a draw into `OUT/NAME` in the population's layout (reflinks where the filesystem allows; databases through SQLite's online backup) and writes `manifest.json`: every entry with its part, group, origin, era, size and BLAKE3, the manifest hash, and a report of the sample against the population by stratum and size band. Entries come in four parts:
- **Body.** Groups get a share of the sample by origin and format era, or by origin, session-length band and year when message counts are available. Each size band draws groups in a seeded order within the remaining share.
- **Tail.** Groups of at least 64 MiB and sessions with more than 10,000 messages. With message counts, the selected tail groups spend their own stratum's share before the body is drawn. When an origin's long sessions all exceed their share, the smallest eligible long session is included and the report names the excess. The report also lists omitted large groups.
- **Exports.** Packages in order from oldest to newest, up to 15% of the target size per provider and 30% overall. Explicit import paths keep their original basenames under separate directories because format recognition can depend on the name.
- **Traced files.** The groups an append trace names for `bench appends`.

A workload checks the manifest hash and each input's length and BLAKE3 hash before launching the daemon. A sample is drawn once into a new directory.

**Slices of a real archive.** A rebuild, upgrade or startup is judged on a *slice*: a few percent of the real archive whose distributions match the whole, measured, not assumed. Real work is lumpy: one Codex session family with its subagents holds about 6% of all messages, a few hook spools and exports state rows of hundreds of sessions, and a proportional draw by bytes or origin alone ran 2.4 times faster per message than the full rebuild it was meant to predict (3 December 2026: 10.3 GB sample at 4,376 messages/s against the full 168.8 GB cut at 1,845).
- `bench census --index INDEX --archive ARCHIVE --out DIR` reads a settled index of an archive and that archive's `inputs.db`, both read-only, into `DIR/census.db` (every session's messages, tool calls, text bytes, attachments, events, compactions and lineage depth; which inputs state rows of which sessions; lineage links; every input's logical bytes, revisions, chains and compression; and counts of what happens inside each session, below) and summarises them in `DIR/census.json`: totals, per-origin totals, quantiles of each distribution, and shares. It holds counts and identifiers only. The installed index may be read this way; the census reads one snapshot of it and writes nothing there.
- `bench slice --census DIR --archive SNAPSHOT [--fraction 0.05] [--tail 1] [--hub 5] [--seed N] [--attempts 50] --out DIR` draws *units*. Sessions share a unit when an input states messages of both (a resume, a subagent copying its parent's history), when a lineage link other than a spawn joins them, and when one spawned the other, unless the parent spawned more than 20 children that are units of their own: such an orchestrator (one main session has spawned thousands of subagents) would make one unit of a tenth of all sessions, so its children are drawn apart from it. Each input joins the unit of the sessions whose messages it states; an input stating messages of more than `--hub` sessions, or only events (a hook spool, a subagent's spawn event in its parent), joins the unit holding most of its statements. Members of one container are drawn apart, since one export package can be larger than a slice; a container's listing is copied when all its members are. The `--tail` largest units by messages are always taken, since the largest connected component (a Codex session family of about 900,000 messages, 6% of all) bounds memory and time in ways a proportional draw mostly misses. Every other unit is taken with probability `--fraction`, stratified by origin and by powers of four of its messages and of its bytes: a stratum of N units takes the first ⌊fraction·N + u⌋ in a seeded order, u uniform from the seed, and each unit taken stands for 1/fraction units (the tail for itself). Before anything is copied the draw is checked against the census: each numeric distribution of sessions (messages, also weighted by messages; tool calls; tool calls per message; text bytes, also weighted by bytes; attachments; events; compactions; lineage depth; children per parent), of units (messages, also weighted by messages) and of inputs (logical bytes, also weighted by bytes; revisions; chains) by the two-sample Kolmogorov-Smirnov distance against its 1% critical value, the effective sizes counted over units, since a unit's sessions and inputs come together; per-origin forms where the slice holds at least 30 effective units; and the shares of origins by sessions and by messages, session kinds, link kinds and half-years by total variation at most 0.05, and of origins by bytes and of compressed bytes at most 0.10, since single inputs of several GB make byte shares of a few-percent slice coarse. Seeds from `--seed` are tried in turn until a draw passes; the manifest records the seed and every failing check of the seeds before it (`--check-only` prints the first seed's check). The report also counts the statements of drawn sessions held by inputs drawn with other units, and the statements drawn inputs make of sessions the slice lacks. The passing draw is copied from `--archive`, a read-only snapshot of the census's archive (a Btrfs snapshot, or a reflink copy of one; never a live archive): `inputs.db` holding only the drawn inputs, the encoded frames of their blobs copied in their original order into new segments and each checked against its recorded hashes, `authored.db` and `queries.db` whole, and `vectors.db` without vectors. `DIR/NAME` gets `store/` (an archive home holding `archive/` and no index), `selection.db` (the drawn inputs and sessions with their weights) and `manifest.json` with the check, the copy's counts and every file's BLAKE3. A slice takes the place of `--sample` for `bench reindex --sample SLICE --archive SLICE/store` and `bench reparse`, and with them `bench pair`; the run verifies the manifest first.
- `bench census --index RUN/archive --archive RUN/archive/archive --out DIR --against CENSUS --slice SLICE` is the measured check: the census of the index a run built from the slice (`--keep-archive`), weighted by `selection.db`, compared with the population's by the same rules.

**Synthetic populations.** `bench synth --census FILE (--scale F | --sessions N) [--seed S] [--keep-largest] --out DIR [--name NAME]` writes a population shaped like a census and holding no real content: Claude Code sessions with subagents, resumes and compactions, Codex rollouts (compressed in the census's share of bytes), a ChatGPT export, TraceLab rounds and hook spool events, laid out in `DIR/NAME/home` and `exports` where each tool writes them, with a `polylogue-bench-sample/1` manifest, so `bench cold --sample` and `bench pair` read it like a drawn sample. Each session's figures are drawn by inverse interpolation of its origin's quantile table (log-linear between positive knots, so heavy tails stay heavy; at small scales the longest sessions are rare, and `--keep-largest` adds one at the census's maximum). One seed writes the same bytes. The manifest's `calibration` judges every drawn distribution against the census's table by the slices' Kolmogorov-Smirnov rule and lists the census's origins it does not generate with what they would have held (`not_generated`); attachments and revisions are not generated. `--max-bytes` (20G) bounds what is written; a population that would exceed it is removed. A census with no supported sessions fails before creating the sample. TraceLab sessions share one JSONL export. Rounds carry timing events, reasoning markers, tool statuses and synthetic shell command skeletons. They contain no source prose or tool output. The generator models order, gaps and calls, without reconstructing provider mix, token counts or omitted character lengths. The census itself stays private; `bench fit` makes what can be shared.

**Steps.** A census also counts, per session, how its *steps* (a prompt, a response, a call with its outputs, a compaction) follow each other, the time before each, the bytes of prose, call inputs and outputs, calls per step, runs of calling steps, what calls do and how they end, copied messages, and media with repeats. Numbers are kept as buckets of a quarter of a power of two. A census taken before 27 December 2026 has no steps and counts large texts by their stored record, so its `text_bytes` are too low: take it again. Where a census or profile has these for Claude Code or Codex, `bench synth` orders, times and sizes the steps by them; otherwise it shuffles.

**Profiles.** To generate a workload shaped like sessions you may use, and learn what it can stand for:

```sh
# INDEX and ARCHIVE: a settled archive holding only those sessions
cargo xtask bench census --index HOME --archive HOME/archive --out CENSUS
cargo xtask bench fit --census CENSUS --kind public --dataset NAME --revision REV --license LICENSE --out profile.json
cargo xtask bench synth --census profile.json --sessions 2000 --out POPULATIONS
```

`bench fit` splits the session families by a seed, makes the profile from 70% of them and compares it with the other 30% (`--holdout`). A profile has the census's form and holds only figures at least five families support: tables end at the largest value five families reach, rarer categories are counted as `folded`, rarer origins and tables are left out and only counted, numbers have two significant digits, and there are no identifiers, paths, text or dates. `--kind private` marks a profile of your own sessions; keep it with them.

A numeric step measure such as `step.input_bytes` counts every observed call. Its companion `session.median.input_bytes` counts each session with calls once, using the lower median of its bucketed observations. Both keep the family as the independent unit. Long sessions can dominate the first distribution and have little effect on the second. A match on one supports only that question. The comparison uses the sample's actual rounded values, even outside the profile's bounds. Reported sample quantiles use the sample's own five-family bounds. Synthetic calls with adjustable text draw from the upper part of the call-size table. The lower part is reserved for the observed share of short records (Claude Code reads and searches, TraceLab calls without command skeletons). For Claude Code, the census counts the replacement text for edits, the new content for writes and both copies of a shell command in the stored call. The profile does not identify individual commands.

Each measure gets a verdict: `differs`, `matches`, `absent`, or `too_few` when no difference shows but the test could not have noticed a gap of 0.25 between the two distributions. Values of one family depend on each other, so tests count families (unrelated sessions in one file, such as a dataset's single JSONL, are families of their own), and all of a report's measures share one false alarm in a hundred; a few hundred families are needed before most measures can be judged. `answers` turns the verdicts into `yes`, `no` or `unknown` for the questions a generated population may be asked, and the profile's `not_modelled` lists what the generator leaves out whatever the verdicts. These verdicts say whether the profile describes sessions it has not seen. A generated population has its own: index it, take its census and compare, and believe it only where that answer is `yes`. The command fails and names the measures that differ, and works for any other archive. It also fails, with the outcome `no_result`, when no measure could be judged: the two share no origin, or there are too few sessions. `origins` names the origins compared and those only one side has:

```sh
cargo xtask bench fit --census OTHER_CENSUS --against profile.json
```

**Bounded pathologies.** `bench case SHAPE --bytes SIZE --out DIR` writes one behaviour that makes readers slow, as a sample for `bench cold`, with everything but the size fixed: `growing` (a Codex rollout and a `trace.jsonl` of `--repeat` appends of `--append` bytes for `bench appends --trace`; `--repeated` repeats one text, `--compressed` writes zstd frames), `prefix` (a session copied by `--repeat` resumes), `tail` (one tool output of that size) and `media` (one image in `--repeat` messages). `--max-bytes` (256M) is checked before anything is written. Run a workload on two or more sizes, then

```sh
cargo xtask bench exponent RESULTS_SMALL.json RESULTS_LARGE.json
```

reports each cost's exponent against the sample's bytes, 1 being proportional, and fails above `--limit` (1.3). A fixed start-up cost lowers an exponent, so use sizes at which the case dominates. `bench appends` flushes the whole machine before and after the replay, so run nothing else that writes. A rewrite with other bytes cannot be replayed: it takes every byte from the sample's final file.

A slice does not scale linearly to the whole archive. Against a full-archive reindex of the same build cut at one hour (20 December 2026), a 5% slice cut at its share of that hour did 1.6 to 2 times the work per second (CPU, database steps, pages written) and 2.4 times the messages, because the stages bound by the archive's size (the blob catalog, reads, checkpoints) shrink with it. Predict a figure from two slice sizes of one seed and build, fitting its rate against logical bytes as a power law: on that day this predicted writer CPU, database steps and pages within 8 to 30%. Message counts and bytes read in the first minutes of a run were not predicted (0.14 and 2.5 times), since the largest component is half of a few-percent slice's messages and when catch-up reaches it decides the early count; judge those from converged runs, not cut ones.

**Workloads.** Each run reflinks the sample's home and exports into its own run directory, so the daemon may write into its home without changing the sample. This isolates the files but does not flush system caches. When the benchmark creates an archive or a separate index directory it requests the daemon's usual Btrfs setting before the copy. Compare `conditions.no_cow_flag` for the actual archive and index databases across runs. A null flag means the filesystem or host did not report it. Failed read probes keep the reply's diagnostic notes, including the stage of a timeout when known. The daemon runs as `polylogue --archive RUN/archive --state-home RUN/home/.local/state daemon` in a transient systemd user unit with `--memory-max` (`MemoryMax`, no swap) and `--cpus` (process affinity). Its priority is set for the run only, by `--io-weight` (default 100), `--io-class` (`best-effort`, `realtime`, `idle`; default `best-effort`), `--io-level` (0 to 7; default 4), `--cpu-weight` (default 100) and `--nice` (default 0), so a measurement runs at normal priority while its job and the running daemon keep their low one; the values are recorded in each result's `conditions.priority`. Under AgentCTL the unit joins the job's slice and is bound to it. Its environment is cleared except for the run's home, whose XDG data and state directories stay at their defaults. The unit's accounting gives CPU-seconds, block-device bytes read and written, and peak memory. When `perf` is installed, the daemon runs under `perf stat --no-scale` for its user-space instruction count. On hybrid CPUs the driver adds the raw counts from each core type. Earlier runs with scaling and affinity spanning both types can overstate instructions, including the 20 December comparison. Discard those instruction figures and ratios. Runs pinned to one type are unaffected.
- `bench cold --sample DIR --binary PATH`: a fresh archive. The exports are offered at the start, in order. Every `--poll-seconds` (default 10) the run records `status --details`, the count and latest activity of visible sessions for every origin in one query (`sessions | group by origin | agg count(), max(last_active)`) in `progress.jsonl`. It also records the size of each top-level entry of the archive directory, for write rates per file. Milestones come from status's `missing` list: parsed when nothing unread is missing (`files_not_read`, `new_lines_not_read`, `files_read_again`, `index_building`, and `folders_being_checked` until the first check of the watched folders has ended), search complete without `search_text`, summaries complete without `session_details`. Once the imports have returned, each poll is a `status --wait` that answers as soon as the daemon has caught up, and the run ends at the first status whose `caught_up` holds (its index has taken in the archive's latest commit and nothing is pending), at the requested measurement window, or at `--timeout-seconds`. Three consecutive missing status replies, a resource sampling failure or daemon exit stop the run early. Only `caught_up` establishes convergence and the milestones before it are measurements. An export is offered again only when no reply came. Every attempt's exit status and standard error are recorded, along with the final reply's failure or missing work. An import that fails, refuses inputs, or reports unreadable records makes the run `imports_incomplete` after the accepted work is done. If the walk falls short of the sample's file or byte counts for any watched origin, the report lists the gaps and withholds the convergence time. The totals can reveal omissions but cannot prove individual file identity. `--reads-per-minute N` cycles through a listing, a session read, a search and a session-start brief at the stated total rate. The first listed session, its title word and the first listed absolute working directory stay fixed. Until a target is known its slot asks for another listing. Cold runs and append replays record this mix in the comparison conditions. For each class, `first_nonempty_seconds` measures time from daemon launch to the first observed rows, document items or brief references. `first_complete_nonempty_seconds` also requires a successful, non-degraded answer with no missing work for that request. When a fill completes, the reader asks each outstanding question with a known target once more, listing first if needed to find targets. These observations can fall after convergence. The report records them separately under `reads.at_completion` and excludes them from periodic latency and response counts. An unobserved milestone stays unset. These observations depend on polling frequency and query scope. They do not establish whole-archive convergence. Search uses a word from the first title or `test` when the title supplies none.
- `bench cold --population --sample INVENTORY ...`: the whole population a `bench inventory` directory lists, read where it lies: no draw, export caps or copies. The population's home must already be read-only, such as a read-only bind mount of a live home; the run refuses a writable one. The daemon keeps its own state and data in the run, so a live home's spools are not read as sources. Its exports are offered from the population root. Files that change during the run are part of what it reports.
- `bench reindex --archive DIR <cold options>`: a whole index rebuild. There is no source walk to wait for. Parsing and search can finish while session summaries still have work. The driver copies the stored record, excluding entries matching `--index` (by default `index`, `index.db*` and `search-*`); an archive kept without its index is copied whole. The daemon rebuilds from the stored originals with source discovery off. The input-byte ratios use the archive’s logical stored bytes. Repeat `--at CONDITION` to exercise restart during this same stored replay. `--in-place` runs on the `--archive` home itself instead of a copy: a disposable writable home without an index, such as a filesystem snapshot made for the run; the driver never removes it. `bench reparse --in-place` likewise runs on a disposable home that holds its index. Client probes run with their normal request deadlines.
- `bench reparse --archive DIR <cold options>`: opens a copy of a converged archive with its index. Use `--upgrade` with an index the previous release finished to let the candidate's actual version and schema rules select the work. To isolate the cost of replacement at one version, omit `--upgrade`. The driver then marks the copy's chains as parsed by another version. Repeat `--origin NAME` to limit that forced work to selected formats. The daemon starts with source discovery off and follows ordinary catch-up. The run records its mode and selected origins, and `reparse.chains` counts forced invalidations where requested. The input-byte ratios use all logical stored bytes. Report the affected chains and their logical bytes separately for a release upgrade.
- `bench restart --at CONDITION ... <cold options>`: a cold run whose daemon is killed (SIGKILL) when a condition first holds, and started again on the same archive. Conditions: `seconds:N`, `stored:FRACTION` (of the sample's bytes), `messages:N` (writer work since this daemon started, including repeated or rolled-back work, from `counters.writer.messages`), `doing:TEXT` (a daemon thread's current work). Each stop records the first status answer, the first measured stored-byte and message counts, and the cost to reach the counts observed before the kill. When the first answer has no counts, whether it already shows the previous counts is unknown.
- `--idle-seconds N` leaves the daemon alone for that long after it has caught up and records `idle.cpu_seconds`, `idle.read_bytes` and `idle.written_bytes`. The run's totals include them. A daemon that ends meanwhile ends the run as `daemon_exited`. `archive_peak_bytes` is the most the archive took at any poll.
- `bench answers RUN...` fails unless completed runs hold the same sessions with the same content, whatever their workloads: read from nothing, grown by appends, or rebuilt. A completed run that reads or rebuilds an archive writes one digest per session beside its results file (`RUN.answers`): its messages, blocks, calls, events and links, without row numbers and store positions. The command names the first sessions that differ.
- A run in progress is marked `RUN.unfinished`, and its results file takes the mark away. A directory that holds a mark is refused by `bench compare` and `bench answers`: a killed run has no result.
- `bench trace HOME --out FILE --seconds N` records, for N seconds, every size change of a file under a home: times, paths and sizes, never content. `bench appends --sample DIR --trace FILE [--speed X]` cuts each traced file in the run's home to its size when the trace began, lets the daemon converge, then replays the changes at their recorded times from the sample's own copies. Replay completes only when the index has read through a new archive observation, or for a file that grew in place a new revision, matching the path, inode, length and change time of every replayed file’s final write. `append_to_indexed` measures from the end of a write to the first look at the index that shows it for that file state (every `--poll-milliseconds`, default 25). The driver reads the index itself and not `status`, whose figures can be a second old; `conditions.indexed_by` is `index` in such results, and times from results without it are not comparable with them. The report counts intermediate writes missed between observations separately and excludes them from these timings. This measures index progress, not the visibility of individual messages. A missing final observation times out the run and leaves throughput unknown. The result records the visible message counts before and after the trace, and the daemon's work during the trace, including source bytes stored and prefix bytes compared. Dirty pages are written back before the I/O counters are read at the start of the replay and again at its end, so the replay is charged with its own writes and not with what the load left unwritten. For the same replay, compare `written_bytes_before_flush` and `written_per_appended_byte_before_flush` with `written_bytes` and `written_per_appended_byte` after writeback. `flush_seconds` measures the system-wide sync and can include unrelated writes. Exports are not imported in this workload. `--reads-per-minute N` times reads during the replay as `bench cold` does. Besides the replay's resource figures it reports net growth in visible messages per second from the first write through the confirming look (`messages_per_second`), the index writer's work the replay added (`writer.{messages,statements,vm_steps,pages_written}`, and each per message composed), and the process's `counters` at the end.
- `bench appends --settle-only` and `bench appends --base`: the serving path on a full-size base. A cost that grows with what is already indexed is invisible in a sample converged from empty, so the same replay runs on a settled base. `bench appends --sample DIR --trace FILE --settle-only` converges on the sample with the traced files cut to their sizes when the trace began (the suffixes the trace will append are held back), keeps the run directory and replays nothing: that directory is the base, built once per sample, trace and index generation; a full-size base comes from a full-size sample. `bench appends --sample DIR --trace FILE --base RUN_DIRECTORY [--speed X] [--reads-per-minute N]` then clones the base's archive and index by reflink into the run (refused where the filesystem cannot clone or the run directory is on another one, never copied), uses the base's home where it lies because the archive names each file by its path there, cuts the traced files back to their start sizes in place, and replays the trace on the ordinary serving path. A base serves one run at a time. The results separate the clone (`clone_seconds`), the first status answer (`ready_seconds`) and the settle before the replay (`initial_converged_seconds`) from the replay itself; `conditions` record the base, the memory limit and CPU set, the copy-on-write attribute of the copied databases and the extent count of `index.db` at the end. The quantum is the trace: its length divided by `--speed` sets the run's time.
- `bench start --archive DIR --out DIR --binary PATH`: a reflink copy of an existing archive, opened twice with no sources, cold then warm. Each start is timed to its first status answer and its first read, and the daemon's own opening steps are copied from its log.

`--out` defaults to `SAMPLE/runs` for measurements that take a sample. Only the final JSON report is kept by default. Choose a private, unwatched `TMPDIR` on the sample or archive filesystem (the host's measurement job provides this). Each run uses its own directory there for the live archive, index, input copies, daemon log, progress and resource samples. It releases that directory on success or error. The socket uses a separate short-lived runtime directory. For cold, restart, reindex, append and startup measurements, `--index-root DIR` puts each private index on the filesystem of the existing directory `DIR`. Choose unwatched storage for this override too.

Explicit profiles and `writer.json` are saved beside the report under `OUT/RUN` after recording. For `--keep-archive` and `appends --settle-only`, choose a private output root suitable for a full archive on the same filesystem. The input copies start at their final paths there because a base records paths and inodes. The stopped archive is reflinked there after measurement, preserving any separate index link. Use the resulting `run_directory` or `base` for the next measurement. An explicit `--in-place` archive remains at the supplied path.

**Results files.** Every run writes `OUT/RUN.json` in schema `polylogue-bench-result/1`. Its keys are `workload`, `run`, `finished_unix`, `binary` (path, BLAKE3, version), `sample` (name, manifest hash, files, bytes, or the archive for `start`), `conditions` (memory limit, CPU set, wrapper, and the workload's options), `outcome` (`completed`, `failed`, `window`, `imports_incomplete`, `sources_incomplete`, `timeout`, `daemon_exited`, `missing_status`, `aborted`), `figures` (each with `kind` `work` or `time` and its `value`, null when unknown) and `detail` (the workload's own record: imports with their times and session counts, restarts, the final status, the daemon's opening steps, the lines it logged after being asked to stop, and host load). Work figures count what was done: CPU-seconds, instructions, bytes read and written per input byte, peak memory, how often the daemon's memory reached the unit's limits (`memory.max_events`, `memory.high_events`, `memory.oom_kills`, from the cgroup's `memory.events`), CPU-seconds per kind of daemon thread (`thread.writer_cpu_seconds` for the index writer, `thread.parse_cpu_seconds` for the parse workers) and the process's CPU-seconds, resident anonymous and file memory, swap and peak resident set (`process.*`), all from the `counters` of the last status, archive bytes per input byte and per archive entry (`files.NAME_per_input_byte`), sessions and messages, the daemon's own counters since it started (`product.*`, from status's `since_start`), and the writer's shutdown counts (`writer.*`). Writer pages, statements, database steps and content decodes are normalized by messages processed by the writer. Unit writes per stored message use the final logical message count. Time figures follow: seconds per pipeline stage as the daemon timed them (`stage.NAME_seconds`, from the same `counters`), first status answer, parsed, search complete, summaries complete, converged, first listed session and first listing of the session that is newest at the end, per origin, each import, read latency by class (p50, p95, largest), and wall time.

A cold start or replay can settle without covering its sample. Missing sources or incomplete imports disqualify even a timed window. With `--expected-messages`, the result records `failed` if the count differs or either search or summaries still have work. The command reports the same failure and `bench compare` rejects that result.

**Pairs and comparison.** `bench pair --before LABEL=PATH --after LABEL=PATH --out DIR [--pairs 6] WORKLOAD <workload options>` runs the workload for both builds in alternation, starting with a different build on alternate pairs. It writes each build's runs under `DIR/pair-ID/LABEL/` and the comparison to `DIR/pair-ID/comparison.json`. `bench compare A B` compares two results files, or two directories whose runs are paired in name order. For each figure, work figures first, it gives both medians, the median of the per-pair ratios B/A, and an interval for that median taken from the order statistics of the ratios, with the interval's coverage. Six pairs give [smallest, largest] at 96.9%; five or fewer reach less than 95%, and the coverage says so. The comparison reports "B lower" or "B higher" when the interval excludes 1, else "no difference shown". Runs need the same sample and conditions, with no profiler. Both must complete or both must reach the same requested measurement window. The comparison runs after each pair so a failure stops further runs. CPU-seconds and instructions vary far less between repetitions than wall time (0.6% against 21% over three repetitions of one 3 GB build on 29 November 2026), so they detect small changes first.

Read latency percentiles describe answered requests. Each class’s comparison includes attempts, answers, failures and runs missing that figure on each side, plus omitted pairs. Even a class with no answers is shown. Failures or incomplete pairs leave the available timings visible but withhold a higher or lower verdict for that class.

**What a sample size predicts.** A 1 GB run takes minutes and catches changes in work per byte and in which origin becomes readable first. Larger draws can include more long sessions and overlapping exports, and can grow an index beyond what the index writer's page cache holds. Check each sample's population report before drawing a scaling conclusion. Fitting each stage's figure against the three sizes (`a * bytes^b`) predicts the full population and shows which stages grow faster than their input. A stage's exponent above about 1.1 is a scaling problem in itself.

Besides these, the measured behaviour is interactive reads, the CLI latency classes end to end ([latency classes](operations.md#latency-classes)) and idle I/O over 10 minutes. No command measures idle I/O yet, nor recomputing one group of derived tables.

Append replay reports source prefix checks under `product.prefix_bytes_by_origin.ORIGIN`, from the difference in `since_start` between the two settled boundaries. These logical reads include cached bytes. `read_per_appended_byte` measures physical reads for the whole daemon.

A replay reports `max_parse_wait_seconds`, the longest wait from discovery
to publication in the daemon's reports. A kill loses the waits completed
after the last report before it.

**Readers.** `bench readers --side LABEL=BINARY=ARCHIVE [--side LABEL=BINARY=ARCHIVE] --out DIR [--sessions N] [--every-session] [--message ID]…` times the reads of a build on an archive it converged (`bench cold --keep-archive`), and with a second side also compares what the two builds answer over the same inputs. Each side has its own archive, so the two indexes may be laid out differently. The comparison covers the status counts; `v1_sessions` and `v1_links` whole; the chosen sessions (the largest and those in the middle by size) read to their end page by page, and their rows in `v1_messages` and `v1_tool_calls` (`--every-session`: every session's); session listings; queries, measurements and aggregates; word searches with their snippets; and substring searches over tool call commands and paths. The comparison keeps the outcome and whether a continuation exists. It ignores request and run identities, clocks, cursor tokens and store positions. Each call is then timed on every side: once right after the daemon starts on an archive whose files were dropped from the file cache, then five times more at the default deadline. The 28 fixed calls include the status line, recall brief, triage, cost and word searches filtered by date, repository and message role. Selected sessions add a context read. The report gives the warm median and nearest-rank p95 (absent if any warm call failed), with the SQLite steps the daemon spent ([development](development.md#profiling)) and the budget of the call's latency class ([operations](operations.md#latency-classes)). Each `--message ID` selects a message whose full reading and source trace must match page by page. Every warm answer must match the first cold answer across both sides, or across repeats for one side. The live status line only needs to be present and nonempty. A failed call or any mismatch fails the run and disqualifies both results files from comparison. With an index on a second filesystem, pass `--index-root DIR` on that filesystem so both private index copies can share blocks with their sources. Each side's times and SQLite steps are a results file under `OUT/LABEL`, so `bench compare` reads two of them. The run keeps these files and releases the private copies and daemon logs in `TMPDIR`.

**Real client workload.** `bench reads --manifest PATH --build BASE=PATH --build CHANGE=PATH --browser PATH --out DIR` serves two differently sized offline archive copies through the exact named binaries. Each client gets a fresh reflink on the same filesystem using managed scratch, with a new daemon and empty client configuration. The private manifest has a `corpora` array. Each corpus gives a `name`, an absolute `archive` path, and `scenarios`. A scenario gives its `name`, explicit `selection`, browser-relative `web` path, an `expect` text or reference that the reply must contain, and `budgetMs` from the latency table. Use `webBudgetMs` for a browser paint target. A transcript case uses `kind: "read"` and optionally `tokens`. `page: 2` measures the actual continuation after loading the first page. Recent cases use fixed time bounds so the arms see the same inputs. Keep the manifest and its expected texts private.

The report times daemon startup separately and gives a cold archive up to two minutes to open its socket. The first scenario's first request measures the new process before deliberate warm-up. The report includes pre-start index residency so process startup is not mistaken for evicted file pages. Every later scenario primes its request before measuring 20 warm repetitions by default. A percentile requires the full set of verified replies; incomplete runs still show every attempt and failure. CLI and MCP compare the ordered typed content as well as the expected text. The headless Chrome run follows the rendered navigation and checks that the visible page contains it. Each build's results file, under `OUT/RUN/LABEL`, keeps sample timings, outcomes, answer digests, misses, host load and the executable's revision. On Linux the report records daemon and status-worker I/O and CPU over each timed request and the arm as a whole. Those counters can include overlapping background work. The status log's completed slow statements give additional worker context. Run through the existing `measure` operation on isolated copies while leaving the live daemon undisturbed.

The [landing queue](development.md#landing) runs the merge check (formatting, schema history, ignored errors,
build of affected tests and execution of affected safety cases) on the host
during pre-release. The scheduled `check`
workflow runs the whole `cargo xtask check` including all-target Clippy on master four times a day and
uploads available JUnit reports as `junit-test`. Use
`gh run list --workflow check.yml` to find those runs.

### Runtime diagnostics

Pipe `polylogue status --details --json | cargo xtask bench flight --out DIR`
to a fresh private directory. A missing `flight` in detailed status can mean the running daemon predates recording. An empty sample list means the recorder has not sampled a request yet. Open `perfetto.json` in a local Perfetto UI.
Each lane holds a request with up to 32 recent read intervals. Inspect its arguments for stage totals,
CPU, time off CPU and SQLite waits. `latency.json` contains all outcome
histograms, and `captures.json` the detailed captures of a daemon that runs
with `POLYLOGUE_FLIGHT=triggered`, if it made any. A triggered read retains at most 256 distinct SQL texts and 256 KiB of SQL while it runs.
Further executions of a retained text still count. `omitted_runs` counts executions
that did not fit. Of the retained texts, the 32 with most VM steps are shown
without literals and `statements_left_out` counts the others.
The source status also contains private material. Keep it local.

`bench pair` uses the ordinary differential figures for CPU, peak memory,
reads, writes and time. When the paired interval lies above one with at
least 95% coverage for a resource cost or comparable latency, the command
exports both arms' available final flight samples under `before-N` and
`after-N`. This adds no reruns and starts no system profiler. For detailed
attribution use the existing bounded `bench profile` or writer profile on
an isolated reproduction. Writer profiles group unexpanded SQL and include
VM work, scans, sorts and plans. These files stay private. A remote
OpenTelemetry collector would add an export boundary without supplying
the SQLite counters or the thread clocks.

**Growth of single operations.** A crate shows that the cost of an operation grows as its size does in tests in a module `growth`, with `polylogue_growth::Family`: the sizes, how each counted cost may grow (not at all, or in proportion), an answer computed another way at every size, and slow or wrong variants the check must reject, each for the reason it names. The suite takes sizes 10, 100 and 1,000. A cost whose exponent between the two largest sizes is more than 0.25 above the declared one fails, as does a size without an answer or a cost. Costs are counts (user instructions of the measuring thread where the host counts them, bytes allocated, SQLite steps, bytes decoded); times are only reported. A family that nothing but instructions can judge stands in the module `growth::by_instructions` and fails as not measured where the host does not count them. The hosted workflows set `POLYLOGUE_MAY_NOT_COUNT_INSTRUCTIONS`: on such a host `cargo xtask test` and `check` then skip that module and say so. The merge check never sets it.

The control baseline and the requested series share one observation per
size. A missing answer, cost or rejected control disqualifies a result.
Each family writes one report per run. A duplicate family name fails the
run and preserves the first report. For example, `the_files_of_one_session_or_directory`
measures `session:`, `session.id:` and `path:` separately as `query.files-session`,
`query.files-session-id` and `query.files-path`.
Each result names the test executable and its BLAKE3 digest. Replicates
on each side of a comparison must use one build. The requested sizes,
answer counts, measured costs and named controls must agree across sides.
The curve lists exponents for adjacent sizes. Only the last pair judges
growth. Use counts for comparisons because these runs do not establish
host quiet. Search page peaks cover Rust allocations, excluding SQLite.
JSONL sink bytes count transfers into output buffers, including any staging
in the delivery path under test, and exclude internal encoder copies.

Use **test name fragments** for selection, for example
`comparing_appends` for `capture.prefix`. That family checks the unread
suffix and counts bytes compared separately from stored bytes decoded.
`parse.zstd` measures concatenated frame decoding. `chain.shared` checks
noncontiguous slices of one blob. `lineage.alias` measures global member
resolution and `writer.occurrences` replays equal text under distinct IDs.
`writer.shared-messages` increases the number of sessions that can supply
one borrowed parent. `writer.shared-prefix-length` increases the number of
messages they share, leaves one such parent in the chain, and checks each
transcript and count of messages shown elsewhere against an unread fill.
Its control makes the writer reconsider every shared message. Run the
ignored `a_prompt_at_the_limits_of_sharing` for 40 messages shared with
3,400 sessions and 2,000 messages shared with 60 sessions.
`tokens.reported` checks Claude Code usage, including unknown counters,
separately from the `utf8-words-v1` presentation estimator.
`search.best` checks bounded first-page allocation over matching tool outputs.
`search.deep` takes a page across a ranked prefix of tied hits, while
`query.repeat` reuses a listing cursor on one connection. `encode.jsonl`
checks typed frames and `encode.pack` restores the exported binary body
outside the timed region. `encode.capture` verifies streamed bodies against
a framed digest. `encode.mcp` counts wire bytes for escaped text and linked
attachments. `linked_session_under_readers` runs `writer.linked` with seven
settled appends while a reader checks search and session membership.
It reports fill time, completed reader snapshots and the index writer's SQLite
page misses during fill and settlement (`fill_pages_read`) separately from the
seven measured appends. A page miss can hit the OS file cache. Writer peaks measure
the largest rise in Rust allocations on the index writer thread during
the fill, final settlement and any one append. They include writer-side
profiling, exclude SQLite and other threads, and are separate from the
process high-water mark across sizes. The final index writer page cache
is reported separately as `index_writer_cache_bytes`. Writer edits also
count SQL executions and returned and changed rows.

The restore-while-live case interrupts a
delta after the live writer resumes and checks the session count before
and after the missing transcript arrives. Two synthetic query vectors for
the same text in different embedding spaces and their purchase totals
must survive a repeated import and restart.


```sh
cargo xtask bench growth --largest 100000 --out DIR [NAME...]
```

runs the same tests at 10, 100 and so on below `--largest`, then at `--largest` itself, which can be any number from 100, and writes `DIR/RUN/FAMILY.json` for each family in the results schema. `bench compare` takes the files of one family from two builds.

`cargo xtask bench scale --out DIR` compares a full delivery history read
with incremental firings and latest side-file paths on in-memory histories of 256 to
16,384 rows. The path cases include the newest window and a superseded
window with chronological observations. The latter searches newest seen
times first but decides by commit ID. Out-of-order clocks can require a
longer scan. `observations.jsonl` contains
VM step counts, `plans.json` includes the planner choices. More than twice
the initial work for a fixed one-commit increment is a regression. This
checks query scaling independently of host load. It cannot establish live
daemon throughput.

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

The cold report's `detail.sampled_memory` records each component's largest
observed usage, the first poll that saw it and process anonymous bytes at
that poll. These maxima can occur at different times and miss work between
polls. Use `process.peak_resident_bytes` for the daemon's resident high
water through its last status.

During the run the temporary progress file tracks visible messages and pending work. Three missing
status replies end a run. With `--within-unit` or under a profiler, each successful poll writes
`resources.jsonl` beside the profile, even without `--keep-archive`. Match
`segment` to the profiler's file suffix, then use the PID, thread IDs and
elapsed seconds for scheduler time, wait channels and peak RSS. `unit_io`
gives cumulative device bytes and requests for the cgroup, which also
includes the driver and clients under `--within-unit`. `host_devices` gives
whole-device counters for those devices, or null when unavailable. Within
one segment, divide changes in read or write milliseconds by the corresponding
change in completed requests for the host mean. Other workloads contribute
to these times. Neither these counters nor a wait channel identifies a lock owner.
With `--writer-profile`, instrumented daemons write `writer.json` from the writer's SQLite trace,
including execution counts, VM and full-scan steps, busy waits, log frames
and query plans. The `sqlite.*` figures cover the entire writer connection, with rates per visible message on a completed rebuild. The `writer.*` figures still cover the work of the writer per message it processed. Earlier builds lack the SQLite profile. A complete profiled
run with an expected count requires writer measurements.

**SQL cost over time.** `writer.json` counts each statement apart for each thing the writer was doing, with its calls, the rows it returned and changed, SQLite steps, pages read, time, plan and the function that ran it first (named in a build that keeps its symbols, such as the `profiling` profile).
When line tables give only a short function name, the writer reconstructs
its store module from the source location. The build directory, line number
and generic arguments of such a frame stay out of the report.
A missing call site means the trace did not identify a product function.
The results file of a `--writer-profile` run holds the same table without literals, comments or list lengths, with the index's schema and row counts. A run whose statements do not add up to the writer connection's own step count is refused.

```sh
cargo xtask bench sql keep --history DIR RESULTS.json...
cargo xtask bench sql list DIR [--statement ID] [--by vm_steps]
cargo xtask bench sql diff DIR/RUN_A.json DIR/RUN_B.json [--by vm_steps]
```

`keep` writes one file per run without paths or sample names: the sample and the conditions are there as digests. `list` gives the costliest statements of the latest run with their cost in every kept run of the same work. `diff` lists the statements that cost more and those that cost less, the largest difference in total cost first, with both plans when the plan changed, and names the tables and indexes that differ. Runs of another workload, sample or conditions are refused. Steps and calls compare across hosts; time and pages read depend on the host and its cache. Pages and time of a statement include those of statements it runs inside itself. The table covers the index writer's connection, not readers or the archive's writers.

### Release measurement

Before a release, note what it makes Polylogue compute again: for a parser
change, the origins and stored chains the new version reaches; for an index
rule or schema change, the groups that are emptied and the groups that
depend on them. When that is a large part of the archive, or noticeably
changes how long catch-up takes, measure a representative sample for a few
minutes on the reference host. A measurement of the same code, the same
work and the same sample can be reused.

Choose the bench that does the work in question: `bench cold` (sources read
into an empty archive), `bench reindex` (the same sample's stored originals
into an empty index, discovery off) or `bench reparse --upgrade` (from the
previous release's finished index). Include the main affected origins and a
long or overlapping chain, and search and read while it runs.

Report the rate, the stage that limits it, peak memory, how searches
answered meanwhile, and what the sample leaves out. A sample shows a slow
stage; it does not establish the time of a full run. The
[targets](architecture.md#targets) are goals: a release that misses them can
go out, and the live catch-up then gives the full time. What a release must
not do is lose or alter an original input, an authored record or a paid
vector.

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
