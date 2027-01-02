# Development

## Set up

The [shared command guide](https://github.com/Sinity/polylogue-sinex-common/blob/master/docs/development.md#shared-development-commands) covers the toolchain, formatting shell and commands available in all three workspaces.

Enter with `nix develop`, or run `direnv allow` to load the same shell. Keep local settings in the ignored `.envrc.local`. Cargo uses `target/` unless `CARGO_TARGET_DIR` is set by the caller or host. The shell supplies the check tools, SQLite, the time zone database, and coverage and fuzzing tools. `nix develop .#format` supplies just the pinned toolchain, Git and diff. Both shells select `.githooks` if Git has no hooks path. Rustup, the shells and the package take Rust and its components from `rust-toolchain.toml`. Change the compiler in polylogue-sinex-common and both products together.

Where the host runs a shared sccache server (it exports `SCCACHE_DIR` and `SCCACHE_SERVER_UDS`, and the socket exists) and no custom Rust compiler wrapper is set, the development shell compiles through it. A host that exports `SCCACHE_CLIENT` selects the executable paired with its server. Otherwise the shell uses its packaged client. The shell never starts or stops the server. Without the socket or an executable client, builds run uncached. Checkouts, jobs and interactive shells share cached compilations. The xtask summary gives the server's hits, misses and uncacheable compilations during the run (other builds running at the same time count too), or says the cache did not serve the run.

The local merge check builds in a fresh target inside the job's scratch directory. The development shell disables incremental compilation for that target, as the full CI check does. Nothing can reuse its incremental files after the job. Cargo still reuses unchanged artifacts for retries in the same job, and the host compiler cache can serve eligible compilations across jobs. Focused jobs keep incremental compilation on their persistent targets.

## While writing

Type-check a package and its tests with `cargo xtask compile -p PACKAGE --tests` (`compile` on a job runner). Run the tests you write or change with `cargo xtask test -p PACKAGE --lib -E 'test(NAME)'` (`focused`). Use `focused -- --workspace` for the whole suite. Use `--test NAME` for an integration target or `-p polylogue --lib` for the application's unit tests. The default targets are those marked for testing, including opted-in examples. Each package declares the features its tests need in its dev dependencies. Enable devkit’s CLI, benchmark and server features only in xtask so sandbox consumers need only the daemon helpers. Declare shared dependency features in `[workspace.dependencies]` and run `cargo xtask gen` after changing dependencies or features.

On this host, start cold tests with `focused` and cold type checks with `compile`. They share warm verification checkouts. For a custom compiler invocation use `exec --snapshot`. Use live `exec` only for an already warm local target or a required ignored override. For example, in a dedicated worktree with a warm incremental target run

```sh
agentctl job start --project "$PWD" exec -- CARGO_INCREMENTAL=1 cargo xtask test -p xtask --bin xtask -E 'test(accounting_adds)'
```

Keep the source unchanged until that command finishes. Use `focused` for a snapshot when editing concurrently or when a result must identify the submitted tree. Switching between incremental and non-incremental compilation or changing the selected features can require another build even on the same revision.

The benchmark driver uses testkit’s daemon client and activity encoder. Keep the archive fixtures in the dev dependencies of xtask, the engine and the application so an engine or store edit leaves the driver reusable. Enable testkit’s default features there. Selecting only `archive` changes Cargo’s feature fingerprint and rebuilds the test binary. Both forms enable model fixtures so the command and tests can share the model and sources libraries.

For store unit tests use `cargo xtask test -p polylogue-store --lib`. These use the child-process helpers in `polylogue-sandbox` without building the engine or a second copy of the store. Run the public query compiler cases with `cargo xtask test -p polylogue-store-contract --test contract`. The query integration cases use archives built through the engine and share its test binary. Run them with `cargo xtask test -p polylogue-engine --test engine -E 'test(/^store::/)'`.

A changed file outside a package selects the tests whose sources name it, such as `include_str!("../../../README.md")` or `../../docs` joined to the manifest directory. A changed data file there also selects every other test, unless a package declares under `package.metadata.devkit.read-by-tests` in its manifest which tests read it. The check verifies declared reader names against the reported tests in each selected package, including filtered and ignored cases. It uses the original inventory even after a test failure. A failed reader check rules out a host retry.

For related edits, combine cases in a warm checkout, for example `cargo xtask test -p polylogue-store --lib -E 'test(first_case) | test(second_case)'`. For quick feedback, a recent pass on a nearby revision can justify skipping a rerun after an unrelated edit. The [landing queue](#landing) checks the combined tree.

Select the package and target first. A name filter alone can still build unrelated binaries. With `-p polylogue`, use `--lib` to skip the CLI executable and end-to-end harness for unit tests. Use `--test e2e` for the process tests. Cargo builds the executable those tests launch from the same package. Reducing `--build-jobs` limits concurrent compilation, but a single large test crate can still need several GiB. Check the job's peak and available memory before setting a tighter job limit.

The arguments are those of `cargo nextest run`: `-p` takes a package name or a quoted glob, `--exclude` goes with `--workspace`, `-E` chooses tests within the packages, and without a package every one is selected. `--changed` (against `origin/master`) or `--base REF` keeps the tests that the changes since the merge base, including local ones, can affect. `--build-jobs` and `--test-threads` limit resources. `--partition hash:K/N` runs one shard, and an empty shard passes. `cargo xtask scenarios` selects the real-daemon integration target. `cargo xtask scenarios --case NAME` runs one case file of `examples/cases`, and builds only after a code change. See [Testing](testing.md) for fixtures and test design.

Run `cargo fmt --all` and stage the formatted files. The commit hook checks staged whitespace and Rust formatting, including partial staging and renames.

Run `cargo xtask gen` on the pinned dependency graph to update workspace-hack
and regenerate `extension/src/providers.js` from the origin registry. Unlink
local overrides first. Use `cargo xtask gen --check` (`gen -- --check` on a job runner) to compare the generated
files without rewriting them. The application’s command tests validate the serialized
operation names alongside the declarations.

## Full check

`cargo xtask check` runs formatting, generated file checks, quick Nix checks,
schema history, extension installation and checks, Clippy and the Rust suite.
A failed validation, including a denied lint, leaves the check failed while
independent steps and tests continue. A compilation error stops the build.
Standalone `lint` still stops at the first failure.
The schema check compares an ordinary commit to its first parent and checks
each transition in a staged batch. Run it in a checkout with Git history.
Use `--changed` or `--base REF` to narrow the Rust tests while developing.
A Nix-only diff under either option skips Clippy and Rust tests.

Shared [devkit run history](https://github.com/Sinity/polylogue-sinex-common/blob/master/crates/devkit/README.md#runs) distinguishes stalled builds from test failures. Check the last Cargo event before retrying.

### Sessions that observed a landing

Run `cargo xtask landing-sessions OWNER/REPO FULL_SHA` with the published squash ID.
The command reads the local devkit landing history and asks the running
Polylogue service through the installed read-only client. It accepts a single
merged receipt for that repository and commit. Missing, ambiguous or
inconsistent evidence fails the command, as does an incomplete query.

The JSON result names the queue controller and check job and lists the source
commits in the queue's recorded order. Each observation identifies a session,
its tool call and the call's [HEAD evidence](live-sessions.md#live-state).
Only a full commit ID in a recorded HEAD move qualifies. An empty list means
no recorded match. The call's `head_attribution` is the weakest evidence
across its moves. A commit appearing during a call can have another maker.
The queue publishes the squash. Neither these observations nor the Git
author field establish who wrote surviving content.

## Repository security

GitHub lists dependency alerts under Security → Dependabot and secret
scanning alerts under Security → Secret scanning. Check repository settings
for Dependabot alerts and secret scanning push protection separately.
On 27 December 2026 push protection was enabled for Polylogue and common
and disabled for Sinex. Dependabot alerts were disabled for all three.

## Landing

Submit finished changes as ready pull requests. Keep unfinished work in
draft. Push fixes to the same ready PR to requeue it.

During pre-release the
host runs `cargo xtask check` in a clean checkout in the locked Nix shell.
It supplies `DEVKIT_TEST_BASE` for the merge check. Polylogue checks for ignored errors first, before formatting, generated files,
workspace-hack, schema history and any package checks. It skips
quick Nix and extension checks only for nonempty diffs confined to Rust
files under `crates/` and `xtask/` and
Markdown under `docs/`. It builds the affected test targets and runs the affected safety
cases selected by `merge_tests` in `xtask/src/main.rs`. These cover archive
integrity, faults, schema changes, activation and recovery. Keep new safety
suites in that selection. Changes to the settings catalog or its cases in
`crates/polylogue/src/tests.rs` check that each key affects its consumer.
Changes to the agent manual or the command and protocol declarations that
supply it check how many whole session titles fit beside the manual in the
startup brief. The same check runs for changes to `brief.rs`,
`brief/directory.rs`, `brief/fit.rs` or `brief/tests.rs` in that crate.

Changes to the README, renderer, CLI, protocol, MCP, web or text output also select the cross-client answer, Morrow terminal tour, web footer replay and README examples in the same affected test run.

When only Markdown under `docs/` changes and the
only affected tests read CLI and MCP examples at runtime, the merge check
skips their build. The safety filter would exclude both after compilation.
Other readers and mixed changes retain normal selection. Scheduled master CI runs
all-target Clippy and ordinary Rust
cases. Local `lint` and full `check` still run Clippy.
The report distinguishes filtered cases from passes. A signed `local-check`
attests to this merge check on the submitted tree, not a full test run.

Nextest retries failures once. The host reruns persistent failures alone,
then compares remaining failures with the merge base. A test that also
fails there does not count against the change. Local `check --base REF`
and `check --changed` still run ordinary affected cases.

The queue stages ready changes on master and checks that proposal once.
A failed group splits in half, older changes first. Only a change that
fails alone is sent back. After the first passing group lands, the queue
immediately stages the remaining changes on the new master. Without an
advance it waits one minute. Transient reads get two retries with backoff.
A host error stops the cycle without blaming a pull request.

After a pass the queue merges the group's pull requests through GitHub,
oldest first, and compares each result with the checked chain. If a head or
master changes midway, the rest waits for the next cycle. Each member's
status is posted just before its merge and names the checked commit.

The scheduled workflows on master (the full `check`, `fuzz`, `properties`
and `package` on push) are the thorough checks. A failing one becomes a
Beads issue (external reference `ci:Sinity/polylogue/<workflow file>`),
noted again on each later failure and closed when it passes; fix it
forward.

After a failure rerun only what failed: `cargo xtask why` names the cause
of the checkout's last run and prints the next command, for tests
`cargo xtask test --failed RUN`. `cargo xtask changed --explain` shows why a
change selects its tests and what they took before.

Use `cargo xtask land --verify NUMBER` to check a draft without merging.
To repeat a failed check, use `cargo xtask reproduce TASK_NUMBER/JOB_ID`
with the complete identifier in the queue comment. A new head requeues a
change that failed alone. Never launch a second queue.

## A daemon to probe

For everyday development, enter `nix develop` in the checkout and start
its daemon in a scratch home.

```sh
dev_root=$(mktemp -d "${TMPDIR:?}/polylogue-dev.XXXXXXXX")
cargo xtask run --root "$dev_root" --watch
```

Put a representative source file in the printed home. Use the printed CLI
path from a second terminal to read the conversation, or open the printed web
address. Reuse `"$dev_root"` to keep the archive and inputs across restarts. The printed `archive:` line is the archive the started daemon reports serving. The root's `config/polylogue/polylogue.toml` is written only when missing; if one already there sends the daemon to another archive, a `note:` line under it says which file, why, and the `archive = ` line that serves the root's own.
Omit `--root` for a temporary archive removed on shutdown. The sandbox passes
through `PATH`, clears the rest of the inherited environment, and sets
`HOME`, the XDG directories and `TMPDIR` under the root. The daemon binds an ephemeral
loopback port and reports its URL in the banner and `runtime.json`. Use a fresh root and the printed CLI to keep source discovery and
client requests within the temporary deployment. The
`cargo_xtask_run_serves_its_scratch_archive_and_stops_with_its_daemon`
scenario exercises this launcher with `--binary` and a parent environment
pointing to separate synthetic provider homes.

When launching the raw checkout binary, use the same environment for the
daemon and every client. This runs sourced capture until idle with empty
provider directories and the web listener off.

```sh
scratch=$(mktemp -d "${TMPDIR:?}/polylogue-raw.XXXXXXXX")
polylogue="$PWD/target/debug/polylogue"
mkdir -m 700 "$scratch/home" "$scratch/config" "$scratch/data" \
    "$scratch/state" "$scratch/cache" "$scratch/runtime" "$scratch/tmp"
(
    cd "$scratch" || exit
    env -i HOME="$scratch/home" XDG_CONFIG_HOME="$scratch/config" \
        XDG_DATA_HOME="$scratch/data" XDG_STATE_HOME="$scratch/state" \
        XDG_CACHE_HOME="$scratch/cache" XDG_RUNTIME_DIR="$scratch/runtime" \
        TMPDIR="$scratch/tmp" "$polylogue" --archive "$scratch/archive" \
        --listen off --json daemon --until-idle
)
```

An alternate `--archive` gets its own spools automatically. A sourced
daemon uses the supplied `HOME` for default provider paths. Use the raw
binary for this boundary because installed commands can supply deployment
paths. To use a separate deployment file, name it with `--config`. The
daemon still has its caller's OS permissions. Provider overrides, symlinks
and paths recorded in inputs can lead outside the scratch root. Use
`daemon --no-sources` for archive-only work.

The `services` VM runs `nix/checks/isolation.py` as its test account. It
places a Morrow transcript in the account's passwd home, checks that a
sourced run with empty scratch directories sees zero inputs, then points
`HOME` at the account's home and checks that a separate run captures the
transcript. For the same trial outside the VM, use a disposable account with
a synthetic home and paths that account can read.

```sh
checkout=$PWD
fixture=examples/morrow/claude-code/projects/-home-op-morrow/7f3a2c10-0001-4000-8000-000000000001.jsonl
sudo -u polylogue-test -- python3 "$checkout/nix/checks/isolation.py" \
    "$checkout/target/debug/polylogue" /home/polylogue-test "$checkout/$fixture"
```

Use a fresh root when testing first capture. To compare two builds,
start both binaries from separate copies of the same stopped archive and
check which parser and conversation calculation versions the copies contain.
A version change can schedule work across the entire archive even for a
small append. For installation, service configuration and real-client
acceptance, deploy the selected package and repeat the relevant client probe.

Use `--watch` to subscribe to source changes before the first build and restart after a successful rebuild. The watcher skips the scratch root and build outputs. A build that fails to compile, or compiles and does not start, leaves the previous daemon serving; a new build that already upgraded the archive can keep the previous one from starting again, and the next working build then serves. `runtime.json` in the root names the process, socket, web address, archive and CLI. Its `stale` is null while the current sources serve and otherwise says why they do not. Each checkout builds and serves one development daemon at a time from its own sources. Use `--binary PATH` instead of `--watch` to serve a prebuilt binary. Stopping the command stops the daemon, including on Ctrl-C or SIGTERM.

## Measuring

Measure on a sample of real inputs with `cargo xtask bench` (see [Testing](testing.md#benchmarks) for what each command measures and the results schema). Keep the population, samples and results private and outside the repository.

```sh
cargo xtask bench inventory "$population" --discover "$polylogue" --out "$inventory"
cargo xtask bench sample --inventory "$inventory" --size 1G --seed 1 --out "$samples"
cargo xtask bench cold --sample "$samples/1G-seed1" --binary "$polylogue" --memory-max 8G --cpus 0-7
cargo xtask bench pair --before base="$old" --after change="$new" --out "$pairs" \
  cold --sample "$samples/1G-seed1" --memory-max 8G --cpus 0-7
cargo xtask bench compare "$pairs/pair-ID/base" "$pairs/pair-ID/change"
```

Run benchmarks through the host's `measure` operation, which serializes measurements and gives them lower CPU priority, and coordinate measurements that share a disk.

### Profiling

`cargo xtask bench profile --tool samply|perf WORKLOAD <options>` runs a workload once under samply or `perf record --call-graph fp` and writes one profile per daemon (`profile.json.gz-N` or `perf.data-N`) in the run directory, beside the results. A profiled run is not a timed run, and `bench compare` refuses it. Profile the `profiling` build, which keeps symbols and line tables, with frame pointers:

```sh
CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS="$CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS -C force-frame-pointers=yes" \
  cargo build --locked --profile profiling -p polylogue
cargo xtask bench profile --tool samply cold --sample "$samples/1G-seed1" \
  --binary "${CARGO_TARGET_DIR:-target}/profiling/polylogue"
samply load "$run_directory/profile.json.gz-0"
```

Under perf, the run then folds each `perf.data-N` through `perf script` into `perf.folded-N` beside it: one line per distinct stack, outermost frame first, led by the kind of daemon thread that ran it (`parse` for `polylogue-parse-3`, `main` for the main thread), then its sample count, the input flame-graph tools take. `perf-hot.json` gives each kind of thread its share of the samples and its twenty hottest frames, by own samples and by samples anywhere on the stack. The daemon names its threads for the stage they run, so this is where each phase spends its CPU; the command prints it after the run's figures. When the tool is not on `PATH`, or `kernel.perf_event_paranoid` is above what it needs, the command refuses with that reason before anything runs and writes nothing.

Profiling uses the host programs `perf`, `samply` and `sqlite3_analyzer` on `PATH` (table and index sizes of a kept archive's databases). At `perf_event_paranoid` 2, `--tool perf` records user-space cycles and user call chains for the daemon it launches. Samply needs 1 or lower. Recording where threads wait (`--blocked`) needs 1 or lower too. In hosted runs use the matching unstripped binary or matching build-ID debug output. Compare CPU stacks with the daemon's own phase times and the unit's I/O accounting, so time spent waiting for storage is visible.

**Blocked time.** `bench profile --tool perf --blocked WORKLOAD` also records each time a thread leaves a CPU, with its stack, and when it runs again. `perf.blocked-N` holds the microseconds each stack waited, and `perf-blocked.json` gives each kind of thread its CPU samples beside its blocked seconds, what they waited for (sleep, lock or queue, storage, poll, pipe or socket, told from the kernel's frames) and the functions that waited longest. A thread taken off while it could go on is counted as preempted, not blocked. The time after a wake-up until the thread runs belongs to the wait. A worker without work waits for its queue, so read a long wait together with its function. `lost_records` above 0 means that some waits are missing.

**Heap.** `bench profile --tool heaptrack WORKLOAD` writes the allocations (`heap.allocations-N`, calls) and the bytes held at the peak and left at the end (`heap.peak-N`, `heap.leaked-N`) by stack. The program's own allocator, mimalloc, is invisible to heaptrack, so the command refuses a normal build. Add `--no-default-features` to the build command above. Such a build allocates through the system: compare it with another one of its kind, not with the shipped program.

Before `--blocked` or heaptrack records the workload, it records a small planted program, and refuses to go on unless the program's sleep shows as blocked and not as CPU, its loop as CPU, and the memory it holds as held.

`cargo xtask bench profile-diff RUN_DIR_A RUN_DIR_B` compares the folded stacks of two profiled runs of the same work: CPU samples, blocked time, allocations and heap by function and kind of thread, the largest difference first. Function names are compared without the hash a build adds. A run whose stacks name no function of the product is refused.

Normal journal priorities are error, warning and information. Set `POLYLOGUE_LOG_PERFORMANCE=1` on the process to add a debug-priority record each time the loop goes idle after working, was slow or failed. The record gives the outcome, phase times, work counts and archive writes. It stays out of the recent events returned by `status` and includes no file names or conversation text. With it on, the daemon also records every finite read it answers, not only the slow ones ([operations](operations.md#latency-classes-and-deadlines)): the operation, the time and the SQLite steps, which `cargo xtask bench readers` reads to give each reader call its cost, and its six costliest statements: steps, steps in full table scans, sorts, runs and time, with the statement's text (never its bound values) cut to 240 characters.

The reader benchmark compares stable SQL views in ordered pages and records each view's row counts. Use `bench readers --sessions 0 --every-session` when checking stable views and the standard reader probes without reading full transcripts. This uses two already settled archive copies.

For a private benchmark, set `POLYLOGUE_WRITER_PROFILE` to an output file. The daemon replaces it every two seconds and on exit with SQLite costs and plans from its writer activity record. The trace uses SQL with placeholders. Recording and planning add overhead. The `write_starts` histogram counts each outer writer unit once, including failures, with boundaries at 1, 10, 100 and 1,000 ms. It reports the maximum in microseconds and the failed subset separately. The interval includes starting the transaction, acquiring the main write lock and scheduling delays. Joined units acquire no lock and add no sample.

A log copy can delay a write before it reaches SQLite. `max_all_held_us` records the longest completed interval during which the writer deferred even work with a waiting caller. It includes wakeup delay. A background copy that lets these writes through contributes nothing.

The daemon always counts the seconds of each pipeline stage, the CPU time of each kind of named thread, its memory, and the index writer's work since it started; `status --details` reports them under `COUNTERS` (`counters` in JSON), and `bench` takes them from its last status into the results.

## Shared crates

Start shared changes in polylogue-sinex-common. Use `cargo xtask link-common PATH` to build Polylogue against that checkout. With no path it uses `POLYLOGUE_SINEX_COMMON` or the sibling checkout. The link resolves into a lock of its own, so `Cargo.lock` keeps the pinned commit and can be committed while linked. `cargo xtask unlink-common` returns to the pin. `lint` and `check` skip generating and verifying the workspace-hack while linked because it describes the pinned Git dependency graph. Common's `products` checks exercise the products with the proposed revision. After common merges, the `Update product locks` workflow opens or updates Polylogue's `update-polylogue-sinex-common` pull request, which moves the common lock to the new common master. Convert callers there. See the [shared dependency guide](https://github.com/Sinity/polylogue-sinex-common#depending-on-this-repository).

## Package

`nix build` builds the optimized release package. The runtime is stripped and keeps unwinding. A separate `debug` output keeps the symbol table and line tables from the same build. `polylogue --version` reports the package revision, and version and help work before deployment. `nix flake check` also checks extension packaging, Rust and Nix formatting, settings and both modules. Its `behavior` VM exercises the packaged daemon, CLI, MCP and native messaging. Its `services` VM exercises the installed Home Manager commands, XDG configuration, sourced scratch-home isolation, shared-state retry recovery, MCP routing, and Git discovery.

`nix build .#polylogue-extension` produces Chrome and Firefox archives and an unpacked Chrome extension. The overlay exports both packages. Standalone setups using the bare package need Git on `PATH` for repository identity and commit capture. For a local artifact use `npm --prefix extension run build -- --out DIR`, with `--version VERSION` after the separator to override the artifact version only. The builder strips development suffixes and validates the browser version. Output includes `build-manifest.json`. For a source release use `npm --prefix extension version VERSION --no-git-tag-version`, then update `extension/manifest.json` to the browser version and review it with the package and lock. Test the unpacked extension in a browser to check runtime behaviour.

The `package` workflow publishes master's runtime closure and the `polylogue-dependencies` compiler artifacts to `sinity.cachix.org`. Pushes confined to the listed verification and development files leave an ongoing release build alone. During a batch of merges, a newer automatic build supersedes an unfinished one. To publish a selected release, including an intermediate or verification-only commit, use `gh workflow run package -f rev=SHA` with its full commit hash. Later master pushes leave this explicit build running. Before deployment, verify the selected revision through the [landing queue](#landing) and confirm its package was published. The package log records the source path, revision, Nix archive hash and closure size.

For profiling, use the exact package revision and fetch its debug output with `nix build --max-jobs 0 --no-link --print-out-paths "github:Sinity/polylogue/REV#default^debug"`. The package workflow publishes both outputs to the signed cache. Match the runtime's GNU build ID from `readelf -n` to the file under the debug output's `lib/debug/.build-id`. Point GDB's `debug-file-directory` at that output's `lib/debug`. A live service's `/proc/PID/exe` identifies its actual executable. Older packages without a build ID need a package built with the separate output.

## Deployment modules

Import `homeModules.polylogue` or `nixosModules.polylogue` and declare the archive in `services.polylogue`.

```nix
services.polylogue = {
  enable = true;
  archives.work = {
    path = "/home/alice/archive";
    settings.http.listen = "127.0.0.1:7777";
  };
};
```

Each archive gets a `polylogue-NAME` command and service. With multiple
archives, set `defaultArchive` to the one served by the bare `polylogue`
command. In Home Manager that command is the native executable. Its
configuration is linked at `$XDG_CONFIG_HOME/polylogue/polylogue.toml`,
which the daemon, CLI and native browser host all discover normally. The
default archive's named command, `plg` and `plog` point at the same
executable. Other named commands pass their dedicated `--config` file and
keep their own capture state. If you customize XDG homes in Home Manager,
enable `xdg.enable` and use its session environment.

The NixOS system-service module also requires an existing `user`. Its
wrappers select the service account's home and XDG paths, and provide Git
when it is missing from `PATH`. For Home Manager, provide Git on the normal
client and service `PATH` when using repository capture.

Set `settings` and `notices` as described in [configuration](installing.md#configuration).
Explicit-config archives, including those in the NixOS module, can
declare `sinex` alongside them. On the Home Manager default archive,
Polylogue reads the archive's own `sinex.toml`. Primary mode is
currently refused by the runtime.

Services use readiness notification, a watchdog and restart backoff.
A normal stop allows time to drain queued writes. A failed disk sync or
archive refusal prevents automatic restart. The Home Manager service's
name is stable across package and configuration changes. Activation
normally restarts it when the executable changes. Restart it explicitly
after a TOML-only change. Hosts can set `Unit.X-SwitchMethod = "keep-old"`
on the user unit for an explicit restart even after package upgrades.
Use the unit's normal systemd options for mount checks, placement,
resources and site-specific notifications.
