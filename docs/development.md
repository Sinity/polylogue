# Development

## Set up

Enter with `nix develop`, or run `direnv allow` to load the same shell. Keep local settings in the ignored `.envrc.local`. Cargo uses `target/` unless `CARGO_TARGET_DIR` is set by the caller or host. The shell supplies the check tools, SQLite, the time zone database, and coverage and fuzzing tools. `nix develop .#format` supplies just the pinned toolchain, Git and diff. Both shells select `.githooks` if Git has no hooks path. Rustup, the shells and the package take Rust and its components from `rust-toolchain.toml`. Change the compiler in polylogue-sinex-common and both products together.

Where the host runs a shared sccache server (it exports `SCCACHE_DIR` and `SCCACHE_SERVER_UDS`, and the socket exists) and no custom Rust compiler wrapper is set, the development shell compiles through it. A host that exports `SCCACHE_CLIENT` selects the executable paired with its server. Otherwise the shell uses its packaged client. The shell never starts or stops the server. Without the socket or an executable client, builds run uncached. Checkouts, jobs and interactive shells share cached compilations. The xtask summary gives the server's hits, misses and uncacheable compilations during the run (other builds running at the same time count too), or says the cache did not serve the run.

## While writing

Type-check a package and its tests with `cargo check --locked -p PACKAGE --tests` (`compile` on a job runner). Run the tests you write or change with `cargo xtask test -p PACKAGE --lib -E 'test(NAME)'` (`focused`). Use `--test NAME` for an integration target or `-p polylogue --lib` for the application's unit tests. The default targets are those marked for testing, including opted-in examples. Each package declares the features its tests need in its dev dependencies. Declare shared dependency features in `[workspace.dependencies]` and run `cargo hakari generate` after changing dependencies or features.

For store unit tests use `cargo xtask test -p polylogue-store --lib`. These use the child-process helpers in `polylogue-sandbox` without building the engine or a second copy of the store. The query integration cases use archives built through the engine and share its test binary. Run them with `cargo xtask test -p polylogue-engine --test engine -E 'test(/^store::/)'`.

AgentCTL runs `fast`, `compile`, `check`, `scenarios` and `focused` on a snapshot of the working tree taken at submission. You can keep editing while the job runs. Its result applies to the submitted tree. Focused jobs reuse incremental compiler state in the verification slot. The shell runs incremental units directly and uses the shared compiler cache for eligible dependencies in the same build. Use `--cached` before the test selection to disable incremental compilation for a one-off batch, as broad checks do. Use `--target-dir /path/to/target` to select another target.

For related edits, combine cases in a warm checkout, for example `cargo xtask test -p polylogue-store --lib -E 'test(first_case) | test(second_case)'`. Select the package and target first. A name filter alone can still build unrelated test binaries. For quick feedback, a recent pass on a nearby revision can justify skipping a rerun after an unrelated edit. Hosted checks cover the integrated changes.

AgentCTL jobs that use the default development shell share its cached Nix environment within each checkout. The shell hook still runs for every job and selects the target and compiler wrapper. On machines without AgentCTL, the launcher uses `nix develop`.

Use `-p` and `--exclude` with package names or quoted globs. This package selection intersects the packages selected by `--changed` (against `origin/master`) or `--base REF`. Both compare against the merge base and include local changes. An affected run reports the source commit and tree, resolved base commit, merge base, and effective Nextest arguments. The package scope and affected test filter come from the same selection. Results from a dirty checkout are provisional. Use `-E` to choose tests within those packages. Without package or base filters, every package is selected. The resource limits `--build-jobs` and `--test-threads` can precede or follow the package and target selection. For example, `cargo xtask test --build-jobs 2 --test-threads 2 -p polylogue-store --lib` builds just the store unit tests and their dependencies. Put xtask options before test-name filters and other nextest arguments. Use `--partition hash:K/N` to run one shard, and `--junit PATH` for results even when tests fail. Empty shards pass. `cargo xtask scenarios` selects the real-daemon integration target. See [Testing](testing.md) for fixtures and test design.

Run `cargo fmt --all` (`fmt`) and stage the formatted files. The commit hook checks staged whitespace and Rust formatting, including partial staging and renames. When the origin registry changes, use `cargo xtask extension-providers` to regenerate `extension/src/background/providers.js`. A sources test compares the table with the registry.

## Hosted check

GitHub runs these jobs in parallel. On a pull request it runs `lint`, `nix` and `browser`, and their result is the status `quick`. On the landing queue's staging commit, on a push to master and on a manual run it runs every job, and their result is `check`. Master requires `quick` and `check` on a pull request's head: `quick` from the pull request's own run, `check` from the queue after a green staging run of the tree that merges.

| Job | Command |
|---|---|
| `lint` | `cargo xtask fast` checks formatting, the workspace-hack crate and Clippy. Schema history checks use the merge or landed commit's actual first parent, or every first-parent transition in a staging batch. See [archive layouts](archive.md#how-the-stored-layout-changes). |
| `test-build` | `cargo xtask test-archive FILE` builds the suite once. The checkout launcher and test selection fixture run here because they invoke Cargo. |
| `test` | Nextest runs the remaining tests in four hash partitions from the archive with Cargo and rustc off PATH. |
| `nix` | `nix build --no-link .#checks.x86_64-linux.quick` checks Nix formatting, settings rendering and deployment modules, including the browser native host manifest. |
| `browser` | `npm --prefix extension run check` runs lint, manifest validation and the JavaScript suite, including generating and checking release archives. |

A pull request's jobs run on GitHub's merge commit. Clippy covers every target, so tests type-check, but no test runs. The Nix job checks the flake's aggregate directly and can reuse unchanged derivations. The staging commit holds the batch's exact tree on master's tip and runs everything. When it is green the queue posts the commit status `check` on each member's head; its description names the merged tree and the staging commit, and its link is the run. A new head starts without it. To see the full suite on a head before it is ready, dispatch it: `gh workflow run check.yml --ref BRANCH -f rev=HEAD` runs every job on that exact commit, titled `Full check of HEAD`, with the result `full check of the head`. It tests that commit, not a merge with master, so it never counts as `check`. A `rev` that is not the tip of the dispatched branch is refused. `gh run list -w check.yml -e workflow_dispatch -b BRANCH` finds it.

On a master push, `check` links to the successful staging attempt when its final pull request and Git tree match the push. Direct pushes, different trees and unavailable results run every check. Master still runs lint and publishes the shared build cache for subsequent runs.

Read the test job summary for failed tests and tests taking at least 10 s. Logs include failure output, and artifacts `junit-K` and `junit-builder` record outcomes and durations when Nextest writes a report. Use `gh run view RUN --log-failed` to open the failing logs and compare with the same test on master. For local results use `cargo xtask status` and `cargo xtask history runs`.

Use `cargo xtask check` locally to reproduce a hosted failure. It runs formatting, workspace-hack verification when unlinked, the flake's quick checks, Clippy and Rust tests in sequence. Add `--changed` or `--base REF` to narrow the tests from one captured list of changed paths. With either flag a diff confined to Nix sources skips Clippy and Rust tests.

Hosted Rust jobs use the flake's `check-tools` package for Nextest, cargo-hakari, zsh, fish, zip, Node and mold. The jobs that build also set up rustup, link with mold and use unpacked split debug information, including for tests. The local profile keeps debug information together because sccache does not store the split files. The development shell uses mold and compressed debug sections.

Hosted jobs can reuse master's saved build for unchanged packages. On a master push, `lint` records the checkout commit and saves the cache only after the test build and pruning both succeed. Pruning checks the artifacts used by Clippy, tests and xtask before removing unused ones. A job that cannot compare its checkout with the recorded commit discards the restored target and keeps its Cargo dependency caches. Use `cargo xtask warm` to prepare a target with Clippy's results and the test binaries.

## Landing

Keep unfinished work as a draft; mark the pull request ready when it is. While the landing queue is running, let it merge the pull request. Its batch accepts open, green pull requests from this repository that target master and are neither drafts nor conflicting. Forks are handled separately because hosted staging has repository secrets.

The queue runs as the `land_queue` operation; do not start a second copy. `cargo xtask land --queue` (devkit's landing script, which Sinex and the shared repository run too) takes up to eight ready pull requests oldest first and tests their combined tree on master's tip. It leaves out a pull request if it conflicts with an earlier one in the batch. Each hosted run records its exact staging branch, commit and requested revision. The queue waits for a new run to report those details before it trusts the result. On Linux with `flock`, a second controller in the same repository exits; a replacement controller can resume the hosted run for the same base, ordered source heads and staged trees.

After the check, changed or no longer ready pull requests wait for the next cycle. An unchanged green batch gets `check` on its heads and is squash-merged in order with the exact heads it tested. If master moved while the batch was tested, the queue tests again. A red batch splits in half. A single red pull request gets one numbered rerun. If that also fails, the queue posts a failed `check` on its head, comments with the failures and waits for its head to change. A pull request with nothing run on its head is listed as `no check`: GitHub runs no check on a branch that conflicts with master.

Use `--once` for one cycle or `--dry-run` to see its batch without pushing or merging. `cargo xtask land NUMBER` waits for `quick` on one ready pull request, then tests it alone on a staging commit and merges it when green. It normally refuses while a staging branch exists. Its dry run exits 0 only when it would merge now.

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
`HOME`, the XDG directories and `TMPDIR` under the root. It chooses a free
web port. Use a fresh root and the printed CLI to keep source discovery and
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

Use `--watch` to subscribe to source changes before the first build and restart after a successful rebuild. The watcher skips the scratch root and build outputs. A failed build leaves the previous daemon serving. Each checkout builds and serves one development daemon at a time from its own sources. Use `--binary PATH` instead of `--watch` to serve a prebuilt binary. Stopping the command stops the daemon, including on Ctrl-C or SIGTERM.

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

Run benchmarks through the host's `measure` operation, which serializes measurements and gives them lower CPU priority, and coordinate measurements that share a disk. `bench tails` and `bench reads` keep their reports and lock under `--root DIR`, by default `POLYLOGUE_BENCH_HOME` or the `polylogue-bench` directory under XDG data. Read the reports `bench reads` records with `cargo xtask bench runs` and `cargo xtask bench show`.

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

The development shell provides `perf`, `samply` and `sqlite3_analyzer` (table and index sizes of a kept archive's databases). At `perf_event_paranoid` 2, `--tool perf` records user-space cycles and user call chains for the daemon it launches. Samply needs 1 or lower. Kernel stacks and time spent off the CPU need a lower setting or `sudo` for that run. In hosted runs use the matching unstripped binary or matching build-ID debug output. Compare CPU stacks with the daemon's own phase times and the unit's I/O accounting, so time spent waiting for storage is visible.

Normal journal priorities are error, warning and information. Set `POLYLOGUE_LOG_PERFORMANCE=1` on the process to add a debug-priority record each time the loop goes idle after working, was slow or failed. The record gives the outcome, phase times, work counts and archive writes. It stays out of the recent events returned by `status` and includes no file names or conversation text. With it on, the daemon also records every finite read it answers, not only the slow ones ([operations](operations.md#latency-classes-and-deadlines)): the operation, the time and the SQLite steps, which `cargo xtask bench readers` reads to give each reader call its cost, and its six costliest statements: steps, steps in full table scans, sorts, runs and time, with the statement's text (never its bound values) cut to 240 characters.

The reader benchmark compares stable SQL views in ordered pages and records each view's row counts. Use `bench readers --sessions 0 --every-session` when checking stable views and the standard reader probes without reading full transcripts. This uses two already settled archive copies.

For a private benchmark, set `POLYLOGUE_WRITER_PROFILE` to an output file. The daemon replaces it every two seconds and on exit with SQLite costs and plans from its writer activity record. The trace uses SQL with placeholders. Recording and planning add overhead.

Set `POLYLOGUE_TIMING_WORKERS` to print pipeline stage and worker CPU times at daemon exit; `bench` sets it and copies those lines into the results. On GNU/Linux this also prints C allocator statistics.

## Shared crates

Start shared changes in polylogue-sinex-common. Use `cargo xtask link-common PATH` to build Polylogue against that checkout. With no path it uses `POLYLOGUE_SINEX_COMMON` or the sibling checkout. Run `cargo xtask unlink-common` before committing locks. `fast` and `check` skip workspace-hack verification while linked because it describes the pinned Git dependency graph. Common's `products` checks exercise the products with the proposed revision. After common merges, the `Update product locks` workflow opens or updates Polylogue's `update-polylogue-sinex-common` pull request, which moves the common lock to the new common master. Convert callers there. See the [shared dependency guide](https://github.com/Sinity/polylogue-sinex-common#depending-on-this-repository).

## Package

`nix build` builds the optimized release package. The runtime is stripped and keeps unwinding. A separate `debug` output keeps the symbol table and line tables from the same build. `polylogue --version` reports the package revision, and version and help work before deployment. `nix flake check` also checks extension packaging, Rust and Nix formatting, settings and both modules. Its `behavior` VM exercises the packaged daemon, CLI, MCP and native messaging. Its `services` VM exercises the installed Home Manager commands, XDG configuration, sourced scratch-home isolation, shared-state retry recovery, MCP routing, and Git discovery.

`nix build .#polylogue-extension` produces Chrome and Firefox archives and an unpacked Chrome extension. The overlay exports both packages. Standalone setups using the bare package need Git on `PATH` for repository identity and commit capture. For a local artifact use `npm --prefix extension run build -- --out DIR`, with `--version VERSION` after the separator to override the artifact version only. The builder strips development suffixes and validates the browser version. Output includes `build-manifest.json`. For a source release use `npm --prefix extension version VERSION --no-git-tag-version`, then update `extension/manifest.json` to the browser version and review it with the package and lock. Test the unpacked extension in a browser to check runtime behaviour.

The `package` workflow publishes master's runtime closure and the `polylogue-dependencies` compiler artifacts to `sinity.cachix.org`. Pushes confined to the listed verification and development files leave an ongoing release build alone. During a batch of merges, a newer automatic build supersedes an unfinished one. To publish a selected release, including an intermediate or verification-only commit, use `gh workflow run package -f rev=SHA` with its full commit hash. Later master pushes leave this explicit build running. Use the existing successful check for the selected revision, or dispatch `gh workflow run check -f rev=SHA` when it still needs verification. Deploy after the package is published. The package log records the source path, revision, Nix archive hash and closure size.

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

## Host job runner

[AgentCTL operations](../.agentctl/project.toml) clear the inherited `CARGO_TARGET_DIR` so the host can select and seed the checkout's target. `fast` and `compile` share the compile queue, `focused` uses the normal queue, and `check` and `package` use the bulk queue. `package` runs the full flake checks. `fmt` uses the formatting shell, and `lock` updates selected lock entries. Use `extension` for npm commands, `extension_package` for the extension build and Nix formatting, and `land_queue` for the landing queue. For a separate build target use `exec` with `env CARGO_TARGET_DIR=DIR` before the command, and use that directory exclusively for this checkout.

Use `focused` for a package's test suite as well as for specific tests. Where AgentCTL's environment helper is installed, focused jobs reuse the Nix shell across source edits and still run the shell hook for each job. Standalone runs prefer `/dev/shm` where available.

A completed `focused` attempt returns its checkout, Git revision and tree,
dirty state, arguments, test counts and run ID through
`agentctl job result ID --job-id JOB --attempt N --json` under `value`.
Match the job, attempt, source and selection before reusing the result.
A launch or build failure can leave no report. Use the job outcome and log
in that case and the run ID for individual test results.

On Linux hosts where Bubblewrap can create a mount, `focused` and
`check` put disposable archives in private memory-backed scratch under
`DEVKIT_SCRATCH`. Its 2 GiB limit is shared across test threads. Memory is
charged as used and released with the last process. Other hosts use job
scratch on disk. Use `focused --disk-fixtures` to require disk or
`focused --memory-fixtures` to require the private mount.

Compiler output, the nested Cargo workspace used to test package selection
and archives reopened after interrupted writes use the build filesystem.
Keep crash and recovery tests there through `TEST_DURABLE_TMPDIR`.
