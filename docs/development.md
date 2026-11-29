# Development

## Set up

Enter with `nix develop`, or run `direnv allow` to load the same shell. Keep local settings in the ignored `.envrc.local`. Cargo uses `target/` unless `CARGO_TARGET_DIR` is set or the shell selects a per-checkout target through `sinnix-cargo-target`. The shell supplies the check tools, SQLite, the time zone database, and coverage and fuzzing tools. `nix develop .#format` supplies just the pinned toolchain, Git and diff. Both shells select `.githooks` if Git has no hooks path. Rustup, the shells and the package take Rust and its components from `rust-toolchain.toml`. Change the compiler in polylogue-sinex-common and both products together.

With `SCCACHE_DIR` and `XDG_RUNTIME_DIR` set and no custom Rust compiler wrapper, the development shell uses sccache. The host target helper can set the cache location beside the checkout targets. Set `SCCACHE_CACHE_SIZE` to override the 4 GB default. Checkouts share cached compilations and have separate server sockets. Look for hits, misses and uncacheable compilations in the xtask summary.

## While writing

Type-check a package and its tests with `cargo check --locked -p PACKAGE --tests` (`compile` on a job runner). Run the tests you write or change with `cargo xtask test -p PACKAGE --lib -E 'test(NAME)'` (`focused`). Use `--test NAME` for an integration target or `--bin polylogue` for the application's unit tests. The default targets are those marked for testing, including opted-in examples. A scoped build compiles the selected targets and their dependencies with the same features as the workspace test build. Declare shared dependency features in `[workspace.dependencies]` and run `cargo hakari generate` after changing dependencies or features.

Use `-p` and `--exclude` with package names or quoted globs. This package selection intersects the packages selected by `--changed` (against `origin/master`) or `--base REF`. Both compare against the merge base and include local changes. Use `-E` to choose tests within those packages. Without package or base filters, every package is selected. Put xtask options before test-name filters and other nextest arguments. Use `--partition hash:K/N` to run one shard, and `--junit PATH` for results even when tests fail. Empty shards pass. `cargo xtask scenarios` selects the real-daemon integration target. See [Testing](testing.md) for fixtures and test design.

Run `cargo fmt --all` (`fmt`) and stage the formatted files. The commit hook checks staged whitespace and Rust formatting, including partial staging and renames. When the origin registry changes, use `cargo xtask extension-providers` to regenerate `extension/src/background/providers.js`. A sources test compares the table with the registry.

## Hosted check

GitHub runs these jobs in parallel for pull requests, pushes to master and manual runs. The required `check` job requires success from every job below.

| Job | Command |
|---|---|
| `lint` | `cargo xtask fast` checks formatting, the workspace-hack crate and Clippy with and without the application's `sinex` feature. |
| `test` | `cargo xtask test --partition hash:K/4` runs one of four nextest shards. |
| `nix` | `cargo xtask nix` checks Nix formatting, settings rendering and module evaluation. |
| `browser` | `npm --prefix extension run check` runs lint, manifest validation and the JavaScript suite, including generating and checking release archives. |

On a pull request, the test and Nix jobs add `--base HEAD^1` to compare GitHub's merge commit with the base branch tip it was tested against. Rust tests cover changed packages and their dependents, with narrower selection where the changed files or test functions allow it. Workspace-wide inputs can select every test. Markdown outside packages selects tests only when a test declares it as an input. Nix checks run when changes touch `nix/`, `flake.nix` or `flake.lock`. Exact-revision dispatches check everything, including the landing queue's combined tree.

On a master push, `check` links to the successful staging attempt when its final pull request and Git tree match the push. Direct pushes, different trees and unavailable results run every check. Master still runs lint and publishes the shared build cache for subsequent runs.

Read the test job summary for failed tests and tests taking at least 10 s. Logs include failure output, and artifacts `junit-K` record outcomes and durations when nextest writes a report. Use `gh run view RUN --log-failed` to open the failing logs and compare with the same test on master. For local results use `cargo xtask status` and `cargo xtask history runs`.

Use `cargo xtask check` locally to reproduce a hosted failure. It runs formatting, workspace-hack verification when unlinked, Nix checks, Clippy and Rust tests in sequence. Add `--changed` or `--base REF` to narrow the Nix checks and tests. With either flag a diff confined to Nix inputs selects the Nix checks in place of Clippy and Rust tests.

Hosted Rust jobs use rustup and the flake's `check-tools` package for nextest, cargo-hakari, zsh, fish, zip and Node. Hosted builds use unpacked split debug information, including for tests. The local profile keeps debug information together because sccache does not store the split files. The development shell uses mold and compressed debug sections.

Hosted jobs can reuse master's saved build for unchanged packages. Only `lint` on a master push saves it, after `cargo xtask test --no-run` builds the test binaries and `cargo xtask prune-build` removes artifacts unused by Clippy, tests and xtask. Use `cargo xtask warm` to prepare a target with both Clippy configurations and the test binaries.

## Landing

Resolve review threads after answering their findings, then mark the pull request ready. Apply `hold` and comment with the reason to keep it open. While the landing queue is running, let it merge the pull request. Its batch accepts open, green pull requests from this repository that target master and have no draft, hold, unresolved review or conflict. Forks are handled separately because hosted staging has repository secrets.

`dev/land --queue` takes up to eight ready pull requests oldest first and tests their combined tree on master's tip. It leaves out a pull request if it conflicts with an earlier one in the batch. Each hosted run records its exact staging branch, commit and requested revision. The queue waits for a new run to report those details before it trusts the result. On Linux with `flock`, a replacement controller in the same checkout can resume the hosted run for the same base, ordered source heads and staged trees. Independent controllers use separate staging branches and commits.

After the check, changed or no longer ready pull requests wait for the next cycle. An unchanged green batch is squash-merged in order with the exact heads it tested. If master moved in a package the batch changes, the queue tests again. A red batch splits in half. A single red pull request gets one numbered rerun before the queue comments with the failures and waits for its head to change.

Use `--once` for one cycle or `--dry-run` to see its batch without pushing or merging. `dev/land NUMBER` waits for one ready pull request and uses the base recorded by its check to decide whether it needs another check. It normally refuses while a staging branch exists. Its dry run exits 0 only when it would merge now.

## A daemon to probe

For everyday development, enter `nix develop` in the checkout and start
its daemon in a scratch home.

```sh
dev_root=$(mktemp -d "${TMPDIR:?}/polylogue-dev.XXXXXXXX")
cargo xtask run --root "$dev_root" --watch
```

Put a representative source file in the printed home. Use the printed CLI
path from a second terminal to read the conversation, or open the printed web
address. Reuse `"$dev_root"` to keep the archive and inputs across restarts.
Omit `--root` for a temporary archive removed on shutdown. The sandbox passes
through `PATH`, sets home, XDG, source and temporary directories under the
root, and chooses a free web port.

Use a fresh root when testing first capture. For a replay comparison,
start both binaries from separate copies of the same stopped archive and
check which parser and conversation calculation versions the copies contain.
A version change can schedule work across the entire archive even for a
small append. For installation, service configuration and real-client
acceptance, deploy the selected package and repeat the relevant client probe.

Use `--watch` to subscribe to source changes before the first build and restart after a successful rebuild. The watcher skips the scratch root and build outputs. A failed build leaves the previous daemon serving. Each checkout builds and serves one development daemon at a time from its own sources. Use `--binary PATH` instead of `--watch` to serve a prebuilt binary. Stopping the command stops the daemon, including on Ctrl-C or SIGTERM.

## Measuring

Compare ingest changes on the same host and sample. Draw a sample with `cargo xtask bench sample` and measure a first build with `cargo xtask bench run`. Use `cargo xtask bench pair --a BASE=PATH --b CHANGE=PATH` with two prebuilt `first_build` executables. The pair alternates builds and limits each repetition with `--memory-max`. Read saved results with `cargo xtask bench runs` and `cargo xtask bench show`.

Use `cargo xtask bench tails` for the last pages of archived sessions or `cargo xtask bench reads` for synthetic cold and warm reads. Choose where to keep benchmark manifests, sample copies, archives and reports with `--root DIR`. By default the location comes from `POLYLOGUE_BENCH_HOME` or the `polylogue-bench` directory under XDG data. See [Testing](testing.md#benchmarks) for figures to report.

On the host runner, use `measure` for benchmarks, index rebuilds with a prebuilt binary and measurement drivers. Coordinate measurements that share a disk. The host's declared operation sets admission and resource priority.

Use Linux `perf` from the development shell for CPU stacks. Build the release executable with symbols for the profiling run, keep the binary and profile together, and use a separate run from the paired timings.

```sh
CARGO_PROFILE_RELEASE_DEBUG=line-tables-only CARGO_PROFILE_RELEASE_STRIP=none \
  cargo build --release --locked -p polylogue-engine --example first_build
build_dir=${CARGO_TARGET_DIR:-target}/release
perf record -e cpu-clock:u -F 99 --call-graph dwarf -o "$profile_dir/first-build.data" -- \
  "$build_dir/examples/first_build" --home "$sample_home" --dir "$profile_dir/archive"
perf report --stdio --no-inline -i "$profile_dir/first-build.data"
```

Use an existing private directory for `profile_dir` and a fresh archive inside it. In hosted runs use the matching unstripped binary or matching build-ID debug output. Compare CPU stacks with native phase wall times and systemd I/O accounting so time spent waiting for storage is visible. Keep raw profiles and the sample home private.

Normal journal priorities are error, warning and information. Set `POLYLOGUE_LOG_PERFORMANCE=1` on the process to add debug-priority pass timings for captures, slow passes and failures. The record gives the outcome, phase times, work counts and archive writes. It stays out of the recent events returned by `status` and includes no file names or conversation text.

Set `POLYLOGUE_TIMING_WORKERS` to print pipeline stage and worker CPU times at daemon exit. On GNU/Linux this also prints C allocator statistics.

## Shared crates

Start shared changes in polylogue-sinex-common. Use `cargo xtask link-common PATH` to build Polylogue against that checkout. With no path it uses `POLYLOGUE_SINEX_COMMON` or the sibling checkout. Run `cargo xtask unlink-common` before committing locks. `fast` and `check` skip workspace-hack verification while linked because it describes the pinned Git dependency graph. Common's `products` checks exercise the products with the proposed revision. After common merges and Sinex adopts the revision, the `Update product locks` workflow opens or updates Polylogue's `update-polylogue-sinex-common` pull request. It moves the Sinex pin and the common lock together. Convert callers there. See the [shared dependency guide](https://github.com/Sinity/polylogue-sinex-common#depending-on-this-repository).

## Package

`nix build` builds the optimized release package with Sinex event kinds and standalone archive support. The runtime is stripped and keeps unwinding. A separate `debug` output keeps the symbol table and line tables from the same build. `polylogue --version` reports the package revision, and version and help work before deployment. `nix flake check` also checks extension packaging, Rust and Nix formatting, settings and both modules. Its `behavior` VM exercises the packaged daemon, CLI, MCP and native messaging. Its `services` VM exercises the Home Manager service and aliases, literal paths and Git discovery.

`nix build .#polylogue-extension` produces Chrome and Firefox archives and an unpacked Chrome extension. The overlay exports both packages. Standalone setups using the bare package need Git on `PATH` for repository identity and commit capture. For a local artifact use `npm --prefix extension run build -- --out DIR`, with `--version VERSION` after the separator to override the artifact version only. The builder strips development suffixes and validates the browser version. Output includes `build-manifest.json`. For a source release use `npm --prefix extension version VERSION --no-git-tag-version`, then update `extension/manifest.json` to the browser version and review it with the package and lock. Test the unpacked extension in a browser to qualify runtime behaviour.

The `package` workflow publishes the tip of master's runtime closure and the `polylogue-dependencies` compiler artifacts to `sinity.cachix.org`. During a batch of merges, a newer master push supersedes an unfinished automatic package build. To publish a selected release, including an intermediate commit, use `gh workflow run package -f rev=SHA` with its full commit hash. Later master pushes leave this explicit build running. Use the existing successful check for the selected revision, or dispatch `gh workflow run check -f rev=SHA` when it still needs verification. Deploy after the package is published. The package log records the source path, revision, Nix archive hash and closure size.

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

Each archive gets a `polylogue-NAME` command and service sharing explicit archive and XDG paths. With several archives, set `defaultArchive` for the `polylogue`, `plg` and `plog` aliases. NixOS also requires an existing `user` and runs its commands with that account's home and configured XDG paths. Wrappers put the caller's Git first and supply their own when needed.

Set `settings`, `sinex` and `signals` as described in [configuration](installing.md#configuration). Omitted settings use the binary defaults. Supply credential file paths. For deployments on Sinex the module requires the day setting to come from Sinex. Activation restarts services on a package change. Restart after a configuration-only change to apply it. Services use readiness notification, a watchdog and CPU and I/O weights below interactive work. After a storage failure or archive refusal the service stays stopped. Register hooks, MCP and shell completion with [`polylogue install TARGET`](installing.md#installing). Home Manager can configure [browser native messaging](installing.md#deployment) for the selected archive.

## Host job runner

[AgentCTL operations](../.agentctl/project.toml) clear the inherited `CARGO_TARGET_DIR` so the shell can select and seed the checkout's target. `fast` and `compile` share the compile queue, `focused` uses the normal queue, and `check` and `package` use the bulk queue. `package` runs the full flake checks. `fmt` uses the formatting shell, and `lock` updates selected lock entries. Use `extension` for npm commands, `extension_package` for the extension build and Nix formatting, and `land_queue` for the landing queue. For a separate build target use `exec` with `env CARGO_TARGET_DIR=DIR` before the command, and use that directory exclusively for this checkout.
