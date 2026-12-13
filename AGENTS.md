# Polylogue

Polylogue preserves AI-work evidence and makes it useful to people and agents:
original inputs, sessions and lineage, search, measurement, authored knowledge,
Pages and context. Agents use the same capabilities as the operator.
Standalone is runnable; primary mode on Sinex remains a design, not a
prerequisite for current capabilities (`docs/primary-mode.md`).

## Design and ownership

Read [architecture](docs/architecture.md) and the area page indexed by
[docs/README.md](docs/README.md) when relevant. These describe intended
behavior; CLI help, MCP schemas and module documentation describe the
current build. Beads holds selected work, unresolved choices and evidence.
Change the owning design page when the behavior changes. Do not treat
every unimplemented design as a prerequisite or every discovery as a task.

- Preserve original input bytes, revision identity, authored state and paid
  outputs. The index is derived from the archive and must be independent of
  input arrival order. One normal catch-up path; ordinary reopen handles
  interruption. Do not add repair or reconciliation subsystems.
  `docs/archive.md` owns the actual storage contract. Existing file and
  transaction boundaries may be reconsidered on evidence, not by fiat.
- Keep the rules for what a result means separate from how it is computed.
  Incremental updates and building from empty read the same stored facts,
  apply the same deterministic composition rules and commit results
  through the same index writer. Reuse a derived result only after
  showing that nothing it depends on changed.
- Sessions and lineage use recorded relationships; compactions are context
  boundaries. Authorship follows actual source/channel evidence, not an
  arbitrary caller field. Keep missing, unknown, unavailable and encrypted
  content distinct from empty or negative results.
- Annotations own authored knowledge and revisions; Pages arrange references,
  authored text and queries rather than copying captured material. Queries,
  saved results and deliveries use their existing identity and evidence
  semantics. Prefer these primitives to new state-specific registries.
- One operation declaration, typed request/reply and reference grammar drive
  CLI, MCP, HTTP and web. Keep policy and physical execution separate.
  Unsupported operations are typed refusals; unknown cost/time is not zero.
- `crates/model` has domain types, `sources` format readers, `store` owns
  SQLite and the archive and index rows, `query` compiles plans, `reading` assembles
  readings, `render` presents replies, `engine` captures and catches up,
  `polylogue` serves clients. `testkit`, `sandbox`, `clients/python`, `extension`,
  `xtask` and `nix` own tests, clients and development/deployment. Read the
  actual implementation for current details; avoid redundant inventories.

## Engineering

Make complete coherent changes. One mechanism per concept: replace the old
implementation and all its callers, tests and docs together. No compatibility
shims or permanent dual formats for Polylogue's own data. External provider
formats remain supported as original evidence. Rebuild derived data from
originals; preserve irreplaceable bytes, authored records and paid vectors.

Prefer deep useful abstractions, direct data flow and ordinary names. The
earlier Python implementation accumulated repair and bookkeeping; consult
its format knowledge and tests when parity matters, not as obligatory reading
for unrelated changes. Do not port its machinery. Remove unnecessary
representations, coordination and dead code rather than wrap them.
Undecided foundational designs require evidence and comparison, not another
rewrite disguised as cleanup.

No arbitrary input truncation or size-based refusal: page/stream with
bounded resources and honest continuation. Return a useful deadline outcome.
Use explicit configuration and `Clock` from binary main; no library reads of
ambient environment or system zone. Rust/rustfmt, modules as `name.rs` with
children in `name/`, tests in their own files (`docs/testing.md`).
Comments explain constraints, not project history. Names follow architecture
terms and mean the same thing in code, SQL, wire, help and docs.

Tests exercise observable behavior against independently known outcomes.
Use neutral goldens, Morrow fixtures, real archive paths, durability and
property tests where they establish a guarantee. Do not assert a mock's
value, restate a helper, pin accidental SQL text or loosen expectations
merely to pass. A removed mechanism needs no test that its spelling is gone.
Measure performance on comparable inputs, cache state and resource limits;
use `cargo xtask bench pair` when applicable. Report useful time, CPU, memory
and write-volume evidence rather than benchmark-specific fast paths.

Before releasing a change that makes a large part of an installed index
(or archive) be computed again, measure it on a copy of a representative
real archive: time the actual upgrade from the previous release and a
fresh index build, check the results and the common reads, and compare with
the [documented targets](docs/architecture.md#targets). Keep the release
held while it misses them. See
[release measurement](docs/testing.md#convergence-release-acceptance).

## Development and delivery

[Development](docs/development.md) owns commands and local overrides.
Enter `nix develop`. While editing use scoped `cargo check --locked -p
<package> --tests` and `cargo xtask test -p <package> --lib -E 'test(<name>)'`
or the corresponding declared operations. Choose package/target selection
for actual affected work; run `cargo hakari generate` after dependency or
feature changes. Test the real client/daemon on a reusable scratch archive
when relevant, and retire disposable run data.

Work in one coherent integration branch per change or campaign; choose
shared versus isolated checkouts according to the work. Read the relevant
design and callers, edit them in bulk, review the combined diff, and run
focused checks before comprehensive verification. No required micro-PRs,
per-layer verification, redundant reviews or per-item handoffs.

Branch from `origin/master`; stage explicit paths, preserve others' changes
(the repository's worktrees share a stash), and explain why in commits.
Master requires `quick` and the landing queue's `check`. The queue
(`cargo xtask land --queue`) tests the combined staging tree and lands
ready PRs; don't bypass it or rebase solely to refresh an otherwise ready
branch. Use `hold` with a reason for a genuinely paused PR. Keep hooks
and protection. Address actual review findings; fix a broken default branch.
One PR can deliver many related changes/tasks. Its plain description gives
the outcome, why, verification and material limits; include `Task: <id>`
for the owning work item when needed by the workflow. Use native check
references, not repeated pasted reports. Full local checks are useful for
reproducing hosted failures, not a default repetition of hosted checks.

The task is done when the requested behavior actually works at the relevant
scope, not when a patch or sample succeeds. Runtime work includes activation,
checking the result through the normal clients and finishing the data operation. For recovery
and migration, list the whole set of sources, import every recoverable
original and revision, authored record and paid output, check that they
read back correctly and are in an independent backup, then delete the
redundant copies and old rollback material. Name any evidence that is
genuinely unique or unavailable; do not leave avoidable gaps "to keep for
later". An index that has caught up locally does not mean the provider's
history is complete. Do not repeat an established expensive
operation just to satisfy paperwork.

## Privacy, shared crates and cloud

Public source, fixtures, commits, PRs and docs contain no private captures,
credentials, real databases or private analyses. Use neutral synthetic
fixtures. Private measurements on real data report evidence and figures
without publishing content. Inspection is read-only; implementation includes
routine delivery and deployment, within the requested scope. Operator
decisions govern privacy, spending, publication audience and product intent.

Share code in polylogue-sinex-common only for genuinely common mechanics.
Follow its [dependency guide](https://github.com/Sinity/polylogue-sinex-common#depending-on-this-repository).
Develop the complete change against local common with
`cargo xtask link-common [<path>]`; unlink before committing Cargo.lock.
Common's product checks verify the callers; land common first, then adopt
the exact published pin with the converted callers. Reuse the lock-update
branch where useful, not a separate PR for every caller.

In cloud sessions include the common repository and source
`"${CLOUD_PREFIX:-../.cloud}/env.sh"` in command shells when present;
otherwise use the [shared setup guide](https://github.com/Sinity/polylogue-sinex-common/blob/master/dev/cloud/README.md).
Use normal xtask commands, preserve resumed work, and open a PR rather than
merging from cloud. Real-archive measurements and host activation require
the actual host; report them as not run if unavailable.
