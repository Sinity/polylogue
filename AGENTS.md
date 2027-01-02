# Polylogue

Polylogue preserves AI-work evidence and makes it useful to people and agents:
original inputs, sessions and lineage, search, measurement, authored knowledge,
Pages and context. Agents use the same capabilities as the operator.
Standalone is runnable; primary mode on Sinex remains a design, not a
prerequisite for current capabilities (`docs/primary-mode.md`).

## Design and ownership

Read [architecture](docs/architecture.md) and the area page indexed by
[docs/README.md](docs/README.md) when relevant. The pages describe what is
built, as CLI help, MCP schemas and module documentation do;
[docs/unbuilt.md](docs/unbuilt.md) holds designs that are not built. Beads
holds selected work, unresolved choices and evidence. Change the owning page
when the behavior changes, and move a design there when it is built. Do not
treat every unbuilt design as a prerequisite or every discovery as a task.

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
formats remain supported as original evidence. Keep one-way conversions in
numbered SQL steps. Do not teach the runtime about specific pairs of old
and new rule versions. A new encoding of a disposable cache cannot make
an otherwise valid published answer stale. Rebuild derived data from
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
use paired benchmarks when applicable. Report useful time, CPU, memory
and write-volume evidence rather than benchmark-specific fast paths.

When a change makes much of the archive be computed again, measure a
representative sample for a few minutes and report it, as
[release measurement](docs/testing.md#release-measurement) says. The
one-hour rebuild is a goal, not a release condition.

## Development and delivery

[Development](docs/development.md) owns commands, environments and local overrides.
Select packages and targets for the affected work. Verify actual behavior
through the relevant clients and retire disposable run data.

Branch from `origin/master`; stage explicit paths, preserve others' changes
(the repository's worktrees share a stash), and explain why in commits.
Master requires `local-check` on the commit submitted for landing, and passing
every test is not a merge prerequisite; [Landing](docs/development.md#landing)
says what is checked, when, and what to do after a failure.
The queue checks the combined tree once and splits only failed groups.
Do not pre-check each head or open manual integration PRs for batching.
Run the queue only through the declared `land_queue` operation.
Leave unfinished work as a draft PR, which the queue skips. Keep hooks and
protection; fix a broken default branch. One PR can deliver many related
changes. Its description gives the outcome, why, verification and material
limits. An index that has caught up locally does not mean the provider's
history is complete.

Whoever lands a change closes the beads it finishes, naming the commit, even when another owner holds the claim. What remains, including a measurement that waits for a release, moves to the bead that will do it. Acceptance states behaviour, not test names, and does not wait for another bead's release.

## Privacy, shared crates and cloud

Public source, fixtures, commits, PRs and docs contain no private captures,
credentials, real databases or private analyses. Use neutral synthetic
fixtures. Private measurements on real data report evidence and figures
without publishing content. Inspection is read-only; implementation includes
routine delivery and deployment, within the requested scope. Operator
decisions govern privacy, spending, publication audience and product intent.

Share code in polylogue-sinex-common only for genuinely common mechanics.
Follow its [dependency guide](https://github.com/Sinity/polylogue-sinex-common#depending-on-this-repository).
Verify both products against the shared change. Land common first, then
publish its exact master pin with the caller changes. Keep local links
out of committed locks.

In cloud sessions include the common repository and source
`"${CLOUD_PREFIX:-../.cloud}/env.sh"` in command shells when present;
otherwise use the [shared setup guide](https://github.com/Sinity/polylogue-sinex-common/blob/master/dev/cloud/README.md).
Use normal xtask commands, preserve resumed work, and open a PR rather than
merging from cloud. Real-archive measurements and host activation require
the actual host; report them as not run if unavailable.
