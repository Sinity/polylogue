# Polylogue

Polylogue preserves AI-work evidence and makes it useful to people and agents:
original inputs, sessions and lineage, search, measurement, authored knowledge,
Pages and context. Agents use the same capabilities as the operator.
Standalone is runnable; primary mode on Sinex remains a design, not a
prerequisite for current capabilities (`docs/primary-mode.md`).

## Design and ownership

Read [architecture](docs/architecture.md) and the area page indexed by
[docs/README.md](docs/README.md) when relevant. These describe intended
behavior and mark what is not built; CLI help, MCP schemas and module
documentation describe the current build. Change the owning design page with
the behavior, and remove its "not built" mark when you build the thing.
Beads holds selected work, unresolved choices and evidence. Do not treat
every unimplemented design as a prerequisite or every discovery as a task.

- Preserve original input bytes, revision identity, authored state and paid
  outputs. The index is derived from the archive and must be independent of
  input arrival order. One normal catch-up path; ordinary reopen handles
  interruption. Do not add repair or reconciliation subsystems.
  `docs/archive.md` owns the actual storage contract. Existing file and
  transaction boundaries may be reconsidered on evidence, not by fiat.
  An index that has caught up locally does not mean the provider's history
  is complete.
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
  SQLite, all SQL text and the archive and index rows, `query` compiles
  plans, `reading` assembles readings, `render` presents replies, `engine`
  captures and catches up, `polylogue` serves clients. `testkit`, `sandbox`,
  `clients/python`, `extension`, `xtask` and `nix` own tests, clients and
  development/deployment. A boundary holds in the source, not only in a
  header comment. Read the actual implementation for current details;
  avoid redundant inventories.

## Engineering

Make complete coherent changes. One mechanism per concept: replace the old
implementation and all its callers, tests and docs together, and delete
what the change leaves without a caller rather than keep it behind
`allow(dead_code)` or a test-only caller. External provider formats remain
supported as original evidence. Rebuild derived data from originals;
preserve irreplaceable bytes, authored records and paid vectors.

No compatibility shims, second readers or permanent dual formats for
Polylogue's own data. An older form of its own records is converted once,
in place, by its file's format step; readers and retries know only the
current form. A one-time conversion or recovery of stored data is an
offline tool that writes ordinary rows: nothing of it stays in catch-up,
parsing or the schema, and the tool goes once it has run on the real
archive.

The archive files keep every table, column and name ever added to them.
Add one only for a fact a user reads, or a guarantee the existing rows
cannot give, and say which in the pull request. Index tables are derived
and free to change. Do not add tables, columns, states or counters that
describe the system's own progress, or meet each edge case with one more
recorded fact and one more check when the rows already there decide it.

Prefer deep useful abstractions, direct data flow and ordinary names. Name
a thing by what it does, in the words an engineer outside the project would
use: a version check, a pending queue, a busy state. The
[terms](docs/architecture.md#terms) keep one meaning in code, SQL, wire,
help and docs; a new domain concept enters that list in the change that
introduces it, and an ordinary mechanism gets no coined word. Comments
explain constraints, not project history. Decide from typed facts the code
holds, never by searching generated SQL or rendered text. Derive a list
from its declaration instead of keeping a second by hand. Split a file by
concern before growing it past about 1,000 lines, and a function past
about 150.

The earlier Python implementation accumulated repair and bookkeeping;
consult its format knowledge and tests when parity matters, not as
obligatory reading for unrelated changes. Do not port its machinery. Remove
unnecessary representations, coordination and dead code rather than wrap
them. Undecided foundational designs require evidence and comparison, not
another rewrite disguised as cleanup. A rename is finished when every
caller, doc and stored name agrees and the sentences it touched still read
correctly.

No arbitrary input truncation or size-based refusal: page/stream with
bounded resources and honest continuation. Return a useful deadline outcome.
Use explicit configuration and `Clock` from binary main; no library reads of
ambient environment or system zone. Rust/rustfmt, modules as `name.rs` with
children in `name/`.

Tests exercise observable behavior against independently known outcomes,
through the entry a caller uses: a setting through its variable or file, a
command through its client. Use neutral goldens, Morrow fixtures, real
archive paths, durability and property tests where they establish a
guarantee. A cost guarantee is a scaling bound (more input costs at most
proportionally more) from one shared counter in the store's `fixture`. Do
not assert exact statement, step or batch counts, keep replaced code as an
oracle, assert a mock's value, restate a helper, pin SQL text or plan
shape, or loosen expectations merely to pass. A removed mechanism needs no
test that its spelling is gone. Tests live in their own files, one per
module or guarantee (`docs/testing.md`); test-only switches stay out of
product types.

Speed is established by measurement, not by a count in a test. Measure on
comparable inputs, cache state and resource limits, with paired benchmarks
when applicable, and report useful time, CPU, memory and write-volume
evidence rather than benchmark-specific fast paths. Measure a change to
the index writer, to catch-up or to a read every request takes against its
predecessor on real-sized state before it is activated. Watch the rate
from the first minutes; when it is below the predecessor's, stop and
profile.

Before releasing any schema or index upgrade, measure the upgrade on a copy
of a representative real archive. When it makes a large part of an
installed index (or archive) be computed again, also time the actual
upgrade from the previous release and a fresh index build, check the
results and the common reads, and compare with the
[documented targets](docs/architecture.md#targets). Keep the release held
while it misses them. See
[release measurement](docs/testing.md#convergence-release-acceptance).

## Development and delivery

[Development](docs/development.md) owns commands, environments, the full
check and landing. Select packages and targets for the affected work.
Verify actual behavior through the relevant clients and retire disposable
run data. A development command or helper that would serve Sinex too
belongs in devkit; extend it there instead of rebuilding it in `xtask`.

Branch from `origin/master`; stage explicit paths, preserve others' changes
(the repository's worktrees share a stash), and explain why in commits.
Open a pull request as a draft, which the queue skips; mark it ready when
the work is finished and, while the campaign you work in has a reviewer,
its review has passed. Master requires
`local-check` on the exact pull request head: the host's signed result of
a check of the clean committed snapshot in the locked Nix environment. The
queue also checks the combined tree before merging. Nightly confirmation
is advisory. Run the queue only through the declared `land_queue`
operation. Keep hooks and protection; fix a broken default branch. One PR
can deliver many related changes. Its description gives the outcome, why,
verification and material limits.

## Privacy, shared crates and cloud

Public source, fixtures, commits, PRs and docs contain no private captures,
credentials, real databases or private analyses. Use neutral synthetic
fixtures. Private measurements on real data report evidence and figures
without publishing content. Inspection is read-only; implementation includes
routine delivery and deployment, within the requested scope. Operator
decisions govern privacy, spending, publication audience and product intent.

Share code in polylogue-sinex-common only for mechanics both products use
now. Follow its [dependency guide](https://github.com/Sinity/polylogue-sinex-common#depending-on-this-repository).
Verify both products against the shared change. Land common first, then
publish its exact master pin with the caller changes. Keep local links
out of committed locks.

In cloud sessions include the common repository and source
`"${CLOUD_PREFIX:-../.cloud}/env.sh"` in command shells when present;
otherwise use the [shared setup guide](https://github.com/Sinity/polylogue-sinex-common/blob/master/dev/cloud/README.md).
Use normal xtask commands, preserve resumed work, and open a PR rather than
merging from cloud. Real-archive measurements and host activation require
the actual host; report them as not run if unavailable.
