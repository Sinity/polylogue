# Cases

Each `NAME.toml` here is a test: files a tool wrote, ways they reach the
archive, and what a reader is then shown. The facts are written by hand from
the files and the documentation, never copied from an answer.

```sh
cargo xtask scenarios --case NAME   # or: --case all
```

The program behind that command reads the case files when it runs, so a change
here needs no build. It lies in the checkout's Cargo target directory as
`debug/polylogue-case` and also runs by itself: `polylogue-case NAME`. It
refuses to run when the code has changed since it was built (`--as-built`
runs it still) and hides the engine's log (`--log` shows it). The ordinary suite
splits the sorted case files across four tests. Select
`every_case_file_gives_its_facts` to run all four.

A case is always delivered with each file whole, in pieces with the last file
first and a restart (unless `pieces = false`), in each of its own `way`s, and
at last from the stored bytes with the files gone. Every way must show the
facts, and a second pass over unchanged files must read and store nothing.
In the piecewise run, documents and browser attachment outcomes arrive whole,
as their producers publish them. Capture logs still arrive in pieces.

## Format

An unknown key, a repeated name, a file here that no case reads and a session
without facts are errors.

- `about`: what the case shows, in a sentence.
- `[[file]]`: `name`, `at` (its path under the home) and its contents, once:
  `text`, `asset` (a file beside the case), `json`, `json_lines`, `claude`
  (`{ user = ID, session, says }` or `{ assistant = ID, session, says }`) or
  `hooks` (`{ id, at_ns, event, session, provider, payload }`). With
  `after = NAME` the contents follow those of an earlier entry. A second
  entry with the same `at` is the file saved later. A file under `exports/`
  is imported.
  In place of `at` and contents, `describes = { record, retrieved_at, base,
  with }` is the description beside a retrieved record of a cloud session,
  which names that entry's session and digest, the digest of the entry `base`
  it was made from, and the further keys of `with`.
- `[[note]]` (`name`, `about`, `text`) and `[[brief]]` (`name`, `session`,
  `text`): what is written into the archive itself, at its step or when the
  files are complete. A brief was sent and delivered.
- `[[claim]]` (`name`, `about`, `evidence`, `text`) records a claim and
  the reference it cites. `[[translation]]` (`name`, `message`, `original`,
  `from`, `to`, `text`) aligns a translation to a single-block message.
  The original text fixes both hashes even before that message arrives.
- `[[body]]` (`name`, `text`, `count`): a body stored by its hash alone, which
  no file holds; with `count` that many, each with its number after the text.
- `[[way]]`: `name`, `chunk` (the most one part of a parse reads) and `steps`.
  - `"store"`, `"restart"`, `"rebuild"`, `"older_parser"`, `"new_index"`,
    `"new_index_fails_once"`, `"fails_once"`
  - `{ write = { file, lines, bytes } }` writes on up to the first `lines`
    lines and `bytes` bytes more, or to the end. The same form:
    `write_during_parse`, `write_during_reparse`, `write_during_new_index`,
    `gives_way`, `stops_during_parse`, `truncate`, `truncate_during_parse`.
  - `{ rewrite = NAME }`, and so `recreate`, `recreate_during_parse`, `remove`,
    `compress`, `unreadable`, `future_time`, `import`, `import_interrupted`.
  - `{ fails_at = { point, skip } }`: a store that fails at a fault point
    declared in `crates/store/src/fault.rs`. `{ killed_at = { point, skip } }`:
    a store in a process that is killed there. `{ held_at = { point, skip,
    write } }`: a store held there while a file grows. `{ new_index_killed_at =
    { point, skip } }`: a new index beside the serving one, in a process that
    is killed. A point that is not reached is a failure.
  - `{ aged = { file, days } }` dates a file so many days back.
    `{ fill_held = { write, opens } }` deletes the index and has the loop fill
    it with a second index beside it. While that one is held complete, a file
    grows and the session `opens` is opened, and both must be shown.
    `{ fill_killed_at = { point, skip } }` kills such a fill, and `"fill"`
    goes on with it.
  - `{ import = NAME }` may come in any order and more than once.
    `{ import_killed_at = { file, point, skip } }`: that import, in a process
    that is killed. It is asked again later in the way, or at its end.
  - `{ append_lines = { file, from, to } }` writes the lines after the first
    `from` one at a time and stores each before the next.
  - `{ shows = N }` changes nothing: N sessions with a transcript are shown.
    `{ waiting = N }` counts those known only by their events.
  - `"seed_vectors"` stores synthetic answers for one query in two embedding
    spaces. `"check_vectors"` checks both results and purchase totals.
  - `"other_spelling"` reaches the home by another path from here on.
  - `{ pack = { name, since } }` writes a pack of the archive as it is, with
    `since` one that holds what the named pack does not.
    `{ import_pack = { name } }` after `"leave_archive"` imports it; once it is
    here, a further import must add nothing. `killed_at` or `fails_at` in
    either stops it at a fault point, and it must then be asked again.
    `{ pack_refused = NAME }`: the pack it builds on is not here, so it is
    refused. An archive restored from packs must not lack a body it names.
  - `{ author = NAME }` writes the named record. `"leave_archive"` exports
    what was authored and goes on in an empty archive over the same files; a
    read of the archive that was left is a failure. `"bring_authored"`
    imports the export, and fails if a brief could then be sent again.
    `{ bring_fails_at = POINT }` and `{ bring_killed_at = POINT }` stop that
    import, which must then be asked again.
- `[facts]`: `sessions` (every one with a transcript) and `waiting` (every one
  known only from events).
  `notes` (`"ABOUT: TEXT"`) and `briefs` (`"SESSION: TEXT"`) list what was
  authored, in the order of its time. `claims` lists `"ABOUT <- EVIDENCE: TEXT"`.
  `translations` lists `"translation:LANG MESSAGE_REF BLOCK_REF: TEXT"`.
  The reader must find the current translation and matching block hash.
- `[[facts.session]]`: `id` and any of `title`, `texts`, `with_parents`,
  `events`, `hook_ids` (all native IDs, with multiplicity), `attachments`. List available attachments as
  `"MESSAGE BLOCK SLOT DIGEST"` in message order, counting blocks and slots
  from zero. The reader hashes the bytes it can open.
  `responses` (how many its own usage sums). `holds` lists its
  own messages block by block (`user: TEXT`, `assistant: TEXT`, `thought:
  TEXT`, `call TOOL: COMMAND`, `result: OUTPUT`, `missing: WHAT`), and `calls`
  how each call ended (`TOOL: OUTCOME REASON exit CODE N ms in DIRECTORY`,
  without what is unknown).
- `[facts.counts]`: `messages`, `tool_calls`, `events`.
- `[facts.usage]`: what `measure usage` sums over every session, `responses`,
  `input_tokens`, `output_tokens` and `api_cost_nusd` (in nano-USD).
