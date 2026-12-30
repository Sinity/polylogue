# Cloud sessions

A cloud session is a coding session that runs at a provider: a Claude Code
session on claude.ai/code, or a Codex thread in Codex cloud. What it said and
did is in a transcript, when one can be had ([capture.md](capture.md#live-origins)).
That it was launched, which turns were submitted, how they ended, what they
used and which branch, commit and pull request came of it can be known
without one, by the program that launched it.

Such a program keeps the live state of its sessions and exports what it knows
as an exchange file. Polylogue keeps the history: it imports the file, keeps
every line, and reads all lines of a session together. The state of a job now
is the other program's to say. What a line says a session was doing is an
observation with its time, and never a live state here
([live-sessions.md](live-sessions.md)).

## The exchange file

`polylogue import FILE` takes a file of `hosted-session/1` lines: UTF-8, one
JSON object on each line, recognized by the `schema` of its first object
under any file name. Origin `cloud-session`.

- **One line** holds everything one store of the launching program knew of
  one session when the line was written: `provider`, `session_id`, `store`, `revision`,
  the turns it submitted, usage and amounts as the provider reported them,
  the branches the work went to, and in `gaps` why a value is missing.
- **It is kept as written**, as one event `cloud_session` of the session it
  names. No message is made of it: a transcript stays the only source of what
  was said, and a session known from lines alone has no messages.
- **A file can be written again, appended to, joined with another or imported
  again**, in any order. A line already stored is the same event.
- A line that is not JSON, names no session of its provider, or has no
  `store` or `revision` is reported as unreadable with its reason, and the
  others are read. A line of another version of the format is set aside as one
  this build does not read. A file of such lines is kept for one that does.
- A word or field not known here is kept in the line and never read as
  success. A value that is not one of its field is missing, with the reason
  `malformed`.

## Which session it is

| Provider | ID in a line | Session |
|---|---|---|
| Codex | the thread's UUID | `codex:UUID`, the session its rollouts and `codex exec` streams have |
| Claude | `session_…`, or `cse_…` for the same session | `claude-code:session_…`, the session of the page `https://claude.ai/code/session_…` |

- A `task_e_…` ID is a Codex cloud task from an account export or the
  extension, origin `codex-cloud`. No line connects the two, so neither does
  Polylogue.
- No copy of a hosted Claude session's transcript has the ID of its page:
  its records name a UUID, and a teleported copy has another. The transcripts
  stay sessions of their own.
- `launched_by` names the local agent session that submitted a turn. It gives
  a `spawn` link for the task that started the session and a `send` reference
  for a later message ([sessions.md](sessions.md#session-links)).

## What the lines of a session say together

- **Within a store the highest revision stands.** It holds all the store
  knew, so an earlier line adds nothing.
- **Stores are joined, and none replaces another.** Two machines can follow
  one session. A turn has one ID in every store and counts once.
- **A value one store has fills what another lacks.** An `accepted` answer
  settles a submission another store holds as `uncertain`. Of a branch, its
  pull request, its checks and the session's activity, the last observation
  stands with its own time.
- **Two different values are a conflict**, and neither stands. The reading
  names the field and both values.

### A store restored from a backup

A store that goes back to an earlier state can use a revision again for
something else, and nothing in one line shows it. Two lines of one store and
revision that differ, or a later revision that lacks a turn an earlier line
has, are a conflict that names the store, and no turn is dropped. Which of
two different values is right stays open.

A writer avoids this by giving a restored store a new random `store` ID and
keeping the IDs of its turns. The histories then join as those of two stores
do: the revisions no longer collide, and a turn both have counts once.
Raising the revision above any exported before works too.

### Rendered conversations

A Markdown export gives no message IDs or timestamps. Its headings are
inferred boundaries. A heading inside a fenced code block stays in the text.
An unchanged prefix of another export keeps the same names, even when two
successive sections say the same thing.

When typed history also exists, the reading shows its messages once if the
export's user and assistant prose matches a single consecutive exchange.
The roles and texts must agree, the sequence must begin with a prompt and
include an answer, and matching from either end must select the same items.
The duplicate mark records that this was inferred. An ambiguous exchange
remains visible. Both files and their descriptions remain in the archive.

### Exec streams

An exec stream identifies its thread. Its item numbers are local to the
stream. A command's result replaces its start at the original place. The
description can name a turn in the launcher’s records. If a single matching
submission identifies a prompt in typed history, the reading shows an
answer once when its text occurs once in each account of that turn. A
repeated answer or one in a different turn stays distinct. The stream
adds no second copy of the receipt’s usage.
