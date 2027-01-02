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

- A Codex UUIDv7 dates the creation of the thread, including when a receipt
  is the only evidence. A UUID without this clock and a Claude page ID give
  no start date. The time the launcher exported the line (`as_of`) dates the
  observation alone.
- A `task_e_…` ID is a Codex cloud task from an account export or the
  extension, origin `codex-cloud`. No line connects the two, so neither does
  Polylogue.
- Claude records carry a UUID. A retrieved transcript binds its copied
  records to the hosted session. In a local transcript a marked
  `remote_session_change` attachment identifies the hosted session. A
  page address in ordinary text supplies no link. A later turn by the
  local client belongs to its own session.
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

## Usage on a session read

The session header shows **Hosted receipts** (`hosted_usage` in JSON) when
exchange lines exist. It gives the number of stores and submitted turns,
coverage and conflicts. A cumulative receipt covers the session through
its turn. Otherwise each distinct turn with a usable receipt counts once.
Mixed scopes or contradictory totals give no sum. Unreported use and
all-zero placeholders remain unknown.

The API equivalent covers only individually priced turns. A requested
model alone cannot establish what ran. The header gives reasons for missing
prices and leaves the amount unknown when no turn can be priced. Neither
this estimate nor the receipt counters enter transcript totals. The same
work may appear in both sources. The original events retain the reported
amounts, counter names and gaps.

## Reading several captures together

### Decoded calls in Codex histories

A decoded call belongs to a position in the exact history its description
names. The turn and clocks must agree with that entry. A provider item ID
identifies the entry across snapshots, even if its position changes.
The decoder’s candidate ID is a guess.

For simultaneous entries without IDs, the reading aligns the full running
list with the full completed list in display order when the turn, start
and counts agree throughout. That order cannot identify individual calls.
Distinct decoded results stay visible. A later answer can replace an
unanswered request only for a provider ID or a single unambiguous entry,
and only when the tool and arguments agree. Incomplete evidence can leave
unresolved placeholders.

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

Commands match by exact command text and file changes by the ordered list
of operations and paths. Each must be unique in both accounts of the
confirmed turn. A reported final output and outcome must agree. Output
from a still-running call may be a prefix of the later result. Stream
items with no match follow their last shared item or the confirmed prompt.
A run-local item number alone cannot link a call across files.

Two captures of one launcher turn can overlap even when there is no
typed history. A later capture replaces an earlier one only when the
earlier sequence matches its opening items in order, by run-local ID and
content. A running result may have grown. Ambiguous matches remain visible.

### Claude prompts

A Claude copy can contain a queued command and the user record that
consumed it. The reading shows one prompt when a single direct user
record has the same timestamp and identical plain text. A queued command
without that record stays visible. When a copied launch includes a system
reminder followed by prose, the full text stays available and the writer
of that mixed record remains unknown.
