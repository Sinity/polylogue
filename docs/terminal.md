# Terminal interface

Run `polylogue` to see the current archive, then type a word to search. In a terminal, `polylogue chrono` lists matching sessions and `polylogue @1 read` opens the first one. Run both in the same terminal. A later list replaces the [row numbers](#row-numbers).

For a script, keep the [reference](references.md) from the result. Row numbers require a terminal on both input and output. Use `--json` for machine values, especially when a command or reference wraps on screen.

See [the picker](#the-picker) for interactive selection, [output](#output) for pipes and files, and [refusals](#refusals) when a command needs correction. The [Morrow tour](../README.md#a-tour-on-the-morrow-archive) gives you an isolated archive to try these features.

## The start screen

With standard input and output on a terminal, `polylogue` shows the archive headline, work waiting for you, capture problems and up to four recent conversations. It exits immediately after printing. Use the displayed `@1 read` command to open the first conversation on that terminal, or `polylogue sessions pick read` to choose another. Only numbered conversations make up this list. The [waiting and running views](saved-queries.md#built-in-saved-queries) are separate.

Home uses the same `query:recent` selection as the web reader. By default it lists conversations by last activity. If you replace the saved query, its rows and order take precedence. Aggregate rows have no numbered targets. That listing uses the time left in the status deadline and replaces the terminal’s previous row numbers. If unavailable, the screen says why and clears those numbers. `polylogue status` shows the full status view and `polylogue status --details` includes the source inventory.

With a pipe or line options (`--json`, `--deadline`, `--request-id`, `--wait`), bare `polylogue` still requests only [status](operations.md#status). Archive and corpus selectors alone keep the terminal start screen.

## The picker

One embedded fuzzy picker, with no external program, in an inline viewport below the prompt that leaves scrollback intact. It opens

- for `pick` in a line, over the selection's rows;
- for a verb with no selection, over its default selection ([interfaces.md](interfaces.md#a-verb-with-no-selection));
- for a one-row verb given several rows on a terminal;
- for Alt-p in any shell line, inserting the chosen references at the cursor (the key `install zsh` and `install fish` bind, [installing.md](installing.md#installing)).

It opens only when standard input and a display output are terminals and no machine format (`--json`, `--format json|jsonl`) is asked for; running inside a harness is not a condition of its own, since a harness's tool shell has no terminal. A single row runs directly only at the start of a complete listing with no further page. One row at the end of a longer listing still needs confirmation. With `resume --in`, the candidate list uses the calling directory. The requested destination directory, starting message and stop-source option apply only to the chosen session. An explicit `pick` may send its references to a pipe while drawing on terminal standard error, as the Alt-p shell binding does. Automatic pickers still require terminal standard output. The line runner prints the selected references once; drawing and explicit Ctrl-p output stay on the display terminal.

```
 polylogue 'repo:sinex since:7d' pick › back off                        → 212 sessions
   1  Nov 12  Back off on 429 from the provider API      sinex  claude-code
 › 2  Nov 11  Store text bodies compressed in groups     sinex  codex
 ─ preview ──────────────────────────────────────────────────────────────────
 Store text bodies compressed in groups
 codex · Nov 11 21:02–23:40 · ~/sinex · 41 messages · 22 tool calls · $3.10
 Enter tag reviewed · Tab mark · ^r read · ^p print · ^e query · ^/ preview · Esc
```

- **Editing.** Left and Right move by character. Home and End move to the ends. Type or paste at the caret, Backspace removes the previous character and Delete the next.
- **Filtering.** The picker opens on the listing already returned. A blank filter follows ordinary page calls. The first nonblank filter gathers compact candidates from one read into a private temporary file. Later edits rank those same candidates by title, first prompt and repository, ignoring case and breaking ties by original position. An incomplete transfer cannot produce a ranking. `Ctrl-e` switches to query mode, where changing the query replaces the listing. On a line with writes or acts, or after earlier steps, the picker receives the fixed population and filters within it. Backtracking uses private temporary storage for older cursors. Closing the picker releases its temporary files.
- **Marks.** Tab marks individual occurrences, including repeated appearances of the same target. Enter needs a loaded page and a visible highlight. A failed page clears marks.
- **A page on its way** shows `loading` where the count goes and no rows, and Enter waits for it; a page with no rows shows its count, `0 rows`. A page that could not be read shows `failed` there and the reason on the line above the footer. The highlight starts on a new page's first row, or on its last row when the page was reached by moving up.
- **The footer shows the available keys**, generated from one key table. Judgment keys appear only over exact annotation revisions. Enter runs the line's next verb with its words, shown in the footer (`Enter tag reviewed`; `Enter read` for `polylogue read`). When nothing follows `pick`, Enter prints the chosen references, one per line, which is what Alt-p inserts. `Ctrl-r` reads the highlighted row in the pager and returns to the picker.
- **The preview** shows the highlighted row as `read --view overview` would, at the pane's width; a reply for a row no longer highlighted is never drawn. Archived text is shown with control characters escaped.
- **Off a terminal or with `--json`**, a line that needs the picker is refused `ambiguous` with the candidates (short ID, time, title) and ready lines (`polylogue SESSION resume`, `polylogue @N read` on a terminal); it never dumps every candidate into a pipe. With `--json` the shared error reply carries kind `ambiguous`, the candidates and the ready lines.

### Keys

The picker and the web use the same letter for the same act wherever both offer it, except rejecting a judged annotation (`Ctrl-x` in the picker, `r` on the web's review card), because the picker's `Ctrl-r` reads. Movement and copying take their letters from the common [`web-shell`](https://github.com/Sinity/polylogue-sinex-common/blob/master/crates/web-shell/README.md)'s key table; the picker's own table adds its reading, printing, mode, preview and judgment keys and drives both dispatch and the footer. Polylogue's web bindings are in [web.md](web.md#keys). The picker uses Ctrl forms for letters that would otherwise type into its prompt.

| Act | Key |
|---|---|
| move | `↑`/`↓`, `Ctrl-j`/`Ctrl-k` |
| mark several | `Tab` |
| run the line's next verb, or print the chosen references | `Enter` |
| read the highlighted row in the pager | `Ctrl-r` |
| print the reference and stay | `Ctrl-p` |
| query mode | `Ctrl-e` |
| toggle the preview | `Ctrl-/` |
| cancel | `Esc` |

Over exact annotation revisions, three more keys are available. Each records a judgment of the highlighted annotation at its shown revision and moves to the next row; moving past a row writes nothing, and each judgment prints its undo line when the picker closes ([judging.md](judging.md)).

| Act, over annotations | Key |
|---|---|
| accept | `Ctrl-a` |
| reject | `Ctrl-x` |
| defer | `Ctrl-d` |

Accept and defer are the web's `a` and `d` with Ctrl; reject is `Ctrl-x` because `Ctrl-r` reads. Every other write is typed on the line: `polylogue review pick judge accept` judges the chosen annotations.

## The editor

`edit` with no text on a terminal opens the selected annotations, or a page as its Markdown working copy, in `$VISUAL` or `$EDITOR`, and checks in what you save when the editor exits (`polylogue page:flaky-ci edit`); the format, the check-in and refused paragraphs reopening with their reasons are [page-working-copy.md](page-working-copy.md#editing-in-your-editor). Off a terminal `edit` needs its text, and the refusal names the `read --to` and `import` lines that work there.

## Row numbers

Row numbers name rows of the last list printed on this terminal in its current login session (the session leader and its start time), so a terminal device given to a later login does not inherit an earlier login's list. The other reference forms are [references.md](references.md#forms)'s.

| Form | Means |
|---|---|
| `@3` | row 3 of the last list printed on this terminal |
| `@3.2` | hit 2 of row 3 of the last search printed on this terminal: the `span:` of that hit ([references.md](references.md#forms)) |
| `@2-5`, `@1,4` | rows 2 to 5; rows 1 and 4 |
| `@all` | every row shown |
| `@next`, `@prev` | alone, follow the next or previous page offered by the last terminal listing |

Use the same archive or corpus in the same terminal. A page keeps the selection and columns and replaces the numbered rows. A pipe prints a standalone continuation. Use `-- @next` to search for the literal word.

- **Terminal only.** Row numbers resolve when standard input and output are a terminal. Elsewhere (pipes, agents' tool shells) `@3` is refused `row_numbers_off_terminal` with "use the references printed above": parallel subagents share one harness session ID, so a list remembered per session would let one act on another's rows. Every reply carries short references, so agents lose nothing.
- **The row file** belongs to one terminal and archive. Only a successfully displayed listing or drawn picker slice replaces it. Machine output and listings sent to files leave it alone. Failed delivery or publication invalidates a replaced list. A row without a native target has no number, while subsequent numbers keep their positions. A range or `@all` containing such a row fails as a whole.
- A write or act that used row numbers prints `rows of '<question>' shown <n> min ago` before its outcome.
- Row numbers are rewritten only in the selection position (and in `judge`'s word), never inside text. They travel as resolved references: row numbers never leave the command line, and the daemon refuses a row number with "row numbers are resolved by the command line".

## Footers and next lines

Every list, read and write ends, on standard error, with what it was and up to three runnable next lines from the verb's next-call table, then a listing's paging lines:

```
20 of 143 sessions · words in prose and tool output · ranked · query:3f9a1c2e
next: polylogue @1 read · polylogue 'rate limit' pick read · polylogue 'rate limit' save
```

- A default that removed rows is named whenever it removed any (`3 subagent sessions merged into their parents`); a plain-word search says it was one.
- After a write: what was written, the recorded author, and the undo command ([annotations.md](annotations.md#the-write-path)).
- After an act: who it reached, by which channel, and that it cannot be undone.
- After an empty reply (exit 1): how many rows each condition kept and the nearest line that returns rows.
- When the rows are kept, the footer names `result:<id>`.

Standard output stays rows only, so pipes receive rows; `--json` carries `query`, `result` and `next` in the reply. One declared next-call table per verb lists the next actions offered after its output; the CLI prints them as `next:`, MCP returns them as `next` calls ([agents.md](agents.md#next-calls)), and the web shows them as actions. No surface offers an action outside the table.

## Refusals

One printer for every failure: what is wrong, a caret under it when there is a position, and one `did you mean:` line that runs as shown, shell-quoted so a pasted ID cannot inject. Each refusal of the grammar is exit 2 and answers within the local budget. Command and verb names are never guessed; near-miss suggestions exist only inside a query, where the catalog knows the candidates.

| Line | Reply |
|---|---|
| `polylogue repo:sinex since:7d read` | `"since:7d" is not a verb; a query is one argument` · `did you mean: polylogue 'repo:sinex since:7d' read` |
| `polylogue 'repo:x' tag later flaky` | `"flaky" is not a verb; tag takes one word` · `did you mean: polylogue 'repo:x' tag later` |
| `polylogue @1 note flaky clock` | `note takes one text argument` · `did you mean: polylogue @1 note 'flaky clock'` |
| `polylogue status code 500` | `status takes no words` · `to search: polylogue 'status code 500'` |
| `polylogue 'repo:x' tagg later` | `"tagg" is not a verb` and the verbs valid on sessions, one line each |
| `polylogue note 'x'` | `note needs rows first` · `polylogue @1 note 'x'` · `polylogue 'QUERY' pick note 'x'` |
| `polylogue @1 tag` | `tag needs a name` · `did you mean: polylogue @1 tag NAME` · the tags in use with counts |
| `polylogue - note -` | `standard input can be read once per line` |
| `polylogue 'sessions \| grup by origin'` | a caret under `grup` · `did you mean: polylogue 'sessions \| group by origin'` (the shared query language's suggestion) |
| a write over 214 query rows without `--all` | `214 sessions match; to tag all: polylogue 'repo:x' tag later --all`, the first rows, and `pick` as the way to choose |
| a one-row verb over several rows, off a terminal | the candidates (short ID, time, title) and `polylogue SESSION resume` lines |
| `@3` off a terminal | `row numbers work on a terminal; use the references printed above` |
| `polylogue page:flaky-ci edit` off a terminal | `edit needs its text off a terminal` · `did you mean: polylogue page:flaky-ci read --to .page/` · then `polylogue import .page/flaky-ci.md` |
| `--blind` on a selection that is not a saved result | `blind judging needs saved rows: polylogue '@1,2' save` |
| a timeout (exit 7) | `narrower:` when a shorter query exists, and `complete: … --deadline none`, both runnable ([operations.md](operations.md#writes-and-deadlines)) |
| a stale cursor or a re-parsed session | what changed and the line to run again |
| an MCP call with a misplaced argument | the corrected call, as a `next` call |

```console
$ polylogue 'sessions | grup by origin'
polylogue: invalid_query at 11: unknown transform "grup"
  sessions | grup by origin
             ^^^^
did you mean: polylogue 'sessions | group by origin'
```

With `--json` the reply has `outcome: "error"` and an `error` object on standard output and nothing on standard error; `candidates` lists what an ambiguous reference matched, each on its own line for a person.

## Output

- **Machine formats:** `--json` selects the typed reply. Finite daemon replies use the reply envelope of [query.md](query.md#replies); local commands use their declared output. Listings accept `--fields a,b`, `--page-size N`, `--cursor C` and `--budget N`; reads take `--budget N` and `--cursor C`. Each operation's JSON schema is generated from its reply type and published by `help capabilities`; MCP tools carry no output schema.
- **Outcome and notes:** the operation that assembles a reply decides its outcome (`ok`, `empty`, `degraded`, `error`) and its notes; every surface carries both unchanged, and no surface infers an outcome from the value. On a terminal the notes go to standard error after the value.
- **Colour and decoration** only when standard output is a terminal, `NO_COLOR` is unset and `TERM` is not `dumb`; standard error is judged on its own. There is no `--plain` option, because detection decides. Only the 16 ANSI colours are used, so the terminal's palette applies.
- **Width:** the terminal's; 100 columns for pipes, so piped columns are stable.
- **Tables.** Listings that fit stay in columns. Both terminal and MCP text tables measure display cells, keeping combining marks and joined emoji together. Wider listings group each row’s fields across lines, using shell continuations to wrap long fields for copying. Redirected output keeps each field intact. Search hits lead with the passage. Tool calls show the tool, command, outcome and exit code before the block reference when available. Pipes and text files use full references in place of terminal row numbers. A pre-registered query identifies the registering revision. JSON retains registration details for all queries.
- **Pages of a listing:** an empty listing says `no rows`. Under the rows, the shared footer goes to standard error: `shown 50 of 120` when the page holds fewer rows than matched, then one `next:` line per paging call as a command to run, such as `next: next page: polylogue … --cursor C`, `previous page`, `first page` (left out when the previous page is the first) and the `why` explanation. MCP prints the same footer with each call in its tool's call shape ([query.md](query.md#replies)).
- **Values:** times local to the logical day's zone, with the year dropped in the current year; durations `3m 43s`; costs `$2.85`, unknown `—`.
- **Pager:** on a terminal, output longer than the screen goes to `$PAGER` (default `less -FRX`). The first page is written as soon as it arrives, later pages are requested only as the pager consumes earlier ones, and quitting the pager stops the reading.
- **Archived text:** C0 and C1 control characters other than tab and newline, and bidirectional overrides, are shown escaped (`\x1b` for a control, `\u{202e}` for a bidirectional override) in every terminal output, the picker preview included. This protects the terminal and alters no stored text.

### Conversation results

Home, the picker and session listings use the conversation title, last
recorded message date and repository or provider. Search adds the matching
passage. On a terminal the original `@N` still selects the same result after a
priority change. A pipe carries the full reference. Use `--json` for exact
timestamps, scores and projected cells, or `--fields` for a custom table.

In the reader the title opens the session. A passage opens its recorded
message with context and focuses the matching block or message. Back returns
to the originating results. Session details holds the exact reference,
start time, directory and score when available. Timing and provenance remain
expandable in the reading. An empty built-in waiting or running queue needs
no broader search. Use `--why` for its condition counts.

## Help

For a step, `polylogue read --help`, `polylogue --help read` and `polylogue help read` agree. A literal argument such as `note -- --help` stays text. For a command, `polylogue status --help` and `polylogue help status` show the same local topic, including examples. For a nested command use `polylogue dev schema infer -h` or `polylogue help "dev schema infer"`.

`polylogue help` prints the cheatsheet: one terminal screen (at most 24 lines at 80 columns), generated from the operation table and each row's examples; local, in the local class, with no daemon. A verb is shown as it is typed, with the words it takes (`note TEXT`, `edit [TEXT]`); its options are in `help VERB`.

The summary groups verbs by reading, annotating and acting. It lists the
shipped queries and commands, row shortcuts, preview flags and help topics.
Long groups continue on indented lines. Run the two commands on the `try` line
in order in the same terminal. The first lists recent sessions and the second
reads the dialogue from the first row.

- **`polylogue help VERB`** shows the signature, options and one to four examples. When the same word also starts a command, as `set` does, the command follows the verb. Try the examples on the [Morrow archive](../README.md#a-tour-on-the-morrow-archive). Define the field before using `set`, `sheet` or `fill`. The edit and withdrawal use the note from `import-lines`. Judgment needs a finding by another author. The examples for acting on a session and starting a watch use `--dry-run`. A preview can explain why a recorded session cannot receive an action.
- **Search examples** in `help rows` (also `help search`) distinguish title and message matches, missing titles, saved names and literal words. The same topic shows how to preview a note, retrieve annotations and export a read. MCP callers can ask `polylogue_read` for `{"operation":"help","arguments":{"topic":"rows"}}`.
- **Topics:** `help query` (the grammar and the query language in one screen), `help fields [UNIT]`, `help units`, `help transforms`, `help capabilities` page the generated declarations; `help views` lists each view of `read` with what it reads and shows; `help COMMAND` gives each row of the command with its sentence, why it is a command, its options and examples; `help kinds`, `help keys` and `help saved` list annotation kinds, picker keys and built-in queries. `help origins`, `help settings`, `help channels` and `help derived` show source locations, setting defaults, harness actions and derived products from their declarations. Over MCP `help(topic)` pages them at about 1,000 tokens a page.
- **`help --all`** is the full reference and the agents' skill file: every verb, command, option, unit and field, with each row's reason. `help capabilities` publishes every operation's argument and reply schemas, the arguments the MCP tool list leaves out included ([interfaces.md](interfaces.md#operation-table)).
- `help` lists the first-word rule in one line: a word that is also a command runs the command, and inner quotes search for it.

The command examples use `/home/op` for the operator’s home. Supply your own
paths and choose fresh output files. The address in `dev import-status` and
`dev input` names the Morrow ChatGPT export. On another archive, use the
BLAKE3 address from your import report. Run `dev verify`, `dev pack-stopped`
and `hold-writes` with the target daemon stopped. Once it starts, use
`accept-writes` from the operator’s terminal to lift a write hold.

## Explain

Use `--explain` on a selection to see how it resolves and what the steps would do without running them. Use `--help` for a command like `status`.

```console
$ polylogue 'rate limit' tag needs-tests --explain
first word: query text, rule 8
selection:  'rate limit'
step 1:     tag --name needs-tests
```

- It names the rule that read the first word ([interfaces.md](interfaces.md#the-first-word)), then the selection and each step with its words and options as the line parser read them.
- The daemon adds what each step would do, with its `access` (`read`, `write` or `act`), which names the smallest MCP tool that can run the step, and summarizes matching, order and active defaults. For generated SQL and the complete plan use `polylogue --json --explain chrono` or MCP `rows` with `explain: true` in the arguments and `format: "json"` on the request. When a write matches multiple rows, select a single reference or explicitly confirm all of them.
- For each session the line names by reference or by an explicit session ID in a query (even a search whose text is still waiting), the daemon adds how far each step has it, with the positions compared: the length of its file now, what is stored, how far the parser looked and how far whole records reach, whether its summary waits, how many of its texts a search cannot find yet, and which session of its family decides its place in a listing by activity. `waits for` names the steps that are behind (`stored`, `parsed`, `summary`, `search_text`, `place`). A file is compared with its length now only when it is on this machine and stored byte for byte: not a database, a compressed file or an import. No other read does this work.
- For the two optional words it says which reading the line got: `polylogue page:flaky-ci edit read --explain` prints `step 1:     edit` and `step 2:     read`, and `polylogue annotation:01JB7Q2M edit 'read.' --explain` prints `step 1:     edit --text read.`.
- A line that does not parse is refused as usual, with its `did you mean:` line.
- The grammar part needs no daemon. For a single plain word it says the word is searched unless a saved query has that name, and the daemon's part adds `read as: saved query NAME, rule 5` when one has; with `--json` the explanation carries the name as `saved_query`.
- `--dry-run` instead resolves the selection and reports counts and per-step effects ([interfaces.md](interfaces.md#steps)).
- Over MCP it is `explain: true` on any call, and the reply carries the parsed query with spans.

## Defaults a person would guess

- The default unit is sessions: a session with its continuations and subagents ([sessions.md](sessions.md#logical-sessions)).
- A word search covers prose and tool input and output; the footer says what was searched; it ranks by relevance, ties going to the more recent message, and says so.
- Lists are newest first and fill one screen (20 sessions, 50 other rows); the pager takes over for more.
- Reads show the transcript with tool calls on one line and thinking folded.
- `here` is the repository with its worktrees, not the directory.
- One-row verbs never guess between rows; writes and acts never touch several query rows without `--all`; every write prints its undo line.
- Times are local, with the year dropped in the current year; unknown is `—`, never 0.
- Colour and the pager follow whether the output is a terminal.
- The same option has the same name on every verb ([interfaces.md](interfaces.md#option-names)).

### Commands inside a brief

A named corpus carries its selector on each command. A daemon started with a
custom archive or configuration prints `--corpus CHOOSE` in the brief. Replace
that placeholder with the original `--archive PATH` or `--corpus NAME`. A shared
reply cannot publish a client’s private archive path. Local terminal actions
use the resolved path, so they also work after changing directory.
