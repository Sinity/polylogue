# Completion

Tab completes a selection, the verbs after it and the commands, with descriptions and real values from the archive, so the grammar of [interfaces.md](interfaces.md) is learned by pressing Tab rather than from a manual. This page owns what completion offers at each position, where its values come from, and how a shell is registered. The picker and its Alt-p key are [terminal.md](terminal.md#the-picker). The positions designed beyond these are in [unbuilt.md](unbuilt.md#completion).

## How completion works

- **The daemon answers values; the CLI knows the grammar.** Each Tab sends one `internal complete` request over the socket with the whole query and the cursor, and waits for it at most 250 ms; the budget for the whole keystroke is 50 ms ([operations.md](operations.md#latency-classes)). The same operation serves MCP `completion/complete`, HTTP and the web query box. MCP supplies the whole query in `argument.value`, with an optional UTF-8 byte offset in `_meta["polylogue/position"]` (the end by default); each completion value is the whole query with the replacement applied, and `_meta["polylogue/completions"]` carries the typed replacement range, kind and help.
- **The line positions** (the first word, verbs, a verb's words, options) come from the line parser's tables ([interfaces.md](interfaces.md#verb-words)). **Positions inside a query** come from the shared `query-language` completer: it takes the whole query text and a cursor offset and returns candidates with their replace range; Polylogue supplies the archive's values.
- **Never** does completion run a search or write, and the CLI never opens the archive.
- **Descriptions** (zsh, fish): `repo:sinex  4,927 sessions`; `7f3a2c10  Back off on 429 · 2h · sinex`; `group by  one row per value of a field`. Bash shows values only.
- **Order:** grammar candidates in declaration order, values by count descending, sessions by last activity. There are no fixed caps: every matching session and value is offered, and the shell shows what fits.

## Positions

| Typing after `polylogue ` | Candidates, with descriptions |
|---|---|
| the first word | commands, units, saved query names (yours, then the built-in ones), sessions by ID prefix or title, saved results |
| `'repo:` | the field's values from the archive: origin, repository, project, working directory, model, harness, tool, MCP server, tag, branch; the closed sets; after `query:`, saved names with their one line; after `result:`, saved result IDs |
| `'repo:sinex ` | the unit's fields, `session.` fields and the other forms a condition can take |
| after a comparison field | operators and time words |
| `'repo:sinex \| ` | transforms; after `group by` and `sort by`, the unit's fields and aggregate columns |
| inside `with` and `exists (…)` | child units and their fields |
| `'repo:sinex since:7d' ` | the verbs, each with its sentence |
| `… judge ` | `accept`, `reject` |
| `… answer ` | `allow`, `deny` |
| `@` | rows of the last list on this terminal, with their titles |
| `set ` | keys with current values, then the key's allowed values |
| a command's `--` | that command's options |

- **Free text gets nothing:** after `note`, `tag`, `send` and the other verbs that take text or a name, and for a verb's own options, no candidates are offered.
- **Title matching:** a word that is not a prefix of any ID is matched against session titles, its characters in order, and those sessions' IDs are offered with the title as description. With an origin such as `codex:`, only titles from that origin match the text after the colon.
- **Quoting:** completing the first word of a query inserts the opening quote, so zsh never sees `(`, `|` or `*` unquoted; candidates inside quotes are inserted without closing the quote; the completer rebuilds the query text and cursor offset from the shell's words and the open quote.
- **Daemon down or late:** when no daemon answers within that wait, Tab offers the grammar alone from the CLI's own tables (commands, verbs, options, units, fields, operators, transforms, closed values, reference prefixes, setting keys and their declared choices), with nothing on the terminal about the daemon. No value from the archive is offered then, and none is remembered from an earlier answer.

## Where values come from

The daemon answers each request from its own readers over the index, in the interactive latency class, and keeps nothing for completion between requests:

- **Field values with counts:** origin, repository, project, working directory (each directory also counts for its parents), branch and harness count sessions; model and tool count the messages that name the model and the calls that use the tool, from the per-session counts the writer keeps with the rows; tags count current tag annotations, as `name` and `name:value`.
- **Sessions:** by full ID or native ID prefix through the ID index, each with its shortest unique prefix, title, origin, repository and last activity; a prefix that starts no ID matches titles, its characters in order.
- **Saved queries:** the current authored names, then the built-in ones no authored name replaces, each with its text, its parameters and the fields a query over its rows can name; two current definitions of one name are marked ambiguous.
- **Saved results:** by name or ID, with unit and row count, and their row and match fields.
- **Settings:** the declared keys and the keys set in the archive, with each key's current value, then the key's allowed values.
- **First words:** a single plain word that names a saved query is that saved query; the daemon decides when it reads the line's selection, so the candidates under **saved queries** are the words it will read that way ([interfaces.md](interfaces.md#the-first-word)).

The budget is the 50 ms per keystroke of the completion class, process start and the socket round trip included. To record callback latencies on synthetic data, with the daemon up and down:

```sh
cargo xtask test -p polylogue -E 'test(completion_latency_reports_real_shell_callbacks_with_daemon_up_and_down)' --success-output immediate
```

## Registration

`polylogue install zsh`, `polylogue install bash` and `polylogue install fish` write Polylogue's completion script into the shell's completion directory; in zsh and fish they also bind Alt-p, which opens the picker in any shell line and inserts the chosen references at the cursor ([terminal.md](terminal.md#the-picker)). Where the script goes and the other install targets are [installing.md](installing.md#installing).

- The script calls the program by the name it was invoked as, so `plg`, `plog` and wrappers bound to another archive complete against their own archive; it registers every installed name, and passes words, cursor index and open-quote state.
- `--program NAME` writes the script for a wrapper on `PATH` that runs Polylogue under another name: `polylogue install zsh --program plg`.
- `--dry-run` prints the script instead of writing it, which is what packagers use: the output of `polylogue install zsh --dry-run` is the zsh script the package installs.
- `--remove` restores the bytes the install replaced.
