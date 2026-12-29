# References

A reference names one thing in the archive, or one thing outside it, in a form every surface accepts: the CLI, MCP, HTTP, hooks, markup in transcripts, the web reader and the import of user state. One grammar and one parser serve all of them. A reference is one form of a line's selection ([query.md](query.md#selections)); how references appear inside query text is [query.md](query.md#references-inside-queries); row numbers (`@3`, `@3.2`, `@2-5`, `@1,4`, `@all`) are the command line's own and are [terminal.md](terminal.md#row-numbers). The command line resolves `@N.M` to the `span:` of hit M of row N as printed, so a search hit can be placed or cited exactly.

Designs not built are in [unbuilt.md](unbuilt.md#references).

## Forms

| Form | Names |
|---|---|
| `session:<origin>:<native id>` | a physical session |
| `<origin>:<native id prefix>` | the short form of a session reference: `codex:019d0f2a` |
| `message:<session>:<message id>` | a message |
| `message:<id>..<id>` | a range of messages in one session, both ends included, in reading order |
| `block:<message>#<n>` | the n-th stored block of a message |
| `tool:<session>#<call id>` | a tool call, by the harness's call ID |
| `span:<container>#<unit>=<a>-<b>` | a span of text. The container is a message, a document, a block, a tool call (`tool:<session>#<call id>`, a span of its output), `annotation:<root>@<rev>` or `alternate:<root>@<rev>#<n>`; the unit is `b` (UTF-8 bytes), `c` (code points) or `u16` (UTF-16 code units, as browser selections report them) |
| `document:<id>` | an imported document, such as a captured harness memory file |
| `event:<id>` | a Polylogue event |
| `attachment:<message>#<n>`, `attachment:<message>#<n>.<k>` | the attachment of a message's n-th stored block, or the k-th of a tool result's attachments (the first is `#<n>`); `polylogue attachment:<message>#<n> read --to FILE` writes its bytes |
| `annotation:<root>` | the current revision of an annotation ([annotations.md](annotations.md)) |
| `annotation:<root>@<rev>` | one exact revision of an annotation |
| `alternate:<root>[@<rev>][#<n>]` | an alternate, one revision of it, or one of its parts ([annotations.md](annotations.md#alternates)) |
| `role:<name>`, `role:<root>[@<rev>]` | a role by name (resolved to its root), or by root, optionally at an exact revision ([session-control.md](session-control.md#roles)) |
| `query:<hash>`, `query:<name>[(p=v,…)]`, `query:<name>@<n>` | a question, a saved query by name with parameters, or one revision of a saved query ([saved-queries.md](saved-queries.md#query-objects)) |
| `result:<id>`, `result:<id>#<row>`, `result:<id>.matches` | a saved result, one of its rows in stored order (counted from zero), or its match rows |
| `result:<name>` | the newest saved result saved under that name ([saved-queries.md](saved-queries.md#save)) |
| `run:<id>` | one run of a query, by the lowercase UUID the daemon gave it ([saved-queries.md](saved-queries.md#runs)) |
| `page:<name>`, `page:<root>[@<rev>]` | a page by name (resolved to its root), by root, or one revision of its page record ([pages.md](pages.md#the-model)). A name the page carried before a rename still resolves to it ([pages.md](pages.md#names-and-renames)) |
| `study:<name>`, `study:<root>[@<rev>]` | a study by name, by root, or one revision of its question ([studies.md](studies.md)) |
| `@<alias>` | the session a member alias resolves to when the line runs ([pages.md](pages.md#members)); `@` and a name starting with a letter, `all` excepted |
| `delivery:<id>` | one delivery of a brief, message or notice to a session ([agent-context.md](agent-context.md#deliveries)) |
| `file:<path>@<commit>` | a file at a commit, read through git |
| `file:<path>@<commit>#L<a>-L<b>`, `file:<path>@<commit>#L<a>` | lines a to b, or line a, of a file at a commit, both ends included (`file:src/parse.rs@4e1d2c9#L40-L58`) |
| `file:<path>#L<n>` | line n of a recorded Git object read. `read --view trace` gives the revision and matching edits where available. A match alone cannot establish the last writer ([reading.md](reading.md#views)) |
| `repo:<name>`, `cwd:<path>` | a repository, a working directory; used as scopes |
| `url:<absolute URL>` | an outside page, stored as text; reading the reference never fetches it |
| `sinex:<kind>/<id>` | a Sinex object in the shared global form, for example `sinex:ev/<event id>`. Sinex owns its kinds and identities ([Sinex query](https://github.com/Sinity/sinex/blob/master/docs/query.md)); Polylogue resolves it through Sinex's API when Sinex is reachable and shows it `unavailable` otherwise |

### Escapes

The shared `references::local` codec reads and writes these stored forms.
Polylogue declares each kind's form and checks its domain, including typed
provider IDs and run IDs, which kinds can hold a span, and which revisions
and parts can be read. The crate's `Object` reads and writes the global form
of a Sinex reference, and refuses one with an `@` or `#`, which would name a
revision or a place. A Polylogue `url:` retains the
supplied link verbatim, and the tail of a Git `file:` reference keeps the
commit and any line suffix spelling.

A saved row address such as `result:alpha|beta-1#0` keeps the pipe as part
of the ID. A kept result's bare `.matches` suffix in a line selection asks
for its match population. Inside a query, quote an opaque result ID when
its characters would be read as syntax, as in `result:"worker#1.matches".matches`.
The same ID in a stored address is `result:worker%231.matches`. A query invocation
binds typed query arguments such as quoted text, lists and numbers. A stored
`query:` address keeps its key and ordered parameter text under the escaping
rules below.

IDs are opaque and may hold any character, so a part of a reference that is followed by a separator escapes that separator; then every form splits at its first literal separator and `parse(print(r)) == r` for every ID. An escape is `%` and two uppercase hexadecimal digits of the character's UTF-8 byte, the convention of the shared references crate. A `%` followed by two hexadecimal digits is written `%25`; any other `%`, and every character not listed below, `:` and `~` included, is written as it is, so an ID with none of these characters prints unchanged. Reading decodes every `%XX` in an escaped part, in either case; the other parts are read as written.

```
reference   = kind ":" body
session id  = origin ":" native            ; origin has no ':', so both split at the first ':'
message:    = msg-id [ ".." msg-id ]       ; msg-id escapes a '.' followed by '.' or ending the ID
tool:       = session-id{#} "#" call-id    ; call-id as written
annotation: = root{@#} [ "@" rev{#} ]      ; also page:, study:, role:
alternate:  = root{@#} [ "@" rev{#} ] [ "#" n ]
query:      = key{(} [ "(" name{=,} "=" value{,} *( "," name{=,} "=" value{,} ) ")" ]
result:     = id{#} [ "#" n ]
file:       = path{@#} "@" commit          ; commit as written
block:      = message-id "#" n             ; split at the last '#': the tail is digits
attachment: = message-id "#" n [ "." k ]
span:       = reference "#" unit "=" a "-" b
```

`x{cs}` is the part `x` with the characters `cs` escaped. `session:`, `document:`, `event:`, `run:`, `request:`, `delivery:`, `repo:`, `cwd:` and `url:` hold one part, written as it is. So `tool:ai-studio:a%23b#c#d` names call `c#d` of session `ai-studio:a#b`, and `message:x:a%2E.b..x:c` is the range from `x:a..b` to `x:c`. Saved names, UUIDs and hashes contain no separator; a caller's request ID, and so an annotation root, may. SQL never takes a reference apart: it reads the parts from columns, or through the store's SQL functions that call this parser and printer.

Sinex local forms (`ev:`, `record:`, `key:`, `at:`, `window:`) are refused in Polylogue with the corresponding global form as the correction. A Sinex reference here names a whole object; Sinex resolves revisions and places inside it.

Surfaces also accept shorter forms that resolve to one of the above before anything is stored or sent: the reserved words below, a bare native ID or a unique prefix of at least eight hexadecimal characters and dashes, and a pasted provider URL. Replies print the shortest unique prefix on a terminal and over MCP, and full references in `--json` and bundles; writes always store full references. The daemon computes a session's short reference once for every client: its origin and the shortest start of its native ID that no other session's ID starts with, never fewer than eight characters of it (the whole ID when it is shorter), so `claude-code:7f3a2c10-0002` where two sessions share `7f3a2c10-000`. A listing carries each row's as `short_references`, in row order beside `references` (a row that is not a session has its full reference there), and a session reading's header carries it as the figure `short_reference`. Typed back as a selection it names the session again; when a later session makes it ambiguous, the refusal lists the candidates. The daemon resolves a short session reference when it reads a line's selection or its references, so `codex:019d0f2a` names the same session on the command line, over MCP and in a web route: a reference whose ID no stored session has is the one session whose ID starts with it, several such sessions are refused as `ambiguous` with up to five of them as candidates, and none leaves the reference as written.

Where text cites, a source may be given as a message and a quotation instead of a span (`[^1]: "returns the same day" <message:codex:019d0f2a:m42>`); the write finds the quotation and stores the exact span ([page-text.md](page-text.md#cite-by-quote)).

The shared language's `answer:<id>` form is refused with `did you mean: polylogue run:<id> read`; typed `annotation:<id>` and `alternate:<id>` spellings are refused with the corresponding `annotation:<id>` and `alternate:<id>` lines. The correction keeps an exact revision, part and span when present. Row numbers that reach the daemon are refused with "row numbers are resolved by the command line".

Prompt hooks, reads and queries recognize the same provider conversation URLs. Use `https://` and a declared host without credentials or a port. Use the provider's conversation path and optional account or project prefix. Gemini and AI Studio account numbers contain only ASCII digits. Supported `www` aliases and an optional trailing slash name the same session. Native ID segments retain their literal spelling, including percent escapes; neither a query string nor a browser fragment changes the selected physical session. Extra or embedded path segments and lookalike hosts do not name a declared conversation page.

### Reserved words

| Word | Names |
|---|---|
| `latest` | the most recently active main session that meets the line's other session conditions, never the caller |
| `self` | the calling session |
| `here` | the caller's repository: its checkout, the worktrees sharing its Git directory, and every session that recorded a directory of a repository recorded there or worked in one; also as a value, `repo:here`, `project:here` and `cwd:here` |

`latest` and `self` resolve when the line runs, so a saved query using them follows new sessions. A caller with no session of its own (a person's shell) has no `self`, and a line using it is refused `not_found` with that reason.

For a local socket caller, `here` includes a shell's logical checkout path when `PWD` resolves to the kernel's working directory. The physical worktree paths still match, and sessions retain the directories they recorded.

## Text coordinates

Span offsets count in the original stored text, before view filtering or alternates. A message's or document's text is its text bodies (recorded text, thinking and textual tool results) in stored order, joined by two line feeds; a block names only its own body, a tool call names its output text, and an exact annotation revision or alternate part names its own text (an annotation's string value or `text` member; `instruction` for fields, `instructions` for roles; `reason` for judgments). Bounds are half-open, `[a,b)`. A byte or UTF-16 bound that splits a character is refused, as is an out-of-range bound. Empty text is text; a missing or unavailable source is not, and never hashes as the empty string. Text hashes are BLAKE3 of the UTF-8 text, separate from a message's source hash. For a tool output span, the mark and trace follow the current pairing to the original block in the message that holds the recorded result.

## Rules

- A Claude record UUID from a split response resolves through its recorded source association to the resolved message. Stored annotation targets hold the reference as written across re-parse.
- **Natural keys only.** No reference contains a row number, so a reference means the same thing in every archive that holds the same data and survives re-parse and rebuild.
- **A Claude Code session page** (`https://claude.ai/code/session_…`, the link its commit messages carry) resolves to the session whose transcript says the page is its own. When none does, or several do, the answer says so. The page is not another ID of the session, which can change its page.
- **One parser resolves pasted provider URLs** through each origin's declaration: `chatgpt.com/c/<id>` becomes `session:chatgpt:<id>`.
- **Ambiguity is an error.** A name that two current roots carry (`role:<name>`, `query:<name>`, `page:<name>`, an alias other than a member alias, where a global member wins over a page member, [pages.md](pages.md#members)) or a prefix that two IDs share is refused as `ambiguous`, listing the candidates. Time never picks one, because a guess would silently change what an older reference meant.
- **Stored references name an exact revision where meaning requires it.** Links to annotations in the roles `revises`, `replies_to`, `challenges`, `supports`, `qualifies` and `corrects`, and every judgment, store the exact canonical `annotation:<root>@<rev>` address, displayed as `annotation:<root>@<rev>`. A `derived_from` link names its exact source: an annotation revision, a question or a saved result. A `withdraws` link names a revision, or a root to withdraw the whole family ([annotations.md](annotations.md#current-revisions)). A judgment of one revision therefore never moves to the next.
- **A reference may name something not stored yet.** It is held as written and attaches, with no rewrite, when the thing arrives; until then it is shown as waiting ([annotations.md](annotations.md#reading)).
- **A reference names a physical thing exactly**, even where listings group physical sessions into logical ones ([sessions.md](sessions.md#logical-sessions)).

### Paste evidence

Run `polylogue 'message:claude-code:UUID' read --view trace` on a Claude Code user prompt. A paste step points to the byte range of its stored history row or to a prompt submission event. A history row must match the prompt verbatim, either as displayed or after replacing a numbered placeholder with the recorded text. With a session ID the match must be unique in that session. Without one it must be unique among indexed Claude Code prompts whose session working directory equals the recorded project. A tie stays unjoined. A hook needs one submission with the same session and prompt ID. To infer a body from the submission alone, the transcript must contain a single placeholder and the surrounding text must agree.

| Boundary | What the transcript span addresses |
| --- | --- |
| `exact` | the one literal occurrence of the recorded paste body |
| `projected` | a numbered placeholder or the text that replaced it |
| `whole_message_fallback` | the prompt as a whole when the paste has no unique position |
| `hash_only` | no span. The history supplies a cache key but no usable body |

A cache key can resolve to one stored `paste-cache/KEY.txt` range beside the history file on the same machine. The provider key and the BLAKE3 hash of the recovered body are separate facts. The trace never opens today's cache. When text is available, the body hash connects it to verbatim matches in other visible indexed prose. The first dated match is the earliest observed there. It cannot establish who copied from whom. See [trace](reading.md#trace) for search coverage and file-line evidence.
