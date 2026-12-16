# Web web UI

The web UI is the web interface the daemon serves: reading, searching, measuring and annotating the archive, arranging work on [pages](pages.md), and reading and answering live agent sessions as they run. It is one more client of the [operation table](interfaces.md#operation-table) and adds no behaviour of its own: every view is a line or a command. This page owns its principles, frame, workspaces, key bindings, inspector, live behaviour, state matrix, access and routes. [Web designs](#visual-design) owns the visual baselines; [Web reader](web-views.md#session-reading) and [Web views](web-views.md) describe every view. Shared web mechanics (visual tokens, the shared key table, palette and copy mechanics, the frame, server-sent-event fragments, windowed lists) belong to the common [`web-shell`](https://github.com/Sinity/polylogue-sinex-common/blob/master/crates/web-shell/README.md) crate. The browser extension's own interface is [extension.md](extension.md); rendering rules for messages and read views are [reading.md](reading.md); live sessions and the acts on them are [session-control.md](session-control.md); status figures are [operations.md](operations.md#status).

## Principles

- **A full designed interface, built from the designs.** Every view is specified to the fidelity its board draws; the [visual baselines](#visual-baselines) are built faithfully, and views without a board are drawn before they are built.
- **A shell over the same operations.** Every view is a line or a command, and every action is a verb or command reachable from the CLI and MCP; there is no web-only endpoint. Every view shows the CLI line and the MCP call that reproduce it ([footer line](#frame)).
- **Where the operator works with agents.** Live sessions are read as they happen (`read --follow`), answered (`answer`), sent to (`send`), interrupted (`interrupt`) and resumed (`resume`, `resume --in`) from the web ([Running and Waiting](web-views.md#running-and-waiting-running-waiting), [live-session control](web-views.md#live-session-control-panel)).
- **Pages are where work is arranged, and optional.** The model is [pages.md](pages.md); the page view, citing while reading and editing in the browser are [web-views.md](web-views.md#pages-on-the-web). Every other view works the same with no page in the archive.
- **Live, never polling.** Views update from the daemon's committed changes ([live behaviour](#live-behaviour)).
- **Every visible fact shows its source.** A chip, figure or line opens where it came from ([inspector](#inspector-and-source)).
- **State that must last lives in the archive.** The browser holds only view state in progress ([what the browser holds](#what-the-browser-holds)).
- **Verified by running it.** Checks drive a real browser against the real daemon.
- **Stored text is shown as it is.** No view masks, flags or reveals spans, and there is no delete action, because Polylogue has no deletion ([architecture.md](architecture.md#deletion)).
- **No dependency on one desktop.** Desktop integration (opening an editor, a file manager, a terminal, the clipboard) goes through the desktop's own services; a desktop or window manager named on this page is an example of a deployment.

## Technology

Each view is HTML rendered by the daemon with `maud` from the same typed reply the CLI renders as text, so a reloaded row and a live row come from one function. One TypeScript shell from `web-shell` handles keys, the palette, copying, server-sent-event fragments, windowed lists for long readers, and pointer handling for the timeline. There is no single-page application, no WebAssembly and no third-party runtime script, and every route carries a strict content security policy (`script-src 'self'`, `style-src 'self'`). Web comes first and there is no native application: an installed app window gets the desktop's notification, shortcut and window services, and the typed replies keep a native or terminal front end a thin later addition.

## Frame

```
┌ header ──────────────────────────────────────────────────────────────────────────────────┐
│ Polylogue  Home  Running(2·1 waiting)  Search  Notes  Pages  Review  Saved  Cost  Status [query…] │
├─ left rail (optional) ─┬─ main ───────────────────────────────┬─ inspector ───────────────┤
│ outline / facets /     │ view content                          │ facts · lineage ·         │
│ filters                │                                       │ notes · source …          │
├────────────────────────┴───────────────────────────────────────┴───────────────────────────┤
│ ● daemon 4h 12m · claude-code 0.4 s · codex 1.1 s · extension connected · index 1,210 pending · : palette  e query  ? keys │
└──────────────────────────────────────────────────────────────────────────────────────────────┘
```

- **Header:** wordmark; navigation Home · Running · Search · Notes · Pages · Review · Saved · Cost · Status (Review opens [Review and compare](web-views.md#review-and-compare-review-compare)); the persistent query field with completion on every view. The Running item carries `running · waiting` counts, so "waiting on you" is visible from every page. While the tab has an [active page](web-views.md#citing-while-reading), the header ends with `Collecting to page:flaky-ci › Evidence ✕`: the page and section that `+` places into, and the control that stops collecting.
- **Status strip:** daemon state and uptime; **live lag per source** (time from the newest byte a live source wrote to its commit in the archive, per origin; `—` when the source is idle; a figure state when not measured); the extension's connection (from the host's last contact); index work pending; in primary mode, the Sinex position lag. Each item links to its Status section. The strip is the daemon state indicator: `live`, `catching up · N inputs waiting`, `disconnected · retrying`, `stopped (start: <service command>)`.
- **Main column** up to 1,200 px; transcript text 75–90 characters per line.
- **Inspector** (right rail, 280–320 px): the view's own facts by default, switching to the focused target with a "back to session" link.
- **Left rail** only where it earns its width: session outline, search facets, a page's contents, timeline filters.
- **Narrow widths** (under 900 px): rails become disclosures above the main column; tables scroll inside their box; there is no horizontal page scroll. Every view stays usable at 390 px.
- **Footer line** on every view: the CLI line and the MCP call that reproduce what is shown, each with a copy button; a view with several tables has one pair per table. Both are computed from the request arguments that produced the view, so the CLI line, the MCP call and the HTTP request carry the same selection, steps and argument names:

  ```
  polylogue 'repo:sinex since:7d' read --view dialogue
  polylogue_read {"arguments": {"selection": "repo:sinex since:7d", "steps": [{"verb": "read", "view": "dialogue"}]}}
  ```

- **Query handle:** every query-backed view shows its `query:<hash>` (and `result:<id>` when the rows are kept) beside the footer line ([saved-queries.md](saved-queries.md)).

### Visual use

The tokens, marks of meaning, value states and chips are `web-shell`'s. Polylogue's use of them:
- **Grounds:** the operator's own messages and nested blocks sit on `--surface-sunk`.
- **Accent:** Polylogue blue `--accent-polylogue` for links, focus ring and primary buttons; it never carries a state.
- **Palette from the desktop theme:** on by default when a palette file exists (pywal; the `theme.palette` setting names another file). Grounds and ink derive from it while semantic colours and contrast checks stay; a palette that fails the contrast checks falls back to the designed one, and the theme setting says why.
- **Values:** the value-state table of [reading.md](reading.md); missing values in charts use the missing-value hatch, never a zero-height bar.
- **Notes:** `◆` plus the kind word, `--note` ink on `--note-bg`.
- **Check states:** `holds`, `fails`, `unknown`, `unchecked` badges; `unchecked` outlined.
- **Live states:** the six states of [live-sessions.md](live-sessions.md#live-state), always as the word: `waiting` on `--pending-bg`, `working` on `--observed-bg`, `idle` and `unknown` on `--surface-sunk`, `stale` in `--failure-ink`, `ended` plain.
- **Authorship:** typed text plain; a pasted span shaded with one line saying where it came from; unknown authorship hatched. Annotations show their author (`operator`, `agent:<session>` as a link, `agent:<origin>`, `script:<unit>`, `unattributed` shown as "author unknown") and `via` ([annotations.md](annotations.md#authorship)).
- **Density:** comfortable (default), compact, dense; a setting.
- **Motion:** none except the live tick and progress; off under `prefers-reduced-motion`.
- **Chips:** text first, ordered origin or harness · live state · repository, working directory, branch · lineage state · counts · cost · notes and tags; at most one row in a header.

### Workspaces

A workspace is several targets open at once: sessions, pages, saved results and searches side by side. A saved workspace is a page from the `workspace` template ([pages.md](pages.md#templates-and-built-in-pages)): its slots are the open targets in order, each slot's `w` the width of its column, and the page's parameters record the mode and the focused target, so saving a workspace is saving a page and reopening it is reading that page (`/page/NAME`). An unsaved workspace lives in the URL (`/w/columns?ids=codex:019d0f2a,claude-code:7f3a2c10&focus=claude-code:7f3a2c10`); **Save workspace** writes the page (`polylogue 'codex:019d0f2a OR claude-code:7f3a2c10' save page:morrow/desk --template workspace`).
- **Tabs** (`/w/tabs`): open targets as tabs; `Ctrl`-click opens in the background; each tab shows its live state and a short title.
- **Columns** (`/w/columns`): two to five columns, each a compact reader with its own scroll and live chip, and one inspector following the active column. Columns are filled by column builders: parent chain, siblings and forks, subagents, recent sessions in the same repository, the marked search results, sessions sharing a file. Opening more columns folds the oldest into tabs.
- **Compare** (`/w/compare`): the open columns read with the `compare` view ([Compare](web-views.md#review-and-compare-review-compare)).
- **Timeline** (`/w/timeline`): the columns' messages, tool calls, notes and lineage events merged by time or grouped by session; clock gaps and provider-relative times flagged; tool bursts collapsed (`… tool burst · 42 runs · 22m · expand`).

## Keys

Navigation, selection, the palette, help and the copy menu keys come from the shared key table in `web-shell`. The picker and the web use the same letter for the same act wherever both offer it, except marking and rejecting ([terminal.md](terminal.md#keys)): the picker's `Ctrl-r` read, `Ctrl-y` copy and `Ctrl-e` query are the web's `r`, `y` and `e` ([terminal.md](terminal.md#keys)). The picker needs the Ctrl forms because its prompt takes letters; the web binds the bare letters. Single-character keys can be switched off (a setting), are ignored in inputs and while text is selected, and move real DOM focus, which live updates never steal.

| Key | Action | Line it runs | Scope |
|---|---|---|---|
| `g h` `g r` `g s` `g n` `g p` `g v` `g k` `g c` `g t` | go to Home, Running, Search, Notes, Pages, Review, Saved, Cost, Status | — | everywhere |
| `+` | place the focused target or the marked rows on the active page's current section (a message as an excerpt, a text selection as a span excerpt, a tool call as its card, a result row as the row); with no active page, or with `Shift-+`, a picker of page (or a new one from a template), section, form and **cite in a paragraph…** ([web-views.md](web-views.md#citing-while-reading)) | `REF save page:NAME --section S` (`--as FORM`, `--fixed`, `--live`) | everywhere |
| `P` | pin the focused target | `REF save page:pinned` | reader, lists |
| `e` | focus the query field | — | everywhere |
| `r`, `Enter` | read the focused row | `REF read` | lists |
| `x` | mark the focused row; the selection bar acts on the marked rows | — | lists, reader |
| `y` | the copy menu; `y c` copies the view's CLI line, `y m` its MCP call | — | everywhere |
| `o` | open in the editor at the session's working directory, or a tool line's file at its line | — | reader |
| `a` / `A` | write a note / a decision on the focused target; on a page, in the focused section | `REF note TEXT`, `… --as decision`; `page:NAME note TEXT --section S` | reader, search, notes, page |
| `t` | tag the focused target | `REF tag NAME` | reader, lists |
| `s` | star or unstar the focused session or message | `REF tag star`, or the star's `withdraw` | reader, lists |
| `n` / `N` | next / previous match of the search in the session | — | reader |
| `m` `w` `p` | inspector tab Outline / Raw / Source | — | reader |
| `v` then a letter | read view: `t` transcript (linear on a page), `d` dialogue, `o` overview, `c` context, `e` tree, `g` changes, `l` live, `w` raw, `x` trace, `n` contents; `f` opens the flow panel | `REF read --view VIEW` | reader, page |
| `v b` `v a` `v h` | page layout board / table, and the page's history | `page:NAME read`, `--at POSITION` | page |
| `i` | edit the focused slot in place: its Markdown source with a live preview, saved with `Ctrl-Enter` ([web-views.md](web-views.md#editing)) | `REF edit TEXT` | page |
| `m` | move the focused slot: arrows, then `Enter` ([web-views.md](web-views.md#moving-and-layouts)) | `SLOT save page:NAME --after SLOT` | page |
| `Alt-↑` `Alt-↓` | move the focused slot before its previous or after its next sibling; on the board, the arrow keys move the focused card | `SLOT save page:NAME --after SLOT` | page |
| `z` then a letter | show or hide: `t` tools in full, `k` thinking in full, `h` harness messages, `i` inherited, `b` branches, `s` spawns, `a` annotations, `u` turns, `c` the context meter | `REF read --show WORD` | reader |
| `c` | compare (planned, not built): with one target opens the chooser, with two or more opens Compare | `'QUERY' read --view compare` | lists, reader |
| `l` | read live on or off | `REF read --follow` | reader |
| `i` | focus the live-session composer | `REF send TEXT` | reader, Running |
| `1` `2` `3` | outcome `solved` / `partial` / `abandoned` | `REF note solved --as outcome` | reader, review |

Inside a review card, `a`, `r` and `d` mean accept, reject and defer (`REF judge accept`), and the card shows them on its buttons. On a page, `i` edits the focused slot and `m` moves it, since a page has no live-session composer and no Outline tab; the page's other keys are [web-views.md](web-views.md#keys). No other key changes meaning by view. The show/hide letters name the closed word table of [reading.md](reading.md#show-and-hide); `z` with Shift hides the word instead of showing it.

**Palette** (`:` or `Ctrl-K`): every action available for the current selection, generated from the operation table's verbs and commands plus the view's navigation. Each entry shows its key, its CLI line and, when disabled, the reason from the operation's availability answer. It never holds an action the operation table lacks.

**Copy menu** (`y`), per target:

| Target | Default | Other forms |
|---|---|---|
| view | CLI line | MCP call; URL; HTTP request (`/api/v1/rows`) |
| session | its reference | title and reference; Markdown of the current view; the `resume` line; provider URL when the origin records one |
| message | Markdown with header (`## 10:56 you`) | plain text; typed-only (when paste spans are known); reference; permalink; **as context** |
| tool call | the command or target | input JSON; output as stored; reference |
| annotation | body | `annotation:<root>@<rev>`; the `edit` line |
| page | `page:NAME` | the contents view as Markdown; the page's brief (**as prompt**); the page as Markdown; the working-copy line |
| result row | its reference | the row as TSV |
| selection | Markdown | **as context**: the selection's `brief` in Markdown |

Copied text in the reader also carries its span reference, so pasting it into a page paragraph offers to cite it ([web-views.md](web-views.md#copy-and-paste)).

When the browser cannot carry the bytes (exact bytes, non-text types), the menu offers **Put on the desktop clipboard**, which the daemon writes through the desktop's clipboard service.

## Inspector and source

The inspector shows, for the view or the focused target:
- **Facts:** ID, models, tools with counts and errors, tokens, cost with its money kind.
- **Lineage:** the compact tree of linked sessions (the `tree` view).
- **Notes:** every annotation on the target, newest first, each with author, `via`, judgments and check state; **Write a note**.
- **Views:** links to the read views, the report and share.
- **Backlinks:** the pages that place this target, the notes and pages that link to it, citations of it or inside it, and inclusions of it, exact rows first and rows inside it rolled up (`links where target:REF`; [page-text.md](page-text.md#backlinks)).
- **Tabs Outline · Raw · Source:**
  - *Outline:* the session outline (the `turns` of the session).
  - *Raw:* the stored input records behind the focused messages, as inert text, with each record's outcome (used, skipped with reason, unreadable); the line is `REF read --view raw`.
  - *Source:* the origin and route (`live`, `capture`, `recorded`, `export`, `copy`, `page_text`); the source location (the provider-side path, never the archive directory); the input, revision and chain; the record's byte range in its chain and, for a live input, the committed length against the file's length; the blob hash; the parser and its parse version; the observations (machine, when found); which of the row's stored versions is its main route and which input each other field group came from; for derived values, the derivation, its rule version and the rows it read; for annotations, author, `via`, revision and relations; in primary mode, the Sinex material and position. Each line links where a target exists.
- **Every chip and figure opens its source:** a cost chip opens the usage records and price entry it came from; a live-state chip opens the live events behind it; a count opens the query that produced it.

## Live behaviour

- **Transport:** one server-sent-event stream per visible tab: the view's own line with `follow`, in the shared framing ([routes](#routes)). A reader or Running streams what its sessions do, as `read --follow` does; a page streams changes to its slots and the annotations it shows; a listing streams each row that starts matching, as `read --follow` does on rows that are not sessions. The event ID is the change position; events are sent after commit and carry rendered fragments (`append`, `replace`) or changed references (`ref`), never whole sessions. A reconnect resumes from `Last-Event-ID`; an unknown position or a new index sends `reload`. A selection the daemon cannot follow is refused by name.
- **Clock-driven changes:** a live state carries `until`, and the view recomputes at `until` without an event.
- **Never moves the reader:** lists hold reordering while a row has focus and show "N updates · apply"; the reader appends only while reading live and at the end, and otherwise shows "N new messages ↓"; a page shows "N changes · show" for a change above the viewport; an update never removes text selection or focus.
- **Hidden tabs** close the stream and refresh on return.
- **Superseded requests:** a newer selection aborts the older request, and a stale reply never overwrites a newer selection.

## Writes, actions and errors

- **Writes are POSTs of lines**: the `rows` arguments (selection and steps) with a client `request_id` reused on retry, so a retried write never writes twice. The view shows the committed annotations the daemon returns and the undo line from the reply; a failed write keeps the editor text. Every write from the web carries `via: web` and the author the daemon computes from the process at the other end of the connection: the operator for a browser, the agent for a process with a harness identity, `unattributed` when the process cannot be found. The web sends no author, and a calling session in the request does not become one ([annotations.md](annotations.md#authorship)). A write over several rows of a query carries `all`, and the web says how many rows before sending it, as the CLI's `needs_all` refusal does.
- **Actions after a reply** come from the verb's next-call table, the same table the CLI prints as `next:` and MCP returns as `next` ([terminal.md](terminal.md#footers-and-next-lines)). No view offers an action outside it.
- **Availability:** every action carries `enabled`, `disabled (reason)`, `partial (reason)`, `loading` or `unavailable (reason)`, answered by the operation. A disabled action stays visible with its reason ("harness cannot interrupt this session", "needs a recorded paste", "Sinex not configured").
- **Errors** say what failed, what still works and the next step, which is a line the operator could run (the refusal's `try:` line). A failed optional panel shows `unavailable: <reason>`, never zero or empty.

## State matrix

Every view renders four states as a persistent line in the view, never a modal, each with a recovery that is a line.

| View | Empty | Loading | Degraded | Failure |
|---|---|---|---|---|
| Home | "No sessions yet" with the sources Polylogue watches, `polylogue import PATH` and `polylogue demo DIR` | sections `pending` until the status reply | "catching up · N inputs waiting · ETA" from the measured rate | daemon unreachable: the view says so and names the service command |
| Running, Waiting | "Nothing running" with the last ended session | rows `pending` | a source's live lag above its normal range, named | no hooks installed for a harness: rows `unknown (no hooks)` with `polylogue install HARNESS` |
| Search | "0 rows" with the rows each condition kept and the nearest line that returns rows | results stream in; the coverage line says `partial` | `up_to_date: false` banner naming what is behind | a refused query: kind, the submitted text, the corrected query |
| Reader | "No messages" (only harness records) with the raw view link | first-page skeleton | session behind its derived products: values computed on the spot or `pending` | not found: the reference and the nearest match by prefix |
| Pages | "No pages yet" with the templates and the line that makes one (`polylogue page:NAME note TITLE --as page --template investigation`) | slots `pending` independently | a slot whose target is gone from the index: `unresolved reference` with the reference text; a `sinex:<kind>/<id>` slot standalone: `unresolved: Sinex not configured` | a write refused on a moved base: the current revision shown beside the edit; two current revisions shown as a conflict; an `import` of a working copy lists each refused block |
| Rubric runs | "No rubric runs" with the built-in rubrics and the line that saves a result | figures `pending` | agreement `not measured` until a sample is judged | a refused value or judgment: the reason and the revision it needs |
| Review | "Nothing to review" with the judged count | rows `pending` | judgments by other authors shown apart when the operator's are missing | a refused judgment: the reason and the revision it needs |
| Cost, Analysis | "No priced sessions in this range" | figures `pending` | `≥ X (N unknown)`, sessions behind counted | measure refused: reason and a narrower query |
| Timeline, Day | "No activity on this day" | rows `pending` | undated records listed apart | — |
| Status | — | figures `not_measured` | each degraded item with its reason | daemon down (only the strip can say it) |

In primary mode every view adds the Sinex state: `Sinex blocked` (writes waiting, reads from the local index) as a degraded line. The extension's states are in [extension.md](extension.md#states).

## What the browser holds

Only view state in progress: focus, open disclosures within a view, live reading on or off, marked rows, the tab's active page and section, and unsent editor text (in page memory, kept across live updates). Everything a person expects to persist (density, show/hide defaults, rail and panel state per view, the key switch, theme) is a setting in the archive, written with `set`, authored and with history ([Settings](web-views.md#status-and-settings-status-settings)). Browser storage is not used for product state.

## Access

The web listener requires Linux TCP owner and peer process evidence. On macOS, `--listen off` turns the web listener off and the Unix socket remains available.

- The listen address, authentication and TLS are deployment configuration ([installing.md](installing.md#configuration)): by default a loopback bind with a peer-uid check over plain HTTP. Any other address needs a token file and a TLS certificate and key (`tls_cert`, `tls_key`, PEM files), and refuses to start without all three; on a tailnet, `tailscale cert NAME` writes the two files. With a certificate and key configured the listener serves TLS on any bind, loopback included, and plain HTTP gets no answer. Remote or phone access is that configuration; every view works at 390 px.
- The reader listens on `127.0.0.1:8765` unless `--listen ADDRESS`, `POLYLOGUE_LISTEN` or `listen` under `[http]` names another address; the value `off` turns the reader off, and the daemon then serves only its socket. A daemon started on another archive than the installed one, such as a scratch daemon, sets one of these so it does not compete for the installed daemon's address. When the address is taken, or not yet on the host, the daemon serves its socket and keeps trying to bind, at most 4 seconds apart; it logs the wait once, `status` names it as a problem with the bind error, and the reader starts when the address comes free.
- Under TLS a renewed certificate is served without a restart: the listener rereads the two files when either changes, at the next connection and at least once a minute. A renewed pair that does not load (unreadable, unparsable, or a key that is not the certificate's) leaves the previous pair in service; the daemon log and `status` say so until the files load. A client has 10 seconds to finish its handshake, and each handshake runs apart from the accept loop, so a slow client does not hold up others. `status` shows the listener's address, `https://` under TLS.
- **One guard per bind.** On a loopback bind the listener admits only connections whose peer socket belongs to the operator's uid, and that is the whole guard: there is no token, sign-in or cookie, and a configured token file is not used. Off loopback, where every peer connects, the token is the only guard and every route but `/auth` and `/assets/` asks for it. Both binds check the Host header and the origin of writes.
- The address `polylogue web` and the extension open uses `https` under TLS. Its host is the certificate's first DNS name off loopback, the name a browser checks; on loopback it is `localhost` when the certificate names it, else the bound address. The daemon writes that origin in its runtime directory, with the token off loopback, and a client opens it, or hands the token, only when the port's listeners all belong to its own user. On loopback the address is the reader's root; `/auth` there sends the browser to `/`.
- Off loopback, `polylogue web` hands the token over as an `HttpOnly; SameSite=Strict` cookie (also `Secure` under TLS) through a URL fragment exchanged at `/auth`; sign-in removes the fragment from the browser history before exchanging it. The cookie's name distinguishes archives, because cookies do not distinguish ports. Credentials never appear in query strings or change positions. When a cookie is missing or stale, sign-in explains that the daemon may have restarted and keeps the requested local path and query in an archive-specific session cookie until sign-in succeeds. Only a request that opens a page sets that destination (the browser says so in `Sec-Fetch-Dest`, or asks for HTML): the favicon and other requests made beside a page are sent to sign-in too and leave it alone. The fresh tab opened by `polylogue web` returns to that page; the exchange clears the temporary cookie. A sign-in page left open takes the token of a new link when the browser reuses the tab and only the fragment changes.
- Every route checks the Host header, then the peer uid on a loopback bind or the token off loopback. On loopback only the loopback names at the listener's port are answered, which stops DNS rebinding; off loopback any host name at the port is answered. Writes are POST only. A POST that carries an Origin must carry an allowed one (off loopback, the name the request reached; under TLS, an `https` origin), so a page on another site cannot write; a browser always sends one. A POST without an Origin comes from a client that is not a browser and is admitted by the peer check on loopback, or by its bearer header off loopback. POST bodies are `application/json`. There is no CORS.
- Every view and API response carries `no-store`, `no-referrer`, `nosniff` and the content security policy; the shell's static assets under `/assets/` carry the other three and revalidate (`max-age=0, must-revalidate`) instead. Archived markup stays inert, and reading content never fetches remote previews.
- IDs are percent-encoded once. The archive directory's path is never sent over HTTP; text shows it as `[archive]`.

## Routes

The HTTP API carries the same operations as the CLI and MCP, with the same argument names ([interfaces.md](interfaces.md#operation-table)):

| Route | Carries |
|---|---|
| `POST /api/v1/rows` | the `rows` arguments (`selection`, `steps`, `all`, `dry_run`, `explain`) in the shared envelope with a client `request_id`; any line, writes and acts included |
| `GET /api/v1/rows?selection=…&steps=read&view=…` | a listing or a single `read` or `brief` with its own named fields (`show`, `around`, `cwd`, …). A complete request can carry several ordered read steps in the JSON `arguments` field |
| `/api/v1/<command>` | a command: `status`, `help`, `set`, `import`, `start`, `embed`, `dev/sql`, `dev/schema/infer`, `dev/schema/unread`, `dev/feed`; GET for those that only read, POST for the rest |

- **One reply, two renderings.** The API returns the typed reply as JSON, or as a stream once it has events. The reader route `/rows?…` executes the same complete request as `GET /api/v1/rows`, including its request ID, deadline, budget, freshness and continuation. It renders a finite reply and its `next` calls as links and buttons: a read page in the reader, any other line as its text in the frame. A ready call is a link only when a GET runs it (its steps read); a call that writes, such as a saved query's re-save, is shown as its command. References in a reading link to their pages (`/s/`, `/d/`, `/m/`, `/a/`, or the reference read as a line). A search whose reply is not rows (a measure) shows the report the command line prints. A listing asked at `/rows` renders as the search page's table. Result pages go both ways from the reply alone: the page shows `Rows N–M` from the listing's `offset` with **First**, **Previous** and **Next**, where **Previous** and **Next** are the same request with the reply's `previous` and `next` cursor ([query.md](query.md#paging)); a results link carries one cursor and no record of the pages before it. A section of another view (Home's sessions, a day's sessions) continues in the search page with the listing options its cursor was issued with (`why`, `page_size`). A view's HTML is that rendering inside the frame.
- **Actions on results.** Open follows the reference of that row, even when its columns show only projected text. A cell links independently when its column declares a reference. A group or aggregate can have linked cells without a row action.
- **Restarting.** A stale listing restarts with its original selection, fields, page size, explanation and envelope options. A stale authored Page restarts the read step alone. Both start with a new request ID and no expired cursor.
- **Live reading.** A GET with `follow=true` on a `read` step streams `read --follow` with the shared server-sent-event framing until the client closes it; it is the transport of [live behaviour](#live-behaviour).
- **The calling session** for HTTP callers is an envelope field, not a query argument. HTTP callers follow MCP's rule for request IDs: a POST without one gets an ID derived from its arguments ([agents.md](agents.md#mcp-server)).
- **Not over HTTP**, as over MCP: `pick` and row numbers (they need a terminal), `--to` (the browser saves what the route returns), `status --verify`, `web`, `install`, `demo`, `daemon`, `mcp`. Each is refused with the CLI line that does it.

The web UI's view routes are presentation over those operations. A **reader route** (`/s/SESSION`, `/d/DOCUMENT`, `/a/REFERENCE` for an annotation by its natural reference, `/page/NAME`) passes its selection and read options as the `read` step's argument names in the query string (`/s/codex:019d0f2a?view=dialogue&show=tools:full&around=message:…`); the reader renders the typed read reply, with no message selection, parent walk or cursor handling of its own, and its next and previous links are that reply's `next` calls. Changing the view starts a new read with a fresh request ID and no cursor. It keeps the selection and request options and removes any read options that the new view cannot display. When switching between transcript, dialogue, raw and changes, a continued page keeps its starting message (`--from`). Context ends at the selected message even if the neighborhood has paged past it. Whole-session views and trace take no range. Trace reads original evidence for a message, block, tool call or a span within one of them. A named alternate excludes trace. Runs offer their card and raw record. Authored Pages and readable spans link through the ordinary `/rows` read. The query field holds the selection exactly as sent, so sending it unchanged asks the same question; only a character a field cannot show is written as its `\uXXXX` escape. `/m/MESSAGE` reads the message the same way. A **collection route** (`/`, `/running`, `/waiting`, `/search`, `/notes`, `/review`, `/judge`, `/pages`, `/saved`, `/cost`, …) renders a listing; a **workspace route** (`/w/MODE`) holds its open targets in the query string until saved as a page ([Workspaces](#workspaces)); its `layout` parameter (list, table, chart, calendar) changes the presentation and never the rows. Each view's line is in the table of [Web views](web-views.md#views). Every view uses the common `web-shell` frame, styles and browser script.

Facet editing in Search and the query field uses the parsed query with spans that `explain: true` returns: editing a facet rewrites the span of its condition and leaves the rest of the query as typed ([terminal.md](terminal.md#explain)).

Unknown view paths answer with HTTP 404 in the reader frame, naming the path and linking the available pages through the navigation. Every view shows the answer's missing reasons, notes and next calls together above its content. Degraded answers label their results as partial. Failed reads use the failure's HTTP status and show its code, message, hint, suggestion and the command that reproduces the view. A next call or suggested request that a GET runs, such as the same read without its deadline, is a link to follow with its command line beside it. Home reports the status reply's index rebuild state or the reason archive totals could not be read.


## Performance targets

| Target | Budget |
|---|---|
| A view's first readable paint, warm | ≤ 1 s; reads within the `read` class (≤ 100 ms to the first screen) |
| Reader first, middle and last page of a 100,000-message session | each within the `read` class, scrolling without loading the whole session |
| Search view | the `search` class (≤ 250 ms) |
| Cost, analysis and report figures | the `aggregate` class (≤ 400 ms by default); a figure that times out offers **Run without the time limit** (`--deadline none`), never a refusal |
| Heatmap counts by logical day, warm | ≤ 50 ms |
| From a harness's file append or hook line to its fragment in an open reader or Running; a note written from the CLI or MCP to an open view | ≤ 1 s at p95 on a warm daemon |
| Keyboard and local interaction | ≤ 100 ms |

A missed budget is a defect. Figures are paired benchmark runs ([testing.md](testing.md#benchmarks)); no test asserts elapsed time.

## Visual design

The web UI follows these visual baselines.

### Visual baselines

The boards and mockups in [`web/`](web/) are the visual baselines, drawn on the synthetic Morrow archive (clock 2026-10-08 12:00 Europe/Warsaw; the live set at 2026-10-09 15:00). The canvas boards and mockups use the joint visual tokens (IBM Plex Sans and Mono, light and dark). Where a board and this page disagree, this page wins and the board is redrawn. A visual baseline match is a review beside the named board, not a pixel test.

#### Lineage

Four rounds of design feed the web UI. Each later one refines the earlier ones; none replaces an earlier one whole. An element of an earlier round still binds unless a later board draws the same thing differently or this page says otherwise, and the tables below record which board governs each element.

| Round | Board | What it contributes that still binds |
|---|---|---|
| **MK2 "Cockpit"** (Claude Design, 2026-05-02) | [boards/mk2/](web/boards/mk2/index.html) | the cockpit layout (facet rail, result list, reader, side panel); the source of every fact; the status strip; one keyboard model across web, CLI picker and palette; the empty, loading, degraded and failure states with a line as the way out; the daemon counting its own use; context from selected messages; the data-flow invariants |
| **MK3 / MK3.1 "archive web UI"** (Claude Design, 2026-05-23) | [boards/mk3/](web/boards/mk3/index.html) | the information architecture; the search cockpit with score components and bulk selection; paste and attachment rendering; the message card and its copy menu; show/hide rules and match windows for huge sessions; the inspector in five selection contexts; the topology view; the flow that resumes a session's work in another harness; the compare and timeline views; the palette with disabled reasons; the full state matrix; settings |
| **MK4 concept** (2026-05-24, prose, no board) | — | resuming in another harness from any message; observed lineage, never created by a UI act; every action shown with its availability and the reason when it is unavailable. These are written into the views below |
| **The board canvas** (2026-10-12) and the static mockups (2026-10-11, 10-24) | [boards/](web/boards/), [mockups/](web/mockups/) | the current look (the joint tokens); the views they draw, on the Morrow archive. Where they draw a view an earlier board also drew, they govern |

The visual style of MK2 (graphite and slate, dark only, Inter and JetBrains Mono) and of MK3.1 (the Sinex ANSI-16 palette) is replaced by the joint tokens; their layouts, panels, interactions and keyboard model are not.

#### MK3.1 artboards

| Artboard | Governs |
|---|---|
| [01 Home](web/boards/mk3/index.html#a01) | Home's operational panels: sources with their state, quick filters, live sessions, saved queries, the archive digest and derived freshness, the last-hour feed. Card layout and grouped results: the canvas home board |
| [02 Search cockpit](web/boards/mk3/index.html#a02) | hit rows with score components, facets scoped to the query, the selection bar with bulk actions and their disabled reasons, the query shown as its CLI command. Summary, defaults line and Refine: the search mockup |
| [03 Reader](web/boards/mk3/index.html#a03), [05 Message card](web/boards/mk3/index.html#a05) | paste spans inside a prompt, attachment cards, tool output cut to head and tail with a match window, the copy menu and its forms, the inspector following the selection. Message cards, rails and lineage: the canvas reader board |
| [04 Huge session](web/boards/mk3/index.html#a04) | virtualized reading with windows above and below, scroll restore to a message, show/hide defaults, search matches always visible, the minimap. The outline lists the session's turns rather than phases |
| [06 Pastes](web/boards/mk3/index.html#a06), [07 Attachments](web/boards/mk3/index.html#a07) | how each paste kind and each attachment state renders; the pastes and attachments views |
| [08 Inspector](web/boards/mk3/index.html#a08) | the inspector for each selection context |
| [09 Topology](web/boards/mk3/index.html#a09) | the lineage view over the closed set of session links ([sessions.md](sessions.md#session-links)), with unresolved parents shown as unresolved |
| [10 Flows](web/boards/mk3/index.html#a10) | resuming from a message in another harness (`resume --in`), forking (`resume --fork`, planned, not built) and a bundle from a selection (a `bundle` page), each explicit and previewed ([Web reader](web-views.md#session-reader-ssession)) |
| [11 Tabs](web/boards/mk3/index.html#a11), [12 Columns](web/boards/mk3/index.html#a12) | the workspace modes, saved as `workspace` pages ([Workspaces](web.md#workspaces)) |
| [13 Compare](web/boards/mk3/index.html#a13), [14 Timeline](web/boards/mk3/index.html#a14) | compare with its four alignments, the timeline, and the matching workspace modes |
| [15 User state](web/boards/mk3/index.html#a15) | marks, notes, saved queries, bundles and workspaces as the notes list shows them; marks are tags ([annotations.md](annotations.md#kinds)) |
| [16 Palette](web/boards/mk3/index.html#a16) | the palette scoped by selection, with disabled reasons, and the keyboard help |
| [17 State matrix](web/boards/mk3/index.html#a17) | populated, empty, partial, degraded and failed for every view ([state matrix](web.md#state-matrix)) |
| [18 Settings](web/boards/mk3/index.html#a18) | density, show/hide defaults, keyboard, sources and access settings |

Parts of MK3.1 that do not bind: the redaction policy, redacted paths and "copy requires confirm" (stored text is shown as it is, with nothing masked); the "needs attention" repair suggestion (`index rebuild`), since derived data converges by itself; the "repaired" topology edge (links come only from explicit markers); the "insights" label (derived data has no umbrella name, [measures.md](measures.md#principles)); and the phase outline of 04.

#### MK2 elements

| Element | Governs now |
|---|---|
| three panes (facet rail, result list, reader) with a side panel | MK2, for the wide search layout with a reading pane; MK3.1 02 for the hit rows |
| facets `provider`, `repo`, `has: tool_use · thinking · paste`, saved queries in the facet rail | MK2; scoped counts from MK3.1 02 |
| side panel tabs messages · raw · source | MK2 for the tab set (Outline · Raw · Source); MK3.1 08 for the panels inside |
| source panel: arrival route, source path, byte cursor, hash, derived facts | MK2. The privacy line reads "local archive only"; derived facts never include guessed phases |
| reader header actions star and note, with the equivalent CLI line beside them | MK2; starring is `tag star`; the keys are the [keys](web.md#keys) table's |
| status strip: daemon uptime, live lag per source, capture connection, index pending, key hints | MK2 |
| `⌘K` and `:` palette, `g a` for annotations | MK2 for the palette keys; the go-to keys are the [keys](web.md#keys) table's (`g n` is Notes); MK3.1 16 for the palette |
| one keymap across web, CLI picker and palette ("Same verbs, same letters") | MK2 keymap, as the [keys](web.md#keys) table. A delete key does not exist (Polylogue has no deletion) |
| empty, loading, degraded and failure states on every surface; calm persistent status, never a blocking modal; the way out is always a line the user could run | MK2 for the rule; MK3.1 17 for the matrix. The ways out are everyday lines; there are no repair commands ([architecture.md](architecture.md#principles)) |
| the daemon counting its own use, local only, readable from every surface: query runs, reader opens by surface, time spent per session, per-component lag | MK2 telemetry, as Status's own-use panel. The counters live with the query runs in `archive/queries.db`, and nothing is purged |
| status panels: archive counts, sources with lag, capture, recent, diagnostics | MK2's terminal cockpit, as the [Status](web-views.md#status-and-settings-status-settings) view and the status strip. No terminal UI is built now, and diagnostics suggest everyday commands only |
| fuzzy selector: descriptor-driven, preview pane, multi-select, print or open the choice | MK2, for the CLI picker ([terminal.md](terminal.md#the-picker)) |
| CLI: bare overview with source bars, completion popup with counts, opening the latest session in the web reader | MK2, for the CLI ([terminal.md](terminal.md#the-start-screen), [completion.md](completion.md)) |
| data-flow invariants: any surface renders anything by reference alone; nothing leaves the machine unless the user writes it out or configures a listen address | MK2 |
| context from multi-select, message references without copied payloads | MK2, as **Copy as context**: the `brief` of the marked rows ([web reader](web-views.md#session-reader-ssession)) |

The MK2 board is drawn for Python Polylogue, so its command and module names (`polylogued`, `ops doctor`, `--fix` targets, Python file names) are Python Polylogue's; the commands are those in [interfaces.md](interfaces.md#commands), and there are no repair commands. Its roadmap and inventory artboards show Python Polylogue's plan, not views. MK2's MCP role gate (read, write, admin) and its MCP server with direct archive access do not apply: the three MCP tools are nested by access only for the clients' hints, every agent may use all three ([agents.md](agents.md#mcp-server)), and the daemon is the only process on the archive.

#### Views

| View | Baseline |
|---|---|
| [Home](web-views.md#home-) | [boards/home.html](web/boards/home.html) (cards and grouped search results); [mockups/index.html](web/mockups/index.html) (recent sessions with links column, recent notes, sources) |
| [Search](web-views.md#search-searchq) | [mockups/search.html](web/mockups/search.html) (summary, defaults line, Refine, hits grouped by session); grouped results also on [boards/home.html](web/boards/home.html) |
| [Session reader](web-views.md#session-reader-ssession) | [boards/reader.html](web/boards/reader.html) (message cards, collapsed tool lines, delegation card, lineage, notes and views rails); [mockups/session.html](web/mockups/session.html) (toggles, compaction, branch and inherited-prefix lines) |
| [Running](web-views.md#running-and-waiting-running-waiting) | [boards/running.html](web/boards/running.html) |
| [Session report](web-views.md#session-report-ssessionreport) | [boards/report.html](web/boards/report.html) |
| [Share an excerpt](web-views.md#share-an-excerpt-ssessionshare) | [boards/share.html](web/boards/share.html) |
| [Claims](web-views.md#notes-claims-and-triage-notes-claims-triage), [Review](web-views.md#review-and-compare-review-compare) | [boards/claims.html](web/boards/claims.html) |
| [Pages](web-views.md#the-page-view): a page | [boards/page.html](web/boards/page.html) (sections, slots, sessions on the page); [mockups/page.html](web/mockups/page.html) (members, the send composer, decision box, saved result, live query) |
| [Pages](web-views.md#pages): the page list | [boards/pages.html](web/boards/pages.html) |
| [Project story](web-views.md#project-story) | [boards/story.html](web/boards/story.html) |
| [Rubric runs](web-views.md#rubric-runs-judge) | [boards/claims.html](web/boards/claims.html) (sampled items, agreement so far) |
| [Workspaces](web.md#workspaces) | MK3.1 11–14 |
| [Cost](web-views.md#cost) | [mockups/cost.html](web/mockups/cost.html), chosen where it differs from [boards/cost.html](web/boards/cost.html) (cost by origin, most expensive sessions, the Codex observation subset priced apart) |
| Extension popup | [boards/extension-popup.html](web/boards/extension-popup.html) |
| [Compare](web-views.md#review-and-compare-review-compare), [Timeline](web-views.md#timeline-days-firehose) | MK3.1 13–14 |
| [Pastes and attachments](web-views.md#pastes-attachments-topics) | MK3.1 06–07 |
| [Notes](web-views.md#notes-claims-and-triage-notes-claims-triage) | MK3.1 15 |
| [Status](web-views.md#status-and-settings-status-settings) | MK2 status panels and own-use counters |
| [Settings](web-views.md#status-and-settings-status-settings) | MK3.1 18 |

Parts of the canvas boards and mockups that do not bind, because the text decides otherwise:
- The navigation on the boards lists Home, Running, Cost and Pages; the full navigation is in the [frame](web.md#frame).
- On the page boards, the composer that addresses a session and its list of sent messages are the send composer (`send … --page --section`), and the table of contents is the contents view ([Pages](web-views.md#pages)). The boards draw no citations, margin, Backlinks panel, proposals or in-place editing; those follow [web-views.md](web-views.md#pages-on-the-web).
- The share board flags paths under the home directory and lists `has:secret` blocks; sharing writes stored text unchanged with nothing flagged ([share](web-views.md#share-an-excerpt-ssessionshare)).
- Tool durations show on shell and subagent calls only; a duration on a file read in a mockup does not bind.
- The mockups' "export JSON" link is `read --format json`; there is no export verb ([reading.md](reading.md#formats-and-destinations)).
- The boards' footers show a CLI line only; every view's footer also shows its MCP call ([frame](web.md#frame)).

### Views without a board

Views that no board draws are drawn in Claude Design before they are built, with at least two versions wherever layout is a real choice; the operator picks one, and the chosen board becomes that view's baseline.

The views without a board: the heatmap, the firehose, the note page, triage, analysis, saved and kept, the live-session control panel, the flow panel, a page's board and table layouts and its contents view and history panel, the page's margin with citation sidenotes and discussion, the Backlinks panel, in-place Markdown editing with its pickers, proposals and tracked changes, the active-page header and **+ page** while reading, the bundle composer, the judging-pass rankings and calibration panels, the trace view, and the extension's in-page UI. Their behaviour in [Web views](web-views.md) and [Web reader](web-views.md#session-reading) binds; their layout does not until the board exists.
