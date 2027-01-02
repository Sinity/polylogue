# Web UI

The daemon serves a web UI for reading, searching and measuring the archive. Waiting also lets the operator answer held web turns, hosted questions and permission requests. It is one more client of the [operation table](interfaces.md#operation-table): each view runs a line or a command and shows it. This page owns the frame, the keys, access and the routes; [web-views.md](web-views.md) describes each view. Shared web mechanics (visual tokens, the shared key table, the palette, copying and the frame) belong to the common [`web-shell`](https://github.com/Sinity/polylogue-sinex-common/blob/master/crates/web-shell/README.md) crate. The browser extension's own interface is [extension.md](extension.md); rendering rules for messages and read views are [reading.md](reading.md); status figures are [operations.md](operations.md#status).

The boards and mock-ups in [`web/`](web/) are drawings of the intended look, on the synthetic Morrow archive; they are not pictures of the served pages. The designs for the rest of the web UI are in [unbuilt.md](unbuilt.md#web).

## Principles

- **A shell over the same operations.** Every view is a line or a command, reachable from the CLI and MCP. A view shows the CLI line that reproduces it, and the MCP call where there is one ([footer](#frame)).
- **Links lead to sources.** A row, a note, a message and a reference in a reading open the record they name.
- **The browser holds no archive state.** A view's selection and options are in its address.
- **Verified by running it.** Checks drive a real browser against the real daemon.
- **Stored text is shown as it is.** No view masks, flags or reveals spans, and there is no delete action, because Polylogue has no deletion ([architecture.md](architecture.md#deletion)).

## Technology

Each view is HTML rendered by the daemon with `maud` from the same typed reply the CLI renders as text. The script from `web-shell` handles keys, the palette and copying. There is no single-page application, no WebAssembly and no third-party runtime script, and every route carries a strict content security policy (`script-src 'self'`, `style-src 'self'`).

The reader module loads secondary sections from the same URL with the
`X-Polylogue-Panel` header. The daemon renders only that section, including
any failure and its next calls. Browser navigation gets the primary result
and controls first. Other HTTP clients receive all sections together.
The same module colours declared Rust, Python, JavaScript and JSON fences.
Unknown languages stay plain and saved HTML remains script-free.

## Writes, actions and errors

Waiting posts JSON to `/api/v1/internal/chat/answer`, the same operation as
the extension popup. Hosted questions and permissions use the rows `answer` step with
the displayed request identity from `internal pending`. A changed request
requires a new decision. A text question offers a free-form reply without permission controls. Each form has its own request ID. A pending
write disables resubmission and continues when the tab is hidden. After the
answer the page requests both decision sections again. While visible it checks
those sections every five seconds, keeping edits on still-held requests.
The shared shell and this reader module use server-rendered fragments
without a second UI framework.

## Frame

- **Header:** wordmark; navigation Home · Search · Day · Waiting · Cost; the query field with **Find**; **Actions**, which opens the palette.
- **Status strip:** the line `polylogue status --line` prints.
- **Main column**, with an inspector beside it where a reading has several views; the inspector carries the recorded read position.
- **Footer:** the CLI line that reproduces what is shown, the MCP call where there is one, and the `query:<hash>` of a query-backed view ([saved-queries.md](saved-queries.md)), each with a copy button. The line, the call and the HTTP request carry the same selection, steps and argument names:

  ```
  polylogue 'repo:sinex since:7d' read --view dialogue
  polylogue_read {"arguments": {"selection": "repo:sinex since:7d", "steps": [{"verb": "read", "view": "dialogue"}]}}
  ```

**Saved work** links to saved searches (run the question again), snapshots
(the membership kept at a particular run), notes, and Pages. Open a message
from a hit and expand **Add note** to get a command bound to that message.
After choosing the archive, run it, type the note and press Ctrl-D on a new
line. Open the note from the message or **Notes** for its revision history
and the command to withdraw that exact revision. These controls show local
commands. Opening them never writes to the archive.

A copied CLI command includes `--corpus CHOOSE`. Replace that pair with
`--corpus NAME` or `--archive PATH` for the archive you are viewing. The
placeholder is an invalid corpus name so an unchanged paste stops before
it can touch your default archive. The browser never needs the server’s
local path. Use copied MCP calls on the same connection.

### Visual use

The tokens, marks of meaning, value states and chips are `web-shell`'s. The operator's own messages and nested blocks sit on `--surface-sunk`; the accent `--accent-polylogue` marks links, the focus ring and primary buttons and never carries a state. An unknown value is shown as unknown, never as zero ([reading.md](reading.md)).

## Keys

The keys are the shared key table of `web-shell`. The picker's keys are its own ([terminal.md](terminal.md#keys)).

| Key | Action |
|---|---|
| `/` | focus the query field |
| `:`, `Ctrl-k` | open the palette |
| `?` | show the keys |
| `g h`, `g s`, `g d`, `g w`, `g c` | go to Home, Search, Day, Waiting, Cost |
| `g g`, `G` | first and last row |
| `j`, `k`, arrows | move the focus |
| `Enter` | open the focused row |
| `y`, `Y`, `y c` | the copy menu; copy the default form; copy the view's CLI line |
| `n`, `N` | next and previous match |
| `Esc` | close or clear |

The palette lists the navigation.

## Access

The web listener requires Linux TCP owner and peer process evidence. On macOS, `--listen off` turns the web listener off and the Unix socket remains available.

- The listen address, authentication and TLS are deployment configuration ([installing.md](installing.md#configuration)): by default a loopback bind with a peer-uid check over plain HTTP. Any other address needs a token file and a TLS certificate and key (`tls_cert`, `tls_key`, PEM files), and refuses to start without all three; on a tailnet, `tailscale cert NAME` writes the two files. With a certificate and key configured the listener serves TLS on any bind, loopback included, and plain HTTP gets no answer. Remote or phone access is that configuration.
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
- **Live reading** over the API: a request whose `read` step carries `follow` streams `read --follow` with the shared server-sent-event framing until the client closes it. The HTML views do not follow.
- **The calling session** for HTTP callers is an envelope field, not a query argument. HTTP callers follow MCP's rule for request IDs: a POST without one gets an ID derived from its arguments ([agents.md](agents.md#mcp-server)).
- **Not over HTTP**, as over MCP: `pick` and row numbers (they need a terminal), `--to` (the browser saves what the route returns), `status --verify`, `web`, `install`, `demo`, `daemon`, `mcp`. Each is refused with the CLI line that does it.

The web UI's view routes are presentation over those operations. A **reader route** (`/s/SESSION`, `/d/DOCUMENT`, `/a/REFERENCE` for an annotation by its natural reference, `/m/MESSAGE`) passes its selection and read options as the `read` step's argument names in the query string (`/s/codex:019d0f2a?view=dialogue&show=tools:full&around=message:…`); the reader renders the typed read reply, with no message selection, parent walk or cursor handling of its own, and its next and previous links are that reply's `next` calls. Changing the view starts a new read with a fresh request ID and no cursor. It keeps the selection and request options and removes any read options that the new view cannot display. When switching between transcript, dialogue, raw and changes, a continued page keeps its starting message (`--from`). Context ends at the selected message even if the neighborhood has paged past it. Whole-session views and trace take no range. Trace reads original evidence for a message, block, tool call or a span within one of them. A named alternate excludes trace. Readable spans link through the ordinary `/rows` read. An authored Page has [its own view](web-views.md#page-pagename) at `/page/NAME`, which keeps its look and selection in the query string and reads the whole Page through the same line. The query field holds the selection exactly as sent, so sending it unchanged asks the same question; only a character a field cannot show is written as its `\uXXXX` escape. The other view routes are `/`, `/search`, `/cost` and `/day/DATE`. Every view uses the common `web-shell` frame, styles and browser script.

Unknown view paths answer with HTTP 404 in the reader frame, naming the path and linking the available pages through the navigation. Every view shows the answer's missing reasons, notes and next calls together above its content. Degraded answers label their results as partial. Failed reads use the failure's HTTP status and show its code, message, hint, suggestion and the command that reproduces the view. A next call or suggested request that a GET runs, such as the same read without its deadline, is a link to follow with its command line beside it. Home reports the status reply's index rebuild state or the reason archive totals could not be read.

## Performance targets

| Target | Budget |
|---|---|
| A view's first readable paint, warm | ≤ 1 s; reads within the `read` class (≤ 100 ms to the first screen) |
| Reader first, middle and last page of a 100,000-message session | each within the `read` class |
| Search view | the `search` class (≤ 250 ms) |
| Cost figures | the `aggregate` class (≤ 400 ms by default) |

A missed budget is a defect. Figures are paired benchmark runs ([testing.md](testing.md#benchmarks)); no test asserts elapsed time.
