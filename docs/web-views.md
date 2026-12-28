# Web views

The web UI serves these views in the [frame](web.md#frame) of [web.md](web.md). Every view is a line or a command, and its footer shows the CLI line that reproduces it. The designs of further views, and of what these views do not do, are in [unbuilt.md](unbuilt.md#web-views).

| View | Route | Line or command |
|---|---|---|
| [Home](#home-) | `/` | `polylogue status`, `polylogue waiting`, `polylogue running`, `polylogue recent` |
| [Search](#search-searchq) | `/search?q=QUERY` | the listing `polylogue 'QUERY'` |
| Waiting | `/waiting` | `deliveries where chat_state:awaiting_approval`, `internal pending`, `query:waiting` |
| [Cost](#cost) | `/cost?q=QUERY` | `\| measure usage`, `\| measure daily:api_cost` |
| [Day](#day-daydate) | `/day/DATE` | time conditions and `\| group by day(at)` |
| [Session reader](#session-reading) | `/s/SESSION` | `polylogue SESSION read` |
| [Document, message and note](#document-message-and-note-pages) | `/d/DOCUMENT`, `/m/MESSAGE`, `/a/ANNOTATION` | `read` on that reference |
| [Page](#page-pagename) | `/page/NAME` | `polylogue page:NAME read` |
| any other line that reads | `/rows` | the `rows` operation ([web.md](web.md#routes)) |

## Home `/`

Sources separates the latest transcript activity from the last file observation
since daemon startup. Extension profiles show their last contact, revision and
reported problem count. A missing report leaves contact unknown.

- **Recent sessions:** the newest 30.
- **Status line:** the status reply's `headline` ([operations.md](operations.md#what-it-shows)) and when it was checked.
- **Cards:** sessions, messages, documents, and how many sessions wait on you and how many run.
- **Waiting on you** (the rows of `waiting`) and **Running** (the rows of `running`), each shown when it has rows.
- **Sources:** each origin with its sessions and latest activity, and **Browse documents**.

## Search `/search?q=…`

The query field holds the selection of a line. The daemon reads it by the first-word rules of the command line ([interfaces.md](interfaces.md#the-first-word)): a saved name is that saved query, a unit name lists the unit, and any other single plain word searches for that word. An empty query leads to Home.

- The heading gives the count and the query, with the order of the rows beneath it. Session rows add their message count to the unit's columns.
- **Explain these rows** asks the same line with `--why` and shows the rows each condition kept; **Hide explanation** leaves it. On a later page, **Explain from the first page** starts a new listing with the explanations.
- A page says which rows it shows (`Rows 51–100`) and links **First**, **Previous** and **Next** from the listing reply's `offset`, `previous` and `next`; each link keeps the options the listing was asked with.
- Other units use the shared results table with reference columns linked. A query whose reply is a measure shows the report the command line prints.

## Cost

`/cost` shows what the sessions of a scope cost; `?q=` names the scope (default `sessions where since:30d`), with links for 7, 30 and 90 days and all time, and a field to write another.

- **Usage:** the cards and tables of `| measure usage`, and its text form.
- **By day:** `| measure daily:api_cost`, with a bar per day.
- **Most expensive sessions:** ten, with own cost and tree cost; **All sessions by cost** and **Browse selected sessions** open the listings.

Unknown is never `$0`, and a column never mixes money kinds ([measures.md](measures.md#cost-and-usage)).

Lines: `polylogue 'sessions where since:2026-10-01 | measure usage'`, `polylogue 'sessions where since:2026-10-01 | measure daily:api_cost'`.

## Day `/day/DATE`

Open `/day` for Today in the configured logical day or choose a date. The logical day's sessions, its usage, the messages of each day of the month, and **This day in other years**, with links to the previous and next day. Each part has its line, for `/day/2026-10-08`: `polylogue 'sessions where since:2026-10-08 until:2026-10-08'`, `polylogue 'sessions where since:2026-10-08 until:2026-10-08 | measure usage'`, `polylogue 'messages where since:2026-10-01 until:2026-10-31 active:* | group by day(at) | count'` and `polylogue 'sessions where month_day:10-08 NOT (since:2026-10-08 until:2026-10-08)'`.

## Session reading

`/s/SESSION` is the `read` verb on its selection: the route passes the `read` step's argument names in its query string ([web.md](web.md#routes)). Message rendering, views and show/hide words are [reading.md](reading.md)'s.

- **Header:** the session's short reference, the view, and the `figures` of the `read` reply's header ([transcripts.md](transcripts.md#message-headers)). A view switcher lists the views that read the target.
- **Places in the session:** **Start**, **Latest** (`read --last 20`), **Turns** (`turns where session:REF`), **From date** (`read --from DATE`) and **Find in session**, a field prefilled with a message query scoped to the session, whose results open in Search. The overview, tree and live views have no places. The links keep the reading's view, show and hide words, alternate and annotation cutoff (`at`).
- **Message cards:** a day line before each new day; author and time; the text as Markdown, with code highlighted and archived HTML inert. A link whose destination a browser cannot follow from the reader (`sandbox:`, `attachment:`, a script URL) is its text with the destination beside it. Each card carries **Permalink** (`/m/MESSAGE`), **In conversation** (the message with its neighbours, `read --around 3`) and **Copy** (the text, the reference, the `read` line).
- **Notes** stand beside their message as asides, each with **open note**.
- **Thinking** is one collapsed line with **show**, which reads the message with its thinking. A tool call is one line with its outcome, and **input and output** reads it at `tools:full`.
- **Attachments:** PNG, JPEG, GIF, WebP and AVIF images up to 10 MiB show inline; other files are named with their type and size ([sessions.md](sessions.md#attachments)).
- **Paging:** the reader reads in pages through `read` ([reading.md](reading.md#paging-and-budgets)), with **Previous** and **Next** from the reply's calls. Changing the view or a show/hide word starts a new read. A stale cursor offers a fresh read from the same message.

Switching from a message's neighborhood to **Context** anchors the context at that message.

Lines: `polylogue claude-code:7f3a2c10 read --view transcript --show tools:full`, `polylogue message:codex:019d0f2a:m42 read --around 5`, `polylogue claude-code:7f3a2c10 read --view context --diff compaction`.

## Page `/page/NAME`

An authored page ([pages.md](pages.md)), read whole and drawn in one of three arrangements of the same statements and cited words. A page long enough for several replies is followed to its last one. A page that changes meanwhile is read again from its start.

| `arrange` | Organized by | Where a statement stands |
|---|---|---|
| `themes` | the page's sections | under its heading, with what it rests on |
| `timeline` | when the cited words were written | at the first words it rests on; later words link back to it. Statements that rest on nothing with a recorded time are listed apart, and headings with nothing under them are named |
| `split` | a list of the statements | in the list; the selected one opens beside it with its evidence |

- **The look** is one level of each dimension: `arrange`, `evidence` (`open`, `folded`, `beside`), `lead` (`statement`, `evidence`), `alternatives` (`shown`, `folded`), `strip` (`shown`, `hidden`), `density` (`comfortable`, `compact`) and `order` of the timeline (`oldest`, `newest`). The address carries it: `/page/flaky-ci?arrange=timeline&evidence=folded`. The line under the arrangements opens a table of every dimension with what each level does, each level a link to it.
- **The usual look** is what an address that names no dimension gets: the setting `page.look`, by default every dimension's first level. **Open every page this way** writes the look on screen to that setting. Nothing else changes it: `polylogue set page.look` shows who chose it and when, with the earlier values. After saving, the same button is **Undo** and writes the look from before.
- **The selected statement** is `selected=SLOT` in the address, so changing the look keeps it, with or without a script. `j`, `k` and the pointer move the selection without another request. A selection that is no longer on the page is named, and nothing is selected in its place.
- **Evidence** is each cited place with its words, author, session, time and how its source stands ([citations](page-text.md#citations)). A source that no longer reads as cited shows both readings. A footnote's number in the text leads to its words. `evidence` links of the whole statement follow its citations.
- **A decision** shows what it was chosen over, what it had to respect and what would reverse it.
- **The strip** has a row per session, a column per day with cited words and a mark per cited place, in order. Days without any are left out, so distance is not duration. A hollow mark is a source that no longer reads as cited.

`at=POSITION` draws the page as it stood. Any other argument of `read` (`view=contents`, `budget`) gives that reading in the reader's ordinary form.

## Document, message and note pages

- `/d/DOCUMENT`: the document's text with its `transcript` and `raw` views (`dialogue` does not fit a document, [reading.md](reading.md)), in pages.
- `/m/MESSAGE`: the message alone, in the reader's form.
- `/a/REFERENCE`: the annotation revision: kind, author, `via`, time, body, target links, and where it has them its checks, method, and calibration; **Revisions of this note** (`annotations where root:X`); and the stored record under a disclosure.

Lines: `polylogue annotation:01JB7Q2M read`, `polylogue annotation:01JB7Q2M edit 'honours Retry-After'`, `polylogue annotation:01JB7Q2M@2 judge accept`.
