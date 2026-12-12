# Browser extension

The browser extension captures web chats (ChatGPT, claude.ai, Grok and Gemini) into the archive as the operator uses them, imports their history on request, and puts Polylogue into the provider's own pages: per-message state and actions, archive search, related conversations and a popup. It can draft and send turns in ChatGPT on request (chat actions). Where its captures go once stored is [archive.md](archive.md); every other capture route is [capture.md](capture.md); the web web UI is [web.md](web.md); deliveries and authorship are [agent-context.md#deliveries](agent-context.md#deliveries) and [annotations.md](annotations.md#authorship); installing the messaging host (`polylogue install chrome`) is [installing.md](installing.md#installing).


## Installation and updates

The packaged manifest's public key gives Chrome the same extension ID at every path. The package publishes that ID at `share/polylogue/extension-id`. Its manifest's `version_name` names the source revision, which the extension writes into capture provenance. The native host reports its own revision in a status reply. When both revisions are known and differ, the extension reloads at most once for the pair, then installs the page scripts in the supported tabs already open. Keep the old installation available until its popup shows zero pending captures when moving from an installation with a different ID.

## Live capture

Live capture is the core of the extension and works in about real time.

| Site | Route |
|---|---|
| chatgpt.com | the conversation API JSON, plus file downloads |
| claude.ai | the conversation API JSON with the full tree and all tool renderings |
| grok.com | the conversation API JSON and responses |
| gemini.google.com | the page's own data calls (a conversation's turns, newest first in continued pages, and the conversation list), made with the page's sign-in; reading the DOM is a fallback, used when a data call is refused or unreadable, whose captures are marked *partial fidelity* and are outranked by any route through the page's data |

The extension captures the provider's data, not its rendered page; a DOM route exists only where no data route covers the origin. A capture read from the extension's own turns (no provider JSON) whose recorded page is not the conversation page the origin declares for its conversation ID (an ordinary social page an older extension labelled as a chat) makes no session, message or event: it is counted as skipped with the page's host and first path segment, and its bytes stay stored.

- **Transport.** The extension commits each capture with a fresh ID to the browser outbox before sending it. The [native host](capture.md#browser-host) returns that item's exact synced receipt. The outbox atomically replaces the pending bytes with the receipt for file discovery or moves a permanent refusal and its bytes to the popup's export list. Other failures leave the capture queued. Drain older extension queues before updating to the receipt format. Any remaining earlier entries are preserved for export with delivery marked unknown.
- **Files.** After acknowledgement, the host inspects that exact reading. ChatGPT and Grok have download adapters. Each downloaded body or terminal refusal gets an independent file result. Pending downloads resume against their original receipts. ChatGPT checks the provider account and workspace on retrieval and again before completion. A provider without verifiable scope can supply retrieved evidence but cannot establish a scoped match. Inline bytes in provider originals and historical captures remain readable. Capture time and conversation order are independent of download order.
- **When:** a capture fires when a conversation stops changing; an unchanged conversation is not captured again; open tabs are swept periodically, and a sweep fetches a tab's conversation only when its page shows something other than it showed at the conversation's last capture. When a supported tab finishes loading, automatic capture reuses the same page-script fallback if Chrome has not installed its scripts. A capture the operator asks for always fetches. Capture, status and tab sync are automatic, never actions the operator takes.
- **ChatGPT changes:** the page signals a change when its URL or the ordered message IDs and complete rendered message text change. The extension recognizes both direct message markers and search wrappers around prompts. For answers it reads the marked message body inside the wrapper, leaving out the surrounding controls. Opening a page menu leaves the message signal alone. The extension fetches the conversation JSON after a change and compares its content with the last capture. For changes that do not affect the rendered messages, such as a title edit, provider import fetches a new reading when the conversation list reports a later update time.
- **Fidelity:** the extension attempts supported downloads while links are available, in chunks with no overall size cap. Temporary chats are captured and marked as not saved by the provider: the capture's `session_kind` is `temporary`, and the parsed session's mode is `temporary`. Projects, custom GPTs and Claude projects are captured with their conversations.
- **Politeness:** a conversation is fetched again only when it changed: for an import, its update time in the provider's list is newer than the archive's capture; for an open tab, its page shows a change; a 429 or 5xx stops all fetching from that provider for `Retry-After` or a jittered backoff.
- One request queue per provider is shared by automatic and explicit capture, file retrieval, provider import and chat actions. Retry-After accepts seconds or an HTTP date; retryable responses end the current provider operation before another fetch. Cooldown and background budget counters survive service-worker and browser restarts in browser-local storage; neither holds captures for the archive.
- **Several browser instances** each carry an instance identity and never overwrite each other's captures.
- **Trust:** the extension trusts only responses it intercepted itself, never messages posted by the page, and acts only on the operator's real input and its own code.

## Importing a provider

`polylogue import PROVIDER` brings in a web chat's whole history in the background, independent of open tabs: every conversation the archive lacks or holds in an older form.
- `PROVIDER` is `chatgpt`, `claude-ai`, `gemini` or `grok` ([interfaces.md#commands](interfaces.md#commands)); `--since TIME` takes only conversations changed since then (`polylogue import chatgpt --since 2026-01-01`). Each provider has one **import job** (an archive row): starting the import again while its job runs shows that job, and `polylogue import chatgpt --cancel` stops it. `polylogue import_jobs` lists the jobs with their progress (the unit `import_jobs`). A file literally named like a provider is written `./chatgpt`.
- **Waiting for it.** `polylogue import chatgpt --wait 10m` starts or resumes the job and returns its progress when the job ends, pauses, or the wait runs out. A timeout replies `empty` with a continuation carrying the accepted job ID. `polylogue import chatgpt --job ID --wait 10m` observes exactly that job, including after it ends or pauses. Without `--wait` it returns immediately. The observation can time out or disconnect while the accepted job keeps running. Add `--cancel` with the ID to stop only that job. An explicit `--since` different from the current job's cutoff is refused.
- **Listing.** The extension claims the archive's job and saves its traversal in the browser by job ID. Its counts identify distinct conversations within the requested date range. ChatGPT and claude.ai expose offset pages that can move under an edit. The extension seeks two consecutive complete passes over the same identities without repeated rows, within three passes. If the listing keeps changing, it captures the union of observed conversations and reports `incomplete`. A `--since` boundary ends only the current newest-first partition. The browser alone keeps the list position, pending identities and retries in IndexedDB.
- **Restarting.** Each claim replaces the previous generation, even in the same browser profile. Before fetching conversations, the extension reports the account or workspace observed on the first list page and waits for archive acceptance. Every new generation checks a fresh list page against that binding, even if its saved list is complete. A mismatch or loss of a previously observed identity pauses the job. A browser missing its checkpoint can count from scratch after confirming the same scope. The archive retains earlier totals as history.
- **Unavailable identity.** A provider may expose no comparable account or workspace. The extension can then continue only with the original profile and checkpoint. A different profile, a missing checkpoint or earlier work without scope evidence leaves the job `incomplete`. Start a fresh import to list again. Neither the profile nor the tab identifies a provider account.
- **Coverage.** ChatGPT's four list partitions with projects and custom GPTs, claude.ai within the organization selected in the page with Claude Design projects, Gemini's visible list, and Grok. Completion describes the provider list read by this job. Files a listed conversation names must be accounted for. Missing bytes or an unstable listing give the terminal `incomplete` result and its reason. Stored bytes and unavailable-file reasons remain attached to their captured conversation. Claude file references can have previews without exposing the original download. The adapter records this as a missing original rather than using the preview as its bytes.
- **Capture and pacing.** An archived conversation can be skipped when its capture time covers the provider's update and all named files are held. A spooled capture is fetched and compared by content. The job waits for its own files, preserves bytes obtained before a refusal, and checks its claim before issuing provider requests. A conversation or download that receives a 429 or a retryable server error is deferred until after the other identities. The shared provider scheduler honors the cooldown first and can continue another provider's job during it. The daily budget, backoff and per-provider serialization also apply to auth and file requests. A 401 or 403 pauses the job. After restoring sign-in, run the ordinary `import PROVIDER` command to resume and fetch its unresolved files.
- **Page sweeps and files.** ChatGPT page sweeps reuse a previous capture only when its provider reply covered the observed message IDs and text on the active branch. An unchanged provider reply can lag the page. Failed attachment discovery is retried on a later sweep. The popup marks pending downloads and missing bytes separately from the archived conversation.
- An import requested by an agent carries the requester's computed author. Over MCP it is the `import` operation of `polylogue_act` with `provider` ([agents.md#mcp-server](agents.md#mcp-server)).

## In-page UI

The extension's main surface is inside the provider's page, blended with the provider's controls; the popup is secondary. The in-page UI has no board yet and is drawn before it is built ([views without a board](web.md#views-without-a-board)).

- **Per-message state and actions in the provider's own action row**, next to its copy button: the message's capture state, **Save to Polylogue** (capture now), **Annotate**, **Copy reference**, **Open in Polylogue** (the reader at that message), and the message's note count with a hover preview.
- **A summonable chip and panel:** a small chip on the page's edge, with a keyboard shortcut; the panel floats over the page and shows:
  - this conversation in the archive: state, reference, provider URL, notes, cost where known, lineage (resumed from, continued by);
  - **archive search in the page:** the query field with completion, results grouped by session, opening the reader;
  - **related conversations:** sessions and notes related to this conversation through references, shared pastes and the same subject query (and `related:` when that product is available);
  - **inspection:** the stored records of this conversation and their source;
  - **chat actions** in flight for this conversation: request, send and observed reply, kept apart.
- **Selection capture:** selecting text within one identified message offers **Note on selection** (a note on the exact span) and **Add to bundle**. A note being written stays on its passage when another passage is selected; the panel says so, and takes the new selection once the note is saved or its text cleared. ChatGPT selections keep the provider's message ID across its older message layout and its current prompt and answer wrappers.
- **Mounting:** everything mounts in an isolated Shadow DOM, and nothing shifts the page's layout. One capture-state signal feeds every element. When the provider's page or Polylogue changes shape, the extension fails open: the provider's page keeps working and the extension says it is degraded.

## Popup

At least 640 × 600 px, laid out from the [popup board](web/boards/extension-popup.html) and extended:
- **This conversation:** title, state in plain words, counts, reference, tags; **Capture again**, **Annotate**, **Open in Polylogue**.
- **Recent activity:** the latest captured conversations across providers with time, title and state, linked both to the provider's page and to the reader.
- **Providers:** one row per provider with its state and, for *Needs attention*, what to do.
- **Chat actions:** held turns and held new conversations awaiting the operator's approval (**Allow**, **Deny**), each card showing the turn's text with its line breaks and the name, media type and size of every file it sends first, drafted new conversations, renames, and sends in flight.
- **Imports:** provider import jobs with progress.
- Footer: **Open the web reader**, pending captures, daemon connection.

## States

Each conversation is in one of six plain states, shown in the in-page indicator, the badge and the popup:

| State | Meaning |
|---|---|
| *Safe* | captured and stored |
| *Catching up* | captures pending |
| *Needs attention* | a problem the operator can fix, named |
| *Failed* | will be retried |
| *Not saved* | the provider does not keep it (a temporary chat) |
| *Partial fidelity* | stored from a weaker route and missing structure |

A view of a conversation that has not been captured says "Not captured yet". A conversation the archive or the spool holds is shown as held; a later capture of it that failed is reported on a line under that state, never in its place. A messaging host that is installed and fails to answer is reported as Polylogue not answering, in the panel and the popup alike.

## Provider URLs

A web-chat session's provider URL, when its origin records one, is a link in the reader header, the Running row, Home's recent sessions and the popup's recent activity. A provider URL pasted anywhere resolves to the archived session through the one [reference parser](references.md#rules).

## Chat actions

A chat action is a turn the extension writes in a web chat at a user's request; the unit `chat_actions` lists them with what happened to each (`polylogue chat_actions`). Acting in web chats needs the setting `browser.actions on`; turning it off prevents new claims, attachment reads and submit grants. A granted click cannot be recalled. Reporting its outcome remains possible.
- **A turn into an existing conversation** is `send` on its web-chat session, or on a pasted conversation URL not yet archived: `polylogue @2 send 'and the same for the 2023 export'` ([session-control.md#send](session-control.md#send)). The turn is held for the operator's approval, and the extension writes and sends it once it is allowed; the session is then waiting, and appears in `polylogue waiting`. `polylogue @2 answer allow` releases it, `polylogue @2 answer deny` cancels it, and the popup's **Allow** and **Deny** do the same ([session-control.md#answer](session-control.md#answer)). The first answer wins and a late one is refused with what won. Over MCP, `answer` on a held turn is refused ([session-control.md#answer](session-control.md#answer) gives the rule). The approval is authored by whoever gives it.
- **A new conversation** is `start --in chatgpt`: `polylogue start 'Summarise the attached notes' --in chatgpt --attach notes.md`. The extension drafts it in a new conversation and leaves it there. `--model`, `--effort` and `--project` choose what the provider's menus offer; without `--model` the page keeps the model it has selected, and `--effort`, chosen in the model's menu, needs `--model` ([session-control.md#start](session-control.md#start)). A turn into an existing conversation keeps that conversation's model.
- **Submitting a new conversation.** `polylogue start 'Summarise the attached notes' --in chatgpt --attach notes.md --submit` has the extension send the drafted turn when the caller is the operator. When any other author asks for `--submit` (an agent over MCP or a shell), the new conversation is held like a turn into an existing conversation: the new web-chat session waits, and the operator's `answer allow` or the popup's **Allow** submits it (default; open operator question).
- `--attach FILE` (repeatable) attaches files to a turn or a new conversation; over MCP they are paths on the daemon's host, under the rule `import` uses for paths.
- **Preparation.** The extension claims the oldest queued action with `internal chat claim`. The claim request ID names this attempt, even when the same profile takes a later claim. Attachment reads and reports must match the claim, machine and authenticated caller. The extension prepares files, model, effort, project and composer in one document. It can renew while preparing. A draft stops here. A failed preparation records the reason, including provider warnings. An expired preparation returns to the queue.
- **Permission to click.** The extension verifies the provider account again after preparation. The writer checks the current `browser.actions` setting, consent and live claim in the transaction recording `begin_submit`. Only its fresh grant permits a single click in the prepared tab and document. A lost or replayed response grants nothing. Expiry after this point releases the worker and leaves `outcome_unknown`. No restart repeats the click.
- **Evidence.** The ordinary ChatGPT adapter reads the conversation before the click. Confirmation requires the same account, conversation and project, and a new user turn with the requested normalized text. A single newly shown message ID can identify the turn. When the provider refuses the baseline, that ID is mandatory and the evidence marks the baseline incomplete. Ambiguous matches stay unknown. The extension stores the matching provider response once through the capture outbox. Its confirmation travels with that observation until the host acknowledges the exact frame and the writer records the turn. A late report from the original generation can establish `submitted` after expiry or restart. An unconfirmed tab stays open. This is trusted extension evidence. It can precede archive indexing and cannot establish sole causation if another actor sends identical text concurrently. The provider's reply is captured separately.
- **Host operations.** The extension uses `internal chat report` for typed updates, `internal chat attachment` for files and `internal chat answer` for the popup's Allow or Deny. The last uses the same operator decision as `answer allow|deny`. These operations are hidden from help and completion ([interfaces.md](interfaces.md#operation-table)).
- The contract is the same for every provider the extension can act on. Each provider's availability is declared by the extension, and an unsupported provider is refused with that reason.

## Authorship from the extension

Acts made in the extension's own UI (a selection note, allowing or denying a held turn, capture now) are authored `operator` with `via: extension`. Acts the extension performs for a request (a turn sent or drafted in a web chat, a rename, a provider import) carry the requester's author from the request record. The rules for computing authors are [annotations.md](annotations.md#authorship).
