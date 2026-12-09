# Sessions

The parsed model every other area reads: sessions and what identifies them, messages and blocks, names and references, message authorship, times and their quality, links between sessions, compaction boundaries, attachments, pastes, sidecars, one conversation arriving by several routes, and logical sessions. How these rows are produced from stored bytes is in [archive.md](archive.md#parsing); how they are read and rendered is in [reading.md](reading.md) and [transcripts.md](transcripts.md). Authorship of the user's own records (notes, tags, judgments) is a different thing, in [annotations.md](annotations.md#authorship).

## Sessions

- **A message ID is `origin:native`** with the source's own ID where it gives one, otherwise a content ID ([archive.md](archive.md#parses)); authored records name messages by these IDs, so an unchanged message keeps its notes through a rewrite (for repeated equal messages, see the numbering rule there).
- **A session ID is `origin:native`**, with qualifiers for sub-sessions and installs (a Claude subagent, a sidechain, a Hermes profile); a Hermes profile is spelled `<native>@profile-<name>` ([capture.md](capture.md#live-origins)).
- **An OpenAI chat export without a provider session ID** uses the content address of the complete export, so an exact copy names the same session at any location.
- **A session is everything that states its ID.** A parser states a session by the ID it forms from the record; any number of inputs, on any routes, may state the same ID, and their rows are one session ([One conversation through several routes](#one-conversation-through-several-routes)). An input's location never names a session. A session exists for as long as some parse states it.
- **A session may have other names.** A session can record further IDs as its *aliases*: each Drive revision of an AI Studio prompt records the content ID that a downloaded copy of that revision would carry. An ID that exactly one session records as an alias names that session; an ID that no session or more than one session records names itself. Which it is, is decided from the alias rows present each time the sessions are composed, so a Drive prompt that arrives before or after its copies, or a second prompt that later records the same name, gives the rows a build from the same inputs gives. A content-named message of an aliased session takes the session's own ID in its name, and a reference by an alias resolves to the session it names. A parent, a call or the message an event follows that is named by the alias is renamed with it in the rows shown in that session, which are the alias's own rows and the session's. A row of any other session names it as its source did, whichever session records the alias; a message that another session states under an ID of the alias likewise keeps that ID and its session.
- **Session kinds:** `main`, `subagent`, `sidechain`, including the older Claude sidechain layout. An older-layout Claude Code sidechain is named `<main>~side-<uuid>` using its first record's UUID. A sidechain's first record has no parent; each later record names the one before it in `parentUuid`. The parser keeps one latest-record UUID per sidechain in the file version and moves that entry as records arrive, including when sidechains interleave. A record whose parent is not a sidechain's latest record starts a separate sidechain at that record (a record without a UUID uses its content hash).
- **A pasted session ID or provider URL resolves to the archived session** in every surface, hooks included, through the one reference parser ([references.md](references.md#rules)).
- **Documents.** Text that is not a conversation (memory files, plans, workflow scripts, brain artifacts, shell snapshots) is a document, versioned like any parsed row and attached to its session where it has one.

## Messages

- **A message is stored once, in the session that originated it.** A child that the provider wrote with a copy of its parent's prefix stores only its own messages. Transcript reads and stored message selections assemble the same copied members in the same order. Copied-prefix observations keep the copied messages and their source order independently of provider relationships ([Session links](#session-links)); copies are recognized from the child's own records.
- **Order.** A session's messages read in source-time order across inputs and in source position within one input. Each chain's parse gives a message an *order time* where the chain first states it: the latest source time among that message and the messages the chain stated before it in the same session. Order times therefore never decrease along a chain, a message without a time stays right after the message before it, and parsing a chain in one step or in many gives the same order times. A record that restates its whole conversation (a capture frame, an export item that repeats its conversation) starts again from its own first message, and the messages it restates take their order times from it. A message is placed by the earliest (order time, input, position in that input) among the inputs' parses of it that have an order time, so it stays before what follows it in each of its inputs, and a parse without one never pulls it to the start; a message with no time in or before it in any of its parses comes at the session's start, in its input's order. Messages of different inputs at the same order time are ordered by a digest of each input's ID (the first sixteen bytes of its BLAKE3 hash), which can put a turn before the turn that precedes it in another input only when their times are equal. The message ID breaks a remaining tie. Placement is a function of the parses and never of arrival order.
- **Branches.** Messages carry their parent message by the name the source gave it ([Names and references](#names-and-references)), which gives the branch tree; the active path comes from the provider's marked leaf, walked to the root through each parent's row in whichever session shows it: a message that two conversations state is stored in one of them, and the other conversation's path runs through it. Only the session's own messages are marked, and a change to a row the walk passed through outside the session walks it again. An unknown path is NULL and is never collapsed into "off the path".
- **Blocks.** A message is a sequence of blocks: text, thinking, tool calls and results, attachments, and the special output parts providers produce (artifacts, canvas, projects, citations), which are parsed as blocks and documents of their message rather than left as kept attributes.
- Codex rollout code parts are readable as message text. A language supplied by the source is recorded for its block.
- **Thinking** keeps its text, or its encrypted or redacted state, and its word count.
- **Tool calls and results are paired by the stored call and result relation**, never by serialization order. A tool call records its action (the origin's tool mapped to a closed set), target, input, exit code, outcome (`ok`, `error`, or `unknown` with a reason; `pending` is computed at read) and the time of its result. A duration the source reports is stored separately from the difference between the call and result times.

## Names and references

A row refers to another thing by the name its source used, and the name is joined to the thing afterwards. Nothing is written into a row because the thing it names arrived.

- **Within a chain.** Some names only make sense inside one file: the key that ties the records of one response together, the number that tells equal content-named messages apart. They are settled when the chain's parse is formed, from that chain's records alone.
- **Within a session.** A parent, a tool call and the message an event follows are joined when the session is composed, from the rows of every input that carries it. A record that is not a message but stands in a chain of parents yields an *alias row* (this name stands for that one); a parent named through aliases is the nearest message the aliases lead to. An alias or a parent that another input supplies resolves the same whichever input arrived first.
- **ChatGPT mapping nodes.** A message takes its provider message ID, or the mapping key if the ID is absent. When several nodes share an ID in one conversation, each name also carries its mapping key. Parent links, the active leaf, and tool calls and results use the corresponding node's name.
- **Across sessions.** The ends of a link, a branch point and a spawning call are kept as IDs and joined when read.
- **A name whose thing is absent is unresolved, and says so.** It is never dropped, never guessed and never pointed at something similar. When the thing arrives, from any input in any order, the name resolves.

## Message authorship

Who wrote a message is separate from its role, in two closed sets and no third field:

| Column | Values |
|---|---|
| `written_by` | `human` (the user), `model`, `harness`, `tool` (rows that only carry tool results), `unknown` |
| `prompt_kind` (user-role rows; `harness` also marks runtime notices carried under another role) | `prose`, `command` (a slash command, shell escape or memory line), `injected_context` (hook output, skill text, a delivered brief), `compaction_summary`, `harness` (other text the harness wrote: tool results, interruption notices, local command output), `model` (a prompt a model wrote, such as a delegated task) |

- The user role is not the human: harnesses and models write user-role rows too, and the two columns say which. `human` means a person submitted the message; text an agent or the harness composed carries that writer, also when it arrives as a user turn. A human prompt and a typed command are counted apart.
- **What the source records decides first, and text never overrides it.** A turn the harness records as a person's (Claude Code's `origin.kind: human`, or in versions without it a `promptSource` of `typed` or `queued`; a Codex item holding the person's text or image, `user.text` or `user.image` among its `content_item_kinds`) is that person's whatever it opens with. Pasted and quoted material inside it is part of their message: a notice, a reminder, a prompt written for an agent, another session's message, a note a side agent offered and the person submitted with or without a reply under it. A message a person types into a running subagent is theirs, also in the wrapper that delivers it. A writer the source names otherwise is that writer: `peer` and `coordinator` (another agent's message) are model prompts; task notifications and plugins are the harness's; a Codex item of other parts only (goal context, instructions, notices) is the harness's.
- **Where the source records no writer, the harness's own wrapper decides.** In Claude Code versions that name none, a message from another session (`Another Claude session sent a message:`) or a teammate (`<teammate-message`) and the prompt an accepted plan starts its session with (a record carrying `planContent`) are model prompts; the team's own notices (`teammate_id="system"`), a shell escape's output (`<bash-stdout>`), agent notifications and the `(no content)` placeholder are the harness's; the continuation summary of versions before `isCompactSummary` is a compaction summary. In Codex versions without part kinds, goal context (`<goal_context>`), hook prompts, app page notices and the harness's `Warning:` lines about open processes and `apply_patch` are the harness's. A prompt of such a version that a person typed after quoting one of these at its very start is read as the wrapper's; nothing in those records tells the two apart.
- A subagent's prompts are the delegating agent's: in Claude Code the opening prompt of a sidechain and every prompt in a subagent's own file (its delegated prompt, a fork's boilerplate and directive, the first prompt after copied history, later messages from the agent that started it), and in Codex every prompt of a spawned thread, are model prompts unless the source names another writer. Records copied from the parent keep the parent's writer.
- A prompt a program supplied has an unknown writer (`written_by: unknown`, no `prompt_kind`): a Codex thread started without a terminal (`codex exec`) and a Claude Code prompt sent through the SDK may relay a person's words or another agent's, and the records do not say which. Claude Code shows such a prompt by `promptSource: sdk`, and in versions without it by an `sdk` entry point. Before that, the prompt a session was started with (a run without a terminal, or a prompt given on the command line) is the one queued at the head of its file, and only that prompt is unknown: what follows in the session, and a first prompt whose record names the terminal as its entry point, is the person's.
- A Claude Code `#` memory note is one line; a longer prompt that opens with a Markdown heading is prose.
- An `injected_context` row carries the delivery reference when its text matches a recorded delivery ([agent-context.md#deliveries](agent-context.md#deliveries)).
- There is no third authorship field; the two columns above are the whole model.

## Times

- **Every time Polylogue reads is stored with its quality:** `at`, `at_quality`, `at_precision`, and `at_until` when the precision is a bound.
- `at_quality` uses the same closed set as Sinex: `intrinsic` (the source recorded the time of the thing), `captured` (Polylogue saw it live and took the time at capture), `file_mtime` (only a file's modification time is known), `operator` (stated by the user), `unknown`.
- `at_precision` is `instant` through `year`, or `bounded` with `at_until`.
- Provider and commit times are `intrinsic`. Drive and ZIP member times are `file_mtime` (Drive bounded by revision, ZIP to the second). An offset-less local time is `intrinsic` with the zone it was read in recorded. A time the source does not give is `unknown`, with no instant: nothing is placed at 1970, at midnight or at import time.
- A file's modification time is never presented as a message's own time. Queries treat coarse and estimated times by the shared coarse-times rule ([query.md](query.md#times)).
- The index and every `polylogue.*` record sent to Sinex carry all three fields.

## Session links

Links between sessions come only from explicit markers in the sources, in one closed set of kinds; text similarity never creates a link.

| `kind` | Meaning | Typical evidence |
|---|---|---|
| `spawn` | a subagent or delegated session started by a call in the parent | Claude Task or Agent `toolUseID` and the subagent file; Codex `agent_path`; Grok subagent files; the calling session a direct API run records |
| `fork` | a session sharing its parent's prefix up to a branch point | Claude `--fork-session`; Codex fork records |
| `continuation` | the same work continued in a new session after the parent's context was compacted or exhausted | the provider's continuation marker |
| `resume` | a provider resume of an earlier session in a new session | Claude `resumeSessionId`; Codex resume records |
| `reference` | a relationship the provider did not make, with `reason`: `briefing` (a delivery's recipient), `send` (a session resumed by a sent message) or `mention` (a pasted ID or URL in a message) | delivery rows, the reference parser |

- **`copies_prefix`** is a separate boolean: whether the child's file holds copies of the parent's messages. It never decides the kind. A copied-prefix observation creates no relationship on its own; it contributes this fact when an explicit relationship is recorded, whichever arrives first. The copied messages remain readable even when there is no provider relationship. Claude Code's `forkedFrom` records belong to the named parent session under the named `messageUuid`. Portable readings stream each copied message's child, original source reading and order with that message, so importing a parent's later messages never extends the child's copied history.
- **`branch_point`** names the parent message the child continues from; **`spawning_call`** names the parent's call block for a `spawn`. In older Claude Code files, an `isSidechain` spawn names a call when the sidechain opens with a user record containing the prompt of exactly one open `Task` call in the main session. A `tool_result` closes its call.
- Only a Codex fork (`forked_from_id`) starts from copied history. A thread spawned without one holds its own records from its first, whatever history ordinal its header carries, and they stay in its session. A Codex fork header states the relationship immediately. If a compaction before the child's own messages supplies identified parent history, its last identified message locates that relationship. A rollout with an explicit copied-history boundary uses the end of that prefix.
- **`retry_of`** (a later attempt at the same delegated task) and **`result_use`** (`returned`, `referenced` or `unknown`: how the parent used the child's result) come from recorded structure only.
- **Evidence** names the field path that produced each link. When several sources contribute the same relation, the exported evidence is their lexicographically first field path. The relation keeps every source contribution and chooses its shown source by input ID and chain among statements that agree with it. Statements of one parent, child, kind and `reason` whose branch point and spawning call agree, or leave one unstated, are one relation. A branch point or spawning call recorded with different values gives one relation for each. When both differ, every statement stands except one another statement completes. These relations are resolved when the links are written, and every reader reads them as rows. A source that repeats one relation in many records (Codex reports each subagent activity) states it once.
- A delivery creates a `reference` link with `reason: briefing`, never a provider link.
- **Pending links.** A link names its ends by their session IDs. An end that is not in the archive reads as unresolved and resolves when it arrives, whatever the arrival order, without the link being rewritten ([Names and references](#names-and-references)). Cycles and conflicting parents are reported at read, never resolved by choosing one link.
- Claude `agent-acompact-*` files are two different things. A file restating the main session and ending in a summary is a compaction of the main session ([Compaction boundaries](#compaction-boundaries)), and its file is a sidecar of that session. A Task subagent's own compaction is a `spawn` child with `copies_prefix = false`. Explicit markers of the session a file belongs to and recorded native message identities distinguish them; message counts alone do not establish that session. When the available markers do not establish it, the parse reports the session as unknown, with its reason.

## Compaction boundaries

A compaction is a discontinuity in the model's context, not a special kind of content.

- **The summary is a message** at the boundary, with `written_by: harness` and `prompt_kind: compaction_summary`. It is searchable, embedded like other prose, and counted once.
- **The boundary is an event linked to that message.** It records the tokens before and after (as reported), the trigger (`manual`, `auto`, or the harness's own value), the range of messages it evicted and what it kept. Codex `replacement_history` stays in this event and is not turned into messages.
- Encodings mapped onto it: Claude Code inline `isCompactSummary` records (with the `compact_boundary` record before them, whose event names the summary message), main-session `agent-acompact` compaction files, Codex `compacted` records, claude.ai inline summaries. A Claude Code `summary` line holding only its text titles its session and is not a compaction; one carrying a `message` is a compaction file's summary. Providers without compaction (ChatGPT, Gemini, Antigravity) have none.
- **Microcompaction** (named tool results removed from the context) is an event naming the removed results.
- Messages before the boundary stay stored and readable; they are no longer in the model's context. Composing the context as the model saw it at a message is a read ([transcripts.md](transcripts.md#the-context-view)).

## Attachments

An attachment is a stored entity, not a flag on a block:

| Field | Values |
|---|---|
| `message`, `block`, `position` | where in the conversation it appeared |
| `supplied_by` | `operator` (an upload), `model` (a file the model produced for the user), `tool` (media a tool returned), `unknown` |
| `name`, `media_type`, `size` | as recorded |
| `availability` | `present` (bytes stored, hash matches), `unfetched`, `failed` (with the reason), `unavailable_at_source` |
| `blob` | the bytes' hash, when present |
| `source_ref` | the provider's file ID, Drive ID, path or URL |

- **"Preserved" means stored bytes whose hash matches.** Anything else states its availability.
- Malformed inline bytes or an invalid blob hash give the attachment a failure reason. The source record and its other blocks remain readable.
- Who supplied a file matters: an upload and a file the model generated for download are different things.
- **Every route delivers the bytes** when the source has them:

  | Origin | Source of the bytes |
  |---|---|
  | ChatGPT export | `.dat` and named members, by file ID and the export's name maps; sandbox links through a resolver ported from Python Polylogue; generated-image metadata |
  | ChatGPT, claude.ai, Grok, Gemini and AI Studio pages | bytes the extension fetched ([extension.md](extension.md#live-capture)) |
  | claude.ai export | `extracted_content` as a document (the export has no bytes); bytes from captures |
  | AI Studio | inline base64, [attachments observed with a current Drive prompt](capture.md#ai-studio-attachments-from-drive), and [verified attachment members of the original Takeout](capture.md#ai-studio-attachments-in-a-takeout) |
  | Claude Code | inline base64 images, `tool_result` media, `paste-cache` |
  | Codex | inline `data:` images; `local_images` files, read when the rollout line is observed, because they are screenshots in paths that disappear. This is the one read outside a root, limited to paths a parsed record names; a missing file is `unavailable_at_source` |
  | Hermes | `pastes/`, `image_cache/` |

- In a Claude.ai export, the conversation’s `name` supplies its title when present and nonempty. An empty name leaves the normal title fallback in effect. Each nonempty `attachments[].extracted_content` is a document that records its conversation, source message position, and attachment position. The original file remains listed on the message.
- In a ChatGPT export, an attachment is matched to the stored export members by the native file ID and the export's naming and library sidecars; a file ID can match without a name, and several distinct matching files stay separate matches.
- A ChatGPT answer that links a file the code interpreter wrote (`sandbox:/mnt/data/report.md`) holds a file block for each linked file, in the order first linked: named by the path's last part, with the link as its URL and the message and link as its source ID, because the provider's download takes both. A link to a directory names no file. Live capture fetches the bytes while the sandbox lasts ([extension.md](extension.md#live-capture)). The file of a sandbox that expired before capture fetched it, or of an answer only an export holds, has no bytes and stays `unfetched`.
- `polylogue attachment:<message>#<n> read --to FILE` works for every origin and writes the exact bytes for any caller, through a temporary file that replaces `FILE` only once the length and hash agree ([reading.md](reading.md#attachments)).

## Pastes

- Paste spans come from transcript markers, `history.jsonl` `pastedContents` (exact text or a hash only), `UserPromptSubmit` hook payloads, and `paste-cache/*.txt` bodies for hash-only references. They are never found by pattern-matching text.
- Each span has a boundary state: `exact`, `projected`, `whole_message_fallback` or `hash_only`.
- Polylogue owns the span; in primary mode Sinex owns the join between a clipboard event and a paste.

## Sidecars and linked materials

- **A sidecar is read into its session, never as a session:** `.meta.json` files, tool-result overflow files, Gemini tool outputs, Grok terminal logs, workflow journals, compaction files.
- **Linked materials.** Every URL a conversation cites or an agent produces is recorded as a material observation of its message. Provider-hosted files (download links, sandbox outputs, file previews) are fetched at capture as attachments. Web pages a conversation cites are fetched too, because cited pages disappear; a setting turns this off. Every fetch goes through a guard that refuses private and loopback addresses and unsafe redirects.

## One conversation through several routes

A conversation can arrive as a live file, a browser capture, an export, a Drive revision, a Takeout and an imported old copy. This redundancy is deliberate. All routes arrive as `<origin>:<native id>` and are one session; every route's parse is stored, and the message shown is composed field by field.

A route is one of `live` (the tool's own file or database), `capture` (the provider's data for one conversation, fetched as it is shown: the extension's capture of the page's data, a Drive revision), `recorded` (Polylogue's own hook, process and collector records), `export` (a provider export), `copy` (an imported tool file, a bundle) and `page_text` (text read from the page). Each origin declares the route of its inputs; an input brought in with `import` is an `export` when the origin is an export and a `copy` otherwise. The message shown is a function of each input's parse of it and of nothing else: an input's parse of a message is that of the newest of its chains whose parse holds it ([archive.md](archive.md#parses)). It is composed in **field groups** taken together from one parse: content (role, prompt kind, blocks and the provider fields indexed by block), time, model, usage (tokens, reported cost and duration), stop reason, parent and production.

A shown message combines only what the parses state alike: **a field group other than content is taken from another parse only when that parse holds the same blocks as the parse supplying the content, or no blocks at all.** A parse of other text lends the shown message nothing, so its model, usage, stop reason or production never sit beside text they were not recorded with, and a stop reason marks a text finished only when it was recorded with that text. The parent is a fact of the conversation rather than of one parse's blocks, so it follows its own rule: it comes from any parse that states the message in the shown session, whatever its blocks (two exports of one conversation taken on different dates differ in their blocks when the export format gained keys, not in the turn a message answers), and from a parse in another session only when that parse holds the same blocks and the parent resolves in a session that states the message (the lending parse's own session states the parent), so a path that runs through the message's row from that session finds the message before it. A ChatGPT conversation branched into a new chat restates the history before the branch under the same IDs: the message is stored once, in one of the chats, and the parent it is lent is the one both chats share. When the branched chat holds the message without the message before it, the lent parent leads its tree back into the conversation it branched from, which is where the message came from.

1. A field group present in one parse and absent in another is taken from where it is present. The content group comes first from a parse whose own chain records the session as a work session (any kind but a compaction file), when one exists.
2. Then a parse from a main session wins over a sidechain's copy of the message.
3. For the content group, a parse not known to be in progress wins next, whatever its route: a capture cut off while the response was still being written does not supply the text while a finished parse of the message exists. A parse is in progress only where its route can say so and says so: its origin records a stop reason when a response ends (Claude Code, claude.ai, AI Studio, Hermes), the route carries it, and the message has none. Page text and exports record no stop reasons (a claude.ai export gives no assistant message one), so their finish state is unknown, and unknown ranks with finished.
4. Where several parses have the group, the **route precedence for that group** decides: `live`, `capture`, `recorded`, `export`, `copy`, then `page_text` for every group. For example, message text comes from the provider's data over the export over a page scrape, and provider timestamps from an export of the same text when the capture has none. One table serves every origin today; an origin whose routes call for another order declares its own.
5. Between two exports of the same rank, the newer one wins: the one whose export states the newer message time overall, kept with its parse (an export delivers its conversations newest first, so that time is settled before any of its conversations is composed). Two exports of one conversation are two readings of it, and the newer holds what the provider added since (citations, file entries); preferring the older by a hash would let it supply the content while the turn's parent lives in the newer one. Other routes are not ranked by recency: two live files stating one message are an original and a copy.
6. The last tie-break is the content hash, so the result never depends on arrival order or recency of arrival. Between parses with identical content, the main route is the one whose input ID sorts first; nothing shown depends on it.

The single exception: **the model and the stop reason may come from a finished parse of the same message in the same session whose text blocks are the content parse's text blocks, whatever its other blocks.** A claude.ai message ID is generated once for one response, and its export and its browser capture render tool and file blocks differently while the text is the same, so the capture's model and stop reason are facts of that message. A parse whose text is shorter or other never gives a stop reason: a reply taken while it was still being written, or another rendering of other text, cannot mark the shown text finished.

A message reads as in progress only while no parse of it says it finished: a finished parse whose blocks differ (a compaction copy in another session holding the whole message beside a one-block partial record in the main session) lends no stop reason, but the message did finish, and the messages after it in the session say so.

- The parse that supplies the content is the message's **main route**: its version is the stored parse. The shown row points to that parse by input, chain and stated message ID. It stores a separate ID only when the parse names the message differently, and the byte range belongs to the parse. Messages a session holds through several routes are ordered by their source times ([Messages](#messages)). The composition records, for each other field group, the input and chain it came from (`message_route`), when that is not the main route.
- The session rows of a session are computed from its parses whenever one of them changes, never adjusted by the difference a step made ([architecture.md](architecture.md#composition)). A change that leaves a message's composition as it was leaves its rows and every cursor into them as they were.
- A message stated under several sessions belongs to the session of the parse that supplies its content; within one input, the parse is that of the chain's first statement (the last, for a chain whose records restate whole conversations). Parses of one version that each hold some of its blocks (a sparse export) together supply every block any of them holds.
- Documents show the newest source time, then route precedence, then the content hash. Events and links show their parse by route precedence, then value hash; a link's evidence and copied-prefix observation merge over parses of the same recorded coordinates. Conflicting coordinates remain distinct statements.
- **Routes without shared turn IDs** (a Gemini page capture and a Takeout of the same conversation) are matched by the repeated-turn rule; the matched message names the shown one (`duplicate_of`). That rule and its validity evidence are in [measures.md](measures.md#session-structure).
- **A capture read from the page** rather than the provider's data is marked *partial fidelity* (the `page_text` route) and is outranked by any other route for every field; it supplies only what no other parse has.

## Logical sessions

The **logical session** is the default unit of work: the root of a tree of `spawn`, `fork`, `continuation` and `resume` links, so one piece of work spread over subagents, forks, compactions and resumes reads as one thing. `reference` links never join it.

- Listings, counts and measures show logical sessions, each expandable into its physical sessions; `physical:true` lists sessions one by one ([query.md](query.md#units-and-fields)).
- References always name physical sessions exactly.
- The stored root and depth are a derived product ([measures.md](measures.md#catalog)). Structural ancestry uses every explicit non-reference relation. Missing parents, conflicting parent identities and cycles produce typed unresolved results, with no chosen parent or cycle root. Copying content alone never changes the logical root.
