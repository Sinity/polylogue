# Search

Search matches sessions, messages and annotations by their words, by fragments of text, and by meaning. It is part of the query language, not a separate tool: a single plain word on the command line is a search, a text term is one more condition, `similar:` is a ranking, and the brief of a search is a plain query the daemon builds. This page owns the plain word, full-text and substring search, hits and ranking, the search plans, counts, index maintenance, semantic ranking and `embed`, fusion, and the lists the brief of a search fuses.

The language, units, defaults, paging and replies are in [query.md](query.md); `related:` rankings derived from sessions are in [measures.md](measures.md); the web search view is in [web-views.md](web-views.md#search-searchq).

The search index has no legitimately incomplete state: it follows the archive, and texts not yet searchable appear in the reply's `missing` list with a degraded outcome, never as a different reply.

## The plain word

A single plain word as the first argument of a line is a search for that word ([interfaces.md](interfaces.md#the-first-word), rule 9): `polylogue chrono` searches prose, tool input and tool output for "chrono", each as [Terms](#terms) describes, and ranks the sessions by relevance fused with recency ([Fusion](#fusion)). The footer says `searched the word "chrono"` and names the ranking; `--explain` and the reply's `read_as` show the query it ran. A plain word is a selection like any other, so verbs follow it: `polylogue chrono read` reads the first match starting at its first hit, and `polylogue chrono brief` is the brief of that search ([Recall](#recall)). When pages match the word, one line above the hits names them with the line that lists them: `2 pages mention "chrono": polylogue 'pages where "chrono"'` ([pages.md](pages.md#finding-pages)).

Command, verb and unit names and saved query names are not searched as plain words. Searching for one takes inner quotes, which make it a phrase term in a query: `polylogue '"status"'` searches prose for the word "status".

## Terms

- A bare word or `"phrase"` in a query matches prose: text blocks written by a person or a model, text whose author is unknown, and compaction summaries. Other harness prompts are excluded. Several words must all occur in the same message; `word*` is a prefix; there is no stemming.
- `thinking:"…"` searches thinking blocks; `output:"…"` searches tool output (tool results and the bodies of Write, Edit and `apply_patch`). Several `output:` terms joined by AND must all occur in one tool output, and several `thinking:` terms in one thinking block: each index is searched once for all of its terms, as it is for several words. That holds however the conjunction is written: in any order, in parentheses, or with part of it in a `| where` stage. Words inside `annotations where …` search annotation values; in `documents`, document text.
- Compaction summaries are messages ([sessions.md](sessions.md#compaction-boundaries)) and are searched like prose.
- `command ~ "…"` and `path ~ "…"` are substring matches through a trigram index on tool calls (three characters or more; shorter values scan within the other conditions); `input ~ "…"` narrows calls already selected.
- `text ~ "…"` is a substring match on prose, through a trigram index over prose texts, for fragments a word tokenizer destroys (`7/10`, `v2.3.1`, `C++`, `--no-verify`). It filters; it does not rank.
- **Tokenization** folds case and diacritics, and folds letters with a stroke through one shared function (`ł→l`, `ø→o`, `đ→d`, `ħ→h`, `ı→i`, `ß→ss`). Anything that is not a letter, a digit or a private-use character splits words.

## Hits and ranking

- Text is stored once per distinct content. A hit expands to every block using that text; then the defaults and the rest of the query apply. A subagent's hit makes its logical session match and names the subagent (`via: subagent`).
- Session rows of a text query carry `hits: [{message, session, via, written_by, at, snippet, marks}]`: the best `hits_per_row` (default 3) plus `more_hits`. `snippet` is about 12 words around the first match (a phrase matches where its words follow one another, folded as the index folds them), shown as stored and cut to at most 400 characters, ellipses included (a word longer than that is cut itself); `marks` are character offsets of the matched words.
- When a term matches fewer than three prose messages, `notes` give counts and runnable queries for the same words in commands, tool output and thinking (`also in 14 tool commands: tool_calls where command ~ "nextest --partition"`).
- Every other condition restricts first; ranking orders only the survivors. The words that rank are the top-level prose words when the query has any, else its top-level `output:` terms; words under OR or NOT, `thinking:` and substring terms filter without ranking. Relevance is bm25 with no column weights; a session ranks by its best message; ties go to the more recent message, then identity. Relevance is the default order when a term that ranks is present (a top-level prose word, else a top-level `output:` term); a query whose words are all under OR or NOT is ordered by recency; `sort by` replaces it. A plain word is the exception: it fuses this relevance order with recency ([Fusion](#fusion)). The chosen source also supplies the snippet when it searches the same terms; a different snippet term set selects its own best source.

## The search leg

The compiler emits the non-text conditions as a filter plan plus a **search leg** (index, match expression, whether rank and order are needed). A word matching at most 256 block occurrences uses the index directly. For larger index legs, the store chooses among three plans:

- **scope drives** when the non-text scope has at most 256 text blocks, or at most 4,096 and 8 times its block count is below the word's block occurrences. A larger scope never drives: its plan reads every one of its blocks, while the index stops at a full page;
- **the index drives** otherwise: rank inside the index, filter by scope in rank order, and fetch rank batches of doubling size until the page is full, reading ties through;
- **recency drives** for a search under a sort with a frequent word: walk the candidate rows in the sort's order (newest first is the common one), checking each text.

All three return the same rows in the same order. Rows are joined to blocks, messages and sessions only for the page and what fills it. The index prefix is combined into each parent row's best score before the cursor applies, so weaker later hits cannot reintroduce an earlier row. Prefix aggregation uses bounded temporary storage; cursors carry only order values.

For this cost decision, the word's frequency counts block occurrences before the non-text scope, including every block that shares an indexed text. The full-text vocabulary counts distinct stored texts; it can make a body repeated across thousands of messages look rare and underestimate expansion work. Occurrences are counted in the index on block texts alone, without reading a block or message row, so the count includes the few blocks the search will not use and the probe stays cheaper than either plan. The store first checks for a rare index leg, so deciding a cheap search does not require walking a large scope with few eligible blocks. Otherwise it probes scope blocks and matching block occurrences together, stopping as soon as the 256-block, 8-to-one or 4,096-block comparison is decided: the probe reads at most 4,096 scope blocks and eight times as many occurrences, whatever the archive holds. The probe stores no prefix and changes only the physical plan.

When scope drives a batch of snippets, eligible block identities are computed and stored once for the text probes and source selection. The planning probe streams those identities so deciding the plan does not first read the whole scope.

Time bounds on the whole search scope use the same indexed ranges as the answer. Predicates inside `OR` and `NOT` keep their three-valued semantics.

For a frequent word under a sort of sessions or messages, candidate parent rows stream in the requested order. Bounded current batches use the same scoped best-source selection. Reading continues until the page fills or the candidates end; a batch size never limits the reply. Shared descendants cannot return a parent row outside the current batch or repeat one from an earlier batch. Only the returned order values enter the continuation.

## Counts

`count` is the exact number of matching rows, computed after the page, snippets, attachments and requested explanations by a separate count plan in the same read transaction, and cached by the bound question and read position. Continuations reuse a count from that position. A cache miss or a changed read position runs the exact count again. A request with a deadline leaves time to send the prepared page. If the count is still pending, the page returns with `count: null` and a runnable query in `notes` that lifts the deadline. The worker checks cancellation when its current database read returns. A count is never estimated.

Counting rows applies the query's filters and transform selections without evaluating presentation fields or the final order. Fusion counts the union of selected keys; a list that only changes order adds no members. Ranking still runs when a selection such as `limit` depends on it, and missing semantic similarities are counted over the same selected rows. The reply reports missing similarities when its own rows have semantic ranking; a `similar:` used only in a union or fuse operand does not enable that diagnostic. Overlapping operands count each selected identity once, and a later operand cannot fill the first supplying operand’s unknown similarity.

## Index maintenance

- **One entry for each distinct searchable text**, keyed by the text's key in this index ([archive.md](archive.md#text)). A text enters a full-text index when the first block of that kind that holds it is written and leaves with the last, as part of the write path, not a command: the index's own schema keeps membership and the trigram index on tool calls with the session rows, so composition writes the session rows and nothing else. When the search group is recomputed ([architecture.md](architecture.md)), every text's membership is set again from the blocks in one statement, every member is queued for its entry, the trigram index is rebuilt and the alternates' search text is taken again; the search thread then writes the entries through the same queue.
- **Full text lives in files beside the index, and how many is not observable.** The entries are held in several files under `search/<id>/` beside the selected index catalog, split by text key; `<id>` is named in the index and commits with it. A search runs over all of them and ranks with the statistics of the whole corpus (rows, tokens, and the rows holding each phrase, summed over the files), so its results and their order are those of a single index over the same texts, however many files there are and however the texts are spread among them. Ties in rank are broken by natural keys.
- **Entries follow the index through one queue.** The transaction that adds or removes a text queues the change to its entries; the search thread prepares the entries, and the writer applies them to the files. Summaries and capture continue while search drains its queue. A hit is joined to the text's row and blocks, so it cannot show a missing or removed text even when search lags. A derived flush and a successful idle run wait for search work queued at their completion boundary. A later commit can supersede work from that boundary and leave its replacement pending. Replies say when search text is pending ([reading.md](reading.md#paging-and-budgets)).
- **Ranking does not depend on history.** Statistics count the texts present and nothing else: a removed text's entry leaves with it, so the same archive gives the same ranking however its index was filled.

## Semantic ranking

`similar:` orders a query's rows by meaning, using embeddings. It ranks rows rather than filtering them.

### Forms and meaning

- `similar:"text"` ranks by similarity to a text and needs a vector for that text. The vector of each quoted text is asked for before the request takes a reader, so waiting for the provider holds no reader slot; concurrent reads of one text share one provider call, and the returned vector is stored, so later reads, after a restart too, use the stored vector. `similar:REF` (a session, message or annotation reference) ranks by a stored item's vector and needs no provider call; the seed itself is excluded.
- `similar:` ranks the whole query and appears once, among the top-level AND terms; anywhere else it is `invalid_query`.
- **A ranking, never a filter.** Conditions select; `similar:` orders the selection. Vectors are scanned exactly over the selected rows, with no approximate index and no global top-K cut-off.
- **Grain:** a message ranks by its vector, a block by its message's, a session by its best message (subagents included), an annotation by its own.
- Rows without a vector are never dropped: they follow the ranked rows, unranked, counted in `unknown.similar`; `count` stays exact.
- A reply that needs only membership (`| agg count`, `| group by …`) computes no similarity and makes no call; after a ranked selection (`| limit`), the ranking is computed.
- `related:REF` is a different ranking, derived from session structure ([measures.md](measures.md)); `fuse` combines the two.

### Unavailable semantic ranking

With `embed.provider off`, a query ranked only by `similar:` is refused with `embeddings_off`: "semantic search is off; enable it with `polylogue set embed.provider local`". Returning every session would give the query text an apparent match it never established. When no row has a semantic score, a hybrid keeps its text relevance scores and their tie order. With embeddings off it says "rows are ranked by text relevance alone" after the reason.

An unreadable embeddings store, invalid embedding configuration, a space with no stored vectors, model calls off, spending limits that admit no request and a failed provider each have their own typed reason and sentence. Listings and readings use the same reason. When embeddings are configured but ranking cannot run, the reply is degraded: text relevance ranks a hybrid query alone; otherwise rows are ordered by time and marked unranked. A space with no stored vectors names `polylogue embed`; an unreadable store includes its error. A deadline or cancellation remains the read's timeout or cancellation, including the stage `vector wait` when waiting for another request's vectors.

### Model calls

- Model calls are off by default; `polylogue set embed.calls on` turns them on. It is the operator's one authorization: from then on the daemon embeds prose that has no vector ([What is embedded](#what-is-embedded)) and new `similar:` texts, within the spending limits below. The provider and model (`embed.provider`, `embed.model`) name the space that ranks either way.
- **With calls off,** `similar:"text"` works when that text's vector is already stored, and ranks by every stored vector of the space. Otherwise the reply is `incomplete`: rows in the default order, marked unranked, with the reason that model calls are off and `polylogue set embed.calls on` enables them. In a hybrid query the text side ranks alone and the note names the missing side. The vectors' state in `status` and the preview of `polylogue embed` work; `polylogue embed --yes` is refused with the same reason.
- **With calls on,** a query text is embedded once and its vector stored, keyed by model and normalized text hash, so it is never paid for twice.
- **Providers:** a local OpenAI-compatible endpoint (default model `qwen3-embedding:0.6b`) and Voyage (default model `voyage-4-large`). The Voyage key is only ever sent to Voyage's origin (`https://api.voyageai.com`): a Voyage provider configured with an endpoint elsewhere is refused at startup, and a request to another origin never carries the key. The local provider only sends text to a loopback address (`127.0.0.0/8`, `::1`, an IPv4-mapped loopback address or `localhost`) and never through a proxy, even when one is set in the environment, so message text never leaves the machine through it.
- **One space.** Vectors from different models are compared only where the provider documents a shared space. Voyage's 4 series (`voyage-4-large`, `voyage-4`, `voyage-4-lite`) is one: the stored vectors of all three rank together, against a query any of them embedded. A stored vector keeps the embedding key of the model that made it; nothing stored is rewritten when the configured model changes within the series. Any other model is a space of its own.
- **Which model a text goes to.** Free tokens come before paid ones, across models. A text of one chunk and a query text go to `embed.model` while its free tokens cover the request, then to the cheapest model of the space while its free tokens do. A text longer than one chunk (a pasted document, a log, a long report) goes to the cheapest model's free tokens first and then to `embed.model`'s. Only when neither model's free tokens cover a request is it sent at a price, and then always to the cheapest model, within the monthly limit. No other model is sent anything.
- **Provider failures:** a transient failure (the network, a server error, a rate limit) leaves the text without a vector until the fill's next try, which waits longer after each failure. An answer about the request and not its texts (credentials, access, an endpoint or model the provider does not serve) marks nothing and is tried again the same way. Only an answer that can be about a text (HTTP 400, 413 or 422) is followed up: the request is halved down to the one text refused, and that text is recorded as refused, once, and listed in `status --vectors`, when the same model answered another request in that turn or answers one plain word sent to find out. When the plain word is refused too, the request is at fault: no text is marked. A hybrid query with a failed side runs the other side and is `incomplete`.
- **When the fill stops itself.** Three things stop the fill until the daemon restarts or model calls are switched off and on again, with the reason in `status`, which is then `degraded`: an answer that was paid for and could not be stored (its cost is counted first, and asking again would pay again); a model that refuses every request; and the same failure six turns in a row.
- Provider responses are validated as whole indexed batches before storage: exactly one nonempty, finite, nonzero vector of the same dimension per requested input, with unique indexes covering that request. Malformed responses are transient failures, never partial purchases or permanent input rejections. Normalization preserves finite tiny and large f32 components.
- A stored chunk does not make its whole text complete. The preview and the fill use the missing chunk identities under the space's keys. Each answered request's vectors are stored at once, with the record of what the request cost, so a later failure loses nothing bought. A retry requests only missing chunks, and an answer whose dimensions differ from the stored vectors' is refused. Recorded refusals stay recorded and are skipped.

### Spending

Every request to a paid provider is admitted before it is sent and recorded in the archive when it is answered (`vectors.db`, `provider_call`), so what was spent survives every index. Two limits apply, in this order:

1. **The free allowance.** A provider's free tokens are a one-time amount for the account and the model, not a monthly refill. The tokens recorded as sent to a model since the archive began count against it; a month's end gives none back. The allowance itself is account state the daemon cannot see. `embed.free_tokens.MODEL` states it: the free tokens the account had for the model when the archive's count began, so before model calls go on it is what the provider's dashboard shows as left, and a later correction is what the dashboard shows plus the tokens `status` shows as sent. Without the setting the daemon assumes the published 200 million for `voyage-4-large` and `voyage-4-lite`, the two models it sends to by default, and none for any other model: `voyage-4` in particular is the model an older archive's vectors were made with, so its free tokens may be spent. `status` shows for each model the allowance it works from and whether it is stated or assumed, so a wrong assumption is visible.
2. **The monthly limit.** Tokens beyond the free allowance cost the model's listed price and count against `embed.monthly_limit_usd` (default 2) over the UTC calendar month. `0` sends free tokens only. `embed.price_per_mtok` gives the price of an `embed.model` that has no listed price; without one, a paid model is sent nothing beyond its free tokens.

- A request is admitted by an upper bound on its tokens (one for each byte, since a token covers at least one, and a few for what the provider adds to each input), so nothing sent passes a limit. What it cost is then recorded from the provider's own count. A request whose answer was lost is recorded at its bound. An answer whose vectors cannot be stored is recorded by itself; when the archive file takes no write at all, the request stays charged at its bound in memory until the daemon stops. Only the one request in flight when the daemon is killed goes unrecorded.
- When the limits admit no further request, embedding stops until the next month or a higher limit and says so in `status`. A query text needs one small request and keeps working inside the same limits; when they do not admit it, the reply is `incomplete` with that reason, and words rank a hybrid query alone.
- `status` shows, for each model, the tokens sent, its free allowance and what is left of it, and the month's spending against the limit ([operations.md](operations.md#status)); the preview of `polylogue embed` carries the same figures.

### Building vectors

With model calls on the daemon embeds prose that has no vector by itself, in the background at idle priority. `polylogue embed [--query 'QUERY'] [--yes]` is the same work for a selection, in the foreground: without `--yes` it reports what would be embedded and what that would cost beyond the free tokens, and with `--yes` it embeds the selection now, within the same limits ([installing.md](installing.md#embedding)). One fill runs at a time: an explicit build waits for the background fill's turn to end and the fill waits for the build, so neither buys what the other is buying. Over MCP, `embed` is an operation of `polylogue_act`.

A logical session row selects prose in its root and known structural members,
including continuations. The query's limit counts returned rows, and
`sessions where physical:true` selects only the returned physical parts.
When combined sources name the same session, its first supplying operand
decides its logical or physical meaning, just as it supplies the row's values.
A saved result selects its captured physical identities, without adding current
descendants. Displayed aliases never replace those native identities. Preview
and purchase use the same selected prose.

### What is embedded

- **Prose.** One vector input per prose text: a text a message holds in a block that is neither a tool call nor a tool result, so what a person or a model wrote, thinking included, NFC-normalized. Tool output and tool calls are never embedded. A text longer than 6,000 characters is cut into chunks of that length and its best chunk ranks. Annotation values are embedded too.
- **Newest first.** The fill takes texts that arrived since it last looked, then the first chunk of every earlier text from the newest message back, then the further chunks of long texts in the same order. So recent work is found by meaning before the backlog, and every text by its beginning before any by its end. Where the walk stands is not stored: a daemon start walks again, reads which texts have vectors and sends nothing for them. A text that was only tool output and later appears as prose is taken at the next start.
- A vector's address is a function of the request only (model, text hash, chunk), so a vector once bought stays addressable whatever the index does.
- At the same text hash, full embedding key and chunk address, restore retains the vector with the newest known purchase time, independent of import order. A newer purchase updates the current values and time without changing the row ID, including when only the time changed. An older import reports that the newer address is present; an identical equal-time repeat changes nothing. Conflicting dimensions are refused; conflicting bytes at equal purchase times are also refused. Sources without a known purchase time remain explicitly unmatched. Earlier paid bytes stay in the stored original source stores.
- `archive/vectors.db` is written only by the vector writer and backed up with the archive: `vector` (one text, one embedding key, one chunk), `query_vector`, `vector_failure`, `key_revision` and `provider_call` ([archive files](archive.md#the-archive-files)). A release that adds a table adds it at open and never rewrites the stored vectors ([archive.md#evolution](archive.md#evolution)).
- **Scan:** the daemon holds a compact form of every vector of the space: its first 512 values as signed bytes with one scale, about 560 bytes a vector. The providers order a vector's values by importance, so this form ranks as the whole vector does. A query scores the selected rows' texts against it, each when the query first asks for it, so the work follows the selection, not the loaded vectors; it then re-scores the top 200 of those texts in f32 from the stored rows, which fixes the order where the compact form ties or misorders.
- **The search file.** The compact form is also kept beside the index (`index/vectors/`, one file for each space), so a daemon start reads it instead of every stored value. It is derived from `vectors.db` and follows it: rows stored since are appended, a missing or torn file is written again from the store, and so is one that describes a newer store than the one found (a `vectors.db` put back from an older copy); deleting it loses nothing.
- **Cached vectors:** [the daemon's cache](operations.md#the-daemons-cache) owns how requests share vector loads, extend snapshot revisions and bound the cache.

## Fusion

A plain word fuses its relevance order with a recency order the same way. A query with text terms and `similar:` fuses its rankings by reciprocal rank: each row scores Σ 1/(60 + rank) over the lists that rank it; ties go to recency, then identity. Fusion never changes membership or `count`. Each row carries `found_in`; `--why` adds each list's rank and contribution. A list that could not run is omitted and named, and the reply is `incomplete`. Combining queries with `| union` and `| fuse` uses the same fusion ([query.md](query.md#related-rows-and-transforms)).

## Recall

Recall is the brief of a search: `polylogue 'WORDS' brief`, where the query holds only search words or quoted phrases (no field, unit or transform), a single plain word included. It replies to "what do I already know that bears on this", across every repository, ranked toward `--cwd DIR` (default the current directory). Over MCP it is the `brief` step with that selection: `polylogue_read {"arguments": {"selection": "retry after rate limit", "steps": [{"verb": "brief"}]}}`. What the brief contains, its budget and `--for` are [agent-context.md](agent-context.md#brief); this section owns the search under it. It is one plain query the daemon builds and shows in the reply, paged by its cursor, fusing five lists:

1. prose messages containing any of the words, by bm25 over an OR, so more words rank higher;
2. tool output, the same way;
3. annotations (claims, decisions, findings, lessons) whose value has any of the words;
4. `similar:` to the whole text, when a vector for it exists;
5. the hits of lists 1 and 2 that lie in sessions of the `--cwd` directory, as one `fuse` list each. A directory list ranks hits only, so its cost follows the hits and not the directory's history.

Words found in more than 20% of texts are dropped from the OR lists when the text has other words, and `notes` name them. Hits are grouped by session in fused order, with snippet, `found_in`, and the attached annotations and judgments, the operator's decisions first; text not written by the operator is labelled with its author. A budget cuts what is shown, never what is ranked. When exact search matches nothing and the semantic list did not run, the reply says so: "semantic search is off, so related work under other wording may exist". The query the brief shows can itself be run or saved like any query.

**Keeping, narrowing and the reader.** `polylogue 'retry after rate limit' brief save` keeps the search's rows as a saved result in the same line, since `save` acts on the selection the brief read ([saved-queries.md](saved-queries.md#save)). A condition in the selection narrows: `polylogue 'retry after rate limit repo:sinex since:30d' brief` is the brief of the rows that query selects, ranked by the same words over those rows only. `word~` makes a word approximate ([Fuzzy recall](#fuzzy-recall)). `--for operator` writes the brief for the operator to read ([agent-context.md](agent-context.md#briefs-for-the-operator)); `--for SESSION` leaves out what that session already has.

### Fuzzy recall

Fuzzy recall locates a half-remembered conversation by explicit, explained tolerances:

- `word~` also matches index words within edit distance 1 (4–6 letters) or 2 (7 or more), and words sharing its first four letters, from the daemon's vocabulary. Exact matches outrank approximate ones; `notes` list each substitution (`backpu → backup (312 texts)`). A `word~` term is a search word, so `polylogue 'backpu~ restic' brief` is still the brief of a search.
- `around:<date|month|"spring 2026">` adds closeness to a time window as one more fusion list; `since:` and `until:` stay filters. `around:` is a field condition, so `polylogue 'backpu~ around:"spring 2026"'` lists ranked sessions, and its brief is the brief of those rows.
- `similar:` on the text, when vectors exist.

Field names and values never match approximately; a mistyped field is an error with a suggestion.
