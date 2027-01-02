# Search

Start with a word you remember. Then narrow the results to the person who made the decision, the command that ran or the output it produced.

With the [Morrow demo daemon](../README.md#a-tour-on-the-morrow-archive) running, try these from the demo directory.

```sh
polylogue --archive ./archive chrono
polylogue --archive ./archive 'messages where written_by:human chrono'
polylogue --archive ./archive 'tool_calls where outcome:error'
```

The first search finds four sessions. The second finds two human messages, one about the parser and one about the README. The third finds two recorded failures, a test run and a lint check. To check a claim about a particular run, [read the call and its result](reading.md#trace). A later success can coexist with both failures.

## The plain word

A [single word](interfaces.md#the-first-word) such as `polylogue chrono` searches prose, tool input and tool output. Polylogue combines relevance with recency to [rank the sessions](#fusion). Add `read` to open the first match at the first hit, or `brief` to get a [summary of the search](#recall). Use `--explain` or the reply’s `read_as` to see how Polylogue interpreted the line.

Some words already name commands, verbs, units or saved queries. To search prose for the word *status*, pass `polylogue '"status"'`. The shell removes the outer single quotes. The inner double quotes reach Polylogue and make the word a phrase.

## Finding a conversation or a decision

Try `polylogue 'Date parsing'` on Morrow. The first page in the CLI,
MCP text output and the browser reader offers both sessions with that exact
title, followed by content matches and current annotations whose value contains
the words. A quoted phrase also uses the words inside its quotes. Each title
names a physical session. An annotation opens the exact revision shown, even if
someone edits it later. If a session matched by title and content, its one
entry keeps the content row number.

Use a printed reference with `read` to open a hit, or use that reference
with a verb to act on just that item. Row numbers, counts and continuations
belong to the content query. For example, `polylogue 'Date parsing' --all tag
later` applies to the matching content rows, even when neither title occurs
in their text. Preview the operation with `--dry-run` before using `--all`.

Discovery previews up to six hits from each additional query. If there are
more, the answer gives the explicit query to page through them. A timeout
leaves that part unknown and keeps completed hits available. Saved names,
named units, scoped queries, pipelines, steps, explicit page sizes and fields,
explanations, table exports, JSON and the HTTP API keep the exact population.
Discovery adds no accepted targets and makes no model calls.

## Terms

| To find | Use | Where Polylogue looks |
| --- | --- | --- |
| Words in a conversation | `messages where chrono` | Human, model and unattributed prose, including [compaction summaries](sessions.md#compaction-boundaries). Other harness prompts are excluded. |
| A phrase or word prefix | `"date parser"` or `pars*` | Adjacent words in order, or a word starting with the prefix. There is no stemming. |
| Reasoning | `thinking:"date parser"` | Thinking blocks. |
| Tool output | `output:"test result"` | Tool results and the bodies of Write, Edit and `apply_patch`. See [files linked from results](#files-linked-from-results). |
| A command fragment | `tool_calls where command:"git status"` | The command field of a call. Use `path:` for paths. |
| Words in a note or document | `annotations where chrono` or `documents where chrono` | Annotation values or document text. |

**Several terms must match in the same block** when joined by AND within one kind of text. Two prose terms must occur in one prose block, even if a message contains several. Two `output:` terms must occur in one output, and two `thinking:` terms in one thinking block. Reordering the terms, adding parentheses or moving part of the conjunction into `| where` keeps that rule.

**Command and path filters** compare Unicode lowercase substrings. The forms `command ~ "…"` and `command:"…"` are equivalent, as are the two path forms. For three or more characters without NUL, a trigram index can narrow the candidates. A time filter limits which calls need checking. For a common term a default page can walk the calls in time order until it fills. When several conditions must all hold, the first small set of matching call IDs can drive the page. Every condition still applies before offsets and limits. Polylogue always checks the field itself, including for shorter fragments and fragments containing NUL. A plain count for one indexed command or path filter reads candidate call IDs directly from the trigram index and applies the same substring test as the page. Extra conditions, including a method’s scope or an earlier stage’s selection, still constrain the count. For alternatives such as `command:(cargo|test)`, one index query returns each candidate call once, even if several terms match. If the combined trigram expression exceeds its size budget, the reader checks the fields directly. The count can skip the owning block and message when the session has no branch or duplicate marks. It still checks hidden sessions and script membership. Use `input ~ "…"` to narrow calls already selected.

**Text without a search index** follows different rules. In `annotations`, `alternates`, `queries`, `pages` and `slots`, a bare word matches a fragment (`zone` finds `ozone`). A trailing `*` matches the start of a word. A quoted phrase matches its words in order.

**Tokenization** ignores case and diacritics and folds letters such as `ł→l`, `ø→o`, `đ→d`, `ħ→h`, `ı→i` and `ß→ss`. Letters, digits and private-use characters form words. Everything else separates them.

The prose and tool output indexes store up to 32,768 bytes per word. When that could make two words indistinguishable, search checks the whole phrase against the stored text before selecting or counting hits. Only a trailing `*` requests a prefix. Tool output relevance uses FTS5’s indexed frequencies, so words with the same long start can affect each other’s scores.

## Files linked from results

Tools can put long output in a [separate file](sessions.md#sidecars-and-linked-materials). Polylogue indexes the transcript excerpt and the file under the same result, whichever arrives first. It updates the entry when the file changes. For an MCP result stored as content parts, it extracts the text parts. A hit in a file points back to the result and shows a snippet from the file.

Polylogue reads up to 8 MiB per file. A NUL byte in the first 8,000 bytes marks a file as binary and excludes its contents. Tool output searches report how many results have missing, partial or unreadable files in the requested session or archive. The index maintains these counts in `output_unread` as results and files arrive.

**Check coverage before concluding that a search found nothing.** If files could contain further matches, a search with no rows reports `incomplete` instead of `empty`. While the search index catches up, the reply reports a degraded outcome and lists texts still awaiting indexing in `missing`.

See the [query guide](query.md) for units, defaults, paging and replies, the [web search view](web-views.md#search-searchq) for the browser and [proposals](unbuilt.md#search) for features still under consideration.

## Hits and ranking

- A word matches in every message that holds it, also where several share one stored text. A hit is one block of a message; then the defaults and the rest of the query apply. A subagent's hit makes its logical session match and names the source in `snippet.session` with `snippet.via` set to `subagent`. This label comes from the source session’s recorded kind. A continuation alone does not establish delegation.
- Session rows of a text query carry `hits`, their best matching messages. `snippet` is about 12 words around the first match (a phrase matches where its words follow one another, folded as the index folds them), shown as stored and cut to at most 400 characters, ellipses included (a word longer than that is cut itself); `marks` are character offsets of the matched words. When a query combines others, a snippet comes from text that holds the words of all of them, else from the first whose words the row holds; the words of an `except` do not count. A row without such text has `snippet: null`. Which query found the row is not considered, so a session's snippet can come from a message that holds another query's words.
- Every other condition restricts first; ranking orders only the survivors. The words that rank are the top-level prose words when the query has any, else its top-level `output:` terms; words under OR or NOT, `thinking:` and substring terms filter without ranking. Relevance is bm25 with no column weights; a session ranks by its best message; ties go to the more recent message, then identity. Relevance is the default order when a term that ranks is present (a top-level prose word, else a top-level `output:` term); a query whose words are all under OR or NOT is ordered by recency; `sort by` replaces it. A plain word is the exception: it fuses this relevance order with recency ([Fusion](#fusion)). The chosen source also supplies the snippet when it searches the same terms; a different snippet term set selects its own best source.

## The search leg

The compiler emits the non-text conditions as a filter plan plus a **search leg** (index, match expression, whether rank and order are needed). Prose and tool output are searched in different indexes ([Index maintenance](#index-maintenance)). A hit in prose already says which message and session it is in, when that was, and whether the session shows it; a hit in tool output names a stored text, and SQLite finds the blocks that hold it.

A word with at most 256 hits (blocks holding it) uses the index directly. For more, the store chooses among three plans:

- **scope drives** when the non-text scope is at most 256 units, or at most 4,096 and 8 times their number is below the word's hits. A unit is a session or message of the scope for prose, and one of its text blocks for tool output. A larger scope never drives: its plan reads every unit, while the index stops at a full page;
- **the index drives** otherwise: take the best hits, filter them by the scope, and take four times as many until the page is full, reading ties through. For messages and sessions ranked by prose, an equally scored next hit older than the last row’s chosen match also proves the page complete. Equal or unknown times still require reading through the tie;
- **recency drives** for a search under a sort with a frequent word: walk the candidate rows in the sort's order (newest first is the common one), looking up the hits of each batch.

All three return the same rows in the same order. Rows are joined to blocks, messages and sessions only for the page and what fills it. The index prefix is combined into each parent row's best score before the cursor applies, so weaker later hits cannot reintroduce an earlier row. Prefix aggregation uses bounded temporary storage; cursors carry only order values.

For this cost decision, the word's frequency counts its hits before the non-text scope. For tool output the planner first streams distinct matching texts. When they alone exceed the comparison bound it can avoid probing the block index. Pending removals may overestimate this cost. If the texts run out before the decision, the planner reads occurrences from the block-text index so that one shared text counts for every block holding it. The store first checks for a rare word, so deciding a cheap search does not require walking a large scope. After ruling out a small scope, a first forward ranked prose page can stop the probe immediately if the requested prefix proves the page complete. A tie or shortfall continues the same probe and retains the next prefix size if the index wins. A tool output can expand to many blocks, so it waits for the scope decision. When a decision remains open the store reads the scope's units and the hits together, stopping as soon as the comparison is decided: at most 4,096 units and eight times as many hits. A search of prose finds all its matches before it gives the first, from the word lists and any necessary long-word checks, so there the hits read grow with the word's frequency. The probe changes only the physical plan.

For a single phrase, BM25 decreases as the text gets longer at a fixed match count. A match at token 40 proves that the text contains at least 41 tokens. The ranker can skip reading the length if even that best possible score falls strictly below the weakest score in the requested prefix, including its boundary. Ties still get exact scores. Each larger prefix starts its own proof. The ranker holds at most 8,192 scores (64 KiB). Deeper prefixes, scoped searches, unbounded and multi-phrase rankings, and terms requiring a full-word check score every match.

A search for messages in prose applies time bounds and conditions on their session to the hits themselves, before any message row is read. A set of sessions or messages is tested in one pass over the hits. The conditions stay on the rows too, so this changes the cost and never the answer. When the hits alone decide the selection, a count reads nothing else.

Prose snippets are looked up among the hits of the page's own sessions and messages. When scope drives a batch of tool output snippets, eligible block identities are computed and stored once for the text probes and source selection. The planning probe streams those identities so deciding the plan does not first read the whole scope.

Time bounds on the whole search scope use the same indexed ranges as the answer. Predicates inside `OR` and `NOT` keep their three-valued semantics.

For a frequent word under a sort of sessions or messages, candidate parent rows stream in the requested order. Bounded current batches use the same scoped best-source selection. Reading continues until the page fills or the candidates end; a batch size never limits the reply. Shared descendants cannot return a parent row outside the current batch or repeat one from an earlier batch. Only the returned order values enter the continuation.

## Counts

A listing reports a backlog of unindexed text when the compiled selection reads the search index. For example, `messages where error role:user` can miss a newly imported message until indexing finishes. `messages where role:user | group by written_by | count` reads stored rows directly. Its counts can be exact while text indexing continues. Unparsed files can still affect both answers.

`count` counts the matching rows visible to the first page. The count plan runs in the page's read transaction after rows, snippets, attachments and requested explanations. Its cache key includes the bound question and the publications its statement reads. Full-text counts include the selected search set and both publication revisions (`read_position.search.set`, `output` and `prose`). If the indexed population was incomplete, the listing reports `count_exact: false`. Continuations preserve the observed number and its exactness from that first page. A fresh listing counts its own population. A deadline leaves time to send the prepared page. If counting runs out of time, the page returns with `count: null` and a runnable query in `notes` that lifts the deadline.

Counting rows applies the query's filters and transform selections without evaluating presentation fields or the final order. Fusion counts the union of selected keys; a list that only changes order adds no members. Ranking still runs when a selection such as `limit` depends on it, and missing semantic similarities are counted over the same selected rows. The reply reports missing similarities when its own rows have semantic ranking; a `similar:` used only in a union or fuse operand does not enable that diagnostic. Overlapping operands count each selected identity once, and a later operand cannot fill the first supplying operand’s unknown similarity.

Full-text filters that supply no rank, including terms under `OR` and `NOT`, read matching postings. When relevance only orders a selection, the count and member statements use the same membership predicates with unranked postings. Session membership follows the same ancestor links as ranking and carries only distinct session keys. Similarity preparation scores those selected members directly. Ranked pages keep the scores and chosen sources needed for order and snippets.

## Index maintenance

Changes to the shared fold, prose tokenizer or SQLite output tokenizer raise
`SEARCH_VERSION`. On open the writer replaces the search group and refills
it from stored rows. A running `dev recompute search` also selects fresh
prose and output files. Workers reopen on a set change. Only commits to the
selected set can clear pending entries. Readers already using the previous
set can finish, and the next open removes retired files.

- **Tool commands and paths change with their rows.** The same transaction maintains the trigram index over the lowercase fields. When the search rules change, schema replacement builds the postings from the existing calls before catch-up can update or remove any call.
- **Prose is in a Tantivy index, tool output in one SQLite database.** Both lie under `search/<id>/` beside the selected index catalog, and the set ID commits with the index. Prose is the text and thinking of messages and the text of documents, in one index that tells them apart by kind: a kind is one integer comparison per hit, and one queue, writer and commit keep all three current. Word relevance therefore counts thinking and documents among the entries. Substring tests and tool output stay in SQLite.
- **Prose has one entry for each block.** It holds the words with their positions, and the message, session, time, kind, length, whether the message's session shows it and whether plain words find it; not the text itself. An entry follows its rows: adding or removing the block, or changing one of those facts of its message, queues the block, and the search thread writes the entry again from the rows as they then are. A document is queued as a whole. A search leaves out a hit whose block is queued, unless only the message's facts were touched and they still are what the entry says, so it cannot name a row that is gone or find a message by a text it no longer has.
- **Tool output has one entry for each distinct text**, keyed by its [text key](archive.md#text) in `output.db`. The blocks naming a text are the only record of where it is searched. The first tool block naming a text queues its entry and the last one leaving queues its removal; the queue row holds the wanted state, and a removal outlives the text row it removes. The search thread settles a queue row only while it still wants what was written and, for an entry written, the text still has the content it was read from.
- **Words match and rank the same way in both**: the same tokenizer, phrases, prefixes and bm25. The prose entries of repeated text each count; a repeated tool output counts once.
- **A read sees one commit of everything.** A reader pins the main index, archive, output database and prose index while holding the snapshot lock, then releases it for the rest of the read. Commits and merges meanwhile leave what it pinned in place. A fresh reader can see entries before the writer clears their queue rows. The listing reports pending work and identifies the publications it read. Tool output ranks by live document and token counts committed with its postings. Even a search limited to a few texts uses phrase frequencies across the whole output index. Natural keys break ties.
- **Entries follow the index through queues.** The transaction that changes the rows queues the entries; one worker for output and one for prose write them and ask the writer to settle the queue rows they answer. A thread goes on without waiting for that answer, with at most four unanswered, since the writer settles in a later turn and answers once the settle commits; it starts its walk again from the first row only once every answer has come. Entries reach the disk before their queue rows leave, so a stop between the two writes the same entries again. Each prose commit names the index commit it was read from; an index found behind it, which a power cut can leave, has its search files made anew and filled. Prose commits once a short queue is written, or every 64,000 rows of a long one, as a first build has. Summaries and capture continue while search drains its queues.
- **A change of search layout replaces only the search group.** Opening the archive rebuilds the command trigram index from the stored calls and selects a fresh search set. The normal queues refill prose and output. A restart resumes outstanding work. Readers holding the old set can finish before a later open retires it.
- **What a wait covers.** A derived flush and a successful idle run wait for search work queued at their completion boundary. A later commit can supersede work from that boundary and leave its replacement pending. Replies say when search text is pending ([reading.md](reading.md#paging-and-budgets)).
- **Ranking does not depend on history.** Statistics count the entries present and nothing else: a removed entry leaves them at once, so the same archive gives the same ranking however its index was filled. Prose sums exact entry lengths once per immutable segment and subtracts deleted lengths when the live set changes. Field norms can round long entries during merges. Single words and flat conjunctions or disjunctions of exact words stream from segment postings. Phrase, prefix, nested and ambiguous long-word searches keep the full evaluator. The tool output database applies the net change in entries and tokens once per batch in the transaction that publishes its postings.

## Semantic ranking

`similar:` orders a query's rows by meaning, using embeddings. It ranks rows rather than filtering them.

### Start with something you already have

On an archive with stored embeddings, copy a session reference from a listing and use it in place of `session:claude-code:example`.

```sh
polylogue 'messages where role:user similar:session:claude-code:example | limit 3'
```

This finds the three user turns closest to the session. A session seed includes its structural descendants. To ask about one passage instead, use its `message:` reference. Session, message and annotation references use existing vectors without calling a provider. The demo archive does not require embeddings.

The seed is the normalized sum of distinct stored text chunks in the selected space. A seed with no usable vector cannot rank the query. A seed of the same kind as the results is excluded before counting or paging.

### Forms and meaning

- `similar:"text"` needs a query vector for the quoted text. Concurrent requests share one provider call and store the result for use across restarts. The request waits for the provider before taking a reader slot.
- `similar:` ranks the whole query and appears once, among the top-level AND terms; anywhere else it is `invalid_query`.
- **A ranking, never a filter.** Conditions select; `similar:` orders the selection. Vectors are scanned exactly over the selected rows, with no approximate index and no global top-K cut-off.
- **Grain:** a message scores by its best stored text chunk, a block by its message, a session by its best message (subagents included), an annotation by its own string value. Annotations can use an existing vector for identical text. A non-text value or a missing vector leaves its score unknown. The search never embeds a note or its target to fill this gap.
- Rows without a vector are never dropped: they follow the ranked rows, unranked, counted in `unknown.similar`; `count` stays exact.
- A reply that needs only membership (`| agg count`, `| group by …`) computes no similarity and makes no call; after a ranked selection (`| limit`), the ranking is computed.
- [Related sessions](unbuilt.md) is a proposed structural ranking. `related:REF` is unavailable pending held-out recall at 10 for continuation and same-task pairs. The main Morrow fixture has eight sessions, including a recorded fork, and no explicit same-task pairs. A shared repository or a task name in prose cannot supply that label.

### Unavailable semantic ranking

With `embed.provider off`, a query ranked only by `similar:` is refused with `embeddings_off`: "semantic search is off; enable it with `polylogue set embed.provider local`". Returning every session would give the query text an apparent match it never established. When no row has a semantic score, a hybrid keeps its text relevance scores and their tie order. With embeddings off it says "rows are ranked by text relevance alone" after the reason.

An unreadable embeddings store, invalid embedding configuration, a space with no stored vectors, model calls off, spending limits that allow no request and a failed provider each have their own typed reason and sentence. Listings and readings use the same reason. When embeddings are configured but ranking cannot run, the reply is degraded: text relevance ranks a hybrid query alone; otherwise rows are ordered by time and marked unranked. A space with no stored vectors names `polylogue embed`; an unreadable store includes its error. A deadline or cancellation remains the read's timeout or cancellation, including the stage `vector wait` when waiting for another request's vectors.

### Model calls

- Model calls are off by default; `polylogue set embed.calls on` turns them on. It is the operator's one authorization: from then on the daemon embeds prose that has no vector ([What is embedded](#what-is-embedded)) and new `similar:` texts, within the spending limits below. The provider and model (`embed.provider`, `embed.model`) name the space that ranks either way.
- **With calls off,** `similar:"text"` works when that text's vector is already stored, and ranks by every stored vector of the space. Otherwise the reply is `incomplete`: rows in the default order, marked unranked, with the reason that model calls are off and `polylogue set embed.calls on` enables them. In a hybrid query the text side ranks alone and the note names the missing side. The vectors' state in `status` and the preview of `polylogue embed` work; `polylogue embed --yes` is refused with the same reason.
- **With calls on,** a query text is embedded once and its vector stored, keyed by model and normalized text hash, so it is never paid for twice.
- **Providers:** a local OpenAI-compatible endpoint (default model `qwen3-embedding:0.6b`) and Voyage (default model `voyage-4-large`). The Voyage key is only ever sent to Voyage's origin (`https://api.voyageai.com`): a Voyage provider configured with an endpoint elsewhere is refused at startup, and a request to another origin never carries the key. The local provider only sends text to a loopback address (`127.0.0.0/8`, `::1`, an IPv4-mapped loopback address or `localhost`) and never through a proxy, even when one is set in the environment, so message text never leaves the machine through it.
- **One space.** Vectors from different models are compared only where the provider documents a shared space. Voyage's 4 series (`voyage-4-large`, `voyage-4`, `voyage-4-lite`) is one: the stored vectors of all three rank together, against a query any of them embedded. A stored vector keeps the embedding key of the model that made it; nothing stored is rewritten when the configured model changes within the series. Any other model is a space of its own.
- **Which model a text goes to.** Free tokens come before paid ones, across models. A text of one chunk and a query text go to `embed.model` while its free tokens cover the request, then to the cheapest model of the space while its free tokens do. A text longer than one chunk (a pasted document, a log, a long report) goes to the cheapest model's free tokens first and then to `embed.model`'s. Only when neither model's free tokens cover a request is it sent at a price, and then always to the cheapest model, within the monthly limit. No other model is sent anything.
- **Provider failures:** a transient failure (the network, a server error, a rate limit) leaves the text without a vector until the fill's next try, which waits longer after each failure. An answer about the request and not its texts (credentials, access, an endpoint or model the provider does not serve) marks nothing and is tried again the same way. Only an answer that can be about a text (HTTP 400, 413 or 422) is followed up: the request is halved down to the one text refused, and that text is recorded as refused, once, and listed in `status --vectors`, when the same model answered another request in that turn or answers one plain word sent to find out. When the plain word is refused too, the request is at fault: no text is marked. A hybrid query with a failed side runs the other side and is `incomplete`.
- **When the fill stops itself.** If a waiting text needs Voyage and the startup credential is absent, the fill stops before counting a request. No retry can supply that credential. The fill also stops after a paid answer cannot be stored, a model refuses every request, or the same failure occurs six turns in a row. A paid answer is counted before stopping so a retry cannot silently repeat the cost. `status` reports the reason and becomes `degraded`. Restarting the daemon or switching calls off and on releases the stop.
- Provider responses are validated as whole indexed batches before storage: exactly one nonempty, finite, nonzero vector of the same dimension per requested input, with unique indexes covering that request. Malformed responses are transient failures, never partial purchases or permanent input rejections. Normalization preserves finite tiny and large f32 components.
- A stored chunk does not make its whole text complete. The preview and the fill use the missing chunk identities under the space's keys. Each answered request's vectors are stored at once, with the record of what the request cost, so a later failure loses nothing bought. A retry requests only missing chunks, and an answer whose dimensions differ from the stored vectors' is refused. Recorded refusals stay recorded and are skipped.

### Spending

Every request to a paid provider is approved against the limits before it is sent and recorded in the archive when it is answered (`vectors.db`, `provider_call`), so what was spent survives every index. Two limits apply, in this order:

1. **The free allowance.** A provider's free tokens are a one-time amount for the account and the model, not a monthly refill. The tokens recorded as sent to a model since the archive began count against it; a month's end gives none back. The allowance itself is account state the daemon cannot see. `embed.free_tokens.MODEL` states it: the free tokens the account had for the model when the archive's count began, so before model calls go on it is what the provider's dashboard shows as left, and a later correction is what the dashboard shows plus the tokens `status` shows as sent. Without the setting the daemon assumes the published 200 million for `voyage-4-large` and `voyage-4-lite`, the two models it sends to by default, and none for any other model: `voyage-4` in particular is the model an older archive's vectors were made with, so its free tokens may be spent. `status --details` shows for each model the allowance it works from and whether it is stated or assumed, so a wrong assumption is visible.
2. **The monthly limit.** Tokens beyond the free allowance cost the model's listed price and count against `embed.monthly_limit_usd` (default 2) over the UTC calendar month. `0` sends free tokens only. `embed.price_per_mtok` gives the price of an `embed.model` that has no listed price; without one, a paid model is sent nothing beyond its free tokens.

- Before sending a request the daemon reserves one token per input byte plus 32 per input. Queries and the fill can overlap. Committed charges plus the most the outstanding requests could cost together must fit the monthly limit. The ledger assigns free tokens in commit order, so approval covers even the order in which cheaper calls take the free tokens first. It allows for rounding each charge separately.
- A refusal releases its reservation. The archive records the provider's actual count, or the bound if the answer or count is missing. If storing the vectors fails, the daemon records the call alone. If that write fails too, the bound stays reserved in memory until the daemon stops.
- This limits what the daemon allows given the configured prices and allowances and the token bound. The daemon cannot account for other users of the provider account, prevent a provider exceeding the bound, or recover unrecorded calls after a stop.
- When the limits allow no further request, embedding stops until the next month or a higher limit and says so in `status`. A query text needs one small request and keeps working inside the same limits; when they do not allow it, the reply is `incomplete` with that reason, and words rank a hybrid query alone.
- `status --details` shows, for each model, the tokens sent, its free allowance and what is left of it, and the month's spending against the limit ([operations.md](operations.md#status)); the preview of `polylogue embed` carries the same figures.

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
- **Newest first.** The fill takes texts that arrived since it last looked, then the first chunk of every earlier text from the newest message back, then the further chunks of long texts in the same order. So recent work is found by meaning before the backlog, and every text by its beginning before any by its end. Once a walk has reached its end, the last text it covers is recorded in `vectors.db` with its index and models, again after every 1,000 further texts, and a daemon start continues from there. A start without such a record for its index and models walks again, reads which texts have vectors and sends nothing for them. A text that was tool output first and appears as prose later is taken by the next whole walk, or by `polylogue embed`.
- A vector's address is a function of the request only (model, text hash, chunk), so a vector once bought stays addressable whatever the index does.
- At the same text hash, full embedding key and chunk address, restore retains the vector with the newest known purchase time, independent of import order. A newer purchase updates the current values and time without changing the row ID, including when only the time changed. An older import reports that the newer address is present; an identical equal-time repeat changes nothing. Conflicting dimensions are refused; conflicting bytes at equal purchase times are also refused. Sources without a known purchase time remain explicitly unmatched. Earlier paid bytes stay in the stored original source stores.
- `archive/vectors.db` is written only by the vector writer and backed up with the archive: `vector` (one text, one embedding key, one chunk), `query_vector`, `vector_failure`, `key_revision` and `provider_call` ([archive files](archive.md#the-archive-files)). A release that adds a table adds it at open and never rewrites the stored vectors ([archive.md#evolution](archive.md#evolution)).
- **The search file.** The daemon keeps a file beside the index (`index/vectors/`, one for each space), which it maps. Its own memory holds the lookup from texts to records. A stored seed uses the text hash index in `vectors.db`. When the candidate probe finds at most 4,096 rows, the query also looks up each selected text there. Neither that route nor a missing seed opens the search file. The first request that needs the bounds reads the file and builds the lookup. Starting the daemon and storing new embeddings leave the file alone. It is derived from `vectors.db` and follows it: rows stored since are appended, a missing or torn file is written again from the store, and so is one that describes a newer store than the one found (a `vectors.db` put back from an older copy); deleting it loses nothing. The earlier prefix-only file is rebuilt once. If the file cannot be written, the daemon uses an unnamed mapping in archive scratch. Both forms are disposable and require no provider calls.
- **Cached vectors:** [the daemon's cache](operations.md#the-daemons-cache) owns how requests share, extend and limit the loaded vectors.
- **Scores.** Each text ranks by the largest full f32 dot product of any of its chunks with the query. A query using the search file allocates scores in pages of 512 records as it visits them. A count checks vector presence without scoring. The first page fixes the last vector row used for both the candidates and a stored seed. If a session gains an embedding between pages, its new vector cannot move the cursor by changing the direction of the seed. A cursor from the earlier mixed-score order is stale because its last row may have moved.
- **Pages from candidate texts.** A sessions, messages or blocks query ranked by `similar:` alone that selects more than 4,096 rows (for sessions, families holding more messages than that) can start from the texts instead. It visits texts in descending order of an upper bound on their scores. A batch of 200 selected texts starts the page. The query ranks the rows holding them and doubles the prefix until the last row of a full page strictly beats every unseen bound or all texts have been taken. A tie must be resolved by the row order. Rows without vectors follow the ranked rows. A sparse selection (fewer than one in 64), a backwards page, an unlimited read or a cut read past an offset can score the selection directly. Both plans use the same scores. A ranked read stopped by its deadline is not offered again without one.
- **Cost.** At 1,024 dimensions the search file uses 1,077 bytes per vector. It holds the row ID, text hash, signed bytes for all dimensions, scale, vector length and quantization error. The bound also includes query quantization error and rounding. Each full score reads its row by ID and hash from the reader’s snapshot of `vectors.db` and is cached for the query. Loose bounds or ties can require every score. Above 8,192 dimensions only the ID and hash are stored and every candidate is admitted.

## Fusion

A plain word fuses relevance with descending last activity over the matching sessions. The footer names both orders. An explicit `sessions where WORD` keeps relevance order. A query with text terms and `similar:` fuses its rankings by reciprocal rank: each row scores Σ 1/(60 + rank) over the lists that rank it; ties go to recency, then identity. Fusion never changes membership or `count`. Each row carries `found_in`; `--why` adds each list's rank and contribution. A list that could not run is omitted and named, and the reply is `incomplete`. Combining queries with `| union` and `| fuse` uses the same fusion ([query.md](query.md#related-rows-and-transforms)).

## Recall

A brief of a search fuses these ranked lists of messages:

1. prose messages holding every word;
2. tool output holding every word;
3. with three words or more, prose holding all but one of them, one list for each word left out, so that a message holding more of the words is in more lists and fuses higher, and a message one word short of the question is still found;
4. with three or four words, the messages a person submitted (`written_by:human`) that hold every word, and with four also those holding all but one: an agent restating a person outranks the person's own shorter message in a list of everything. Full text cannot filter by writer, so such a list reads every message that holds its words; a conjunction of three words keeps that small, and two common words do not, which is why shorter queries have no such list;
5. the hits of lists 1 and 2 that lie in sessions of the `--cwd` directory, as one list each.

Each list is read by itself for its best 100 hits, and these are ranked together by [reciprocal rank](#fusion), as `union` ranks. When a list has more, the brief says that it ranked the best 100 of each. The lists of prose are read first and tool output last. When the time for searching ends, four fifths into the deadline, the brief gives what the finished lists found and names the lists it did not search; the later pages of such a brief go on over the finished lists. A page's cursor is refused once the search text of the archive has changed.

When the question includes letters, a match missing one or two words must retain at least one word with a letter. A date or decimal alone cannot suppress similarity. Questions made entirely of numbers keep their numeric matches.

For five or more distinct words the first page also includes up to eight independently ranked submissions missing at most two words in a single prose block. The same prose index scores the matching words together by BM25 and counts each word once toward the minimum. The best block ranks a submission. This lets a question add words the source never used without running one search per pair of omissions. Like neighbouring prompts, these are context for the page and may also occur in later search results.

When a question of at least three distinct words contains a name separated by underscores, dots or hyphens such as `garden_path`, the first page also looks for those words as an adjacent phrase in submissions, up to one page of messages. This can find the original response even if the question describes an action in other words. A name must contain a letter, so numbers such as `3.14` do not qualify. Punctuation between the words need not match. Equivalent spellings under the index’s case and accent folding count only once. Submissions tied at the cutoff are ordered by newest time, then message ID.

Recall reads the passages directly. It requests separate snippets only for tool-output hits, where the matching words can be outside the prose.

When the word lists and submissions have no hits, the brief tries `similar:` on the whole text if semantic search is configured. Running it separately lets the vector search start from the nearest texts. Including it in the union would require ranking the whole archive before returning even one word hit. Each continuation stays with the search that produced its first page. For related wording even when there are word hits, use `polylogue 'messages where similar:"retry after rate limit"'`.

The brief orders what the lists found ([agent-context.md](agent-context.md#the-brief-of-a-search)): what people submitted first, then by distinct query words held, then by this fused order; each entry carries its `found_in`, and text not written by the operator is labelled with its writer. A budget cuts what is shown, never what is ranked. When exact search matches nothing and the semantic list did not run, the reply says so: "semantic search is off, so related work under other wording may exist".

**Keeping, narrowing and the reader.** `polylogue 'retry after rate limit' brief save` keeps the search's rows as a saved result in the same line, since `save` acts on the selection the brief read ([saved-queries.md](saved-queries.md#save)). A condition in the selection narrows: `polylogue 'retry after rate limit repo:sinex since:30d' brief` is the brief of the rows that query selects, ranked by the same words over those rows only. `--for SESSION` leaves out what that session already has.

Field names and values never match approximately; a mistyped field is an error with a suggestion. `word~` is refused as not built.
