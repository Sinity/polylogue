# Page text

The text of a page is Markdown with references. Inside a paragraph a sentence can link to an address, or cite it as the exact source passage the sentence rests on. This page owns that text grammar, links, citations and their checks, and what each does when its source changes. The page model is [pages.md](pages.md); the file form of a page is [page-working-copy.md](page-working-copy.md); reference forms are [references.md](references.md).

Designs beyond the build (embeds and values in sentences, inclusions, citation lines, backlinks, the quote check and grounding) are in [unbuilt.md](unbuilt.md#page-text).

## Markdown with references

A note's text, and so a text slot's, is CommonMark with footnotes, in which two Markdown forms carry the meanings below, plus the product's markup prefix for kinds in messages (`::decision: …`, [annotations.md](annotations.md#markup)). The same text is accepted by `note TEXT`, `edit TEXT`, the MCP `note` and `edit` steps, marker bodies and the working copy, and it is what `read --format markdown` prints. One grammar and one parser serve every writer and renderer.

- **References in text become link rows** in the same write: role `mentions` for a link, `cites` for a citation (with its quote and hash) ([annotations.md](annotations.md#links)). The text stays the source of truth and the rows are written with it, as markers in messages become annotations. A reference that does not resolve yet is a waiting link (for a page, a red link); an ambiguous one refuses that paragraph with the candidates.
- **Citations travel with their text.** A note's footnote definitions are part of its stored text, so the note carries its sources wherever it is shown. Labels are local to the note (`[^1]`).
- **Any reference form** can appear ([references.md](references.md#forms)).

## Links and citations

| | Link | Citation |
|---|---|---|
| **Means** | go there | this sentence rests on that passage |
| **Holds** | any reference | an exact place in a source: a span, message, block, tool call, an annotation revision, a document, `url:` |
| **Markdown** | `[text](REF)` or `<REF>` | `[^1]` in the sentence, `[^1]: "quote" <REF>` below it |
| **Stored** | link row `mentions` | link row `cites` with quote and hash |

A link never draws content; a citation always shows the exact words it rests on.

```markdown
The parser was reviewed in [the review session](codex:01a20000-0005).
weekday_offset() compared with >= instead of >.[^1]

[^1]: "uses >= where it should use >" <span:message:codex:01a20000-0005:msg_01a20000a11#c=88-121>
```

## Links

`[text](REF)` or `<REF>` links to anything with a reference. A link to a page that does not exist is a red link: it is stored waiting and attaches when the page is created.

## Citations

A citation says a sentence rests on an exact source passage: `[^1]` in the sentence and a footnote definition below the paragraph giving the quoted words and the source. One link row is stored per cited place: role `cites`, the reference (normally a `span:`), the quoted text and the BLAKE3 hash of the cited text when written.

When a footnote gives a quotation and a `span:` reference, a quotation that differs from the available span's full text refuses the write. A citation whose source has yet to arrive can be written as a waiting link. A Markdown link label is display text, including a label in a footnote.

### Cite by quote

A footnote or an excerpt may give a container and a quotation instead of a span:

```markdown
[^2]: "returns the same day" <message:codex:01a20000-0005:msg_01a20000a11>
```

The write finds the quotation in the container's text and stores the exact span. Matching treats any run of whitespace as one space, straight and curly quotes as equal, and `…` (or `...`) as a gap whose pieces must appear in order; nothing else is folded. Several matches are refused with the first candidates as span references; none is refused with `this text is not in message:codex:01a20000-0005:msg_01a20000a11`. The container is a message, block, tool call, document or another record with text of its own; a whole session is refused as not built.

Citing by quote needs no ID typed beyond the container. On a terminal it is the way to make a precise citation: quote the words, or place the whole message as an excerpt and trim its quotation in the working copy ([page-working-copy.md](page-working-copy.md#check-in)).

### How a citation shows

The footnotes of a slot follow it, numbered in the order its text cites them. Each shows the quote, the source line (reference, author, time) and a state mark:

| Mark | `target_state` | Means |
|---|---|---|
| `✓` | `current` | the cited text is there as cited |
| `≠ source changed` | `changed` | the source's text differs from what was cited; both texts are shown |
| `? waiting` | `waiting` | the target is not stored yet; the citation attaches when it arrives |
| `✗ not shown` | `missing` | the target's text cannot be read |
| `withdrawn` | `withdrawn` | the cited annotation was withdrawn; the quote stays |
| `○ outside` | `outside` | a `url:` or other source Polylogue does not hold |

A re-parse that moves the cited text to other offsets shows as `changed`: the citation is not found again at its new place.

The reader computes each state from the cited text. At `--at`, a citation of an annotation family follows the revision that stood at that position. An exact revision or a span in it is visible only once that revision has been written. Captured text is checked against the current index. The contents view counts changed citations without loading entire sessions into memory.

### What a citation proves

A citation of captured text proves what it quoted three ways: the hash of the cited text in the link row; the stored input bytes the message was read from, which are never deleted (`polylogue span:message:codex:01a20000-0005:msg_01a20000a11#c=88-121 read --view trace` walks record → input record → stored bytes → parse version, [reading.md](reading.md#trace)); and the parse version recorded with the citation. When a later reading of the same bytes yields different text, the page shows both, the text as cited and the text now. The quote and hash preserve what was cited whether or not the earlier reading can be run again.

### Citation lines

`read --format citation` emits one footnote per visible verbatim message text block. Each line contains a JSON-quoted string, its byte span within the source block and the BLAKE3 hash of those exact bytes. A message with several blocks can produce several lines. Generated descriptions and alternate renderings have no verbatim source span and are skipped. See [formats and destinations](reading.md#formats-and-destinations).

## When a source changes

Polylogue deletes nothing, so a source never disappears: it changes, is revised or withdrawn, or turns out never to exist.

| Event | Link | Citation |
|---|---|---|
| a re-parse changes the text, or moves its offsets | — | `≠ source changed`: the text as cited and the text there now |
| the annotation is revised | — | a citation names an exact revision and stays `✓` |
| the annotation is withdrawn | marked `withdrawn` | `withdrawn`; the quote stays |
| a target is not stored yet | waiting (for a page, a red link) | `? waiting` |
| a page is renamed or withdrawn | still resolves | — |

The counts of changed citations are in the page's contents ([pages.md](pages.md#reading)) and in the brief of any session in the page's scope.

## Laws

Each law is a property with a test on the Morrow archive through the real daemon.

| Law | Property |
|---|---|
| text-is-source-of-links | the link rows of an annotation equal the references its text parses to, after every write and import |
| cite-by-quote | a footnote giving a message and a quotation stores the exact span; an ambiguous quotation is refused with candidates; a quotation not in the source is refused |
| waiting-citation | a citation of a not-yet-stored message is `waiting`, and gets its state when the message arrives |
