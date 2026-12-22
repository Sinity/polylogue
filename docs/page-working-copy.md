# The page working copy

A page's working copy is the page as one Markdown file: what `read --format markdown` prints for a page, what `edit` opens in your editor, and what `import FILE.md` checks in. It reads as plain Markdown, diffs line by line and survives any editor and any agent's file tools. The file is a working copy, never a second store. This page owns editing in your editor, the format, check-in, and importing other Markdown. The page model is [pages.md](pages.md); the text grammar inside the file is [page-text.md](page-text.md). Further design of the format and of writing pages out as files is in [unbuilt.md](unbuilt.md#page-working-copy).

## Editing in your editor

`edit` takes its text or nothing ([interfaces.md](interfaces.md#verb-words)). With no text, on a terminal, it writes the selection to a private temporary file, opens `$VISUAL` or `$EDITOR`, and checks the file in when the editor exits:

| Selection | The file |
|---|---|
| a page | its working copy |
| one note | its text, with one slot comment |
| several notes | one file with a slot comment before each note's text |

- `polylogue page:flaky-ci edit` opens the page; `polylogue annotation:01JE4K8P edit` one note; `polylogue 'annotations where kind:lesson repo:here' edit` several.
- **An unchanged file writes nothing.** A changed file is checked in as one request.
- **Refused parts reopen.** When any part is refused because its base changed, the editor opens the file again with the refused parts, named in the file's header after `# refused because the base changed:`, and your text kept. The parts that were not refused are already committed; closing the file unchanged leaves the refused ones unwritten.
- **Off a terminal, and over MCP,** `edit` without text opens no editor. The same work with a file is `polylogue page:flaky-ci read --format markdown > flaky-ci.md`, then `polylogue import flaky-ci.md`, or `polylogue page:flaky-ci edit - < flaky-ci.md`. Agents and scripts use those.
- A note whose whole new text is one verb word is written `edit 'read.'` or `edit -`; `--explain` shows which reading a line got ([terminal.md](terminal.md#explain)).

## The format

`polylogue page:flaky-ci read --format markdown > flaky-ci.md` prints the working copy, and `polylogue page:flaky-ci edit - < flaky-ci.md` or `polylogue import flaky-ci.md` checks it in. One printer and one parser (`crates/model/src/markdown.rs`) write and read it:

```markdown
---
page: flaky-ci
title: Why is CI flaky on Fridays?
record: page:01JA9XK2MV@01JA9XK2MV
---

<!-- slot 1ab2@1ab2 heading -->
## Evidence

<!-- slot 7q2m@7q2n text annotation:3fq7@3fq9 · finding · by agent -->
weekday_offset() compared with `>=`.[^1]

[^1]: "uses >=" <span:message:codex:01a20000-0005:msg_01a20000a11#c=88-121>

<!-- slot 9kd2@9kd2 excerpt -->
> Found a bug …
— user, time unknown · message:codex:example · current
```

- Each slot comment names the slot's exact revision; a text slot also names the exact annotation revision it shows. Those are the bases check-in expects.
- Check-in compares each block with the revision it names and sends only the changed ones, each with its own text, as one request with one undo line: a changed text revises its annotation, a changed heading revises its slot, a changed `title` revises the page record. A block whose base is no longer current is refused alone (`refused` in the reply, naming the current revision); the others commit.
- Everything up to the next slot comment belongs to a slot, so a paragraph added under a note is part of that note. A slot comment inside a CommonMark code block or a generated region is content. A shorter fence inside a longer example does not end it.
- Generated regions are never checked in. An unchanged file is refused with `nothing to check in`.
- The editor and `import FILE.md` check in new paragraphs before the first slot or after a heading, moved slots and narrowed current excerpts. The source line identifies the original. The writer checks the quote against the stored reference and hash, independent of edits to that line.

## Check-in

`polylogue import flaky-ci.md` recognises the header and checks the file in as one request, committed or refused element by element, with one undo line for everything it wrote. `edit` does the same when the editor exits.

| In the file | Check-in |
|---|---|
| text under a slot comment changed | a revision of the annotation; if the revision it names is no longer current, that element alone is refused, naming the current revision |
| the `title` changed | a revision of the page record |
| a paragraph with no slot comment, before the first slot or after a heading | a new note and its slot there |
| a heading changed or added | a heading slot revised or written |
| a slot comment in a new place | a slot move |
| a slot comment gone | nothing; the reply says how many slots are missing and not withdrawn |
| a current excerpt's quote trimmed | the excerpt narrows to the trimmed text; text that is not in the source is refused |
| a footnote giving a container and a quote | the exact span is found in that container ([page-text.md](page-text.md#cite-by-quote)) |
| a generated region edited | ignored |

The reply also prints an undo command carrying the exact written references on standard input to `polylogue - withdraw --all`.

Reading a page out and checking it in unchanged writes nothing. Per-element refusal is the same per-line refusal annotation lines get ([annotations.md](annotations.md#annotation-lines)).

## Importing Markdown

`import FILE.md` of a file without Polylogue's header makes a page from it, named by the file:

- headings become sections and paragraphs notes, one slot each;
- Markdown links to other files imported in the same request become page links; `[[Name]]` and `[[Name|text]]` become page links, red until those pages exist;
- URLs become `url:` links;
- footnotes become citations of outside sources, shown `○ outside`, unless they name Polylogue references, which resolve and are checked like any citation;
- front-matter `title` and `tags` become the title and tags; front-matter `aliases` are ignored with a note, since a page has one name;
- local images are not copied; their links stay as text.

`import DIR` imports every `.md` file in the directory as a page and resolves links among them. This is how an existing Markdown wiki or notes folder comes in: `polylogue import ~/notes/parser.md`, `polylogue import ~/vault/`. A wiki whose articles cite its own source pages by URL keeps those citations as outside `url:` citations, marked not checked. Nothing is imported unless someone runs `import`.

## Laws

Each law is a property with a test on the Morrow archive through the real daemon.

| Law | Property |
|---|---|
| checkout-checkin | `read --format markdown`, an edit of one element and `import` write one revision; with that element's base moved it alone is refused; a moved slot comment becomes a move, a new paragraph a note slot |
| working-copy-roundtrip | reading a page to Markdown and checking it in unchanged writes nothing |
| excerpt-trim-narrows | trimming an excerpt's quote in the working copy narrows the span; adding a word not in the source is refused |
| edit-opens-editor | `edit` with no text on a terminal checks in what the editor saved and reopens refused elements |
| markdown-import | a plain Markdown file with headings, a wikilink and a footnote becomes a page with sections, a red link and an outside citation |
