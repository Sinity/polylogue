# Polylogue documentation

Try the [Morrow tour](../README.md#a-tour-on-the-morrow-archive) on synthetic conversations. To use your own history, [start the daemon](installing.md#getting-started) and check [which files it reads](capture.md#locations).

## Pages

### Find an answer and check the evidence

| Question | Guide |
| --- | --- |
| Where did we discuss this? | [Search](search.md) for words or related text. [Query](query.md) by repository, author, date or tool outcome. |
| Did the command actually run? | [Read the conversation](reading.md) and follow a [trace](reading.md#trace) back to its source. |
| Which conversation am I looking at? | [Sessions](sessions.md) explains forks, copies and compaction. [Transcripts](transcripts.md) explains which branch you see. |
| How can I get back here? | Keep an item's [reference](references.md) or save the [query](saved-queries.md) to run again as the archive changes. |
| Why do the totals differ? | Check [session structure](measures.md#session-structure) and [cost and usage](measures.md#cost-and-usage) for the population counted and what remains unknown. |

### Choose an interface

- In a shell, learn [row numbers and the picker](terminal.md), then [enable completion](completion.md).
- For scripts, use the [command and exit code reference](interfaces.md) or the [Python client](../clients/python/README.md).
- For an agent, connect the [MCP server](agents.md#mcp-server), choose [what context to supply](agent-context.md) and check [which sessions are live](live-sessions.md). See [session control](session-control.md) for sending work and [cloud sessions](cloud-sessions.md) for hosted runs.
- In a browser, start with [the web interface](web.md) and its [views](web-views.md). The [browser extension](extension.md) captures conversations from providers.

### Record what you learned

[Annotations](annotations.md) attach decisions and corrections to evidence. [Pages](pages.md) combine text and live query results. See [page text](page-text.md) for syntax and [working copies](page-working-copy.md) for editing in files. For comparisons across many sessions, use [studies](studies.md) and [judgments](judging.md).

### Run an archive

- **Bring in history.** Check [capture and import](capture.md) for each tool. Use a [separate corpus](corpora.md) for public datasets or someone else's traces.
- **Investigate missing results.** Check [source coverage](capture.md#capture-status), [daemon status](operations.md#status) and [query deadlines](query.md#deadlines) before concluding there are no matches.
- **Maintain the archive.** See [configuration](installing.md#configuration), [backup and restore](installing.md#backup-and-restore) and [upgrades](installing.md#upgrades). The [archive format](archive.md) explains what survives an index rebuild.

### Develop Polylogue

Start with [architecture](architecture.md), then [development](development.md), [testing](testing.md) and [repository instructions](../AGENTS.md). For commands in your build, run `polylogue help --all`. For data calculated from stored records, run `polylogue help derived`.

[Primary mode](primary-mode.md) describes proposed integration with [Sinex](https://github.com/Sinity/sinex/blob/master/docs/README.md). [Other proposals](unbuilt.md) are grouped by the feature they would change. Shared storage and query primitives are documented in [Common](https://github.com/Sinity/polylogue-sinex-common).

## Conventions

### Design rules

Each page states what the current build does, in its own words. A design that
is not built goes to [unbuilt.md](unbuilt.md), and moves to its page when it is
built. Task history and
source-session references stay in Beads. Public documentation contains no
private session excerpts or identifiers. A rule that rests on a default the
operator may still change says "(default; open operator question)".

### Generated artifacts

Generated artifacts are changed through their declarations, not by hand.

### Links

Inside the repository, links are relative. Links into Sinex or
polylogue-sinex-common are absolute GitHub URLs on `master`. Headings linked
from another repository keep their wording.
