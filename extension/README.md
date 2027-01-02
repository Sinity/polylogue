# Polylogue browser extension

A Manifest V3 extension that saves ChatGPT, claude.ai, Grok and Gemini
conversations into Polylogue as they change. ChatGPT, claude.ai and Grok
conversations are read from the provider's own API, the same JSON their
exports hold; Gemini, which has no such API, is read from the page.

## How it works

The extension talks only to its native messaging host,
`com.polylogue.browser_capture`, which is the `polylogue` binary. Chrome
starts the host only for the extension IDs its manifest names, so there is no
token or pairing step.

- When a conversation page stops changing (and is not still
  answering), the extension fetches the conversation and hands the host one
  capture. The host appends it to the conversation's capture log in the spool,
  `$XDG_STATE_HOME/polylogue/browser-capture/<provider>/`, and answers only
  once the file is synced. The daemon reads the spool like any location.
- The host inspects that exact reading and lists the files it names. Each
  retrieval streams through the page to a separate immutable file beside the
  log. Its descriptor names the source receipt, slot and observed scope.
  A late download never restates the conversation. The host says which files
  have a stored result, so a lost reply or a restart does not fetch a body
  again.
- The extension commits the capture and its unique observation ID to IndexedDB
  before delivery. It retries those exact bytes until acknowledged or refused.
  Waiting originals survive restart, and the popup can export refused ones.
  Drain earlier extension queues before updating. Any pending old entries
  with unknown delivery remain available for export.
- A page is announced only when the conversation's text on it changes, and a
  conversation whose content has not changed since its last capture is not
  captured again, across restarts too (the comparison ignores the order of
  ChatGPT's `safe_urls`, which the provider reshuffles on
  every read). Open chat tabs are checked every 15 minutes as well.
- Reads (what the archive holds of a conversation, whether the daemon runs)
  go from the host to the daemon. While the daemon does not answer (stopped,
  or busy), captures are still stored, and what the archive holds is shown
  as unknown.

## Provider imports

`polylogue import chatgpt` (or `claude-ai`, `grok`; `--since DATE` limits
it) asks the extension to capture a provider's older conversations.
The job lives in Polylogue: the extension claims it, pages through the
provider's conversation list in an open tab of that provider (or a background
tab it opens and closes), captures each conversation the archive lacks or
holds an older copy of, and reports where it got to. A restarted extension
continues from there. Running the import again shows how far the job got, and
`polylogue import_jobs` lists every job;
`polylogue import chatgpt --cancel` stops it and `--wait 10m` waits for it.

The popup shows running imports first. Expand **older imports** for the
rest of that page. For imports, approvals and chat actions, **Partial list**
keeps available results visible and explains gaps. **More** requests only
the next page of that list. Choose **First page** to resume updates for
that list. If the daemon disconnects or refuses a listing, the popup
reports the failure. A successful empty list needs no attention.

## Chat actions

`polylogue start "TEXT" --in chatgpt` asks the extension to draft a new
ChatGPT conversation (`--model`, `--effort`, `--project`, `--attach FILE`);
`--submit` sends it. `polylogue SESSION send "TEXT"` on a ChatGPT session, or
on a pasted conversation URL, writes a turn into that conversation. The
archive setting `browser.actions` must be `on` (`polylogue set
browser.actions on`); setting it to anything else stops the extension from
taking more. A turn into an existing conversation, and a submit asked for by
anyone but the operator, waits for the operator's answer: **Allow** or
**Deny** in the extension's popup, or `polylogue SESSION answer allow|deny`.
The extension works in a background tab, leaves a draft open there, and
captures the conversation after a send.
`polylogue 'deliveries where NOT chat_state:unknown'` lists the turns and where each
stands. Over MCP these are the `send` and `start`
steps of `polylogue_act`.

## The in-page button

On a chat page, the Polylogue button (Alt+P) shows whether the conversation
is in the archive, captures it on request, and saves a selected passage as a
note: select text inside one message, write the note and choose **Save note**.
The quote, the note and the message's provider, conversation and message IDs
are kept; the daemon checks that the message belongs to that archived
conversation, so capture the conversation first. Retrying a save sends the
same note ID, so a note is never saved twice. A note shows beside its
message in `polylogue session:ORIGIN:ID read`, and
`polylogue 'annotations where kind:note'` lists every note.

## Install

1. In `chrome://extensions`, enable Developer mode and choose **Load
   unpacked** on the package's `share/polylogue/extension` directory. The
   Home Manager module links it at `$XDG_DATA_HOME/polylogue/extension`.
2. Register the host if Home Manager did not write its manifest:

   ```bash
   polylogue install chrome
   ```

   `polylogue install chrome --remove` takes it out again.
3. Run the daemon (`polylogue daemon`) so captures are read.

## Develop

```bash
npm --prefix extension ci
npm --prefix extension run check
```

The tests run the background against a fake Chrome whose native messaging
host speaks the real frames, and the page scripts in jsdom pages; inputs are
synthetic.

Packaging commands, artifact versions and source release updates are described in [Development](../docs/development.md). The build preserves source files and current provider registration.
