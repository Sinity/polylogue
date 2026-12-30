// What the popup and the in-page panel say about the page's conversation
// and about Polylogue, in plain words. Loaded as a classic script by both.
(function (root) {
  function providerName(provider) {
    return root.polylogueProviders[provider]?.label || provider || "this site";
  }

  function ago(at) {
    const ms = Date.now() - Date.parse(at || "");
    if (!Number.isFinite(ms)) return "";
    if (ms < 60_000) return "just now";
    if (ms < 3_600_000) return `${Math.floor(ms / 60_000)} min ago`;
    if (ms < 86_400_000) return `${Math.floor(ms / 3_600_000)} h ago`;
    return new Date(at).toLocaleString();
  }

  // `page` is the background's answer about a tab (see capture_state.js).
  // Answers the capture state with the words for it: what is held is the
  // label, and a failed last capture is a line under it.
  function conversation(page) {
    const states = root.polylogueCaptureState;
    const state = states.of(page);
    const last = page?.last;
    const failed = last?.outcome === "failed" || last?.outcome === "refused";
    const tries = last?.attempts > 1 ? ` (${last.attempts} attempts in a row)` : "";
    const lastLine = last ? `Last capture ${ago(last.at)}: ${last.text}${tries}` : "";
    const lastOrFailureLine = failed ? `The last capture ${last.outcome === "refused" ? "was refused" : "failed"} ${ago(last.at)}: ${last.text}${tries}` : lastLine;
    const rejection = page?.rejected && [page.rejected, failed && lastOrFailureLine].filter(Boolean).join(" · ");
    const rejectedLine = rejection && `Latest stored capture rejected by the parser: ${rejection}`;
    const said = (tone, label, detail) => rejectedLine && states.inArchive(state)
      ? { state, tone: "warn", label, detail: rejectedLine }
      : { state, tone, label, detail };
    switch (state) {
      case states.COULD_NOT_CHECK:
        return said("bad", "The extension could not check this page", String(page.error));
      case states.NOT_A_CHAT_PAGE:
        return said("neutral", "Not a chat page", "");
      case states.NO_CONVERSATION_OPEN:
        return said("neutral", `${providerName(page.provider)}: no conversation open`, "");
      case states.CAPTURING:
        return said("neutral", "Capturing…", lastOrFailureLine);
      case states.HOST_NOT_INSTALLED:
        return said("bad", "Polylogue is not installed for this browser", "Run `polylogue install chrome`.");
      case states.HOST_DID_NOT_ANSWER:
        return said("bad", "Polylogue did not answer", [
          page.host_reason, rejectedLine || lastOrFailureLine,
        ].filter(Boolean).join(" · "));
      case states.IN_ARCHIVE_RENDERED:
        return said("warn", "Rendered turns archived", lastOrFailureLine);
      case states.IN_ARCHIVE:
        return said(failed ? "warn" : "ok", `In the archive: ${page.messages} message${page.messages === 1 ? "" : "s"}`, lastOrFailureLine);
      case states.IN_ARCHIVE_EMPTY:
        return said("warn", "In the archive, but without any message", lastOrFailureLine);
      case states.IN_ARCHIVE_FILES_DOWNLOADING:
        return said("warn", "Conversation archived; attachment downloads pending", lastOrFailureLine);
      case states.IN_ARCHIVE_FILES_MISSING:
        return said("warn", "Conversation archived; attachment bytes missing", lastOrFailureLine);
      case states.STORED_REJECTED:
        return said("bad", "Stored, but rejected by the parser", rejection);
      case states.STORED_BEING_READ:
        return said(failed ? "warn" : "ok", "Stored; Polylogue is reading it", lastOrFailureLine);
      case states.STORED_DAEMON_NOT_ANSWERING:
        return said("warn", "Stored; Polylogue reads it when its daemon answers", lastOrFailureLine);
      case states.LAST_CAPTURE_FAILED:
        return said("bad", "The last capture failed", lastLine);
      case states.LAST_CAPTURE_REFUSED:
        return said("bad", "Polylogue refused the last capture", lastLine);
      case states.NOT_CAPTURED:
        return said("warn", "Not captured yet", lastLine
          || (page.temporary ? `${providerName(page.provider)} does not keep a temporary chat.` : ""));
      case states.DAEMON_DID_NOT_ANSWER:
        return said("warn", "The daemon did not answer", lastLine || "It is stopped (start it with `polylogue daemon`) or busy.");
      default:
        throw new Error(`unknown capture state: ${state}`);
    }
  }

  // A file's size as a person reads it: 900 bytes, 12.5 KB, 3.1 MB.
  function size(bytes) {
    if (!Number.isFinite(bytes)) return "size unknown";
    if (bytes < 1000) return `${bytes} byte${bytes === 1 ? "" : "s"}`;
    if (bytes < 1_000_000) return `${(bytes / 1000).toFixed(1)} KB`;
    return `${(bytes / 1_000_000).toFixed(1)} MB`;
  }

  // The toolbar badge for the same state: a mark only where something is not
  // as it should be, and the words as its title.
  const BADGES = { bad: ["!", "#ad2f2f"], warn: ["…", "#9a5b00"] };
  function badge(page) {
    const { tone, label } = conversation(page);
    const [text, color] = BADGES[tone] || ["", "#59636e"];
    return { text, color, title: page?.provider ? `Polylogue: ${label}` : "Polylogue" };
  }

  root.polylogueWording = Object.freeze({ conversation, badge, providerName, ago, size });
})(globalThis);
