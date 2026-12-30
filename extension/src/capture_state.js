// What is known about the capture of the conversation on a page, as one
// value from a closed set. The background's page answer, the host's answer
// about conversations and the extension's last capture are read here and
// nowhere else. Loaded as a classic script by the popup and the in-page
// panel, and imported for its global by the service worker.
(function (root) {
  const states = {
    // The extension's background did not answer about the page.
    COULD_NOT_CHECK: "could_not_check",
    NOT_A_CHAT_PAGE: "not_a_chat_page",
    NO_CONVERSATION_OPEN: "no_conversation_open",
    // The extension is capturing the conversation now.
    CAPTURING: "capturing",
    // The messaging host is not installed for this browser.
    HOST_NOT_INSTALLED: "host_not_installed",
    // The messaging host is installed and failed to answer.
    HOST_DID_NOT_ANSWER: "host_did_not_answer",
    // The daemon has read a capture of the conversation.
    IN_ARCHIVE: "in_archive",
    // As above, and it found no message in it.
    IN_ARCHIVE_EMPTY: "in_archive_empty",
    // As above, and that capture names files whose bytes are not in yet.
    IN_ARCHIVE_FILES_DOWNLOADING: "in_archive_files_downloading",
    IN_ARCHIVE_FILES_MISSING: "in_archive_files_missing",
    // The archive holds the text shown on the page, without provider structure.
    IN_ARCHIVE_RENDERED: "in_archive_rendered",
    // A capture is in the spool and the daemon, which answers, has not read it.
    STORED_BEING_READ: "stored_being_read",
    // A capture is in the spool and the daemon does not answer.
    STORED_DAEMON_NOT_ANSWERING: "stored_daemon_not_answering",
    // The daemon rejected the stored capture.
    STORED_REJECTED: "stored_rejected",
    // Nothing is held, or nothing is known to be, and the last capture failed
    // or Polylogue refused it.
    LAST_CAPTURE_FAILED: "last_capture_failed",
    LAST_CAPTURE_REFUSED: "last_capture_refused",
    // The daemon answers and nothing holds the conversation.
    NOT_CAPTURED: "not_captured",
    // Nothing is in the spool and the daemon does not answer.
    DAEMON_DID_NOT_ANSWER: "daemon_did_not_answer",
  };

  /**
   * The capture state of a page. `page` is the background's answer about a
   * tab: `{provider, conversation, capturing, host, daemon, state, messages, downloading, last}`,
   * or `{error}` when it could not answer, or null for no page. `host` is
   * `ok`, `missing` or `failed`; `daemon`, `state` and `downloading` are the
   * host's answer about the conversation; `last` is the extension's last
   * capture of it. What is held comes before how the last capture went.
   */
  function of(page) {
    if (page?.capturing) return states.CAPTURING;
    if (page?.error) return states.COULD_NOT_CHECK;
    if (!page?.provider) return states.NOT_A_CHAT_PAGE;
    if (!page.conversation) return states.NO_CONVERSATION_OPEN;
    if (page.host === "missing") return states.HOST_NOT_INSTALLED;
    if (page.host !== "ok") return states.HOST_DID_NOT_ANSWER;
    if (page.state === "archived") {
      if (page.messages === 0) return states.IN_ARCHIVE_EMPTY;
      if (page.downloading) return states.IN_ARCHIVE_FILES_DOWNLOADING;
      if (page.files_missing) return states.IN_ARCHIVE_FILES_MISSING;
      return page.rendered_turns ? states.IN_ARCHIVE_RENDERED : states.IN_ARCHIVE;
    }
    if (page.rejected) return states.STORED_REJECTED;
    if (page.state === "spooled") return page.daemon === "running" ? states.STORED_BEING_READ : states.STORED_DAEMON_NOT_ANSWERING;
    if (page.last?.outcome === "failed") return states.LAST_CAPTURE_FAILED;
    if (page.last?.outcome === "refused") return states.LAST_CAPTURE_REFUSED;
    if (page.state === "missing") return states.NOT_CAPTURED;
    return states.DAEMON_DID_NOT_ANSWER;
  }

  // The label may give precedence to an empty conversation. Its files
  // still need retrieval even if no message was read.
  function needsFiles(page) {
    return page.state === "archived" && (page.downloading === true || page.files_missing === true);
  }

  function hostFailure(error) {
    return {
      host: error.code === "host_missing" ? "missing" : "failed", daemon: "unknown",
      host_reason: error.message !== error.code ? error.message : null,
    };
  }

  /** The host could not use the daemon: it is down, opening, stopping or
   *  stopped for a storage failure (`not_running`), speaks another socket
   *  protocol (`daemon_protocol_mismatch`), each with the reason in the
   *  message, or did not answer the exchange (`daemon_required`). */
  function daemonUnreachable(error) {
    return ["not_running", "daemon_protocol_mismatch", "daemon_required"].includes(error.code);
  }

  /** Joins the spool's facts and the daemon's reply in the order asked. */
  async function conversations(host, provider, ids) {
    const spool = await host.spooled(provider, ids);
    let archive = null;
    try { archive = await host.call("internal conversations", { provider, ids }); }
    catch (error) { if (!daemonUnreachable(error)) throw error; }
    return ids.map((conversation, i) => {
      const row = archive?.conversations?.[i];
      if (archive && (row?.id !== conversation || (archive.provider && archive.provider !== provider))) {
        throw new Error("Polylogue returned a different conversation.");
      }
      const state = row?.messages != null ? "archived" : spool.spooled[i] ? "spooled" : archive ? "missing" : "unknown";
      return {
        provider, conversation, host: "ok", daemon: archive ? "running" : "no_answer", state,
        session: row?.session, messages: row?.messages, last_captured_at: row?.last_captured_at,
        downloading: row?.downloading, files_missing: row?.files_missing, rendered_turns: row?.rendered_turns,
      };
    });
  }

  /** A cheap setting read shows whether the daemon answers and actions are on. */
  async function status(host) {
    try {
      const setting = await host.call("set", { key: "browser.actions" });
      return { host: "ok", daemon: "running", chat_actions: setting.value?.type === "boolean" && setting.value.value === true };
    } catch (error) {
      if (!daemonUnreachable(error)) return hostFailure(error);
      return { host: "ok", daemon: "no_answer", daemon_reason: error.message, chat_actions: false };
    }
  }

  /** Whether the daemon has read a capture of the conversation. */
  function inArchive(state) {
    return state === states.IN_ARCHIVE || state === states.IN_ARCHIVE_EMPTY || state === states.IN_ARCHIVE_RENDERED
      || state === states.IN_ARCHIVE_FILES_DOWNLOADING || state === states.IN_ARCHIVE_FILES_MISSING;
  }

  /** Whether a capture of the conversation is in the archive or the spool. */
  function holdsCapture(page) {
    const state = of(page);
    return inArchive(state) || state === states.STORED_BEING_READ || state === states.STORED_DAEMON_NOT_ANSWERING;
  }

  // A failed request leaves Capture available for a retry.
  function canCapture(page) {
    return !page?.capturing && Boolean(page?.conversation || page?.error);
  }

  root.polylogueCaptureState = Object.freeze({
    ...states, STATES: Object.freeze(Object.values(states)),
    of, inArchive, holdsCapture, needsFiles, canCapture, conversations, status, hostFailure,
  });
})(globalThis);
