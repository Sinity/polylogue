// Gemini, read through the page's own data calls with the page's sign-in:
// the `batchexecute` endpoint, which answers named calls. `hNvQHb` gives a
// conversation's turns, newest first, a page at a time; `MaZiqc` lists the
// conversations, newest first. The capture holds those answers as the page
// receives them. When the data call cannot be read, the conversation the
// page shows is read from its elements instead, a capture of partial
// fidelity that any capture through the data outranks.
(function () {
  const request = (...args) => (globalThis.polylogueFetch || fetch)(...args);
  const TURNS = "user-query, model-response";
  // Turns asked for per call; the reply names a continuation while more remain.
  const TURN_PAGE = 100;
  // Conversations asked for per list call, as the page itself asks.
  const LIST_PAGE = 60;
  // The list call's options, as the page sends them.
  const LIST_OPTIONS = [null, null, 1, null, null, null, null, null, null, 1];
  // The conversation call's options after the continuation, as the page sends them.
  const TURN_OPTIONS = [1, [1], [4, 12], null, 1];

  const site = globalThis.polylogueConversation("gemini");

  // The settings the page's own calls carry: its sign-in token (`SNlM0e`),
  // its build (`cfb2h`) and its session (`FdrFJe`), from the page's inline
  // configuration. Without the token the page is signed out.
  function settings() {
    const text = [...document.scripts].map((script) => script.textContent || "").join("\n");
    const value = (key) => text.match(new RegExp(`"${key}":"([^"]*)"`))?.[1] ?? null;
    const token = value("SNlM0e");
    return token ? { token, build: value("cfb2h"), session: value("FdrFJe") } : null;
  }

  /**
   * One named call: `{payload}` with its answer, or `{failed}`. The reply is
   * a sequence of length-prefixed JSON arrays; the call's answer is the JSON
   * text in its `wrb.fr` entry.
   */
  async function call(name, args) {
    const page = settings();
    if (!page) return { failed: { status: 401, error: "signed_out" } };
    const query = new URLSearchParams({ rpcids: name, "source-path": location.pathname, hl: "en", rt: "c" });
    if (page.build) query.set("bl", page.build);
    if (page.session) query.set("f.sid", page.session);
    const response = await request(`/_/BardChatUi/data/batchexecute?${query}`, {
      method: "POST",
      credentials: "include",
      cache: "no-store",
      headers: { "content-type": "application/x-www-form-urlencoded;charset=UTF-8" },
      body: new URLSearchParams({ "f.req": JSON.stringify([[[name, JSON.stringify(args), null, "generic"]]]), at: page.token }),
    });
    if (response.status === 429 || response.status >= 500) return { failed: { status: response.status, retry_after: response.headers.get("retry-after") } };
    if (!response.ok) return { failed: { status: response.status, error: `gemini_http_${response.status}` } };
    const payload = answerOf(await response.text(), name);
    return payload === undefined ? { failed: { status: 502, error: "gemini_reply_unreadable" } } : { payload };
  }

  function answerOf(text, name) {
    for (const line of text.split("\n")) {
      if (!line.startsWith("[")) continue;
      let entries;
      try { entries = JSON.parse(line); } catch { continue; }
      for (const entry of Array.isArray(entries) ? entries : []) {
        if (entry?.[0] !== "wrb.fr" || entry[1] !== name || typeof entry[2] !== "string") continue;
        try { return JSON.parse(entry[2]); } catch { return undefined; }
      }
    }
    return undefined;
  }

  const rowId = (row) => (typeof row?.[0] === "string" ? row[0].replace(/^c_/, "") : null);

  function updatedAt(row) {
    const seconds = row?.[5]?.[0];
    if (!Number.isFinite(seconds)) return null;
    return new Date(seconds * 1000 + Math.floor((row[5][1] || 0) / 1e6)).toISOString();
  }

  /** The conversation's turns through the data calls, every page of them. */
  async function turnsOf(id) {
    const turns = [];
    let next = null;
    do {
      const { payload, failed } = await call("hNvQHb", [`c_${id}`, TURN_PAGE, next, ...TURN_OPTIONS]);
      if (failed) return { failed };
      if (!Array.isArray(payload?.[0])) return { failed: { status: 502, error: "gemini_reply_unreadable" } };
      turns.push(...payload[0]);
      next = typeof payload[1] === "string" && payload[1] ? payload[1] : null;
    } while (next);
    return { turns };
  }

  async function listPage(position) {
    const { payload, failed } = await call("MaZiqc", [LIST_PAGE, position || null, LIST_OPTIONS]);
    if (failed) return { failed };
    if (!Array.isArray(payload)) return { failed: { status: 502, error: "gemini_list_unreadable" } };
    const rows = Array.isArray(payload[2]) ? payload[2] : [];
    const next = typeof payload[1] === "string" && payload[1] ? payload[1] : null;
    return { rows, next };
  }

  async function rowOf(id) {
    const visited = new Set();
    let position = null;
    do {
      if (visited.has(position)) return { failed: { status: 502, error: "gemini_list_repeated_position" } };
      visited.add(position);
      const { rows, next, failed } = await listPage(position);
      if (failed) return { failed };
      const row = rows.find((item) => rowId(item) === id);
      if (row) return { row };
      position = next;
    } while (position);
    return { row: null };
  }

  // The page's elements for a prompt and an answer, when the data call failed.
  function shownTurns() {
    return [...document.querySelectorAll(TURNS)].map((element) => {
      const content = element.querySelector("message-content, .message-content, [data-message-content]") || element;
      return {
        provider_turn_id: element.getAttribute("data-message-id") || null,
        role: element.localName === "user-query" ? "user" : "assistant",
        text: (content.innerText || content.textContent || "").replace(/[ \t]+\n/g, "\n").trim(),
      };
    }).filter((turn) => turn.text);
  }

  // A turn the page marks with its message's ID. An unmarked one names no
  // message, so it takes no note.
  function messageAt(node) {
    const element = (node?.nodeType === 1 ? node : node?.parentElement)?.closest("[data-message-id]");
    return element ? { element, id: element.getAttribute("data-message-id") } : null;
  }

  // The conversation's title as the page's own list of conversations shows it.
  function shownTitle(id) {
    if (!/^[A-Za-z0-9_-]+$/.test(id)) return null;
    const link = document.querySelector(`a[href$="/${site.path}/${id}"]`);
    const title = (link?.innerText || link?.textContent || "").trim();
    return title || null;
  }

  async function fetchConversation(id) {
    const conversation = id || site.conversationId(location.href);
    if (!conversation) return { status: 404, error: "no_conversation_on_page" };
    const url = site.pageUrl(conversation);
    const { turns, failed } = await turnsOf(conversation);
    if (!failed) {
      const { row, failed: listFailure } = await rowOf(conversation);
      if (listFailure) return listFailure;
      return {
        status: 200,
        info: { id: conversation, temporary: false, url },
        body: new Blob([JSON.stringify({ conversation: row, turns })], { type: "application/json" }),
      };
    }
    // A provider asking to wait is obeyed; it is no reason to read the page.
    if (failed.status === 429 || failed.status >= 500) return failed;
    const shown = site.conversationId(location.href) === conversation ? shownTurns() : [];
    if (!shown.length) return failed;
    return {
      status: 200,
      info: {
        id: conversation,
        temporary: false,
        url: location.href,
        session: {
          provider: "gemini",
          provider_session_id: conversation,
          title: shownTitle(conversation),
          turns: shown.map((turn, ordinal) => ({ ...turn, ordinal })),
        },
      },
    };
  }

  async function list(position) {
    const { rows, next, failed } = await listPage(position);
    if (failed) return failed;
    const conversations = rows.filter((row) => rowId(row)).map((row) => ({
      id: rowId(row),
      title: typeof row[1] === "string" ? row[1] : null,
      updated_at: updatedAt(row),
    }));
    return { status: 200, info: { conversations, next, done: !next, newest_first: true } };
  }

  // File addresses in a conversation are on Google's content host, which
  // refuses the page's reads; the capture keeps their names and addresses.
  async function fetchFile() {
    return { status: 404, error: "no_download_for_file" };
  }

  function generating() {
    return Boolean(document.querySelector('button[aria-label="Stop response"]'));
  }

  globalThis.polylogueProvider = {
    ...site, fetchConversation, list, fetchFile, generating, messageAt,
  };
})();
