// ChatGPT, read from its own API with the page's sign-in: the conversation
// JSON the export holds, the conversation list, and the files a
// conversation names. Requests from a content script go out as the page's.
(function () {
  const request = (...args) => (globalThis.polylogueFetch || fetch)(...args);
  const PAGE_SIZE = 28;
  // The conversation list comes in four partitions: archived or not,
  // starred or not. A list position is `<partition>:<offset>`.
  const PARTITIONS = [
    { archived: false, starred: false },
    { archived: false, starred: true },
    { archived: true, starred: false },
    { archived: true, starred: true },
  ];

  function conversationId(url) {
    const parts = new URL(url).pathname.split("/").filter(Boolean);
    const at = parts.indexOf("c");
    return at >= 0 && parts[at + 1] ? parts[at + 1] : null;
  }

  function temporary(url) {
    return new URL(url).searchParams.get("temporary-chat") === "true";
  }

  // A temporary chat never shows its ID in the address; the page fetched
  // its conversation by ID, and the browser's resource entries name it. The
  // page reads either the whole conversation or, in its paged layout,
  // `/backend-api/conversations/<id>?num_turns=…`. The entries are observed
  // as they come: the browser's own list of them stops when it is full.
  let lastFetched = null;
  function noteFetched(entries) {
    for (const entry of entries) {
      const url = new URL(entry.name, location.href);
      const id = url.origin === location.origin
        && url.pathname.match(/^\/backend-api\/conversations?\/([A-Za-z0-9-]+)\/?$/)?.[1];
      if (id) lastFetched = id;
    }
  }
  const fetches = new PerformanceObserver((list) => noteFetched(list.getEntries()));
  fetches.observe({ type: "resource", buffered: true });

  function temporaryId() {
    noteFetched(fetches.takeRecords());
    return lastFetched;
  }

  // The conversation's own page: this one, or where it would open.
  function pageUrl(id) {
    return conversationId(location.href) === id ? location.href : `${location.origin}/c/${encodeURIComponent(id)}`;
  }

  async function currentConversation() {
    const id = conversationId(location.href);
    if (id) return { id, temporary: false };
    if (temporary(location.href)) return { id: temporaryId(), temporary: true };
    return { id: null, temporary: false };
  }

  // The failure record for a response that asks to try again later.
  function retryLater(response) {
    return { status: response.status, retry_after: response.headers.get("retry-after") };
  }

  // Each response carries the scope observed for that request. Even an
  // empty list can establish or contradict an import's account binding.
  async function signIn() {
    const response = await request("/api/auth/session", { credentials: "include", cache: "no-store" });
    if (response.status === 429 || response.status >= 500) return { failed: retryLater(response) };
    let session = response.ok ? await response.json().catch(() => null) : null;
    const refreshed = Boolean(session?.accessToken);
    if (!refreshed) {
      try {
        const page = JSON.parse(document.getElementById("client-bootstrap")?.textContent || "null");
        const fromPage = page?.session || page;
        if (fromPage?.accessToken) session = fromPage;
      } catch { /* The page's own startup data is optional. */ }
    }
    const token = session?.accessToken;
    if (!token) {
      // A refusal other than "not signed in" (a challenge page, say) is
      // reported as what it is, not as a signed-out browser.
      if (!response.ok && response.status !== 401) {
        return { failed: { status: response.status, error: `chatgpt_http_${response.status}` } };
      }
      return { failed: { status: 401, error: "signed_out" } };
    }
    const found = { Authorization: `Bearer ${token}` };
    if (session.account?.id) found["ChatGPT-Account-Id"] = session.account.id;
    // Startup data can still recover a conversation. It cannot establish
    // that the same workspace remains selected for a later file request.
    const scope = refreshed ? [session.user?.id, session.account?.id].filter(Boolean).join("/") || null : null;
    return { headers: found, scope };
  }

  async function actionScope({ action, generation, prepared }) {
    const { failed, scope } = await signIn();
    // Both scripts run in this extension's isolated world. Navigation
    // replaces the document and loses the prepared run, even on the same URL.
    const run = globalThis.__polylogueChatAttachments;
    if (!run || run.actionId !== action || run.runId !== generation || (prepared && !run.verify)) {
      return { status: 409, error: "chat_document_changed" };
    }
    if (prepared) run.verify();
    return failed || (scope ? { status: 200, info: { scope } } : { status: 409, error: "provider_scope_unknown" });
  }

  async function checkScope(scope) {
    const { failed, scope: observed } = await signIn();
    if (failed || observed !== (scope ?? null)) {
      const error = new Error(failed?.error || "provider_scope_changed");
      error.status = failed?.status || 409;
      error.retryAfter = failed?.retry_after;
      throw error;
    }
  }

  async function api(path, scope) {
    const { headers, scope: observed, failed: unsigned } = await signIn();
    if (unsigned) return { failed: unsigned };
    if (scope && observed !== scope) return { failed: { status: 409, error: "provider_scope_changed" } };
    const response = await request(path, { credentials: "include", cache: "no-store", headers });
    if (response.status === 429 || response.status >= 500) return { failed: retryLater(response) };
    if (!response.ok) return { failed: { status: response.status, error: `chatgpt_http_${response.status}` } };
    return { response, observed };
  }

  async function fetchConversation(id, scope) {
    const current = id ? { id, temporary: false } : await currentConversation();
    if (!current.id) return { status: 404, error: "no_conversation_on_page" };
    const { response, failed, observed } = await api(`/backend-api/conversation/${encodeURIComponent(current.id)}`, scope);
    if (failed) return failed;
    return {
      status: 200,
      info: { id: current.id, scope: observed, temporary: current.temporary, url: current.temporary ? location.href : pageUrl(current.id) },
      body: response,
    };
  }

  async function list(position) {
    const [partition, offset] = String(position || "0:0").split(":").map((n) => Number.parseInt(n, 10));
    const flags = PARTITIONS[partition];
    if (!flags || !Number.isSafeInteger(offset)) return { status: 400, error: "unknown_list_position" };
    const query = new URLSearchParams({
      offset: String(offset), limit: String(PAGE_SIZE), order: "updated",
      is_archived: String(flags.archived), is_starred: String(flags.starred),
    });
    const { response, failed, observed } = await api(`/backend-api/conversations?${query}`);
    if (failed) return failed;
    const page = await response.json();
    if (!Array.isArray(page?.items) || page.items.some((item) => typeof item?.id !== "string" || !item.id)) return { status: 422, error: "chatgpt_bad_conversation_list" };
    const items = page.items;
    const conversations = items.map((item) => ({
      id: item.id,
      title: typeof item.title === "string" ? item.title : null,
      updated_at: time(item.update_time),
    }));
    const next = offset + items.length;
    // Without a total, only a short page ends the partition.
    const partitionDone = items.length === 0
      || (Number.isFinite(page.total) ? next >= page.total : items.length < PAGE_SIZE);
    const last = partition === PARTITIONS.length - 1;
    const done = partitionDone && last;
    const following = last ? null : `${partition + 1}:0`;
    return {
      status: 200,
      // Each partition is listed newest change first.
      info: { conversations, next_partition: following, next: partitionDone ? following : `${partition}:${next}`, done, newest_first: true, offset_listing: true, scope: observed },
    };
  }

  function time(value) {
    if (typeof value === "number") return new Date(value < 1e10 ? value * 1000 : value).toISOString();
    return typeof value === "string" && value ? value : null;
  }

  // A file is reached through a download link the API hands out: for
  // files the code interpreter wrote (`sandbox:` paths), or for uploaded
  // and generated files by their ID.
  async function fetchFile(file, conversation, scope) {
    let path;
    if (file.url?.startsWith("sandbox:")) {
      const query = new URLSearchParams({ message_id: file.message, sandbox_path: file.url.slice("sandbox:".length) });
      path = `/backend-api/conversation/${encodeURIComponent(conversation)}/interpreter/download?${query}`;
    } else if (file.file_id) {
      path = `/backend-api/files/${encodeURIComponent(file.file_id)}/download`;
    } else {
      return { status: 404, error: "no_download_for_file" };
    }
    const { response, failed, observed } = await api(path, scope);
    if (failed) return failed;
    if ((scope ?? null) !== observed) return { status: 409, error: "provider_scope_changed" };
    const link = await response.json().catch(() => null);
    const href = link?.download_url || link?.url;
    if (typeof href !== "string") return { status: 404, error: "no_download_for_file" };
    const target = new URL(href, location.origin);
    if (target.protocol !== "https:") return { status: 400, error: "download_not_https" };
    // Page cookies go only to ChatGPT itself, never to a storage host.
    const bytes = await request(target.href, {
      credentials: target.origin === location.origin ? "include" : "omit", cache: "no-store",
    });
    if (bytes.status === 429 || bytes.status >= 500) return retryLater(bytes);
    if (!bytes.ok) return { status: bytes.status, error: `download_http_${bytes.status}` };
    return {
      status: 200,
      info: { scope: observed, name: link.file_name || file.name || null, media_type: bytes.headers.get("content-type") },
      body: bytes,
    };
  }

  // The composer's send button turns into a stop button while an answer
  // is written; its label varies ("Stop streaming", "Stop answering").
  function generating() {
    return Boolean(document.querySelector(
      '[data-testid="stop-button"], form[data-composer-placement] button[aria-label^="Stop"]',
    ));
  }

  // Message identity catches branch changes even when the rendered text is
  // identical. The surrounding page, including its menus, is not a message.
  const MESSAGE_ID_ATTRIBUTES = ["data-message-id", "data-chatgpt-selection-message-id", "data-dil-message-id"];
  const SEARCH_MESSAGE_IDS = "data-chatgpt-search-message-ids";
  const MESSAGE_ATTRIBUTES = [...MESSAGE_ID_ATTRIBUTES, SEARCH_MESSAGE_IDS];
  const MESSAGE_BODY = MESSAGE_ID_ATTRIBUTES.map((attribute) => `[${attribute}]`).join(", ");
  const MESSAGE = `${MESSAGE_BODY}, [${SEARCH_MESSAGE_IDS}]`;
  const MESSAGE_IN_MAIN = `main :is(${MESSAGE})`;

  function messageId(message) {
    return MESSAGE_ATTRIBUTES.map((attribute) => message.getAttribute(attribute)).find(Boolean);
  }

  function shownMessages() {
    const shown = [];
    for (const message of document.querySelectorAll(MESSAGE_IN_MAIN)) {
      // The search wrapper identifies prompts. For answers it can wrap the
      // text and its controls, so use the marked message body inside it.
      if (message.parentElement.closest(MESSAGE_BODY)) continue;
      if (!message.matches(MESSAGE_BODY) && message.querySelector(MESSAGE_BODY)) continue;
      shown.push([messageId(message), message.innerText ?? message.textContent]);
    }
    return shown;
  }

  function messageAt(node) {
    const element = node?.nodeType === 1 ? node : node?.parentElement;
    let body = element?.closest(MESSAGE_BODY);
    if (body) {
      const id = messageId(body);
      if (!id) return null;
      // The answer's selection and text wrappers can name the same message.
      let parent = body.parentElement?.closest(MESSAGE_BODY);
      while (parent && messageId(parent) === id) {
        body = parent;
        parent = body.parentElement?.closest(MESSAGE_BODY);
      }
      return { element: body, id };
    }
    const bubble = element?.closest("[data-user-message-bubble]");
    const id = bubble?.closest(`[${SEARCH_MESSAGE_IDS}]`)?.getAttribute(SEARCH_MESSAGE_IDS);
    // Search wrappers can also name a group. Only a single ID is evidence.
    return id && /^[\w-]+$/.test(id) ? { element: bubble, id } : null;
  }

  /** The prompts shown, each with its message ID and text. */
  function userMessages() {
    const shown = document.querySelectorAll('[data-message-author-role="user"][data-message-id], main [data-user-message-bubble]');
    return [...shown].flatMap((node) => {
      const id = messageAt(node)?.id;
      return id ? [{ id, text: node.innerText ?? node.textContent }] : [];
    });
  }

  function messageChanged({ target, addedNodes, removedNodes, type }) {
    if (type === "attributes") return Boolean(target.closest("main"));
    const element = target instanceof Element ? target : target.parentElement;
    return Boolean(element?.closest(MESSAGE_IN_MAIN)) ||
      [...addedNodes, ...removedNodes].some((node) =>
        node instanceof Element && (node.matches(MESSAGE) || node.querySelector(MESSAGE)));
  }

  // The Polylogue chip sits in the left rail directly above the Usage button
  // (or the profile button), clear of the composer in the opposite corner.
  // The rail can keep hidden copies of either button, so the first one laid
  // out is the anchor.
  function chipPlace(doc = document) {
    const anchor = ["Usage", "Open profile menu"]
      .flatMap((label) => [...doc.querySelectorAll(`:is(nav, aside) button[aria-label="${label}"]`)])
      .find((button) => button.getBoundingClientRect().width > 0);
    if (!anchor) return { left: 8, bottom: 96 };
    const box = anchor.getBoundingClientRect();
    return { left: Math.round(box.left), bottom: Math.round(doc.defaultView.innerHeight - box.top + 8) };
  }

  globalThis.polylogueProvider = {
    name: "chatgpt", conversationId, temporary, currentConversation, fetchConversation, list, fetchFile, checkScope, actionScope, generating,
    shownMessages, userMessages, messageAt, messageChanged, messageAttributes: MESSAGE_ATTRIBUTES, chipPlace,
  };
})();
