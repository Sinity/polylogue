// claude.ai, read from its own API with the page's sign-in: the
// conversation JSON its export holds and the conversation list of the
// organization the page has selected.
(function () {
  const request = (...args) => (globalThis.polylogueFetch || fetch)(...args);
  const PAGE_SIZE = 100;
  const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;

  function conversationId(url) {
    const parts = new URL(url).pathname.split("/").filter(Boolean);
    return parts[0] === "chat" && parts[1] ? parts[1] : null;
  }

  // The organization the page has selected, as claude.ai itself remembers
  // it. Without it the page is signed out or its choice is unknown; any
  // other organization ID the page has seen may belong to another workspace.
  function organization() {
    try {
      const selected = JSON.parse(localStorage.getItem("omelette-org-settings-cache") || "null")?.orgUuid;
      return UUID.test(selected || "") ? selected : null;
    } catch {
      return null;
    }
  }

  // The conversation's own page: this one, or where it would open.
  function pageUrl(id) {
    return conversationId(location.href) === id ? location.href : `${location.origin}/chat/${encodeURIComponent(id)}`;
  }

  async function currentConversation() {
    return { id: conversationId(location.href), temporary: false };
  }

  async function get(path) {
    const response = await request(path, { credentials: "include", cache: "no-store" });
    if (response.status === 429 || response.status >= 500) return { failed: { status: response.status, retry_after: response.headers.get("retry-after") } };
    if (!response.ok) return { failed: { status: response.status, error: `claude_http_${response.status}` } };
    return { response };
  }

  async function fetchConversation(id, scope) {
    const conversation = id || conversationId(location.href);
    if (!conversation) return { status: 404, error: "no_conversation_on_page" };
    const org = organization();
    if (!org) return { status: 401, error: "signed_out" };
    if (scope && org !== scope) return { status: 409, error: "provider_scope_changed" };
    const query = new URLSearchParams({
      tree: "True", rendering_mode: "messages", render_all_tools: "true", consistency: "strong",
    });
    const { response, failed } = await get(
      `/api/organizations/${org}/chat_conversations/${encodeURIComponent(conversation)}?${query}`,
    );
    if (failed) return failed;
    return {
      status: 200,
      info: { id: conversation, scope: org, temporary: false, url: pageUrl(conversation) },
      body: response,
    };
  }

  // A list position is `ORGANIZATION:OFFSET`: an offset means nothing in
  // another workspace's list, so a position from one the page no longer
  // has selected is refused rather than read there.
  async function list(position) {
    const org = organization();
    if (!org) return { status: 401, error: "signed_out" };
    let offset = 0;
    if (position) {
      const at = position.lastIndexOf(":");
      if (at < 0) return { status: 400, error: "unknown_list_position" };
      if (position.slice(0, at) !== org) return { status: 409, error: "list_position_of_another_workspace" };
      offset = Number.parseInt(position.slice(at + 1), 10);
    }
    if (!Number.isSafeInteger(offset)) return { status: 400, error: "unknown_list_position" };
    const { response, failed } = await get(
      `/api/organizations/${org}/chat_conversations?limit=${PAGE_SIZE}&offset=${offset}`,
    );
    if (failed) return failed;
    const rows = await response.json().catch(() => null);
    if (!Array.isArray(rows) || rows.some((item) => typeof item?.uuid !== "string" || !item.uuid)) {
      return { status: 422, error: "claude_list_unreadable" };
    }
    const conversations = rows.map((item) => ({
      id: item.uuid,
      title: typeof item.name === "string" ? item.name : null,
      updated_at: typeof item.updated_at === "string" ? item.updated_at : null,
    }));
    // The server may return fewer rows than asked; only an empty page ends the list.
    const done = rows.length === 0;
    return { status: 200, info: { conversations, next: done ? null : `${org}:${offset + rows.length}`, done, newest_first: false, offset_listing: true, scope: org } };
  }

  // The conversation can carry inline bytes and separate preview assets.
  // A preview or thumbnail does not name the original upload.
  async function fetchFile() {
    return { status: 422, error: "original_download_not_exposed" };
  }

  function generating() {
    return Boolean(document.querySelector('button[aria-label="Stop response"]'));
  }

  globalThis.polylogueProvider = {
    name: "claude-ai", conversationId, currentConversation, fetchConversation, list, fetchFile, generating,
  };
})();
