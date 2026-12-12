// The extension's side of a chat page, shared by every provider. The
// provider script loaded before this one sets `globalThis.polylogueProvider`:
// how to find the conversation on the page and fetch it, the provider's
// conversation list and its files.
//
// The background asks through a port (`chrome.tabs.connect`) and gets the
// answer's facts first, then any body as base64 chunks, so a conversation of
// any size crosses without one oversized message. The page tells the
// background when its conversation may have changed; the background decides
// whether to capture.
(function () {
  if (globalThis.polylogueContent) return;
  const provider = globalThis.polylogueProvider;
  if (!provider) return;
  globalThis.polylogueContent = true;
  globalThis.polylogueFetch = async (...args) => {
    const permit = await chrome.runtime.sendMessage({ type: "polylogue.provider-request" });
    if (permit?.ok !== true) {
      const error = new Error(permit?.error || "provider request was not authorized");
      error.until = permit?.until;
      throw error;
    }
    const response = await fetch(...args);
    if (response.status === 429 || response.status >= 500) {
      const error = new Error(`provider_http_${response.status}`);
      error.status = response.status;
      error.retryAfter = response.headers.get("retry-after");
      throw error;
    }
    return response;
  };

  // A body is sent in chunks as it arrives, so a slow download keeps
  // talking to the background, which Chrome would otherwise stop as idle.
  const CHUNK_BYTES = 256 * 1024;
  // Announce a change after the messages stop changing for this long.
  const CHANGE_PAUSE_MS = 3000;

  function base64(bytes) {
    let text = "";
    for (let at = 0; at < bytes.length; at += 0x8000) {
      text += String.fromCharCode(...bytes.subarray(at, at + 0x8000));
    }
    return btoa(text);
  }

  /** Sends a body (a Blob, or a fetch Response read as it arrives). */
  async function sendBody(body, send) {
    if (body instanceof Blob) {
      for (let at = 0; at < body.size; at += CHUNK_BYTES) {
        const chunk = new Uint8Array(await body.slice(at, at + CHUNK_BYTES).arrayBuffer());
        await send({ type: "chunk", data: base64(chunk) });
      }
      return;
    }
    if (body.body === null) return;
    const reader = body.body.getReader();
    try {
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        for (let at = 0; at < value.length; at += CHUNK_BYTES) {
          const chunk = value.subarray(at, at + CHUNK_BYTES);
          await send({ type: "chunk", data: base64(chunk) });
        }
      }
    } finally { await reader.cancel().catch(() => {}); }
  }

  async function answer(request) {
    switch (request.type) {
      case "action_scope":
        return provider.actionScope(request);
      case "conversation":
        return provider.fetchConversation(request.id || null, request.scope);
      case "list":
        return provider.list(request.position || null);
      case "file":
        return provider.fetchFile(request.file, request.conversation, request.scope);
      case "page":
        // `shown` lets the background tell whether the page changed since it
        // last captured the conversation, without fetching it.
        return { status: 200, info: await provider.currentConversation(), ...(request.shown ? await shownEvidence() : {}) };
      default:
        return { status: 400, error: "unknown_request" };
    }
  }

  chrome.runtime.onConnect.addListener((port) => {
    if (port.name !== "polylogue") return;
    let open = true;
    let requested = false;
    let waiting;
    let stream = false;
    function send(message) {
      if (!open) throw new Error("page_closed");
      if (!stream) return port.postMessage(message);
      return new Promise((resolve, reject) => {
        waiting = { resolve, reject };
        port.postMessage(message);
      });
    }
    port.onDisconnect.addListener(() => { open = false; waiting?.reject(new Error("page_closed")); });
    port.onMessage.addListener(async (request) => {
      if (request.type === "next" && waiting) {
        waiting.resolve();
        waiting = null;
        return;
      }
      if (requested) {
        if (open) port.postMessage({ type: "failed", error: "duplicate_page_request" });
        return;
      }
      requested = true;
      try {
        stream = request.type === "file";
        const { body = null, ...facts } = await answer(request);
        if (!open) return;
        await send({ type: "facts", ...facts, has_body: body !== null });
        if (body) await sendBody(body, send);
        if (stream && body && provider.checkScope) await provider.checkScope(request.scope);
        if (open) port.postMessage({ type: "end" });
      } catch (error) {
        if (open) port.postMessage({ type: "failed", error: String(error?.message || error), until: error?.until ?? null, status: error?.status ?? null, retry_after: error?.retryAfter ?? null });
      }
    });
  });

  // Change notices. A conversation that is still being written (the
  // provider shows its stop button) is announced once it stops changing.
  let timer = null;
  let lastUrl = location.href;
  let announced = null;
  function shownConversation() {
    if (provider.shownMessages) return JSON.stringify([location.href, provider.shownMessages()]);
    const shown = document.querySelector("main") || document.body;
    return JSON.stringify([location.href, shown?.innerText ?? shown?.textContent ?? ""]);
  }
  async function shownEvidence() {
    const messages = provider.shownMessages?.();
    const bytes = new TextEncoder().encode(messages ? JSON.stringify([location.href, messages]) : shownConversation());
    const digest = await crypto.subtle.digest("SHA-256", bytes);
    const shown = Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0")).join("");
    const proof = messages?.every(([id]) => id) ? await Promise.all(messages.map(async ([id, text]) => {
      const normalized = new TextEncoder().encode(String(text ?? "").replace(/\s+/g, " ").trim());
      const hash = await crypto.subtle.digest("SHA-256", normalized);
      return [id, Array.from(new Uint8Array(hash), (byte) => byte.toString(16).padStart(2, "0")).join("")];
    })) : [];
    return { shown, proof };
  }
  function announce(reason) {
    const id = provider.conversationId(location.href);
    if (!id && !provider.temporary?.(location.href)) return;
    const shown = shownConversation();
    if (shown === announced) return;
    announced = shown;
    chrome.runtime.sendMessage({ type: "polylogue.changed", provider: provider.name, reason }).catch(() => undefined);
  }
  function announceAfterPause(reason) {
    clearTimeout(timer);
    timer = setTimeout(() => {
      if (provider.generating()) {
        announceAfterPause(reason);
        return;
      }
      announce(reason);
    }, CHANGE_PAUSE_MS);
  }
  const observer = new MutationObserver((changes) => {
    if (location.href !== lastUrl) {
      lastUrl = location.href;
      announceAfterPause("opened");
      return;
    }
    if (!provider.messageChanged || changes.some(provider.messageChanged)) announceAfterPause("changed");
  });
  function observePage() {
    observer.observe(document.documentElement, {
      childList: true, subtree: true, characterData: true,
      ...(provider.messageAttributes ? { attributeFilter: provider.messageAttributes } : {}),
    });
  }
  observePage();
  window.addEventListener("pagehide", () => { clearTimeout(timer); observer.disconnect(); });
  window.addEventListener("pageshow", (event) => {
    if (!event.persisted) return;
    observePage();
    announceAfterPause("opened");
  });
  announceAfterPause("opened");
})();
