// Chat pages: which provider a tab shows, asking its page script for a
// conversation, a list page or a file, and finding or opening a tab to
// work in for provider imports.

import "../bytes.js";
import "../providers.js";

const { decodePart, PAGE_CHUNK_BYTES } = globalThis.polylogueBytes;

export const PROVIDERS = globalThis.polylogueProviders;

const hostPatterns = (hosts) => hosts.map((host) => `https://${host}/*`);

export function providerOf(url) {
  let host;
  try { host = new URL(url).hostname; } catch { return null; }
  return Object.keys(PROVIDERS).find((name) => PROVIDERS[name].hosts.includes(host)) || null;
}

export class PageError extends Error {
  constructor(code) {
    super(code);
    this.code = code;
  }
}

function once(chrome, tabId, request, openStream) {
  return new Promise((resolve, reject) => {
    const port = chrome.tabs.connect(tabId, { name: "polylogue" });
    let stream;
    let facts = null;
    let hasBody = false;
    let settled = false;
    const chunk = [];
    const finish = (error, value) => {
      if (settled) return;
      settled = true;
      stream?.close();
      port.onMessage.removeListener(onMessage);
      port.onDisconnect.removeListener(onDisconnect);
      try { port.disconnect(); } catch { /* Peer already closed. */ }
      if (error) reject(error); else resolve(value);
    };
    let busy = false;
    const onMessage = async (message) => {
      if (busy) return finish(new PageError("invalid_page_reply"));
      busy = true;
      try {
        if (message?.type === "facts" && facts === null) {
          const { type: _type, has_body: present, ...rest } = message;
          if (typeof present !== "boolean" || !Number.isInteger(rest.status)) throw new PageError("invalid_page_reply");
          hasBody = present;
          facts = rest;
          if (openStream && hasBody) {
            stream = openStream(facts);
            await stream.start();
          }
        } else if (message?.type === "chunk" && facts !== null && hasBody) {
          const bytes = decodePart(message.data, PAGE_CHUNK_BYTES);
          if (!bytes) throw new PageError("invalid_page_reply");
          if (stream) await stream.write(bytes);
          else chunk.push(bytes);
        } else if (message?.type === "end" && facts !== null) {
          finish(null, { ...facts, body: hasBody ? (stream ? await stream.finish() : new Blob(chunk)) : null });
        } else if (message?.type === "failed") {
          const error = new PageError(message.error);
          error.until = message.until;
          error.status = message.status;
          error.retryAfter = message.retry_after;
          finish(error);
        } else {
          finish(new PageError("invalid_page_reply"));
        }
        busy = false;
        if (openStream && !settled) port.postMessage({ type: "next" });
      } catch (error) { finish(error); }
    };
    const onDisconnect = () => {
      const missing = Boolean(chrome.runtime.lastError) && facts === null;
      finish(new PageError(missing ? "no_page_script" : "page_closed"));
    };
    port.onMessage.addListener(onMessage);
    port.onDisconnect.addListener(onDisconnect);
    try { port.postMessage(request); } catch (error) { finish(error); }
  });
}

/** Runs the extension's page scripts in a tab opened before it loaded. */
export async function addScripts(chrome, tab) {
  const host = (() => { try { return new URL(tab.url).hostname; } catch { return ""; } })();
  for (const entry of chrome.runtime.getManifest().content_scripts || []) {
    const matches = entry.matches.some((pattern) => new URL(pattern.replace("*", "x")).hostname === host);
    if (!matches) continue;
    await chrome.scripting.executeScript({ target: { tabId: tab.id }, files: entry.js });
  }
}

/** Asks a tab's page script; adds the scripts once if the tab has none. */
export async function askPage(chrome, tabId, request, openStream = null) {
  try {
    return await once(chrome, tabId, request, openStream);
  } catch (error) {
    if (error.code !== "no_page_script") throw error;
    await addScripts(chrome, await chrome.tabs.get(tabId));
    return once(chrome, tabId, request, openStream);
  }
}

/** The tab once it has finished loading. */
export async function loaded(chrome, tabId) {
  for (let i = 0; i < 120; i += 1) {
    const tab = await chrome.tabs.get(tabId);
    if (tab.status === "complete") return tab;
    await new Promise((resolve) => setTimeout(resolve, 500));
  }
  throw new PageError("page_did_not_load");
}

/**
 * A tab of `provider` to work in: an open one, or a new background tab the
 * extension opened (`opened` is then true, and the caller closes it).
 */
export async function workTab(chrome, provider) {
  const site = PROVIDERS[provider];
  const tabs = await chrome.tabs.query({ url: hostPatterns(site.hosts) });
  const open = tabs.find((tab) => tab.status === "complete") || tabs[0];
  if (open) return { tab: await loaded(chrome, open.id), opened: false };
  const tab = await chrome.tabs.create({ url: site.home, active: false });
  try {
    return { tab: await loaded(chrome, tab.id), opened: true };
  } catch (error) {
    await chrome.tabs.remove(tab.id).catch(() => undefined); // The tab may already be gone.
    throw error;
  }
}

/** Every open tab of a supported provider. */
export async function chatTabs(chrome) {
  const urls = Object.values(PROVIDERS).flatMap((site) => hostPatterns(site.hosts));
  return chrome.tabs.query({ url: urls });
}
