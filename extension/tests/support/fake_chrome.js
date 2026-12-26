// A stand-in for the parts of Chrome the extension uses, with a fake
// Polylogue host behind native messaging and fake chat pages behind tab
// ports. The host speaks the real native messaging frames, so the
// extension's transport runs unchanged.
import { readFileSync } from "node:fs";
import "../../src/providers.js";

export const manifest = JSON.parse(readFileSync(new URL("../../manifest.json", import.meta.url), "utf8"));

export function pageScripts(url) {
  const pattern = `${new URL(url).origin}/*`;
  return manifest.content_scripts.filter((entry) => entry.matches.includes(pattern)).flatMap((entry) => entry.js);
}

export function event() {
  const listeners = [];
  return {
    addListener: (f) => listeners.push(f),
    removeListener: (f) => { const i = listeners.indexOf(f); if (i >= 0) listeners.splice(i, 1); },
    // Chrome dispatches to a copy, so a listener may remove itself.
    fire: (...args) => [...listeners].map((f) => f(...args)),
    listeners,
  };
}

function storageArea() {
  let data = {};
  return {
    // The forms Chrome takes: no argument, a key, a list of keys, or an
    // object of defaults.
    async get(keys) {
      if (keys === undefined || keys === null) return structuredClone(data);
      const defaults = typeof keys === "string" ? { [keys]: undefined }
        : Array.isArray(keys) ? Object.fromEntries(keys.map((k) => [k, undefined])) : keys;
      return Object.fromEntries(Object.entries(defaults)
        .filter(([k, v]) => k in data || v !== undefined)
        .map(([k, v]) => [k, k in data ? structuredClone(data[k]) : v]));
    },
    async set(values) { data = { ...data, ...structuredClone(values) }; },
    async clear() { data = {}; },
    dump: () => data,
  };
}

const encode = (bytes) => Buffer.from(bytes).toString("base64");
const decode = (text) => new Uint8Array(Buffer.from(text, "base64"));

/** A port pair: what one side posts, the other receives. */
export function portPair(name) {
  const a = { name, onMessage: event(), onDisconnect: event(), connected: true };
  const b = { name, onMessage: event(), onDisconnect: event(), connected: true };
  const link = (from, to) => {
    from.postMessage = (message) => {
      if (!from.connected) throw new Error("port closed");
      const copy = JSON.parse(JSON.stringify(message));
      queueMicrotask(() => { if (to.connected) to.onMessage.fire(copy); });
    };
    from.disconnect = () => {
      if (!from.connected) return;
      from.connected = false;
      to.connected = false;
      queueMicrotask(() => to.onDisconnect.fire());
    };
  };
  link(a, b);
  link(b, a);
  return [a, b];
}

/** A host that answers logical requests through the real framing. */
function hostPort(operations, calls) {
  const [extension, host] = portPair("host");
  const parts = [];
  let transfer;
  const chunks = [];
  let offset = 0;
  host.onMessage.addListener(async (message) => {
    if (message.type === "part") {
      parts.push(decode(message.data));
      if (!message.last) return;
      message = JSON.parse(Buffer.concat(parts));
    }
    if (message.type === "file") {
      transfer = message;
      host.postMessage({ version: 2, type: "ready", offset });
      return;
    }
    if (message.type === "data") {
      const bytes = decode(message.data);
      if (message.offset !== offset || bytes.length > 65536) throw new Error("wrong native part");
      chunks.push(bytes);
      offset += bytes.length;
      host.postMessage({ version: 2, type: "ready", offset });
      return;
    }
    if (message.type === "finish") {
      if (message.offset !== offset || !message.checksum) throw new Error("wrong native finish");
      message = { ...transfer, bytes: Buffer.concat(chunks) };
    }
    calls.push(message);
    const name = message.type === "call" ? message.operation : message.type;
    const operation = operations[name];
    const args = message.type === "capture" ? new TextEncoder().encode(message.capture) : message.arguments || message;
    let result;
    if (operation) result = await operation(args, message);
    else if (name === "spooled") result = { json: { spooled: message.ids.map(() => false) } };
    else if (name === "file") result = { json: {} };
    else result = { status: 404, json: { error: "not_found" } };
    if (result === "drop") { host.disconnect(); return; }
    if (name === "capture" && result.json?.new != null && !result.json.receipt) {
      const { capture_id, session } = JSON.parse(message.capture);
      if (session) result.json.receipt = { provider: session.provider, conversation: session.provider_session_id, observation_id: capture_id,
        start: 107, end: 107 + args.length, digest: "ab".repeat(32), input: "synthetic.json" };
    }
    if (name === "file" && result.json) result.json = { length: offset, digest: "cd".repeat(32), ...result.json };
    const answer = result.answer || (result.status >= 400
      ? { outcome: "error", error: { code: result.json.error, message: result.json.message || result.json.error, reason: result.json.reason } }
      : { outcome: "ok", value: result.json ?? {} });
    const value = { version: 2, type: "answer", answer };
    const bytes = new TextEncoder().encode(JSON.stringify(value));
    if (bytes.length <= 64 * 1024) host.postMessage(value);
    else for (let at = 0; at < bytes.length; at += 64 * 1024) {
      host.postMessage({ version: 2, type: "part", sequence: at / (64 * 1024),
        data: encode(bytes.subarray(at, at + 64 * 1024)), last: at + 64 * 1024 >= bytes.length });
    }
  });
  return extension;
}

/**
 * A fake chat page answering the page script's port protocol; `answer`
 * takes the request and returns `{status, info, body (Blob)}`.
 */
function pagePort(answer) {
  const [extension, page] = portPair("polylogue");
  let next;
  page.onMessage.addListener(async (request) => {
    if (request.type === "next") { next(); return; }
    const send = (frame) => new Promise((resolve) => {
      next = resolve;
      page.postMessage(frame);
      if (request.type !== "file") resolve();
    });
    try {
      const { body = null, ...facts } = await answer(request);
      await send({ type: "facts", ...facts, has_body: body !== null });
      if (body) {
        const bytes = new Uint8Array(await body.arrayBuffer());
        for (let at = 0; at < bytes.length; at += 65536) await send({ type: "chunk", data: encode(bytes.subarray(at, at + 65536)) });
      }
      page.postMessage({ type: "end" });
    } catch (error) {
      if (page.connected) page.postMessage({
        type: "failed", error: String(error.message || error), until: error.until ?? null, status: error.status ?? null,
      });
    }
  });
  return extension;
}

const EXTENSION = "chrome-extension://abcdefghijklmnopabcdefghijklmnop/";

// Chrome gives a tab's address only for sites the extension has permission
// for, unless it asks for the `tabs` permission, which it does not.
function visible(tab) {
  const { url, ...rest } = tab;
  const permitted = Object.values(globalThis.polylogueProviders).some((site) => site.hosts.includes(new URL(url).hostname));
  return permitted ? { ...rest, url } : rest;
}

export function fakeChrome({ operations = {}, pages = {}, tabs = [], installed = true, disconnectWith = null } = {}) {
  const calls = [];
  const created = [];
  const scripts = [];
  let nextTab = 100;
  const tabList = tabs.map((t) => ({ status: "complete", active: false, ...t }));
  const chrome = {
    calls,
    created,
    scripts,
    runtime: {
      id: "abcdefghijklmnopabcdefghijklmnop",
      lastError: undefined,
      onMessage: event(),
      onInstalled: event(),
      onStartup: event(),
      getURL: (path) => EXTENSION + path,
      getManifest: () => ({ ...structuredClone(manifest), version: "9.9.9" }),
      connectNative: () => {
        if (!installed) throw new Error("Specified native messaging host not found.");
        if (disconnectWith) {
          // As Chrome does: the port opens, then disconnects with lastError set.
          const [port] = portPair("native");
          port.postMessage = () => {};
          queueMicrotask(() => {
            chrome.runtime.lastError = { message: disconnectWith };
            port.onDisconnect.fire();
            chrome.runtime.lastError = undefined;
          });
          return port;
        }
        return hostPort(operations, calls);
      },
      // Resolves with the first response a listener sends, as Chrome does.
      // Without a tab the sender is the popup.
      sendMessage: (message, sender = { url: `${EXTENSION}src/popup.html` }) => new Promise((resolve) => {
        const answers = chrome.runtime.onMessage.fire(message, { id: chrome.runtime.id, url: sender.tab?.url, ...sender }, resolve);
        if (!answers.includes(true)) resolve(undefined);
      }),
    },
    storage: { local: storageArea(), session: storageArea(), onChanged: event() },
    // Each tab's badge, as the toolbar shows it.
    badges: {},
    action: Object.fromEntries([["setBadgeText", "text"], ["setBadgeBackgroundColor", "color"], ["setTitle", "title"]].map(([name, field]) => [
      name, async ({ tabId, [field]: value }) => { chrome.badges[tabId] = { ...chrome.badges[tabId], [field]: value }; },
    ])),
    alarms: { created: [], create: async (name, info) => { chrome.alarms.created.push([name, info]); }, onAlarm: event() },
    tabs: {
      onUpdated: event(),
      list: tabList,
      get: async (id) => {
        const tab = tabList.find((t) => t.id === id);
        if (!tab) throw new Error(`No tab with id: ${id}`);
        return visible(tab);
      },
      query: async ({ url } = {}) => tabList.map(visible)
        .filter((t) => !url || [url].flat().some((pattern) => t.url?.startsWith(pattern.replace("/*", "/")))),
      create: async ({ url, active }) => {
        const tab = { id: nextTab++, url, active, status: "complete" };
        tabList.push(tab);
        created.push(tab);
        return { ...tab };
      },
      remove: async (id) => { const i = tabList.findIndex((t) => t.id === id); if (i >= 0) tabList.splice(i, 1); },
      connect: (tabId) => {
        const answer = pages[tabId] || pages[tabList.find((t) => t.id === tabId)?.url?.split("/")[2]];
        if (!answer) {
          const [extension] = portPair("polylogue");
          chrome.runtime.lastError = { message: "Receiving end does not exist." };
          queueMicrotask(() => { extension.connected = false; extension.onDisconnect.fire(); chrome.runtime.lastError = undefined; });
          extension.postMessage = () => {};
          return extension;
        }
        return pagePort(answer);
      },
    },
    scripting: {
      executeScript: async (details) => {
        scripts.push(details);
        if (details.func) return [{ result: await details.func(...(details.args || [])) }];
        return [];
      },
    },
  };
  return chrome;
}

/** Waits until `check` holds, letting the fake ports deliver. */
export async function until(check, what = "the expected state") {
  for (let i = 0; i < 400; i += 1) {
    if (await check()) return;
    await new Promise((resolve) => setTimeout(resolve, 5));
  }
  throw new Error(`never reached ${what}`);
}

export function json(bytes) {
  return JSON.parse(new TextDecoder().decode(bytes));
}
