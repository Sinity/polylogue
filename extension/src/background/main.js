// The service worker: captures chat pages as they change, keeps captures in
// the outbox until the host has them, and runs the importJob jobs and chat
// actions Polylogue hands out. Chrome stops the worker when it is idle; the
// alarms wake it, and everything it needs again is in Polylogue or the
// outbox.

import { ImportJob } from "./import_job.js";
import { Capturer } from "./capture.js";
import { ChatActions } from "./chat_actions.js";
import { Host } from "./host.js";
import "../providers.js";
import "../capture_state.js";
import "../wording.js";
import { notePayload, noteSource } from "./notes.js";
import { ProviderScheduler } from "./provider.js";
import { Outbox } from "./outbox.js";
import { addScripts, askPage, chatTabs, providerOf, PROVIDERS } from "./tabs.js";

const captureState = globalThis.polylogueCaptureState;

const TICK = "polylogue.tick";
const SWEEP = "polylogue.sweep";
// The least time between two automatic captures of one tab.
const SPACING_MS = 10_000;
const PROBLEMS_KEPT = 20;
// ImportJob job states that are over.
const JOB_ENDED = ["finished", "incomplete", "failed", "cancelled"];
const JOBS_ENDED_SHOWN = 3;
const DEFAULT_SETTINGS = { automatic: true, panel: true, hidden_sites: [] };

export function start(chrome, { indexedDB = globalThis.indexedDB } = {}) {
  const host = new Host(chrome.runtime);
  const outbox = new Outbox(indexedDB);
  const session = chrome.storage.session;
  const local = chrome.storage.local;
  const revision = chrome.runtime.getManifest().version_name;

  async function settings() {
    return { ...DEFAULT_SETTINGS, ...(await local.get({ settings: {} })).settings };
  }

  // The popup keeps the detail. Only the fixed summary goes to status.
  async function log(text, summary) {
    const { problems } = await local.get({ problems: [] });
    await local.set({ problems: [{ at: new Date().toISOString(), text, summary }, ...problems].slice(0, PROBLEMS_KEPT) });
  }

  let instancePromise = null;
  // This browser profile's extension, as Polylogue knows it in claims.
  function instance() {
    instancePromise ||= (async () => {
      const { instance: known } = await local.get({ instance: null });
      if (known) return known;
      const made = `extension-${crypto.randomUUID()}`;
      await local.set({ instance: made });
      return made;
    })();
    return instancePromise;
  }

  const capturer = new Capturer({ chrome, host, outbox, instance, seen: local, scheduler: new ProviderScheduler({ storage: local }), log });
  const importJob = new ImportJob({ chrome, host, capturer, instance, indexedDB, log });
  const chatActions = new ChatActions({
    chrome, host, instance, outbox, log, scheduler: capturer.scheduler,
    baseline: (tabId, id, scope) => capturer.baseline(tabId, id, scope),
    capture: (tabId, confirm) => capturer.confirm(tabId, confirm),
    reply: (tabId, turn) => capturer.reply(tabId, turn),
  });

  // How the last capture of each conversation went, with how many in a row
  // have not been stored.
  // Different tabs can finish together. Serialize the session read and write
  // so that a later completion cannot erase another conversation's result.
  let recording = Promise.resolve();
  function remember(provider, conversation, outcome, text, capture) {
    if (!conversation) return;
    const write = recording.then(async () => {
      const { results } = await session.get({ results: {} });
      const key = `${provider}:${conversation}`;
      const previous = results[key];
      const attempts = ["failed", "refused"].includes(outcome) ? (previous?.attempts || 0) + 1 : 0;
      const at = new Date().toISOString();
      // A late answer from an older tab must never restore a provider
      // link to a conversation already identified as temporary.
      const temporary = capture?.temporary === true || previous?.temporary === true;
      const stored = outcome === "stored"
        ? { provider, conversation, at, title: capture.title }
        : previous?.stored;
      results[key] = { at, outcome, text, attempts, stored, temporary };
      await session.set({ results });
    });
    recording = write.catch(() => {});
    return write;
  }

  const running = new Map();
  // Tabs whose conversation is being captured now.
  const capturing = new Set();
  // The newest look at each tab: an older one that answers late sets no badge.
  const looks = new Map();

  /** Captures a tab's conversation now; answers what happened. */
  async function captureTab(tabId, reason, force = false) {
    // The tab may have closed since the capture was asked for.
    const tab = await chrome.tabs.get(tabId).catch(() => null);
    const provider = providerOf(tab?.url);
    if (!provider) return null;
    capturing.add(tabId);
    try {
      const done = await capturer.capture(tabId, provider, { reason, force });
      const text = {
        stored: "stored",
        refused: "refused by Polylogue, available for export",
        waiting: "waiting for Polylogue to store it",
        unchanged: "no change since the last capture",
      }[done.outcome];
      await remember(provider, done.conversation, done.outcome, text, done);
      return done;
    } catch (error) {
      if (error.code === "no_conversation_on_page") return null;
      const page = await askPage(chrome, tabId, { type: "page" }).catch(() => null);
      const text = error.status === 429 ? "the provider asked to wait" : String(error.code || error.message);
      await remember(provider, page?.info?.id, "failed", text, page?.info);
      await log(`Capture on ${provider} failed: ${text}`, "Capture failed");
      return null;
    } finally { capturing.delete(tabId); }
  }

  /** Asks for a capture of a tab after a change, spacing them out. */
  async function changed(tabId, reason) {
    if (!(await settings()).automatic) return;
    const now = Date.now();
    const tab = await chrome.tabs.get(tabId).catch(() => null);
    const provider = tab && providerOf(tab.url);
    if (!provider) return;
    const state = running.get(tabId);
    if (state?.busy) {
      state.again = reason;
      return;
    }
    const next = { busy: true, again: null, last: now };
    running.set(tabId, next);
    const delay = state ? Math.max(0, state.last + SPACING_MS - now) : 0;
    try {
      await new Promise((resolve) => setTimeout(resolve, delay));
      if ((await settings()).automatic) {
        await captureTab(tabId, reason);
        const shown = await chrome.tabs.get(tabId).catch(() => null);
        if (shown) await pageState(shown);
      }
    } finally {
      next.busy = false;
      next.last = Date.now();
      if (next.again) void changed(tabId, next.again);
    }
  }

  async function showBadge(tabId, page) {
    const { text, color, title } = globalThis.polylogueWording.badge(page);
    // The tab may have closed meanwhile.
    await Promise.all([
      chrome.action.setBadgeText({ tabId, text }),
      chrome.action.setBadgeBackgroundColor({ tabId, color }),
      chrome.action.setTitle({ tabId, title }),
    ]).catch(() => undefined);
  }

  /** What is known of a tab's conversation; the tab's badge shows the same. */
  async function pageState(tab) {
    const look = (looks.get(tab.id) || 0) + 1;
    looks.set(tab.id, look);
    const page = await readPage(tab);
    if (page.provider && looks.get(tab.id) === look) await showBadge(tab.id, page);
    return page;
  }

  async function readPage(tab) {
    const provider = providerOf(tab.url || "");
    const shown = await settings();
    const site = new URL(tab.url || "about:blank").hostname;
    const hidden = shown.hidden_sites.includes(site);
    const panel = shown.panel && !hidden;
    if (!provider) return { provider: null, panel };
    const page = await askPage(chrome, tab.id, { type: "page" }).catch(() => null);
    const conversation = page?.info?.id || null;
    let held = null;
    let hostState = "ok";
    if (conversation) {
      try {
        const answer = await captureState.conversations(host, provider, [conversation]);
        held = { ...answer.conversations[0], daemon: answer.daemon };
      } catch (error) {
        hostState = error.code === "host_missing" ? "missing" : "failed";
      }
    }
    // Read after the answers above, so a capture that ended meanwhile counts.
    const { results } = await session.get({ results: {} });
    return {
      provider, conversation, title: tab.title, panel, hidden_site: hidden ? site : null, host: hostState,
      temporary: page?.info?.temporary === true, capturing: capturing.has(tab.id),
      rejected: conversation ? await capturer.rejection(provider, conversation) : null,
      last: conversation ? results[`${provider}:${conversation}`] || null : null,
      session: held?.session || null,
      state: held?.state || "unknown", messages: held?.messages ?? null, daemon: held?.daemon || "no_answer",
      downloading: held?.downloading === true,
      files_missing: held?.files_missing === true,
      rendered_turns: held?.rendered_turns === true,
    };
  }

  // Rows for the popup. A refused listing says so; it is not an empty one.
  async function listed(selection) {
    try {
      const { reply } = await host.call("rows", { selection });
      if (!Array.isArray(reply?.rows)) throw new Error("Polylogue returned no list.");
      return { rows: reply.rows, error: null };
    } catch (error) {
      return { rows: [], error: error.message };
    }
  }

  // The session supplies the order of captures in this browser. Ask the
  // archive and spool what they hold now, just as for the active page.
  async function activity(status, jobs, page) {
    const { results } = await session.get({ results: {} });
    const recent = Object.values(results).filter((last) => last.stored)
      .sort((a, b) => b.stored.at.localeCompare(a.stored.at)).slice(0, 5)
      .map((last) => ({ ...last.stored, temporary: last.temporary, last, host: status.host }));
    const current = recent.find((row) => row.provider === page?.provider && row.conversation === page.conversation);
    if (current) Object.assign(current, page, {
      title: current.title || page.title, temporary: current.temporary || page.temporary,
    });
    const deferred = await capturer.scheduler.deferredProviders();
    const latest = new Map();
    for (const [key, result] of Object.entries(results)) {
      const provider = key.split(":", 1)[0];
      if (!latest.has(provider) || latest.get(provider).at < result.at) latest.set(provider, result);
    }
    const providers = [];
    for (const provider of Object.keys(PROVIDERS)) {
      const last = latest.get(provider);
      providers.push({ provider, last, deferred: deferred.includes(provider), job: jobs.find((job) => job.provider === provider) });
      const rows = recent.filter((row) => row !== current && row.provider === provider);
      if (rows.length && status.host === "ok") {
        try {
          const answer = await captureState.conversations(host, provider, rows.map((row) => row.conversation));
          await Promise.all(rows.map(async (row, i) => Object.assign(row, answer.conversations[i], {
            daemon: answer.daemon, rejected: await capturer.rejection(provider, row.conversation),
          })));
        } catch (error) {
          for (const row of rows) row.error = error.message;
        }
      }
    }
    return { recent, providers };
  }

  async function popup(tabId) {
    const tab = tabId ? await chrome.tabs.get(tabId).catch(() => null) : null;
    let status;
    try {
      status = { ...(await captureState.status(host)), host: "ok" };
    } catch (error) {
      status = { host: error.code === "host_missing" ? "missing" : "failed", daemon: "unknown" };
    }
    // The footer explains a lost connection even if there are no rows.
    const list = status.daemon === "running" ? listed : async () => ({ rows: [], error: status.daemon_reason || "Check the Polylogue connection below." });
    const { rows: jobs, error: importError } = await list("import_jobs");
    // Held turns, and turns a provider refused before submission: neither is
    // sent until the operator answers.
    const { rows: waiting, error: approvalsError } = await list("deliveries where chat_state:(awaiting_approval|blocked)");
    const { rows: actions, error: actionsError } = await list("deliveries where chat_state:(queued|claimed|drafted|outcome_unknown)");
    const { problems } = await local.get({ problems: [] });
    const page = tab ? await pageState(tab) : null;
    return {
      ...await activity(status, jobs, page),
      actions: actions.map((delivery) => ({ id: delivery.id, ...delivery.chat })),
      actionsError,
      status,
      page,
      waiting: await outbox.count(),
      refused: await outbox.refused(),
      importJob: [
        // The host lists jobs newest first.
        ...jobs.filter((job) => !JOB_ENDED.includes(job.state)),
        ...jobs.filter((job) => JOB_ENDED.includes(job.state)).slice(0, JOBS_ENDED_SHOWN),
      ],
      approvals: waiting.map((delivery) => ({ id: delivery.id, ...delivery.chat })),
      importError,
      approvalsError,
      problems,
      settings: await settings(),
      version: chrome.runtime.getManifest().version,
    };
  }

  let reloading = false;
  let checkingRevision = null;
  async function reloadForHostRevision() {
    if (!revision) return false;
    if (reloading) return true;
    checkingRevision ||= (async () => {
      const status = await host.status().catch(() => null);
      if (!status?.revision || status.revision === revision) return false;
      const pair = JSON.stringify([revision, status.revision]);
      const { extension_reload_pairs: pairs } = await local.get({ extension_reload_pairs: [] });
      if (pairs.includes(pair)) return false;
      // This state survives reloading the unpacked files, even if the files
      // still report the old revision afterward.
      await local.set({ extension_reload_pairs: [...pairs, pair], extension_refresh_tabs: true });
      chrome.runtime.reload();
      reloading = true;
      return true;
    })().finally(() => { checkingRevision = null; });
    return checkingRevision;
  }

  let refreshingTabs = null;
  async function refreshPageScripts(installed = false) {
    const { extension_refresh_tabs: afterReload } = await local.get({ extension_refresh_tabs: false });
    if (!installed && !afterReload) return;
    refreshingTabs ||= (async () => {
      for (const tab of await chatTabs(chrome)) await addScripts(chrome, tab).catch(() => undefined);
      if (afterReload) await local.set({ extension_refresh_tabs: false });
    })().finally(() => { refreshingTabs = null; });
    return refreshingTabs;
  }

  async function tick() {
    const delivered = await capturer.deliver().catch((error) => { void log(`Captures could not be stored: ${error.message}`, "Captures could not be stored"); });
    await capturer.resumeFiles(delivered).catch((error) => log(`File retrieval: ${error.message}`, "File retrieval failed"));
    if (await reloadForHostRevision().catch(async (error) => {
      await log(`Extension could not reload: ${error.message}`, "Extension could not reload");
      return false;
    })) return;
    await Promise.all([
      importJob.step().catch((error) => log(`Provider import: ${error.message}`, "Provider import failed")),
      chatActions.step().catch((error) => log(`Chat action: ${error.message}`, "Chat action failed")),
    ]);
  }

  async function sweep(reason) {
    for (const tab of await chatTabs(chrome)) void changed(tab.id, reason);
  }

  async function wake(reason) {
    await chrome.alarms.create(TICK, { periodInMinutes: 1 });
    await chrome.alarms.create(SWEEP, { periodInMinutes: 15 });
    await refreshPageScripts(reason === "installed");
    await tick();
    await sweep("opened");
  }

  async function captureNow(tabId) {
    await captureTab(tabId, "asked", true);
    return pageState(await chrome.tabs.get(tabId));
  }

  // What this extension's script in a chat page may ask, for its own tab.
  const pageHandlers = {
    "polylogue.provider-request": async (_message, { tab }) => {
      try { await capturer.scheduler.authorize(providerOf(tab.url), tab.id); return { ok: true }; }
      catch (error) { return { error: error.message, until: error.until ?? null }; }
    },
    "polylogue.changed": (message, { tab }) => {
      void changed(tab.id, message.reason);
      return { ok: true };
    },
    "polylogue.page": (_message, { tab }) => pageState(tab),
    "polylogue.capture": (_message, { tab }) => captureNow(tab.id),
    "polylogue.note": async (message, sender) => {
      const { request_id, body, quote, source } = notePayload(message.note, sender);
      return { note: await host.call("internal selection-note", { body, quote, ...source }, request_id) };
    },
    // A provider page never receives a reader address or its sign-in token.
    "polylogue.open-note": async ({ source, id, target }, sender) => {
      noteSource(source, sender);
      let path;
      if (target === "note" && /^[a-f0-9-]{36}$/i.test(id)) {
        path = "/a/" + encodeURIComponent(`annotation:${id}@${id}`);
      } else if (target === "message") {
        const { conversations } = await host.call("internal conversations", {
          provider: source.provider, ids: [source.conversation_id],
        });
        // The archive origin can differ from the extension provider name.
        const origin = conversations[0]?.session?.split(":")[0];
        if (!origin) throw new Error("The conversation is unavailable.");
        path = "/m/" + encodeURIComponent(`${origin}:${source.message_id}`);
      } else throw new Error("Unknown note target.");
      const { url } = await host.call("internal reader-url", {});
      await chrome.tabs.create({ url: new URL(path, url).href });
      return { ok: true };
    },
    "polylogue.hide-panel": async (_message, { tab }) => {
      const now = await settings();
      await local.set({ settings: { ...now, hidden_sites: [...new Set([...now.hidden_sites, new URL(tab.url).hostname])] } });
      return { ok: true };
    },
  };

  // What the popup, the extension's own page, may ask.
  const popupHandlers = {
    "polylogue.capture": (message) => captureNow(message.tabId),
    "polylogue.popup": (message) => popup(message.tabId),
    "polylogue.export-refused": async (message) => ({ text: await outbox.refusedText(message.key) }),
    "polylogue.settings": async (message) => {
      const now = await settings();
      const next = { ...now };
      if (typeof message.automatic === "boolean") next.automatic = message.automatic;
      if (typeof message.panel === "boolean") next.panel = message.panel;
      if (message.show_site) next.hidden_sites = now.hidden_sites.filter((site) => site !== message.show_site);
      await local.set({ settings: next });
      return next;
    },
    "polylogue.answer": async (message) => {
      const id = message.id;
      const value = message.value === "allow" ? "allow" : "deny";
      // A held turn can be decided once. Reopening the popup or restarting
      // the worker must still repeat the same decision after a lost reply.
      return host.call("internal chat answer", { id, value }, `chat-answer/${id}/${value}`);
    },
    "polylogue.reader": async ({ session: conversation }) => {
      try {
        const { url } = await host.call("internal reader-url", conversation ? { session: conversation } : {});
        await chrome.tabs.create({ url });
        return {};
      } catch (error) {
        return { error: error.code, message: error.message };
      }
    },
  };

  // The handlers a sender may use. Page scripts cannot send here; this
  // keeps one of our own scripts in a page from answering for the operator.
  function handlersFor(sender) {
    if (sender.id !== chrome.runtime.id) return {};
    if (sender.url?.startsWith(chrome.runtime.getURL(""))) return popupHandlers;
    return sender.frameId === 0 && providerOf(sender.tab?.url || "") ? pageHandlers : {};
  }

  chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
    if (!(message?.type in pageHandlers) && !(message?.type in popupHandlers)) return false;
    const handler = handlersFor(sender)[message.type];
    if (!handler) {
      sendResponse({ error: "not_allowed" });
      return true;
    }
    Promise.resolve()
      .then(() => handler(message, sender))
      .then(sendResponse, (error) => sendResponse({ error: String(error.code || error.message || error), message: error.message }));
    return true;
  });
  chrome.alarms.onAlarm.addListener((alarm) => {
    if (alarm.name === TICK) void tick();
    if (alarm.name === SWEEP) void sweep("sweep");
  });
  // A loaded chat tab can lack its scripts after an extension reload.
  // The normal capture request installs them if its page port is missing.
  chrome.tabs.onUpdated.addListener((tabId, update, tab) => {
    if (update.status === "complete" && providerOf(tab.url)) void changed(tabId, "opened");
  });
  chrome.tabs.onRemoved?.addListener((tabId) => {
    running.delete(tabId);
    looks.delete(tabId);
  });
  chrome.runtime.onInstalled.addListener(() => void wake("installed"));
  chrome.runtime.onStartup.addListener(() => void wake("started"));
  if (revision) void refreshPageScripts().catch((error) => log(`Page scripts could not be refreshed: ${error.message}`, "Page scripts could not be refreshed"));

  return { capturer, outbox, tick, changed, captureTab, pageState, popup, pageHandlers, popupHandlers };
}
