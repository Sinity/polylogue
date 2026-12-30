// Capturing a conversation: its JSON from the provider (through the page),
// then one capture handed to the host. A capture goes into the outbox first
// and leaves it only when the host has synced it. Files the conversation
// names are downloaded after it is stored, never before: a large file
// downloads slowly, and the conversation must not wait for it.

import "../bytes.js";
import "../capture_state.js";
import { ProviderScheduler } from "./provider.js";
import { askPage, chatTabs, PageError, providerOf } from "./tabs.js";

const { sha256, turnDigest } = globalThis.polylogueBytes;
const captureState = globalThis.polylogueCaptureState;
const KIND = "browser_observation";
// The host's refusals of a capture's own content: sending it again cannot
// succeed. Other failures (a missing host, a full disk) are retried.
const REFUSED_FOR_GOOD = new Set([
  "capture_not_json", "capture_names_no_conversation", "capture_has_no_conversation", "native_message_invalid",
]);

export class CaptureError extends Error {
  constructor(code, { status = null, retryAfter = null } = {}) {
    super(code);
    this.code = code;
    this.status = status;
    this.retryAfter = retryAfter;
  }
}

/** A page answer that is not a success, as an error. */
function refused(answer) {
  return new CaptureError(answer.error || `provider_http_${answer.status}`, {
    status: answer.status,
    retryAfter: answer.retry_after ?? null,
  });
}

/** Preserve provider bytes verbatim. The host checks this leading ID during
 * its frame walk without reparsing the conversation history. */
export function captureBody({ id, provider, conversation, url, raw = null, session = null, temporary = false, scope = null, reason, version, revision, now = new Date() }) {
  const provenance = { captured_at: now.toISOString(), source_url: url, extension_version: version, reason,
    capture_content: raw ? "provider" : "rendered_turns", scope };
  if (revision) provenance.extension_revision = revision;
  const head = { capture_id: id, polylogue_capture_kind: KIND, schema_version: 2, provenance };
  const reading = { ...session, provider, provider_session_id: conversation, session_kind: temporary ? "temporary" : "standard" };
  const payload = raw ? [',"raw_provider_payload":', raw] : [];
  return new Blob([JSON.stringify(head).slice(0, -1), ...payload, ',"session":', JSON.stringify(reading), "}"],
    { type: "application/json" });
}

/**
 * The conversation as content, for telling whether it changed: keys in
 * order, and ChatGPT's `safe_urls` in sorted order because the provider
 * reshuffles it on each read. Other arrays keep their meaningful order. A key whose
 * value is null counts as absent: claude.ai sends `"flags": null` on some
 * reads of an unchanged conversation and leaves it out on others.
 */
function content(value, key = null) {
  if (Array.isArray(value)) {
    const items = value.map((item) => content(item));
    return key === "safe_urls" && items.every((item) => item === null || typeof item !== "object")
      ? items.sort((a, b) => JSON.stringify(a).localeCompare(JSON.stringify(b)))
      : items;
  }
  if (value && typeof value === "object") {
    return Object.fromEntries(Object.keys(value).filter((key) => value[key] !== null).sort()
      .map((key) => [key, content(value[key], key)]));
  }
  return value;
}

export function submissionObservation({ by, generation }) {
  return `${by}:${generation}`;
}

function activeBranch(snapshot) {
  const seen = new Set();
  const messages = new Map();
  let key = snapshot?.current_node;
  if (typeof key !== "string") return null;
  while (key) {
    const node = snapshot.mapping?.[key];
    if (!node || seen.has(key)) return null;
    seen.add(key);
    if (node.message?.id) messages.set(node.message.id, node.message);
    key = node.parent;
  }
  return messages;
}

async function coversPage(snapshot, shown) {
  if (!Array.isArray(shown?.proof) || shown.proof.length === 0) return false;
  const messages = activeBranch(snapshot);
  if (!messages) return false;
  for (const [id, digest] of shown.proof) {
    const parts = messages.get(id)?.content?.parts;
    if (!Array.isArray(parts)) return false;
    const text = parts.filter((part) => typeof part === "string").join("\n");
    if (await turnDigest(text) !== digest) return false;
  }
  return true;
}

/** Whether the active branch ends in a finished reply after `turn`. */
export function replySettled(snapshot, turn) {
  const branch = activeBranch(snapshot);
  const last = snapshot?.mapping?.[snapshot.current_node]?.message;
  return Boolean(branch?.has(turn) && last && last.id !== turn
    && last.author?.role === "assistant" && last.status === "finished_successfully");
}

function userTurns(snapshot) {
  return Object.values(snapshot?.mapping || {}).map((node) => node?.message)
    .filter((message) => message?.id && message.author?.role === "user");
}

function turnTime(value) {
  if (typeof value !== "number") return Date.parse(value);
  return value < 1e10 ? value * 1000 : value;
}

export class Capturer {
  /**
   * `chrome` and `host` are the browser and the host; `outbox`
   * keeps captures until the host has them; `seen` remembers what each
   * conversation held when it was last captured across browser restarts; IndexedDB keeps pending file receipts.
   */
  constructor({ chrome, host, outbox, seen, instance, scheduler = new ProviderScheduler(), log = () => {} }) {
    this.chrome = chrome;
    this.scheduler = scheduler;
    this.host = host;
    this.outbox = outbox;
    this.seen = seen;
    this.instance = instance;
    this.log = log;
    this.delivering = null;
    this.downloading = new Map();
  }

  /**
   * A tab's own conversation is first asked what its page shows. A sweep
   * whose page shows what it showed at the conversation's last capture,
   * which the archive holds, ends there without fetching from the provider.
   */
  async capture(tabId, provider, options = {}) {
    const shown = options.id ? null : await this.shownOnPage(tabId);
    if (options.reason === "sweep" && !options.force && shown && (await this.shownUnchanged(provider, shown))) {
      return { outcome: "unchanged", provider, conversation: shown.conversation, confirmedTurn: null };
    }
    const { observed, ...done } = await this.fetchAndStore(tabId, provider, { ...options, shown });
    if (observed) {
      await this.seen.set({ [`covered page ${provider}:${done.conversation}`]: shown.digest });
    }
    return done;
  }

  /** The tab's conversation and a digest of what its page shows, or null. */
  async shownOnPage(tabId) {
    const page = await askPage(this.chrome, tabId, { type: "page", shown: true }).catch(() => null);
    if (page?.status !== 200 || !page.info?.id || typeof page.shown !== "string") return null;
    return { conversation: page.info.id, digest: page.info.temporary ? `temporary:${page.shown}` : page.shown, proof: page.proof };
  }

  async shownUnchanged(provider, shown) {
    const key = `${provider}:${shown.conversation}`;
    const known = await this.seen.get({ [`covered page ${key}`]: null });
    if (known[`covered page ${key}`] !== shown.digest || (await this.outbox.pending(provider, shown.conversation)).length) return false;
    const held = await this.held(provider, shown.conversation).catch(() => null);
    return captureState.holdsCapture(held) && !captureState.needsFiles(held);
  }

  /** The capture state of a conversation, as the host answers it. */
  async held(provider, conversation) {
    return (await captureState.conversations(this.host, provider, [conversation]))[0];
  }

  async conversation(tabId, provider, id, scope, before, background) {
    return this.scheduler.run(provider, () => askPage(this.chrome, tabId, { type: "conversation", id, scope }),
      { background, owner: tabId, before });
  }

  async baseline(tabId, id, scope) {
    const page = await this.conversation(tabId, "chatgpt", id, scope);
    if ([401, 403, 404].includes(page.status)) return null;
    if (page.status !== 200 || !page.body) throw refused(page);
    const snapshot = JSON.parse(await page.body.text());
    if (snapshot.conversation_id !== id || !snapshot.mapping) throw new CaptureError("wrong_provider_conversation");
    return { ids: userTurns(snapshot).map((message) => message.id), scope: page.info.scope ?? null, project: snapshot.gizmo_id ?? null };
  }

  /** Captures the conversation a chat action wrote into; `settled` once
   * its reply to `turn` is finished, with that capture's file retrieval. */
  reply(tabId, { conversation, turn, scope }) {
    return this.capture(tabId, "chatgpt", { id: conversation, reason: "chat action", scope, replyTo: turn });
  }

  async confirm(tabId, confirm) {
    const deadline = Date.now() + 30_000;
    do {
      const captured = await this.capture(tabId, "chatgpt", { id: confirm.conversation, reason: "chat action",
        force: true, confirm, scope: confirm.binding.scope });
      if (captured.outcome !== "pending") return captured;
      await new Promise((resolve) => setTimeout(resolve, 500));
    } while (Date.now() < deadline);
    throw new CaptureError("provider_turn_receipt_timeout");
  }

  async fetchAndStore(tabId, provider, { id = null, reason = "changed", force = false, confirm = null, before = null, scope = null, shown = null, replyTo = null } = {}) {
    const capturedAt = new Date();
    const page = await this.conversation(tabId, provider, id, scope, before, reason === "import_job");
    if (page.status !== 200) throw refused(page);
    const { info } = page;
    const conversation = info.id;
    if (id && id !== conversation) throw new CaptureError("wrong_provider_conversation");
    if (!conversation) throw new CaptureError("no_conversation_on_page");
    const key = `${provider}:${conversation}`;
    const raw = page.body;
    // A capture without the provider's JSON or page turns holds no
    // conversation. Storing it would archive an empty session, and its
    // fingerprint (of nothing) would make every later read look unchanged.
    if (!raw && !(info.session?.turns?.length > 0)) throw new CaptureError("no_conversation_content");
    const snapshot = raw ? JSON.parse(await raw.text()) : null;
    const account = info.scope ?? null;
    if ((scope && account !== scope) || (confirm?.baseline && confirm.baseline.scope !== account)) {
      throw new CaptureError("provider_scope_changed");
    }
    let confirmedTurn = null, evidence;
    if (confirm) {
      if (!account || account !== confirm.binding.scope || confirm.claim.by !== await this.instance()) {
        throw new CaptureError("provider_scope_changed");
      }
      if (provider !== "chatgpt" || !raw || snapshot.conversation_id !== conversation
        || (confirm.baseline && (snapshot.gizmo_id ?? null) !== confirm.baseline.project)
        || (confirm.project && snapshot.gizmo_id !== confirm.project)) throw new CaptureError("wrong_provider_conversation");
      const users = userTurns(snapshot);
      const matches = users.filter((message) => message.id === confirm.turn);
      const [turn] = matches;
      const parts = turn?.content?.parts;
      // Without a baseline, a newly rendered message might already have
      // existed on an unrendered branch or in a conversation just opened.
      if (matches.length !== 1 || (confirm.newConversation && users.length !== 1)
        || (!confirm.baseline && !(turnTime(turn.create_time) >= confirm.clickedAt))
        || activeBranch(snapshot)?.get(confirm.turn) !== turn || !Array.isArray(parts)
        || await turnDigest(parts.filter((part) => typeof part === "string").join("\n")) !== confirm.textDigest) {
        return { outcome: "pending", provider, conversation, confirmedTurn: null };
      }
      confirmedTurn = turn.id;
      evidence = { ...confirm.evidence, current_node: snapshot.current_node ?? null, conversation_update_time: snapshot.update_time ?? null,
        user_turn_status: turn.status ?? null, project: snapshot.gizmo_id ?? null };
    }
    // Identical turns can acquire temporary status without a text change.
    const identity = [account, content(snapshot ?? info.session)];
    if (info.temporary) identity.push("temporary");
    const fingerprint = await sha256(JSON.stringify(identity));
    const seenKey = `capture receipt ${key}`;
    let prior = (await this.seen.get({ [seenKey]: null }))[seenKey];
    const observed = provider === "chatgpt" && shown?.conversation === conversation && await coversPage(snapshot, shown);
    const pending = await this.outbox.pending(provider, conversation);
    const work = { tabId, before, background: reason === "import_job" };
    const matching = pending.filter((item) => item.scope === account);
    // Resume interrupted retrieval only in the observed account. An older
    // receipt is independent of any newer observation of this conversation.
    for (const row of pending) if (!prior || row.key > prior.key) prior = row;
    // A capture still waiting for the host is the latest observation; the
    // next one is compared with it, not with an older acknowledged one.
    const queued = await this.outbox.latestQueued(provider, conversation);
    let item = null;
    if (queued && (!prior || queued.key > prior.key)) {
      if (!force && queued.scope === account && queued.fingerprint === fingerprint) {
        const result = (await this.deliver()).get(queued.id);
        if (!result?.receipt) {
          return { outcome: result?.refused ? "refused" : "waiting", provider, conversation, temporary: info.temporary, confirmedTurn: null };
        }
        item = result;
      }
      prior = queued;
    }
    item ||= !force && matching.find((row) => row.id === prior.id && row.fingerprint === fingerprint);
    for (const row of matching) if (row !== item) this.retrieve(row, work);
    let outcome = "unchanged";
    if (force || !item) {
      if (!force && prior?.fingerprint === fingerprint) {
        const held = await this.held(provider, conversation);
        if (captureState.holdsCapture(held)) {
          const settled = replyTo ? { settled: replySettled(snapshot, replyTo) } : {};
          // A spool entry confirms the conversation only. An import still
          // needs the host's file results for this exact capture.
          const checkFiles = (work.background && held.state === "spooled")
            || ((work.background || replyTo || reason === "sweep") && captureState.needsFiles(held));
          if (prior.receipt && checkFiles) {
            return { outcome, provider, conversation, observed, files: this.retrieve(prior, { ...work, retry: true }), ...settled };
          }
          return { outcome, provider, conversation, observed, confirmedTurn: null, ...settled };
        }
      }
      const { version, version_name: revision } = this.chrome.runtime.getManifest();
      const observation = confirm ? submissionObservation(confirm.claim) : `${await this.instance()}:${crypto.randomUUID()}`;
      const confirmation = confirm && {
        request: crypto.randomUUID(), id: confirm.id, claim: confirm.claim,
        update: { outcome: "submitted", binding: confirm.binding, conversation, turn: confirmedTurn, evidence },
      };
      const body = captureBody({ id: observation, provider, conversation, url: info.url, raw, session: info.session,
        scope: account, temporary: info.temporary, reason, version, revision, now: capturedAt });
      await this.outbox.add({ provider, conversation, id: observation, body, fingerprint, scope: account, confirmation });
      const results = await this.deliver();
      const result = results.get(observation) ?? (await this.outbox.pending(provider, conversation))
        .find((row) => row.id === observation);
      if (!result?.receipt) {
        return { outcome: result?.refused ? "refused" : "waiting", provider, conversation, temporary: info.temporary, confirmedTurn: null };
      }
      item = result;
      outcome = "stored";
    }
    const files = this.retrieve(item, work);
    return { outcome, provider, conversation, confirmedTurn, evidence, observed,
      temporary: info.temporary === true, title: info.session?.title || snapshot?.title || snapshot?.name || snapshot?.conversation?.title,
      receipt: item.receipt, reported: item.reported,
      ...((work.background || replyTo) && { files }), ...(replyTo && { settled: replySettled(snapshot, replyTo) }) };
  }

  retrieve(item, work) {
    const running = this.downloading.get(item.id);
    if (running) return running;
    const task = this.fetchFiles(item, work).catch((error) => {
      if (error.reason?.name === "capture_unreadable") {
        this.log(`Stored ${item.provider} capture rejected by the parser: ${error.message}`, "Capture rejected by the parser");
      } else {
        this.log(`File delivery interrupted: ${error.code || error.message}`, "File delivery interrupted");
      }
      return { failed: true, stopped: error };
    }).finally(() => this.downloading.delete(item.id));
    this.downloading.set(item.id, task);
    return task;
  }

  async downloads() {
    await Promise.all(this.downloading.values());
  }

  /** The files an accepted capture refers to, each with the `result` the
   * host holds for it. */
  async files({ id, receipt, conversation, provider, scope }) {
    const listed = await this.host.inspect(receipt).catch(async (error) => {
      if (error.reason?.name === "capture_unreadable") {
        // This is the parser's verdict on these exact stored bytes.
        await this.outbox.update(id, (row) => { row.rejected = error.message; });
      }
      throw error;
    });
    if (listed.conversation?.provider !== provider || listed.conversation?.id !== conversation
      || (listed.scope ?? null) !== scope || !Array.isArray(listed.files)) throw new CaptureError("wrong_capture");
    await this.outbox.update(id, (row) => { delete row.rejected; });
    return listed.files.filter((file) => !file.inline);
  }

  async rejection(provider, conversation) {
    const key = `capture receipt ${provider}:${conversation}`;
    const latest = (await this.seen.get({ [key]: null }))[key];
    if (!latest) return null;
    return (await this.outbox.pending(provider, conversation)).find((row) => row.id === latest.id)?.rejected ?? null;
  }

  /** Continues file retrieval for every accepted capture through an open tab
   * of the same provider, whose answers are checked against the capture's
   * account. A capture just `delivered` whose page has closed is retired
   * without a tab when it has no files. */
  async resumeFiles(delivered = new Map()) {
    const unfinished = await this.outbox.pending();
    if (!unfinished.length) return;
    const tabs = await chatTabs(this.chrome);
    const deferred = await this.scheduler.deferredProviders();
    for (const item of unfinished) {
      if (this.downloading.has(item.id)) continue;
      const tab = tabs.find((candidate) => providerOf(candidate.url) === item.provider);
      if (tab) {
        if (!deferred.includes(item.provider)) void this.retrieve(item, { tabId: tab.id, background: true });
        continue;
      }
      if (!delivered.has(item.id)) continue;
      try {
        if (!(await this.files(item)).length) await this.outbox.complete(item.id);
      } catch (error) {
        this.log(`File discovery for a ${item.provider} capture is waiting: ${error.code || error.message}`, "File discovery is waiting");
      }
    }
  }

  /** Retrieves the files the host holds no result for. With `work.retry`,
   * also asks again for those the provider refused. */
  async fetchFiles(item, work) {
    const { id, receipt, conversation, provider, scope } = item;
    let stored = false;
    // A weakly attributed retrieval is retained, but cannot complete a
    // provider import that requires confirmed attachment availability.
    let failed = false;
    for (const file of await this.files(item)) {
      if (!file.slot || !scope) failed = true;
      if (!file.slot) continue;
      if (file.result && !(file.result.refusal && work.retry)) {
        if (file.result.refusal) failed = true;
        else stored = true;
        continue;
      }
      const result = { receipt, slot: file.slot, scope, refusal: null };
      const openStream = (facts) => {
        if (facts.status !== 200 || (facts.info?.scope ?? null) !== scope) throw new CaptureError("provider_scope_changed");
        return this.host.file(result, file.size ?? null);
      };
      const request = () => this.scheduler.run(provider, () => askPage(this.chrome, work.tabId, {
        type: "file", file, conversation, scope,
      }, openStream), { background: work.background, owner: work.tabId, before: work.before });
      const first = await request().catch((error) => {
        if (!(error instanceof PageError) || error.message !== "Failed to fetch") throw error;
        return null;
      });
      const answer = !first || first.status === 408 ? await request() : first;
      if (answer.status === 429 || answer.status >= 500 || answer.error === "provider_scope_changed"
        || (work.background && [401, 403].includes(answer.status))) throw refused(answer);
      if (answer.status !== 200 || !answer.body) {
        failed = true;
        const upload = this.host.file({ ...result, refusal: answer.error || `http_${answer.status}` }, 0);
        try {
          await upload.start();
          await upload.finish();
        } finally { upload.close(); }
      } else stored = true;
    }
    await this.outbox.complete(id);
    return { stored, failed };
  }

  // Retry only the immutable evidence report, including after a worker
  // restart or lost reply. It has no path back into page execution.
  async reportCapture({ id, receipt, confirmation }) {
    const { request, claim, update } = confirmation;
    try {
      const answer = await this.host.call("internal chat report", {
        id: confirmation.id, claim, update: { ...update, capture: receipt },
      }, request);
      if (answer.action?.id !== confirmation.id || answer.action.status !== "submitted"
        || answer.action.receipt?.turn !== update.turn
        || Object.entries(receipt).some(([key, value]) => answer.action.receipt.capture?.[key] !== value)) {
        throw new CaptureError("submission_not_confirmed");
      }
      await this.outbox.reported(id);
      return true;
    } catch (error) {
      this.log(`Could not report a captured turn: ${error.message}`, "Could not report a captured turn");
      return false;
    }
  }

  /** Each foreground caller selects its own result even when it joins
   * a drain that encounters a later refusal or loses its connection. */
  deliver() {
    this.again = true;
    if (!this.delivering) {
      this.delivering = (async () => {
        const results = new Map();
        try {
          for (const item of await this.outbox.confirmations()) await this.reportCapture(item);
          while (this.again) {
            this.again = false;
            for (let item; (item = await this.outbox.oldest());) {
              const { bytes, key, confirmation } = item;
              try {
                const { receipt, capture_version } = await this.host.storeCapture(new Blob([bytes]));
                if (receipt?.observation_id !== item.id || receipt.provider !== item.provider
                  || receipt.conversation !== item.conversation || receipt.end - receipt.start !== bytes.byteLength
                  || !receipt.input || !receipt.digest) throw new CaptureError("invalid_capture_receipt");
                const accepted = await this.outbox.accept(item, receipt);
                results.set(item.id, accepted);
                await this.seen.set({
                  [`capture receipt ${item.provider}:${item.conversation}`]: accepted,
                  capture_version: capture_version ?? null,
                });
                if (confirmation) accepted.reported = await this.reportCapture({ id: item.id, receipt, confirmation });
              } catch (error) {
                if (!REFUSED_FOR_GOOD.has(error.reason?.name)) {
                  this.log(`Could not store a ${item.provider} capture: ${error.message}`, "Could not store a capture");
                  return results;
                }
                await this.outbox.refuse(key, `${error.reason.name}: ${error.message}`);
                results.set(item.id, { refused: true });
                this.log(`A ${item.provider} capture was refused and set aside: ${error.message}`, "Capture refused and set aside");
              }
            }
          }
          return results;
        } finally { this.delivering = null; }
      })();
    }
    return this.delivering;
  }
}
