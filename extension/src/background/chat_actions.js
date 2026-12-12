// Chat actions: turns queued with `polylogue SESSION send` and
// `polylogue start --in chatgpt`. The
// extension claims one at a time through the host, opens the conversation in
// a background tab, drafts the turn or sends it, and reports what happened.
// Replies come back through regular capture.

import { attachmentInPage, cancelChatActionInPage, chatActionInPage, failureOutcome } from "../actions/chatgpt.js";
import { decode, encode } from "./base64.js";
import { ProviderScheduler } from "./provider.js";
import { loaded } from "./tabs.js";

const CHUNK_BYTES = 256 * 1024;
const RENEW_MS = 60_000;

/** Where an action's turn is written. */
export function actionUrl(action) {
  if (action.conversation) return `https://chatgpt.com/c/${encodeURIComponent(action.conversation)}`;
  if (action.project) {
    const project = String(action.project).replace(/^https:\/\/chatgpt\.com\/g\//, "").replace(/^\/+|\/+$/g, "");
    return `https://chatgpt.com/g/${project}/project`;
  }
  return "https://chatgpt.com/";
}

export class ChatActions {
  constructor({ chrome, host, instance, baseline, capture, scheduler = new ProviderScheduler(), log = () => {} }) {
    this.chrome = chrome;
    this.host = host;
    this.instance = instance;
    this.capture = capture;
    this.baseline = baseline;
    this.scheduler = scheduler;
    this.log = log;
    this.running = null;
  }

  /** Claims an action and runs it, unless one is running here already. */
  step() {
    if (!this.running) {
      this.running = (async () => {
        try {
          const by = await this.instance();
          const { action } = await this.host.call("internal chat claim", { by });
          if (action) await this.run(action, by);
        } finally {
          this.running = null;
        }
      })();
    }
    return this.running;
  }

  async inPage(tabId, func, args) {
    const [result] = await this.chrome.scripting.executeScript({ target: { tabId }, world: "MAIN", func, args });
    return result?.result;
  }

  async passFiles(action, runId, tabId) {
    for (const item of action.attachments || []) {
      await this.inPage(tabId, attachmentInPage, [action.id, runId, "start", item]);
      const bytes = decode((await this.host.call("internal chat attachment", { id: action.id, attachment: item.id })).bytes);
      if (bytes.length !== item.size) throw new Error("protocol_attachment_size_mismatch");
      for (let at = 0; at < bytes.length; at += CHUNK_BYTES) {
        await this.inPage(tabId, attachmentInPage, [action.id, runId, "append", item, at, encode(bytes.subarray(at, at + CHUNK_BYTES))]);
      }
      await this.inPage(tabId, attachmentInPage, [action.id, runId, "finish", item]);
    }
  }

  async run(action, by) {
    const report = (update) => this.host.call("internal chat report", { id: action.id, update: { by, ...update } });
    const runId = crypto.randomUUID();
    let sending = false;
    let preparedSend = false;
    let tab = null;
    let claimLost = false;
    // Progress reports renew the claim while the page works.
    const renew = setInterval(() => {
      void report({ outcome: "progress", phase: sending || preparedSend ? "sending" : "preparing" }).catch(() => {
        claimLost = true;
        if (tab) void this.inPage(tab.id, cancelChatActionInPage, [action.id, runId]).catch(() => undefined);
      });
    }, RENEW_MS);
    try {
      tab = await this.chrome.tabs.create({ url: actionUrl(action), active: false });
      await loaded(this.chrome, tab.id);
      await this.inPage(tab.id, attachmentInPage, [action.id, runId, "begin"]);
      if (action.attachments?.length) await this.passFiles(action, runId, tab.id);
      await report({ outcome: "progress", phase: sending || preparedSend ? "sending" : "preparing" });
      const baseline = action.conversation ? await this.baseline(tab.id, action.conversation) : null;
      const result = await this.scheduler.run("chatgpt", () => { sending = action.submit; return this.inPage(tab.id, chatActionInPage, [action, runId, baseline]); }, { priority: -1, owner: tab.id, before: async () => {
        if (claimLost) throw new Error("chat claim lost");
        preparedSend = action.submit;
        await report({ outcome: "progress", phase: preparedSend ? "sending" : "preparing" });
      } });
      if (!result?.ok) {
        const error = new Error(result?.detail || "the page gave no answer");
        error.mayHaveSent = Boolean(result?.submission_may_have_occurred);
        error.retryAfterSeconds = result?.retry_after_seconds || null;
        error.status = result?.status;
        error.retryAfter = result?.retry_after;
        throw error;
      }
      if (result.outcome === "clicked") {
        const conversation = result.provider_conversation_id;
        if (!conversation || (action.conversation && conversation !== action.conversation)
          || (action.conversation && !baseline && !result.provider_turn_id)) throw new Error("unverified conversation after submit");
        const captured = await this.capture(tab.id, { conversation, turn: result.provider_turn_id,
          text: action.text, project: result.observed_project_ref, baseline });
        if (!captured?.receipt || captured.outcome !== "stored" || captured.conversation !== conversation
          || !captured.confirmedTurn || (result.provider_turn_id && captured.confirmedTurn !== result.provider_turn_id)) {
          throw new Error("the submitted turn is not stored by a capture yet");
        }
        result.outcome = "submitted";
        result.provider_turn_id = captured.confirmedTurn;
        result.observed_project_ref = captured.evidence.project;
        result.provider_evidence = { ...result.provider_evidence, ...captured.evidence,
          receipt_source: "provider_api", baseline_complete: !action.conversation || Boolean(baseline), capture: captured.receipt };
      } else if (result.outcome !== "drafted") throw new Error("unknown page result");
      await report({
        outcome: result.outcome,
        phase: result.outcome,
        detail: result.outcome === "submitted" ? "sent; the conversation shows the new turn" : "drafted in the composer",
        receipt: {
          conversation: result.provider_conversation_id || null,
          url: result.provider_conversation_url || null,
          turn: result.provider_turn_id || null,
          model: result.observed_model || null,
          effort: result.observed_effort || null,
          project: result.observed_project_ref || null,
          evidence: result.provider_evidence || {},
          at: new Date().toISOString(),
        },
      });
      if (result.outcome === "submitted") {
        await this.chrome.tabs.remove(tab.id).catch(() => undefined);
      }
      // A draft stays open in its tab for the operator.
    } catch (error) {
      // Once the send button may have been pressed, a failure cannot say
      // whether the turn went out.
      const unknown = sending && error.mayHaveSent !== false;
      const outcome = unknown
        ? { outcome: "outcome_unknown", detail: `sending ended without a confirmation: ${error.message}` }
        : failureOutcome(error, error.retryAfterSeconds || null);
      await report({ outcome: outcome.outcome, phase: unknown ? "outcome_unknown" : "failed", detail: outcome.detail })
        .catch(() => undefined);
      this.log(`Chat action ${action.id} ended: ${outcome.detail || outcome.outcome}`);
      if (tab && !unknown) await this.inPage(tab.id, attachmentInPage, [action.id, runId, "discard"]).catch(() => undefined);
    } finally {
      clearInterval(renew);
    }
  }
}
