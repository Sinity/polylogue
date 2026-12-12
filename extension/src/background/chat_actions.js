// Chat actions: turns queued with `polylogue SESSION send` and
// `polylogue start --in chatgpt`. The
// extension claims one at a time through the host, opens the conversation in
// a background tab, drafts the turn or sends it, and reports what happened.
// Replies come back through regular capture.

import { attachmentInPage, chatActionInPage, failureOutcome, submitInPage } from "../actions/chatgpt.js";
import { decode, encode } from "./base64.js";
import { ProviderScheduler } from "./provider.js";
import { askPage, loaded } from "./tabs.js";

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

  /** Only a new grant starts a run. A repeated RPC can also return an action. */
  step() {
    if (!this.running) {
      this.running = (async () => {
        try {
          const by = await this.instance();
          const { action, grant } = await this.host.call("internal chat claim", { by });
          if (grant?.kind === "prepare" && grant.claim?.by === by && grant.claim.generation
            && action?.status === "claimed" && action.claimed_by === by) await this.run(action, grant.claim);
        } finally {
          this.running = null;
        }
      })();
    }
    return this.running;
  }

  async inPage(target, func, args) {
    const [result] = await this.chrome.scripting.executeScript({ target, world: "ISOLATED", func, args });
    if (!result?.documentId || (target.documentIds && result.documentId !== target.documentIds[0])) {
      throw new Error("chat_document_changed");
    }
    return result;
  }

  async scope(tabId, action, generation, prepared) {
    const answer = await this.scheduler.run("chatgpt", () => askPage(this.chrome, tabId, { type: "action_scope", action, generation, prepared }),
      { priority: -1, owner: tabId });
    if (answer.status !== 200 || !answer.info?.scope) throw new Error(answer.error || "provider_scope_unknown");
    return answer.info.scope;
  }

  async passFiles(action, claim, target) {
    const transfer = async (...args) => {
      const { result } = await this.inPage(target, attachmentInPage, [action.id, claim.generation, ...args]);
      if (!result?.ok) throw new Error("protocol_attachment_transfer_incomplete");
    };
    for (const item of action.attachments || []) {
      await transfer("start", item);
      const bytes = decode((await this.host.call("internal chat attachment", { id: action.id, attachment: item.id, claim })).bytes);
      if (bytes.length !== item.size) throw new Error("protocol_attachment_size_mismatch");
      for (let at = 0; at < bytes.length; at += CHUNK_BYTES) {
        await transfer("append", item, at, encode(bytes.subarray(at, at + CHUNK_BYTES)));
      }
      await transfer("finish", item);
    }
  }

  async run(action, claim) {
    const report = (update) => this.host.call("internal chat report", { id: action.id, claim, update });
    const runId = claim.generation;
    let target;
    let attempted = false;
    let lost = false;
    let renewal;
    const renew = () => {
      renewal ||= report({ outcome: "renew" }).then((answer) => {
        if (answer.action?.status !== "claimed" || answer.action.claimed_by !== claim.by) lost = true;
      }).catch(() => { lost = true; }).finally(() => { renewal = null; });
      return renewal;
    };
    const timer = setInterval(renew, RENEW_MS);
    try {
      const tab = await this.chrome.tabs.create({ url: actionUrl(action), active: false });
      await loaded(this.chrome, tab.id);
      const initial = await this.inPage({ tabId: tab.id }, attachmentInPage, [action.id, runId, "begin"]);
      if (!initial.result?.ok) throw new Error("protocol_attachment_run_mismatch");
      target = { tabId: tab.id, documentIds: [initial.documentId] };
      const scope = action.submit ? await this.scope(tab.id, action.id, runId, false) : null;
      await this.passFiles(action, claim, target);
      await renew();
      if (lost) throw new Error("chat claim lost");
      const { result } = await this.inPage(target, chatActionInPage, [action, runId]);
      if (!result?.ok) throw new Error(result?.detail || "the page gave no answer");
      if (!action.submit && result.outcome === "drafted") {
        await report({ outcome: "drafted",
          url: result.provider_conversation_url, model: result.observed_model, effort: result.observed_effort,
          project: result.observed_project_ref, attachment_count: result.provider_evidence.attachment_count,
        });
        return;
      }
      if (!action.submit || result.outcome !== "prepared") throw new Error("unknown page result");
      const baseline = action.conversation ? await this.baseline(tab.id, action.conversation, scope) : null;
      if (baseline && (baseline.scope !== scope || (result.project && baseline.project !== result.project))) {
        throw new Error("provider target mismatch");
      }
      clearInterval(timer);
      await renewal;
      if (lost) throw new Error("chat claim lost");
      if (await this.scope(tab.id, action.id, runId, true) !== scope) throw new Error("provider scope changed");
      const binding = { tab: tab.id, document: initial.documentId, scope };
      // No retry, even if the connection dies while the writer is committing.
      attempted = true;
      const { grant, action: current } = await report({ outcome: "begin_submit", binding });
      if (grant?.kind !== "submit" || grant.claim?.by !== claim.by || grant.claim.generation !== runId
        || current?.id !== action.id || current.status !== "claimed" || current.claimed_by !== claim.by
        || grant.binding?.tab !== tab.id
        || grant.binding.document !== initial.documentId || grant.binding.scope !== scope) {
        throw new Error("no fresh submit grant");
      }
      const { result: clicked } = await this.inPage(target, submitInPage, [action.id, runId, baseline]);
      if (!clicked?.conversation || (action.conversation && action.conversation !== clicked.conversation)
        || (action.conversation && !baseline && !clicked.turn)) throw new Error("unverified conversation after submit");
      const captured = await this.capture(tab.id, {
        id: action.id, claim, binding, conversation: clicked.conversation, turn: clicked.turn, text: action.text,
        project: result.project || baseline?.project, baseline, previous: clicked.previous,
        evidence: { url: clicked.url, model: action.model, effort: action.effort, attachment_count: action.attachments?.length || 0,
          baseline_complete: !action.conversation || Boolean(baseline) },
      });
      // The outbox owns submission evidence until the writer accepts it.
      if (!captured?.reported || captured.conversation !== clicked.conversation
        || !captured.confirmedTurn || (clicked.turn && captured.confirmedTurn !== clicked.turn)) {
        throw new Error("the submitted turn has no acknowledged capture");
      }
      await this.chrome.tabs.remove(tab.id).catch(() => undefined);
    } catch (error) {
      const failed = failureOutcome(error);
      const update = attempted
        ? { outcome: "outcome_unknown", detail: error.message }
        : { outcome: "failed_before_transfer", reason: failed.outcome, detail: failed.detail };
      await report(update).catch(() => undefined);
      this.log(`Chat action ${action.id} ended: ${update.detail}`);
    } finally {
      clearInterval(timer);
      if (target) await this.inPage(target, attachmentInPage, [action.id, runId, "discard"]).catch(() => undefined);
    }
  }
}
