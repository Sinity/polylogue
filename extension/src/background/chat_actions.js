// Chat actions: turns queued with `polylogue SESSION send` and
// `polylogue start --in chatgpt`. The
// extension claims one at a time through the host, opens the conversation in
// a background tab, drafts the turn or sends it, and reports what happened.
// Replies come back through regular capture.

import { attachmentInPage, chatActionInPage, failureOutcome, observeInPage, submitInPage } from "../actions/chatgpt.js";
import "../bytes.js";
import { submissionObservation } from "./capture.js";
import { ProviderScheduler } from "./provider.js";
import { PROVIDERS, askPage, loaded, providerOf } from "./tabs.js";

const { PAGE_CHUNK_BYTES, turnDigest } = globalThis.polylogueBytes;

const RENEW_MS = 60_000;
// The writer's chat claim (CHAT_CLAIM_MS in the model).
const CLAIM_MS = 180_000;

/** The host or its connection failed; the writer never answered. */
function transportFailure(error) {
  return /^(host_|native_)/.test(String(error?.code || ""));
}
const CONFIRM_WINDOW_MS = 24 * 60 * 60 * 1000;
// How long the tab a chat action opened waits for the provider's reply
// before it is left open for the operator, and how often it looks.
const REPLY_WAIT_MS = 30 * 60 * 1000;
const REPLY_POLL_MS = 5_000;

const CHATGPT = PROVIDERS.chatgpt;

/** Where an action's turn is written. */
export function actionUrl(action) {
  const { origin } = new URL(CHATGPT.home);
  if (action.conversation) return `${origin}/${CHATGPT.path}/${encodeURIComponent(action.conversation)}`;
  if (action.project) {
    let project = String(action.project);
    if (project.startsWith(`${origin}/g/`)) project = project.slice(`${origin}/g/`.length);
    return `${origin}/g/${project.replace(/^\/+|\/+$/g, "")}/project`;
  }
  return `${origin}/`;
}

export class ChatActions {
  constructor({ chrome, host, instance, outbox, baseline, capture, reply, scheduler = new ProviderScheduler(),
    log = () => {}, sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms)), now = () => Date.now() }) {
    this.chrome = chrome;
    this.host = host;
    this.instance = instance;
    this.outbox = outbox;
    this.capture = capture;
    this.reply = reply;
    this.sleep = sleep;
    this.now = now;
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
          for (const submission of await this.outbox.submissions()) {
            await this.confirm(submission, by).catch((error) => this.log(`Chat confirmation ${submission.id}: ${error.message}`, "Chat confirmation failed"));
          }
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
      const { bytes } = await this.host.call("internal chat attachment", { id: action.id, attachment: item.id, claim });
      // Keep the host's base64 until the destination decodes it. Only split
      // between complete quanta so each page call has an exact byte offset.
      const chars = 4 * Math.floor(PAGE_CHUNK_BYTES / 3);
      if (typeof bytes !== "string" || bytes.length !== 4 * Math.ceil(item.size / 3)) throw new Error("protocol_attachment_size_mismatch");
      for (let at = 0; at < bytes.length; at += chars) {
        await transfer("append", item, at / 4 * 3, bytes.slice(at, at + chars));
      }
      await transfer("finish", item);
    }
  }

  // A queued recipe is not proof of dispatch. Only the matching document
  // can supply the turn, which must then be read back through the provider.
  async confirm(submission, by) {
    const { id, claim, binding, observation, expires } = submission;
    const tab = await this.chrome.tabs.get(binding.tab).catch(() => null);
    if (providerOf(tab?.url) !== "chatgpt" || claim.by !== by || Date.now() >= expires) {
      await this.outbox.finishSubmission(observation);
      return false;
    }
    if (!submission.witness) {
      const target = { tabId: binding.tab, documentIds: [binding.document] };
      const { result: witness } = await this.inPage(target, observeInPage, [id, claim.generation]);
      // A prepared document may still be entering the original click RPC.
      if (witness === undefined) return false;
      if (!witness?.conversation || !witness.turn || !Number.isFinite(witness.clickedAt)
        || (submission.conversation && submission.conversation !== witness.conversation)) {
        await this.outbox.finishSubmission(observation);
        return false;
      }
      submission = { ...submission, witness };
      await this.outbox.trackSubmission(submission);
    }
    const { conversation, turn, url, clickedAt } = submission.witness;
    const captured = await this.capture(binding.tab, { ...submission, conversation, turn, clickedAt,
      evidence: { ...submission.evidence, url } });
    return captured?.reported && captured.conversation === conversation && captured.confirmedTurn === turn
      ? submission.witness : null;
  }

  async closeAfterReply(tabId, { conversation, turn, scope }) {
    const deadline = this.now() + REPLY_WAIT_MS;
    try {
      while (this.now() < deadline) {
        const captured = await this.reply(tabId, { conversation, turn, scope });
        if (captured?.settled) {
          const files = await captured.files;
          if (files?.failed) break;
          await this.chrome.tabs.remove(tabId).catch(() => undefined);
          return true;
        }
        await this.sleep(REPLY_POLL_MS);
      }
    } catch (error) {
      this.log(`The reply in tab ${tabId} was not captured: ${error.code || error.message}`, "Reply was not captured");
    }
    return false;
  }

  async run(action, claim) {
    const report = (update) => this.host.call("internal chat report", { id: action.id, claim, update });
    const runId = claim.generation;
    let target;
    let attempted = false;
    let tracked = false;
    let lost = false;
    let renewal;
    // The writer's claim lasts CLAIM_MS from its last accepted renewal. A
    // renewal the host could not carry leaves that claim standing: the next
    // tick retries, and only a refusal or the claim's expiry ends the run.
    let claimUntil = Date.now() + CLAIM_MS;
    const renew = () => {
      const asked = Date.now();
      renewal ||= report({ outcome: "renew" }).then((answer) => {
        if (answer.action?.status !== "claimed" || answer.action.claimed_by !== claim.by) lost = true;
        else claimUntil = asked + CLAIM_MS;
      }).catch((error) => {
        if (!transportFailure(error) || Date.now() >= claimUntil) lost = true;
      }).finally(() => { renewal = null; });
      return renewal;
    };
    const timer = setInterval(renew, RENEW_MS);
    try {
      const tab = await this.chrome.tabs.create({ url: actionUrl(action), active: false });
      await loaded(this.chrome, tab.id);
      const initial = await this.inPage({ tabId: tab.id }, attachmentInPage, [action.id, runId, "begin"]);
      if (!initial.result?.ok) throw new Error("protocol_attachment_run_mismatch");
      target = { tabId: tab.id, documentIds: [initial.documentId] };
      // The functions run in the page use the provider script. Asking the page
      // adds the scripts when Chrome has not.
      await askPage(this.chrome, tab.id, { type: "page" });
      const scope = action.submit ? await this.scope(tab.id, action.id, runId, false) : null;
      await this.passFiles(action, claim, target);
      await renew();
      if (lost) throw new Error("chat claim lost");
      const { result } = await this.inPage(target, chatActionInPage, [action, runId, CHATGPT.hosts]);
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
      const submission = { id: action.id, claim, binding, observation: submissionObservation(claim), expires: Date.now() + CONFIRM_WINDOW_MS,
        conversation: action.conversation ?? null, newConversation: !action.conversation, textDigest: await turnDigest(action.text),
        project: result.project, baseline: baseline && { scope: baseline.scope, project: baseline.project },
        evidence: { model: action.model, effort: action.effort, attachment_count: action.attachments?.length || 0,
          baseline_complete: !action.conversation || Boolean(baseline) },
      };
      const dispatch = await this.scheduler.run("chatgpt", async () => {
        // No retry, even if the connection dies while the writer is committing.
        attempted = true;
        const { grant, action: current } = await report({ outcome: "begin_submit", binding });
        if (grant?.kind !== "submit" || grant.claim?.by !== claim.by || grant.claim.generation !== runId
          || current?.id !== action.id || current.status !== "claimed" || current.claimed_by !== claim.by
          || grant.binding?.tab !== tab.id
          || grant.binding.document !== initial.documentId || grant.binding.scope !== scope) {
          throw new Error("no fresh submit grant");
        }
        await this.outbox.trackSubmission(submission);
        tracked = true;
        const { result } = await this.inPage(target, submitInPage, [action.id, runId, baseline, scope]);
        return result;
      }, { priority: -1, owner: tab.id });
      if (dispatch?.status !== 200) throw new Error(dispatch?.error || "unverified chat dispatch");
      const witness = await this.confirm(submission, claim.by);
      if (!witness) throw new Error("the submitted turn has no acknowledged capture");
      // The tab is the reply's only observer; it closes once the finished
      // reply and its files are captured, and otherwise stays open.
      this.replied = this.closeAfterReply(tab.id, { conversation: witness.conversation, turn: witness.turn, scope });
    } catch (error) {
      const failed = failureOutcome(error);
      const update = attempted
        ? { outcome: "outcome_unknown", detail: error.message }
        : { outcome: "failed_before_transfer", reason: failed.outcome, detail: failed.detail };
      await report(update).catch(() => undefined);
      this.log(`Chat action ${action.id} ended: ${update.detail}`, "Chat action ended with a problem");
    } finally {
      clearInterval(timer);
      if (target && !tracked) await this.inPage(target, attachmentInPage, [action.id, runId, "discard"]).catch(() => undefined);
    }
  }
}
