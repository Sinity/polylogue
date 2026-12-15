// The daemon owns acceptance, claims, and outcomes. The browser keeps the
// provider traversal for the accepted job, keyed by job ID, alongside its
// outbox. A replacement browser must verify the first listing scope.
import "../capture_state.js";
import { ImportCheckpoint } from "./import_checkpoint.js";
import { ProviderDeferred } from "./provider.js";
import { askPage, workTab } from "./tabs.js";

const captureState = globalThis.polylogueCaptureState;
const PAUSE_MS = 2000;
const CHECK_EVERY = 10;
const LIST_PASSES = 3;
const BATCH_SIZE = 28;
// Before each provider request the job checks its claim, which records
// nothing. It reports (and so renews the claim) when the claim has less than
// RENEW_MS left, or when its totals changed and PROGRESS_MS passed since the
// last report.
const RENEW_MS = 60_000;
const PROGRESS_MS = 10_000;

class ClaimLost extends Error {}
class ImportPaused extends Error {}

function progress(job) {
  return {
    id: job.id, position: null, scope: null, scan: new Map(), previous: null, repeated: false, positions: new Set(),
    observed: new Map(), passes: 0, pending: null, next: 0, retry: [],
    counts: { listed: 0, captured: 0, unchanged: 0, failed: 0 },
    listingIncomplete: false,
  };
}

export class ImportJob {
  constructor({ chrome, host, capturer, instance, indexedDB = globalThis.indexedDB, log = () => {}, now = () => Date.now(), sleep = (ms) => new Promise((r) => setTimeout(r, ms)) }) {
    this.chrome = chrome;
    this.host = host;
    this.capturer = capturer;
    this.instance = instance;
    this.checkpoints = new ImportCheckpoint(indexedDB);
    this.log = log;
    this.now = now;
    this.sleep = sleep;
    this.running = null;
  }

  step() {
    if (!this.running) {
      this.running = (async () => {
        try {
          const deferred = await this.capturer.scheduler?.deferredProviders?.() || [];
          const by = await this.instance();
          const { job, claim } = await this.host.call("internal import claim", { by, deferred });
          if (job && job.claimed_by === by && claim?.generation && claim.binding) await this.run(job, claim, by);
        } finally {
          this.running = null;
        }
      })();
    }
    return this.running;
  }

  async run(job, { generation, binding }, by) {
    const checkpoint = await this.checkpoints.read(job.provider);
    const resume = checkpoint?.id === job.id && binding.kind !== "unbound";
    const state = resume ? checkpoint : progress(job);
    const { listed, captured, unchanged, failed } = job;
    const accepted = { listed, captured, unchanged, failed };
    let verified = false;
    const save = (listingChanged = false) => this.checkpoints.save(job.provider, state, listingChanged);
    let reported = { at: this.now(), counts: JSON.stringify(accepted) };
    let expires = Date.parse(job.claim_expires_at ?? "") || 0;
    const counts = () => (verified ? { ...state.counts } : accepted);
    const answered = (answer) => {
      if (answer.job?.id !== job.id) throw new Error("the import job's claim has no accepted job");
      expires = Date.parse(answer.job.claim_expires_at ?? "") || expires;
    };
    const report = async (kind, detail = null) => {
      try {
        const reportingListing = verified || kind === "verified";
        const sent = reportingListing ? { ...state.counts } : accepted;
        answered(await this.host.call("internal import report", {
          id: job.id, by, report: {
            generation, kind, detail,
            scope: reportingListing ? state.scope : null,
            counts: sent,
          },
        }));
        reported = { at: this.now(), counts: JSON.stringify(sent) };
      } catch (error) {
        throw new ClaimLost(error.message);
      }
    };
    // Cancellation or another claim must stop the next provider request.
    const before = async () => {
      const at = this.now();
      const changed = JSON.stringify(counts()) !== reported.counts && at - reported.at >= PROGRESS_MS;
      if (changed || expires - at < RENEW_MS) return report("progress");
      try {
        answered(await this.host.call("internal import check", { id: job.id, by, generation }));
      } catch (error) {
        throw new ClaimLost(error.message);
      }
    };
    const signIn = `Sign in to ${job.provider} in this browser, then run \`polylogue import ${job.provider}\` to resume.`;
    const wrongScope = "Select the account or workspace this import began in and start the import again.";
    const { tab, opened } = await workTab(this.chrome, job.provider);
    const scheduler = this.capturer.scheduler;
    try {
      if (binding.kind === "unknown" || (binding.kind === "local" && (!resume || by !== binding.by))) {
        await report("incomplete", "The original listing cannot be verified in this browser. Start a fresh import.");
        await this.checkpoints.clear(job.provider);
        return;
      }
      if (resume && (state.scope ?? null) !== (binding.scope ?? null)) throw new ImportPaused(wrongScope);

      // Offset pages have no stable boundary when an edit moves a row.
      // Compare two complete identity sets before claiming coverage. Use
      // the union of observed identities when the provider keeps changing.
      // A pending checkpoint still needs a fresh provider observation,
      // even if every remaining item is already held.
      while (!verified || !state.pending) {
        const page = await scheduler.run(job.provider, () => askPage(this.chrome, tab.id, {
          type: "list", position: state.pending ? null : state.position,
        }), { background: true, owner: tab.id, before });
        if (retryable(page)) {
          await report("progress", "The provider asked to wait; continuing later.");
          return;
        }
        if (signInRefused(page.status)) throw new ImportPaused(signIn);
        if (page.status === 409 && page.error === "list_position_of_another_workspace") {
          throw new ImportPaused(wrongScope);
        }
        if (page.status !== 200) {
          await report("failed", `The provider's conversation list could not be read (${page.error || page.status}).`);
          await this.checkpoints.clear(job.provider);
          return;
        }
        const { conversations, offset_listing, done, next, next_partition, newest_first } = page.info;
        const scope = page.info.scope ?? null;
        const expected = verified ? state.scope : binding.scope ?? null;
        if ((verified || binding.kind !== "unbound") && scope !== expected) throw new ImportPaused(wrongScope);
        if (!verified) {
          state.scope = scope;
          await report("verified");
          verified = true;
          if (state.pending) break;
        }
        const since = job.since ? Date.parse(job.since) : null;
        for (const row of conversations) {
          if (since && row.updated_at && Date.parse(row.updated_at) < since) continue;
          if (state.scan.has(row.id)) state.repeated = true;
          record(state.scan, row);
          record(state.observed, row);
        }
        const passedSince = since && newest_first
          && conversations.some((row) => row.updated_at && Date.parse(row.updated_at) < since);
        const following = passedSince ? next_partition : next;
        state.positions.add(state.position);
        if (!done && ((!passedSince && following == null) || (following != null && state.positions.has(following)))) {
          state.listingIncomplete = true;
          state.pending = [...state.observed];
        } else if (done || following == null) {
          state.passes += 1;
          const stable = !offset_listing || (!state.repeated && sameIdentities(state.scan, state.previous));
          if (stable || state.passes >= LIST_PASSES) {
            state.listingIncomplete = !stable;
            state.pending = stable
              ? [...state.scan.keys()].map((id) => [id, state.observed.get(id)])
              : [...state.observed];
            state.position = null;
          } else {
            state.previous = state.repeated ? null : state.scan;
            state.scan = new Map();
            state.repeated = false;
            state.positions.clear();
            state.position = null;
          }
        } else {
          state.position = following;
        }
        state.counts.listed = state.pending?.length ?? state.observed.size;
        if (state.pending) {
          state.scan.clear();
          state.previous = null;
          state.observed.clear();
          state.positions.clear();
        }
        await save(true);
      }

      while (state.next < state.pending.length || state.retry.length) {
        const primary = state.next < state.pending.length;
        const batch = primary ? state.pending.slice(state.next, state.next + BATCH_SIZE) : state.retry.slice(0, BATCH_SIZE);
        const answer = await captureState.conversations(this.host, job.provider, batch.map(([id]) => id));
        if (answer.daemon !== "running") throw new ImportPaused("The archive did not answer. Start the import again when it is available.");
        const held = captureState.ofArchiveAnswer(job.provider, answer);
        for (const [i, [id, updated]] of batch.entries()) {
          let outcome;
          if (held[i] === captureState.IN_ARCHIVE
            && !answer.conversations[i].files_missing && updated
            && answer.conversations[i].last_captured_at >= Date.parse(updated)) {
            outcome = "unchanged";
            if (i % CHECK_EVERY === 0) await before();
          } else {
            try {
              const captured = await this.capturer.capture(tab.id, job.provider, { id, reason: "import_job", before, scope: state.scope });
              const files = await captured.files;
              if (files?.stopped) throw files.stopped;
              outcome = ["refused", "waiting"].includes(captured.outcome) || files?.failed ? "failed"
                : captured.outcome === "unchanged" && !files?.stored ? "unchanged" : "captured";
            } catch (error) {
              if (error instanceof ClaimLost || error instanceof ProviderDeferred) throw error;
              if (signInRefused(error.status)) throw new ImportPaused(signIn);
              if (error.code === "provider_scope_changed") {
                throw new ImportPaused(wrongScope);
              }
              if (retryable(error) && primary) {
                // Defer this identity until after the others, respecting the
                // provider-wide cooldown before making another request.
                state.retry.push([id, updated]);
                state.next += 1;
                await save();
                await report("progress", "The provider asked to wait; this conversation will be retried after the others.");
                return;
              }
              outcome = "failed";
              this.log(`Import of ${job.provider} could not capture ${id}: ${error.message}`);
              if (retryable(error)) {
                state.counts.failed += 1;
                state.retry.shift();
                await save();
                await report("progress", "A retry failed; continuing after the provider allows requests.");
                return;
              }
            }
            await this.sleep(PAUSE_MS);
          }
          state.counts[outcome] += 1;
          if (primary) state.next += 1;
          else state.retry.shift();
          await save();
        }
      }

      const incomplete = state.listingIncomplete || state.counts.failed > 0;
      const limitations = [];
      if (state.listingIncomplete) limitations.push("The provider's listing did not settle across passes.");
      if (state.counts.failed) limitations.push(`${state.counts.failed} listed conversations or their files could not be stored.`);
      await report(incomplete ? "incomplete" : "finished", limitations.join(" ") || null);
      await this.checkpoints.clear(job.provider);
    } catch (error) {
      if (error instanceof ClaimLost) {
        this.log(`Import of ${job.provider} stopped: ${error.message}`);
        return;
      }
      if (error instanceof ImportPaused) {
        this.log(`Import of ${job.provider} paused: ${error.message}`);
        await report("paused", error.message);
        return;
      }
      if (!error.until) throw error;
      await report("progress", error.message);
    } finally {
      if (opened) await this.chrome.tabs.remove(tab.id).catch(() => undefined);
    }
  }
}

function record(seen, { id, updated_at: updated }) {
  if (!seen.has(id) || (updated && (!seen.get(id) || Date.parse(updated) > Date.parse(seen.get(id))))) {
    seen.set(id, updated || null);
  }
}

function sameIdentities(a, b) {
  return b?.size === a.size && [...a.keys()].every((id) => b.has(id));
}

function signInRefused(status) {
  return status === 401 || status === 403;
}

function retryable({ status }) {
  return status === 429 || (status >= 500 && status <= 599);
}
