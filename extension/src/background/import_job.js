// The daemon owns acceptance, claims, and outcomes. The browser keeps the
// provider traversal for the accepted job, keyed by job ID, alongside its
// outbox. A replacement browser can safely start the census again.
import "../capture_state.js";
import { ProviderDeferred } from "./provider.js";
import { askPage, workTab } from "./tabs.js";

const captureState = globalThis.polylogueCaptureState;
const PAUSE_MS = 2000;
const CHECK_EVERY = 10;
const LIST_PASSES = 3;
const BATCH_SIZE = 28;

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
  constructor({ chrome, host, capturer, instance, log = () => {}, sleep = (ms) => new Promise((r) => setTimeout(r, ms)) }) {
    this.chrome = chrome;
    this.host = host;
    this.capturer = capturer;
    this.instance = instance;
    this.log = log;
    this.sleep = sleep;
    this.running = null;
  }

  step() {
    if (!this.running) {
      this.running = (async () => {
        try {
          const deferred = await this.capturer.scheduler?.deferredProviders?.() || [];
          const { job } = await this.host.call("internal import claim", { by: await this.instance(), deferred });
          if (job) await this.run(job);
        } finally {
          this.running = null;
        }
      })();
    }
    return this.running;
  }

  async run(job) {
    const by = await this.instance();
    const checkpoint = await this.capturer.outbox.importCheckpoint(job.provider);
    const state = checkpoint?.id === job.id ? checkpoint : progress(job);
    const save = () => this.capturer.outbox.saveImportCheckpoint(job.provider, state);
    const report = async (kind, detail = null) => {
      try {
        const answer = await this.host.call("internal import report", {
          id: job.id, by, report: { kind, position: state.position, counts: { ...state.counts }, detail },
        });
        if (!answer.job) throw new Error("the import report has no accepted job");
      } catch (error) {
        throw new ClaimLost(error.message);
      }
    };
    const before = () => report("progress");
    const signIn = "Sign in to " + job.provider + " in this browser, then run `polylogue import " + job.provider + "` to resume.";
    const { tab, opened } = await workTab(this.chrome, job.provider);
    const scheduler = this.capturer.scheduler;
    try {
      // Offset pages have no stable boundary when an edit moves a row.
      // Compare two complete identity sets before claiming coverage. Use
      // the union of observed identities when the provider keeps changing.
      while (!state.pending) {
        const page = await scheduler.run(job.provider, () => askPage(this.chrome, tab.id, {
          type: "list", position: state.position,
        }), { background: true, owner: tab.id, before });
        if (retryable(page)) {
          await report("progress", "The provider asked to wait; continuing later.");
          return;
        }
        if (signInRefused(page.status)) throw new ImportPaused(signIn);
        if (page.status === 409 && page.error === "list_position_of_another_workspace") {
          throw new ImportPaused("Select the workspace this import began in and start the import again.");
        }
        if (page.status !== 200) {
          await report("failed", `The provider's conversation list could not be read (${page.error || page.status}).`);
          await this.capturer.outbox.saveImportCheckpoint(job.provider, null);
          return;
        }
        const { conversations, scope, offset_listing, done, next, next_partition, newest_first } = page.info;
        if (state.scope && scope !== state.scope) {
          throw new ImportPaused("Select the account or workspace this import began in and start the import again.");
        }
        state.scope ||= scope;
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
        await save();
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
              outcome = (captured.outcome === "waiting" && !files?.stored) || files?.failed ? "failed"
                : captured.outcome === "unchanged" && !files?.stored ? "unchanged" : "captured";
            } catch (error) {
              if (error instanceof ClaimLost || error instanceof ProviderDeferred) throw error;
              if (signInRefused(error.status)) throw new ImportPaused(signIn);
              if (error.code === "provider_scope_changed") {
                throw new ImportPaused("Select the account or workspace this import began in and start the import again.");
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
      await this.capturer.outbox.saveImportCheckpoint(job.provider, null);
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
