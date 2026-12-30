import { describe, expect, it } from "vitest";
import { IDBFactory } from "fake-indexeddb";
import { ImportJob } from "../src/background/import_job.js";
import { Capturer } from "../src/background/capture.js";
import { Host } from "../src/background/host.js";
import { Outbox } from "../src/background/outbox.js";
import { ProviderScheduler } from "../src/background/provider.js";
import { fakeChrome, json } from "./support/fake_chrome.js";

/** A provider with two list pages and the archive's view of their conversations. */
function setup({
  job, held, listing = null, conversation = null, acceptReport = () => true,
  database = new IDBFactory(), files = [], fetchFile = () => ({ status: 404 }), archived = new Map(),
  scheduler, binding = { kind: "unbound" }, generation = "new-claim", checkExpiresIn = 180_000,
}) {
  const reports = [];
  const checks = [];
  const inspections = [];
  const problems = [];
  const stored = [];
  const operations = {
    "internal import claim": () => ({ json: { job: { listed: 0, captured: 0, unchanged: 0, failed: 0, ...job }, claim: { generation, binding } } }),
    "internal import report": (body) => {
      const report = { by: body.by, ...body.report };
      reports.push(report);
      return report.by === job.claimed_by && report.generation === generation && acceptReport(report) ? { json: { job: { ...job, status: report.kind } } } : { status: 409, json: { error: "not_the_claimant" } };
    },
    "internal import check": (body) => {
      checks.push(body);
      return body.by === job.claimed_by && body.generation === generation && acceptReport({ kind: "check", by: body.by, generation })
        ? { json: { expires_in_ms: checkExpiresIn } } : { status: 409, json: { error: "not_the_claimant" } };
    },
    "spooled": ({ ids }) => ({ json: { spooled: ids.map((id) => held[id]?.spooled === true) } }),
    "internal conversations": (body) => {
      const { ids } = body;
      return { json: { daemon: "running", conversations: ids.map((id) => ({ id, ...(held[id] || { messages: null }) })) } };
    },
    inspect: ({ receipt }) => {
      inspections.push(receipt);
      return { json: {
        conversation: { provider: receipt.provider, id: receipt.conversation }, scope: binding.scope ?? (files.length ? "example" : null),
        files: files.map((file) => ({ ...file, slot: { field: file.id }, result: archived.get(file.id) && { refusal: archived.get(file.id).refusal } })),
      } };
    },
    file: ({ result, bytes }) => {
      archived.set(result.slot.field, { bytes, refusal: result.refusal });
      return { json: {} };
    },
    capture: (body) => {
      stored.push(json(body));
      return { json: { new: true } };
    },
  };
  const lists = [];
  const pages = {
    "chatgpt.com": async (request) => {
      if (request.type === "list") {
        lists.push(request.position);
        if (listing) return listing(request.position);
        if (!request.position || request.position === "0:0") {
          return { status: 200, info: { conversations: [
            { id: "old-same", updated_at: "2026-01-02T00:00:00Z" },
            { id: "changed", updated_at: "2026-01-05T00:00:00Z" },
            { id: "new", updated_at: "2026-01-06T00:00:00Z" },
          ], next: "0:3", done: false, newest_first: true } };
        }
        return { status: 200, info: { conversations: [{ id: "spooled", updated_at: "2026-01-07T00:00:00Z" }], next: null, done: true, newest_first: true } };
      }
      if (request.type === "conversation") {
        if (conversation) return conversation(request.id, request.scope);
        return { status: 200, info: { id: request.id, scope: files.length ? "example" : null, url: `https://chatgpt.com/c/${request.id}` }, body: new Blob([JSON.stringify({ conversation_id: request.id })]) };
      }
      if (request.type === "file") return { ...await fetchFile(request.file.id), info: { scope: "example" } };
      return { status: 400 };
    },
  };
  const chrome = fakeChrome({ operations, pages, tabs: [{ id: 7, url: "https://chatgpt.com/" }] });
  const host = new Host(chrome.runtime);
  const capturer = new Capturer({ chrome, host, instance: async () => job.claimed_by, outbox: new Outbox(database), seen: chrome.storage.session, scheduler });
  const importJob = new ImportJob({ chrome, host, capturer, indexedDB: database, instance: async () => job.claimed_by, log: (text) => problems.push(text), sleep: async () => {} });
  return { importJob, reports, checks, inspections, stored, lists, chrome, capturer, problems, database, archived };
}

const local = { kind: "local", by: "ext-1" };
const HELD = {
  "old-same": { messages: 3, last_captured_at: Date.parse("2026-01-03T00:00:00Z") },
  changed: { messages: 3, last_captured_at: Date.parse("2026-01-04T00:00:00Z") },
  spooled: { spooled: true },
};

describe("an import job held by Polylogue", () => {
  it("captures what the archive lacks or holds an older copy of, and reports totals without its traversal", async () => {
    const job = { id: "j1", provider: "chatgpt", claimed_by: "ext-1", listed: 0, captured: 0, unchanged: 0, failed: 0 };
    const { importJob, reports, stored, lists } = setup({ job, held: HELD });
    await importJob.step();
    expect(lists).toEqual([null, "0:3"]);
    // A spooled conversation is of no known version, so it is fetched; this
    // browser has not captured it before, so it is stored.
    expect(stored.map((c) => c.session.provider_session_id)).toEqual(["changed", "new", "spooled"]);
    expect(stored[0].provenance.reason).toBe("import_job");
    expect(reports.every((r) => !("position" in r))).toBe(true);
    expect(reports.at(-1).counts).toEqual({ listed: 4, captured: 3, unchanged: 1, failed: 0 });
  });

  it("fetches again a conversation the archive holds only as turns read from the page", async () => {
    const job = { id: "j1", provider: "chatgpt", claimed_by: "ext-1", listed: 0, captured: 0, unchanged: 0, failed: 0 };
    const held = { ...HELD, "old-same": { ...HELD["old-same"], rendered_turns: true } };
    const { importJob, stored } = setup({ job, held });
    await importJob.step();
    expect(stored.map((c) => c.session.provider_session_id)).toContain("old-same");
  });

  it("stops at the provider's wait and at conversations older than the job's date", async () => {
    const job = { id: "j1", provider: "chatgpt", claimed_by: "ext-1", since: "2026-01-04T00:00:00Z", listed: 0, captured: 0, unchanged: 0, failed: 0 };
    const { importJob, reports, stored, lists } = setup({ job, held: HELD });
    await importJob.step();
    // The first page reaches past the date, so the list ends there.
    expect(lists).toEqual([null]);
    expect(stored.map((c) => c.session.provider_session_id)).toEqual(["changed", "new"]);
    expect(reports.at(-1)).toMatchObject({ kind: "finished", counts: { captured: 2, unchanged: 0 } });
  });

  it("pauses when a validation pass sees a different account", async () => {
    const job = { id: "j1", provider: "chatgpt", claimed_by: "ext-1" };
    let pass = 0;
    const { importJob, reports, stored } = setup({ job, held: {}, listing: () => ({
      status: 200, info: {
        conversations: [{ id: "same-id" }], next: null, done: true, offset_listing: true,
        scope: ++pass === 1 ? "first-account" : "another-account",
      },
    }) });
    await importJob.step();
    expect(stored).toEqual([]);
    expect(reports.at(-1)).toMatchObject({
      kind: "paused", counts: { listed: 1, captured: 0, unchanged: 0, failed: 0 },
    });
    expect(reports.at(-1).detail).toContain("account or workspace");
  });

  it.each([401, 403])("a_sign_in_refusal_pauses_the_import_and_raises_a_notice (%i), and a resume continues from the saved position", async (status) => {
    const job = { id: "j1", provider: "chatgpt", claimed_by: "ext-1", listed: 0, captured: 0, unchanged: 0, failed: 0 };
    const refusing = setup({ job, held: HELD, listing: (position) => (position === "0:3"
      ? { status, error: "signed_out" }
      : { status: 200, info: { conversations: [{ id: "new", updated_at: "2026-01-06T00:00:00Z" }], next: "0:3", done: false, newest_first: true } }) });
    await refusing.importJob.step();
    expect(refusing.lists).toEqual([null, "0:3"]);
    const paused = refusing.reports.at(-1);
    expect(paused).toMatchObject({ kind: "paused", counts: { listed: 1, captured: 0, unchanged: 0, failed: 0 } });
    expect(paused.detail).toBe("Sign in to chatgpt in this browser, then run `polylogue import chatgpt` to resume.");
    expect(refusing.problems).toEqual([`Import of chatgpt paused: ${paused.detail}`]);

    // Starting the import again uses the checkpoint in this browser.
    const resumed = setup({ job, held: HELD, database: refusing.database, binding: local });
    await resumed.importJob.step();
    expect(resumed.lists).toEqual(["0:3"]);
    expect(resumed.stored.map((c) => c.session.provider_session_id)).toEqual(["new", "spooled"]);
    expect(resumed.reports.at(-1)).toMatchObject({ kind: "finished", counts: { listed: 2, captured: 2, unchanged: 0, failed: 0 } });
  });
});

it("a_provider_edit_after_spooling_is_captured", async () => {
  const job = { id: "j1", provider: "chatgpt", claimed_by: "ext-1", listed: 0, captured: 0, unchanged: 0, failed: 0 };
  let text = "first";
  const { importJob, capturer, stored, reports } = setup({ job, held: { a: { spooled: true }, b: { spooled: true } },
    listing: () => ({ status: 200, info: { conversations: [
      { id: "a", updated_at: "2026-01-02T00:00:00Z" },
      { id: "b", updated_at: "2026-01-02T00:00:00Z" },
    ], next: null, done: true, newest_first: true } }),
    conversation: (id) => ({ status: 200, info: { id, url: `https://chatgpt.com/c/${id}` },
      body: new Blob([JSON.stringify({ conversation_id: id, text: id === "a" ? text : "same" })]) }),
  });
  // Both conversations were captured into the spool before the provider changed `a`.
  await capturer.capture(7, "chatgpt", { id: "a" });
  await capturer.capture(7, "chatgpt", { id: "b" });
  stored.length = 0;
  text = "edited";
  await importJob.step();
  expect(stored.map((c) => [c.session.provider_session_id, c.raw_provider_payload.text])).toEqual([["a", "edited"]]);
  expect(reports.at(-1)).toMatchObject({ kind: "finished", counts: { listed: 2, captured: 1, unchanged: 1, failed: 0 } });
});

it("imports a native ChatGPT title change that advances the provider's update time", async () => {
  const job = { id: "j1", provider: "chatgpt", claimed_by: "ext-1", listed: 0, captured: 0, unchanged: 0, failed: 0 };
  const held = { c1: { messages: 1, last_captured_at: Date.parse("2026-01-02T00:00:00Z") } };
  let title = "First title";
  const { importJob, capturer, stored, reports } = setup({ job, held,
    listing: () => ({ status: 200, info: { conversations: [{ id: "c1", title, updated_at: "2026-01-03T00:00:00Z" }], next: null, done: true, newest_first: true } }),
    conversation: () => ({ status: 200, info: { id: "c1", url: "https://chatgpt.com/c/c1" },
      body: new Blob([JSON.stringify({ conversation_id: "c1", title, mapping: { m1: { content: { parts: ["same question"] } } } })]) }),
  });
  await capturer.capture(7, "chatgpt", { id: "c1" });
  title = "New title";
  await importJob.step();
  held.c1.last_captured_at = Date.parse("2026-01-04T00:00:00Z");
  await importJob.step();
  expect(stored.map((capture) => capture.raw_provider_payload.title)).toEqual(["First title", "New title"]);
  expect(stored[0].raw_provider_payload.mapping).toEqual(stored[1].raw_provider_payload.mapping);
  expect(reports.filter((report) => report.kind === "finished").map((report) => report.counts)).toEqual([
    { listed: 1, captured: 1, unchanged: 0, failed: 0 },
    { listed: 1, captured: 0, unchanged: 1, failed: 0 },
  ]);
});

it("resumes a current conversation whose attachment bytes are still downloading", async () => {
  const job = { id: "j1", provider: "chatgpt", claimed_by: "ext-1", listed: 0, captured: 0, unchanged: 0, failed: 0 };
  const { importJob, stored } = setup({ job, held: { ...HELD,
    "old-same": { ...HELD["old-same"], downloading: true },
  } });
  await importJob.step();
  expect(stored.map((c) => c.session.provider_session_id)).toEqual(["old-same", "changed", "new", "spooled"]);
});

it("continues the other ChatGPT partitions after a date cutoff in each partition", async () => {
  const job = { id: "j1", provider: "chatgpt", claimed_by: "ext-1", since: "2026-01-04", listed: 0, captured: 0, unchanged: 0, failed: 0 };
  const { importJob, lists, stored, reports } = setup({ job, held: {}, listing: (position) => {
    const partition = Number((position || "0:0").split(":")[0]);
    return { status: 200, info: { conversations: [
      { id: `new-${partition}`, updated_at: "2026-01-05" },
      { id: `old-${partition}`, updated_at: "2026-01-01" },
    ], next: `${partition}:2`, next_partition: partition < 3 ? `${partition + 1}:0` : null, done: false, newest_first: true } };
  } });
  await importJob.step();
  expect(lists).toEqual([null, "1:0", "2:0", "3:0"]);
  expect(stored.map((capture) => capture.session.provider_session_id)).toEqual(["new-0", "new-1", "new-2", "new-3"]);
  expect(reports.at(-1).kind).toBe("finished");
});

it("observes cancellation within an unchanged page", async () => {
  const job = { id: "j1", provider: "chatgpt", claimed_by: "ext-1", listed: 0, captured: 0, unchanged: 0, failed: 0 };
  const conversations = Array.from({ length: 30 }, (_, i) => ({ id: String(i), updated_at: "2026-01-02T00:00:00Z" }));
  // The job is cancelled once the page's first progress is accepted, so only
  // a later claim interaction within the same unchanged page can observe it.
  let verified = false;
  let cancelled = false;
  const refused = [];
  const { importJob, reports } = setup({ job, held: Object.fromEntries(conversations.map((c) => [c.id, HELD["old-same"]])),
    acceptReport: (report) => {
      if (cancelled) {
        refused.push(report);
        return false;
      }
      if (report.kind === "verified") verified = true;
      else if (verified && report.kind === "progress") cancelled = true;
      return true;
    },
    listing: () => ({ status: 200, info: { conversations, done: true, next: null } }),
  });
  await importJob.step();
  expect(cancelled).toBe(true);
  // One refused interaction, part-way through the page, and nothing after it.
  expect(refused).toHaveLength(1);
  expect(refused[0].counts.unchanged).toBeLessThan(conversations.length);
  expect(reports.some((report) => report.kind === "finished")).toBe(false);
});

it("a_resumed_import_counts_each_conversation_once", async () => {
  const job = { id: "j1", provider: "chatgpt", claimed_by: "ext-1", listed: 100, captured: 4, unchanged: 96, failed: 0 };
  const conversations = Array.from({ length: 25 }, (_, i) => ({ id: String(i), updated_at: "2026-01-02T00:00:00Z" }));
  const held = Object.fromEntries(conversations.map((c) => [c.id, HELD["old-same"]]));
  held["15"] = { messages: null };
  const listing = () => ({ status: 200, info: { conversations, done: true, next: null } });
  const first = setup({ job, held, listing, conversation: () => ({ status: 403, error: "chatgpt_http_403" }) });
  await first.importJob.step();
  const paused = first.reports.at(-1);
  expect(paused).toMatchObject({ kind: "paused", counts: { listed: 25, captured: 0, unchanged: 15, failed: 0 } });
  const second = setup({ job, held, listing, database: first.database, binding: local });
  await second.importJob.step();
  expect(second.lists).toEqual([null]);
  expect(second.stored.map((c) => c.session.provider_session_id)).toEqual(["15"]);
  expect(second.reports.at(-1)).toMatchObject({ kind: "finished", counts: { listed: 25, captured: 1, unchanged: 24, failed: 0 } });
});

it("does not run an unconfirmed authored job receipt", async () => {
  const receipt = { id: "job-pending", repeat: false, pending: true };
  const chrome = fakeChrome({ operations: { "internal import claim": () => ({ json: receipt }) } });
  const host = new Host(chrome.runtime);
  expect(await host.call("internal import claim", { by: "ext-1" })).toEqual(receipt);
  const importJob = new ImportJob({ chrome, host, capturer: {}, instance: async () => "ext-1" });
  await importJob.step();
  expect(chrome.tabs.list).toHaveLength(0);
});


const job = { id: "job", provider: "chatgpt", claimed_by: "ext-1" };
function listingPage(ids, next, offset_listing = false) {
  return { status: 200, info: {
    conversations: ids.map((id) => ({ id, updated_at: "2026-01-02T00:00:00Z" })),
    next, done: next === null, offset_listing,
  } };
}

it("recovers the conversation that moves before the offset and counts repeated IDs once", async () => {
  const pages = [
    listingPage(["a", "b"], "0:2", true), listingPage(["b", "c"], null, true),
    listingPage(["moved", "a"], "0:2", true), listingPage(["b", "c"], null, true),
    listingPage(["moved", "a"], "0:2", true), listingPage(["b", "c"], null, true),
  ];
  const first = setup({ job, held: {}, listing: (position) =>
    position ? { status: 401 } : pages.shift() });
  await first.importJob.step();
  expect(first.reports.at(-1).kind).toBe("paused");
  const resumed = setup({ job, held: {}, database: first.database, binding: local, listing: () => pages.shift() });
  await resumed.importJob.step();
  expect(first.lists).toEqual([null, "0:2"]);
  expect(resumed.lists).toEqual(["0:2", null, "0:2", null, "0:2"]);
  expect(resumed.stored.map((capture) => capture.session.provider_session_id).sort()).toEqual(["a", "b", "c", "moved"]);
  expect(resumed.reports.at(-1)).toMatchObject({
    kind: "finished", counts: { listed: 4, captured: 4, unchanged: 0, failed: 0 },
  });
});

it("reports incomplete coverage when the offset listing keeps changing", async () => {
  let pass = 0;
  const { importJob, reports, stored } = setup({
    job, held: {}, listing: () => listingPage(["common", String(++pass)], null, true),
  });
  await importJob.step();
  expect(stored.map((capture) => capture.session.provider_session_id).sort()).toEqual(["1", "2", "3", "common"]);
  expect(reports.at(-1)).toMatchObject({
    kind: "incomplete", counts: { listed: 4, captured: 4, unchanged: 0, failed: 0 },
  });
});

it("persists the deferred identity and retries it after other conversations", async () => {
  const first = setup({
    job, held: {}, listing: () => listingPage(["slow", "later"], null),
    conversation: () => ({ status: 429, retry_after: "30" }),
  });
  await first.importJob.step();
  expect(first.stored).toEqual([]);
  expect(first.reports.at(-1).kind).toBe("progress");
  const resumed = setup({ job, held: {}, database: first.database, binding: local });
  await resumed.importJob.step();
  expect(resumed.lists).toEqual([null]);
  expect(resumed.stored.map((capture) => capture.session.provider_session_id)).toEqual(["later", "slow"]);
  expect(resumed.reports.at(-1)).toMatchObject({
    kind: "finished", counts: { listed: 2, captured: 2, unchanged: 0, failed: 0 },
  });
});

it("keeps the remaining conversations for tomorrow when the page reports the daily budget spent", async () => {
  let spent = true;
  const conversation = (id) => {
    if (spent) throw Object.assign(new Error("the daily provider import budget is spent; continuing tomorrow"), { until: 86400000 });
    return { status: 200, info: { id, scope: null, url: `https://chatgpt.com/c/${id}` }, body: new Blob([JSON.stringify({ conversation_id: id })]) };
  };
  const first = setup({ job, held: {}, listing: () => listingPage(["a", "b"], null), conversation });
  await first.importJob.step();
  expect(first.stored).toEqual([]);
  expect(first.reports.at(-1).kind).toBe("progress");
  expect(first.reports.some((r) => r.counts?.failed)).toBe(false);
  spent = false;
  const resumed = setup({ job, held: {}, database: first.database, binding: local, listing: () => listingPage(["a", "b"], null), conversation });
  await resumed.importJob.step();
  expect(resumed.stored.map((capture) => capture.session.provider_session_id)).toEqual(["a", "b"]);
  expect(resumed.reports.at(-1)).toMatchObject({ kind: "finished", counts: { captured: 2, failed: 0 } });
});

it("the provider cooldown is visible to a new scheduler after restart", async () => {
  const { chrome } = setup({ job, held: {} });
  const storage = chrome.storage.local;
  const scheduler = new ProviderScheduler({ storage, now: () => 1000 });
  await scheduler.run("chatgpt", async () => ({ status: 429, retry_after: "30" }));
  expect(await new ProviderScheduler({ storage, now: () => 2000 }).deferredProviders()).toEqual(["chatgpt"]);
  expect(await new ProviderScheduler({ storage, now: () => 31001 }).deferredProviders()).toEqual([]);
});

const files = ["first", "second"].map((id) => ({ id, message: "message-1", file_id: id }));
const fileResponse = () => ({ status: 200, body: new Blob(["bytes"]) });

it("settles its own attachments, keeps the obtained bytes at sign-out and retries the missing file", async () => {
  let release;
  let began;
  const started = new Promise((resolve) => { began = resolve; });
  const blocked = new Promise((resolve) => { release = resolve; });
  const first = setup({ job, files, held: {}, listing: () => listingPage(["c1"], null), fetchFile(id) {
    if (id === "first") return fileResponse();
    began();
    return blocked;
  } });
  const running = first.importJob.step();
  await started;
  expect(first.reports.some((report) => report.kind === "finished")).toBe(false);
  release({ status: 403, error: "signed_out" });
  await running;
  expect(first.reports.at(-1).kind).toBe("paused");
  expect([...first.archived.keys()]).toEqual(["first"]);
  expect(first.archived.get("first").bytes.toString()).toBe("bytes");
  const requested = [];
  const resumed = setup({
    job, files, database: first.database, binding: local, archived: first.archived,
    held: { c1: { messages: 1, last_captured_at: Date.parse("2026-01-03"), files_missing: true } },
    fetchFile(id) { requested.push(id); return fileResponse(); },
  });
  await resumed.importJob.step();
  expect(requested).toEqual(["second"]);
  expect(resumed.stored).toEqual([]);
  expect(resumed.archived.get("second").bytes.toString()).toBe("bytes");
  expect(resumed.reports.at(-1)).toMatchObject({
    kind: "finished", counts: { listed: 1, captured: 1, unchanged: 0, failed: 0 },
  });
});

it("after cancellation no second file starts, and a new import can finish it", async () => {
  let release;
  let began;
  let cancelled = false;
  const started = new Promise((resolve) => { began = resolve; });
  const blocked = new Promise((resolve) => { release = resolve; });
  const requested = [];
  const first = setup({ job, files, held: {}, listing: () => listingPage(["c1"], null),
    acceptReport: () => !cancelled,
    fetchFile(id) { requested.push(id); began(); return blocked; },
  });
  const running = first.importJob.step();
  await started;
  cancelled = true;
  release(fileResponse());
  await running;
  expect(requested).toEqual(["first"]);
  expect(first.reports.some((report) => report.kind === "finished")).toBe(false);
  expect(first.archived.has("first")).toBe(true);
  const resumed = setup({
    job: { ...job, id: "replacement-job" }, files, listing: () => listingPage(["c1"], null),
    database: first.database, archived: first.archived,
    held: { c1: { messages: 1, last_captured_at: Date.parse("2026-01-03"), downloading: true, files_missing: true } },
    fetchFile(id) { requested.push(id); return fileResponse(); },
  });
  await resumed.importJob.step();
  expect(requested).toEqual(["first", "second"]);
  expect(resumed.reports.at(-1).kind).toBe("finished");
});

it("rechecks a refused attachment on the same receipt while the conversation is still spooled", async () => {
  const claimed = { ...job };
  const held = {};
  const requested = [];
  let expired = true;
  const run = setup({ job: claimed, files, held, listing: () => listingPage(["c1"], null), fetchFile(id) {
    requested.push(id);
    return id === "second" && expired ? { status: 404, error: "expired" } : fileResponse();
  } });
  const incomplete = { kind: "incomplete", counts: { listed: 1, captured: 0, unchanged: 0, failed: 1 } };
  await run.importJob.step();
  expect(run.archived.get("second").refusal).toBe("expired");
  expect(run.reports.at(-1)).toMatchObject(incomplete);
  const [receipt] = run.inspections;

  held.c1 = { spooled: true };
  claimed.id = "still-expired";
  await run.importJob.step();
  expect(run.reports.at(-1)).toMatchObject(incomplete);

  // An older indexed capture has all its files, but the newer one does not.
  held.c1 = { spooled: true, messages: 1, files_missing: false, last_captured_at: Date.parse("2026-01-01") };
  claimed.id = "older-index";
  await run.importJob.step();
  expect(run.reports.at(-1)).toMatchObject(incomplete);

  expired = false;
  claimed.id = "available";
  await run.importJob.step();
  expect(run.reports.at(-1)).toMatchObject({
    kind: "finished", counts: { listed: 1, captured: 1, unchanged: 0, failed: 0 },
  });
  expect(run.stored).toHaveLength(1);
  expect(run.inspections).toEqual([receipt, receipt, receipt, receipt]);
  expect(requested).toEqual(["first", "second", "second", "second", "second"]);
  expect(run.archived.get("second").bytes.toString()).toBe("bytes");
});

it("counts a spooled capture without attachments as unchanged on a new import", async () => {
  const claimed = { ...job };
  const held = {};
  const run = setup({ job: claimed, held, listing: () => listingPage(["c1"], null) });
  await run.importJob.step();
  held.c1 = { spooled: true };
  claimed.id = "again";
  await run.importJob.step();
  expect(run.stored).toHaveLength(1);
  expect(run.reports.at(-1)).toMatchObject({
    kind: "finished", counts: { listed: 1, captured: 0, unchanged: 1, failed: 0 },
  });
});

it("verifies the accepted scope before fetching on a replacement profile and counts again", async () => {
  const binding = { kind: "provider", scope: "workspace-a" };
  const calls = [];
  const run = setup({
    job: { ...job, claimed_by: "replacement", listed: 14, captured: 8 }, held: {}, binding,
    listing: () => ({ status: 200, info: { scope: "workspace-a", conversations: [{ id: "a" }], done: true } }),
    acceptReport: (report) => { calls.push(report.kind); return true; },
    conversation: (id, scope) => {
      calls.push([id, scope]);
      return { status: 200, info: { id, scope }, body: new Blob([JSON.stringify({ conversation_id: id })]) };
    },
  });
  await run.importJob.step();
  expect(calls.indexOf("verified")).toBeGreaterThanOrEqual(0);
  expect(calls.indexOf("verified")).toBeLessThan(calls.findIndex(Array.isArray));
  expect(calls).toContainEqual(["a", "workspace-a"]);
  expect(run.reports.at(-1)).toMatchObject({
    kind: "finished", generation: "new-claim", scope: "workspace-a",
    counts: { listed: 1, captured: 1, unchanged: 0, failed: 0 },
  });
});

it.each(["workspace-b", null])("refuses a replacement listing with scope %s after checkpoint loss", async (scope) => {
  const fetches = [];
  const run = setup({
    job: { ...job, claimed_by: "replacement", listed: 4, captured: 2 }, held: {},
    binding: { kind: "provider", scope: "workspace-a" },
    listing: () => ({ status: 200, info: { scope, conversations: [{ id: "b" }], done: true } }),
    conversation: (id) => fetches.push(id),
  });
  await run.importJob.step();
  expect(fetches).toEqual([]);
  expect(run.reports.at(-1)).toMatchObject({ kind: "paused", counts: { listed: 4, captured: 2 } });
  expect(run.reports.some((report) => ["verified", "finished"].includes(report.kind))).toBe(false);
});

it("checks scope on restart even when all pending work could be skipped", async () => {
  const first = setup({ job, held: {},
    listing: () => ({ status: 200, info: { ...listingPage(["old-same"], null).info, scope: "a" } }),
    conversation: () => ({ status: 403 }),
  });
  await first.importJob.step();
  expect(first.reports.at(-1).kind).toBe("paused");
  const next = setup({ job, held: HELD, database: first.database, binding: { kind: "provider", scope: "a" },
    listing: () => ({ status: 200, info: { scope: "b", conversations: [], done: true } }),
  });
  await next.importJob.step();
  expect(next.lists).toEqual([null]);
  expect(next.reports.at(-1).kind).toBe("paused");
});

it("cannot transfer an unscoped traversal with its checkpoint to another profile", async () => {
  const first = setup({ job, held: {}, listing: () => listingPage(["a"], null), conversation: () => ({ status: 403 }) });
  await first.importJob.step();
  expect(first.reports.at(-1).kind).toBe("paused");
  const replacement = setup({ job: { ...job, claimed_by: "replacement" }, held: {}, database: first.database, binding: local });
  await replacement.importJob.step();
  expect(replacement.lists).toEqual([]);
  expect(replacement.reports.at(-1).kind).toBe("incomplete");
});

it("cannot finish an unscoped job without its local traversal", async () => {
  const run = setup({ job, held: {}, binding: local });
  await run.importJob.step();
  expect(run.lists).toEqual([]);
  expect(run.reports.at(-1).kind).toBe("incomplete");
});

it("does not fetch a conversation if the first binding was not acknowledged", async () => {
  const fetches = [];
  const run = setup({ job, held: {}, acceptReport: (report) => report.kind !== "verified",
    conversation: (id) => fetches.push(id),
  });
  await run.importJob.step();
  expect(fetches).toEqual([]);
  expect(run.reports.at(-1).kind).toBe("verified");
});

it("checks the claim before each request of one conversation and reports only changed progress", async () => {
  const run = setup({ job, files, held: {}, listing: () => listingPage(["c1"], null), fetchFile: fileResponse });
  await run.importJob.step();
  // The listing count changes once; the remaining requests only check.
  expect(run.checks.length).toBeGreaterThanOrEqual(2);
  expect(run.checks.every((check) => check.generation === "new-claim" && check.id === "job")).toBe(true);
  expect(run.reports.map((report) => report.kind)).toEqual(["verified", "progress", "finished"]);
});

it("renews the claim when little of it remains even without new progress", async () => {
  const run = setup({ job, files, held: {}, listing: () => listingPage(["c1"], null), fetchFile: fileResponse, checkExpiresIn: 30_000 });
  await run.importJob.step();
  const renewals = run.reports.filter((report) => report.kind === "progress");
  expect(run.checks.length).toBeGreaterThanOrEqual(2);
  expect(renewals).toHaveLength(run.checks.length + 1);
  expect(run.reports.at(-1).kind).toBe("finished");
});

it("reports a thrown list error on the import job", async () => {
  const job = { id: "listing", provider: "chatgpt", claimed_by: "ext-1" };
  const { importJob, reports } = setup({ job, held: {}, listing: () => { throw new Error("unreadable list"); } });
  await importJob.step();
  expect(reports.at(-1)).toMatchObject({ kind: "failed", detail: expect.stringContaining("unreadable list") });
});
