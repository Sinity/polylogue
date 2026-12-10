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
  scheduler,
}) {
  const reports = [];
  const problems = [];
  const stored = [];
  const operations = {
    "internal import claim": () => ({ json: { job } }),
    "internal import report": (body) => {
      const report = { by: body.by, ...body.report };
      reports.push(report);
      return report.by === job.claimed_by && acceptReport(report) ? { json: { job: { ...job, status: report.kind } } } : { status: 409, json: { error: "not_the_claimant" } };
    },
    "spooled": ({ ids }) => ({ json: { spooled: ids.map((id) => held[id]?.spooled === true) } }),
    "internal conversations": (body) => {
      const { ids } = body;
      return { json: { daemon: "running", conversations: ids.map((id) => ({ id, ...(held[id] || { messages: null }) })) } };
    },
    "internal capture-files": ({ capture }) => ({ json: {
      conversation: { provider: "chatgpt", id: JSON.parse(capture).session.provider_session_id }, files,
    } }),
    "internal stored-files": () => ({ json: { files: [...archived.values()] } }),
    "capture": (body) => {
      const capture = json(body);
      stored.push(capture);
      for (const item of capture.session.attachments) {
        if (!item.content_base64) continue;
        const id = item.provider_attachment_id;
        archived.set(id, { id, blob: "ab".repeat(32), size: Buffer.from(item.content_base64, "base64").length });
      }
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
        if (conversation) return conversation(request.id);
        return { status: 200, info: { id: request.id, url: `https://chatgpt.com/c/${request.id}` }, body: new Blob([JSON.stringify({ conversation_id: request.id })]) };
      }
      if (request.type === "file") return fetchFile(request.file.id);
      return { status: 400 };
    },
  };
  const chrome = fakeChrome({ operations, pages, tabs: [{ id: 7, url: "https://chatgpt.com/" }] });
  const host = new Host(chrome.runtime);
  const capturer = new Capturer({ chrome, host, outbox: new Outbox(database), seen: chrome.storage.session, scheduler });
  const importJob = new ImportJob({ chrome, host, capturer, indexedDB: database, instance: async () => job.claimed_by, log: (text) => problems.push(text), sleep: async () => {} });
  return { importJob, reports, stored, lists, chrome, capturer, problems, database, archived };
}

const HELD = {
  "old-same": { messages: 3, last_captured_at: Date.parse("2026-01-03T00:00:00Z") },
  changed: { messages: 3, last_captured_at: Date.parse("2026-01-04T00:00:00Z") },
  spooled: { spooled: true },
};

describe("an import job held by Polylogue", () => {
  it("captures what the archive lacks or holds an older copy of, and reports its position and totals", async () => {
    const job = { id: "j1", provider: "chatgpt", claimed_by: "ext-1", position: null, listed: 0, captured: 0, unchanged: 0, failed: 0 };
    const { importJob, reports, stored, lists } = setup({ job, held: HELD });
    await importJob.step();
    expect(lists).toEqual([null, "0:3"]);
    // A spooled conversation is of no known version, so it is fetched; this
    // browser has not captured it before, so it is stored.
    expect(stored.map((c) => c.session.provider_session_id)).toEqual(["changed", "new", "spooled"]);
    expect(stored[0].provenance.reason).toBe("import_job");
    expect(reports.some((r) => r.kind === "progress" && r.position === "0:3")).toBe(true);
    expect(reports.at(-1).counts).toEqual({ listed: 4, captured: 3, unchanged: 1, failed: 0 });
  });

  it("stops at the provider's wait and at conversations older than the job's date", async () => {
    const job = { id: "j1", provider: "chatgpt", claimed_by: "ext-1", position: null, since: "2026-01-04T00:00:00Z", listed: 0, captured: 0, unchanged: 0, failed: 0 };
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
    const job = { id: "j1", provider: "chatgpt", claimed_by: "ext-1", position: null, listed: 0, captured: 0, unchanged: 0, failed: 0 };
    const refusing = setup({ job, held: HELD, listing: (position) => (position === "0:3"
      ? { status, error: "signed_out" }
      : { status: 200, info: { conversations: [{ id: "new", updated_at: "2026-01-06T00:00:00Z" }], next: "0:3", done: false, newest_first: true } }) });
    await refusing.importJob.step();
    expect(refusing.lists).toEqual([null, "0:3"]);
    const paused = refusing.reports.at(-1);
    expect(paused).toMatchObject({ kind: "paused", position: "0:3", counts: { listed: 1, captured: 0, unchanged: 0, failed: 0 } });
    expect(paused.detail).toBe("Sign in to chatgpt in this browser, then run `polylogue import chatgpt` to resume.");
    expect(refusing.problems).toEqual([`Import of chatgpt paused: ${paused.detail}`]);

    // Starting the import again hands the job back with its saved position.
    const resumed = setup({ job, held: HELD, database: refusing.database });
    await resumed.importJob.step();
    expect(resumed.lists).toEqual(["0:3"]);
    expect(resumed.stored.map((c) => c.session.provider_session_id)).toEqual(["new", "spooled"]);
    expect(resumed.reports.at(-1)).toMatchObject({ kind: "finished", counts: { listed: 2, captured: 2, unchanged: 0, failed: 0 } });
  });
});

it("a_provider_edit_after_spooling_is_captured", async () => {
  const job = { id: "j1", provider: "chatgpt", claimed_by: "ext-1", position: null, listed: 0, captured: 0, unchanged: 0, failed: 0 };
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
  const job = { id: "j1", provider: "chatgpt", claimed_by: "ext-1", position: null, listed: 0, captured: 0, unchanged: 0, failed: 0 };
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
  const job = { id: "j1", provider: "chatgpt", claimed_by: "ext-1", position: null, listed: 0, captured: 0, unchanged: 0, failed: 0 };
  const { importJob, stored } = setup({ job, held: { ...HELD,
    "old-same": { ...HELD["old-same"], downloading: true },
  } });
  await importJob.step();
  expect(stored.map((c) => c.session.provider_session_id)).toEqual(["old-same", "changed", "new", "spooled"]);
});

it("continues the other ChatGPT partitions after a date cutoff in each partition", async () => {
  const job = { id: "j1", provider: "chatgpt", claimed_by: "ext-1", position: null, since: "2026-01-04", listed: 0, captured: 0, unchanged: 0, failed: 0 };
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
  const job = { id: "j1", provider: "chatgpt", claimed_by: "ext-1", position: null, listed: 0, captured: 0, unchanged: 0, failed: 0 };
  const conversations = Array.from({ length: 30 }, (_, i) => ({ id: String(i), updated_at: "2026-01-02T00:00:00Z" }));
  let reportsSeen = 0;
  const { importJob, reports } = setup({ job, held: Object.fromEntries(conversations.map((c) => [c.id, HELD["old-same"]])),
    acceptReport: () => ++reportsSeen < 2,
    listing: () => ({ status: 200, info: { conversations, done: true, next: null } }),
  });
  await importJob.step();
  expect(reports).toHaveLength(2);
  expect(reports.some((report) => report.kind === "finished")).toBe(false);
});

it("a_resumed_import_counts_each_conversation_once", async () => {
  const job = { id: "j1", provider: "chatgpt", claimed_by: "ext-1", position: "0:100", listed: 100, captured: 4, unchanged: 96, failed: 0 };
  const conversations = Array.from({ length: 25 }, (_, i) => ({ id: String(i), updated_at: "2026-01-02T00:00:00Z" }));
  const held = Object.fromEntries(conversations.map((c) => [c.id, HELD["old-same"]]));
  held["15"] = { messages: null };
  const listing = () => ({ status: 200, info: { conversations, done: true, next: null } });
  const first = setup({ job, held, listing, conversation: () => ({ status: 403, error: "chatgpt_http_403" }) });
  await first.importJob.step();
  const paused = first.reports.at(-1);
  expect(paused).toMatchObject({ kind: "paused", counts: { listed: 25, captured: 0, unchanged: 15, failed: 0 } });
  const second = setup({ job, held, listing, database: first.database });
  await second.importJob.step();
  expect(second.lists).toEqual([]);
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
  const resumed = setup({ job, held: {}, database: first.database, listing: () => pages.shift() });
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
  const resumed = setup({ job, held: {}, database: first.database });
  await resumed.importJob.step();
  expect(resumed.lists).toEqual([]);
  expect(resumed.stored.map((capture) => capture.session.provider_session_id)).toEqual(["later", "slow"]);
  expect(resumed.reports.at(-1)).toMatchObject({
    kind: "finished", counts: { listed: 2, captured: 2, unchanged: 0, failed: 0 },
  });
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
  expect(first.stored.at(-1).session.attachments.map((item) => [item.provider_attachment_id, Boolean(item.content_base64)]))
    .toEqual([["first", true], ["second", false]]);
  const requested = [];
  const resumed = setup({
    job, files, database: first.database, archived: first.archived,
    held: { c1: { messages: 1, last_captured_at: Date.parse("2026-01-03"), files_missing: true } },
    fetchFile(id) { requested.push(id); return fileResponse(); },
  });
  await resumed.importJob.step();
  expect(requested).toEqual(["second"]);
  expect(resumed.stored.at(-1).session.attachments).toEqual([
    expect.objectContaining({ provider_attachment_id: "first", blob: "ab".repeat(32) }),
    expect.objectContaining({ provider_attachment_id: "second", content_base64: "Ynl0ZXM=" }),
  ]);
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

it("a conversation with a terminally unavailable file leaves a visible incomplete outcome", async () => {
  const run = setup({ job, files, held: {}, listing: () => listingPage(["c1"], null), fetchFile(id) {
    return id === "first" ? fileResponse() : { status: 404, error: "expired" };
  } });
  await run.importJob.step();
  expect(run.stored.at(-1).session.attachments[1].not_fetched).toBe("expired");
  expect(run.reports.at(-1)).toMatchObject({
    kind: "incomplete", counts: { listed: 1, captured: 0, unchanged: 0, failed: 1 },
  });
});
