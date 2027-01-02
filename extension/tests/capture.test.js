import { describe, expect, it, vi } from "vitest";
import { IDBFactory } from "fake-indexeddb";
import { replySettled } from "../src/background/capture.js";
import { start } from "../src/background/main.js";
import { fakeChrome, json, pageScripts, until } from "./support/fake_chrome.js";
import "../src/wording.js";

const CONVERSATION = {
  conversation_id: "c1", current_node: "n1", title: "Synthetic", mapping: {
    n1: { id: "n1", message: { id: "m1", author: { role: "user" }, create_time: 1_800_000_001, content: { parts: ["hello"] } } },
  },
};
const HELLO_PROOF = [["m1", "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"]];

/** A host that stores captures by their bytes and file results by capture
 * and slot, as the real one does. */
function storingHost(files = []) {
  const stored = [];
  const results = new Map();
  const place = (receipt, slot) => `${receipt.observation_id} ${slot.field}`;
  const operations = {
    inspect: ({ receipt }) => ({ json: { conversation: { provider: receipt.provider, id: receipt.conversation },
      files: files.map((file, i) => {
        const slot = { field: `/files/${i}` };
        return { ...file, slot, result: results.get(place(receipt, slot)) };
      }) } }),
    file: ({ result }) => {
      results.set(place(result.receipt, result.slot), { refusal: result.refusal });
      return { json: {} };
    },
    "capture": (body) => {
      const text = new TextDecoder().decode(body);
      const known = stored.includes(text);
      if (!known) stored.push(text);
      return { json: { new: !known, capture_version: JSON.parse(text).provenance?.extension_version } };
    },
    "internal conversations": () => ({ json: { daemon: "running", conversations: [{ id: "c1", state: "archived", messages: 1,
      downloading: false, files_missing: false,
    }] } }),
    "set": () => ({ json: { value: { type: "boolean", value: false } } }),
    "rows": () => ({ json: { reply: { rows: [] } } }),
    "internal chat claim": () => ({ json: { action: null } }),
    "internal import claim": () => ({ json: { job: null } }),
  };
  return { stored, operations };
}

function chatgptPage({ fileBytes = null } = {}) {
  const asked = [];
  const answer = async (request) => {
    asked.push(request);
    if (request.type === "page") return { status: 200, info: { id: "c1", temporary: false } };
    if (request.type === "conversation") {
      return {
        status: 200,
        info: { id: "c1", temporary: false, url: "https://chatgpt.com/c/c1" },
        body: new Blob([JSON.stringify(CONVERSATION)]),
      };
    }
    if (request.type === "file") {
      return fileBytes ? { status: 200, info: { media_type: "image/png" }, body: new Blob([fileBytes]) } : { status: 404, error: "gone" };
    }
    return { status: 400, error: "unknown_request" };
  };
  return { asked, answer };
}

const confirmation = {
  id: "send", claim: { by: "profile", generation: "run" },
  binding: { scope: "workspace", document: "document", tab: 1 }, textDigest: HELLO_PROOF[0][1], clickedAt: 1_800_000_000_000,
};

function actionChrome(host, page = chatgptPage().answer) {
  host.operations["internal chat report"] = ({ id, update }) => ({
    json: { action: { id, status: "submitted", receipt: update } },
  });
  const chrome = fakeChrome({ tabs: [{ id: 1, url: "https://chatgpt.com/c/c1" }], operations: host.operations, pages: { 1: async (request) => {
    const reply = await page(request);
    return { ...reply, info: { ...reply.info, scope: "workspace" } };
  } } });
  return chrome;
}

describe("a capture", () => {
  it("capture_provenance_names_the_build", async () => {
    const host = storingHost();
    const chrome = fakeChrome({
      operations: host.operations,
      pages: { 1: chatgptPage().answer },
      tabs: [{ id: 1, url: "https://chatgpt.com/c/c1" }],
    });
    const manifest = chrome.runtime.getManifest();
    chrome.runtime.getManifest = () => ({ ...manifest, version_name: "extension-build" });
    const extension = start(chrome, { indexedDB: new IDBFactory() });
    expect((await extension.captureTab(1, "changed")).outcome).toBe("stored");
    expect(JSON.parse(host.stored[0]).provenance).toMatchObject({
      extension_version: manifest.version, extension_revision: "extension-build",
    });
  });

  it("host_reporting_a_different_build_reloads_the_extension", async () => {
    const host = storingHost();
    let hostRevision = "extension-build";
    host.operations.status = () => ({ json: { revision: hostRevision } });
    const chrome = fakeChrome({
      operations: host.operations,
      tabs: [{ id: 1, url: "https://chatgpt.com/c/c1" }],
    });
    const manifest = chrome.runtime.getManifest();
    chrome.runtime.getManifest = () => ({ ...manifest, version_name: "extension-build" });
    chrome.runtime.reload = vi.fn();
    const indexedDB = new IDBFactory();
    const before = start(chrome, { indexedDB });
    await before.tick();
    expect(chrome.runtime.reload).not.toHaveBeenCalled();

    hostRevision = "host-build";
    await Promise.all([before.tick(), before.tick()]);
    expect(chrome.runtime.reload).toHaveBeenCalledTimes(1);
    expect(chrome.scripts).toEqual([]);

    // The worker can start again without an install event or new files.
    const after = start(chrome, { indexedDB });
    await until(() => chrome.scripts.length === 1, "the open chat page refreshed");
    expect(chrome.scripts[0]).toEqual({
      target: { tabId: 1 }, files: pageScripts("https://chatgpt.com/"),
    });
    await after.tick();
    expect(chrome.runtime.reload).toHaveBeenCalledTimes(1);
  });

  it("a_failed_reload_does_not_stop_background_work", async () => {
    const host = storingHost();
    host.operations.status = () => ({ json: { revision: "host-build" } });
    const chrome = fakeChrome({ operations: host.operations });
    const manifest = chrome.runtime.getManifest();
    chrome.runtime.getManifest = () => ({ ...manifest, version_name: "extension-build" });
    chrome.runtime.reload = vi.fn(() => { throw new Error("reload refused"); });
    const extension = start(chrome, { indexedDB: new IDBFactory() });
    await extension.tick();

    chrome.calls.length = 0;
    await extension.tick();
    expect(chrome.runtime.reload).toHaveBeenCalledTimes(1);
    const poll = chrome.calls.find((call) => call.operation === "internal import claim");
    expect(poll.arguments).toMatchObject({
      revision: "extension-build", installed_version: manifest.version, capture_version: null,
      problems: [{ at: expect.any(String), text: "Extension could not reload" }],
    });
    expect(JSON.stringify(poll.arguments)).not.toContain("reload refused");
  });

  it.each([0, 700001])("streams %i bytes to a separate result without changing the observation", async (size) => {
    const bytes = Uint8Array.from({ length: size }, (_, i) => i % 251);
    const host = storingHost([{ name: "result", message: "m1", id: "f", size }]);
    const page = chatgptPage({ fileBytes: bytes });
    const chrome = fakeChrome({ operations: host.operations, pages: { 1: page.answer }, tabs: [{ id: 1, url: "https://chatgpt.com/c/c1" }] });
    const extension = start(chrome, { indexedDB: new IDBFactory() });
    const capture = await extension.captureTab(1, "changed");
    await extension.capturer.downloads();
    expect(host.stored).toHaveLength(1);
    const frame = JSON.parse(host.stored[0]);
    expect(frame.polylogue_capture_kind).toBe("browser_observation");
    expect(frame.raw_provider_payload).toEqual(CONVERSATION);
    expect(frame.session.attachments).toBeUndefined();
    expect(frame.capture_id).toBe(capture.receipt.observation_id);
    expect(chrome.calls.find((call) => call.type === "inspect").receipt).toEqual(capture.receipt);
    const [file] = chrome.calls.filter((call) => call.type === "file");
    expect(file.result.receipt).toEqual(capture.receipt);
    expect(file.bytes.equals(Buffer.from(bytes))).toBe(true);
    expect(file.length).toBe(size);
    expect(await extension.outbox.pending("chatgpt", "c1")).toEqual([]);
    expect((await extension.captureTab(1, "sweep")).outcome).toBe("unchanged");
    expect(host.stored).toHaveLength(1);
  });

  it("delivers identical fresh readings independently, retaining a refusal per exact slot", async () => {
    const host = storingHost([{ message: "m1", id: "same" }, { message: "m1", id: "same" }]);
    const page = chatgptPage();
    const chrome = fakeChrome({ operations: host.operations, pages: { 1: page.answer }, tabs: [{ id: 1, url: "https://chatgpt.com/c/c1" }] });
    const extension = start(chrome, { indexedDB: new IDBFactory() });
    const first = await extension.captureTab(1, "changed");
    const next = await extension.captureTab(1, "asked", true);
    await extension.capturer.downloads();
    expect(first.receipt.observation_id).not.toBe(next.receipt.observation_id);
    expect(host.stored).toHaveLength(2);
    const results = chrome.calls.filter((call) => call.type === "file").map((call) => call.result);
    for (const { receipt } of [first, next]) {
      expect(results.filter((r) => r.receipt.observation_id === receipt.observation_id)
        .map((r) => [r.slot.field, r.refusal])).toEqual([["/files/0", "gone"], ["/files/1", "gone"]]);
    }
  });

  it("refuses confirmation when the exact item is rejected, preserving its original", async () => {
    const host = storingHost();
    host.operations.capture = () => ({ status: 400, json: { error: "bad_request", reason: { name: "capture_not_json" } } });
    const chrome = actionChrome(host);
    await chrome.storage.local.set({ instance: "profile" });
    const extension = start(chrome, { indexedDB: new IDBFactory() });
    const result = await extension.capturer.capture(1, "chatgpt", { force: true, confirm: { ...confirmation, turn: "m1" } });
    expect(result).toMatchObject({ outcome: "refused", confirmedTurn: null });
    const [held] = await extension.outbox.refused();
    expect(JSON.parse(await extension.outbox.refusedText(held.key)).raw_provider_payload).toEqual(CONVERSATION);
  });

  it("is not stored, and does not count as seen, when the page answer holds no conversation", async () => {
    const host = storingHost();
    let withBody = false;
    const answer = async (request) => {
      if (request.type === "page") return { status: 200, info: { id: "c1", temporary: false } };
      if (request.type === "conversation") {
        return withBody
          ? { status: 200, info: { id: "c1", temporary: false, url: "https://chatgpt.com/c/c1" }, body: new Blob([JSON.stringify(CONVERSATION)]) }
          : { status: 200, info: { id: "c1", temporary: false, url: "https://chatgpt.com/c/c1" } };
      }
      return { status: 400, error: "unknown_request" };
    };
    const chrome = fakeChrome({ operations: host.operations, pages: { 1: answer }, tabs: [{ id: 1, url: "https://chatgpt.com/c/c1" }] });
    const extension = start(chrome, { indexedDB: new IDBFactory() });

    expect(await extension.captureTab(1, "changed")).toBeNull();
    expect(host.stored).toHaveLength(0);
    const state = await extension.pageState(await chrome.tabs.get(1));
    expect(state.last).toMatchObject({ outcome: "failed", text: "no_conversation_content" });

    withBody = true;
    expect((await extension.captureTab(1, "changed")).outcome).toBe("stored");
    expect(JSON.parse(host.stored[0]).raw_provider_payload).toEqual(CONVERSATION);
  });

  it("is not stored again over several cycles when the provider only reorders its JSON or adds null keys", async () => {
    const host = storingHost();
    let read = 0;
    const versions = [
      { conversation_id: "c1", safe_urls: ["https://a.example", "https://b.example"], mapping: {} },
      { safe_urls: ["https://b.example", "https://a.example"], mapping: {}, conversation_id: "c1" },
      { mapping: {}, conversation_id: "c1", flags: null, safe_urls: ["https://a.example", "https://b.example"] },
    ];
    const page = async (request) => (request.type === "conversation"
      ? { status: 200, info: { id: "c1", url: "https://chatgpt.com/c/c1" }, body: new Blob([JSON.stringify(versions[read++ % 3])]) }
      : { status: 200, info: { id: "c1" } });
    const chrome = fakeChrome({ operations: host.operations, pages: { 1: page }, tabs: [{ id: 1, url: "https://chatgpt.com/c/c1" }] });
    const extension = start(chrome, { indexedDB: new IDBFactory() });
    const outcomes = [];
    for (let cycle = 0; cycle < 3; cycle += 1) outcomes.push((await extension.captureTab(1, "changed")).outcome);
    expect(outcomes).toEqual(["stored", "unchanged", "unchanged"]);
    expect(host.stored).toHaveLength(1);
    // A restarted extension keeps what it last captured.
    const restarted = start(chrome, { indexedDB: new IDBFactory() });
    expect((await restarted.captureTab(1, "changed")).outcome).toBe("unchanged");
  });

  it("keeps raw bytes in the outbox when file discovery and delivery are offline", async () => {
    const host = storingHost();
    host.operations["inspect"] = () => ({ status: 503, json: { error: "offline" } });
    host.operations["capture"] = () => ({ status: 503, json: { error: "offline" } });
    const page = chatgptPage();
    const indexedDB = new IDBFactory();
    const chrome = fakeChrome({ operations: host.operations, pages: { 1: page.answer }, tabs: [{ id: 1, url: "https://chatgpt.com/c/c1" }] });
    const extension = start(chrome, { indexedDB });
    expect((await extension.captureTab(1, "changed")).outcome).toBe("waiting");
    const waiting = await extension.outbox.oldest();
    expect(JSON.parse(new TextDecoder().decode(waiting.bytes)).raw_provider_payload).toEqual(CONVERSATION);
    expect(await new (extension.outbox.constructor)(indexedDB).count()).toBe(1);
  });

  it("reports the producer of a queued capture after upgrading, then the new version after a fresh receipt", async () => {
    const host = storingHost();
    const store = host.operations.capture;
    host.operations.capture = () => ({ status: 503, json: { error: "offline" } });
    const chrome = actionChrome(host);
    const indexedDB = new IDBFactory();
    const manifest = chrome.runtime.getManifest();
    const before = start(chrome, { indexedDB });
    expect((await before.captureTab(1, "changed")).outcome).toBe("waiting");
    chrome.runtime.getManifest = () => ({ ...manifest, version: "10.0.0" });
    host.operations.capture = store;
    const after = start(chrome, { indexedDB });
    const poll = () => chrome.calls.findLast((call) => call.operation === "internal import claim").arguments;
    await after.tick();
    expect(poll()).toMatchObject({ installed_version: "10.0.0", capture_version: manifest.version });
    expect((await after.captureTab(1, "changed", true)).outcome).toBe("stored");
    await after.tick();
    expect(poll()).toMatchObject({ installed_version: "10.0.0", capture_version: "10.0.0" });
  });

  it("keeps a return to an archived version while a changed version waits in the outbox", async () => {
    const host = storingHost();
    const store = host.operations["capture"];
    let offline = false;
    host.operations["capture"] = (body) => (offline ? { status: 503, json: { error: "offline" } } : store(body));
    let parts = ["A"];
    const original = chatgptPage();
    const answer = async (request) => {
      const reply = await original.answer(request);
      if (request.type === "conversation") reply.body = new Blob([JSON.stringify({ ...CONVERSATION, parts })]);
      return reply;
    };
    const chrome = fakeChrome({ operations: host.operations, pages: { 1: answer }, tabs: [{ id: 1, url: "https://chatgpt.com/c/c1" }] });
    const extension = start(chrome, { indexedDB: new IDBFactory() });
    expect((await extension.captureTab(1, "changed")).outcome).toBe("stored");
    offline = true;
    parts = ["B"];
    expect((await extension.captureTab(1, "changed")).outcome).toBe("waiting");
    // The same waiting version is not queued a second time.
    expect((await extension.captureTab(1, "changed")).outcome).toBe("waiting");
    expect(await extension.outbox.count()).toBe(1);
    parts = ["A"];
    expect((await extension.captureTab(1, "changed")).outcome).toBe("waiting");
    offline = false;
    expect((await extension.captureTab(1, "changed")).outcome).toBe("unchanged");
    expect(host.stored.map((text) => JSON.parse(text).raw_provider_payload.parts)).toEqual([["A"], ["B"], ["A"]]);
  });

  it("finishes file discovery for a capture delivered after its page closed", async () => {
    const host = storingHost();
    const store = host.operations["capture"];
    let offline = true;
    let inspected = 0;
    host.operations["capture"] = (body) => (offline ? { status: 503, json: { error: "offline" } } : store(body));
    host.operations["inspect"] = ({ receipt }) => {
      inspected++;
      return { json: { conversation: { provider: receipt.provider, id: receipt.conversation }, scope: null, files: [] } };
    };
    const page = chatgptPage();
    const chrome = fakeChrome({ operations: host.operations, pages: { 1: page.answer }, tabs: [{ id: 1, url: "https://chatgpt.com/c/c1" }] });
    const extension = start(chrome, { indexedDB: new IDBFactory() });
    expect((await extension.captureTab(1, "changed")).outcome).toBe("waiting");
    await chrome.tabs.remove(1);
    offline = false;
    await extension.tick();
    expect(host.stored).toHaveLength(1);
    expect(inspected).toBe(1);
    expect(await extension.outbox.pending()).toEqual([]);
  });

  it("captures reordered text parts as changed content", async () => {
    const host = storingHost();
    let parts = ["first", "second"];
    const original = chatgptPage();
    const answer = async (request) => {
      const reply = await original.answer(request);
      if (request.type === "conversation") {
        reply.body = new Blob([JSON.stringify({ ...CONVERSATION, parts })]);
      }
      return reply;
    };
    const chrome = fakeChrome({ operations: host.operations, pages: { 1: answer }, tabs: [{ id: 1, url: "https://chatgpt.com/c/c1" }] });
    const extension = start(chrome, { indexedDB: new IDBFactory() });
    expect((await extension.captureTab(1, "changed")).outcome).toBe("stored");
    parts = ["second", "first"];
    expect((await extension.captureTab(1, "changed")).outcome).toBe("stored");
    expect(host.stored).toHaveLength(2);
  });

  it("waits in the outbox while the host refuses it, and survives a restart of the extension", async () => {
    const indexedDB = new IDBFactory();
    const host = storingHost();
    let refusing = true;
    const store = host.operations["capture"];
    host.operations["capture"] = (body) => (refusing ? { status: 500, json: { error: "write_failed" } } : store(body));
    const page = chatgptPage();
    const chrome = fakeChrome({ operations: host.operations, pages: { 1: page.answer }, tabs: [{ id: 1, url: "https://chatgpt.com/c/c1" }] });
    const before = start(chrome, { indexedDB });
    expect((await before.captureTab(1, "changed")).outcome).toBe("waiting");
    expect(await before.outbox.count()).toBe(1);
    const shown = await before.popup(1);
    expect(shown.waiting).toBe(1);
    // The refusal reaches the operator through the popup's problems.
    expect(shown.problems.some((problem) => problem.text.startsWith("Could not store a chatgpt capture"))).toBe(true);
    const waiting = await before.outbox.oldest();
    const held = new TextDecoder().decode(waiting.bytes);

    // A new version of the extension starts over the same browser storage.
    refusing = false;
    const restarted = fakeChrome({ operations: host.operations, pages: { 1: page.answer }, tabs: [{ id: 1, url: "https://chatgpt.com/c/c1" }] });
    const after = start(restarted, { indexedDB });
    restarted.runtime.onInstalled.fire({ reason: "update" });
    await until(async () => host.stored.length >= 1, "the waiting capture stored");
    await until(async () => (await after.outbox.count()) === 0, "an empty outbox");
    // The capture the old version held, byte for byte.
    expect(host.stored[0]).toBe(held);
  });

  it("sets aside a capture the host refuses for good and delivers the ones behind it", async () => {
    const host = storingHost();
    const store = host.operations["capture"];
    host.operations["capture"] = (body) => (new TextDecoder().decode(body) === "unstorable"
      ? { status: 400, json: { error: "bad_request", message: "the capture is not JSON", reason: { name: "capture_not_json", fields: {} } } }
      : store(body));
    const chrome = fakeChrome({ operations: host.operations, pages: {}, tabs: [] });
    const extension = start(chrome, { indexedDB: new IDBFactory() });
    await extension.outbox.add({ provider: "chatgpt", conversation: "c1", id: "first", body: new Blob(["unstorable"]) });
    await extension.outbox.add({ provider: "chatgpt", conversation: "c2", id: "second", body: new Blob(['{"capture_id":"second","session":{"provider":"chatgpt","provider_session_id":"c2"}}']) });
    const delivered = await extension.capturer.deliver();
    expect(delivered.get("first")).toEqual({ refused: true });
    expect(delivered.get("second").receipt.observation_id).toBe("second");
    expect(host.stored).toHaveLength(1);
    expect(await extension.outbox.count()).toBe(0);
    const [refused] = await extension.outbox.refused();
    expect(refused.conversation).toBe("c1");
    expect(refused.error).toMatch(/^capture_not_json: /);
    expect(await extension.outbox.refusedText(refused.key)).toBe("unstorable");
    expect((await extension.popup(null)).refused).toHaveLength(1);
  });

  it("is sent again when the host stored it but its answer was lost; the host keeps one copy", async () => {
    const indexedDB = new IDBFactory();
    const host = storingHost();
    const store = host.operations["capture"];
    let lose = true;
    host.operations["capture"] = (body) => {
      const answer = store(body);
      if (lose) { lose = false; return "drop"; }
      return answer;
    };
    const page = chatgptPage();
    const chrome = fakeChrome({ operations: host.operations, pages: { 1: page.answer }, tabs: [{ id: 1, url: "https://chatgpt.com/c/c1" }] });
    const extension = start(chrome, { indexedDB });
    await extension.captureTab(1, "changed");
    expect(await extension.outbox.count()).toBe(1);
    await extension.tick();
    expect(await extension.outbox.count()).toBe(0);
    const sends = chrome.calls.filter((c) => c.type === "capture");
    expect(sends).toHaveLength(2);
    expect(sends[1].capture).toEqual(sends[0].capture);
    expect(host.stored).toHaveLength(1);
  });

  it("says plainly when Polylogue is not installed for the browser", async () => {
    const chrome = fakeChrome({ installed: false, tabs: [{ id: 1, url: "https://chatgpt.com/c/c1" }], pages: { 1: chatgptPage().answer } });
    const extension = start(chrome, { indexedDB: new IDBFactory() });
    const state = await extension.popup(1);
    expect(state.status.host).toBe("missing");
    expect(state.page.host).toBe("missing");
    expect(globalThis.polylogueWording.conversation(state.page)).toMatchObject({
      tone: "bad", label: "Polylogue is not installed for this browser",
    });
    expect((await extension.captureTab(1, "changed")).outcome).toBe("waiting");
    expect(await extension.outbox.count()).toBe(1);
    const { problems } = await chrome.storage.local.get({ problems: [] });
    expect(problems[0].text).toContain("host_missing");
  });

  it("says that Polylogue did not answer when the installed host fails", async () => {
    const host = storingHost();
    host.operations["internal conversations"] = () => ({ status: 500, json: { error: "internal" } });
    const chrome = fakeChrome({ operations: host.operations, tabs: [{ id: 1, url: "https://chatgpt.com/c/c1" }], pages: { 1: chatgptPage().answer } });
    const extension = start(chrome, { indexedDB: new IDBFactory() });
    const state = await extension.pageState(await chrome.tabs.get(1));
    expect(state.host).toBe("failed");
    expect(globalThis.polylogueWording.conversation(state)).toMatchObject({
      state: "host_did_not_answer", tone: "bad", label: "Polylogue did not answer",
    });
  });

  it("keeps a parser rejection on the exact stored receipt across restarts", async () => {
    const host = storingHost();
    const inspect = host.operations.inspect;
    host.operations.inspect = () => ({ status: 400, json: { error: "bad_request", message: "wrong provider identity",
      reason: { name: "capture_unreadable" } } });
    const tab = { id: 1, url: "https://chatgpt.com/c/c1" };
    const chrome = fakeChrome({ operations: host.operations, pages: { 1: chatgptPage().answer }, tabs: [tab] });
    const indexedDB = new IDBFactory();
    const first = start(chrome, { indexedDB });
    expect((await first.captureTab(1, "changed")).outcome).toBe("stored");
    await first.capturer.downloads();
    const again = start(chrome, { indexedDB });
    const state = await again.pageState(tab);
    expect(globalThis.polylogueWording.conversation(state)).toMatchObject({
      state: "in_archive", tone: "warn", detail: "Latest stored capture rejected by the parser: wrong provider identity",
    });
    expect(globalThis.polylogueWording.conversation({ ...state, state: "spooled" })).toMatchObject({
      state: "stored_rejected", tone: "bad", detail: "wrong provider identity",
    });
    host.operations.inspect = inspect;
    await again.captureTab(1, "changed", true);
    await again.capturer.downloads();
    expect((await again.pageState(tab)).rejected).toBeNull();
  });

  it("is still shown as in the archive after a later capture of it fails", async () => {
    const host = storingHost();
    const page = chatgptPage();
    let fail = false;
    const answer = (request) => (fail && request.type === "conversation" ? { status: 404, error: "conversation_gone" } : page.answer(request));
    const chrome = fakeChrome({ operations: host.operations, pages: { 1: answer }, tabs: [{ id: 1, url: "https://chatgpt.com/c/c1" }] });
    const extension = start(chrome, { indexedDB: new IDBFactory() });
    expect((await extension.captureTab(1, "changed")).outcome).toBe("stored");
    fail = true;
    expect(await extension.captureTab(1, "changed")).toBeNull();
    const state = await extension.pageState(await chrome.tabs.get(1));
    expect(state.last.outcome).toBe("failed");
    expect(globalThis.polylogueWording.conversation(state)).toEqual({
      state: "in_archive", tone: "warn", label: "In the archive: 1 message",
      detail: "The last capture failed just now: conversation_gone",
    });
  });

  it("a gemini page is captured from the turns it shows", async () => {
    const host = storingHost();
    const session = { provider: "gemini", provider_session_id: "g1", title: "T", turns: [{ role: "user", text: "q", ordinal: 0 }] };
    const chrome = fakeChrome({
      operations: host.operations,
      tabs: [{ id: 2, url: "https://gemini.google.com/app/g1" }],
      pages: { 2: async () => ({ status: 200, info: { id: "g1", url: "https://gemini.google.com/app/g1", temporary: false, session } }) },
    });
    const extension = start(chrome, { indexedDB: new IDBFactory() });
    expect((await extension.captureTab(2, "changed")).outcome).toBe("stored");
    const capture = json(new TextEncoder().encode(host.stored[0]));
    expect(capture.raw_provider_payload).toBeUndefined();
    expect(capture.session.turns).toEqual(session.turns);
  });
});

it("keeps unchanged conversation fingerprints across a browser restart", async () => {
  const host = storingHost([]);
  const page = chatgptPage();
  const chrome = fakeChrome({ operations: host.operations, pages: { 1: page.answer }, tabs: [{ id: 1, url: "https://chatgpt.com/c/c1" }] });
  const before = start(chrome, { indexedDB: new IDBFactory() });
  expect((await before.captureTab(1, "changed")).outcome).toBe("stored");
  await chrome.storage.session.clear();
  const after = start(chrome, { indexedDB: new IDBFactory() });
  expect((await after.captureTab(1, "sweep")).outcome).toBe("unchanged");
  expect(host.stored).toHaveLength(1);
});

it("an_unchanged_conversation_is_not_fetched_on_a_sweep, while an explicit capture still fetches", async () => {
  const host = storingHost([]);
  const page = chatgptPage();
  let shown = "https://chatgpt.com/c/c1\n5\nhello";
  const answer = (request) => (request.type === "page"
    ? { status: 200, info: { id: "c1", temporary: false }, shown, proof: shown.endsWith("\nhello") ? HELLO_PROOF : [["new", "unknown"]] }
    : page.answer(request));
  const chrome = fakeChrome({ operations: host.operations, pages: { 1: answer }, tabs: [{ id: 1, url: "https://chatgpt.com/c/c1" }] });
  const fetches = () => page.asked.filter((request) => request.type === "conversation").length;
  expect((await start(chrome, { indexedDB: new IDBFactory() }).captureTab(1, "changed")).outcome).toBe("stored");
  expect(fetches()).toBe(1);
  // The service worker restarts between sweeps.
  const extension = start(chrome, { indexedDB: new IDBFactory() });
  expect((await extension.captureTab(1, "sweep")).outcome).toBe("unchanged");
  expect(fetches()).toBe(1);
  expect((await extension.captureTab(1, "asked", true)).outcome).toBe("stored");
  expect(fetches()).toBe(2);
  // The page shows another turn: the sweep fetches.
  shown = "https://chatgpt.com/c/c1\n11\nhello again";
  expect((await extension.captureTab(1, "sweep")).outcome).toBe("unchanged");
  expect(fetches()).toBe(3);
  expect((await extension.captureTab(1, "sweep")).outcome).toBe("unchanged");
  expect(fetches()).toBe(4);
  // Only the explicit capture was stored again.
  expect(host.stored).toHaveLength(2);
});

it("retries attachment discovery when the provider and page still show the same conversation", async () => {
  const host = storingHost([]);
  let listings = 0;
  host.operations["inspect"] = () => {
    if (++listings === 1) return { status: 503, json: { error: "temporarily_unavailable" } };
    return { json: { conversation: { provider: "chatgpt", id: "c1" }, files: [] } };
  };
  const page = chatgptPage();
  const answer = (request) => request.type === "page"
    ? { status: 200, info: { id: "c1" }, shown: "one turn", proof: HELLO_PROOF } : page.answer(request);
  const chrome = fakeChrome({ operations: host.operations, pages: { 1: answer }, tabs: [{ id: 1, url: "https://chatgpt.com/c/c1" }] });
  const extension = start(chrome, { indexedDB: new IDBFactory() });
  await extension.captureTab(1, "changed");
  await extension.capturer.downloads();
  expect(await extension.outbox.pending("chatgpt", "c1")).toHaveLength(1);
  await extension.captureTab(1, "sweep");
  await extension.captureTab(1, "sweep");
  expect(listings).toBe(2);
  expect(host.stored).toHaveLength(1);
});

it("downloads same-name files independently across turns and retries a timeout once", async () => {
  const files = [
    { id: "result", message: "one", name: "result", url: "/a/result" },
    { id: "result", message: "one", name: "result", url: "/b/result" },
    { id: "result", message: "two", name: "result", url: "/a/result" },
  ];
  const host = storingHost(files);
  const page = chatgptPage();
  let downloads = 0;
  const answer = (request) => {
    if (request.type !== "file") return page.answer(request);
    if (++downloads === 1) return { status: 408 };
    return { status: 200, body: new Blob([request.file.message, request.file.url]) };
  };
  const chrome = fakeChrome({ operations: host.operations, pages: { 1: answer }, tabs: [{ id: 1, url: "https://chatgpt.com/c/c1" }] });
  const extension = start(chrome, { indexedDB: new IDBFactory() });
  await extension.captureTab(1, "changed");
  await extension.capturer.downloads();
  expect(host.stored).toHaveLength(1);
  const results = chrome.calls.filter((call) => call.type === "file");
  expect(results.map((call) => call.bytes.toString())).toEqual(files.map((file) => file.message + file.url));
  expect(downloads).toBe(4);
});

it.each(["missing", "unknown"])("captures cached content when the daemon reports it as %s", async (state) => {
  const host = storingHost([]);
  const page = chatgptPage();
  const chrome = fakeChrome({ operations: host.operations, pages: { 1: page.answer }, tabs: [{ id: 1, url: "https://chatgpt.com/c/c1" }] });
  const before = start(chrome, { indexedDB: new IDBFactory() });
  expect((await before.captureTab(1, "changed")).outcome).toBe("stored");
  host.stored.length = 0;
  host.operations["internal conversations"] = () => state === "unknown"
    ? { status: 503, json: { error: "not_running", reason: { name: "daemon_not_running", fields: { socket: "/home/op/run/daemon.sock" } } } }
    : { json: { provider: "chatgpt", conversations: [{ id: "c1", messages: null, downloading: null }] } };
  await chrome.storage.session.clear();
  const after = start(chrome, { indexedDB: new IDBFactory() });
  expect((await after.captureTab(1, "sweep")).outcome).toBe("stored");
  expect(host.stored).toHaveLength(1);
});

it("confirms a submitted turn only from a stored provider snapshot", async () => {
  const host = storingHost();
  const page = chatgptPage();
  const chrome = actionChrome(host, page.answer);
  await chrome.storage.local.set({ instance: "profile" });
  const extension = start(chrome, { indexedDB: new IDBFactory() });
  const capture = async (turn, text) => extension.capturer.capture(1, "chatgpt", { force: true,
    confirm: { ...confirmation, turn, textDigest: await globalThis.polylogueBytes.turnDigest(text) } });
  expect(await capture("m1", "hello")).toMatchObject({ outcome: "stored", confirmedTurn: "m1", reported: true });
  expect(await capture("other", "hello")).toMatchObject({ confirmedTurn: null });
  expect(await capture("m1", "different")).toMatchObject({ confirmedTurn: null });
});

it.each(["old timestamp", "missing timestamp", "changed workspace"])("leaves the witnessed turn unknown with %s", async (condition) => {
  const host = storingHost();
  const snapshot = structuredClone(CONVERSATION);
  const message = snapshot.mapping.n1.message;
  if (condition === "old timestamp") message.create_time = 1_799_999_999;
  if (condition === "missing timestamp") delete message.create_time;
  const scope = condition === "changed workspace" ? "other" : "workspace";
  const chrome = fakeChrome({ operations: host.operations, pages: { 1: () => ({ status: 200,
    info: { id: "c1", scope }, body: new Blob([JSON.stringify(snapshot)]) }) } });
  await chrome.storage.local.set({ instance: "profile" });
  const { capturer } = start(chrome, { indexedDB: new IDBFactory() });
  const capture = capturer.capture(1, "chatgpt", { id: "c1", force: true, scope: "workspace",
    confirm: { ...confirmation, newConversation: true, turn: "m1" } });
  if (scope === "other") await expect(capture).rejects.toMatchObject({ code: "provider_scope_changed" });
  else expect(await capture).toMatchObject({ outcome: "pending", confirmedTurn: null });
  expect(host.stored).toEqual([]);
  expect(chrome.calls.filter((call) => call.operation === "internal chat report")).toEqual([]);
});

describe("the background worker's own messages", () => {
  function worker(extra = {}) {
    const host = storingHost();
    Object.assign(host.operations, extra);
    const page = chatgptPage();
    const chrome = fakeChrome({ operations: host.operations, pages: { 1: page.answer }, tabs: [{ id: 1, url: "https://chatgpt.com/c/c1" }] });
    return { host, chrome, extension: start(chrome, { indexedDB: new IDBFactory() }) };
  }

  it("captures a loaded chat tab even when its page scripts are missing", async () => {
    const host = storingHost();
    const page = chatgptPage();
    const tab = { id: 1, url: "https://chatgpt.com/c/c1" };
    const pages = {};
    const chrome = fakeChrome({ operations: host.operations, pages, tabs: [tab] });
    const executeScript = chrome.scripting.executeScript;
    chrome.scripting.executeScript = async (request) => {
      await executeScript(request);
      pages[request.target.tabId] = page.answer;
    };
    start(chrome, { indexedDB: new IDBFactory() });

    chrome.tabs.onUpdated.fire(tab.id, { status: "complete" }, tab);
    await until(() => host.stored.length === 1, "the tab's first capture");
    expect(chrome.scripts).toEqual([{
      target: { tabId: tab.id }, files: pageScripts("https://chatgpt.com/"),
    }]);
    expect(JSON.parse(host.stored[0]).provenance.reason).toBe("opened");
  });

  it("does not capture a tab that closed while its capture waited out the spacing", async () => {
    const { host, chrome, extension } = worker();
    await extension.changed(1, "changed");
    expect(host.stored).toHaveLength(1);
    vi.useFakeTimers({ toFake: ["setTimeout"] });
    try {
      const second = extension.changed(1, "changed");
      for (let i = 0; i < 1000 && vi.getTimerCount() === 0; i += 1) await Promise.resolve();
      chrome.tabs.list.length = 0;
      await vi.advanceTimersByTimeAsync(10_000);
      await expect(second).resolves.toBeUndefined();
    } finally {
      vi.useRealTimers();
    }
    expect(host.stored).toHaveLength(1);
  });

  it("stops automatic captures when they are switched off, and hides and shows the panel per site", async () => {
    const { chrome, host, extension } = worker();
    const tab = { id: 1, url: "https://chatgpt.com/c/c1" };
    expect(await chrome.runtime.sendMessage({ type: "polylogue.settings", automatic: false })).toMatchObject({ automatic: false, panel: true });
    await extension.changed(1, "changed");
    expect(host.stored).toHaveLength(0);
    await chrome.runtime.sendMessage({ type: "polylogue.hide-panel" }, { tab, frameId: 0 });
    expect(await extension.pageState(tab)).toMatchObject({ panel: false, hidden_site: "chatgpt.com" });
    await chrome.runtime.sendMessage({ type: "polylogue.settings", show_site: "chatgpt.com" });
    expect((await extension.pageState(tab)).panel).toBe(true);
  });

  it("keeps all jobs in host order and the actions awaiting approval", async () => {
    const jobs = [
      { id: "e4", state: "finished" }, { id: "e3", state: "cancelled" }, { id: "e2", state: "finished" },
      { id: "r1", state: "running" }, { id: "e1", state: "finished" },
    ];
    const rows = {
      import_jobs: jobs,
      "deliveries where chat_state:(awaiting_approval|blocked)": [{ id: "a1", chat: { state: "awaiting_approval" } }, { id: "a3", chat: { state: "blocked" } }],
    };
    const { extension } = worker({ "rows": ({ selection }) => ({ json: { reply: { rows: rows[selection] } } }) });
    const shown = await extension.popup(null);
    expect(shown.lists.import_job.rows).toEqual(jobs);
    expect(shown.lists.approvals.rows).toEqual([{ id: "a1", state: "awaiting_approval" }, { id: "a3", state: "blocked" }]);
    expect(shown.version).toBe("9.9.9");
  });

  it("keeps partial rows and follows just the selected list with its opaque cursor", async () => {
    const selection = "deliveries where chat_state:(awaiting_approval|blocked)";
    const calls = [];
    const { extension } = worker({ rows: (args, { cursor }) => {
      calls.push([args.selection, cursor]);
      if (args.selection !== selection) return { answer: { outcome: "empty", value: { reply: { rows: [] } } } };
      if (cursor) return { json: { reply: { rows: [{ id: "b", chat: { state: "blocked" } }] } } };
      return { answer: { outcome: "degraded", missing: ["One source is offline"], value: { reply: {
        rows: [{ id: "a", chat: { state: "awaiting_approval" } }], incomplete: ["One source is offline", "Index opening"], next: "opaque/+",
      } } } };
    } });
    const { lists } = await extension.popup(null);
    expect(lists.approvals).toMatchObject({ rows: [{ id: "a", state: "awaiting_approval" }],
      partial: true, reasons: ["One source is offline", "Index opening"], next: "opaque/+" });
    expect(lists.import_job).toMatchObject({ rows: [], error: null, partial: false });
    expect(calls).toHaveLength(3);
    const more = extension.popupHandlers["polylogue.list"];
    expect(await more({ id: "approvals", cursor: lists.approvals.next })).toMatchObject({
      rows: [{ id: "b", state: "blocked" }], next: null, partial: false,
    });
    expect(await more({ id: "internal chat answer" })).toMatchObject({ error: "Unknown list." });
    expect(calls.slice(3)).toEqual([[selection, "opaque/+"]]);
    expect((await extension.popup(null, ["approvals"])).lists.approvals).toBeUndefined();
    expect(calls.slice(4).map(([name]) => name)).toEqual(["import_jobs", "deliveries where chat_state:(queued|claimed|drafted|outcome_unknown)"]);
  });

  it("says that imports and approvals could not be listed instead of showing none", async () => {
    const { extension } = worker({
      "rows": ({ selection }) => (selection === "import_jobs" ? { status: 503, json: { error: "busy", message: "the index is being built" } }
        : { json: { reply: { rows: [] } } }),
    });
    expect(await extension.popup(null)).toMatchObject({
      lists: { import_job: { rows: [], error: "the index is being built" }, approvals: { rows: [], error: null } },
    });
  });

  it("distinguishes an unreadable job or approval list from an empty one", async () => {
    const { extension } = worker({ rows: () => ({ json: { reply: {} } }) });
    const failed = { rows: [], error: "Polylogue returned no list." };
    expect((await extension.popup(null)).lists).toEqual({ import_job: failed, approvals: failed, actions: failed });
  });

  it("keeps the reason when the daemon refuses both jobs and approvals", async () => {
    const { extension } = worker({ rows: () => ({ status: 503, json: { error: "busy", message: "Index opening" } }) });
    expect(await extension.popup(null)).toMatchObject({ lists: { import_job: { error: "Index opening" }, approvals: { error: "Index opening" } } });
  });

  it("keeps a status refusal with each unavailable list, and recovers on refresh", async () => {
    const { host, extension } = worker();
    const setting = host.operations.set;
    host.operations.set = () => ({ status: 503, json: { error: "busy", message: "Index opening" } });
    expect(await extension.popup(null)).toMatchObject({
      status: { host: "failed", host_reason: "Index opening" },
      lists: { import_job: { error: "Index opening" }, approvals: { error: "Index opening" }, actions: { error: "Index opening" } },
    });
    host.operations.set = setting;
    expect(await extension.popup(null)).toMatchObject({
      status: { host: "ok" }, lists: { import_job: { error: null }, approvals: { error: null }, actions: { error: null } },
    });
  });

  it("keeps the active and recent conversation in agreement when lookup fails", async () => {
    const { host, extension } = worker();
    await extension.captureTab(1, "asked");
    host.operations["internal conversations"] = () => ({ status: 503, json: { error: "busy", message: "Index opening" } });
    const { page, recent } = await extension.popup(1);
    const inactive = await extension.popup(null);
    const wording = globalThis.polylogueWording.conversation;
    expect(wording(page)).toMatchObject({ state: "host_did_not_answer", detail: expect.stringContaining("Index opening") });
    expect(wording(recent[0])).toEqual(wording(page));
    expect(wording(inactive.recent[0])).toEqual(wording(page));
  });

  it.each([["chatgpt", "different"], ["grok", "c1"]])("refuses a session for the wrong conversation (%s, %s)", async (provider, id) => {
    const { extension } = worker({
      "internal conversations": () => ({ json: { provider, conversations: [{ id, session: `${provider}:${id}`, messages: 1 }] } }),
    });
    const { page } = await extension.popup(1);
    expect(page.session).toBeUndefined();
    expect(page.host_reason).toMatch(/different conversation/);
  });

  it("shows on each tab's badge what is wrong with its conversation, and nothing while all is well", async () => {
    let messages = 2;
    const { chrome, extension } = worker({
      "internal conversations": () => ({ json: { conversations: [{ id: "c1", messages, session: "chatgpt:c1" }] } }),
    });
    await extension.pageState({ id: 1, url: "https://chatgpt.com/c/c1" });
    expect(chrome.badges[1]).toMatchObject({ text: "", title: "Polylogue: In the archive: 2 messages" });
    messages = 0;
    await extension.pageState({ id: 1, url: "https://chatgpt.com/c/c1" });
    expect(chrome.badges[1]).toMatchObject({ text: "…", title: "Polylogue: In the archive, but without any message" });
  });

  it("takes the popup's requests only from the popup, and a page's only for its own tab", async () => {
    const { chrome, host } = worker();
    const tab = { id: 1, url: "https://chatgpt.com/c/c1" };
    for (const type of ["polylogue.answer", "polylogue.settings", "polylogue.popup", "polylogue.list", "polylogue.reader", "polylogue.export-refused"]) {
      expect(await chrome.runtime.sendMessage({ type, id: "a1", value: "allow" }, { tab, frameId: 0 })).toEqual({ error: "not_allowed" });
    }
    for (const sender of [{ tab, frameId: 3 }, { tab: { id: 2, url: "https://example.test/" }, frameId: 0 }, { tab, frameId: 0, id: "another" }, {}]) {
      expect(await chrome.runtime.sendMessage({ type: "polylogue.capture", tabId: 1 }, sender)).toEqual({ error: "not_allowed" });
    }
    expect(chrome.calls).toEqual([]);
    expect(host.stored).toHaveLength(0);
  });
});

it("recovers a synced file ACK after restart without fetching an expired URL again", async () => {
  const host = storingHost([{ id: "f", message: "m1" }]);
  const { file } = host.operations;
  host.operations.file = (message) => { file(message); return "drop"; };
  const page = chatgptPage({ fileBytes: "body" });
  const chrome = fakeChrome({ operations: host.operations, pages: { 1: page.answer }, tabs: [{ id: 1, url: "https://chatgpt.com/c/c1" }] });
  const indexedDB = new IDBFactory();
  const first = start(chrome, { indexedDB });
  await first.captureTab(1, "changed");
  await first.capturer.downloads();
  expect(await first.outbox.pending("chatgpt", "c1")).toHaveLength(1);
  const second = start(chrome, { indexedDB });
  await second.captureTab(1, "sweep");
  await second.capturer.downloads();
  expect(host.stored).toHaveLength(1);
  expect(page.asked.filter((request) => request.type === "file")).toHaveLength(1);
  expect(await second.outbox.pending("chatgpt", "c1")).toHaveLength(0);
});

it.each(["this", "an earlier"])("asks only for the files the host holds no result for after a restart of %s extension", async (version) => {
  const files = ["body", "refused", "refusal not stored", "never asked"].map((id) => ({ id, message: "m1" }));
  const host = storingHost(files);
  const { file } = host.operations;
  let running = true;
  host.operations.file = (message) => (running && message.result.slot.field === "/files/2" ? "drop" : file(message));
  const page = chatgptPage();
  const answer = (request) => (request.type !== "file" ? page.answer(request)
    : (page.asked.push(request), request.file.id === "body" || !running ? { status: 200, body: new Blob(["body"]) } : { status: 404, error: "gone" }));
  const chrome = fakeChrome({ operations: host.operations, pages: { 1: answer }, tabs: [{ id: 1, url: "https://chatgpt.com/c/c1" }] });
  const indexedDB = new IDBFactory();
  const asked = () => page.asked.splice(0).filter((request) => request.type === "file").map((request) => request.file.id);
  const first = start(chrome, { indexedDB });
  const { receipt } = await first.captureTab(1, "changed");
  await first.capturer.downloads();
  expect(asked()).toEqual(["body", "refused", "refusal not stored"]);
  if (version === "an earlier") {
    // It kept each file's progress, and the refusal it had not delivered.
    await first.outbox.update(receipt.observation_id, (item) => Object.assign(item, { failed: true,
      files: files.map((entry, i) => ({ file: entry, id: `random-${i}`, done: i < 2, ...(i === 2 && { refusal: "gone" }) })) }));
  }
  running = false;
  const second = start(chrome, { indexedDB });
  await second.tick();
  await second.capturer.downloads();
  expect(asked()).toEqual(["refusal not stored", "never asked"]);
  const sent = chrome.calls.filter((call) => call.type === "file").map((call) => call.result.slot.field);
  expect(sent).toEqual(["/files/0", "/files/1", "/files/2", "/files/2", "/files/3"]);
  expect(await second.outbox.pending()).toEqual([]);
});

it.each([["import_job", 1], ["sweep", 1], ["sweep", 0]])("asks again only for refused files on %s with %i messages", async (reason, messages) => {
  const host = storingHost([{ id: "body", message: "m1" }, { id: "refused", message: "m1" }]);
  const page = chatgptPage();
  let available = false;
  const asked = [];
  const answer = async (request) => {
    if (request.type === "file") {
      asked.push(request.file.id);
      return request.file.id === "body" || available
        ? { status: 200, info: { scope: "account" }, body: new Blob(["body"]) } : { status: 404, error: "expired" };
    }
    const reply = await page.answer(request);
    if (request.type === "page") Object.assign(reply, { shown: "same", proof: HELLO_PROOF });
    return { ...reply, info: { ...reply.info, scope: "account" } };
  };
  const { inspect } = host.operations;
  host.operations.inspect = (message) => { const { json: listed } = inspect(message); return { json: { ...listed, scope: "account" } }; };
  host.operations["internal conversations"] = () => ({ json: { conversations: [{ id: "c1", messages, files_missing: true }] } });
  const chrome = fakeChrome({ operations: host.operations, pages: { 1: answer }, tabs: [{ id: 1, url: "https://chatgpt.com/c/c1" }] });
  const { capturer } = start(chrome, { indexedDB: new IDBFactory() });
  const capture = async () => {
    const result = await capturer.capture(1, "chatgpt", reason === "sweep" ? { reason } : { id: "c1", reason });
    await capturer.downloads();
    return result;
  };
  const first = await capture();
  expect(first.outcome).toBe("stored");
  if (reason === "import_job") expect(await first.files).toEqual({ stored: true, failed: true });
  available = true;
  const next = await capture();
  expect(next.outcome).toBe("unchanged");
  expect(await next.files).toEqual({ stored: true, failed: false });
  expect(asked).toEqual(["body", "refused", "refused"]);
});

it("keeps an accepted result when a later item loses its connection", async () => {
  const host = storingHost();
  const store = host.operations.capture;
  host.operations.capture = (bytes) => json(bytes).capture_id === "second" ? "drop" : store(bytes);
  const chrome = fakeChrome({ operations: host.operations });
  const extension = start(chrome, { indexedDB: new IDBFactory() });
  for (const id of ["first", "second"]) {
    const session = { provider: "chatgpt", provider_session_id: "c1" };
    const body = new Blob([JSON.stringify({ capture_id: id, session })]);
    await extension.outbox.add({ provider: "chatgpt", conversation: "c1", body, id });
  }
  const results = await extension.capturer.deliver();
  expect(results.get("first").receipt.observation_id).toBe("first");
  expect(results.has("second")).toBe(false);
  expect((await extension.outbox.oldest()).id).toBe("second");
});

it("confirms only the unambiguous witnessed turn on the captured active branch", async () => {
  const host = storingHost();
  const mapping = structuredClone(CONVERSATION.mapping);
  let current = "n1";
  const page = () => ({ status: 200, info: { id: "c1" }, body: new Blob([JSON.stringify({ ...CONVERSATION, mapping, current_node: current })]) });
  const chrome = actionChrome(host, page);
  await chrome.storage.local.set({ instance: "profile" });
  const { capturer } = start(chrome, { indexedDB: new IDBFactory() });
  const baseline = await capturer.baseline(1, "c1");
  const observe = () => capturer.capture(1, "chatgpt", { id: "c1", force: true, confirm: { ...confirmation, turn: "a", baseline } });
  expect((await observe()).confirmedTurn).toBeNull();
  mapping.a = { message: { ...mapping.n1.message, id: "a" } };
  mapping.b = structuredClone(mapping.a);
  current = "a";
  expect((await observe()).confirmedTurn).toBeNull();
  expect(host.stored).toHaveLength(0);
  delete mapping.b;
  current = "n1";
  // The only fresh match is still on an inactive branch.
  expect((await observe()).confirmedTurn).toBeNull();
  current = undefined;
  expect((await observe()).confirmedTurn).toBeNull();
  current = "a";
  const accepted = await observe();
  expect(accepted.confirmedTurn).toBe("a");
  expect(JSON.parse(host.stored[0]).capture_id).toBe(accepted.receipt.observation_id);
});

it("retains a pre-receipt outbox original exactly across the one-time upgrade", async () => {
  const indexedDB = new IDBFactory();
  const original = '{ "original": "before receipts" }';
  const request = indexedDB.open("polylogue", 2);
  request.onupgradeneeded = () => {
    const store = request.result.createObjectStore("outbox", { keyPath: "key", autoIncrement: true });
    store.add({ provider: "chatgpt", conversation: "c1", bytes: new TextEncoder().encode(original).buffer });
  };
  await new Promise((resolve, reject) => {
    request.onsuccess = () => { request.result.close(); resolve(); };
    request.onerror = () => reject(request.error);
  });
  const { outbox } = start(fakeChrome(), { indexedDB });
  expect(await outbox.count()).toBe(0);
  const [held] = await outbox.refused();
  expect(held.error).toMatch(/Delivery unknown/);
  expect(await outbox.refusedText(held.key)).toBe(original);
});

it("does not reuse an unfinished older A receipt after the provider changed to B and back", async () => {
  const host = storingHost();
  const list = host.operations.inspect;
  let before;
  host.operations.inspect = (request) => {
    before ??= request.receipt.observation_id;
    return before === request.receipt.observation_id ? "drop" : list(request);
  };
  let title = "A";
  const answer = () => ({ status: 200, info: { id: "c1" }, body: new Blob([JSON.stringify({ ...CONVERSATION, title })]) });
  const chrome = fakeChrome({ operations: host.operations, pages: { 1: answer } });
  const { capturer, outbox } = start(chrome, { indexedDB: new IDBFactory() });
  const capture = async () => {
    const result = await capturer.capture(1, "chatgpt", { id: "c1" });
    await capturer.downloads();
    return result.receipt;
  };
  const a1 = await capture();
  title = "B";
  await capture();
  title = "A";
  const a2 = await capture();
  expect(a2.observation_id).not.toBe(a1.observation_id);
  expect(host.stored.map((text) => JSON.parse(text).raw_provider_payload.title)).toEqual(["A", "B", "A"]);
  expect((await outbox.pending("chatgpt", "c1")).map((item) => item.receipt)).toEqual([a1]);
});

it("stops before composing when the ordinary provider baseline is temporarily unavailable", async () => {
  const page = () => ({ status: 503, retry_after: "60" });
  const chrome = fakeChrome({ pages: { 1: page } });
  const { capturer } = start(chrome, { indexedDB: new IDBFactory() });
  await expect(capturer.baseline(1, "c1")).rejects.toMatchObject({ status: 503, retryAfter: "60" });
  expect(chrome.calls).toHaveLength(0);
});

it("resumes a scoped provider read after a transient error without executing the document again", async () => {
  const host = storingHost();
  const indexedDB = new IDBFactory();
  const witness = { conversation: "c1", turn: "m1", url: "https://chatgpt.com/c/c1", clickedAt: confirmation.clickedAt };
  const reads = [];
  const page = chatgptPage();
  const chrome = actionChrome(host, (request) => {
    reads.push(request);
    return reads.length === 1 ? { status: 503, retry_after: "0" } : page.answer(request);
  });
  await chrome.storage.local.set({ instance: "profile" });
  const scripts = [];
  chrome.scripting.executeScript = async ({ func, args, target }) => {
    scripts.push({ script: func.name, args, target });
    return [{ documentId: "document", result: witness }];
  };
  const first = start(chrome, { indexedDB });
  await first.outbox.trackSubmission({ ...confirmation, observation: "profile:run", conversation: "c1", expires: Date.now() + 60_000 });
  await first.tick();
  expect(host.stored).toEqual([]);
  expect(await first.outbox.submissions()).toMatchObject([{ observation: "profile:run", witness }]);
  const restarted = start(chrome, { indexedDB });
  await restarted.tick();
  await restarted.capturer.downloads();
  await restarted.tick();
  expect(scripts).toEqual([{ script: "observeInPage", args: ["send", "run"], target: { tabId: 1, documentIds: ["document"] } }]);
  expect(chrome.created).toEqual([]);
  expect(reads).toEqual(Array(2).fill({ type: "conversation", id: "c1", scope: "workspace" }));
  expect(await restarted.outbox.submissions()).toEqual([]);
  expect(host.stored).toHaveLength(1);
  expect(chrome.calls.filter((call) => call.operation === "internal chat report").map((call) => call.arguments)).toMatchObject([
    { id: "send", claim: confirmation.claim, update: { outcome: "submitted", turn: "m1", binding: confirmation.binding,
      capture: { observation_id: "profile:run" } } },
  ]);
});

it.each(["prepared document", "replacement document"])("records no submission from a %s after restart", async (document) => {
  const host = storingHost();
  const page = chatgptPage();
  const chrome = actionChrome(host, page.answer);
  await chrome.storage.local.set({ instance: "profile" });
  const scripts = [];
  chrome.scripting.executeScript = async ({ target, func }) => {
    scripts.push({ script: func.name, target });
    if (document === "prepared document") return [{ documentId: "document" }];
    return [{ documentId: "replacement", result: { conversation: "c1", turn: "m1", clickedAt: confirmation.clickedAt } }];
  };
  const indexedDB = new IDBFactory();
  const { outbox } = start(chrome, { indexedDB });
  await outbox.trackSubmission({ ...confirmation, observation: "profile:run", conversation: "c1", expires: Date.now() + 60_000 });
  await start(chrome, { indexedDB }).tick();
  expect(scripts).toEqual([{ script: "observeInPage", target: { tabId: 1, documentIds: ["document"] } }]);
  expect(page.asked).toEqual([]);
  expect(host.stored).toEqual([]);
  expect(chrome.created).toEqual([]);
  expect(chrome.calls.filter((call) => call.operation === "internal chat report")).toEqual([]);
});

it.each(["capture", "internal chat report"])("finishes the same captured turn after losing the %s reply and restarting", async (lost) => {
  const host = storingHost();
  const chrome = actionChrome(host);
  await chrome.storage.local.set({ instance: "profile" });
  const indexedDB = new IDBFactory();
  const original = host.operations[lost];
  host.operations[lost] = (...args) => { original(...args); return "drop"; };
  const first = start(chrome, { indexedDB });
  const result = await first.capturer.capture(1, "chatgpt", { id: "c1", force: true,
    confirm: { ...confirmation, turn: "m1" } });
  expect(result.reported).toBeFalsy();
  await first.capturer.downloads();
  host.operations[lost] = original;
  const restarted = start(chrome, { indexedDB });
  await restarted.capturer.deliver();
  await restarted.capturer.deliver();
  expect(await restarted.outbox.confirmations()).toEqual([]);
  expect(host.stored).toHaveLength(1);
  const reports = chrome.calls.filter((call) => call.operation === "internal chat report");
  expect(reports).toHaveLength(lost === "capture" ? 1 : 2);
  expect(reports[0]).toEqual(reports.at(-1));
  expect(reports[0].arguments).toMatchObject({ id: "send", claim: confirmation.claim, update: {
    outcome: "submitted", turn: "m1", binding: confirmation.binding,
    capture: { observation_id: "profile:run", conversation: "c1" },
  } });
  expect(JSON.parse(host.stored[0]).provenance.scope).toBe("workspace");
  expect(chrome.created).toHaveLength(0);
});

it.each([3, 4])("upgrades version %s without retiring queued bytes or unfinished file receipts", async (version) => {
  const indexedDB = new IDBFactory();
  const original = new TextEncoder().encode('{"capture_id":"pending","original":true}').buffer;
  const request = indexedDB.open("polylogue", version);
  request.onupgradeneeded = () => {
    const db = request.result;
    db.createObjectStore("outbox", { keyPath: "key", autoIncrement: true }).add({ id: "pending", bytes: original });
    db.createObjectStore("refused", { keyPath: "key", autoIncrement: true });
    const accepted = db.createObjectStore("accepted", { keyPath: "id" });
    accepted.createIndex("conversation", ["provider", "conversation"]);
    if (version === 4) accepted.createIndex("confirmation", "confirmation.request");
    accepted.add({ id: "stored", provider: "chatgpt", conversation: "c1", files: [{ id: "unfinished" }] });
  };
  await new Promise((resolve, reject) => {
    request.onsuccess = () => { request.result.close(); resolve(); };
    request.onerror = () => reject(request.error);
  });
  const { outbox } = start(fakeChrome(), { indexedDB });
  expect(new Uint8Array((await outbox.oldest()).bytes)).toEqual(new Uint8Array(original));
  expect(await outbox.pending("chatgpt", "c1")).toMatchObject([{ id: "stored", files: [{ id: "unfinished" }] }]);
  expect(await outbox.confirmations()).toEqual([]);
  expect(await outbox.submissions()).toEqual([]);
  expect(await outbox.refused()).toEqual([]);
});

it("sees a chat action's reply as settled only when the active branch ends in its finished answer", () => {
  const conversation = (status, current = "a1") => ({ current_node: current, mapping: {
    u1: { parent: null, message: { id: "u1", author: { role: "user" } } },
    a1: { parent: "u1", message: { id: "a1", author: { role: "assistant" }, status } },
  } });
  expect(replySettled(conversation("finished_successfully"), "u1")).toBe(true);
  expect(replySettled(conversation("in_progress"), "u1")).toBe(false);
  expect(replySettled(conversation("finished_successfully", "u1"), "u1")).toBe(false);
  expect(replySettled(conversation("finished_successfully"), "other")).toBe(false);
});

it("compares the latest queued observation without changing delivery order", async () => {
  const { outbox } = start(fakeChrome(), { indexedDB: new IDBFactory() });
  for (const [provider, conversation, id] of [
    ["chatgpt", "c1", "first"], ["chatgpt", "c1", "second"],
    ["grok", "c1", "third"], ["chatgpt", "c2", "last"],
  ]) {
    await outbox.add({ provider, conversation, id, scope: "account", fingerprint: id, body: new Blob([id]) });
  }
  expect(await outbox.latestQueued("chatgpt", "c1")).toEqual({ id: "second", key: 2, scope: "account", fingerprint: "second" });
  expect(await outbox.latestQueued("grok", "c2")).toBeNull();
  expect((await outbox.oldest()).id).toBe("first");
});

it("keeps the queued original if an accepted observation ID conflicts", async () => {
  const { outbox } = start(fakeChrome(), { indexedDB: new IDBFactory() });
  const capture = { provider: "chatgpt", conversation: "c1", id: "same" };
  await outbox.add({ ...capture, body: new Blob(["first"]) });
  await outbox.accept(await outbox.oldest(), { input: "original" });
  await outbox.add({ ...capture, body: new Blob(["second"]) });
  await expect(outbox.accept(await outbox.oldest(), { input: "conflict" })).rejects.toMatchObject({ name: "ConstraintError" });
  expect(new TextDecoder().decode((await outbox.oldest()).bytes)).toBe("second");
  expect(await outbox.pending()).toMatchObject([{ receipt: { input: "original" } }]);
});

it("records a temporary transition even with identical turns, and a delayed saved result cannot restore a link", async () => {
  const host = storingHost();
  const page = chatgptPage();
  let temporary = false;
  const answer = async (request) => {
    const reply = await page.answer(request);
    return { ...reply, info: { ...reply.info, temporary }, shown: "same", proof: HELLO_PROOF };
  };
  const chrome = fakeChrome({ operations: host.operations, pages: { 1: answer }, tabs: [{ id: 1, url: "https://chatgpt.com/c/c1" }] });
  const extension = start(chrome, { indexedDB: new IDBFactory() });
  await extension.captureTab(1, "changed");
  await extension.capturer.downloads();
  temporary = true;
  expect((await extension.popup(1)).recent[0].temporary).toBe(true);
  await extension.captureTab(1, "sweep");
  await extension.capturer.downloads();
  expect(host.stored.map((body) => JSON.parse(body).session.session_kind)).toEqual(["standard", "temporary"]);
  temporary = false;
  await extension.captureTab(1, "asked", true);
  expect((await extension.popup(null)).recent[0]).toMatchObject({ title: "Synthetic", temporary: true });
});

it("keeps other recent captures readable when one provider lookup fails", async () => {
  const host = storingHost();
  host.operations["internal conversations"] = ({ provider }) => provider === "grok"
    ? { status: 503, json: { error: "busy", message: "Lookup unavailable" } }
    : { json: { conversations: [{ id: "c1", session: "chatgpt:c1", messages: 3 }] } };
  const chrome = fakeChrome({ operations: host.operations });
  const stored = (provider, at) => ({ at, outcome: "stored", text: "stored", temporary: false, stored: { provider, conversation: "c1", at } });
  await chrome.storage.session.set({ results: {
    "grok:c1": stored("grok", "2026-01-02T00:00:00Z"),
    "chatgpt:c1": stored("chatgpt", "2026-01-01T00:00:00Z"),
  } });
  const { recent } = await start(chrome, { indexedDB: new IDBFactory() }).popup(null);
  expect(recent[0]).toMatchObject({ provider: "grok", host: "failed", host_reason: "Lookup unavailable" });
  expect(recent[1]).toMatchObject({ session: "chatgpt:c1", messages: 3, state: "archived" });
});
