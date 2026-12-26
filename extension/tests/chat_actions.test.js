import { afterEach, describe, expect, it } from "vitest";
import { IDBFactory } from "fake-indexeddb";
import { ChatActions, actionUrl } from "../src/background/chat_actions.js";
import { Host } from "../src/background/host.js";
import { Outbox } from "../src/background/outbox.js";
import { attachmentInPage, failureOutcome } from "../src/actions/chatgpt.js";
import { fakeChrome } from "./support/fake_chrome.js";

const ACTION = {
  id: "a1", provider: "chatgpt", conversation: null, text: "Draft this", model: "GPT X", submit: false,
  attachments: [{ id: "f1", name: "notes.txt", media_type: "text/plain", size: 5 }],
};

afterEach(() => { delete globalThis.__polylogueChatAttachments; });

function setup({ attachment = Buffer.from("hello"), submit = true, begin, renew, prepare, click, scope, capture, reply } = {}) {
  const reports = [];
  const claim = { by: "ext-1", generation: "run" };
  const action = { ...ACTION, attachments: [{ ...ACTION.attachments[0], size: attachment.length }], submit, status: "claimed", claimed_by: claim.by };
  let offered = false;
  const operations = {
    "internal chat claim": () => {
      if (offered) return { json: { action } };
      offered = true;
      return { json: { action, grant: { kind: "prepare", claim } } };
    },
    "internal chat attachment": ({ claim: owner }) => {
      expect(owner).toEqual(claim);
      return { json: { bytes: attachment.toString("base64"), media_type: "text/plain" } };
    },
    "internal chat report": (body) => {
      expect(body.claim).toEqual(claim);
      reports.push(body.update);
      if (body.update.outcome === "renew" && renew) return renew(action);
      if (body.update.outcome === "begin_submit") {
        const grant = { kind: "submit", claim, binding: body.update.binding };
        return begin ? begin(action, grant) : { json: { action, grant } };
      }
      return { json: { action } };
    },
  };
  const chrome = fakeChrome({ operations, pages: { "chatgpt.com": () => ({
    status: 200, info: { scope: scope ? scope() : "account" },
  }) } });
  const indexedDB = new IDBFactory();
  const outbox = new Outbox(indexedDB);
  const ran = [];
  let witness;
  const dispatch = () => { witness = { conversation: "c1", turn: "m1", url: "https://chatgpt.com/c/c1", clickedAt: Date.now() }; };
  chrome.scripting.executeScript = async ({ func, args, target, world }) => {
    expect(world).toBe("ISOLATED");
    if (ran.length) expect(target.documentIds).toEqual(["doc"]);
    ran.push(func.name);
    let result;
    if (func.name === "chatActionInPage") {
      result = prepare ? await prepare(globalThis.__polylogueChatAttachments, reports)
        : { ok: true, outcome: "prepared" };
    } else if (func.name === "submitInPage") {
      expect(await outbox.submissions()).toMatchObject([{ id: action.id, claim, binding: { document: "doc" }, observation: "ext-1:run" }]);
      result = click ? await click(dispatch) : (dispatch(), { status: 200 });
    } else if (func.name === "observeInPage") {
      expect(args).toEqual([action.id, claim.generation]);
      result = witness;
    } else result = func(...args);
    return [{ result, documentId: "doc" }];
  };
  let clock = 0;
  const replies = [];
  const options = { chrome, host: new Host(chrome.runtime), instance: async () => claim.by, capture,
    reply: async (tab, asked) => { replies.push(asked); return reply ? reply(replies.length) : { settled: true, files: null }; },
    now: () => clock, sleep: async (ms) => { clock += ms; } };
  return { actions: new ChatActions({ ...options, outbox }), restart: () => new ChatActions({ ...options, outbox: new Outbox(indexedDB) }),
    chrome, reports, ran, outbox, replies };
}

describe("a chat action queued with `polylogue start --in chatgpt`", () => {
  it("leaves a draft with its file and never asks for a grant", async () => {
    let files;
    const { actions, chrome, reports } = setup({ submit: false, prepare: (attachments) => {
      files = attachments;
      return { ok: true, outcome: "drafted", provider_conversation_url: "https://chatgpt.com/", observed_model: "GPT X", provider_evidence: { attachment_count: 1 } };
    } });
    await actions.step();
    expect(chrome.created[0]).toMatchObject({ url: "https://chatgpt.com/", active: false });
    const file = files.entries.get("f1").file;
    expect(await file.text()).toBe("hello");
    expect(file.name).toBe("notes.txt");
    expect(reports.map((r) => r.outcome)).toEqual(["renew", "drafted"]);
    expect(reports.at(-1)).toMatchObject({ model: "GPT X", attachment_count: 1 });
    expect(chrome.tabs.list).toHaveLength(1);
    expect(globalThis.__polylogueChatAttachments).toBeUndefined();
  });

  it.each([0, 524287, 524288, 524289])("delivers all %i binary bytes through the page calls", async (length) => {
    const attachment = Buffer.alloc(length);
    for (let i = 0; i < length; i++) attachment[i] = i % 256;
    let file;
    const { actions } = setup({ attachment, submit: false, prepare: (files) => {
      file = files.entries.get("f1").file;
      return { ok: true, outcome: "drafted", provider_evidence: { attachment_count: 1 } };
    } });
    await actions.step();
    expect(Buffer.from(await file.arrayBuffer()).equals(attachment)).toBe(true);
  });

  it("adds the page scripts to a draft's tab that has none before it composes", async () => {
    const { actions, chrome, ran, reports } = setup({ submit: false, prepare: () => ({
      ok: true, outcome: "drafted", provider_evidence: { attachment_count: 1 },
    }) });
    const { connect } = chrome.tabs;
    const { executeScript } = chrome.scripting;
    let added = false;
    chrome.tabs.connect = (id) => connect(added ? id : -1);
    chrome.scripting.executeScript = async (details) => {
      if (!details.files) return executeScript(details);
      expect(ran).not.toContain("chatActionInPage");
      added = true;
      return [];
    };
    await actions.step();
    expect(added).toBe(true);
    expect(reports.at(-1).outcome).toBe("drafted");
  });

  it("keeps provider warnings reversible up to the completed composer", async () => {
    const { actions, reports, ran } = setup({ prepare: () => ({ ok: false, detail: "provider soft warning" }) });
    await actions.step();
    expect(reports.at(-1)).toMatchObject({ outcome: "failed_before_transfer", reason: "provider_warning" });
    expect(ran).not.toContain("submitInPage");
  });

  it("refuses a changed account at the end of slow preparation", async () => {
    let account = "first";
    const { actions, reports, ran } = setup({ scope: () => account, prepare: () => {
      account = "other";
      return { ok: true, outcome: "prepared" };
    } });
    await actions.step();
    expect(reports.map((r) => r.outcome)).toEqual(["renew", "failed_before_transfer"]);
    expect(ran).not.toContain("submitInPage");
  });

  it.each(["lost", "repeat", "wrong_document", "wrong_generation", "disabled"])("never clicks on a %s grant", async (problem) => {
    const { actions, reports, ran } = setup({ begin: (action, grant) => {
      if (problem === "lost") return "drop";
      if (problem === "repeat") return { json: { action } };
      if (problem === "disabled") return { status: 409, json: { error: "browser_actions_off" } };
      if (problem === "wrong_document") grant.binding.document = "replaced";
      if (problem === "wrong_generation") grant.claim = { ...grant.claim, generation: "other" };
      return { json: { action, grant } };
    } });
    await actions.step();
    expect(reports.filter((r) => r.outcome === "begin_submit")).toHaveLength(1);
    expect(ran).not.toContain("submitInPage");
  });

  it.each([true, false])("clicks once after preparation and leaves an unconfirmed tab open (reported %s)", async (reported) => {
    const { actions, reports, ran, chrome } = setup({
      prepare: (_, history) => {
        expect(history.map((r) => r.outcome)).toEqual(["renew"]);
        return { ok: true, outcome: "prepared" };
      },
      capture: async (tab, confirm) => {
        expect(confirm).toMatchObject({ conversation: "c1", turn: "m1", textDigest: expect.stringMatching(/^[0-9a-f]{64}$/),
          binding: { tab, document: "doc", scope: "account" }, claim: { by: "ext-1", generation: "run" } });
        return { reported, conversation: "c1", confirmedTurn: "m1" };
      },
    });
    await Promise.all([actions.step(), actions.step()]);
    await actions.replied;
    expect(ran.filter((name) => name === "submitInPage")).toHaveLength(1);
    expect(reports.map((r) => r.outcome)).toEqual(["renew", "begin_submit", ...(reported ? [] : ["outcome_unknown"])]);
    expect(chrome.tabs.list).toHaveLength(reported ? 0 : 1);
  });

  it.each([
    ["closes the tab once the finished reply and its files are captured", (n) => ({ settled: n >= 3, files: Promise.resolve({}) }), 0],
    ["leaves the tab open while the reply never finishes", () => ({ settled: false }), 1],
    ["leaves the tab open when the reply's files could not be captured", () => ({ settled: true, files: Promise.resolve({ failed: true }) }), 1],
  ])("%s", async (_name, reply, open) => {
    const { actions, chrome, replies } = setup({ reply, capture: async () => ({ reported: true, conversation: "c1", confirmedTurn: "m1" }) });
    await actions.step();
    expect(chrome.tabs.list).toHaveLength(1);
    await actions.replied;
    expect(replies[0]).toEqual({ conversation: "c1", turn: "m1", scope: "account" });
    expect(chrome.tabs.list).toHaveLength(open);
  });

  it("keeps preparing through a renewal the host dropped while the claim stands", async () => {
    const { actions, reports, ran } = setup({ renew: () => "drop" });
    await actions.step();
    // No capture confirms the click here, so it stays unknown.
    expect(reports.map((r) => r.outcome)).toEqual(["renew", "begin_submit", "outcome_unknown"]);
    expect(ran.filter((name) => name === "submitInPage")).toHaveLength(1);
  });

  it("stops at a renewal the writer refused", async () => {
    const { actions, reports, ran } = setup({ renew: () => ({ status: 409, json: { error: "not_the_claimant" } }) });
    await actions.step();
    expect(reports.map((r) => r.outcome)).toEqual(["renew", "failed_before_transfer"]);
    expect(ran).not.toContain("submitInPage");
  });

  it("records a tab closed before execution as known never submitted", async () => {
    const { actions, reports, ran, chrome } = setup();
    chrome.scripting.executeScript = async () => { throw new Error("No tab with id: 12"); };
    await actions.step();
    expect(reports.at(-1)).toMatchObject({ outcome: "failed_before_transfer" });
    expect(reports.map((r) => r.outcome)).not.toContain("begin_submit");
    expect(ran).not.toContain("submitInPage");
  });

  it("keeps the grant unspent in the document when recovery storage fails", async () => {
    const { actions, reports, ran, outbox } = setup();
    outbox.trackSubmission = async () => { throw new Error("storage unavailable"); };
    await actions.step();
    expect(reports.map(({ outcome }) => outcome)).toEqual(["renew", "begin_submit", "outcome_unknown"]);
    expect(ran).not.toContain("submitInPage");
    expect(await outbox.submissions()).toEqual([]);
  });

  it("does not resume a click after the page disappears", async () => {
    let reads = 0;
    const { actions, reports, ran, restart } = setup({ click: () => { throw new Error("page_closed"); }, capture: () => { reads++; } });
    await actions.step();
    await restart().step();
    expect(reads).toBe(0);
    expect(ran.filter((name) => name === "submitInPage")).toHaveLength(1);
    expect(reports.at(-1).outcome).toBe("outcome_unknown");
  });

  it("resumes the document read after dispatch loses its reply", async () => {
    const captured = [];
    const { actions, restart, reports, ran, outbox } = setup({
      click: (dispatch) => { dispatch(); throw new Error("scripting reply lost"); },
      capture: async (tab, confirmation) => { captured.push({ tab, ...confirmation }); },
    });
    await actions.step();
    expect(captured).toEqual([]);
    expect((await outbox.submissions())[0].witness).toBeUndefined();
    await restart().step();
    expect(captured).toMatchObject([{ conversation: "c1", turn: "m1", claim: { by: "ext-1", generation: "run" } }]);
    expect(ran.filter((name) => name === "submitInPage")).toHaveLength(1);
    expect(reports.map(({ outcome }) => outcome)).toEqual(["renew", "begin_submit", "outcome_unknown"]);
  });

  it("names its target page and its failures in the outcomes Polylogue knows", () => {
    expect(actionUrl({ conversation: "c 1" })).toBe("https://chatgpt.com/c/c%201");
    expect(actionUrl({ project: "https://chatgpt.com/g/g-p-abc/" })).toBe("https://chatgpt.com/g/g-p-abc/project");
    expect(failureOutcome(new Error("HTTP 429 Too Many Requests")).outcome).toBe("rate_limited");
    expect(failureOutcome(new Error("protocol_selector_missing")).outcome).toBe("provider_drift");
    expect(failureOutcome(new Error("Cloudflare challenge")).outcome).toBe("auth_challenge");
    // The page's waits end with their label and `_timeout`.
    expect(failureOutcome(new Error("provider_turn_receipt_timeout")).outcome).toBe("provider_drift");
    expect(failureOutcome(new Error("chat_surface_selection_timeout")).outcome).toBe("capability_mismatch");
    expect(failureOutcome(new Error("model_menu_timeout")).outcome).toBe("capability_mismatch");
  });

  it("keeps each run's files apart", () => {
    attachmentInPage("a1", "run-1", "begin");
    expect(() => attachmentInPage("a1", "run-2", "start", { id: "f", size: 1, name: "x", media_type: "text/plain" }))
      .toThrow("protocol_attachment_run_mismatch");
    expect(() => attachmentInPage("a1", "run-2", "discard")).toThrow("protocol_attachment_run_mismatch");
    expect(globalThis.__polylogueChatAttachments.runId).toBe("run-1");
    attachmentInPage("a1", "run-1", "discard");
    expect(globalThis.__polylogueChatAttachments).toBeUndefined();
  });
});

it("keeps an unconfirmed authored receipt without treating it as a claimed action", async () => {
  const receipt = { id: "action-pending", repeat: true, pending: true };
  const chrome = fakeChrome({ operations: { "internal chat claim": () => ({ json: receipt }) } });
  const host = new Host(chrome.runtime);
  expect(await host.call("internal chat claim", { by: "ext-1" })).toEqual(receipt);
  const actions = new ChatActions({ chrome, host, outbox: new Outbox(new IDBFactory()), instance: async () => "ext-1",
    capture: async () => { throw new Error("no action was claimed"); } });
  await actions.step();
  expect(chrome.tabs.list).toHaveLength(0);
});
