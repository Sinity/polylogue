import { describe, expect, it } from "vitest";
import { ChatActions, actionUrl } from "../src/background/chat_actions.js";
import { Host } from "../src/background/host.js";
import { attachmentInPage, failureOutcome } from "../src/actions/chatgpt.js";
import { fakeChrome } from "./support/fake_chrome.js";

const ACTION = {
  id: "a1", provider: "chatgpt", conversation: null, text: "Draft this", model: "GPT X", submit: false,
  attachments: [{ id: "f1", name: "notes.txt", media_type: "text/plain", size: 5 }],
};

function setup({ submit = true, begin, prepare, click, scope, capture } = {}) {
  const reports = [];
  const claim = { by: "ext-1", generation: "run" };
  const action = { ...ACTION, submit, status: "claimed", claimed_by: claim.by };
  const operations = {
    "internal chat claim": () => ({ json: { action, grant: { kind: "prepare", claim } } }),
    "internal chat attachment": ({ claim: owner }) => {
      expect(owner).toEqual(claim);
      return { json: { bytes: "aGVsbG8=", media_type: "text/plain" } };
    },
    "internal chat report": (body) => {
      expect(body.claim).toEqual(claim);
      reports.push(body.update);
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
  const ran = [];
  chrome.scripting.executeScript = async ({ func, args, target, world }) => {
    expect(world).toBe("ISOLATED");
    if (ran.length) expect(target.documentIds).toEqual(["doc"]);
    ran.push(func.name);
    let result;
    if (func.name === "chatActionInPage") {
      result = prepare ? await prepare(globalThis.__polylogueChatAttachments, reports)
        : { ok: true, outcome: "prepared" };
    } else if (func.name === "submitInPage") {
      result = click ? click() : { conversation: "c1", turn: "m1", previous: [] };
    } else result = func(...args);
    return [{ result, documentId: "doc" }];
  };
  const actions = new ChatActions({ chrome, host: new Host(chrome.runtime), instance: async () => claim.by, capture });
  return { actions, chrome, reports, ran };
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
        expect(confirm).toMatchObject({ conversation: "c1", turn: "m1", text: ACTION.text,
          binding: { tab, document: "doc", scope: "account" }, claim: { by: "ext-1", generation: "run" } });
        return { reported, conversation: "c1", confirmedTurn: "m1" };
      },
    });
    await Promise.all([actions.step(), actions.step()]);
    expect(ran.filter((name) => name === "submitInPage")).toHaveLength(1);
    expect(reports.map((r) => r.outcome)).toEqual(["renew", "begin_submit", ...(reported ? [] : ["outcome_unknown"])]);
    expect(chrome.tabs.list).toHaveLength(reported ? 0 : 1);
  });

  it("does not resume a click after the page disappears", async () => {
    const { actions, reports, ran } = setup({ click: () => { throw new Error("page_closed"); } });
    await actions.step();
    expect(ran.filter((name) => name === "submitInPage")).toHaveLength(1);
    expect(reports.at(-1).outcome).toBe("outcome_unknown");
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
  const actions = new ChatActions({ chrome, host, instance: async () => "ext-1", capture: async () => { throw new Error("no action was claimed"); } });
  await actions.step();
  expect(chrome.tabs.list).toHaveLength(0);
});
