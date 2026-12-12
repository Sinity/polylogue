import { describe, expect, it } from "vitest";
import { ChatActions, actionUrl } from "../src/background/chat_actions.js";
import { Host } from "../src/background/host.js";
import { attachmentInPage, cancelChatActionInPage, failureOutcome } from "../src/actions/chatgpt.js";
import { fakeChrome } from "./support/fake_chrome.js";

const ACTION = {
  id: "a1", provider: "chatgpt", conversation: null, text: "Draft this", model: "GPT X", submit: false,
  attachments: [{ id: "f1", name: "notes.txt", media_type: "text/plain", size: 5 }],
};

function setup(pageResult) {
  const reports = [];
  const operations = {
    "internal chat claim": (args) => ({ json: { action: args.by === "ext-1" ? ACTION : null } }),
    "internal chat attachment": () => ({ json: { bytes: "aGVsbG8=", media_type: "text/plain" } }),
    "internal chat report": (body) => { reports.push(body.update); return { json: { action: {} } }; },
  };
  const chrome = fakeChrome({ operations });
  const ran = [];
  chrome.scripting.executeScript = async ({ func, args }) => {
    ran.push(func.name);
    if (func.name === "chatActionInPage") return [{ result: pageResult(globalThis.__polylogueChatAttachments, args) }];
    return [{ result: func(...args) }];
  };
  const captured = [];
  const actions = new ChatActions({ chrome, host: new Host(chrome.runtime), instance: async () => "ext-1", capture: async (tabId) => captured.push(tabId) });
  return { actions, chrome, reports, ran, captured };
}

describe("a chat action queued with `polylogue start --in chatgpt`", () => {
  it("is drafted in a background tab with its file, and the draft is reported", async () => {
    let files = null;
    const { actions, chrome, reports, ran } = setup((attachments, [action, runId]) => {
      files = attachments;
      expect(attachments.actionId).toBe(action.id);
      expect(attachments.runId).toBe(runId);
      return { ok: true, outcome: "drafted", provider_conversation_url: "https://chatgpt.com/", observed_model: "GPT X" };
    });
    await actions.step();
    expect(chrome.created[0]).toMatchObject({ url: "https://chatgpt.com/", active: false });
    expect(ran.filter((name) => name === "attachmentInPage").length).toBeGreaterThanOrEqual(4);
    const file = files.entries.get("f1").file;
    expect(await file.text()).toBe("hello");
    expect(file.name).toBe("notes.txt");
    expect(reports.map((r) => r.outcome)).toEqual(["progress", "progress", "drafted"]);
    expect(reports.at(-1)).toMatchObject({ by: "ext-1", receipt: { model: "GPT X" } });
    // The draft stays open for the operator.
    expect(chrome.tabs.list).toHaveLength(1);
    delete globalThis.__polylogueChatAttachments;
  });

  it("reports an unknown outcome when sending may have happened", async () => {
    const { actions, reports } = setup(() => ({ ok: false, detail: "provider_turn_receipt_timeout", submission_may_have_occurred: true }));
    ACTION.submit = true;
    try {
      await actions.step();
    } finally {
      ACTION.submit = false;
      delete globalThis.__polylogueChatAttachments;
    }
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

it("keeps an unconfirmed submitted turn open and never reports it submitted", async () => {
  const { actions, reports, chrome } = setup(() => {
    expect(reports.at(-1)).toMatchObject({ outcome: "progress", phase: "sending" });
    return { ok: true, outcome: "clicked", provider_conversation_id: "c1", provider_turn_id: "m1" };
  });
  ACTION.submit = true;
  actions.capture = async () => ({ outcome: "stored", conversation: "c1", confirmedTurn: null });
  try { await actions.step(); }
  finally { ACTION.submit = false; delete globalThis.__polylogueChatAttachments; }
  expect(reports.at(-1).outcome).toBe("outcome_unknown");
  expect(reports.some((report) => report.outcome === "submitted")).toBe(false);
  expect(chrome.tabs.list).toHaveLength(1);
});

it("reports submitted only after its turn is captured", async () => {
  const { actions, reports, chrome } = setup(() => {
    expect(reports.at(-1)).toMatchObject({ outcome: "progress", phase: "sending" });
    return { ok: true, outcome: "clicked", provider_conversation_id: "c1", provider_turn_id: "m1" };
  });
  ACTION.submit = true;
  actions.capture = async (_tab, confirm) => {
    expect(confirm).toMatchObject({ conversation: "c1", turn: "m1", text: ACTION.text });
    expect(reports.some((report) => report.outcome === "submitted")).toBe(false);
    return { outcome: "stored", conversation: "c1", confirmedTurn: "m1", evidence: { project: null }, receipt: { observation_id: "accepted" } };
  };
  try { await actions.step(); }
  finally { ACTION.submit = false; delete globalThis.__polylogueChatAttachments; }
  expect(reports.at(-1)).toMatchObject({ outcome: "submitted", receipt: { conversation: "c1", turn: "m1", evidence: { capture: { observation_id: "accepted" } } } });
  expect(chrome.tabs.list).toHaveLength(0);
});

it("revokes only the owned page run after a claim is lost", () => {
  attachmentInPage("a1", "run-1", "begin");
  cancelChatActionInPage("a1", "other");
  expect(globalThis.__polylogueChatAttachments.cancelled).toBeUndefined();
  cancelChatActionInPage("a1", "run-1");
  expect(globalThis.__polylogueChatAttachments.cancelled).toBe(true);
  delete globalThis.__polylogueChatAttachments;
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
