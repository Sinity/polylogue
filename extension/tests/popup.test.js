import { describe, expect, it } from "vitest";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { JSDOM } from "jsdom";
import { until } from "./support/fake_chrome.js";

const SRC = join(dirname(fileURLToPath(import.meta.url)), "../src");
const source = (path) => readFileSync(join(SRC, path), "utf8");

const state = (changes = {}) => ({
  status: { host: "ok", daemon: "running", chat_actions: true },
  page: { provider: "chatgpt", conversation: "c1", host: "ok", state: "archived", messages: 1, daemon: "running" },
  waiting: 0, recent: [], providers: [], lists: { actions: { rows: [] }, approvals: { rows: [] }, import_job: { rows: [] } }, problems: [],
  settings: { automatic: true, panel: true }, version: "1.2.3",
  ...changes,
});

/** The popup page with the background's answers given by `answer(message)`. */
async function open(answer, schedule) {
  const dom = new JSDOM(source("popup.html"), { url: "chrome-extension://x/popup.html", runScripts: "outside-only" });
  const { window } = dom;
  if (schedule) window.setTimeout = schedule;
  const sent = [];
  window.chrome = {
    runtime: { id: "x", sendMessage: async (message) => { sent.push(message); return answer(message); } },
    tabs: { query: async () => [{ id: 7 }] },
  };
  window.eval(source("providers.js"));
  window.eval(source("capture_state.js"));
  window.eval(source("wording.js"));
  window.eval(source("popup.js"));
  await until(() => window.document.getElementById("version").textContent !== "", "the first answer");
  const text = (id) => window.document.getElementById(id).textContent;
  return { window, sent, text };
}

describe("the popup", () => {
  it("says what the archive holds of the page and how many captures wait", async () => {
    const one = await open(() => state({ waiting: 1 }));
    expect(one.text("page-state")).toBe("In the archive: 1 message");
    expect(one.text("waiting")).toBe("1 capture waiting to be stored.");
    expect(one.window.document.getElementById("waiting").hidden).toBe(false);
    const many = await open(() => state({ waiting: 3 }));
    expect(many.text("waiting")).toBe("3 captures waiting to be stored.");
    const none = await open(() => state());
    expect(none.window.document.getElementById("waiting").hidden).toBe(true);
  });

  it("names the daemon's state", async () => {
    expect((await open(() => state())).text("polylogue-state")).toBe("Running");
    const stopped = await open(() => state({ status: { host: "ok", daemon: "stopped" } }));
    expect(stopped.text("polylogue-state")).toBe("The daemon did not answer");
    const refused = await open(() => state({ status: { host: "failed", host_reason: "Index opening" } }));
    expect(refused.text("polylogue-detail")).toBe("Index opening");
    const missing = await open(() => state({ status: { host: "missing", daemon: "unknown" } }));
    expect(missing.text("polylogue-detail")).toBe("Run: polylogue install chrome");
  });

  it("lists five problems and keeps the rest one click away", async () => {
    const problems = Array.from({ length: 8 }, (_, i) => ({ at: new Date().toISOString(), text: `problem ${i}` }));
    const { window } = await open(() => state({ problems }));
    const rows = [...window.document.querySelectorAll("#problems > li")].map((li) => li.firstChild.textContent);
    expect(rows).toEqual(["problem 0", "problem 1", "problem 2", "problem 3", "problem 4"]);
    expect(window.document.getElementById("problems-older-count").textContent).toBe("3 older");
    expect(window.document.querySelectorAll("#problems-older-list li")).toHaveLength(3);
  });

  it("extension_popup_decision_uses_answer: shows a held turn in full and sends the operator's answer", async () => {
    const text = "word ".repeat(100).trim();
    const approvals = [{ id: "a1", provider: "chatgpt", conversation: "c1", text }];
    const { window, sent } = await open((message) => (message.type === "polylogue.popup" ? state({ lists: { approvals: { rows: approvals } } }) : { ok: true }));
    const row = window.document.querySelector("#approvals li");
    expect(row.querySelector("p.meta").textContent).toBe(text);
    expect(row.querySelector("span").textContent).toBe("ChatGPT: send into conversation c1");
    const [allow, deny] = row.querySelectorAll("button");
    expect([allow.textContent, deny.textContent]).toEqual(["Allow", "Deny"]);
    deny.click();
    await until(() => sent.some((m) => m.type === "polylogue.answer"), "the answer");
    expect(sent.find((m) => m.type === "polylogue.answer")).toEqual({ type: "polylogue.answer", id: "a1", value: "deny" });
    allow.click();
    await until(() => sent.filter((m) => m.type === "polylogue.answer").length === 2, "the second answer");
    expect(sent.filter((m) => m.type === "polylogue.answer")[1]).toMatchObject({ value: "allow" });
  });

  it("offers a blocked action to be sent again or cancelled, with why it paused", async () => {
    const approvals = [{ id: "b1", provider: "chatgpt", conversation: "c1", text: "hello", state: "blocked", detail: "rate limited" }];
    const { window, sent } = await open((message) => (message.type === "polylogue.popup" ? state({ lists: { approvals: { rows: approvals } } }) : { ok: true }));
    const row = window.document.querySelector("#approvals li");
    expect(row.querySelector("span").textContent).toBe("ChatGPT: send into conversation c1 (paused: rate limited)");
    const [again, cancel] = row.querySelectorAll("button");
    expect([again.textContent, cancel.textContent]).toEqual(["Send again", "Cancel"]);
    again.click();
    await until(() => sent.some((m) => m.type === "polylogue.answer"), "the answer");
    expect(sent.find((m) => m.type === "polylogue.answer")).toEqual({ type: "polylogue.answer", id: "b1", value: "allow" });
  });

  it("names every file a held turn sends and keeps the turn's line breaks", async () => {
    const text = "first line\n\n  indented line";
    const attachments = [
      { name: "report.pdf", media_type: "application/pdf", size: 12_500 },
      { name: "notes.txt", media_type: "text/plain", size: 900 },
    ];
    const approvals = [{ id: "a2", provider: "chatgpt", conversation: "c1", text, attachments }];
    const { window } = await open((message) => (message.type === "polylogue.popup" ? state({ lists: { approvals: { rows: approvals } } }) : { ok: true }));
    const row = window.document.querySelector("#approvals li");
    const prompt = row.querySelector("p.prompt");
    expect(prompt.textContent).toBe(text);
    expect(window.getComputedStyle(prompt).whiteSpace).toBe("pre-wrap");
    expect([...row.querySelectorAll("ul.attachments li")].map((li) => li.textContent)).toEqual([
      "report.pdf · application/pdf · 12.5 KB",
      "notes.txt · text/plain · 900 bytes",
    ]);
    expect(row.textContent).toContain("2 files sent first:");
  });

  it("keeps incomplete empty results visible, including the uncertain submission and older jobs", async () => {
    const jobs = ["finished", "cancelled", "finished", "failed", "running"].map((job, i) =>
      ({ state: job, provider: "chatgpt", listed: i, captured: 0, unchanged: 0, failed: 0 }));
    const { window, text } = await open(() => state({ lists: {
      approvals: { rows: [], partial: true, reasons: ["Waiting for index"] },
      actions: { rows: [{ state: "outcome_unknown", provider: "chatgpt" }], partial: true, reasons: [] },
      import_job: { rows: jobs },
    } }));
    expect(text("approvals")).toContain("Partial list");
    expect(text("approvals")).toContain("Waiting for index");
    expect(text("actions")).toContain("Submission uncertain");
    expect(text("actions")).toContain("Partial list");
    expect(window.document.querySelector("#import_job li").textContent).toContain("running");
    expect(window.document.querySelector("#import_job details").textContent).toContain("3 listed");
    expect(window.document.querySelector("#import_job summary").textContent).toBe("1 older import");
    expect(window.document.querySelector("#actions button")).toBeNull();
  });

  it("opens one more page on request, preserves it on refresh and returns to current approvals", async () => {
    let tick;
    const held = (id) => ({ id, provider: "chatgpt", text: id, state: "awaiting_approval" });
    const { window, sent, text } = await open((message) => {
      if (message.type === "polylogue.list") return { rows: [held("second")] };
      return state({ lists: message.reading.length ? {} : { approvals: { rows: [held("first")], next: "opaque" } } });
    }, (refresh) => { tick = refresh; });
    const button = (label) => [...window.document.querySelectorAll("#approvals button")].find((b) => b.textContent === label);
    const stale = button("Allow");
    button("More").click();
    await until(() => text("approvals").includes("second"), "the second page");
    expect(sent[1]).toEqual({ type: "polylogue.list", id: "approvals", cursor: "opaque" });
    stale.click();
    await tick();
    expect(sent.at(-1).reading).toEqual(["approvals"]);
    expect(text("approvals")).toContain("second");
    expect(sent.filter((m) => m.type === "polylogue.list")).toHaveLength(1);
    button("First page").click();
    await until(() => text("approvals").includes("first"), "the first page");
    expect(sent.some((m) => m.type === "polylogue.answer")).toBe(false);
  });

  it("never applies the previous approval to a replacement or shows a late page over it", async () => {
    let tick, finish;
    let id = "initial";
    const { window, sent, text } = await open((message) => {
      if (message.type === "polylogue.list") return new Promise((resolve) => { finish = resolve; });
      if (message.type === "polylogue.answer") return {};
      return state({ lists: { approvals: { rows: [{ id, text: id, provider: "chatgpt" }], next: "opaque" } } });
    }, (refresh) => { tick = refresh; });
    const [old, , more] = window.document.querySelectorAll("#approvals button");
    more.click();
    id = "replacement";
    await tick();
    finish({ rows: [] });
    old.click();
    await tick();
    expect(text("approvals")).toContain("replacement");
    expect(sent.some((m) => m.type === "polylogue.answer")).toBe(false);
    window.document.querySelector("#approvals button").click();
    await until(() => sent.some((m) => m.type === "polylogue.answer"), "explicit approval");
    expect(sent.find((m) => m.type === "polylogue.answer")).toMatchObject({ id, value: "allow" });
  });

  it("keeps a failed capture visible across a late refresh, then recovers", async () => {
    let tick, fail, late;
    const { window, text } = await open((message) => {
      if (message.type === "polylogue.capture") return new Promise((resolve) => { fail = resolve; });
      if (fail && !late) return new Promise((resolve) => { late = resolve; });
      return state();
    }, (refresh) => { tick = refresh; });
    const capture = window.document.getElementById("capture");
    capture.click();
    capture.click();
    expect(text("page-state")).toBe("Capturing…");
    expect(capture.disabled).toBe(true);
    const stale = tick();
    fail({ error: "lost connection" });
    await until(() => !capture.disabled, "the capture result");
    late(state());
    await stale;
    expect(text("page-detail")).toBe("lost connection");
    await tick();
    expect(text("page-state")).toBe("In the archive: 1 message");
    window.close();
  });

  it("keeps Capture available and says why when the capture request fails", async () => {
    const { window, text } = await open((message) => {
      if (message.type === "polylogue.capture") throw new Error("Extension context invalidated.");
      return state();
    });
    window.document.getElementById("capture").click();
    await until(() => text("page-state") === "The extension could not check this page", "the failure");
    expect(text("page-detail")).toBe("Extension context invalidated.");
    expect(window.document.getElementById("capture").disabled).toBe(false);
  });
});

it("shows why an answer failed and leaves its buttons usable", async () => {
  const approvals = [{ id: "a1", provider: "chatgpt", conversation: "c1", text: "hello" }];
  const { window } = await open((message) => (message.type === "polylogue.popup" ? state({ lists: { approvals: { rows: approvals } } }) : { error: "another answer won" }));
  const card = window.document.querySelector("#approvals li");
  const [allow] = card.querySelectorAll("button");
  allow.click();
  await until(() => card.querySelector('[role="status"]').textContent === "another answer won", "the reason");
  expect(allow.disabled).toBe(false);
});

it("undoes a settings change that failed, and says so", async () => {
  const { window, text } = await open((message) => (message.type === "polylogue.popup" ? state() : { error: "storage is full" }));
  window.document.getElementById("automatic").click();
  await until(() => text("settings-error") === "Not changed: storage is full", "the reason");
  expect(window.document.getElementById("automatic").checked).toBe(true);
});

it("says that approvals could not be listed", async () => {
  const { window, text } = await open(() => state({ lists: { approvals: { rows: [], error: "the index is being built" } } }));
  expect(window.document.getElementById("approvals-section").hidden).toBe(false);
  expect(text("approvals")).toContain("the index is being built");
});

it("shows the button again on a site where it was hidden", async () => {
  const hidden = { ...state().page, hidden_site: "chatgpt.com" };
  const { window, sent } = await open((message) => (message.type === "polylogue.popup" ? state({ page: hidden }) : { ok: true }));
  const show = window.document.getElementById("show-site");
  expect(show.hidden).toBe(false);
  show.click();
  await until(() => sent.some((m) => m.show_site === "chatgpt.com"), "the setting");
});

it("shows the daemon's reader refusal sentence", async () => {
  const message = "the reader is not running; start it with `polylogue web`";
  const { window, text } = await open((request) => request.type === "polylogue.reader"
    ? { error: "reader_unavailable", message } : state());
  window.document.getElementById("reader").click();
  await until(() => text("page-error") === message, "the reader refusal");
  expect(text("page-error")).toBe(message);
});

it("links captured conversations, explains the next action and keeps a temporary chat local", async () => {
  const at = new Date().toISOString();
  const recent = [
    { ...state().page, at, title: "Rain garden", session: "chatgpt:c1", temporary: false },
    { ...state().page, at, provider: "gemini", title: "Schedule", session: "gemini-app:c1", temporary: false },
    { ...state().page, at, title: "Private", session: "chatgpt:other", temporary: true },
  ];
  const providers = [
    { provider: "chatgpt", last: { outcome: "stored", text: "stored" } },
    { provider: "claude-ai", job: { state: "paused", detail: "Check your workspace." } },
    { provider: "gemini", deferred: true }, { provider: "grok" },
  ];
  const actions = ["drafted", "claimed", "outcome_unknown"].map((kind) => ({ provider: "chatgpt", state: kind }));
  const { window, sent, text } = await open(() => state({ recent, providers, lists: { ...state().lists, actions: { rows: actions } } }));
  const doc = window.document;
  expect([...doc.querySelectorAll("#recent a")].map((a) => a.href)).toEqual([
    "https://chatgpt.com/c/c1", "https://gemini.google.com/app/c1",
  ]);
  expect(text("recent")).toContain("Private (temporary)");
  expect(text("recent")).toContain(text("page-state"));
  expect(text("providers")).toContain("Check your workspace. Run polylogue import claude-ai to try again.");
  expect(text("providers")).toContain("Provider requests paused");
  expect(text("actions")).toContain("Drafted");
  expect(text("actions")).toContain("Preparing");
  expect(text("actions")).toContain("Submission uncertain");
  expect(doc.querySelectorAll("#actions button")).toHaveLength(0);
  for (const button of doc.querySelectorAll("#recent button")) button.click();
  doc.getElementById("home").click();
  expect(sent.filter((m) => m.type === "polylogue.reader").map((m) => m.session))
    .toEqual(["chatgpt:c1", "gemini-app:c1", "chatgpt:other", undefined]);
});
