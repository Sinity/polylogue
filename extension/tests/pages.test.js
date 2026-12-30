import { describe, expect, it } from "vitest";
import { IDBFactory } from "fake-indexeddb";
import { webcrypto } from "node:crypto";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { ProviderScheduler } from "../src/background/provider.js";
import { start } from "../src/background/main.js";
import { attachmentInPage, chatActionInPage, failureOutcome, observeInPage, submitInPage } from "../src/actions/chatgpt.js";
import { PROVIDERS, workTab } from "../src/background/tabs.js";
import { JSDOM } from "jsdom";
import { event, fakeChrome, json, manifest, pageScripts, portPair, until } from "./support/fake_chrome.js";

const SRC = join(dirname(fileURLToPath(import.meta.url)), "../src");
const source = (path) => readFileSync(join(SRC, path), "utf8");
const chatgptSession = ["https://chatgpt.com/api/auth/session", [200, { accessToken: "token", account: { id: "acct" } }]];

/**
 * A chat page with the extension's page scripts, its fetches answered by
 * `routes`. With `manualTimers`, a page timer runs only when `elapse` is
 * called, as if its pause had passed.
 */
function page(url, { connect = false, panel = false, html = "<body></body>", routes = {}, resources = [], storage = {}, manualTimers = false } = {}) {
  const dom = new JSDOM(html, { url, runScripts: "outside-only", pretendToBeVisual: true });
  const { window } = dom;
  for (const [key, value] of Object.entries(storage)) window.localStorage.setItem(key, value);
  // Chrome's Blob reads its bytes; jsdom's does not.
  window.Blob = Blob;
  window.TextEncoder = TextEncoder;
  Object.defineProperty(window.crypto, "subtle", { value: webcrypto.subtle });
  const sent = [];
  const fetched = [];
  window.chrome = {
    runtime: { id: "x", onConnect: event(), onMessage: event(), sendMessage: async (m) => { sent.push(m); return { ok: true }; } },
  };
  // A response as the page's fetch gives it, with the page's own Blob.
  const respond = (status, text, headers = {}) => ({
    ok: status >= 200 && status < 300,
    status,
    headers: { get: (name) => headers[name.toLowerCase()] ?? null },
    json: async () => JSON.parse(text),
    text: async () => text,
    blob: async () => new window.Blob([text]),
    body: new Blob([text]).stream(),
  });
  window.fetch = async (path, init = {}) => {
    const href = new URL(path, url).href;
    fetched.push({ href, init });
    const route = Object.entries(routes).find(([prefix]) => href.startsWith(prefix));
    if (!route) return respond(404, "{}");
    const [status, body, headers] = typeof route[1] === "function" ? route[1](init) : route[1];
    return respond(status, typeof body === "string" ? body : JSON.stringify(body), headers);
  };
  // The page's requests so far, then each later one as `requested` tells it.
  const observers = [];
  window.PerformanceObserver = class {
    constructor(told) { this.told = told; this.waiting = []; }
    observe() { observers.push(this); this.waiting = resources.map((name) => ({ name })); }
    takeRecords() { return this.waiting.splice(0); }
  };
  const requested = (name) => { for (const observer of observers) {
    const entries = [...observer.takeRecords(), { name }];
    observer.told({ getEntries: () => entries });
  } };
  let pending = null;
  if (manualTimers) {
    window.setTimeout = (run) => { pending = run; return 1; };
    window.clearTimeout = () => { pending = null; };
  }
  const delivered = () => new Promise((resolve) => setImmediate(resolve));
  const elapse = async () => {
    await delivered();
    const run = pending;
    pending = null;
    run?.();
    await delivered();
  };
  // Use the registered order, leaving the automatic listeners and
  // panel off when testing just the provider adapter.
  for (const script of pageScripts(url)) {
    if (!connect && script === "src/content/page.js") continue;
    if (!panel && script === "src/content/panel.js") continue;
    window.eval(source(script.slice("src/".length)));
  }
  return { window, sent, fetched, elapse, requested };
}

describe("the ChatGPT page script", () => {
  it("reads the conversation with the page's sign-in", async () => {
    const { window, fetched } = page("https://chatgpt.com/c/c1", {
      routes: Object.fromEntries([chatgptSession, ["https://chatgpt.com/backend-api/conversation/c1", [200, { conversation_id: "c1" }]]]),
    });
    const answer = await window.polylogueProvider.fetchConversation(null);
    expect(answer.status).toBe(200);
    expect(answer.info).toMatchObject({ id: "c1", temporary: false });
    expect(JSON.parse(await answer.body.text())).toEqual({ conversation_id: "c1" });
    expect(fetched[1].init.headers).toEqual({ Authorization: "Bearer token", "ChatGPT-Account-Id": "acct" });
  });

  it("waits for the temporary page’s own request after a saved conversation", async () => {
    const { window, requested } = page("https://chatgpt.com/c/old");
    requested("https://chatgpt.com/backend-api/conversation/old");
    window.history.pushState(null, "", "/?temporary-chat=true");
    expect(await window.polylogueProvider.currentConversation()).toEqual({ id: null, temporary: true });
    requested("https://chatgpt.com/backend-api/conversation/fresh");
    expect(await window.polylogueProvider.currentConversation()).toEqual({ id: "fresh", temporary: true });
    window.history.replaceState(null, "", "/c/fresh?temporary-chat=true");
    expect(await window.polylogueProvider.currentConversation()).toEqual({ id: "fresh", temporary: true });
  });

  it("finds a temporary chat's ID in the requests the page made", async () => {
    const { window } = page("https://chatgpt.com/?temporary-chat=true", {
      resources: ["https://chatgpt.com/backend-api/conversation/tmp-1", "https://chatgpt.com/backend-api/me"],
    });
    expect(await window.polylogueProvider.currentConversation()).toEqual({ id: "tmp-1", temporary: true });
  });

  it("finds the temporary chat opened last on a page that stays open", async () => {
    const { window, requested } = page("https://chatgpt.com/?temporary-chat=true", {
      resources: ["https://chatgpt.com/backend-api/conversation/tmp-1"],
    });
    requested("https://chatgpt.com/backend-api/conversation/tmp-9");
    requested("https://files.example.test/backend-api/conversation/other");
    expect(await window.polylogueProvider.currentConversation()).toEqual({ id: "tmp-9", temporary: true });
  });

  it("finds a temporary chat's ID in the page's paged conversation read", async () => {
    const { window } = page("https://chatgpt.com/?temporary-chat=true", {
      resources: ["https://chatgpt.com/backend-api/conversations/tmp-2?num_turns=10&include_has_versions=true",
        "https://chatgpt.com/backend-api/conversations?offset=0&limit=28"],
    });
    expect(await window.polylogueProvider.currentConversation()).toEqual({ id: "tmp-2", temporary: true });
  });

  it("sees an answer being written from the composer's stop button", () => {
    const { window } = page("https://chatgpt.com/c/c1", {
      html: '<form data-composer-placement="thread"><button aria-label="Start Voice"></button></form>',
    });
    expect(window.polylogueProvider.generating()).toBe(false);
    window.document.querySelector("form").insertAdjacentHTML("beforeend", '<button aria-label="Stop answering"></button>');
    expect(window.polylogueProvider.generating()).toBe(true);
    window.close();
  });

  it("observes a fresh workspace even on consecutive empty lists", async () => {
    let account = "workspace-a";
    const { window } = page("https://chatgpt.com/", {
      routes: {
        [chatgptSession[0]]: () => [200, { accessToken: "token", account: { id: account } }],
        "https://chatgpt.com/backend-api/conversations?": [200, { items: [] }],
      },
    });
    expect((await window.polylogueProvider.list(null)).info.scope).toBe("workspace-a");
    account = "workspace-b";
    expect((await window.polylogueProvider.list(null)).info.scope).toBe("workspace-b");
  });

  it("pages through the four partitions of the conversation list", async () => {
    const { window } = page("https://chatgpt.com/", {
      routes: Object.fromEntries([chatgptSession,
        ["https://chatgpt.com/backend-api/conversations?offset=0&limit=28&order=updated&is_archived=false&is_starred=false",
          [200, { items: [{ id: "a", update_time: 1767225600 }], total: 1 }]],
        ["https://chatgpt.com/backend-api/conversations?offset=0&limit=28&order=updated&is_archived=true&is_starred=true",
          [200, { items: [], total: 0 }]],
      ]),
    });
    const first = await window.polylogueProvider.list(null);
    expect(first.info).toMatchObject({ next: "1:0", done: false, newest_first: true });
    expect(first.info.conversations).toEqual([{ id: "a", title: null, updated_at: "2026-01-01T00:00:00.000Z" }]);
    const last = await window.polylogueProvider.list("3:0");
    expect(last.info).toMatchObject({ next: null, done: true });
  });

  it("keeps listing a partition whose reply has no total until a short page", async () => {
    const full = Array.from({ length: 28 }, (_, i) => ({ id: `c${i}` }));
    const { window } = page("https://chatgpt.com/", {
      routes: Object.fromEntries([chatgptSession,
        ["https://chatgpt.com/backend-api/conversations?offset=0&limit=28&order=updated&is_archived=false&is_starred=false", [200, { items: full }]],
        ["https://chatgpt.com/backend-api/conversations?offset=28&limit=28&order=updated&is_archived=false&is_starred=false", [200, { items: [{ id: "last" }] }]],
      ]),
    });
    const first = await window.polylogueProvider.list(null);
    expect(first.info).toMatchObject({ next: "0:28", done: false });
    const second = await window.polylogueProvider.list("0:28");
    expect(second.info).toMatchObject({ next: "1:0", next_partition: "1:0", done: false });
  });

  it("reports a refused sign-in check as the refusal, and an empty one as signed out", async () => {
    const refused = page("https://chatgpt.com/c/c1", {
      routes: { "https://chatgpt.com/api/auth/session": [403, "{}"] },
    });
    expect(await refused.window.polylogueProvider.fetchConversation(null)).toEqual({ status: 403, error: "chatgpt_http_403" });
    const signedOut = page("https://chatgpt.com/c/c1", {
      routes: { "https://chatgpt.com/api/auth/session": [200, {}] },
    });
    expect(await signedOut.window.polylogueProvider.fetchConversation(null)).toEqual({ status: 401, error: "signed_out" });
  });

  it("downloads a file an answer links in the code interpreter's sandbox, and reports one gone", async () => {
    const download = "https://chatgpt.com/backend-api/conversation/c1/interpreter/download?message_id=m1&sandbox_path=%2Fmnt%2Fdata%2Freport.md";
    const { window, fetched } = page("https://chatgpt.com/c/c1", {
      routes: Object.fromEntries([chatgptSession,
        [download, [200, { download_url: "https://files.example.test/report", file_name: "report.md" }]],
        ["https://files.example.test/report", [200, "# Report", { "content-type": "text/markdown" }]],
      ]),
    });
    const file = { id: "m1:sandbox:/mnt/data/report.md", message: "m1", name: "report.md", url: "sandbox:/mnt/data/report.md" };
    const answer = await window.polylogueProvider.fetchFile(file, "c1", "acct");
    expect(answer.status).toBe(200);
    expect(answer.info).toEqual({ scope: "acct", name: "report.md", media_type: "text/markdown" });
    expect(await answer.body.text()).toBe("# Report");
    expect(fetched.map((f) => f.href)).toContain(download);
    // A sandbox that expired answers with no download.
    const gone = await window.polylogueProvider.fetchFile({ ...file, url: "sandbox:/mnt/data/old.zip" }, "c1", "acct");
    expect(gone).toEqual({ status: 404, error: "chatgpt_http_404" });
  });

  it("answers a provider's request to wait with its delay", async () => {
    const { window } = page("https://chatgpt.com/c/c1", {
      routes: { "https://chatgpt.com/api/auth/session": [429, "", { "retry-after": "30" }] },
    });
    expect(await window.polylogueProvider.fetchConversation(null)).toEqual({ status: 429, retry_after: "30" });
  });
});

describe("the Claude page script", () => {
  const org = "0b1c2d3e-0000-4000-8000-000000000001";
  const list = `https://claude.ai/api/organizations/${org}/chat_conversations`;
  const selected = { "omelette-org-settings-cache": JSON.stringify({ orgUuid: org }) };
  const open = (routes) => {
    const { window } = page("https://claude.ai/recents", { routes, storage: selected });
    return window.polylogueProvider;
  };

  it("an_unknown_selected_organization_captures_nothing", async () => {
    // The page has requested another workspace's API, but claude.ai has no
    // selected organization stored: the script must not borrow that ID.
    const other = "https://claude.ai/api/organizations/9f8e7d6c-0000-4000-8000-000000000002/chat_conversations";
    const { window, fetched } = page("https://claude.ai/chat/c1", {
      routes: { [other]: [200, [{ uuid: "theirs", name: "Not ours" }]] },
      resources: [`${other}?limit=30`],
      storage: { "omelette-org-settings-cache": JSON.stringify({ orgUuid: "not-a-uuid" }) },
    });
    const provider = window.polylogueProvider;
    expect(await provider.list(null)).toEqual({ status: 401, error: "signed_out" });
    expect(await provider.fetchConversation(null)).toEqual({ status: 401, error: "signed_out" });
    expect(fetched).toEqual([]);
  });

  it("reads the list of the organization claude.ai has selected", async () => {
    const provider = open({ [`${list}?limit=100&offset=0`]: [200, [{ uuid: "u1", name: "One", updated_at: "2026-01-01T00:00:00Z" }]] });
    expect((await provider.list(null)).info.conversations).toEqual([{ id: "u1", title: "One", updated_at: "2026-01-01T00:00:00Z" }]);
  });

  it("ends the list on an empty page, not a short one", async () => {
    const provider = open({ [`${list}?limit=100&offset=0`]: [200, [{ uuid: "u1", name: "One" }]] });
    expect((await provider.list(null)).info).toMatchObject({ next: `${org}:1`, done: false });
  });

  it("refuses a list position of a workspace the page no longer has selected", async () => {
    const provider = open({ [`${list}?limit=100&offset=100`]: [200, [{ uuid: "u2", name: "Two" }]] });
    expect((await provider.list(`${org}:100`)).info.conversations.map((c) => c.id)).toEqual(["u2"]);
    const other = "9f8e7d6c-0000-4000-8000-000000000002";
    expect(await provider.list(`${other}:100`)).toEqual({ status: 409, error: "list_position_of_another_workspace" });
    expect(await provider.list("100")).toEqual({ status: 400, error: "unknown_list_position" });
  });

  it("accounts for a file reference whose original download is not exposed", async () => {
    const provider = open({});
    const file = { file_id: "f-1", preview_url: "https://claude.ai/preview/f-1" };
    expect(await provider.fetchFile(file, "c-1")).toEqual({
      status: 422, error: "original_download_not_exposed",
    });
  });

  it("refuses a list reply that is not a list", async () => {
    const provider = open({ [`${list}?limit=100&offset=0`]: [200, { error: "x" }] });
    expect(await provider.list(null)).toEqual({ status: 422, error: "claude_list_unreadable" });
  });
});

describe("the Grok page script", () => {
  it("joins a conversation's three answers into one JSON object", async () => {
    const base = "https://grok.com/rest/app-chat/conversations/g1";
    const { window } = page("https://grok.com/c/g1", {
      routes: { [`${base}/responses`]: [200, { responses: [] }], [`${base}/response-node`]: [404, ""], [base]: [200, { conversationId: "g1" }] },
    });
    const answer = await window.polylogueProvider.fetchConversation(null);
    expect(JSON.parse(await answer.body.text())).toEqual({ conversation: { conversationId: "g1" }, responses: { responses: [] } });
  });

  it("fails a capture when the optional response nodes are refused for a reason other than being absent", async () => {
    const base = "https://grok.com/rest/app-chat/conversations/g1";
    const { window } = page("https://grok.com/c/g1", {
      routes: { [`${base}/responses`]: [200, { responses: [] }], [`${base}/response-node`]: [403, ""], [base]: [200, { conversationId: "g1" }] },
    });
    expect(await window.polylogueProvider.fetchConversation(null)).toEqual({ status: 403, error: "grok_http_403" });
  });

  it("fetches a file only from Grok's asset host", async () => {
    const { window } = page("https://grok.com/c/g1");
    expect(await window.polylogueProvider.fetchFile({ url: "\\\\attacker.example/x" })).toMatchObject({ status: 400 });
  });
});

describe("the Gemini page script", () => {
  const signedIn = `<script>window.WIZ_global_data = {"SNlM0e":"page-token","cfb2h":"build-1","FdrFJe":"-42"};</script>`;
  const calls = "https://gemini.google.com/_/BardChatUi/data/batchexecute?rpcids=";
  // A `batchexecute` reply: length-prefixed arrays, the call's answer as JSON text.
  const reply = (name, payload) => {
    const entries = JSON.stringify([["wrb.fr", name, JSON.stringify(payload), null, null, null, "generic"], ["di", 31], ["af.httprm", 30, "1", 7]]);
    const end = JSON.stringify([["e", 4, null, null, 120]]);
    return `)]}'\n\n${entries.length}\n${entries}\n${end.length}\n${end}\n`;
  };
  const turn = (n, parent) => [
    ["c_abc", `r_${n}`], parent ? ["c_abc", `r_${parent}`, `rc_${parent}`] : null,
    [[`question ${n}`], 2, null, 0, "x"], [[[`rc_${n}`, [`answer ${n}`]]], null, null, `rc_${n}`], [1767225600 + n * 60, 0],
  ];
  const row = ["c_abc", "Fixture title", null, null, null, [1767225720, 500000000]];
  const sentArgs = (init) => JSON.parse(JSON.parse(new URLSearchParams(init.body).get("f.req"))[0][0][1]);

  it("reads a conversation through the page's data calls, every page of its turns", async () => {
    const { window, fetched } = page("https://gemini.google.com/app/abc", {
      html: `<head>${signedIn}</head><body></body>`,
      routes: {
        [`${calls}hNvQHb`]: (init) => [200, sentArgs(init)[2] === "more"
          ? reply("hNvQHb", [[turn(1)], null, null, []])
          : reply("hNvQHb", [[turn(2, 1)], "more", null, []])],
        [`${calls}MaZiqc`]: [200, reply("MaZiqc", [null, null, [row]])],
      },
    });
    const answer = await window.polylogueProvider.fetchConversation(null);
    expect(answer.status).toBe(200);
    expect(answer.info).toEqual({ id: "abc", temporary: false, url: "https://gemini.google.com/app/abc" });
    expect(JSON.parse(await answer.body.text())).toEqual({ conversation: row, turns: [turn(2, 1), turn(1)] });
    const first = fetched[0];
    expect(first.href).toBe(`${calls}hNvQHb&source-path=%2Fapp%2Fabc&hl=en&rt=c&bl=build-1&f.sid=-42`);
    expect(first.init.method).toBe("POST");
    expect(new URLSearchParams(first.init.body).get("at")).toBe("page-token");
    expect(sentArgs(first.init)).toEqual(["c_abc", 100, null, 1, [1], [4, 12], null, 1]);
    expect(sentArgs(fetched[1].init)[2]).toBe("more");
  });

  it("finds older titles and reports a failed metadata page", async () => {
    for (const status of [200, 429]) {
      const { window } = page("https://gemini.google.com/app/abc", {
        html: `<head>${signedIn}</head><body></body>`,
        routes: {
          [`${calls}hNvQHb`]: [200, reply("hNvQHb", [[turn(1)], null, null, []])],
          [`${calls}MaZiqc`]: (init) => sentArgs(init)[1] === "older"
            ? [status, reply("MaZiqc", [null, null, [row]])]
            : [200, reply("MaZiqc", [null, "older", [["c_other"]]])],
        },
      });
      const result = await window.polylogueProvider.fetchConversation(null);
      expect(result.status).toBe(status);
      if (status === 200) expect(JSON.parse(await result.body.text()).conversation).toEqual(row);
    }
  });

  it("lists conversations newest first, continuing from the reply's position", async () => {
    const { window, fetched } = page("https://gemini.google.com/app", {
      html: `<head>${signedIn}</head><body></body>`,
      routes: { [`${calls}MaZiqc`]: [200, reply("MaZiqc", [null, "page-2", [row]])] },
    });
    const first = await window.polylogueProvider.list(null);
    expect(first.info).toEqual({
      conversations: [{ id: "abc", title: "Fixture title", updated_at: "2026-01-01T00:02:00.500Z" }],
      next: "page-2", done: false, newest_first: true,
    });
    await window.polylogueProvider.list("page-2");
    expect(sentArgs(fetched[1].init)).toEqual([60, "page-2", [null, null, 1, null, null, null, null, null, null, 1]]);
  });

  it("refuses a reply that holds no answer to the call", async () => {
    const { window } = page("https://gemini.google.com/app", {
      html: `<head>${signedIn}</head><body></body>`,
      routes: { [`${calls}MaZiqc`]: [200, ")]}'\n\n12\n[[\"di\",31]]\n"] },
    });
    expect(await window.polylogueProvider.list(null)).toEqual({ status: 502, error: "gemini_reply_unreadable" });
  });

  it("reads the prompts and answers the page shows when the data call is refused", async () => {
    const { window } = page("https://gemini.google.com/app/abc", {
      html: `<head>${signedIn}</head><body><nav><a href="/app/abc">Shown title</a></nav>`
        + "<user-query><div class='message-content'>question</div></user-query><model-response><message-content>answer</message-content></model-response></body>",
      routes: { [`${calls}hNvQHb`]: [403, ""] },
    });
    const answer = await window.polylogueProvider.fetchConversation(null);
    expect(answer.body).toBeUndefined();
    expect(answer.info.session).toEqual({
      provider: "gemini", provider_session_id: "abc", title: "Shown title",
      turns: [
        { provider_turn_id: null, role: "user", text: "question", ordinal: 0 },
        { provider_turn_id: null, role: "assistant", text: "answer", ordinal: 1 },
      ],
    });
  });

  it("is signed out without the page's token, and reads nothing it does not show", async () => {
    const { window, fetched } = page("https://gemini.google.com/app/abc");
    expect(await window.polylogueProvider.fetchConversation("other")).toEqual({ status: 401, error: "signed_out" });
    expect(await window.polylogueProvider.list(null)).toEqual({ status: 401, error: "signed_out" });
    expect(fetched).toEqual([]);
  });
});

describe("the shared page script", () => {
  async function exchanged(window) {
    const received = [];
    const port = { name: "polylogue", onMessage: event(), onDisconnect: event(), postMessage: (m) => received.push(m) };
    window.chrome.runtime.onConnect.fire(port);
    port.onMessage.fire({ type: "conversation" });
    await until(() => received.at(-1)?.type === "end", "the end of the answer");
    return received;
  }

  it("answers through a port with the facts, then the body in chunks", async () => {
    const { window } = page("https://claude.ai/chat/c1", { connect: true });
    const big = "x".repeat(5 * 1024 * 1024);
    window.polylogueProvider.fetchConversation = async () => ({ status: 200, info: { id: "c1" }, body: new window.Blob([big]) });
    const received = await exchanged(window);
    expect(received[0]).toEqual({ type: "facts", status: 200, info: { id: "c1" }, has_body: true });
    const chunk = received.filter((m) => m.type === "chunk");
    expect(chunk.length).toBe(20);
    expect(chunk.map((p) => Buffer.from(p.data, "base64").toString()).join("")).toBe(big);
  });

  it("distinguishes empty bodies from answers without a body", async () => {
    for (const body of [null, new Blob([]), new Response(""), new Response(null, { status: 204 })]) {
      const { window } = page("https://claude.ai/chat/c1", { connect: true });
      window.polylogueProvider.fetchConversation = async () => ({ status: 200, info: { id: "c1" }, body });
      const received = await exchanged(window);
      expect(received[0].has_body).toBe(body !== null);
      expect(received.filter((message) => message.type === "chunk")).toHaveLength(0);
      window.close();
    }
  });

  it("sends a download as appended bytes as it arrives, before it has finished", async () => {
    const { window } = page("https://claude.ai/chat/c1", { connect: true });
    const chunk = new Uint8Array(1024).fill(7);
    let release;
    const held = new Promise((resolve) => { release = resolve; });
    const stream = new ReadableStream({
      async start(controller) {
        controller.enqueue(chunk);
        await held;
        controller.enqueue(chunk);
        controller.close();
      },
    });
    window.polylogueProvider.fetchConversation = async () => ({ status: 200, info: { id: "c1" }, body: new Response(stream) });
    const received = [];
    const port = { name: "polylogue", onMessage: event(), onDisconnect: event(), postMessage: (m) => received.push(m) };
    window.chrome.runtime.onConnect.fire(port);
    port.onMessage.fire({ type: "conversation" });
    // The first bytes arrive while the rest of the download is held back.
    await until(() => received.some((m) => m.type === "chunk"), "the first chunk");
    expect(received.at(-1).type).toBe("chunk");
    release();
    await until(() => received.at(-1)?.type === "end", "the end of the answer");
    const bytes = Buffer.concat(received.filter((m) => m.type === "chunk").map((p) => Buffer.from(p.data, "base64")));
    expect(bytes.length).toBe(2 * chunk.length);
    expect(bytes.every((b) => b === 7)).toBe(true);
  });

  it("tells the background when the conversation's text changes, not when the markup does", async () => {
    const { window, sent, elapse: pause } = page("https://claude.ai/chat/c1", { connect: true,
      html: "<body><main><p>first answer</p></main><div id='menu'></div></body>",
      manualTimers: true,
    });
    await pause();
    expect(sent).toEqual([{ type: "polylogue.changed", provider: "claude-ai", reason: "opened" }]);
    // A menu opening and closing, as pages do all the time.
    window.document.getElementById("menu").append(window.document.createElement("span"));
    await pause();
    window.document.getElementById("menu").replaceChildren();
    await pause();
    expect(sent).toHaveLength(1);
    window.document.querySelector("main").append(window.document.createTextNode(" and a new turn"));
    await pause();
    expect(sent).toHaveLength(2);
    expect(sent[1].reason).toBe("changed");
  });

  it.each(["message IDs", "search and selection markers"])("captures a same-length ChatGPT edit with %s", async (layout) => {
    const url = "https://chatgpt.com/c/c1";
    const tab = { id: 1, url };
    const nativeUrl = "https://chatgpt.com/backend-api/conversation/c1";
    const tail = "z".repeat(2100);
    const snapshot = (text) => ({ conversation_id: "c1", current_node: "second", mapping: {
      first: { message: { id: "m1", author: { role: "user" }, content: { parts: [text] } } },
      second: { parent: "first", message: { id: "m2", author: { role: "assistant" }, content: { parts: [tail] } } },
    } });
    const routes = Object.fromEntries([chatgptSession, [nativeUrl, [200, snapshot("first")]]]);
    const menu = '<div role="menu" id="menu"></div>';
    const messages = layout === "message IDs"
      ? `<p id="early" data-message-id="m1">first</p><p data-message-id="m2">${tail}</p>${menu}`
      : `<div data-chatgpt-search-message-ids="m1"><div data-user-message-bubble="true"><p id="early">first</p></div></div>
         <div data-chatgpt-search-message-ids="reasoning,m2">
           <div data-chatgpt-selection-message-id="m2"><div data-dil-message-id="m2"><p>${tail}</p></div></div>${menu}
         </div>`;
    const { window, sent, fetched, elapse: settle } = page(url, {
      routes,
      html: `<main>${messages}</main>`,
      manualTimers: true,
    });
    expect(window.polylogueProvider.shownMessages()).toEqual([["m1", "first"], ["m2", tail]]);
    const stored = [];
    const chrome = fakeChrome({ tabs: [tab], operations: {
      capture: (bytes) => { stored.push(json(bytes)); return { json: { new: true } }; },
      inspect: () => ({ json: { conversation: { provider: "chatgpt", id: "c1" }, scope: "acct", files: [] } }),
      "internal conversations": () => ({ json: { daemon: "running", conversations: [{ id: "c1", state: "archived", messages: 2 }] } }),
    } });
    chrome.tabs.connect = () => {
      const [worker, contentPage] = portPair("polylogue");
      window.chrome.runtime.onConnect.fire(contentPage);
      return worker;
    };
    try {
      window.eval(source("content/page.js"));
      await settle();
      const extension = start(chrome, { indexedDB: new IDBFactory() });
      const pageMessages = window.chrome.runtime.sendMessage;
      window.chrome.runtime.sendMessage = (message) => {
        void pageMessages(message);
        return chrome.runtime.sendMessage(message, { tab, frameId: 0 });
      };
      const opened = await extension.captureTab(tab.id, "opened");
      const { problems } = await chrome.storage.local.get({ problems: [] });
      expect(opened, problems.map(({ text }) => text).join("\n")).toMatchObject({ outcome: "stored" });
      const shown = "covered page chatgpt:c1";
      const original = (await chrome.storage.local.get(shown))[shown];

      routes[nativeUrl][1] = snapshot("other");
      window.document.getElementById("early").firstChild.data = "other";
      await settle();
      expect(sent.filter((message) => message.type === "polylogue.changed").map((message) => message.reason)).toEqual(["opened", "changed"]);
      await until(() => stored.length === 2, "both native snapshots to be archived");
      // Wait for the automatic capture to publish its observed page state.
      await until(async () => (await chrome.storage.local.get(shown))[shown] !== original, "the renewed page state");

      window.document.getElementById("menu").textContent = "Rename conversation";
      await settle();
      expect(sent.filter((message) => message.type === "polylogue.changed")).toHaveLength(2);
      expect((await extension.captureTab(tab.id, "sweep")).outcome).toBe("unchanged");
      expect(fetched.filter(({ href }) => href === nativeUrl)).toHaveLength(2);
      expect(stored.map((capture) => capture.raw_provider_payload)).toEqual([snapshot("first"), snapshot("other")]);
    } finally {
      window.dispatchEvent(new window.Event("pagehide"));
      window.close();
    }
  });
});

describe("the in-page panel", () => {
  const layouts = {
    "message IDs": "<div data-message-id='m1'><p id='a'>first part</p><p id='b'>second part</p></div><div data-message-id='m2'><p id='c'>other answer</p><p id='d'>ending</p></div>",
    "search and selection markers": `<div data-chatgpt-search-message-ids="m1"><div data-user-message-bubble="true"><p id="a">first part</p><p id="b">second part</p></div></div>
      <div data-chatgpt-search-message-ids="reasoning,m2"><div data-chatgpt-selection-message-id="m2">
        <p id="c">other answer</p><div data-dil-message-id="m2"><p id="d">ending</p></div></div><p id="controls">menu controls</p></div>`,
  };

  it.each(Object.entries(layouts))("keeps a selection note on one message with %s", (_layout, messages) => {
    const { window } = page("https://chatgpt.com/c/c1", { panel: true,
      html: `<main>${messages}</main>`,
    });
    const { selectionNote } = window.polylogueTestHooks.panel;
    const select = (from, to) => {
      const range = window.document.createRange();
      range.setStart(window.document.getElementById(from).firstChild, 0);
      range.setEnd(window.document.getElementById(to).firstChild, 5);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      return selection;
    };
    const note = selectionNote(select("a", "b"), window.location.href, window.polylogueProvider);
    expect(note.source).toMatchObject({ provider: "chatgpt", conversation_id: "c1", message_id: "m1" });
    expect(note.quote).toContain("first part");
    expect(selectionNote(select("a", "b"), "https://chatgpt.com/", window.polylogueProvider)).toBeNull();
    expect(selectionNote(select("c", "d"), window.location.href, window.polylogueProvider).source.message_id).toBe("m2");
    expect(selectionNote(select("a", "c"), window.location.href, window.polylogueProvider)).toBeNull();
    if (window.document.getElementById("controls")) {
      expect(selectionNote(select("controls", "controls"), window.location.href, window.polylogueProvider)).toBeNull();
    }
    window.close();
  });

  it("keeps an unsaved note when another passage is selected", () => {
    const { window } = page("https://chatgpt.com/c/c1", { panel: true,
      html: `<main>${layouts["message IDs"]}</main>`,
    });
    const doc = window.document;
    const { mount } = window.polylogueTestHooks.panel;
    const panel = mount({ doc, runtime: { sendMessage: async () => ({}) }, provider: window.polylogueProvider });
    const select = (id) => {
      const range = doc.createRange();
      range.setStart(doc.getElementById(id).firstChild, 0);
      range.setEnd(doc.getElementById(id).firstChild, 5);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      doc.dispatchEvent(new window.Event("selectionchange"));
    };
    const body = panel.shadow.querySelector("textarea");
    const quote = panel.shadow.querySelector(".quote");
    const status = panel.shadow.querySelector('[role="status"]');
    select("a");
    expect(quote.textContent).toBe("first");
    body.value = "a note being written";
    select("c");
    expect(body.value).toBe("a note being written");
    expect(quote.textContent).toBe("first");
    expect(status.textContent).toContain("unsaved note stays");
    // With its text cleared, the next selection becomes the note's passage.
    body.value = "";
    select("c");
    expect(quote.textContent).toBe("other");
    panel.stop();
    window.close();
  });

  it.each([
    ["claude-ai", "https://claude.ai/chat/c1", (id) => `data-turn-key="${id}"`],
    ["grok", "https://grok.com/c/c1", (id) => `id="response-${id}"`],
  ])("offers a note only for one identified %s message", (provider, url, marker) => {
    const first = "11111111-2222-4333-8444-555555555555";
    const second = "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee";
    const { window } = page(url, { panel: true,
      html: `<main>
        <div ${marker(first)}><p id="a">same text</p><button id="controls">menu</button></div>
        <div ${marker(second)}><p id="b">same text</p></div>
        <div data-index="2" data-item-key="${second}:t1"><p id="missing">same text</p></div>
        <div ${marker("pending")}><p id="invalid">same text</p></div>
      </main>`,
    });
    const doc = window.document;
    const section = window.polyloguePanel.shadow.querySelector("textarea").closest("section");
    const select = (from, to = from) => {
      const selection = window.getSelection();
      selection.setBaseAndExtent(doc.getElementById(from).firstChild, 0,
        doc.getElementById(to).firstChild, doc.getElementById(to).textContent.length);
      doc.dispatchEvent(new window.Event("selectionchange"));
      return window.polylogueTestHooks.panel.selectionNote(selection, url, window.polylogueProvider);
    };
    expect(section.hidden).toBe(true);
    expect(select("a")).toMatchObject({
      quote: "same text", source: { provider, conversation_id: "c1", message_id: first, page_url: url },
    });
    expect(section.hidden).toBe(false);
    expect(select("b").source.message_id).toBe(second);
    expect(select("a", "b")).toBeNull();
    expect(section.hidden).toBe(true);
    for (const id of ["missing", "invalid", "controls"]) expect(select(id)).toBeNull();
    doc.getElementById("a").parentElement.append(doc.getElementById("b").parentElement);
    expect(select("b")).toBeNull();
    expect(section.hidden).toBe(true);
    window.close();
  });

  it("stays through a failed message, leaves a newer capture's outcome in place, and comes back when shown again", async () => {
    const { window } = page("https://chatgpt.com/c/c1", { panel: true });
    const shown = { provider: "chatgpt", conversation: "c1", host: "ok", daemon: "running", state: "archived", messages: 2, panel: true };
    const changed = event();
    window.chrome.storage = { onChanged: changed };
    let answer = async () => { throw new Error("Could not establish connection."); };
    const { mount } = window.polylogueTestHooks.panel;
    const panel = mount({ doc: window.document, runtime: { sendMessage: (message) => answer(message) }, provider: window.polylogueProvider });
    const label = () => panel.shadow.querySelector(".line").textContent;
    await until(() => label() === "The extension could not check this page", "the failed check");
    expect(panel.host.isConnected).toBe(true);

    // An answer about the page from before the capture arrives after it.
    let late;
    answer = (message) => (message.type === "polylogue.page" ? new Promise((resolve) => { late = resolve; }) : Promise.resolve(shown));
    const stale = panel.refresh();
    await panel.capture();
    expect(label()).toBe("In the archive: 2 messages");
    late({ ...shown, state: "missing", messages: null });
    await stale;
    expect(label()).toBe("In the archive: 2 messages");

    answer = async () => ({ ...shown, panel: false });
    await panel.refresh();
    expect(panel.shell.hidden).toBe(true);
    answer = async () => shown;
    changed.fire({ settings: {} });
    await until(() => !panel.shell.hidden, "the panel again");

    answer = async () => { throw new Error("Extension context invalidated."); };
    await panel.refresh();
    expect(panel.host.isConnected).toBe(false);
    window.close();
  });

  it("puts the chip above ChatGPT's Usage button, and in the corner where a provider names no place", () => {
    const { window } = page("https://chatgpt.com/c/c1", { panel: true,
      html: `<nav><button aria-label="Usage"></button><button aria-label="Open profile menu"></button></nav><main></main>`,
    });
    const doc = window.document;
    const usage = doc.querySelector('button[aria-label="Usage"]');
    Object.defineProperty(window, "innerHeight", { value: 800, configurable: true });
    usage.getBoundingClientRect = () => ({ left: 8, top: 700, width: 36, height: 36 });
    expect(window.polylogueProvider.chipPlace(doc)).toEqual({ left: 8, bottom: 108 });
    // A rail that is not laid out gives the fixed place beside where it would be.
    usage.getBoundingClientRect = () => ({ left: 0, top: 0, width: 0, height: 0 });
    expect(window.polylogueProvider.chipPlace(doc)).toEqual({ left: 8, bottom: 96 });

    const runtime = { sendMessage: async () => ({}) };
    const { mount } = window.polylogueTestHooks.panel;
    const corner = mount({ doc, runtime, provider: { ...window.polylogueProvider, chipPlace: undefined } });
    corner.render({});
    expect([corner.shell.style.right, corner.shell.style.bottom, corner.shell.classList.contains("left")]).toEqual(["16px", "16px", false]);
    corner.stop();
    const rail = mount({ doc, runtime, provider: window.polylogueProvider });
    rail.render({});
    expect([rail.shell.style.left, rail.shell.style.bottom, rail.shell.classList.contains("left")]).toEqual(["8px", "96px", true]);
    rail.stop();
    window.close();
  });

  it("anchors the chip to the laid-out Usage button outside the navigation", () => {
    const { window } = page("https://chatgpt.com/c/c1", {
      html: `<aside><nav><button aria-label="Open profile menu"></button></nav><div><button aria-label="Usage"></button></div></aside><main></main>`,
    });
    const doc = window.document;
    Object.defineProperty(window, "innerHeight", { value: 800, configurable: true });
    doc.querySelector('button[aria-label="Open profile menu"]').getBoundingClientRect = () => ({ left: 0, top: 0, width: 0, height: 0 });
    doc.querySelector('button[aria-label="Usage"]').getBoundingClientRect = () => ({ left: 12, top: 740, width: 36, height: 36 });
    expect(window.polylogueProvider.chipPlace(doc)).toEqual({ left: 12, bottom: 68 });
    window.close();
  });
});

it.each(["message IDs", "search wrappers", "ambiguous IDs"])("reads one post-click ChatGPT turn from %s", async (layout) => {
  const prompt = (id) => layout === "message IDs"
    ? `<div data-message-author-role="user" data-message-id="${id}">Same text</div>`
    : `<div data-chatgpt-search-message-ids="${id}"><div data-user-message-bubble="true">Same text</div></div>`;
  const { window, fetched } = page("https://chatgpt.com/c/c1", {
    routes: Object.fromEntries([chatgptSession]),
    html: `<main><div id="messages">${prompt("old")}</div><div contenteditable="true" id="prompt-textarea"></div>
      <button class="composer-submit-button-color">Send</button></main>`,
  });
  window.document.execCommand = (_method, _show, value) => {
    window.document.getElementById("prompt-textarea").textContent = value;
    return true;
  };
  let sends = 0;
  window.document.querySelector("button").addEventListener("click", () => {
    sends++;
    window.document.getElementById("messages").insertAdjacentHTML("beforeend",
      `<div data-message-author-role="assistant" data-message-id="echo" data-chatgpt-search-message-ids="echo">Same text</div>${prompt("new")}`
      + (layout === "ambiguous IDs" ? prompt("also-new") : ""));
  });
  try {
    const execute = window.eval(`(${chatActionInPage.toString()})`);
    const begin = window.eval(`(${attachmentInPage.toString()})`);
    const commit = window.eval(`(${submitInPage.toString()})`);
    const observe = window.eval(`(${observeInPage.toString()})`);
    begin("a", "run", "begin");
    const result = await execute({ id: "a", provider: "chatgpt", conversation: "c1", text: "Same text", submit: true }, "run", PROVIDERS.chatgpt.hosts);
    expect(result.outcome).toBe("prepared");
    expect(sends).toBe(0);
    expect(observe("a", "run")).toBeUndefined();
    await expect(commit("a", "other", null, "acct")).rejects.toThrow("chat_run_unavailable");
    const clicked = commit("a", "run", null, "acct");
    await expect(commit("a", "run", null, "acct")).rejects.toThrow("chat_run_unavailable");
    expect(await clicked).toEqual({ status: 200 });
    expect(observe("a", "other")).toBeNull();
    expect(await observe("a", "run")).toEqual(layout === "ambiguous IDs" ? null
      : { conversation: "c1", turn: "new", url: "https://chatgpt.com/c/c1", clickedAt: expect.any(Number) });
    expect(sends).toBe(1);
    expect(fetched.map(({ href }) => href)).toEqual([chatgptSession[0]]);
  } finally { window.close(); }
});

it("rejects a replaced document or changed composer before and after granting", async () => {
  const { window } = page("https://chatgpt.com/", {
    routes: Object.fromEntries([chatgptSession]),
    html: '<main><div contenteditable="true" id="prompt-textarea"></div><button class="composer-submit-button-color">Send</button></main>',
  });
  const scope = () => window.polylogueProvider.actionScope({ action: "a", generation: "run", prepared: true });
  const composer = window.document.querySelector("#prompt-textarea");
  window.document.execCommand = (_method, _show, value) => { composer.textContent = value; return true; };
  let sends = 0;
  window.document.querySelector("button").addEventListener("click", () => sends++);
  try {
    expect((await scope()).error).toBe("chat_document_changed");
    window.eval(`(${attachmentInPage.toString()})`)("a", "run", "begin");
    const execute = window.eval(`(${chatActionInPage.toString()})`);
    await execute({ id: "a", provider: "chatgpt", text: "hello", submit: true }, "run", PROVIDERS.chatgpt.hosts);
    expect((await scope()).info.scope).toBe("acct");
    composer.textContent = "another turn";
    await expect(scope()).rejects.toThrow("prepared_composer_changed");
    const commit = window.eval(`(${submitInPage.toString()})`);
    expect(await commit("a", "run", null, "acct")).toMatchObject({ status: 409, error: "prepared_composer_changed" });
    await expect(commit("a", "run", null, "acct")).rejects.toThrow("chat_run_unavailable");
    expect(sends).toBe(0);
  } finally { window.close(); }
});

it("checks fresh scope inside the one-shot document dispatch after a grant", async () => {
  let account = "acct";
  const { window } = page("https://chatgpt.com/", {
    routes: { [chatgptSession[0]]: () => [200, { accessToken: "synthetic", account: { id: account } }] },
    html: '<main><div contenteditable="true" id="prompt-textarea"></div><button class="composer-submit-button-color">Send</button></main>',
  });
  const composer = window.document.querySelector("#prompt-textarea");
  window.document.execCommand = (_method, _show, value) => { composer.textContent = value; return true; };
  let sends = 0;
  window.document.querySelector("button").addEventListener("click", () => sends++);
  try {
    window.eval(`(${attachmentInPage.toString()})`)("a", "run", "begin");
    const prepare = window.eval(`(${chatActionInPage.toString()})`);
    const commit = window.eval(`(${submitInPage.toString()})`);
    const observe = window.eval(`(${observeInPage.toString()})`);
    await prepare({ id: "a", provider: "chatgpt", text: "hello", submit: true }, "run", PROVIDERS.chatgpt.hosts);
    const scope = await window.polylogueProvider.actionScope({ action: "a", generation: "run", prepared: true });
    expect(scope.info.scope).toBe("acct");
    account = "other";
    expect(await commit("a", "run", null, scope.info.scope)).toMatchObject({ status: 409, error: "provider_scope_changed" });
    account = "acct";
    await expect(commit("a", "run", null, scope.info.scope)).rejects.toThrow("chat_run_unavailable");
    expect(await observe("a", "run")).toBeNull();
    expect(sends).toBe(0);
  } finally { window.close(); }
});

it("refuses a requested effort on an account whose model switcher has no effort menu", async () => {
  const { window } = page("https://chatgpt.com/", {
    html: "<body><div id='prompt-textarea'></div><button data-testid='model-switcher-dropdown-button'>Model</button></body>",
  });
  const execute = window.eval(`(${chatActionInPage.toString()})`);
  const result = await execute({ provider: "chatgpt", conversation: null, text: "hello", model: "X", effort: "Extended", submit: false }, "run", PROVIDERS.chatgpt.hosts);
  expect(result.ok).toBe(false);
  expect(result.detail).toContain("unsupported effort");
  window.close();
});

/** A paid composer: an effort pill opens models, each with a submenu of the model and its efforts. */
function pillComposer(window, effort = "Standard") {
  const doc = window.document;
  doc.body.innerHTML = `<main><div id="messages"></div></main>
    <form data-composer-placement="thread">
      <div contenteditable="true" role="textbox"></div>
      <button type="button" class="__composer-pill" aria-haspopup="menu">${effort}</button>
      <button type="button" aria-label="Send prompt">Send</button>
    </form>`;
  const pill = doc.querySelector(".__composer-pill");
  pill.addEventListener("click", () => {
    const open = doc.getElementById("menu");
    if (open) { open.remove(); return; }
    doc.body.insertAdjacentHTML("beforeend", '<div id="menu" role="menu"><div role="menuitem" data-has-submenu>Model X</div></div>');
    doc.querySelector("[data-has-submenu]").addEventListener("click", () => {
      const radio = (name, group) => `<div role="menuitemradio" data-group="${group}" aria-checked="${name === "Model X" || name === pill.textContent}">${name}</div>`;
      doc.getElementById("menu").insertAdjacentHTML("beforeend",
        radio("Model X", "model") + ["Standard", "Extended"].map((name) => radio(name, "effort")).join(""));
      for (const node of doc.querySelectorAll('[data-group="effort"]')) {
        node.addEventListener("click", () => {
          for (const other of doc.querySelectorAll('[data-group="effort"]')) other.setAttribute("aria-checked", "false");
          node.setAttribute("aria-checked", "true");
          pill.textContent = node.textContent;
        });
      }
    });
  });
  return pill;
}

it.each([["Standard", "Extended"], ["Extended", "Extended"]])("chooses the effort %s→%s from the pill's model submenu", async (shown, wanted) => {
  const { window } = page("https://chatgpt.com/c/c1", { routes: Object.fromEntries([chatgptSession]) });
  const pill = pillComposer(window, shown);
  const composer = window.document.querySelector('[role="textbox"]');
  window.document.execCommand = (_method, _show, value) => { composer.textContent = value; return true; };
  try {
    window.eval(`(${attachmentInPage.toString()})`)("a", "run", "begin");
    const execute = window.eval(`(${chatActionInPage.toString()})`);
    const result = await execute({ id: "a", provider: "chatgpt", conversation: "c1", text: "Synthetic turn", model: "Model X", effort: wanted, submit: false }, "run", PROVIDERS.chatgpt.hosts);
    expect(result).toMatchObject({ ok: true, outcome: "drafted", observed_model: "Model X", observed_effort: wanted });
    expect(pill.textContent).toBe(wanted);
  } finally { window.close(); }
});

it("refuses an effort the pill's model submenu does not offer", async () => {
  const { window } = page("https://chatgpt.com/c/c1", { routes: Object.fromEntries([chatgptSession]) });
  pillComposer(window);
  try {
    window.eval(`(${attachmentInPage.toString()})`)("a", "run", "begin");
    const execute = window.eval(`(${chatActionInPage.toString()})`);
    const result = await execute({ id: "a", provider: "chatgpt", conversation: "c1", text: "x", model: "Model X", effort: "Heavy", submit: false }, "run", PROVIDERS.chatgpt.hosts);
    expect(result.ok).toBe(false);
    expect(failureOutcome(result.detail).outcome).toBe("capability_mismatch");
  } finally { window.close(); }
});

/** ChatGPT's current composer: a rich-text textbox, a mode menu and a model picker. */
function currentComposer({ mode = "ChatGPT", effort = "high", checked = "Default" } = {}) {
  const item = (name) => `<div role="menuitemradio" aria-checked="${name === checked}">${name}</div>`;
  return `<main><div id="messages"></div></main>
    <button aria-label="Switch mode, current mode: ${mode}">${mode}</button>
    <form data-composer-placement="thread">
      <input type="file" accept="image/*,video/*" multiple aria-label="Attach photos or videos">
      <input type="file" multiple aria-label="Attach files">
      <div contenteditable="true" role="textbox" class="ProseMirror"></div>
      <button type="button" aria-label="Select ChatGPT model" data-selected-reasoning-effort="${effort}">Model</button>
      <button type="button" aria-label="Send prompt">Send</button>
    </form>
    <div role="menu" hidden>${item("Default")}${item("Model A")}
      <div role="menuitem" aria-haspopup="menu" aria-expanded="false">Older models</div></div>`;
}

/** Radio items choose themselves; "Older models" opens a submenu with Model B. */
function wireModelMenu(window) {
  const doc = window.document;
  doc.addEventListener("click", (event) => {
    const radio = event.target.closest?.('[role="menuitemradio"]');
    if (radio) {
      for (const other of doc.querySelectorAll('[role="menuitemradio"]')) other.setAttribute("aria-checked", "false");
      radio.setAttribute("aria-checked", "true");
    }
    const older = event.target.closest?.('[aria-haspopup="menu"]');
    if (older && older.getAttribute("aria-expanded") === "false") {
      older.setAttribute("aria-expanded", "true");
      doc.body.insertAdjacentHTML("beforeend", '<div role="menu"><div role="menuitemradio" aria-checked="false">Model B</div></div>');
    }
  });
}

describe("chat actions in ChatGPT's current composer", () => {
  const prepare = async (html, action) => {
    const { window } = page("https://chatgpt.com/c/c1", { routes: Object.fromEntries([chatgptSession]), html });
    const composer = window.document.querySelector('[role="textbox"]');
    window.document.execCommand = (_method, _show, value) => { composer.textContent = value; return true; };
    wireModelMenu(window);
    window.eval(`(${attachmentInPage.toString()})`)("a", "run", "begin");
    const execute = window.eval(`(${chatActionInPage.toString()})`);
    const result = await execute({ id: "a", provider: "chatgpt", conversation: "c1", text: "Synthetic turn", submit: false, ...action }, "run", PROVIDERS.chatgpt.hosts);
    return { window, composer, result };
  };

  it("drafts into the rich-text composer with a model from the older-models submenu", async () => {
    const { window, composer, result } = await prepare(currentComposer(), { model: "Model B", effort: "High" });
    try {
      expect(result).toMatchObject({ ok: true, outcome: "drafted", observed_model: "Model B" });
      expect(composer.textContent).toBe("Synthetic turn");
    } finally { window.close(); }
  });

  it("prepares a send through the composer's send button", async () => {
    const { window, result } = await prepare(currentComposer(), { submit: true });
    try {
      expect(result).toMatchObject({ ok: true, outcome: "prepared" });
    } finally { window.close(); }
  });

  it("gives attachments to the general file input, not the photo input", async () => {
    const { window } = page("https://chatgpt.com/c/c1", { routes: Object.fromEntries([chatgptSession]), html: currentComposer() });
    const composer = window.document.querySelector('[role="textbox"]');
    window.document.execCommand = (_method, _show, value) => { composer.textContent = value; return true; };
    const changed = [];
    for (const input of window.document.querySelectorAll('input[type="file"]')) {
      input.addEventListener("change", () => changed.push(input.getAttribute("aria-label")));
      // jsdom refuses a FileList it did not make; the page's input takes any.
      Object.defineProperty(input, "files", { set() {}, configurable: true });
    }
    window.File = File;
    window.DataTransfer = class { constructor() { this.items = { add() {} }; this.files = []; } };
    // An earlier message names the file too; only the composer's tile counts.
    window.document.getElementById("messages").insertAdjacentHTML("beforeend", "<span>notes.md</span>");
    const general = window.document.querySelector('input[aria-label="Attach files"]');
    general.addEventListener("change", () => general.insertAdjacentHTML("afterend", "<span>notes.md</span>"));
    try {
      const begin = window.eval(`(${attachmentInPage.toString()})`);
      const item = { id: "f", name: "notes.md", size: 2, media_type: "text/markdown" };
      begin("a", "run", "begin");
      begin("a", "run", "start", item);
      begin("a", "run", "append", item, 0, Buffer.from("hi").toString("base64"));
      begin("a", "run", "finish", item);
      const execute = window.eval(`(${chatActionInPage.toString()})`);
      const result = await execute({ id: "a", provider: "chatgpt", conversation: "c1", text: "Synthetic turn", attachments: [item], submit: false }, "run", PROVIDERS.chatgpt.hosts);
      expect(result).toMatchObject({ ok: true, outcome: "drafted" });
      expect(changed).toEqual(["Attach files"]);
    } finally { window.close(); }
  });

  it("does not click when the composer loses an upload that the page still names elsewhere", async () => {
    const { window } = page("https://chatgpt.com/c/c1", { routes: Object.fromEntries([chatgptSession]), html: currentComposer() });
    const doc = window.document;
    const composer = doc.querySelector('[role="textbox"]');
    doc.execCommand = (_method, _show, value) => { composer.textContent = value; return true; };
    const general = doc.querySelector('input[aria-label="Attach files"]');
    Object.defineProperty(general, "files", { set() {}, configurable: true });
    window.File = File;
    window.DataTransfer = class { constructor() { this.items = { add() {} }; this.files = []; } };
    doc.getElementById("messages").insertAdjacentHTML("beforeend", "<span>notes.md</span><span>notes.md</span>");
    general.addEventListener("change", () => general.insertAdjacentHTML("afterend", '<span id="tile">notes.md</span><span id="tile2">notes.md</span>'));
    let sends = 0;
    doc.querySelector('button[aria-label="Send prompt"]').addEventListener("click", () => sends++);
    try {
      const begin = window.eval(`(${attachmentInPage.toString()})`);
      const items = ["f1", "f2"].map((id) => ({ id, name: "notes.md", size: 2, media_type: "text/markdown" }));
      begin("a", "run", "begin");
      for (const item of items) {
        begin("a", "run", "start", item);
        begin("a", "run", "append", item, 0, Buffer.from("hi").toString("base64"));
        begin("a", "run", "finish", item);
      }
      const execute = window.eval(`(${chatActionInPage.toString()})`);
      const result = await execute({ id: "a", provider: "chatgpt", conversation: "c1", text: "Synthetic turn", attachments: items, submit: true }, "run", PROVIDERS.chatgpt.hosts);
      expect(result).toMatchObject({ ok: true, outcome: "prepared" });
      doc.getElementById("tile2").remove();
      const commit = window.eval(`(${submitInPage.toString()})`);
      expect(await commit("a", "run", null, "acct")).toMatchObject({ status: 409, error: "prepared_composer_changed" });
      expect(sends).toBe(0);
    } finally { window.close(); }
  });

  it("refuses a mode other than ChatGPT without switching it", async () => {
    const { window, result } = await prepare(currentComposer({ mode: "Codex" }), {});
    try {
      expect(result.ok).toBe(false);
      expect(result.detail).toBe("unsupported chat_surface: Switch mode, current mode: Codex");
      expect(failureOutcome(result.detail).outcome).toBe("capability_mismatch");
    } finally { window.close(); }
  });

  it("refuses an effort the picker does not have selected", async () => {
    const { window, result } = await prepare(currentComposer({ effort: "medium" }), { model: "Model A", effort: "High" });
    try {
      expect(result.ok).toBe(false);
      expect(result.detail).toContain("unsupported effort");
    } finally { window.close(); }
  });
});

it("charges each background HTTP request before fetch, including hidden authentication", async () => {
  const scheduler = new ProviderScheduler({ dailyBudget: 1, now: () => 0 });
  const { window, fetched } = page("https://chatgpt.com/c/c1", { connect: true,
    routes: { "https://chatgpt.com/api/auth/session": [200, { accessToken: "synthetic" }] },
  });
  window.chrome.runtime.sendMessage = async () => {
    try { await scheduler.authorize("chatgpt"); return { ok: true }; }
    catch (error) { return { error: error.message, until: error.until }; }
  };
  await expect(scheduler.run("chatgpt", () => window.polylogueProvider.fetchConversation("c1"), { background: true }))
    .rejects.toMatchObject({ until: 86400000 });
  expect(fetched).toHaveLength(1);
  window.close();
});

it("the content fetch wrapper stops an operation on the first retryable response", async () => {
  const scheduler = new ProviderScheduler();
  const { window, fetched } = page("https://chatgpt.com/c/c1", { connect: true,
    routes: { "https://chatgpt.com/api/auth/session": [503, "", { "retry-after": "30" }] },
  });
  window.chrome.runtime.sendMessage = async () => {
    await scheduler.authorize("chatgpt", 1); return { ok: true };
  };
  await expect(scheduler.run("chatgpt", () => window.polylogueProvider.fetchConversation("c1"), { owner: 1 }))
    .rejects.toMatchObject({ status: 503, retryAfter: "30" });
  expect(fetched).toHaveLength(1);
  window.close();
});

it("has a page script and host permission for every host of every provider it reads", () => {
  const scripted = manifest.content_scripts.flatMap((entry) => entry.matches);
  const hosts = Object.values(PROVIDERS).flatMap((site) => site.hosts.map((host) => `https://${host}/*`));
  expect([...hosts].sort()).toEqual([...scripted].sort());
  expect([...hosts].sort()).toEqual([...manifest.host_permissions].sort());
});

it.each([false, true])("checks scope again before publishing a streamed body (changed %s)", async (changed) => {
  const url = "https://chatgpt.com/c/c1";
  const bytes = "streamed".repeat(40000);
  let account = "acct";
  const { window } = page(url, { connect: true,
    routes: {
      "https://chatgpt.com/api/auth/session": () => [200, { accessToken: "synthetic", account: { id: account } }],
      "https://chatgpt.com/backend-api/conversation/c1": [200, { conversation_id: "c1", mapping: {} }],
      "https://chatgpt.com/backend-api/files/f/download": [200, { download_url: "https://files.example.test/item" }],
      "https://files.example.test/item": () => {
        if (changed) account = "another";
        return [200, bytes];
      },
    },
  });
  const chrome = fakeChrome({ tabs: [{ id: 1, url }], operations: {
    capture: () => ({ json: { new: true } }),
    inspect: () => ({ json: { conversation: { provider: "chatgpt", id: "c1" }, scope: "acct",
      files: [{ id: "f", file_id: "f", slot: { field: "/parts/0" }, size: bytes.length }] } }),
  } });
  chrome.tabs.connect = () => {
    const [worker, content] = portPair("polylogue");
    window.chrome.runtime.onConnect.fire(content);
    return worker;
  };
  try {
    const extension = start(chrome, { indexedDB: new IDBFactory() });
    const capture = await extension.capturer.capture(1, "chatgpt", { id: "c1" });
    expect(capture.outcome).toBe("stored");
    await extension.capturer.downloads();
    const files = chrome.calls.filter((call) => call.type === "file");
    expect(files).toHaveLength(changed ? 0 : 1);
    if (!changed) {
      expect(files[0].result.scope).toBe("acct");
      expect(files[0].bytes.toString()).toBe(bytes);
    }
    expect(await extension.outbox.pending("chatgpt", "c1")).toHaveLength(changed ? 1 : 0);
  } finally { window.close(); }
});

it.each([
  ["https://chatgpt.com/g/project/c/a1?view=full", "chatgpt", "a1", "https://chatgpt.com/g/project/c/a1?view=full"],
  ["https://claude.ai/chat/b2", "claude-ai", "b2", "https://claude.ai/chat/b2"],
  ["https://grok.com/c/c3", "grok", "c3", "https://grok.com/c/c3"],
  ["https://gemini.google.com/u/2/app/d4", "gemini", "d4", "https://gemini.google.com/app/d4"],
  ["https://gemini.google.com/?conversation=e5", "gemini", "e5", "https://gemini.google.com/app/e5"],
])("loads the registered scripts in order and identifies %s", async (url, name, id, captured) => {
  const { window } = page(url, { connect: true, panel: true });
  try {
    const provider = window.polylogueProvider;
    expect(provider.name).toBe(name);
    expect(await provider.currentConversation()).toEqual({ id, temporary: false });
    expect(provider.pageUrl(id)).toBe(captured);
    expect(window.chrome.runtime.onConnect.listeners).toHaveLength(1);
  } finally { window.close(); }
});

it("retries a rejected change notice without waiting for another edit", async () => {
  const { window, elapse } = page("https://claude.ai/chat/c1", {
    connect: true, manualTimers: true, html: "<body><main>answer</main></body>",
  });
  let attempts = 0;
  window.chrome.runtime.sendMessage = async () => {
    attempts += 1;
    if (attempts === 1) throw new Error("worker interrupted");
    return { ok: true };
  };
  await elapse();
  await elapse();
  await elapse();
  expect(attempts).toBe(2);
});

it("closes only newly created work tabs on load failure", async () => {
  for (const existing of [false, true]) {
    const removed = [];
    const tabs = {
      query: async () => existing ? [{ id: 8 }] : [],
      create: async () => ({ id: 9 }),
      get: async () => { throw new Error("load failed"); },
      remove: async (id) => removed.push(id),
    };
    await expect(workTab({ tabs }, "chatgpt")).rejects.toThrow("load failed");
    expect(removed).toEqual(existing ? [] : [9]);
  }
});
