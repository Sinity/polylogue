import { expect, it } from "vitest";
import { askPage } from "../src/background/tabs.js";

function chromeFrames(frames) {
  const listeners = new Set();
  return { runtime: {}, tabs: { connect: () => ({
    onMessage: { addListener: (fn) => listeners.add(fn), removeListener: (fn) => listeners.delete(fn) },
    onDisconnect: { addListener: () => {}, removeListener: () => {} },
    disconnect: () => {},
    postMessage: () => queueMicrotask(() => { for (const frame of frames) for (const fn of listeners) fn(frame); }),
  }) } };
}

it.each([
  [{ type: "end" }],
  [{ type: "facts", status: 200, has_body: true }, { type: "chunk", data: Buffer.alloc(256 * 1024 + 1).toString("base64") }],
  [{ type: "facts", status: 200, has_body: true }, { type: "chunk", data: "!" }],
  [{ type: "chunk", data: "eA==" }],
  [{ type: "facts", status: 200, has_body: false }, { type: "chunk", data: "eA==" }],
  [{ type: "facts", status: 200, has_body: true }, { type: "facts", status: 200, has_body: true }],
].map((frames) => [frames]))("refuses out-of-phase page replies", async (frames) => {
  await expect(askPage(chromeFrames(frames), 1, { type: "conversation" })).rejects.toMatchObject({ code: "invalid_page_reply" });
});

it("closes the native upload when the page leaves before the first file grant", async () => {
  let leave;
  let receive;
  const port = {
    onMessage: { addListener: (fn) => { receive = fn; }, removeListener: () => {} },
    onDisconnect: { addListener: (fn) => { leave = fn; }, removeListener: () => {} },
    disconnect: () => {},
    postMessage: () => receive({ type: "facts", status: 200, has_body: true }),
  };
  let closed = 0;
  let rejectStart;
  const stream = {
    start: () => new Promise((_, reject) => { rejectStart = reject; queueMicrotask(leave); }),
    close: () => { closed++; rejectStart(new Error("host_stopped")); },
  };
  const chrome = { tabs: { connect: () => port }, runtime: {} };
  await expect(askPage(chrome, 1, { type: "file" }, () => stream)).rejects.toMatchObject({ code: "page_closed" });
  expect(closed).toBe(1);
});
