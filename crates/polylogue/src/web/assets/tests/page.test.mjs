import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
const source = await readFile(new URL("../page.js", import.meta.url), "utf8");
const { outcome, selecting, start } = await import("data:text/javascript;base64," + Buffer.from(source).toString("base64"));

test("a link keeps its look and page and takes the selection", () => {
  assert.equal(
    selecting("/page/morrow%2Fflaky-ci?arrange=timeline&selected=n1#n1", "n2-1.1"),
    "/page/morrow%2Fflaky-ci?arrange=timeline&selected=n2-1.1#n2-1.1"
  );
  assert.equal(selecting("/page/plan", "n1", "http://127.0.0.1:8765/page/plan?arrange=split"), "/page/plan?selected=n1#n1");
});
test("a refused setting says why and never claims to be saved", () => {
  assert.match(outcome(true, { outcome: "ok" }), /now opens this way/);
  assert.equal(
    outcome(false, { error: { message: "The archive takes no writes now.", hint: "Try again later." } }),
    "The archive takes no writes now. Try again later."
  );
  assert.equal(outcome(false, null), "The setting could not be saved.");
});
test("the button that saves the usual look takes it back", async () => {
  const button = { disabled: false, textContent: "Open every page this way" };
  const said = { textContent: "" };
  const form = {
    dataset: { usualLook: "arrange=split", formerLook: "arrange=themes" },
    querySelector: selector => selector === "button" ? button : said
  };
  const heard = {}, sent = [];
  let works = true;
  start(
    { querySelector: () => null, querySelectorAll: () => [], addEventListener: (name, act) => { heard[name] = act; } },
    { fetch: async (_, request) => {
      sent.push(JSON.parse(request.body).arguments);
      return { ok: works, json: async () => works ? {} : { error: { message: "No writes now." } } };
    }, crypto: { randomUUID: () => "id" } }
  );
  const press = () => heard.submit({ target: { closest: () => form }, preventDefault() {} });
  await press();
  assert.equal(button.textContent, "Undo");
  works = false;
  await press();
  assert.equal(said.textContent, "No writes now.");
  assert.equal(button.textContent, "Undo");
  works = true;
  await press();
  assert.equal(said.textContent, "Every page opens as it did before.");
  assert.equal(button.textContent, "Open every page this way");
  assert.deepEqual(sent.map(one => one.value), ["arrange=split", "arrange=themes", "arrange=themes"]);
});
