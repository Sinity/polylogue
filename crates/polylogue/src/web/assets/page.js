// The selected statement of a page view. The server draws every state; this
// moves the selection without another request and keeps the address and the
// links to other looks on it.

/** `href` with `id` selected, as a path of this site. */
export function selecting(href, id, base = "http://reader.invalid/") {
  const url = new URL(href, base);
  url.searchParams.set("selected", id);
  url.hash = encodeURIComponent(id);
  return url.pathname + url.search + url.hash;
}

/** What the reply to `set` says, in one line; `back` when it restored the look before. */
export function outcome(ok, answer, back = false) {
  if (ok && !answer?.error) return back ? "Every page opens as it did before." : "Every page now opens this way.";
  const failure = answer?.error;
  return [failure?.message || "The setting could not be saved.", failure?.hint].filter(Boolean).join(" ");
}

export function start(page, { location, history, fetch, crypto }) {
  const all = selector => [...page.querySelectorAll(selector)];
  const mark = (element, on) => on ? element.setAttribute("aria-current", "true") : element.removeAttribute("aria-current");
  let selected = page.querySelector("[data-statement][aria-current]")?.dataset.statement;

  function select(id) {
    if (!id || id === selected) return;
    selected = id;
    for (const element of all("[data-statement]")) mark(element, element.dataset.statement === id);
    for (const element of all(".strip .mark")) mark(element, element.dataset.selects === id);
    for (const pane of all("[data-pane]")) pane.hidden = pane.dataset.pane !== id;
    for (const link of all("a[data-keeps-selection]"))
      link.setAttribute("href", selecting(link.getAttribute("href"), id, location.href));
    history.replaceState(history.state, "", selecting(location.href, id, location.href));
  }

  page.addEventListener("focusin", event => {
    select(event.target.closest("[data-row][data-statement]")?.dataset.statement);
  });
  page.addEventListener("click", event => {
    const link = event.target.closest("a");
    if (!link || event.defaultPrevented || event.button || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    const id = link.dataset.selects || (link.matches(".permalink") && link.closest("[data-statement]")?.dataset.statement);
    if (id) {
      event.preventDefault();
      select(id);
      const shown = page.ownerDocument.getElementById(id);
      // In the list beside its evidence, the pane is already in view on a
      // wide screen; elsewhere the statement is brought into view.
      shown?.scrollIntoView({ block: "nearest" });
      return;
    }
    const target = link.getAttribute("href");
    if (target?.startsWith("#")) {
      const cited = page.ownerDocument.getElementById(decodeURIComponent(target.slice(1)));
      const folded = cited?.closest("details");
      if (folded) folded.open = true;
    }
  });
  page.addEventListener("submit", async event => {
    const form = event.target.closest("form[data-usual-look]");
    if (!form) return;
    event.preventDefault();
    const said = form.querySelector("output");
    const button = form.querySelector("button");
    // The same button takes back what it just saved.
    const back = form.dataset.saved === "true";
    button.disabled = true;
    said.textContent = "Saving…";
    try {
      const response = await fetch("/api/v1/set", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ operation: "set", request_id: crypto.randomUUID(), arguments: { key: "page.look", value: back ? form.dataset.formerLook : form.dataset.usualLook } })
      });
      const answer = await response.json();
      said.textContent = outcome(response.ok, answer, back);
      if (response.ok && !answer.error) {
        form.dataset.saved = String(!back);
        button.textContent = back ? "Open every page this way" : "Undo";
      }
    } catch {
      said.textContent = "The daemon could not be reached. Nothing is known to be saved.";
    }
    button.disabled = false;
  });
  return { select };
}

if (typeof document !== "undefined") {
  const page = document.querySelector(".page-view");
  if (page) start(page, { location, history, fetch: (...request) => fetch(...request), crypto });
}
