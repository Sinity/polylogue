// Fragment navigation leaves the originating search and its exact page in
// browser history. Match recorded identities only, never archived text.
function focusPassage() {
  const identity = new URLSearchParams(location.hash.slice(1)).get("focus");
  document.querySelector(".read-item[data-match]")?.removeAttribute("data-match");
  if (!identity) return;
  const items = document.querySelectorAll(".read-item[data-reference]");
  const matched = [...items].find(item => item.dataset.reference === identity);
  if (!matched) return;
  matched.setAttribute("data-match", "");
  matched.focus({preventScroll:true});
  matched.scrollIntoView({block:"center"});
}
focusPassage();
window.addEventListener("hashchange", focusPassage);

// Only the daemon renders archive data. A sign-in redirect or JSON response
// must never replace a panel with an unrelated page.
async function fragment(name) {
  const response = await fetch(location.href, {headers: {"X-Polylogue-Panel": name}});
  if (response.redirected) throw new Error("Sign in again with polylogue web.");
  if (response.headers.get("X-Polylogue-Panel") !== "ready")
    throw new Error(`Could not load ${name} (HTTP ${response.status}). Reload to retry.`);
  const template = document.createElement("template");
  template.innerHTML = await response.text();
  return template.content;
}

async function load(panel) {
  try {
    const content = await fragment(panel.dataset.panel);
    const overview = content.querySelector("template");
    if (overview) {
      document.querySelector("#overview").replaceChildren(overview.content);
      overview.remove();
    }
    panel.replaceWith(content);
  } catch (error) {
    panel.removeAttribute("aria-busy");
    panel.textContent = error.message;
  }
}

for (const panel of document.querySelectorAll("[data-panel]")) load(panel);

const notice = document.querySelector("#decision");
if (notice) {
  let sending = false;
  let revision = 0;
  async function refresh(name, generation) {
    const held = document.getElementById(name);
    if (!held) return;
    const content = await fragment(name);
    if (generation !== revision || sending) return;
    const focus = document.activeElement;
    // A background failure must not discard an operator's draft.
    if (content.querySelector('[role="alert"]') && held.querySelector("form"))
      throw new Error(content.querySelector('[role="alert"]').textContent);
    // Keep an active editor and its exact request identity across refreshes.
    for (const form of held.querySelectorAll("form")) {
      const current = [...content.querySelectorAll("form")].find(next =>
        next.elements.id.value === form.elements.id.value);
      if (current) current.replaceWith(form);
    }
    held.replaceWith(content);
    if (focus?.isConnected && document.activeElement !== focus)
      focus.focus({preventScroll:true});
  }
  async function update() {
    const generation = ++revision;
    await Promise.all(["held", "permissions"].map(name => refresh(name, generation)));
  }
  // Typing a reason never chooses the first decision implicitly.
  document.addEventListener("keydown", event => {
    if (event.key === "Enter" && event.target.matches('form[data-answer] input'))
      event.preventDefault();
  });
  document.addEventListener("submit", async event => {
    const form = event.target;
    if (!form.matches("form[data-answer]")) return;
    event.preventDefault();
    if (sending || !event.submitter) return;
    const body = Object.fromEntries(new FormData(form));
    if (event.submitter.name === "value") body.value = event.submitter.value;
    sending = true;
    ++revision;
    const payload = body.target ? {
      request_id: body.request_id, references: ["session:" + body.target],
      steps: [{verb:"answer", value:body.value, pending:body.id, reason:body.reason}]
    } : body;
    const controls = [...form.elements];
    controls.forEach(control => control.disabled = true);
    notice.textContent = "Sending answer…";
    try {
      const response = await fetch(form.action, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload)});
      const answer = await response.json();
      notice.textContent = response.ok && !answer.error ? "Answer recorded." :
        [answer.error?.message || `Decision failed (HTTP ${response.status}).`, answer.error?.hint].filter(Boolean).join(" ");
    } catch {
      notice.textContent = "The decision could not be confirmed. Check the request before retrying.";
    } finally {
      sending = false;
      controls.forEach(control => control.disabled = false);
    }
    try { await update(); } catch (error) { notice.textContent += " " + error.message; }
  });
  async function follow() {
    if (!document.hidden && !sending) {
      try { await update(); } catch (error) { notice.textContent = error.message; }
    }
    setTimeout(follow, 5000);
  }
  setTimeout(follow, 5000);
}

// A small lexer for declared fences. Never infer a language from private text.
const languages = {
  rust: "as async await break const continue crate else enum false fn for if impl in let loop match mod move mut pub ref return self struct trait true type unsafe use where while",
  javascript: "async await break case catch class const continue default else export false for from function if import in let new null of return this throw true try undefined var while",
  python: "and as async await break class continue def elif else except False for from if import in is lambda None not or pass raise return True try while with yield",
  json: "true false null"
};
for (const code of document.querySelectorAll("pre code[class*='language-']")) {
  const declared = [...code.classList].find(name => name.startsWith("language-"))?.slice(9).toLowerCase();
  const language = new Map([["js","javascript"],["rs","rust"],["py","python"]]).get(declared) || declared;
  if (!Object.hasOwn(languages, language) || code.children.length) continue;
  const words = new Set(languages[language].split(" "));
  const pattern = /(?<string>"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')|(?<comment>\/\/[^\n]*|#[^\n]*)|(?<number>\b\d+(?:\.\d+)?\b)|(?<keyword>\b[a-zA-Z_]\w*\b)/g;
  const text = code.textContent;
  const result = document.createDocumentFragment();
  let end = 0;
  for (const match of text.matchAll(pattern)) {
    const token = match[0];
    const kind = Object.keys(match.groups).find(key => match.groups[key] !== undefined);
    if (kind === "keyword" && !words.has(token)) continue;
    if (kind === "comment" && (language === "json" || token.startsWith("#") !== (language === "python"))) continue;
    const span = document.createElement("span");
    span.className = "syntax-" + kind;
    span.textContent = token;
    result.append(text.slice(end, match.index), span);
    end = match.index + token.length;
  }
  result.append(text.slice(end));
  code.replaceChildren(result);
}
