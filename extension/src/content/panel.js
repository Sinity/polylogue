// The in-page panel: a small button at the page's corner that shows whether
// this conversation is in the archive, captures it on request, and saves a
// selected passage as a note. Alt+P opens it. It lives in a closed shadow
// root and acts only on real clicks and key presses, because page scripts
// share the document and can fire synthetic events.
(function (root) {
  const HOST_ID = "polylogue-panel";
  const REFRESH_MS = 15_000;

  // A selection inside one message, with what identifies that message. The
  // provider's script says which message a place in its page belongs to; a
  // page that names none has no `messageAt`.
  function selectionNote(selection, url, provider) {
    const quote = String(selection?.toString?.() || "");
    if (!quote.trim() || !provider?.messageAt || selection.rangeCount !== 1) return null;
    const conversation = provider.conversationId(url);
    if (!conversation) return null;
    const { messageAt } = provider;
    const message = messageAt(selection.anchorNode);
    if (!message?.id || message.element !== messageAt(selection.focusNode)?.element) return null;
    return {
      quote,
      source: {
        provider: provider.name,
        conversation_id: conversation,
        message_id: message.id,
        page_url: url,
        selected_at: new Date().toISOString(),
      },
    };
  }

  const CSS = `
    :host { all: initial; color-scheme: light dark; }
    *, *::before, *::after { box-sizing: border-box; }
    .root { --bg: #fff; --panel: #f5f7f8; --ink: #172026; --muted: #5f6b76; --line: #d7dde2;
      --accent: #325d8f; --on-accent: #fff; --ok: #14764e; --warn: #9a5b00; --bad: #ad2f2f; --neutral: #64748b;
      position: fixed; right: 16px; bottom: 16px; z-index: 2147483646; pointer-events: none;
      display: flex; flex-direction: column; align-items: flex-end;
      font: 14px/1.45 system-ui, sans-serif; color: var(--ink); }
    .root[hidden] { display: none; }
    .root.left { align-items: flex-start; }
    button, textarea { font: inherit; }
    .chip { pointer-events: auto; position: relative; display: grid; place-items: center;
      width: 36px; height: 36px; padding: 0; border: 1px solid var(--line); border-radius: 999px;
      color: var(--ink); background: var(--bg); box-shadow: 0 4px 14px rgba(0,0,0,.18); cursor: pointer; }
    .chip .dot { position: absolute; right: 1px; top: 1px; box-shadow: 0 0 0 2px var(--bg); }
    .mark { display: grid; place-items: center; width: 22px; height: 22px; border-radius: 6px;
      color: var(--on-accent); background: var(--accent); font-weight: 700; }
    .dot { width: 9px; height: 9px; border-radius: 999px; background: var(--neutral); }
    .dot.ok { background: var(--ok); } .dot.warn { background: var(--warn); } .dot.bad { background: var(--bad); }
    .panel { pointer-events: auto; width: min(340px, calc(100vw - 24px)); max-height: calc(100vh - var(--below, 16px) - 68px);
      margin-bottom: 10px; overflow: auto; border: 1px solid var(--line); border-radius: 12px;
      background: var(--bg); box-shadow: 0 18px 54px rgba(0,0,0,.24); }
    .panel[hidden] { display: none; }
    section { display: grid; gap: 8px; padding: 12px 14px; border-bottom: 1px solid var(--line); }
    section[hidden] { display: none; }
    section:last-child { border-bottom: 0; }
    h2, h3, p { margin: 0; } h2 { font-size: 15px; }
    h3 { font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: .04em; }
    .line { display: flex; align-items: center; gap: 8px; font-weight: 650; }
    .meta { color: var(--muted); font-size: 12px; overflow-wrap: anywhere; }
    .quote { max-height: 96px; overflow: auto; padding: 8px; border-left: 3px solid var(--accent);
      background: var(--panel); white-space: pre-wrap; }
    textarea { width: 100%; border: 1px solid var(--line); border-radius: 8px; padding: 8px; color: var(--ink); background: var(--bg); }
    .buttons { display: flex; gap: 8px; flex-wrap: wrap; }
    .buttons button { min-height: 34px; padding: 6px 10px; border: 1px solid var(--line); border-radius: 8px;
      color: var(--ink); background: var(--panel); cursor: pointer; }
    .buttons button.primary { color: var(--on-accent); background: var(--accent); border-color: var(--accent); }
    .buttons button:disabled { opacity: .5; cursor: not-allowed; }
    @media (prefers-color-scheme: dark) { .root { --bg: #17191c; --panel: #22262a; --ink: #f2f4f5;
      --muted: #aab2b9; --line: #3a4148; --accent: #78a6d8; --on-accent: #17191c; --ok: #3aa979; --warn: #c68a2c; --bad: #d66565; } }
  `;

  function element(doc, tag, className, text) {
    const node = doc.createElement(tag);
    if (className) node.className = className;
    if (text) node.textContent = text;
    return node;
  }

  function mount({ doc = root.document, runtime = root.chrome?.runtime, provider = root.polylogueProvider } = {}) {
    if (!doc?.documentElement || !runtime?.sendMessage || !provider) return null;
    // One left by the extension's earlier version answers nothing any more.
    doc.getElementById(HOST_ID)?.remove();
    const host = doc.createElement("div");
    host.id = HOST_ID;
    host.style.cssText = "all:initial;position:fixed;right:0;bottom:0;width:0;height:0;overflow:visible;z-index:2147483646;";
    const shadow = host.attachShadow({ mode: "closed" });
    const style = doc.createElement("style");
    style.textContent = CSS;
    const shell = element(doc, "div", "root");
    shell.hidden = true;

    const panel = element(doc, "div", "panel");
    panel.setAttribute("role", "dialog");
    panel.setAttribute("aria-label", "Polylogue");
    panel.tabIndex = -1;
    panel.hidden = true;
    const head = element(doc, "section");
    head.append(element(doc, "h2", "", "Polylogue"));
    const line = element(doc, "div", "line");
    const dot = element(doc, "span", "dot");
    const label = element(doc, "span", "", "Checking…");
    line.append(dot, label);
    const detail = element(doc, "p", "meta");
    const pageButtons = element(doc, "div", "buttons");
    const captureButton = element(doc, "button", "primary", "Capture now");
    const hideButton = element(doc, "button", "", "Hide on this site");
    pageButtons.append(captureButton, hideButton);
    head.append(line, detail, pageButtons);

    const noteSection = element(doc, "section");
    noteSection.append(element(doc, "h3", "", "Note on a selected passage"));
    const quote = element(doc, "div", "quote");
    const body = doc.createElement("textarea");
    body.rows = 4;
    body.setAttribute("aria-label", "Note");
    const noteButtons = element(doc, "div", "buttons");
    const saveButton = element(doc, "button", "primary", "Save note");
    const openNote = element(doc, "button", "", "Open saved note");
    const openMessage = element(doc, "button", "", "Message and notes");
    openNote.hidden = openMessage.hidden = true;
    noteButtons.append(saveButton, openNote, openMessage);
    const noteStatus = element(doc, "p", "meta");
    noteStatus.setAttribute("role", "status");
    noteSection.append(quote, body, noteButtons, noteStatus);
    noteSection.hidden = true;
    panel.append(head, noteSection);

    const chip = element(doc, "button", "chip");
    chip.setAttribute("aria-label", "Open Polylogue");
    const chipDot = element(doc, "span", "dot");
    chip.append(element(doc, "span", "mark", "P"), chipDot);
    shell.append(panel, chip);
    shadow.append(style, shell);
    doc.documentElement.appendChild(host);

    let stopped = false;
    let note = null;
    let draft = null;
    // The note and text last saved, so a saved note gives way to a new
    // selection and an unsaved one does not.
    let saved = null;
    let saving = false;
    let timer = null;
    // The newest request for the page's state; an older answer is not shown.
    let asked = 0;
    let capturing = false;
    let last = null;

    // Where the chip sits: a provider names a place clear of its page's own
    // controls (its composer, its account buttons); without one, the corner.
    function place() {
      const at = provider.chipPlace?.(doc) || { right: 16, bottom: 16 };
      shell.classList.toggle("left", at.left !== undefined);
      shell.style.left = at.left === undefined ? "auto" : `${at.left}px`;
      shell.style.right = at.right === undefined ? "auto" : `${at.right}px`;
      shell.style.bottom = `${at.bottom}px`;
      shell.style.setProperty("--below", `${at.bottom}px`);
    }

    function render(page) {
      // Hidden by a setting, which can bring it back on the open page.
      if (page?.panel === false) {
        shell.hidden = true;
        poll(false);
        return;
      }
      poll(true);
      place();
      last = page?.last;
      const said = root.polylogueWording.conversation(page);
      label.textContent = said.label;
      detail.textContent = said.detail;
      dot.className = `dot ${said.tone}`;
      chipDot.className = `dot ${said.tone}`;
      chip.setAttribute("aria-label", `Open Polylogue: ${said.label}`);
      captureButton.disabled = !root.polylogueCaptureState.canCapture(page);
      shell.hidden = false;
    }

    function poll(on) {
      if (on === (timer !== null)) return;
      if (!on) root.clearInterval(timer);
      timer = on ? root.setInterval(refresh, REFRESH_MS) : null;
    }

    async function ask(type) {
      const turn = asked += 1;
      const page = await runtime.sendMessage({ type }).catch((error) => {
        // After an extension reload this script belongs to no extension.
        if (/context invalidated/i.test(error?.message || "")) stop();
        return { error: String(error?.message || error) };
      });
      if (!stopped && turn === asked) render(page);
    }

    async function refresh() {
      if (!stopped && !capturing) await ask("polylogue.page");
    }

    async function capture() {
      if (capturing) return;
      capturing = true;
      render({ capturing, last });
      try { await ask("polylogue.capture"); } finally { capturing = false; }
    }

    // A setting changed, here or in the popup.
    function settingsChanged(changes) {
      if (changes.settings) void refresh();
    }

    function unsaved() {
      return note !== null && body.value.trim() !== "" && JSON.stringify([note, body.value]) !== saved;
    }

    function updateSelection() {
      if (saving || shadow.activeElement === body) return;
      const selection = root.getSelection?.();
      const next = selectionNote(selection, root.location.href, provider);
      if (!next) {
        // Opening the panel can collapse the selection. Only a new passage
        // can displace an empty draft, never a draft being written.
        if (selection && !selection.isCollapsed && !unsaved()) {
          note = null;
          noteSection.hidden = true;
        }
        return;
      }
      // Selecting another passage never discards a note being written.
      if (unsaved()) {
        if (next.quote !== note.quote || next.source.message_id !== note.source.message_id) {
          noteStatus.textContent = "Your unsaved note stays on the passage above. Save it, or clear its text to note the new selection.";
        }
        return;
      }
      if (note && next.quote === note.quote && next.source.message_id === note.source.message_id
          && next.source.page_url === note.source.page_url) return;
      openNote.hidden = openMessage.hidden = true;
      note = next;
      draft = null;
      quote.textContent = next.quote;
      body.value = "";
      noteSection.hidden = false;
      noteStatus.textContent = "";
    }

    async function save() {
      if (!note || saving) return;
      if (!body.value.trim()) {
        noteStatus.textContent = "Write the note first.";
        return;
      }
      const content = JSON.stringify([note, body.value]);
      // Retrying the same draft reuses its ID, so it is never saved twice.
      if (draft?.content !== content) {
        draft = { content, request_id: root.crypto.randomUUID() };
      }
      saving = true;
      saveButton.disabled = true;
      openNote.hidden = openMessage.hidden = true;
      noteStatus.textContent = "Saving…";
      try {
        const answer = await runtime.sendMessage({
          type: "polylogue.note",
          note: { request_id: draft.request_id, body: body.value, quote: note.quote, source: note.source },
        });
        if (answer?.note?.id !== draft.request_id) throw new Error(answer?.error || "no answer");
        saved = content;
        noteStatus.textContent = "Note saved.";
        openNote.hidden = openMessage.hidden = false;
      } catch (error) {
        noteStatus.textContent = `Not saved (${String(error?.message || error)}). Save again to retry.`;
      } finally {
        saving = false;
        saveButton.disabled = false;
      }
    }

    function open() {
      if (shell.hidden) return;
      panel.hidden = false;
      panel.focus();
      void refresh();
    }

    function close() {
      const focused = panel.contains(shadow.activeElement);
      panel.hidden = true;
      if (focused) chip.focus();
    }

    function stop() {
      if (stopped) return;
      stopped = true;
      poll(false);
      root.chrome?.storage?.onChanged.removeListener(settingsChanged);
      doc.removeEventListener("selectionchange", updateSelection);
      doc.removeEventListener("keydown", toggle);
      root.removeEventListener("resize", place);
      host.remove();
    }

    function toggle(event) {
      if (!event.isTrusted || !event.altKey || String(event.key).toLowerCase() !== "p") return;
      event.preventDefault();
      if (panel.hidden) open(); else close();
    }

    const onClick = (handler) => (event) => { if (event.isTrusted) handler(); };
    chip.addEventListener("click", onClick(() => (panel.hidden ? open() : close())));
    captureButton.addEventListener("click", onClick(capture));
    hideButton.addEventListener("click", onClick(() => runtime.sendMessage({ type: "polylogue.hide-panel" })
      .then(refresh, (error) => render({ error: String(error?.message || error) }))));
    saveButton.addEventListener("click", onClick(save));
    for (const [button, target] of [[openNote, "note"], [openMessage, "message"]]) {
      button.addEventListener("click", onClick(async () => {
        const selected = draft;
        try {
          const answer = await runtime.sendMessage({
            type: "polylogue.open-note", source: note.source, id: selected.request_id, target,
          });
          if (!answer?.ok) throw new Error(answer?.message || answer?.error || "no answer");
          if (selected === draft) noteStatus.textContent = "Note saved.";
        } catch (error) {
          if (selected === draft) noteStatus.textContent = `Note saved. Could not open the reader: ${error.message}`;
        }
      }));
    }
    shadow.addEventListener("keydown", (event) => {
      if (event.isTrusted && event.key === "Escape") close();
    });
    doc.addEventListener("selectionchange", updateSelection);
    doc.addEventListener("keydown", toggle);
    root.addEventListener("resize", place);
    root.chrome?.storage?.onChanged.addListener(settingsChanged);
    poll(true);
    void refresh();
    return { host, shadow, shell, refresh, capture, stop, open, close, render };
  }

  root.polylogueTestHooks = { ...root.polylogueTestHooks, panel: { mount, selectionNote } };
  // The scripts can be added to a page that already runs them.
  if (root.top === root.self && !root.polyloguePanel) root.polyloguePanel = mount();
})(globalThis);
