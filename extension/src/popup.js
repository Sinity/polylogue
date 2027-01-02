// The popup: what Polylogue holds of this page, what waits, and the few
// choices the operator makes here. Everything shown comes from the
// background's popup and list answers.
(function () {
  const words = globalThis.polylogueWording;
  const $ = (id) => document.getElementById(id);
  const PROBLEMS_SHOWN = 5;
  const REFRESH_MS = 5000;
  let tabId = null;
  let page = null;
  // The newest request for the page's state; an older answer is not shown.
  let asked = 0;
  let capturing = false;

  /** The background's answer; one that failed is thrown with its reason. */
  async function ask(message) {
    const answer = await chrome.runtime.sendMessage(message);
    if (!answer || answer.error) throw new Error(answer?.message || answer?.error || "no answer");
    return answer;
  }

  // Lists with buttons are drawn again only when their rows change, so a
  // refresh takes neither the focus nor an answer's error away.
  const drawn = {};
  const reading = new Set();
  function draw(id, data, render) {
    const key = JSON.stringify(data);
    if (drawn[id] === key) return;
    drawn[id] = key;
    const nodes = render();
    $(`${id}-section`).hidden = nodes.length === 0;
    $(id).replaceChildren(...nodes);
  }

  /** Runs a button's work once at a time and says under it why it failed. */
  function onClick(button, status, work) {
    button.addEventListener("click", async () => {
      button.disabled = true;
      status.textContent = "";
      try { await work(); }
      catch (error) { status.textContent = String(error?.message || error); }
      finally { button.disabled = false; }
    });
  }

  function statusLine() {
    const p = document.createElement("p");
    p.className = "meta";
    p.setAttribute("role", "status");
    return p;
  }

  function setDot(id, tone) {
    $(id).className = `dot ${tone}`;
  }

  function item(...lines) {
    const li = document.createElement("li");
    lines.forEach((text, i) => {
      const p = document.createElement(i ? "p" : "span");
      if (i) p.className = "meta";
      p.textContent = text;
      li.append(p);
    });
    return li;
  }

  function showPolylogue(state) {
    const { status } = state;
    let tone = "ok";
    let label = "Running";
    let detail = "";
    if (status.host === "missing") {
      tone = "bad";
      label = "Not installed for this browser";
      detail = "Run: polylogue install chrome";
    } else if (status.host !== "ok") {
      tone = "bad";
      label = "Polylogue did not answer";
      detail = status.host_reason || "";
    } else if (status.daemon !== "running") {
      tone = "warn";
      label = "The daemon did not answer";
      detail = `Captures are still stored. ${status.daemon_reason || "It is stopped or busy."}`;
    } else if (status.chat_actions) {
      detail = "Chat actions are on.";
    }
    setDot("polylogue-dot", tone);
    $("polylogue-state").textContent = label;
    $("polylogue-detail").textContent = detail;
    $("waiting").hidden = state.waiting === 0;
    $("waiting").textContent = `${state.waiting} capture${state.waiting === 1 ? "" : "s"} waiting to be stored.`;
  }

  function showPage(answer) {
    page = answer;
    const said = words.conversation(page);
    setDot("page-dot", said.tone);
    $("page-state").textContent = said.label;
    $("page-heading").textContent = page?.title || "This page";
    $("page-detail").textContent = [page?.session && `session:${page.session}`, said.detail].filter(Boolean).join(" · ");
    $("capture").disabled = !globalThis.polylogueCaptureState.canCapture(page);
    $("reader").disabled = !globalThis.polylogueCaptureState.inArchive(said.state);
    $("show-site").hidden = !page?.hidden_site;
  }

  // Later pages are snapshots. Fetch only the requested page, never a
  // whole history, and don't replace it during a first-page refresh.
  function showList(id, list, later = false) {
    draw(id, [list, later], () => listItems(id, list, later));
  }

  function listItems(id, { rows, error, partial, reasons, next }, later) {
    const nodes = [];
    if (error) nodes.push(item("Could not be listed", error));
    if (partial) nodes.push(item("Partial list", ...reasons));
    if (later) nodes.push(item("Earlier results", "Return to the first page for updates."));
    if (id === "import_job") nodes.push(...importJobs(rows));
    else nodes.push(...rows.map(id === "approvals" ? approval : actionRow));
    if (next || later) {
      const nav = document.createElement("li");
      const status = statusLine();
      const links = [];
      if (next) links.push(["More", next]);
      if (later) links.push(["First page", null]);
      for (const [label, cursor] of links) {
        const button = document.createElement("button");
        button.textContent = label;
        onClick(button, status, async () => {
          if (!cursor) {
            reading.delete(id);
            await refresh();
            return;
          }
          const result = await ask({ type: "polylogue.list", id, cursor });
          if (!button.isConnected) return;
          reading.add(id);
          showList(id, result, true);
        });
        nav.append(button);
      }
      nav.append(status);
      nodes.push(nav);
    }
    return nodes;
  }

  function approval(action) {
    // The turn is shown whole: it is posted under the operator's account.
    const what = action.conversation ? `send into conversation ${action.conversation}` : "submit a new conversation";
    const blocked = action.state === "blocked";
    // A blocked action was never submitted; it waits for the operator to
    // send it again or cancel it.
    const why = blocked ? ` (paused: ${action.detail || "refused by the provider"})` : "";
    const li = item(`${words.providerName(action.provider)}: ${what}${why}`, action.text);
    // Its text keeps the line breaks it will be sent with.
    li.querySelector("p.meta").classList.add("prompt");
    // The files go first, so the card names each one before Allow.
    const files = Array.isArray(action.attachments) ? action.attachments : [];
    if (files.length) {
      const list = document.createElement("ul");
      list.className = "attachments";
      list.setAttribute("aria-label", "Files sent first");
      list.append(...files.map((file) => item(`${file.name} · ${file.media_type} · ${words.size(file.size)}`)));
      const heading = document.createElement("p");
      heading.className = "meta";
      heading.textContent = `${files.length} file${files.length === 1 ? "" : "s"} sent first:`;
      li.append(heading, list);
    }
    const status = statusLine();
    const buttons = document.createElement("div");
    buttons.className = "buttons";
    // The operator's answer, as `polylogue SESSION answer allow|deny` gives it.
    const labels = blocked ? [["Send again", "allow"], ["Cancel", "deny"]] : [["Allow", "allow"], ["Deny", "deny"]];
    for (const [label, value] of labels) {
      const button = document.createElement("button");
      button.textContent = label;
      if (value === "allow") button.className = "primary";
      onClick(button, status, async () => {
        if (!button.isConnected) return;
        const answer = await ask({ type: "polylogue.answer", id: action.id, value });
        reading.delete("approvals");
        $("decision").hidden = false;
        $("decision").textContent = `${words.providerName(action.provider)}: ${answer.action?.status || (value === "allow" ? "Allowed" : "Denied")}.`;
        await refresh();
      });
      buttons.append(button);
    }
    li.append(buttons, status);
    return li;
  }

  function showRecent(rows) {
    const entries = rows.map((row) => ({ row, ago: words.ago(row.at), said: words.conversation(row) }));
    draw("recent", entries, () => entries.map(({ row, ago, said }) => {
      const site = globalThis.polylogueProviders[row.provider];
      const li = item(row.title || row.conversation, `${site.label} · ${ago} · ${said.label}`);
      if (said.detail && ["bad", "warn"].includes(said.tone)) {
        const failure = statusLine();
        failure.textContent = said.detail;
        li.append(failure);
      }
      const title = li.firstChild;
      if (row.temporary === false && /^[A-Za-z0-9_-]+$/.test(row.conversation)) {
        const link = document.createElement("a");
        link.href = new URL(`/${site.path}/${encodeURIComponent(row.conversation)}`, site.home).href;
        link.target = "_blank";
        link.rel = "noreferrer";
        link.textContent = title.textContent;
        title.replaceChildren(link);
      } else if (row.temporary) {
        title.append(" (temporary)");
      }
      if (row.session && globalThis.polylogueCaptureState.inArchive(said.state)) {
        const info = document.createElement("div");
        info.append(...li.childNodes);
        const button = document.createElement("button");
        button.textContent = "Open in Polylogue";
        const status = statusLine();
        onClick(button, status, () => ask({ type: "polylogue.reader", session: row.session }));
        info.append(status);
        li.className = "row";
        li.append(info, button);
      }
      return li;
    }));
  }

  function showProviders(state) {
    const rows = state.providers.map(({ provider, last, deferred, job }) => {
      const name = words.providerName(provider);
      const retry = `Run polylogue import ${provider} to try again.`;
      let guidance;
      if (deferred) guidance = "Provider requests paused. Polylogue will retry automatically.";
      else if (last?.outcome === "refused") guidance = "Export the refused capture below.";
      else if (last?.outcome === "failed") guidance = `${last.text}. Open the conversation and choose Capture now.`;
      else if (["paused", "failed", "incomplete"].includes(job?.state)) {
        guidance = job.detail?.includes(`polylogue import ${provider}`) ? job.detail : [job.detail, retry].filter(Boolean).join(" ");
      } else if (state.lists.import_job?.error) guidance = "Import status unavailable. See Provider imports.";
      else if (!state.lists.import_job || (!job && (state.lists.import_job.partial || state.lists.import_job.next))) {
        guidance = "Only some imports are shown. See Provider imports.";
      } else if (state.status.daemon !== "running") guidance = "Check the Polylogue connection below.";
      else if (job && !["finished", "cancelled"].includes(job.state)) return [name, `Import ${job.state}. See progress below.`];
      else if (last?.outcome === "waiting") guidance = "Waiting for storage. Check the connection below.";
      else if (last) return [name, `Last check: ${last.text}.`];
      else return [name, `${job ? `Import ${job.state}.` : "No page checked yet."} Open a conversation to capture it.`];
      return [name, guidance, true];
    });
    draw("providers", rows, () => rows.map(([name, detail, attention]) => {
      const li = item(name, detail);
      if (attention) li.firstChild.className = "warn";
      return li;
    }));
  }

  function actionRow(action) {
    const labels = { claimed: "Preparing", queued: "Queued", drafted: "Drafted", outcome_unknown: "Submission uncertain" };
    return item(`${words.providerName(action.provider)} · ${labels[action.state] || action.state}`,
      action.conversation || "New conversation", action.detail || "");
  }

  function importJobs(jobs) {
    const ended = (job) => ["finished", "incomplete", "failed", "cancelled"].includes(job.state);
    const row = (job) => item(
      `${words.providerName(job.provider)}: ${job.state}`,
      `${job.listed} listed, ${job.captured} captured, ${job.unchanged} already in the archive, ${job.failed} failed`
        + (job.detail ? `. ${job.detail}` : ""),
    );
    const past = jobs.filter(ended);
    const nodes = [...jobs.filter((job) => !ended(job)), ...past.slice(0, 3)].map(row);
    if (past.length > 3) {
      const li = document.createElement("li");
      const details = document.createElement("details");
      const summary = document.createElement("summary");
      summary.textContent = `${past.length - 3} older import${past.length === 4 ? "" : "s"}`;
      const older = document.createElement("ul");
      older.append(...past.slice(3).map(row));
      details.append(summary, older);
      li.append(details);
      nodes.push(li);
    }
    return nodes;
  }

  function showProblems(problems) {
    $("problems-section").hidden = problems.length === 0;
    const shown = problems.slice(0, PROBLEMS_SHOWN).map((problem) => item(problem.text, words.ago(problem.at)));
    const older = problems.slice(PROBLEMS_SHOWN);
    $("problems").replaceChildren(...shown);
    $("problems-older").hidden = older.length === 0;
    $("problems-older-count").textContent = `${older.length} older`;
    $("problems-older-list").replaceChildren(...older.map((problem) => item(problem.text, words.ago(problem.at))));
  }

  /** Each refused capture with its refusal and a button that saves its JSON. */
  function showRefused(refused) {
    draw("refused", refused, () => refused.map((capture) => {
      const li = item(
        `${words.providerName(capture.provider)} conversation ${capture.conversation || "unknown"}`,
        `${capture.error} (${words.ago(capture.refused_at)})`,
      );
      const save = document.createElement("button");
      save.textContent = "Export";
      const status = statusLine();
      onClick(save, status, async () => {
        const { text } = await ask({ type: "polylogue.export-refused", key: capture.key });
        if (typeof text !== "string") throw new Error("This capture is no longer kept.");
        const link = document.createElement("a");
        link.href = URL.createObjectURL(new Blob([text], { type: "application/json" }));
        link.download = `polylogue-refused-${capture.provider}-${capture.key}.json`;
        link.click();
        URL.revokeObjectURL(link.href);
      });
      li.append(save, status);
      return li;
    }));
  }

  async function refresh() {
    const turn = asked += 1;
    let state;
    try { state = await ask({ type: "polylogue.popup", tabId, reading: [...reading] }); }
    catch (error) {
      if (turn !== asked) return;
      setDot("polylogue-dot", "bad");
      $("polylogue-state").textContent = `The extension could not answer: ${error.message}`;
      return;
    }
    if (turn !== asked) return;
    showPolylogue(state);
    // A capture asked for meanwhile has the newer word about the page.
    if (!capturing) showPage(state.page);
    for (const [id, list] of Object.entries(state.lists)) {
      if (state.status.daemon !== "running") reading.delete(id);
      if (!reading.has(id)) showList(id, list);
    }
    showRecent(state.recent);
    showProviders(state);
    showRefused(state.refused || []);
    showProblems(state.problems);
    $("automatic").checked = state.settings.automatic;
    $("panel").checked = state.settings.panel;
    $("version").textContent = `Extension ${state.version}`;
  }

  $("capture").addEventListener("click", async () => {
    capturing = true;
    $("page-error").textContent = "";
    showPage({ ...page, error: undefined, capturing: true });
    let answer;
    try {
      answer = await chrome.runtime.sendMessage({ type: "polylogue.capture", tabId });
    } catch (error) {
      answer = { error: String(error?.message || error) };
    }
    // Even a refresh begun during the capture predates this outcome.
    asked += 1;
    capturing = false;
    showPage(answer);
    // A refresh would replace the failure with the page's state.
    if (!answer?.error) await refresh();
  });
  onClick($("home"), $("home-error"), () => ask({ type: "polylogue.reader" }));
  $("reader").addEventListener("click", async () => {
    $("page-error").textContent = "";
    await ask({ type: "polylogue.reader", session: page?.session })
      .catch((error) => { $("page-error").textContent = error.message; });
  });
  onClick($("show-site"), $("page-error"), async () => {
    await ask({ type: "polylogue.settings", show_site: page.hidden_site });
    await refresh();
  });
  for (const id of ["automatic", "panel"]) {
    $(id).addEventListener("change", async () => {
      $("settings-error").textContent = "";
      try {
        await ask({ type: "polylogue.settings", [id]: $(id).checked });
      } catch (error) {
        $(id).checked = !$(id).checked;
        $("settings-error").textContent = `Not changed: ${error.message}`;
      }
    });
  }

  // One refresh at a time, for as long as the popup is open.
  async function keepFresh() {
    await refresh();
    setTimeout(keepFresh, REFRESH_MS);
  }
  chrome.tabs.query({ active: true, currentWindow: true }).then(([tab]) => {
    tabId = tab?.id ?? null;
    return keepFresh();
  });
})();
