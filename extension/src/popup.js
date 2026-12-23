// The popup: what Polylogue holds of this page, what waits, and the few
// choices the operator makes here. Everything shown comes from the
// background's `polylogue.popup` answer.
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
  function draw(id, rows, error, nodes) {
    const key = JSON.stringify([rows, error]);
    if (drawn[id] === key) return;
    drawn[id] = key;
    $(`${id}-section`).hidden = rows.length === 0 && !error;
    $(id).replaceChildren(...(error ? [item("Could not be listed", error)] : []), ...nodes());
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
    $("page-detail").textContent = said.detail;
    // A failed request leaves Capture available, so the operator can retry.
    $("capture").disabled = page?.capturing || (!page?.conversation && !page?.error);
    $("reader").disabled = !globalThis.polylogueCaptureState.inArchive(said.state);
    $("show-site").hidden = !page?.hidden_site;
  }

  function showApprovals(actions, error) {
    draw("approvals", actions, error, () => actions.map((action) => {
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
          await ask({ type: "polylogue.answer", id: action.id, value });
          await refresh();
        });
        buttons.append(button);
      }
      li.append(buttons, status);
      return li;
    }));
  }

  function showImportJobs(jobs, error) {
    draw("import_job", jobs, error, () => jobs.map((job) => item(
      `${words.providerName(job.provider)}: ${job.state}`,
      `${job.listed} listed, ${job.captured} captured, ${job.unchanged} already in the archive, ${job.failed} failed`
        + (job.detail ? `. ${job.detail}` : ""),
    )));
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
    draw("refused", refused, null, () => refused.map((capture) => {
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
    try { state = await ask({ type: "polylogue.popup", tabId }); }
    catch (error) {
      setDot("polylogue-dot", "bad");
      $("polylogue-state").textContent = `The extension could not answer: ${error.message}`;
      return;
    }
    showPolylogue(state);
    // A capture asked for meanwhile has the newer word about the page.
    if (turn === asked && !capturing) showPage(state.page);
    showApprovals(state.approvals, state.approvalsError);
    showImportJobs(state.importJob, state.importError);
    showRefused(state.refused || []);
    showProblems(state.problems);
    $("automatic").checked = state.settings.automatic;
    $("panel").checked = state.settings.panel;
    $("version").textContent = `Extension ${state.version}`;
  }

  $("capture").addEventListener("click", async () => {
    capturing = true;
    asked += 1;
    $("page-error").textContent = "";
    showPage({ ...page, error: undefined, capturing: true });
    let answer;
    try {
      answer = await chrome.runtime.sendMessage({ type: "polylogue.capture", tabId });
    } catch (error) {
      answer = { error: String(error?.message || error) };
    }
    capturing = false;
    showPage(answer);
    // A refresh would replace the failure with the page's state.
    if (!answer?.error) await refresh();
  });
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
