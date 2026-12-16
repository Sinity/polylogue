// Turns the extension drafts or sends in ChatGPT for Polylogue's chat
// actions. The functions below run in the extension’s isolated world, so
// each one is self-contained.

/** The outcome a failed chat action reports, from its error text. */
export function failureOutcome(value, retryAfterSeconds = null) {
  const detail = String(value?.message || value || "chat_action_failed");
  const text = detail.toLowerCase();
  if (/temporarily limited access.*protect your data|provider soft warning/.test(text)) {
    return { outcome: "provider_warning", retry_after_seconds: retryAfterSeconds, detail };
  }
  if (/too many requests|rate.?limit|http_?429/.test(text)) {
    return { outcome: "rate_limited", retry_after_seconds: retryAfterSeconds, detail };
  }
  if (/safety|temporarily blocked|unusual activity|access to conversations/.test(text)) {
    return { outcome: "safety_locked", retry_after_seconds: retryAfterSeconds, detail };
  }
  if (/challenge|captcha|cloudflare|unauthorized|forbidden|http_?401|http_?403|sign.?in/.test(text)) {
    return { outcome: "auth_challenge", retry_after_seconds: null, detail };
  }
  if (/unsupported|target mismatch|chat_surface|model[ _](?:mismatch|menu|submenu|selection)|effort|project mismatch|capability_mismatch|active_composer_tool/.test(text)) {
    return { outcome: "capability_mismatch", retry_after_seconds: null, detail };
  }
  if (/protocol|selector|composer|file input|upload|provider response|turn[ _]receipt/.test(text)) {
    return { outcome: "provider_drift", retry_after_seconds: null, detail };
  }
  return { outcome: "network_error", retry_after_seconds: retryAfterSeconds, detail };
}

// Appends an attachment's bytes in the page, where they become
// a File for the composer. The files belong to one action run (`actionId`,
// `runId`); another run's files are never touched.
export function attachmentInPage(actionId, runId, command, item = null, offset = 0, encoded = "") {
  const key = "__polylogueChatAttachments";
  const owned = () => {
    const state = globalThis[key];
    if (!state || state.actionId !== actionId || state.runId !== runId) {
      throw new Error("protocol_attachment_run_mismatch");
    }
    return state;
  };
  if (command === "begin") {
    if (globalThis[key]) throw new Error("protocol_attachment_transfer_busy");
    globalThis[key] = { actionId, runId, entries: new Map() };
  } else if (command === "discard") {
    // A replaced document has no files. Never delete another run's files.
    if (globalThis[key]) { owned(); delete globalThis[key]; }
  } else {
    const state = owned();
    if (!item || !Number.isSafeInteger(item.size) || item.size < 0) {
      throw new Error("protocol_attachment_size_unknown");
    }
    if (command === "start") {
      if (state.entries.has(item.id)) throw new Error("protocol_attachment_duplicate");
      state.entries.set(item.id, { size: 0, parts: [], file: null });
    } else {
      const entry = state.entries.get(item.id);
      if (!entry || entry.file) throw new Error("protocol_attachment_transfer_mismatch");
      if (command === "append") {
        const binary = atob(encoded);
        if (offset !== entry.size || entry.size + binary.length > item.size) {
          throw new Error("protocol_attachment_chunk_mismatch");
        }
        const bytes = Uint8Array.from(binary, (character) => character.charCodeAt(0));
        // Blob keeps the bytes in the provider document, outside extension IPC.
        entry.parts.push(new globalThis.Blob([bytes]));
        entry.size += bytes.length;
      } else if (command === "finish") {
        if (entry.size !== item.size) throw new Error("protocol_attachment_size_mismatch");
        entry.file = new File(entry.parts, item.name, { type: item.media_type });
        entry.parts = [];
      } else throw new Error("protocol_attachment_command_unknown");
    }
  }
  return { ok: true };
}

/** Consume the prepared closure before checking scope or dispatching. */
export async function submitInPage(actionId, runId, baseline, scope) {
  const prepared = globalThis.__polylogueChatAttachments;
  if (!prepared || prepared.actionId !== actionId || prepared.runId !== runId || !prepared.submit) {
    throw new Error("chat_run_unavailable");
  }
  const state = { actionId, runId };
  globalThis.__polylogueChatAttachments = state;
  const dispatch = (async () => {
    await globalThis.polylogueProvider.checkScope(scope);
    if (globalThis.__polylogueChatAttachments !== state) throw new Error("chat_run_unavailable");
    return { observation: prepared.submit(baseline) };
  })();
  // Keep the read in the document even if the scripting reply is lost.
  state.observation = dispatch.then(({ observation }) => observation, () => null);
  return dispatch.then(() => ({ status: 200 }), (error) => ({
    status: error.status || 409, error: String(error.message || error), retry_after: error.retryAfter ?? null,
  }));
}

/** Read the one-shot dispatch's observation, without access to its composer. */
export function observeInPage(actionId, runId) {
  const state = globalThis.__polylogueChatAttachments;
  if (!state || state.actionId !== actionId || state.runId !== runId) return null;
  return state.observation;
}

/** Perform all slow, reversible page work before asking for a grant. */
export async function chatActionInPage(action, runId, hosts) {
  // chrome.scripting serializes this function into the page, so every
  // helper lives inside it.
  const sleep = (milliseconds) => new Promise((resolve) => setTimeout(resolve, milliseconds));
  const textOf = (node) => String(node?.innerText || node?.textContent || "").trim();
  const normalizedText = (value) => String(value || "").replace(/\s+/g, " ").trim();
  const expectedText = normalizedText(action.text);
  const expectedModel = action.model;
  const expectedEffort = action.effort || null;
  const expectedProject = String(action.project || "").match(/g-p-[A-Za-z0-9]+/)?.[0] || null;
  const waitFor = async (predicate, timeoutMs, label) => {
    const deadline = Date.now() + timeoutMs;
    while (Date.now() < deadline) {
      const result = await predicate();
      if (result) return result;
      await sleep(100);
    }
    throw new Error(`${label}_timeout`);
  };
  const pointerClick = (node) => {
    if (!node) throw new Error("protocol_selector_missing");
    const init = {
      bubbles: true,
      cancelable: true,
      composed: true,
      pointerId: 1,
      pointerType: "mouse",
      isPrimary: true,
    };
    if (typeof PointerEvent === "function") {
      node.dispatchEvent(new PointerEvent("pointerdown", init));
      node.dispatchEvent(new PointerEvent("pointerup", init));
    }
    node.dispatchEvent(new MouseEvent("mousedown", init));
    node.dispatchEvent(new MouseEvent("mouseup", init));
    node.click();
  };
  // The composer is either the older `#prompt-textarea` or the rich-text
  // textbox inside the composer form.
  const COMPOSER = '#prompt-textarea, form[data-composer-placement] [contenteditable="true"][role="textbox"]';
  const composerInput = () => document.querySelector(COMPOSER);
  // Newer pages replace the Chat/Work toggle with one menu button whose
  // label names the current mode. Only the ChatGPT mode is a chat surface;
  // the extension never switches it.
  const modeSwitch = () => document.querySelector('button[aria-label^="Switch mode, current mode:"]');
  const modeButtons = () => {
    const buttons = [...document.querySelectorAll("button")];
    const chat = buttons.find((button) => textOf(button) === "Chat");
    const work = buttons.find((button) => textOf(button) === "Work");
    const selected = (button) => button?.getAttribute("aria-pressed") === "true"
      || button?.getAttribute("aria-checked") === "true"
      || ["active", "on", "checked"].includes(button?.getAttribute("data-state"))
      || String(button?.className || "").includes("text-token-text-primary");
    return { chat, work, chatSelected: selected(chat), workSelected: selected(work) };
  };
  const selectedMode = () => {
    const switcher = modeSwitch();
    if (switcher) {
      const chat = /current mode:\s*ChatGPT$/i.test(switcher.getAttribute("aria-label").trim());
      return { chat, work: !chat };
    }
    const mode = modeButtons();
    // Work mode is a paid/team feature; accounts without it never render a
    // Chat/Work toggle at all -- there is only ever the one implicit chat
    // surface, already selected, with nothing to click.
    if (!mode.chat && !mode.work) return { chat: true, work: false };
    return { chat: mode.chatSelected, work: mode.workSelected };
  };
  const checkedModelOptions = () => [...document.querySelectorAll('[role="menuitemradio"][aria-checked="true"]')]
    .map((node) => textOf(node));
  // The composer-pill + submenu UI (below) is a paid-tier surface: a small
  // effort chip near the composer opens a combined model/effort menu. Free
  // accounts instead expose one flat top-level model switcher with no effort
  // dimension at all -- there is no composer pill to find, ever. Distinguish
  // the two by which control exists rather than by presentation
  // fields, so a plan upgrade/downgrade is handled by whichever DOM shows up.
  // Without an effort to pick, any composer pill opens the model menu.
  // The send button appears in the composer's trailing controls once it
  // holds text; older pages mark it with a class.
  const SEND = 'button.composer-submit-button-color, form[data-composer-placement] :is(button[data-testid="send-button"], button[aria-label^="Send"])';
  // The pill is found by what it is, not by the effort it currently shows:
  // the menu it opens is where a different effort is chosen.
  const composerPill = () => {
    const pills = [...document.querySelectorAll("button.__composer-pill")];
    return pills.find((button) => button.getAttribute("aria-haspopup") === "menu") || pills[0];
  };
  const hasComposerPill = () => Boolean(composerPill());
  const effortChecked = (checked) => !expectedEffort || checked.includes(expectedEffort);
  // A flat model menu: the older switcher, or the composer's model picker,
  // whose menu lists models as radio items (older ones in a submenu) above
  // a reasoning-effort slider. The picker shows the effort it has selected.
  const flatSwitcherButton = () => document.querySelector(
    '[data-testid="model-switcher-dropdown-button"], form[data-composer-placement] button[aria-label="Select ChatGPT model"]',
  );
  const pickerEffort = () => flatSwitcherButton()?.getAttribute("data-selected-reasoning-effort") ?? null;
  // The slider is not driven; a requested effort must already be selected.
  const checkFlatEffort = () => {
    if (!expectedEffort) return;
    const effort = pickerEffort();
    if (effort === null) throw new Error("unsupported effort: this account has no effort menu");
    if (effort.toLowerCase() !== expectedEffort.toLowerCase()) {
      throw new Error(`unsupported effort: the model picker has ${effort} selected`);
    }
  };
  // Older switcher items pair a model-name span with a muted description
  // line under the same menuitemradio; textOf() would concatenate both. The
  // picker's items are the name alone.
  const labels = (node) => {
    const span = node?.querySelector("span");
    return [normalizedText(textOf(node)), ...(span ? [normalizedText(textOf(span))] : [])];
  };
  const isModel = (node) => labels(node).includes(expectedModel);
  const flatCheckedModel = () => {
    const checked = document.querySelector('[role="menuitemradio"][aria-checked="true"]');
    return checked && isModel(checked) ? expectedModel : null;
  };
  // A model missing from the open menu may be in its "older models" submenu.
  const flatModelItem = () => {
    const item = [...document.querySelectorAll('[role="menuitemradio"]')].find(isModel);
    if (item) return item;
    const more = document.querySelector('[role="menu"] [role="menuitem"][aria-haspopup="menu"][aria-expanded="false"]');
    if (more) {
      pointerClick(more);
      more.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowRight", code: "ArrowRight", bubbles: true }));
    }
    return null;
  };
  const conversationIdFromLocation = () => {
    const parts = location.pathname.split("/").filter(Boolean);
    const marker = parts.indexOf("c");
    return marker >= 0 ? parts[marker + 1] || null : null;
  };
  // This function runs in the provider's page world, away from the capture
  // adapter. A current prompt has a bubble and one ID in its search wrapper.
  const domUserMessages = () => [...document.querySelectorAll(
    '[data-message-author-role="user"][data-message-id], main [data-chatgpt-search-message-ids]',
  )].flatMap((node) => {
    const directId = node.getAttribute("data-message-id");
    if (directId && node.getAttribute("data-message-author-role") === "user") {
      return [{ id: directId, text: normalizedText(textOf(node)) }];
    }
    const bubble = node.querySelector("[data-user-message-bubble]");
    const id = node.getAttribute("data-chatgpt-search-message-ids");
    return bubble && id && /^[\w-]+$/.test(id) ? [{ id, text: normalizedText(textOf(bubble)) }] : [];
  });

  // Upload evidence is read from the composer alone, never the whole page,
  // where an earlier message or an error can mention the same file name.
  // Each requested file needs its own occurrence of its name there.
  const composerRegion = () => {
    const input = composerInput();
    return input?.closest("form") || input?.parentElement || null;
  };
  const uploadsShown = () => {
    const region = composerRegion();
    if (!region) return false;
    const text = String(region.innerText ?? region.textContent ?? "");
    const wanted = new Map();
    for (const item of attachments) wanted.set(item.name, (wanted.get(item.name) || 0) + 1);
    return [...wanted].every(([name, count]) => text.split(name).length - 1 >= count);
  };
  const attachmentState = globalThis.__polylogueChatAttachments;
  const attachments = action.attachments || [];

  try {
    // The provider's declared hosts and their subdomains.
    if (!hosts.some((host) => location.hostname === host || location.hostname.endsWith(`.${host}`))) {
      throw new Error("protocol_wrong_host");
    }
    if (action.provider !== "chatgpt") throw new Error("unsupported provider target mismatch");
    const preparedUrl = location.href;
    const reply = Boolean(action.conversation);
    const locationConversationId = conversationIdFromLocation();
    if (!reply && locationConversationId) throw new Error("protocol_new_conversation_target_required");
    if (reply && locationConversationId !== action.conversation) throw new Error("protocol_reply_target_mismatch");
    if (action.project && (!expectedProject || location.pathname.match(/^\/g\/(g-p-[A-Za-z0-9]+)(?:[-/]|$)/)?.[1] !== expectedProject)) {
      throw new Error("project mismatch before compose");
    }

    await waitFor(composerInput, 30_000, "composer");
    const initialMode = await waitFor(() => {
      const mode = modeButtons();
      // Accounts without Work have no toggle at all; one without the other is a page still rendering.
      return Boolean(mode.chat) === Boolean(mode.work) ? mode : null;
    }, 10_000, "surface_controls");
    const switcher = modeSwitch();
    if (switcher && !selectedMode().chat) {
      throw new Error(`unsupported chat_surface: ${switcher.getAttribute("aria-label")}`);
    }
    if (initialMode.chat && (!initialMode.chatSelected || initialMode.workSelected)) {
      pointerClick(initialMode.chat);
    }
    await waitFor(() => {
      const observed = selectedMode();
      return observed.chat && !observed.work;
    }, 5_000, "chat_surface_selection");

    // Without a requested model the conversation keeps the one it has.
    if (!expectedModel) {
      // Nothing to select.
    } else if (hasComposerPill()) {
      const pill = await waitFor(composerPill, 10_000, "effort_pill");
      pointerClick(pill);
      const modelMenu = await waitFor(
        () => [...document.querySelectorAll('[role="menuitem"][data-has-submenu]')]
          .find((node) => textOf(node) === expectedModel),
        5_000,
        "model_menu",
      );
      pointerClick(modelMenu);
      await waitFor(() => checkedModelOptions().includes(expectedModel), 5_000, "model_submenu");
      if (!effortChecked(checkedModelOptions())) {
        const effortItem = [...document.querySelectorAll('[role="menuitemradio"]')]
          .find((node) => textOf(node) === expectedEffort);
        if (!effortItem) throw new Error(`unsupported effort: the ${expectedModel} menu has no ${expectedEffort}`);
        pointerClick(effortItem);
        await waitFor(() => effortChecked(checkedModelOptions()), 5_000, "effort_selection");
      }
      const checked = checkedModelOptions();
      if (!checked.includes(expectedModel) || !effortChecked(checked)) {
        throw new Error(`model mismatch:${checked.join("|")}`);
      }
      pointerClick(pill);
    } else if (flatSwitcherButton()) {
      checkFlatEffort();
      pointerClick(flatSwitcherButton());
      const modelItem = await waitFor(flatModelItem, 5_000, "flat_model_menu");
      if (modelItem.getAttribute("aria-checked") !== "true") pointerClick(modelItem);
      await waitFor(() => flatCheckedModel() === expectedModel, 5_000, "flat_model_selection");
      document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", code: "Escape", bubbles: true }));
      checkFlatEffort();
    } else {
      throw new Error("protocol_model_selector_missing");
    }

    // The composer has separate photo and video inputs; files go to the general one.
    const fileInput = document.querySelector('input[type="file"][aria-label="Attach files"]')
      || document.querySelector('input[type="file"]:not([accept^="image/"])');
    if (attachments.length && !fileInput) throw new Error("protocol_file_input_missing");
    if (attachments.length) {
      const transfer = new DataTransfer();
      if (attachmentState?.actionId !== action.id || attachmentState?.runId !== runId) {
        throw new Error("protocol_attachment_run_mismatch");
      }
      for (const item of attachments) {
        const entry = attachmentState.entries.get(item.id);
        if (!entry?.file || entry.file.size !== item.size) {
          throw new Error("protocol_attachment_transfer_incomplete");
        }
        transfer.items.add(entry.file);
      }
      fileInput.files = transfer.files;
      fileInput.dispatchEvent(new Event("change", { bubbles: true, composed: true }));
      await waitFor(uploadsShown, 120_000, "upload");
    }

    const composer = composerInput();
    composer.focus();
    const selection = window.getSelection();
    const range = document.createRange();
    range.selectNodeContents(composer);
    selection.removeAllRanges();
    selection.addRange(range);
    if (!document.execCommand("insertText", false, action.text)) throw new Error("protocol_prompt_insert_failed");
    await sleep(100);
    if (composer.querySelector("[data-inline-selection-pill]")) {
      throw new Error("capability_mismatch:active_composer_tool_remains");
    }
    if (normalizedText(textOf(composer)) !== expectedText) {
      throw new Error("protocol_prompt_verification_failed");
    }

    const finalMode = selectedMode();
    let finalSelectionVerified = !expectedModel;
    if (!expectedModel) {
      // The page's own model stands.
    } else if (hasComposerPill()) {
      const finalPill = composerPill();
      if (finalPill) pointerClick(finalPill);
      const finalModelMenu = finalPill
        ? await waitFor(
          () => [...document.querySelectorAll('[role="menuitem"][data-has-submenu]')]
            .find((node) => textOf(node) === expectedModel),
          5_000,
          "final_model_menu",
        )
        : null;
      if (finalModelMenu) pointerClick(finalModelMenu);
      const finalChecked = finalModelMenu
        ? await waitFor(() => {
          const values = checkedModelOptions();
          return values.includes(expectedModel) && effortChecked(values) ? values : null;
        }, 5_000, "final_model_selection")
        : [];
      if (finalPill) pointerClick(finalPill);
      finalSelectionVerified = Boolean(finalPill) && finalChecked.includes(expectedModel);
    } else if (flatSwitcherButton()) {
      pointerClick(flatSwitcherButton());
      await waitFor(flatModelItem, 5_000, "final_flat_model_menu");
      await waitFor(() => flatCheckedModel() === expectedModel, 5_000, "final_flat_model_selection");
      document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", code: "Escape", bubbles: true }));
      checkFlatEffort();
      finalSelectionVerified = true;
    }
    if (!finalMode.chat || finalMode.work || !finalSelectionVerified) {
      throw new Error("model mismatch before submit");
    }

    if (!action.submit) {
      return {
        ok: true,
        outcome: "drafted",
        provider_conversation_id: locationConversationId,
        provider_conversation_url: location.href,
        provider_turn_id: null,
        observed_surface: "Chat",
        observed_model: expectedModel,
        observed_effort: expectedEffort,
        observed_project_ref: expectedProject,
        provider_evidence: { composer_verified: true, attachment_count: attachments.length },
      };
    }

    const send = await waitFor(
      () => [...document.querySelectorAll(SEND)].find((button) => !button.disabled),
      30_000,
      "send_button",
    );
    if (!attachmentState || attachmentState.actionId !== action.id || attachmentState.runId !== runId
      || attachmentState !== globalThis.__polylogueChatAttachments || attachmentState.submit) {
      throw new Error("chat_run_unavailable");
    }
    const selected = composerPill() || flatSwitcherButton();
    const label = textOf(selected);
    attachmentState.verify = () => {
      const mode = selectedMode();
      if (location.href !== preparedUrl || !mode.chat || mode.work || !send.isConnected || send.disabled
        || !composer.isConnected || composerInput() !== composer
        || normalizedText(textOf(composer)) !== expectedText || composer.querySelector("[data-inline-selection-pill]")
        || selected !== (composerPill() || flatSwitcherButton()) || textOf(selected) !== label
        || (attachments.length && !uploadsShown())) {
        throw new Error("prepared_composer_changed");
      }
    };
    attachmentState.submit = (baseline) => {
      attachmentState.verify();
      const previous = new Set([...(baseline?.ids || []), ...domUserMessages().map((message) => message.id)]);
      const clickedAt = Math.floor(Date.now() / 1000) * 1000;
      pointerClick(send);
      let conversation = action.conversation;
      return waitFor(() => {
        const current = conversationIdFromLocation();
        if (!current && !conversation && location.href === preparedUrl) return null;
        if (!current || (conversation && conversation !== current)) throw new Error("chat_document_changed");
        conversation = current;
        const fresh = new Set(domUserMessages().filter((message) => !previous.has(message.id)
          && message.text === expectedText).map((message) => message.id));
        if (fresh.size > 1) throw new Error("ambiguous_provider_turn");
        if (fresh.size === 1) return { conversation, turn: [...fresh][0], url: location.href, clickedAt };
        return null;
      }, 30_000, "provider_turn_receipt").catch(() => null);
    };
    return { ok: true, outcome: "prepared", project: expectedProject };
  } catch (error) {
    return {
      ok: false,
      detail: String(error?.message || error),
      status: error?.status || null,
      retry_after: error?.retryAfter || null,
      retry_after_seconds: error?.retryAfterSeconds || null,
    };
  }
}
