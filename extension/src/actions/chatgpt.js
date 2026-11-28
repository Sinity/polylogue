// Turns the extension drafts or sends in ChatGPT for Polylogue's chat
// actions. The functions below run inside the ChatGPT page (MAIN world), so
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

/** Revokes a still-running page action after its claim renewal failed. */
export function cancelChatActionInPage(actionId, runId) {
  const state = globalThis.__polylogueChatAttachments;
  if (state?.actionId === actionId && state.runId === runId) state.cancelled = true;
}

/**
 * Drafts the action's turn in the composer, or sends it once, and answers
 * what the page showed: the conversation and the sent turn's ID.
 */
export async function chatActionInPage(action, runId) {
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
  const composerPill = () => [...document.querySelectorAll("button")]
    .find((button) => button.classList.contains("__composer-pill") && (!expectedEffort || textOf(button) === expectedEffort));
  const hasComposerPill = () => Boolean(composerPill());
  const effortChecked = (checked) => !expectedEffort || checked.includes(expectedEffort);
  const flatSwitcherButton = () => document.querySelector('[data-testid="model-switcher-dropdown-button"]');
  // Flat switcher menu items pair a model-name span with a muted description
  // line as adjacent DOM nodes under the same menuitemradio; textOf() would
  // concatenate both, so read only the leading label span.
  const primaryLabel = (node) => {
    const span = node?.querySelector("span");
    return normalizedText(span ? textOf(span) : textOf(node));
  };
  const flatCheckedModel = () => primaryLabel(
    document.querySelector('[role="menuitemradio"][aria-checked="true"]'),
  );
  const conversationIdFromLocation = () => {
    const parts = location.pathname.split("/").filter(Boolean);
    const marker = parts.indexOf("c");
    return marker >= 0 ? parts[marker + 1] || null : null;
  };
  const providerConversation = async (conversationId, allowUnavailable = false) => {
    const response = await fetch(`/backend-api/conversation/${encodeURIComponent(conversationId)}`, {
      credentials: "include",
    });
    if (allowUnavailable && [401, 403, 404].includes(response.status)) {
      return { conversation: null, status: response.status };
    }
    if (!response.ok) {
      const retryAfter = response.headers.get("Retry-After");
      const error = new Error(`provider response http_${response.status}${retryAfter ? ` retry_after_${retryAfter}` : ""}`);
      error.retryAfterSeconds = Number.parseInt(retryAfter || "", 10) || null;
      error.status = response.status;
      error.retryAfter = retryAfter;
      throw error;
    }
    return { conversation: await response.json(), status: response.status };
  };
  const userMessages = (conversation) => Object.values(conversation?.mapping || {})
    .map((node) => node?.message)
    .filter((message) => message?.author?.role === "user");
  const messageText = (message) => normalizedText(
    (message?.content?.parts || []).filter((part) => typeof part === "string").join("\n"),
  );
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

  const attachmentState = globalThis.__polylogueChatAttachments;
  const attachments = action.attachments || [];
  let submissionMayHaveOccurred = false;
  try {
    if (location.hostname !== "chatgpt.com" && !location.hostname.endsWith(".chatgpt.com")) {
      throw new Error("protocol_wrong_host");
    }
    if (action.provider !== "chatgpt") throw new Error("unsupported provider target mismatch");
    const reply = Boolean(action.conversation);
    const locationConversationId = conversationIdFromLocation();
    if (!reply && locationConversationId) throw new Error("protocol_new_conversation_target_required");
    if (reply && locationConversationId !== action.conversation) throw new Error("protocol_reply_target_mismatch");
    if (expectedProject && !location.pathname.includes(expectedProject)) {
      throw new Error("project mismatch before compose");
    }

    let baselineUserIds = new Set();
    let providerBaselineComplete = !reply;
    if (reply) {
      const baselineRead = await providerConversation(action.conversation, true);
      const baseline = baselineRead.conversation;
      providerBaselineComplete = Boolean(baseline);
      baselineUserIds = baseline
        ? new Set(userMessages(baseline).map((message) => message.id))
        : new Set(domUserMessages().map((message) => message.id));
      if (expectedProject && baseline && baseline.gizmo_id !== expectedProject) {
        throw new Error("project mismatch in provider response");
      }
    }

    await waitFor(() => document.querySelector("#prompt-textarea"), 30_000, "composer");
    const initialMode = await waitFor(() => {
      const mode = modeButtons();
      // Accounts without Work have no toggle at all; one without the other is a page still rendering.
      return Boolean(mode.chat) === Boolean(mode.work) ? mode : null;
    }, 10_000, "surface_controls");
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
      const checked = checkedModelOptions();
      if (!checked.includes(expectedModel) || !effortChecked(checked)) {
        throw new Error(`model mismatch:${checked.join("|")}`);
      }
      pointerClick(pill);
    } else if (flatSwitcherButton()) {
      // The flat switcher has no effort menu, so a requested effort cannot be applied.
      if (expectedEffort) throw new Error("unsupported effort: this account has no effort menu");
      pointerClick(flatSwitcherButton());
      const modelItem = await waitFor(
        () => [...document.querySelectorAll('[role="menuitemradio"]')]
          .find((node) => primaryLabel(node) === expectedModel),
        5_000,
        "flat_model_menu",
      );
      if (modelItem.getAttribute("aria-checked") !== "true") pointerClick(modelItem);
      await waitFor(() => flatCheckedModel() === expectedModel, 5_000, "flat_model_selection");
      document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", code: "Escape", bubbles: true }));
    } else {
      throw new Error("protocol_model_selector_missing");
    }

    const fileInput = document.querySelector('input[type="file"]:not([accept="image/*"])');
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
      for (const item of attachments) {
        await waitFor(() => document.body.innerText.includes(item.name), 120_000, `upload_${item.name}`);
      }
    }

    const composer = document.querySelector("#prompt-textarea");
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
      await waitFor(
        () => [...document.querySelectorAll('[role="menuitemradio"]')]
          .some((node) => primaryLabel(node) === expectedModel),
        5_000,
        "final_flat_model_menu",
      );
      await waitFor(() => flatCheckedModel() === expectedModel, 5_000, "final_flat_model_selection");
      document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", code: "Escape", bubbles: true }));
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
      () => [...document.querySelectorAll("button")]
        .find((button) => button.classList.contains("composer-submit-button-color") && !button.disabled),
      30_000,
      "send_button",
    );
    if (attachmentState?.cancelled) throw new Error("chat_claim_lost");
    submissionMayHaveOccurred = true;
    pointerClick(send);
    const conversationId = await waitFor(conversationIdFromLocation, 30_000, "conversation_navigation");
    const receipt = await waitFor(async () => {
      const providerRead = await providerConversation(conversationId, true);
      const conversation = providerRead.conversation;
      if (conversation && providerBaselineComplete) {
        const submitted = userMessages(conversation)
          .find((message) => !baselineUserIds.has(message.id) && messageText(message) === expectedText);
        if (!submitted) return null;
        return { conversation, submitted, source: "provider_api", readStatus: providerRead.status };
      }
      const submitted = domUserMessages()
        .find((message) => !baselineUserIds.has(message.id) && message.text === expectedText);
      if (!submitted) return null;
      return { conversation: null, submitted, source: "provider_dom", readStatus: providerRead.status };
    }, 30_000, "provider_turn_receipt");
    if (expectedProject && receipt.conversation && receipt.conversation.gizmo_id !== expectedProject) {
      throw new Error("project mismatch after submit");
    }
    return {
      ok: true,
      outcome: "submitted",
      provider_conversation_id: conversationId,
      provider_conversation_url: location.href,
      provider_turn_id: receipt.submitted.id,
      observed_surface: "Chat",
      observed_model: expectedModel,
      observed_effort: expectedEffort,
      // Only a conversation the provider API returned says what project it is in.
      observed_project_ref: receipt.conversation ? receipt.conversation.gizmo_id || null : null,
      provider_evidence: {
        receipt_source: receipt.source,
        conversation_read_status: receipt.readStatus,
        current_node: receipt.conversation?.current_node || null,
        conversation_update_time: receipt.conversation?.update_time || null,
        user_turn_status: receipt.submitted.status || null,
        attachment_count: attachments.length,
      },
    };
  } catch (error) {
    return {
      ok: false,
      detail: String(error?.message || error),
      submission_may_have_occurred: submissionMayHaveOccurred,
      status: error?.status || null,
      retry_after: error?.retryAfter || null,
      retry_after_seconds: error?.retryAfterSeconds || null,
    };
  }
}
