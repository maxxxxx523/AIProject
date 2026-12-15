(() => {
  "use strict";

  const STORAGE = {
    conversations: "qwen-studio.conversations.v1",
    settings: "qwen-studio.settings.v1",
    theme: "qwen-studio.theme.v1",
  };

  const DEFAULT_SETTINGS = Object.freeze({
    enable_thinking: true,
    system_prompt: "你是一个可靠、清晰的中文助手。优先给出有依据、可执行的回答；不确定时请明确说明。",
    max_tokens: 2048,
    temperature: "auto",
    top_p: "auto",
  });

  const PROMPTS = {
    thinking:
      "请先审慎分析，再给我一个结构清晰的结论。逐步检查可能的遗漏和反例。",
    summarize:
      "请把下面的内容整理成要点、关键结论和下一步行动：",
    code:
      "请审查下面的代码，优先找出正确性问题，再给出具体修改方案：",
  };

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

  const elements = {
    shell: $("#appShell"),
    sidebar: $("#sidebar"),
    sidebarScrim: $("#sidebarScrim"),
    sidebarClose: $("#sidebarClose"),
    mobileMenu: $("#mobileMenuButton"),
    newChat: $("#newChatButton"),
    conversationList: $("#conversationList"),
    conversationCount: $("#conversationCount"),
    modelSelect: $("#modelSelect"),
    modelSwitcher: $("#modelSwitcher"),
    modelState: $("#modelState"),
    modelStateText: $("#modelStateText"),
    welcome: $("#welcomeView"),
    welcomeCopy: $("#welcomeCopy"),
    stream: $("#messageStream"),
    panel: $("#conversationPanel"),
    composerDock: $(".composer-dock"),
    composerForm: $("#composerForm"),
    input: $("#messageInput"),
    sendButton: $("#sendButton"),
    thinkingButton: $("#thinkingButton"),
    attachButton: $("#attachButton"),
    imageInput: $("#imageInput"),
    attachmentTray: $("#attachmentTray"),
    promptGrid: $("#promptGrid"),
    sampleImagePrompt: $("#sampleImagePrompt"),
    settingsButton: $("#settingsButton"),
    topSettingsButton: $("#topSettingsButton"),
    settingsDialog: $("#settingsDialog"),
    settingsForm: $("#settingsForm"),
    settingsClose: $("#settingsClose"),
    resetSettings: $("#resetSettings"),
    settingThinking: $("#settingThinking"),
    settingSystem: $("#settingSystem"),
    settingTokens: $("#settingTokens"),
    settingTemperature: $("#settingTemperature"),
    settingTopP: $("#settingTopP"),
    settingsRuntime: $("#settingsRuntime"),
    themeButton: $("#themeButton"),
    exportButton: $("#exportButton"),
    toastRegion: $("#toastRegion"),
  };

  const state = {
    models: [],
    modelStatus: null,
    selectedModelId: null,
    statusPollTimer: null,
    conversations: loadConversations(),
    activeConversationId: null,
    settings: loadSettings(),
    attachments: [],
    busy: false,
    activeRequest: null,
    dragDepth: 0,
    renderPending: false,
    renderMessageId: null,
    renderConversationId: null,
  };

  function safeParse(value, fallback) {
    try {
      return JSON.parse(value);
    } catch {
      return fallback;
    }
  }

  function loadConversations() {
    const stored = safeParse(localStorage.getItem(STORAGE.conversations), []);
    if (!Array.isArray(stored)) return [];
    return stored
      .filter((item) => item && typeof item.id === "string" && Array.isArray(item.messages))
      .slice(0, 30)
      .map((item) => ({
        ...item,
        messages: item.messages
          .filter((message) => message && ["user", "assistant"].includes(message.role))
          .map((message) => ({
            ...message,
            content: typeof message.content === "string" ? message.content : "",
            thinking: typeof message.thinking === "string" ? message.thinking : "",
            attachments: Array.isArray(message.attachments)
              ? message.attachments.filter((file) => String(file.data_url || "").startsWith("data:image/"))
              : [],
          })),
      }));
  }

  function saveConversations() {
    const source = state.conversations.slice(0, 30);
    const snapshots = source.map((conversation) => ({
      ...conversation,
      messages: conversation.messages.map((message) => ({
        ...message,
        status: message.status === "streaming" ? "cancelled" : message.status,
        attachments: message.attachments || [],
      })),
    }));
    for (let stripLevel = 0; stripLevel < 3; stripLevel += 1) {
      try {
        localStorage.setItem(STORAGE.conversations, JSON.stringify(snapshots));
        return;
      } catch {
        // Large local image data URLs can exhaust browser storage. Keep text first.
        for (let c = snapshots.length - 1; c >= 0; c -= 1) {
          for (const message of snapshots[c].messages) {
            for (const attachment of message.attachments) {
              delete attachment.data_url;
            }
          }
          if (stripLevel === 0 && snapshots[c].id === state.activeConversationId) break;
        }
      }
    }
  }

  function loadSettings() {
    const stored = safeParse(localStorage.getItem(STORAGE.settings), {});
    const merged = { ...DEFAULT_SETTINGS, ...(stored && typeof stored === "object" ? stored : {}) };
    merged.enable_thinking = Boolean(merged.enable_thinking);
    merged.system_prompt = String(merged.system_prompt || "").slice(0, 20000);
    merged.max_tokens = Math.min(8192, Math.max(64, Number(merged.max_tokens) || 2048));
    merged.temperature = String(merged.temperature);
    merged.top_p = String(merged.top_p);
    return merged;
  }

  function persistSettings() {
    localStorage.setItem(STORAGE.settings, JSON.stringify(state.settings));
    syncSettingsControls();
  }

  function randomId(prefix) {
    if (window.crypto?.randomUUID) return `${prefix}-${window.crypto.randomUUID()}`;
    return `${prefix}-${Date.now()}-${Math.random().toString(16).slice(2)}`;
  }

  function escapeHtml(value) {
    return String(value)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#039;");
  }

  function icon(name) {
    const icons = {
      menu: '<path d="M4 7h16M4 12h16M4 17h16"></path>',
      close: '<path d="m6 6 12 12M18 6 6 18"></path>',
      copy: '<rect x="8" y="8" width="11" height="11" rx="2"></rect><path d="M16 8V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h2"></path>',
      check: '<path d="m5 12 4 4L19 6"></path>',
      retry: '<path d="M20 7v5h-5M4 17v-5h5"></path><path d="M6.1 8.2A7 7 0 0 1 18.8 9M17.9 15.8A7 7 0 0 1 5.2 15"></path>',
      chat: '<path d="M5 18.5 3.5 21l5-1.3a9 9 0 1 0-3.5-1.2Z"></path>',
      trash: '<path d="M4 7h16M9 7V4h6v3M7 7l1 13h8l1-13M10 11v5M14 11v5"></path>',
      spark: '<path d="m12 3 1.5 4.5L18 9l-4.5 1.5L12 15l-1.5-4.5L6 9l4.5-1.5L12 3ZM19 15l.8 2.2L22 18l-2.2.8L19 21l-.8-2.2L16 18l2.2-.8L19 15Z"></path>',
      chevron: '<path d="m9 6 6 6-6 6"></path>',
      warning: '<path d="M10.3 3.7 2.8 17a2 2 0 0 0 1.7 3h15a2 2 0 0 0 1.7-3L13.7 3.7a2 2 0 0 0-3.4 0ZM12 9v4M12 17h.01"></path>',
      image: '<rect x="3" y="4" width="18" height="16" rx="3"></rect><circle cx="9" cy="10" r="2"></circle><path d="m5 18 5-5 3 3 2-2 4 4"></path>',
      info: '<circle cx="12" cy="12" r="9"></circle><path d="M12 11v6M12 7h.01"></path>',
    };
    return `<svg viewBox="0 0 24 24" aria-hidden="true">${icons[name] || ""}</svg>`;
  }

  function inlineMarkdown(escapedText) {
    const inlineCodes = [];
    let value = escapedText.replace(/`([^`\n]+)`/g, (_match, code) => {
      const token = `\uE100${inlineCodes.length}\uE101`;
      inlineCodes.push(`<code>${code}</code>`);
      return token;
    });
    value = value.replace(
      /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
      '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>',
    );
    value = value.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    value = value.replace(/__([^_]+)__/g, "<strong>$1</strong>");
    value = value.replace(/(^|[\s(])\*([^*\n]+)\*(?=[\s).,!?，。！？]|$)/g, "$1<em>$2</em>");
    value = value.replace(/\uE100(\d+)\uE101/g, (_match, index) => inlineCodes[Number(index)]);
    return value;
  }

  function renderMarkdown(source) {
    const blocks = [];
    const withTokens = String(source || "").replace(
      /```([\w.+#-]*)\s*\n([\s\S]*?)```/g,
      (_match, language, code) => {
        const index = blocks.length;
        blocks.push(
          `<div class="code-block"><div class="code-header"><span>${escapeHtml(language || "text")}</span><button class="copy-button" type="button" data-copy-code>${icon("copy")}<span>复制</span></button></div><pre><code>${escapeHtml(code.replace(/\n$/, ""))}</code></pre></div>`,
        );
        return `\n\uE200${index}\uE201\n`;
      },
    );
    const lines = escapeHtml(withTokens).split(/\r?\n/);
    const output = [];
    let paragraph = [];
    let listType = null;

    const closeParagraph = () => {
      if (!paragraph.length) return;
      output.push(`<p>${paragraph.map(inlineMarkdown).join("<br>")}</p>`);
      paragraph = [];
    };
    const closeList = () => {
      if (!listType) return;
      output.push(`</${listType}>`);
      listType = null;
    };
    const openList = (type) => {
      if (listType === type) return;
      closeList();
      output.push(`<${type}>`);
      listType = type;
    };

    for (const line of lines) {
      const codeMatch = line.match(/^\uE200(\d+)\uE201$/);
      if (codeMatch) {
        closeParagraph();
        closeList();
        output.push(blocks[Number(codeMatch[1])]);
        continue;
      }
      if (!line.trim()) {
        closeParagraph();
        closeList();
        continue;
      }
      const heading = line.match(/^(#{1,3})\s+(.+)$/);
      if (heading) {
        closeParagraph();
        closeList();
        const level = heading[1].length;
        output.push(`<h${level}>${inlineMarkdown(heading[2])}</h${level}>`);
        continue;
      }
      if (/^([-*_])(?:\s*\1){2,}\s*$/.test(line)) {
        closeParagraph();
        closeList();
        output.push("<hr>");
        continue;
      }
      const quote = line.match(/^&gt;\s?(.*)$/);
      if (quote) {
        closeParagraph();
        closeList();
        output.push(`<blockquote>${inlineMarkdown(quote[1])}</blockquote>`);
        continue;
      }
      const unordered = line.match(/^\s*[-*+]\s+(.+)$/);
      if (unordered) {
        closeParagraph();
        openList("ul");
        output.push(`<li>${inlineMarkdown(unordered[1])}</li>`);
        continue;
      }
      const ordered = line.match(/^\s*\d+[.)]\s+(.+)$/);
      if (ordered) {
        closeParagraph();
        openList("ol");
        output.push(`<li>${inlineMarkdown(ordered[1])}</li>`);
        continue;
      }
      closeList();
      paragraph.push(line);
    }
    closeParagraph();
    closeList();
    return output.join("");
  }

  function activeConversation() {
    return state.conversations.find((item) => item.id === state.activeConversationId) || null;
  }

  function findConversation(id) {
    return state.conversations.find((item) => item.id === id) || null;
  }

  function currentModel() {
    return state.models.find((model) => model.id === state.selectedModelId) || null;
  }

  function modelIsReady() {
    return state.modelStatus?.state === "ready";
  }

  function activeRuntime() {
    return state.modelStatus?.runtime || null;
  }

  function renderSidebar() {
    elements.conversationCount.textContent = String(state.conversations.length);
    if (!state.conversations.length) {
      elements.conversationList.innerHTML = '<div class="conversation-empty">还没有历史对话</div>';
      return;
    }
    elements.conversationList.innerHTML = state.conversations
      .map(
        (conversation) => `
          <button class="conversation-item ${conversation.id === state.activeConversationId ? "active" : ""}" type="button" data-conversation-id="${escapeHtml(conversation.id)}">
            ${icon("chat")}
            <span class="conversation-title">${escapeHtml(conversation.title || "新对话")}</span>
            <span class="conversation-delete" role="button" tabindex="0" aria-label="删除对话" data-delete-conversation="${escapeHtml(conversation.id)}">${icon("trash")}</span>
          </button>`,
      )
      .join("");
  }

  function messageStats(message) {
    if (!message.stats) return "";
    const stats = [];
    if (message.stats.tokens_per_second) stats.push(`${message.stats.tokens_per_second.toFixed(1)} tokens/s`);
    if (message.stats.completion_tokens) stats.push(`${message.stats.completion_tokens} tokens`);
    return stats.join(" · ");
  }

  function renderMessage(message, conversation, streaming = false) {
    if (message.role === "user") {
      const images = (message.attachments || [])
        .filter((file) => String(file.data_url || "").startsWith("data:image/"))
        .map((file) => `<img class="message-image" src="${escapeHtml(file.data_url)}" alt="${escapeHtml(file.name || "上传的图片")}">`)
        .join("");
      return `
        <article class="message user" data-message-id="${escapeHtml(message.id)}">
          <div class="message-body">
            ${images ? `<div class="message-images">${images}</div>` : ""}
            <div class="user-bubble">${escapeHtml(message.content)}</div>
          </div>
        </article>`;
    }

    const isStreaming = streaming && message.status === "streaming";
    const hasAnswer = Boolean(message.content);
    const hasThinking = Boolean(message.thinking);
    const isThinkingOnly = isStreaming && hasThinking && !hasAnswer;
    const thinking = hasThinking
      ? `<details class="thinking-block" ${isStreaming ? "open" : ""}>
          <summary>${icon("chevron")}<span>推理过程</span><i class="thinking-status"></i></summary>
          <div class="thinking-text">${escapeHtml(message.thinking)}</div>
        </details>`
      : "";
    let content = "";
    if (hasAnswer) {
      content = `<div class="markdown">${renderMarkdown(message.content)}${isStreaming ? '<span class="stream-caret" aria-hidden="true"></span>' : ""}</div>`;
    } else if (isThinkingOnly) {
      content = '<div class="markdown"><p>正在思考<span class="stream-caret" aria-hidden="true"></span></p></div>';
    } else if (isStreaming) {
      content = '<div class="markdown"><p>正在组织回答<span class="stream-caret" aria-hidden="true"></span></p></div>';
    } else if (message.status === "cancelled") {
      content = '<div class="markdown"><p style="color:var(--ink-faint)">已停止生成。</p></div>';
    }
    const error = message.error
      ? `<div class="error-card">${icon("warning")}<div><strong>这次回答没有完成</strong><span>${escapeHtml(message.error)}</span></div></div>`
      : "";
    const actions =
      !isStreaming && (hasAnswer || message.status === "error" || message.status === "cancelled")
        ? `<div class="message-actions">
            ${hasAnswer ? `<button class="message-action" type="button" data-action="copy" data-message-id="${escapeHtml(message.id)}">${icon("copy")}<span>复制</span></button>` : ""}
            <button class="message-action" type="button" data-action="regenerate" data-message-id="${escapeHtml(message.id)}">${icon("retry")}<span>重新生成</span></button>
          </div>`
        : "";
    const stats = messageStats(message);
    return `
      <article class="message assistant ${isStreaming ? "streaming" : ""} ${message.status === "complete" ? "complete" : ""}" data-message-id="${escapeHtml(message.id)}" data-conversation-id="${escapeHtml(conversation.id)}">
        <span class="message-avatar">${icon("spark")}</span>
        <div class="message-body">
          <div class="message-label"><span>${escapeHtml(message.modelName || "本地模型")}</span><span>${isStreaming ? "正在生成" : ""}</span></div>
          <div class="assistant-content">${thinking}${content}${error}</div>
          ${stats ? `<div class="message-meta"><span>${stats}</span></div>` : ""}
          ${actions}
        </div>
      </article>`;
  }

  function renderConversation({ forceBottom = false } = {}) {
    const conversation = activeConversation();
    const hasMessages = Boolean(conversation?.messages.length);
    elements.welcome.classList.toggle("hidden", hasMessages);
    elements.stream.classList.toggle("visible", hasMessages);
    if (!conversation) {
      elements.stream.innerHTML = "";
      renderSidebar();
      updateComposer();
      return;
    }
    elements.stream.innerHTML = conversation.messages
      .map((message) => renderMessage(message, conversation))
      .join("");
    renderSidebar();
    updateComposer();
    if (forceBottom) requestAnimationFrame(() => scrollToBottom(true));
  }

  function updateStreamingMessage(conversationId, messageId) {
    if (
      state.activeConversationId !== conversationId ||
      elements.stream.classList.contains("visible") === false
    ) {
      return;
    }
    const conversation = findConversation(conversationId);
    const message = conversation?.messages.find((item) => item.id === messageId);
    const existing = elements.stream.querySelector(
      `.message[data-message-id="${CSS.escape(messageId)}"]`,
    );
    if (!message || !existing) return;
    const nearBottom = elements.panel.scrollHeight - elements.panel.scrollTop - elements.panel.clientHeight < 180;
    const wrapper = document.createElement("div");
    wrapper.innerHTML = renderMessage(message, conversation, true);
    existing.replaceWith(wrapper.firstElementChild);
    if (nearBottom) scrollToBottom(false);
  }

  function scheduleStreamingRender(conversationId, messageId) {
    state.renderConversationId = conversationId;
    state.renderMessageId = messageId;
    if (state.renderPending) return;
    state.renderPending = true;
    requestAnimationFrame(() => {
      state.renderPending = false;
      updateStreamingMessage(state.renderConversationId, state.renderMessageId);
    });
  }

  function scrollToBottom(force) {
    if (!force) {
      const panel = elements.panel;
      if (panel.scrollHeight - panel.scrollTop - panel.clientHeight > 220) return;
    }
    elements.panel.scrollTo({ top: elements.panel.scrollHeight, behavior: force ? "smooth" : "auto" });
  }

  function updateModelUI() {
    const selected = currentModel();
    const runtime = activeRuntime();
    elements.modelSelect.innerHTML = state.models
      .map((model) => {
        const suffix = model.multimodal ? " · 多模态" : " · 文本";
        return `<option value="${escapeHtml(model.id)}">${escapeHtml(model.name)}${suffix}</option>`;
      })
      .join("");
    if (state.selectedModelId) elements.modelSelect.value = state.selectedModelId;
    elements.modelSelect.disabled = !state.models.length;
    elements.modelSwitcher.classList.toggle("disabled", !state.models.length);

    const status = state.modelStatus?.state || "loading";
    elements.modelState.className = `model-state ${status}`;
    if (status === "ready" && runtime) {
      elements.modelStateText.textContent = `${runtime.device.split("·")[0].trim()} · ${runtime.quantization}`;
    } else if (status === "error") {
      elements.modelStateText.textContent = "模型加载失败";
    } else if (status === "loading") {
      elements.modelStateText.textContent = `正在加载 ${selected?.name || "模型"}…`;
    } else {
      elements.modelStateText.textContent = "等待本地模型";
    }

    const multimodal = Boolean(selected?.multimodal && runtime?.multimodal && status === "ready");
    elements.attachButton.disabled = !multimodal || state.busy;
    elements.sampleImagePrompt.disabled = !selected?.multimodal;
    if (selected) {
      elements.welcomeCopy.textContent = selected.multimodal
        ? `${selected.name} 已接入本地。可以一起推演问题、理解图片，或者把模糊的念头变成清晰的答案。`
        : `${selected.name} 已接入本地。适合快速问答、写作、代码分析与逐步推理。`;
    }

    const chips = [];
    chips.push(`模型 ${selected?.name || "—"}`);
    if (runtime) {
      chips.push(`设备 ${runtime.device}`);
      chips.push(`精度 ${runtime.quantization}`);
      chips.push(`上下文 ${Number(runtime.max_model_len).toLocaleString()} tokens`);
    }
    chips.push(multimodal ? "支持图片" : "文本模式");
    elements.settingsRuntime.innerHTML = chips
      .map((chip) => `<span class="runtime-chip">${escapeHtml(chip)}</span>`)
      .join("");
    updateComposer();
  }

  async function refreshModelStatus({ quiet = true } = {}) {
    try {
      const response = await fetch("/api/status", { cache: "no-store" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const status = await response.json();
      state.modelStatus = status;
      state.models = Array.isArray(status.models) ? status.models : [];
      if (!state.selectedModelId || !state.models.some((model) => model.id === state.selectedModelId)) {
        state.selectedModelId = status.selected_id || state.models[0]?.id || null;
      }
      if (status.selected_id && !state.busy) state.selectedModelId = status.selected_id;
      updateModelUI();
      if (status.state === "loading") scheduleStatusPoll();
      if (status.state === "error" && !quiet) toast(status.error || "模型加载失败", "error");
    } catch (error) {
      state.modelStatus = { state: "error", error: "无法连接本地服务", models: state.models };
      updateModelUI();
      if (!quiet) toast(`无法连接本地服务：${error.message}`, "error");
      scheduleStatusPoll(1800);
    }
  }

  function scheduleStatusPoll(delay = 900) {
    window.clearTimeout(state.statusPollTimer);
    state.statusPollTimer = window.setTimeout(refreshModelStatus, delay);
  }

  async function selectModel(modelId) {
    if (
      !modelId ||
      (modelId === state.selectedModelId && state.modelStatus?.state !== "error")
    ) {
      return;
    }
    if (state.busy) {
      await stopGenerating();
      await waitUntilIdle();
    }
    state.selectedModelId = modelId;
    state.modelStatus = { ...(state.modelStatus || {}), state: "loading", selected_id: modelId };
    updateModelUI();
    try {
      const response = await fetch("/api/models/select", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_id: modelId }),
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(data.error?.message || `HTTP ${response.status}`);
      if (data.status) state.modelStatus = data.status;
      updateModelUI();
      scheduleStatusPoll(350);
    } catch (error) {
      toast(`切换模型失败：${error.message}`, "error");
      await refreshModelStatus();
    }
  }

  function updateComposer() {
    const ready = modelIsReady();
    const hasInput = Boolean(elements.input.value.trim() || state.attachments.length);
    elements.input.disabled = !state.models.length;
    elements.thinkingButton.classList.toggle("active", state.settings.enable_thinking);
    elements.thinkingButton.setAttribute("aria-pressed", String(state.settings.enable_thinking));
    elements.thinkingButton.disabled = !state.models.length;
    elements.sendButton.classList.toggle("stopping", state.busy);
    elements.sendButton.setAttribute("aria-label", state.busy ? "停止生成" : "发送消息");
    elements.sendButton.disabled = state.busy ? false : !ready || !hasInput;
    elements.input.placeholder = ready
      ? currentModel()?.multimodal
        ? "输入问题，或添加图片一起探索…"
        : "输入你想探索的问题…"
      : state.modelStatus?.state === "error"
        ? "模型未就绪，请重新选择模型重试"
        : "模型正在加载，请稍候…";
    const multimodal = Boolean(currentModel()?.multimodal && activeRuntime()?.multimodal && ready);
    elements.attachButton.disabled = !multimodal || state.busy;
  }

  function resizeComposer() {
    elements.input.style.height = "auto";
    elements.input.style.height = `${Math.min(175, Math.max(42, elements.input.scrollHeight))}px`;
  }

  function openSettings() {
    syncSettingsControls();
    updateModelUI();
    elements.settingsDialog.showModal();
  }

  function syncSettingsControls() {
    elements.settingThinking.checked = state.settings.enable_thinking;
    elements.settingSystem.value = state.settings.system_prompt;
    elements.settingTokens.value = String(state.settings.max_tokens);
    elements.settingTemperature.value = String(state.settings.temperature);
    elements.settingTopP.value = String(state.settings.top_p);
    elements.thinkingButton.classList.toggle("active", state.settings.enable_thinking);
    elements.thinkingButton.setAttribute("aria-pressed", String(state.settings.enable_thinking));
  }

  function saveSettingsFromDialog() {
    state.settings = {
      enable_thinking: elements.settingThinking.checked,
      system_prompt: elements.settingSystem.value.slice(0, 20000),
      max_tokens: Math.min(8192, Math.max(64, Number(elements.settingTokens.value) || 2048)),
      temperature: elements.settingTemperature.value,
      top_p: elements.settingTopP.value,
    };
    persistSettings();
    elements.settingsDialog.close();
    updateComposer();
    toast("生成设置已保存");
  }

  function resetSettings() {
    state.settings = { ...DEFAULT_SETTINGS };
    persistSettings();
    toast("已恢复默认设置");
  }

  function toggleThinking() {
    if (!state.models.length) return;
    state.settings.enable_thinking = !state.settings.enable_thinking;
    persistSettings();
    updateComposer();
  }

  function applyTheme(theme) {
    const resolved =
      theme === "dark" || theme === "light"
        ? theme
        : window.matchMedia("(prefers-color-scheme: dark)").matches
          ? "dark"
          : "light";
    document.documentElement.dataset.theme = resolved;
    document.querySelector('meta[name="theme-color"]').content = resolved === "dark" ? "#101715" : "#f3f0e9";
    localStorage.setItem(STORAGE.theme, theme === "auto" ? "auto" : resolved);
  }

  function toggleTheme() {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    applyTheme(next);
  }

  function toast(message, type = "info") {
    const node = document.createElement("div");
    node.className = `toast ${type}`;
    node.innerHTML = `${icon(type === "error" ? "warning" : "info")}<span>${escapeHtml(message)}</span>`;
    elements.toastRegion.append(node);
    window.setTimeout(() => {
      node.style.opacity = "0";
      node.style.transform = "translateY(6px)";
      window.setTimeout(() => node.remove(), 180);
    }, 3200);
  }

  function createConversation() {
    const conversation = {
      id: randomId("chat"),
      title: "新对话",
      createdAt: Date.now(),
      updatedAt: Date.now(),
      messages: [],
    };
    state.conversations.unshift(conversation);
    state.activeConversationId = conversation.id;
    saveConversations();
    renderConversation({ forceBottom: true });
    return conversation;
  }

  function startNewConversation() {
    if (state.busy) stopGenerating();
    state.activeConversationId = null;
    state.attachments = [];
    renderAttachments();
    renderConversation({ forceBottom: true });
    closeSidebar();
    elements.input.focus();
  }

  function activateConversation(id) {
    if (state.busy) {
      toast("请先停止当前回答，再切换对话");
      return;
    }
    if (!findConversation(id)) return;
    state.activeConversationId = id;
    state.attachments = [];
    renderAttachments();
    renderConversation({ forceBottom: true });
    closeSidebar();
  }

  function deleteConversation(id) {
    if (state.busy && state.activeConversationId === id) {
      toast("当前回答生成中，请先停止");
      return;
    }
    const index = state.conversations.findIndex((item) => item.id === id);
    if (index < 0) return;
    state.conversations.splice(index, 1);
    if (state.activeConversationId === id) state.activeConversationId = null;
    saveConversations();
    renderConversation();
  }

  function titleFromMessage(text) {
    const normalized = text.replace(/\s+/g, " ").trim();
    return normalized.length > 24 ? `${normalized.slice(0, 24)}…` : normalized || "图片对话";
  }

  function readFileAsDataUrl(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result));
      reader.onerror = () => reject(new Error("无法读取这个文件"));
      reader.readAsDataURL(file);
    });
  }

  function loadBrowserImage(dataUrl) {
    return new Promise((resolve, reject) => {
      const image = new Image();
      image.onload = () => resolve(image);
      image.onerror = () => reject(new Error("图片格式无法识别"));
      image.src = dataUrl;
    });
  }

  async function optimizeImage(file) {
    const original = await readFileAsDataUrl(file);
    const image = await loadBrowserImage(original);
    const maxEdge = 1600;
    const scale = Math.min(1, maxEdge / Math.max(image.naturalWidth, image.naturalHeight));
    if (scale === 1 && file.size < 900 * 1024) return original;
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(image.naturalWidth * scale));
    canvas.height = Math.max(1, Math.round(image.naturalHeight * scale));
    const context = canvas.getContext("2d", { alpha: false });
    context.fillStyle = "#ffffff";
    context.fillRect(0, 0, canvas.width, canvas.height);
    context.drawImage(image, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL("image/jpeg", 0.86);
  }

  async function addFiles(fileList) {
    const runtime = activeRuntime();
    const model = currentModel();
    if (!model?.multimodal || !runtime?.multimodal || !modelIsReady()) {
      toast("当前模型不支持图片输入，请切换到 Qwen3.5 多模态模型", "error");
      return;
    }
    const files = Array.from(fileList || []);
    if (!files.length) return;
    const remaining = 4 - state.attachments.length;
    if (remaining <= 0) {
      toast("每次最多添加 4 张图片", "error");
      return;
    }
    const accepted = files.slice(0, remaining);
    if (files.length > remaining) toast("每次最多添加 4 张图片");
    for (const file of accepted) {
      if (!/^image\/(png|jpeg|webp|gif)$/i.test(file.type)) {
        toast(`${file.name} 不是支持的图片格式`, "error");
        continue;
      }
      if (file.size > 10 * 1024 * 1024) {
        toast(`${file.name} 超过 10 MB`, "error");
        continue;
      }
      try {
        const dataUrl = await optimizeImage(file);
        state.attachments.push({ name: file.name, data_url: dataUrl });
      } catch (error) {
        toast(`${file.name}：${error.message}`, "error");
      }
    }
    renderAttachments();
    updateComposer();
  }

  function renderAttachments() {
    elements.attachmentTray.classList.toggle("visible", state.attachments.length > 0);
    elements.attachmentTray.innerHTML = state.attachments
      .map(
        (file, index) => `
          <div class="attachment">
            <img src="${escapeHtml(file.data_url)}" alt="${escapeHtml(file.name)}">
            <button type="button" data-remove-attachment="${index}" aria-label="移除 ${escapeHtml(file.name)}">${icon("close")}</button>
          </div>`,
      )
      .join("");
    resizeComposer();
  }

  function clearAttachments() {
    state.attachments = [];
    renderAttachments();
    updateComposer();
  }

  function buildHistory(conversation, beforeMessageId) {
    const targetIndex = conversation.messages.findIndex((item) => item.id === beforeMessageId);
    const source = conversation.messages.slice(0, targetIndex);
    const history = [];
    for (let index = 0; index < source.length - 1; index += 1) {
      const user = source[index];
      const assistant = source[index + 1];
      const completed = !assistant.status || assistant.status === "complete";
      if (
        user.role === "user" &&
        assistant.role === "assistant" &&
        completed &&
        (assistant.content || "").trim()
      ) {
        history.push(
          {
            role: "user",
            content: user.content || (user.attachments?.length ? "请查看图片。" : ""),
          },
          { role: "assistant", content: assistant.content },
        );
        index += 1;
      }
    }
    return history;
  }

  function generationOptions() {
    const temperature = state.settings.temperature === "auto" ? null : Number(state.settings.temperature);
    const topP = state.settings.top_p === "auto" ? null : Number(state.settings.top_p);
    return {
      enable_thinking: state.settings.enable_thinking,
      system_prompt: state.settings.system_prompt,
      max_tokens: state.settings.max_tokens,
      temperature,
      top_p: topP,
    };
  }

  async function streamAssistant(conversation, userMessage, assistantMessage) {
    const requestId = randomId("req");
    const controller = new AbortController();
    state.busy = true;
    state.activeRequest = { id: requestId, controller, cancelled: false, conversation, assistantMessage };
    assistantMessage.status = "streaming";
    updateComposer();
    updateModelUI();

    const history = buildHistory(conversation, userMessage.id);
    history.push({ role: "user", content: userMessage.content });
    const payload = {
      request_id: requestId,
      model_id: state.selectedModelId,
      messages: history,
      images: (userMessage.attachments || []).map((file) => ({
        name: file.name,
        data_url: file.data_url,
      })),
      options: generationOptions(),
    };

    let finished = false;
    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: controller.signal,
      });
      if (!response.ok) {
        const data = await response.json().catch(() => ({}));
        throw new Error(data.error?.message || `请求失败（HTTP ${response.status}）`);
      }
      if (!response.body) throw new Error("浏览器不支持流式响应");
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let newline;
        while ((newline = buffer.indexOf("\n")) >= 0) {
          const line = buffer.slice(0, newline).trim();
          buffer = buffer.slice(newline + 1);
          if (!line) continue;
          let event;
          try {
            event = JSON.parse(line);
          } catch {
            continue;
          }
          if (event.type === "thinking") {
            assistantMessage.thinking += event.text || "";
            scheduleStreamingRender(conversation.id, assistantMessage.id);
          } else if (event.type === "delta") {
            assistantMessage.content += event.text || "";
            scheduleStreamingRender(conversation.id, assistantMessage.id);
          } else if (event.type === "start") {
            if (event.dropped_messages > 0) toast(`已为当前问题自动省略最早的 ${event.dropped_messages} 条消息`);
          } else if (event.type === "done") {
            assistantMessage.status = "complete";
            assistantMessage.stats = {
              tokens_per_second: Number(event.tokens_per_second) || 0,
              completion_tokens: Number(event.completion_tokens) || 0,
              prompt_tokens: Number(event.prompt_tokens) || 0,
              elapsed_seconds: Number(event.elapsed_seconds) || 0,
            };
            finished = true;
          } else if (event.type === "cancelled") {
            assistantMessage.status = "cancelled";
            finished = true;
          } else if (event.type === "error") {
            throw new Error(event.message || "模型生成失败");
          }
        }
      }
      if (!finished) {
        if (state.activeRequest?.cancelled) assistantMessage.status = "cancelled";
        else throw new Error("生成流意外中断，请重试。");
      }
    } catch (error) {
      if (state.activeRequest?.cancelled || error.name === "AbortError") {
        assistantMessage.status = "cancelled";
      } else {
        assistantMessage.status = "error";
        assistantMessage.error = error.message || String(error);
      }
    } finally {
      assistantMessage.updatedAt = Date.now();
      conversation.updatedAt = Date.now();
      state.busy = false;
      state.activeRequest = null;
      saveConversations();
      if (state.activeConversationId === conversation.id) {
        renderConversation({ forceBottom: true });
      }
      renderSidebar();
      updateComposer();
      updateModelUI();
    }
  }

  async function sendCurrentMessage() {
    if (state.busy) {
      await stopGenerating();
      return;
    }
    const text = elements.input.value.trim();
    const attachments = state.attachments.map((file) => ({ ...file }));
    if (!text && !attachments.length) return;
    if (!modelIsReady()) {
      toast(state.modelStatus?.error || "模型尚未就绪", "error");
      return;
    }
    let conversation = activeConversation();
    if (!conversation) conversation = createConversation();
    const now = Date.now();
    const userMessage = {
      id: randomId("msg"),
      role: "user",
      content: text || "请描述这张图片，并指出最值得注意的内容。",
      attachments,
      createdAt: now,
    };
    const assistantMessage = {
      id: randomId("msg"),
      role: "assistant",
      content: "",
      thinking: "",
      status: "streaming",
      modelName: currentModel()?.name || "本地模型",
      createdAt: now + 1,
    };
    if (conversation.title === "新对话") conversation.title = titleFromMessage(userMessage.content);
    conversation.messages.push(userMessage, assistantMessage);
    conversation.updatedAt = now;
    const conversationIndex = state.conversations.indexOf(conversation);
    if (conversationIndex > 0) {
      state.conversations.splice(conversationIndex, 1);
      state.conversations.unshift(conversation);
    }
    elements.input.value = "";
    resizeComposer();
    clearAttachments();
    saveConversations();
    renderConversation({ forceBottom: true });
    await streamAssistant(conversation, userMessage, assistantMessage);
  }

  async function stopGenerating() {
    const active = state.activeRequest;
    if (!active || active.cancelled) return;
    active.cancelled = true;
    elements.sendButton.disabled = true;
    try {
      await fetch("/api/cancel", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ request_id: active.id }),
      });
    } catch {
      // The stream can still finish naturally if the local server is briefly busy.
    }
    window.setTimeout(() => {
      if (state.activeRequest?.id === active.id) active.controller.abort();
    }, 7000);
  }

  function waitUntilIdle(timeout = 9000) {
    return new Promise((resolve) => {
      const started = Date.now();
      const check = () => {
        if (!state.busy || Date.now() - started >= timeout) resolve();
        else window.setTimeout(check, 80);
      };
      check();
    });
  }

  async function regenerate(messageId) {
    if (state.busy) {
      toast("请先停止当前回答");
      return;
    }
    const conversation = activeConversation();
    if (!conversation) return;
    const index = conversation.messages.findIndex((message) => message.id === messageId);
    if (index < 1 || conversation.messages[index].role !== "assistant") return;
    let userIndex = index - 1;
    while (userIndex >= 0 && conversation.messages[userIndex].role !== "user") userIndex -= 1;
    if (userIndex < 0) return;
    const userMessage = conversation.messages[userIndex];
    const replacement = {
      id: randomId("msg"),
      role: "assistant",
      content: "",
      thinking: "",
      status: "streaming",
      modelName: currentModel()?.name || "本地模型",
      createdAt: Date.now(),
    };
    conversation.messages.splice(index, 1, replacement);
    saveConversations();
    renderConversation({ forceBottom: true });
    await streamAssistant(conversation, userMessage, replacement);
  }

  async function copyText(text, button) {
    try {
      await navigator.clipboard.writeText(text);
      if (button) {
        const label = button.querySelector("span");
        const previous = label?.textContent || "复制";
        if (label) label.textContent = "已复制";
        window.setTimeout(() => {
          if (label) label.textContent = previous;
        }, 1300);
      }
    } catch {
      toast("浏览器未允许访问剪贴板", "error");
    }
  }

  function exportConversation() {
    const conversation = activeConversation();
    if (!conversation) {
      toast("当前还没有可导出的对话");
      return;
    }
    const exported = {
      title: conversation.title,
      exportedAt: new Date().toISOString(),
      model: currentModel()?.name || null,
      messages: conversation.messages.map((message) => ({
        role: message.role,
        content: message.content,
        reasoning: message.thinking || undefined,
        attachments: message.attachments?.map((file) => file.name) || undefined,
      })),
    };
    const blob = new Blob([JSON.stringify(exported, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${conversation.title.replace(/[\\/:*?"<>|]/g, "-") || "qwen-chat"}.json`;
    link.click();
    URL.revokeObjectURL(url);
    toast("当前对话已导出");
  }

  function openSidebar() {
    elements.shell.classList.add("sidebar-open");
  }

  function closeSidebar() {
    elements.shell.classList.remove("sidebar-open");
  }

  function bindEvents() {
    elements.newChat.addEventListener("click", startNewConversation);
    elements.mobileMenu.addEventListener("click", openSidebar);
    elements.sidebarClose.addEventListener("click", closeSidebar);
    elements.sidebarScrim.addEventListener("click", closeSidebar);

    elements.conversationList.addEventListener("click", (event) => {
      const deleteButton = event.target.closest("[data-delete-conversation]");
      if (deleteButton) {
        event.stopPropagation();
        deleteConversation(deleteButton.dataset.deleteConversation);
        return;
      }
      const item = event.target.closest("[data-conversation-id]");
      if (item) activateConversation(item.dataset.conversationId);
    });

    elements.modelSelect.addEventListener("change", () => selectModel(elements.modelSelect.value));
    elements.input.addEventListener("input", () => {
      resizeComposer();
      updateComposer();
    });
    elements.input.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
        event.preventDefault();
        if (!state.busy) elements.composerForm.requestSubmit();
      }
    });
    elements.composerForm.addEventListener("submit", (event) => {
      event.preventDefault();
      sendCurrentMessage();
    });
    elements.thinkingButton.addEventListener("click", toggleThinking);
    elements.attachButton.addEventListener("click", () => elements.imageInput.click());
    elements.imageInput.addEventListener("change", async () => {
      await addFiles(elements.imageInput.files);
      elements.imageInput.value = "";
    });
    elements.attachmentTray.addEventListener("click", (event) => {
      const button = event.target.closest("[data-remove-attachment]");
      if (!button) return;
      state.attachments.splice(Number(button.dataset.removeAttachment), 1);
      renderAttachments();
      updateComposer();
    });
    elements.promptGrid.addEventListener("click", (event) => {
      const card = event.target.closest("[data-prompt]");
      if (card) {
        elements.input.value = card.dataset.prompt;
        resizeComposer();
        updateComposer();
        elements.input.focus();
      }
    });
    elements.sampleImagePrompt.addEventListener("click", () => {
      if (elements.sampleImagePrompt.disabled) return;
      if (!modelIsReady()) {
        toast("等待模型加载完成后即可添加图片");
        return;
      }
      elements.imageInput.click();
    });

    elements.input.addEventListener("paste", (event) => {
      const files = Array.from(event.clipboardData?.files || []).filter((file) => file.type.startsWith("image/"));
      if (files.length) {
        event.preventDefault();
        addFiles(files);
      }
    });
    window.addEventListener("dragenter", (event) => {
      if (!Array.from(event.dataTransfer?.types || []).includes("Files")) return;
      event.preventDefault();
      state.dragDepth += 1;
      elements.composerDock.classList.add("dragging");
      elements.composerDock.querySelector(".composer").classList.add("dragging");
    });
    window.addEventListener("dragover", (event) => {
      if (state.dragDepth) event.preventDefault();
    });
    window.addEventListener("dragleave", (event) => {
      if (!state.dragDepth) return;
      state.dragDepth = Math.max(0, state.dragDepth - 1);
      if (!state.dragDepth) {
        elements.composerDock.classList.remove("dragging");
        elements.composerDock.querySelector(".composer").classList.remove("dragging");
      }
    });
    window.addEventListener("drop", (event) => {
      if (!state.dragDepth) return;
      event.preventDefault();
      state.dragDepth = 0;
      elements.composerDock.classList.remove("dragging");
      elements.composerDock.querySelector(".composer").classList.remove("dragging");
      addFiles(event.dataTransfer?.files);
    });

    elements.stream.addEventListener("click", async (event) => {
      const copyCode = event.target.closest("[data-copy-code]");
      if (copyCode) {
        const code = copyCode.closest(".code-block")?.querySelector("code")?.textContent || "";
        await copyText(code, copyCode);
        return;
      }
      const action = event.target.closest("[data-action]");
      if (!action) return;
      const conversation = activeConversation();
      const message = conversation?.messages.find((item) => item.id === action.dataset.messageId);
      if (!message) return;
      if (action.dataset.action === "copy") {
        await copyText(message.content, action);
      } else if (action.dataset.action === "regenerate") {
        regenerate(message.id);
      }
    });

    [elements.settingsButton, elements.topSettingsButton].forEach((button) =>
      button.addEventListener("click", openSettings),
    );
    elements.settingsForm.addEventListener("submit", (event) => {
      event.preventDefault();
      saveSettingsFromDialog();
    });
    elements.resetSettings.addEventListener("click", resetSettings);
    elements.settingsClose.addEventListener("click", () => elements.settingsDialog.close());
    elements.settingsDialog.addEventListener("click", (event) => {
      if (event.target === elements.settingsDialog) elements.settingsDialog.close();
    });
    elements.themeButton.addEventListener("click", toggleTheme);
    elements.exportButton.addEventListener("click", exportConversation);

    window.addEventListener("keydown", (event) => {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        startNewConversation();
      }
      if (event.key === "Escape") closeSidebar();
    });
    window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
      if (localStorage.getItem(STORAGE.theme) === "auto") applyTheme("auto");
    });
  }

  async function initialize() {
    applyTheme(localStorage.getItem(STORAGE.theme) || "auto");
    bindEvents();
    syncSettingsControls();
    renderAttachments();
    renderConversation();
    await refreshModelStatus({ quiet: false });
    elements.input.focus();
  }

  initialize();
})();
