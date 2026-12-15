(() => {
  'use strict';

  const chatEl = document.getElementById('chat');
  const messagesEl = document.getElementById('messages');
  const welcomeEl = document.getElementById('welcome');
  const examplesEl = document.getElementById('examples');
  const formEl = document.getElementById('composer');
  const inputEl = document.getElementById('input');
  const sendBtn = document.getElementById('send');
  const sendIcon = document.getElementById('send-icon');
  const stopIcon = document.getElementById('stop-icon');
  const modelBadge = document.getElementById('model-badge');
  const modelSwitchEl = document.getElementById('model-switch');
  const modelText = document.getElementById('model-text');
  const footnoteEl = document.getElementById('footnote');

  const UNK_ID = 1;
  const MODEL_KEY = 'chat.model';

  const finePointer = window.matchMedia('(pointer: fine)').matches;

  let busy = false;
  let controller = null;
  let follow = true;
  let models = [];
  let activeModel = null;
  let maxTokens = 100;

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function nearBottom() {
    return chatEl.scrollHeight - chatEl.scrollTop - chatEl.clientHeight < 90;
  }

  function scrollToBottom(force = false) {
    if (force || follow) {
      chatEl.scrollTop = chatEl.scrollHeight;
    }
  }

  chatEl.addEventListener('scroll', () => { follow = nearBottom(); }, { passive: true });

  /* ---------- composer ---------- */

  function autoResize() {
    inputEl.style.height = 'auto';
    inputEl.style.height = `${Math.min(inputEl.scrollHeight, 190)}px`;
  }

  inputEl.addEventListener('input', autoResize);
  inputEl.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      if (!busy) formEl.requestSubmit();
    }
  });

  function setBusy(value) {
    busy = value;
    sendBtn.type = value ? 'button' : 'submit';
    sendBtn.classList.toggle('stopping', value);
    sendIcon.hidden = value;
    stopIcon.hidden = !value;
    sendBtn.setAttribute('aria-label', value ? '停止生成' : '开始翻译');
    sendBtn.title = value ? '停止生成' : '翻译';
    modelSwitchEl.querySelectorAll('.model-option').forEach((button) => {
      button.disabled = value;
    });
  }

  sendBtn.addEventListener('click', (event) => {
    if (busy) {
      event.preventDefault();
      if (controller) controller.abort();
    }
  });

  formEl.addEventListener('submit', (event) => {
    event.preventDefault();
    if (busy) return;
    const text = inputEl.value.trim();
    if (!text) {
      if (finePointer) inputEl.focus();
      return;
    }
    inputEl.value = '';
    autoResize();
    translate(text);
  });

  /* ---------- model status, switch & examples ---------- */

  function modelDetails(model) {
    const vocab = Array.isArray(model.vocab_sizes) ? model.vocab_sizes : [];
    return [
      `检查点：${model.checkpoint}`,
      `嵌入 ${model.embedding_dim} · 隐藏 ${model.hidden_dim} · ${model.num_layers} 层`,
      model.epoch ? `训练轮次：${model.epoch}` : '',
      vocab.length === 2 ? `词表：${vocab[0].toLocaleString()} / ${vocab[1].toLocaleString()}` : '',
    ].filter(Boolean);
  }

  function storedModel() {
    try {
      return window.localStorage.getItem(MODEL_KEY);
    } catch {
      return null;
    }
  }

  function rememberModel(id) {
    try {
      window.localStorage.setItem(MODEL_KEY, id);
    } catch {
      /* private mode: the choice simply is not persisted */
    }
  }

  function modelName(id) {
    const model = models.find((item) => item.id === id);
    return model ? model.name : String(id || '').toUpperCase();
  }

  function renderModelSwitch() {
    modelSwitchEl.replaceChildren();
    modelSwitchEl.hidden = models.length < 2;
    models.forEach((model) => {
      const button = el('button', 'model-option', model.name);
      button.type = 'button';
      button.dataset.model = model.id;
      button.title = modelDetails(model).join('\n');
      button.addEventListener('click', () => selectModel(model.id));
      modelSwitchEl.append(button);
    });
  }

  function applyModel() {
    const model = models.find((item) => item.id === activeModel) || models[0];
    if (!model) return;
    activeModel = model.id;
    modelBadge.classList.remove('offline');
    modelText.textContent =
      `${model.name} · ${model.src_name} → ${model.tgt_name} · ${model.device.toUpperCase()}`;
    modelBadge.title = modelDetails(model).join('\n');
    footnoteEl.textContent = `逐词贪心解码 · 最多 ${maxTokens} 个词元 · 模型完全在本地运行`;
    modelSwitchEl.querySelectorAll('.model-option').forEach((button) => {
      const selected = button.dataset.model === activeModel;
      button.classList.toggle('active', selected);
      button.setAttribute('aria-pressed', String(selected));
      button.disabled = busy;
    });
  }

  function selectModel(id) {
    if (busy || id === activeModel || !models.some((item) => item.id === id)) return;
    activeModel = id;
    rememberModel(id);
    applyModel();
    if (finePointer) inputEl.focus();
  }

  fetch('/api/status')
    .then((response) => {
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      return response.json();
    })
    .then((data) => {
      models = Array.isArray(data.models) ? data.models.filter((model) => model && model.id) : [];
      const preferred = storedModel();
      const available = (id) => models.some((model) => model.id === id);
      if (available(preferred)) {
        activeModel = preferred;
      } else if (available(data.default_model)) {
        activeModel = data.default_model;
      } else {
        activeModel = models.length ? models[0].id : null;
      }
      maxTokens = data.max_length || (models[0] && models[0].max_length) || 100;
      renderModelSwitch();
      applyModel();
      renderExamples(data.examples || []);
    })
    .catch(() => {
      modelBadge.classList.add('offline');
      modelText.textContent = '模型未连接';
      modelBadge.title = '无法读取 /api/status，请确认 chat_app.py 仍在运行';
      renderExamples(['Thank you very much.']);
    });

  function renderExamples(examples) {
    examplesEl.replaceChildren();
    examples.forEach((sentence) => {
      const button = el('button', 'example');
      button.type = 'button';
      button.append(el('span', '', sentence));
      button.title = `试用：${sentence}`;
      button.addEventListener('click', () => {
        if (busy) return;
        inputEl.value = sentence;
        autoResize();
        if (finePointer) inputEl.focus();
        formEl.requestSubmit();
      });
      examplesEl.append(button);
    });
  }

  /* ---------- conversation ---------- */

  function translate(text) {
    welcomeEl.classList.add('hidden');
    addUserMessage(text);
    const bot = createBotMessage(activeModel);
    setBusy(true);
    follow = true;
    scrollToBottom(true);

    controller = new AbortController();
    streamTranslation(text, bot, controller.signal, activeModel)
      .catch((error) => {
        if (error.name === 'AbortError') {
          bot.stop();
        } else {
          bot.fail(error.message || '请求失败，请稍后重试');
        }
      })
      .finally(() => {
        controller = null;
        setBusy(false);
        if (finePointer) inputEl.focus();
      });
  }

  function addUserMessage(text) {
    const article = el('article', 'msg user');
    const bubble = el('div', 'bubble', text);
    article.append(bubble);
    messagesEl.append(article);
    scrollToBottom(true);
  }

  function createBotMessage(modelId) {
    const startedAt = performance.now();
    const article = el('article', 'msg bot');
    const avatar = el('div', 'avatar', '译');
    avatar.setAttribute('aria-hidden', 'true');
    const content = el('div', 'content');

    const details = document.createElement('details');
    details.className = 'thinking is-thinking';
    details.open = true;

    const summary = document.createElement('summary');
    const dots = el('span', 'dots');
    dots.append(el('i'), el('i'), el('i'));
    const check = el('span', 'check', '✓');
    const title = el('span', 'thinking-title', '正在思考…');
    const modelTag = el('span', 'msg-model', modelName(modelId));
    if (modelId) modelTag.dataset.model = modelId;
    const meta = el('span', 'thinking-meta', '思考中 · 0.0s');
    const chevron = el('span', 'chevron', '›');
    summary.append(dots, check, title, modelTag, meta, chevron);

    const body = el('div', 'thinking-body');
    const hint = el('div', 'thinking-hint', '正在读取输入…');
    const linesEl = el('div', 'lines');
    body.append(hint, linesEl);
    details.append(summary, body);

    const answer = el('div', 'answer');
    const answerText = el('div', 'answer-text streaming');
    const actions = el('div', 'answer-actions');
    actions.hidden = true;
    const copyButton = el('button', 'copy', '复制译文');
    copyButton.type = 'button';
    const answerMeta = el('span', 'answer-meta', '');
    actions.append(copyButton, answerMeta);
    answer.append(answerText, actions);

    content.append(details, answer);
    article.append(avatar, content);
    messagesEl.append(article);

    const state = {
      answers: [],
      blocks: new Map(),
      tokens: 0,
      truncated: false,
      done: false,
      totalLines: 0,
      processedLines: 0,
    };

    const timer = window.setInterval(() => {
      if (state.done) return;
      const seconds = (performance.now() - startedAt) / 1000;
      meta.textContent = state.tokens
        ? `${state.tokens} 个词元 · ${seconds.toFixed(1)}s`
        : `思考中 · ${seconds.toFixed(1)}s`;
    }, 200);

    function stopTimer() {
      window.clearInterval(timer);
    }

    function renderAnswer() {
      const text = state.answers
        .map((value) => (typeof value === 'string' ? value : ''))
        .join('\n')
        .replace(/^\n+|\n+$/g, '');
      answerText.textContent = text;
    }

    function setMeta(text) {
      meta.textContent = text;
    }

    function currentMeta() {
      const seconds = (performance.now() - startedAt) / 1000;
      return `${state.tokens} 个词元 · ${seconds.toFixed(1)}s`;
    }

    function ensureBlock(event) {
      let block = state.blocks.get(event.line);
      if (block) return block;

      const wrapper = el('div', 'line-block');
      const head = el('div', 'line-head');
      head.append(el('span', 'line-no', event.total > 1 ? `句子 ${event.order}/${event.total}` : '原文'));
      const status = el('span', 'line-status', '编码中…');
      head.append(status);

      const strip = el('div', 'src-strip');
      const spans = event.tokens.map((token, index) => {
        const span = el('span', 'src-token', token);
        if (event.ids && event.ids[index] === UNK_ID) span.classList.add('unk');
        span.title = token;
        strip.append(span);
        return span;
      });

      const timeline = el('div', 'timeline');
      wrapper.append(head, strip, timeline);
      linesEl.append(wrapper);

      block = { wrapper, status, strip, spans, timeline, tokens: event.tokens };
      block.lastAttention = null;
      block.pinnedAttention = null;
      block.pinnedRow = null;
      timeline.addEventListener('mouseleave', () => {
        if (block.pinnedAttention || block.lastAttention) {
          heat(block, block.pinnedAttention || block.lastAttention);
        }
      });
      state.blocks.set(event.line, block);
      return block;
    }

    function heat(block, attention) {
      block.spans.forEach((span, index) => {
        const weight = attention[index] || 0;
        const alpha = Math.min(0.8, 0.07 + weight * 0.95);
        const unknown = span.classList.contains('unk');
        span.style.background = unknown
          ? `rgba(248, 113, 113, ${(0.08 + weight * 0.6).toFixed(3)})`
          : `rgba(129, 140, 248, ${alpha.toFixed(3)})`;
        span.style.color = weight > 0.4 ? '#f1f5ff' : weight > 0.12 ? '#c7d2fe' : '';
        span.title = `${span.textContent} · 注意力 ${(weight * 100).toFixed(1)}%`;
      });
    }

    function topAttention(attention, tokens, limit) {
      const ranked = [];
      attention.forEach((weight, index) => {
        if (tokens[index] !== undefined) ranked.push({ token: tokens[index], weight });
      });
      ranked.sort((left, right) => right.weight - left.weight);
      return ranked.filter((item) => item.weight > 0.015).slice(0, limit);
    }

    function addStep(block, event) {
      const row = el('div', 'step');
      row.append(el('span', 'step-no', String(event.step).padStart(2, '0')));

      const token = el('span', 'step-token', event.token);
      if (event.token === '<unk>') token.classList.add('unk');
      token.title = event.token;

      const probability = el('span', 'step-prob');
      const bar = el('span', 'bar');
      const fill = document.createElement('i');
      fill.style.width = `${Math.max(2, Math.min(100, event.prob * 100))}%`;
      bar.append(fill);
      probability.append(bar, el('span', 'pct', `${Math.round(event.prob * 100)}%`));

      const focus = el('span', 'step-focus');
      const top = topAttention(event.attention || [], block.tokens, 3);
      if (top.length) {
        focus.append(document.createTextNode('← '));
        top.forEach((item, index) => {
          if (index) focus.append(document.createTextNode(' · '));
          focus.append(el('b', '', item.token), document.createTextNode(` ${Math.round(item.weight * 100)}%`));
        });
      } else {
        focus.textContent = '—';
      }

      row.append(token, probability, focus);
      row.title = '点击固定这一步的注意力，悬停可快速预览';

      const attention = event.attention || [];
      block.lastAttention = attention;
      row.addEventListener('mouseenter', () => heat(block, attention));
      row.addEventListener('click', () => {
        if (block.pinnedRow === row) {
          block.pinnedRow = null;
          block.pinnedAttention = null;
          row.classList.remove('active');
          heat(block, block.lastAttention);
          return;
        }
        if (block.pinnedRow) block.pinnedRow.classList.remove('active');
        block.pinnedRow = row;
        block.pinnedAttention = attention;
        row.classList.add('active');
        heat(block, attention);
      });

      block.timeline.append(row);
      if (block.timeline.children.length > 600) block.timeline.firstElementChild.remove();
      const timelineNearBottom = block.timeline.scrollHeight - block.timeline.scrollTop - block.timeline.clientHeight < 48;
      if (timelineNearBottom) block.timeline.scrollTop = block.timeline.scrollHeight;
    }

    function handle(event) {
      if (state.done) return;
      switch (event.type) {
        case 'thinking': {
          state.totalLines = event.total_lines;
          state.answers = new Array(event.total_lines).fill('');
          if (event.model) {
            modelTag.textContent = modelName(event.model);
            modelTag.dataset.model = event.model;
          }
          hint.textContent = event.lines > 1
            ? `正在分词并编码 ${event.lines} 行输入…`
            : '正在分词并编码输入…';
          break;
        }
        case 'line': {
          const block = ensureBlock(event);
          block.status.textContent = '解码中…';
          hint.textContent = event.total > 1
            ? `第 ${event.order}/${event.total} 句：已编码 ${event.tokens.length} 个词元，开始解码…`
            : `已编码 ${event.tokens.length} 个词元，开始解码…`;
          break;
        }
        case 'token': {
          const block = state.blocks.get(event.line);
          if (!block) break;
          state.tokens += 1;
          addStep(block, event);
          if (!block.pinnedAttention && !block.timeline.matches(':hover')) {
            heat(block, event.attention || []);
          }
          state.answers[event.line] = event.text;
          renderAnswer();
          setMeta(currentMeta());
          block.status.textContent = `已生成 ${event.step} 个词元`;
          break;
        }
        case 'line_done': {
          const block = state.blocks.get(event.line);
          if (block) {
            block.status.textContent = event.truncated
              ? `达到 ${event.tokens.length} 个词元上限`
              : `完成 · ${event.seconds.toFixed(2)}s`;
          }
          state.answers[event.line] = event.translation;
          state.processedLines += 1;
          if (event.truncated) state.truncated = true;
          renderAnswer();
          break;
        }
        case 'done': {
          finish(event);
          break;
        }
        default:
          break;
      }
      scrollToBottom();
    }

    function finish(event) {
      if (state.done) return;
      state.done = true;
      stopTimer();
      if (Array.isArray(event.translations)) {
        state.answers = event.translations.slice();
      }
      renderAnswer();

      details.classList.remove('is-thinking');
      details.classList.add('is-done');
      title.textContent = '思考完成';
      const seconds = Number(event.seconds) || 0;
      setMeta(`${state.tokens} 个词元 · ${seconds.toFixed(2)}s`);
      hint.textContent = state.processedLines > 1
        ? `已按行翻译 ${state.processedLines} 句 · 悬停解码步骤可回看注意力`
        : '逐词贪心解码 · 悬停解码步骤可回看该步注意力';

      answerText.classList.remove('streaming');
      actions.hidden = false;
      const parts = [`${seconds.toFixed(2)}s`, `${state.tokens} 个词元`];
      if (state.truncated) parts.push('达到长度上限');
      answerMeta.textContent = parts.join(' · ');

      const unknownCount = (answerText.textContent.match(/<unk>/g) || []).length;
      if (unknownCount) {
        const warning = el('div', 'unk-warning',
          `译文含 ${unknownCount} 个未登录词（<unk>），可尝试换一种说法。`);
        answer.append(warning);
      }

      copyButton.addEventListener('click', () => {
        copyAnswer(answerText.textContent, copyButton);
      });
      scrollToBottom();
    }

    function stop() {
      if (state.done) return;
      state.done = true;
      stopTimer();
      details.classList.remove('is-thinking');
      details.classList.add('is-done');
      dots.hidden = true;
      check.textContent = '■';
      check.style.color = '#94a3b8';
      title.textContent = '已停止生成';
      setMeta(currentMeta());
      hint.textContent = '生成已停止，保留已解码的部分结果';
      answerText.classList.remove('streaming');
      actions.hidden = !answerText.textContent.trim();
      answerMeta.textContent = '已停止';
      copyButton.addEventListener('click', () => {
        copyAnswer(answerText.textContent, copyButton);
      });
      scrollToBottom();
    }

    function fail(message) {
      if (state.done) return;
      state.done = true;
      stopTimer();
      details.classList.remove('is-thinking');
      details.classList.add('is-done', 'is-error');
      dots.hidden = true;
      check.textContent = '✕';
      check.style.color = '#f87171';
      title.textContent = '翻译失败';
      setMeta('请求未完成');
      hint.textContent = '请检查终端中的 chat_app.py 日志';
      answer.classList.add('error');
      answerText.classList.remove('streaming');
      answerText.textContent = '';
      const errorBox = el('div', 'error-text', message);
      answer.insertBefore(errorBox, actions);
      scrollToBottom();
    }

    return { handle, fail, stop };
  }

  async function copyAnswer(text, button) {
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const area = document.createElement('textarea');
      area.value = text;
      area.style.position = 'fixed';
      area.style.opacity = '0';
      document.body.append(area);
      area.select();
      document.execCommand('copy');
      area.remove();
    }
    button.textContent = '已复制';
    button.classList.add('done');
    window.setTimeout(() => {
      button.textContent = '复制译文';
      button.classList.remove('done');
    }, 1600);
  }

  async function streamTranslation(text, bot, signal, model) {
    const response = await fetch('/api/translate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, model }),
      signal,
    });

    if (!response.ok) {
      let message = `请求失败（HTTP ${response.status}）`;
      try {
        const payload = await response.json();
        if (payload && payload.error) message = payload.error;
      } catch {
        /* keep the generic message */
      }
      throw new Error(message);
    }
    if (!response.body) throw new Error('浏览器不支持流式响应');

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let boundary = buffer.indexOf('\n\n');
      while (boundary !== -1) {
        const chunk = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);
        for (const line of chunk.split('\n')) {
          if (!line.startsWith('data:')) continue;
          const data = line.slice(5).trim();
          if (!data) continue;
          const event = JSON.parse(data);
          if (event.type === 'error') throw new Error(event.message || '翻译失败');
          bot.handle(event);
        }
        boundary = buffer.indexOf('\n\n');
      }
    }
  }

  if (finePointer) inputEl.focus();
  autoResize();
})();
