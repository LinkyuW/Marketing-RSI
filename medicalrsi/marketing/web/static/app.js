const STORE_KEY = "marketingrsi.chat.v1";
const THEME_KEY = "marketingrsi.theme";
const $ = (selector) => document.querySelector(selector);

const elements = {
  sidebar: $("#sidebar"),
  overlay: $("#sidebarOverlay"),
  conversationList: $("#conversationList"),
  newChat: $("#newChatButton"),
  menu: $("#menuButton"),
  sidebarClose: $("#sidebarClose"),
  theme: $("#themeButton"),
  aboutData: $("#aboutDataButton"),
  sourceType: $("#sidebarSourceType"),
  sourceDetail: $("#sidebarSourceDetail"),
  datasetPill: $("#datasetPill"),
  topbarSubtitle: $("#topbarSubtitle"),
  notice: $("#noticeBar"),
  noticeText: $("#noticeText"),
  modelSelect: $("#modelSelect"),
  promptGrid: $("#promptGrid"),
  emptyState: $("#emptyState"),
  messageList: $("#messageList"),
  chatScroll: $("#chatScroll"),
  composer: $("#composerForm"),
  input: $("#messageInput"),
  send: $("#sendButton"),
  feedbackCenter: $("#feedbackCenterButton"),
  feedbackCount: $("#feedbackCount"),
  feedbackDialog: $("#feedbackDialog"),
  feedbackForm: $("#feedbackForm"),
  feedbackClose: $("#feedbackClose"),
  feedbackCancel: $("#feedbackCancel"),
  feedbackOriginal: $("#feedbackOriginal"),
  feedbackCategory: $("#feedbackCategory"),
  feedbackIssue: $("#feedbackIssue"),
  feedbackCorrection: $("#feedbackCorrection"),
  feedbackError: $("#feedbackError"),
  feedbackSubmit: $("#feedbackSubmit"),
  reviewDialog: $("#reviewDialog"),
  reviewClose: $("#reviewClose"),
  reviewSummary: $("#reviewSummary"),
  feedbackList: $("#feedbackList"),
};

function uid() {
  return globalThis.crypto?.randomUUID?.() || `${Date.now()}-${Math.random().toString(36).slice(2)}`;
}

function safeRead(key, fallback) {
  try { return JSON.parse(localStorage.getItem(key)) ?? fallback; }
  catch { return fallback; }
}

function makeConversation() {
  return { id: uid(), title: "新对话", messages: [], updatedAt: Date.now() };
}

const stored = safeRead(STORE_KEY, {});
const conversations = Array.isArray(stored.conversations)
  ? stored.conversations.filter((row) => row && typeof row.id === "string" && Array.isArray(row.messages)).slice(0, 25)
  : [];
if (!conversations.length) conversations.push(makeConversation());

const state = {
  conversations,
  activeId: conversations.some((row) => row.id === stored.activeId) ? stored.activeId : conversations[0].id,
  model: typeof stored.model === "string" ? stored.model : "gemma",
  status: null,
  busy: false,
  feedbackTarget: null,
};

function activeConversation() {
  return state.conversations.find((row) => row.id === state.activeId) || state.conversations[0];
}

function persist() {
  try {
    const slim = state.conversations.slice(0, 25).map((conversation) => ({
      ...conversation,
      messages: conversation.messages.slice(-80),
    }));
    localStorage.setItem(STORE_KEY, JSON.stringify({ conversations: slim, activeId: state.activeId, model: state.model }));
  } catch { /* A private browser window can deny storage. Chat still works. */ }
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function closeSidebar() { document.body.classList.remove("sidebar-open"); }

function newChat() {
  if (state.busy) return;
  const current = activeConversation();
  if (current.messages.length) {
    const next = makeConversation();
    state.conversations.unshift(next);
    state.activeId = next.id;
  }
  elements.input.value = "";
  resizeInput();
  render();
  persist();
  closeSidebar();
  elements.input.focus();
}

function deleteConversation(id) {
  if (state.busy) return;
  state.conversations = state.conversations.filter((row) => row.id !== id);
  if (!state.conversations.length) state.conversations.push(makeConversation());
  if (state.activeId === id) state.activeId = state.conversations[0].id;
  render();
  persist();
}

function renderSidebar() {
  const list = elements.conversationList;
  list.replaceChildren();
  const ordered = [...state.conversations].sort((a, b) => b.updatedAt - a.updatedAt);
  for (const conversation of ordered) {
    const entry = element("div", "conversation-entry");
    const button = element("button", `conversation-item${conversation.id === state.activeId ? " active" : ""}`);
    button.type = "button";
    button.setAttribute("aria-label", `打开对话：${conversation.title}`);
    const icon = element("span");
    icon.setAttribute("aria-hidden", "true");
    icon.textContent = "◧";
    const name = element("span", "conversation-name", conversation.title);
    button.append(icon, name);
    button.addEventListener("click", () => {
      if (state.busy) return;
      state.activeId = conversation.id;
      render();
      persist();
      closeSidebar();
    });
    const remove = element("button", "conversation-delete", "×");
    remove.type = "button";
    remove.setAttribute("aria-label", `删除对话：${conversation.title}`);
    remove.addEventListener("click", () => deleteConversation(conversation.id));
    entry.append(button, remove);
    list.append(entry);
  }
}

function addInline(parent, text) {
  const markup = /(\*\*([^*]+)\*\*|`([^`]+)`)/g;
  let offset = 0;
  for (const match of text.matchAll(markup)) {
    if (match.index > offset) parent.append(document.createTextNode(text.slice(offset, match.index)));
    parent.append(element(match[2] ? "strong" : "code", "", match[2] || match[3]));
    offset = match.index + match[0].length;
  }
  if (offset < text.length) parent.append(document.createTextNode(text.slice(offset)));
}

function addParagraphs(parent, text) {
  let list = null;
  for (const line of String(text || "").split(/\r?\n/)) {
    const content = line.trim();
    if (!content) { list = null; continue; }
    const ordered = content.match(/^(\d+)[.)]\s+(.+)$/);
    const unordered = content.match(/^[-*]\s+(.+)$/);
    if (ordered || unordered) {
      const type = ordered ? "ol" : "ul";
      if (!list || list.tagName.toLowerCase() !== type) {
        list = element(type);
        if (ordered) list.start = Number(ordered[1]);
        parent.append(list);
      }
      const item = element("li");
      addInline(item, ordered ? ordered[2] : unordered[1]);
      list.append(item);
    } else {
      list = null;
      const paragraph = element("p");
      addInline(paragraph, content);
      parent.append(paragraph);
    }
  }
}

function citationCard(citation) {
  let url = null;
  try {
    if (typeof citation.url === "string") {
      const parsed = new URL(citation.url);
      if (parsed.protocol === "https:" && ["www.xiaohongshu.com", "xiaohongshu.com"].includes(parsed.hostname)) url = parsed.href;
    }
  } catch { /* Invalid source URLs are displayed without a link. */ }
  const card = element(url ? "a" : "div", "citation-card");
  if (url) {
    card.href = url;
    card.target = "_blank";
    card.rel = "noopener noreferrer";
    card.setAttribute("aria-label", `打开来源 ${citation.id}`);
  }
  const top = element("div", "citation-card-top");
  top.append(element("strong", "", citation.id || "来源"), element("span", "", citation.date || ""));
  card.append(top, element("p", "", citation.excerpt || "无摘要"));
  return card;
}

function renderAssistant(message) {
  const row = element("article", "message-row assistant");
  const avatar = element("div", "assistant-avatar", "✳");
  avatar.setAttribute("aria-hidden", "true");
  const main = element("div", "message-main");
  const author = element("div", "message-author");
  author.append(element("span", "", "WorkBuddy Insight"));
  if (message.model) author.append(element("small", "", message.model === "gemma" ? "Gemma 4" : message.model === "qwen-lora" ? "Qwen LoRA" : message.model === "tools" ? "数据工具" : "Qwen Base"));
  const content = element("div", `message-content${message.error ? " error-message" : ""}`);
  addParagraphs(content, message.text);
  main.append(author, content);

  if (Array.isArray(message.citations) && message.citations.length) {
    const block = element("section", "citation-block");
    block.append(element("div", "citation-title", `引用来源 · ${message.citations.length}`));
    const grid = element("div", "citation-grid");
    for (const item of message.citations) grid.append(citationCard(item));
    block.append(grid);
    main.append(block);
  }

  if (Array.isArray(message.steps) && message.steps.length) {
    const details = element("details", "process-details");
    details.append(element("summary", "", `查看分析过程 · ${message.steps.length} 步`));
    const list = element("ol", "process-list");
    for (const step of message.steps) {
      const item = element("li");
      item.append(element("strong", "", step.label || "步骤"), element("span", "", step.detail || ""));
      list.append(item);
    }
    details.append(list);
    main.append(details);
  }

  if (message.followUp && !message.error) {
    const follow = element("button", "follow-up", `继续问：${message.followUp}`);
    follow.type = "button";
    follow.addEventListener("click", () => sendMessage(message.followUp));
    main.append(follow);
  }

  const meta = element("div", "answer-meta");
  if (typeof message.elapsedMs === "number") meta.append(element("span", "", `${(message.elapsedMs / 1000).toFixed(1)} 秒`));
  if (message.route === "agent") {
    meta.append(element("span", "meta-separator", "·"), element("span", "", "已核查工具结果"));
  } else if (message.route === "tools") {
    meta.append(element("span", "meta-separator", "·"), element("span", "", "由只读工具核算"));
  }
  const copy = element("button", "", "复制回答");
  copy.type = "button";
  copy.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(message.text || "");
      copy.textContent = "已复制";
      setTimeout(() => { copy.textContent = "复制回答"; }, 1500);
    } catch { copy.textContent = "复制失败"; }
  });
  if (meta.childNodes.length) meta.append(element("span", "meta-separator", "·"));
  meta.append(copy);
  if (message.responseId && !message.error && message.route !== "metadata") {
    meta.append(element("span", "meta-separator", "·"));
    if (message.feedbackStatus) {
      const label = { pending: "纠错待复核", approved: "纠错已确认", rejected: "纠错未采纳" }[message.feedbackStatus] || "纠错已记录";
      meta.append(element("span", "feedback-state", label));
    } else {
      const feedback = element("button", "feedback-action", "纠正这条回答");
      feedback.type = "button";
      feedback.addEventListener("click", () => openFeedback(message));
      meta.append(feedback);
    }
  }
  main.append(meta);
  row.append(avatar, main);
  return row;
}

function renderMessages() {
  const conversation = activeConversation();
  const list = elements.messageList;
  list.replaceChildren();
  const hasMessages = conversation.messages.length > 0;
  elements.emptyState.hidden = hasMessages;
  list.hidden = !hasMessages;
  if (!hasMessages) return;
  for (const message of conversation.messages) {
    if (message.role === "user") {
      const row = element("article", "message-row user");
      row.append(element("div", "user-bubble", message.text));
      list.append(row);
    } else if (message.role === "assistant") {
      list.append(renderAssistant(message));
    }
  }
  if (state.busy) {
    const row = element("article", "message-row assistant");
    row.append(element("div", "assistant-avatar", "✳"));
    const main = element("div", "message-main");
    main.append(element("div", "message-author", "WorkBuddy Insight"));
    const dots = element("span", "typing-dots");
    dots.append(element("span"), element("span"), element("span"));
    const line = element("div");
    line.append(dots, element("span", "typing-label", "正在整理证据与回答…"));
    main.append(line);
    row.append(main);
    list.append(row);
  }
  requestAnimationFrame(() => { elements.chatScroll.scrollTop = elements.chatScroll.scrollHeight; });
}

function renderComposer() {
  elements.send.disabled = state.busy || !elements.input.value.trim();
  elements.input.disabled = state.busy;
  elements.modelSelect.disabled = state.busy || !state.status;
}

function render() {
  renderSidebar();
  renderMessages();
  renderComposer();
}

function resizeInput() {
  elements.input.style.height = "auto";
  elements.input.style.height = `${Math.min(elements.input.scrollHeight, 160)}px`;
  renderComposer();
}

function setNotice(text, isError = false) {
  elements.noticeText.textContent = text;
  elements.notice.classList.toggle("error", isError);
}

function renderSuggestions(items) {
  const labels = ["趋势核查", "用户声音", "证据检索", "数据边界"];
  elements.promptGrid.replaceChildren();
  items.forEach((prompt, index) => {
    const button = element("button", "prompt-card");
    button.type = "button";
    button.append(element("span", "", labels[index] || "继续探索"), element("strong", "", prompt));
    button.addEventListener("click", () => sendMessage(prompt));
    elements.promptGrid.append(button);
  });
}

async function loadStatus() {
  try {
    const response = await fetch("/api/status", { cache: "no-store" });
    if (!response.ok) throw new Error("本地服务未响应");
    const status = await response.json();
    state.status = status;
    const dataset = status.dataset;
    const synthetic = dataset.source_kind === "synthetic";
    elements.datasetPill.textContent = synthetic ? "合成演示数据" : "本地导入数据";
    elements.sourceType.textContent = synthetic ? "合成演示快照" : "本地导入快照";
    elements.sourceDetail.textContent = `${dataset.post_count} 条笔记 · ${dataset.date_start || "未知"} 至 ${dataset.date_end || "未知"}`;
    elements.topbarSubtitle.textContent = `${dataset.product} · ${dataset.post_count} 条本地笔记 · 技能 ${status.skill?.version || "v0"}${status.skill?.engineering_only ? "（工程回放）" : ""}`;
    const ready = status.models.filter((row) => row.available);
    elements.modelSelect.replaceChildren();
    for (const model of status.models) {
      const option = element("option", "", model.label);
      option.value = model.id;
      option.disabled = !model.available;
      option.title = model.description;
      elements.modelSelect.append(option);
    }
    if (!ready.some((row) => row.id === state.model)) state.model = ready[0]?.id || "gemma";
    elements.modelSelect.value = state.model;
    setNotice(synthetic
      ? "当前连接合成示例快照；所有结论仅供体验，不代表真实小红书数据。"
      : "当前连接本地导入快照；回答仅供辅助分析，请人工复核。",
    );
    if (!ready.length) setNotice("未发现可用的本地模型。请先启动 Ollama 或检查 Qwen 模型目录。", true);
    renderSuggestions(status.suggestions || []);
    renderComposer();
    persist();
    refreshFeedback();
  } catch (error) {
    setNotice(`连接失败：${error.message || "请确认本地服务已启动"}`, true);
    renderSuggestions(["这份数据有什么局限？"]);
  }
}

async function postJSON(path, data) {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || "本地服务暂时无法保存");
  return payload;
}

function openFeedback(message) {
  state.feedbackTarget = message;
  elements.feedbackForm.reset();
  elements.feedbackOriginal.textContent = message.text || "";
  elements.feedbackError.textContent = "";
  elements.feedbackDialog.showModal();
  elements.feedbackIssue.focus();
}

async function refreshFeedback() {
  try {
    const response = await fetch("/api/feedback", { cache: "no-store" });
    if (!response.ok) throw new Error("无法读取纠错记录");
    const data = await response.json();
    const pending = data.counts?.pending || 0;
    elements.feedbackCount.textContent = pending;
    elements.feedbackCount.hidden = pending === 0;
    elements.reviewSummary.textContent = `待复核 ${pending} 条 · 已确认 ${data.counts?.approved || 0} 条 · 未采纳 ${data.counts?.rejected || 0} 条`;
    let changed = false;
    const statusByResponse = new Map((data.items || []).map((item) => [item.response_id, item.status]));
    for (const conversation of state.conversations) {
      for (const message of conversation.messages) {
        const current = statusByResponse.get(message.responseId);
        if (current && current !== message.feedbackStatus) {
          message.feedbackStatus = current;
          changed = true;
        }
      }
    }
    if (changed) { persist(); render(); }
    renderFeedbackList(data.items || []);
  } catch (error) {
    elements.reviewSummary.textContent = error.message || "无法读取本地纠错记录";
    elements.feedbackList.replaceChildren();
  }
}

function renderFeedbackList(items) {
  elements.feedbackList.replaceChildren();
  if (!items.length) {
    elements.feedbackList.append(element("div", "feedback-empty", "还没有纠错记录。你可以从一条回答下方提交。"));
    return;
  }
  for (const item of items) {
    const card = element("article", "feedback-card");
    const top = element("div", "feedback-card-top");
    top.append(element("span", "", item.question || "未命名问题"), element("small", "", (item.created_at_utc || "").slice(0, 10)));
    card.append(top);
    const original = element("p");
    original.append(element("strong", "", "原回答："), document.createTextNode(item.answer || ""));
    card.append(original);
    const issue = element("p");
    issue.append(element("strong", "", "指出的问题："), document.createTextNode(item.issue || ""));
    const correction = element("p");
    correction.append(element("strong", "", "建议结论："), document.createTextNode(item.correction || ""));
    card.append(issue, correction);
    const evidence = element("details", "feedback-evidence");
    evidence.append(element("summary", "", `原始依据与过程 · ${(item.citations || []).length} 条引用`));
    for (const citation of item.citations || []) {
      if (!citation || typeof citation !== "object") continue;
      const source = element("p");
      source.append(element("strong", "", `${citation.id || "来源"} · ${citation.date || ""}：`), document.createTextNode(citation.excerpt || ""));
      if (typeof citation.url === "string") {
        try {
          const url = new URL(citation.url);
          if (url.protocol === "https:" && ["xiaohongshu.com", "www.xiaohongshu.com"].includes(url.hostname)) {
            const link = element("a", "", "打开原笔记");
            link.href = url.href;
            link.target = "_blank";
            link.rel = "noopener noreferrer";
            source.append(" ", link);
          }
        } catch { /* A malformed source URL is shown without a link. */ }
      }
      evidence.append(source);
    }
    const tools = (item.tool_trace || []).filter((step) => step && step.type === "tool").map((step) => step.name).filter(Boolean);
    if (tools.length) evidence.append(element("p", "", `工具过程：${tools.join(" → ")}`));
    if (!(item.citations || []).length && !tools.length) evidence.append(element("p", "", "这条回答没有引用或工具过程。"));
    card.append(evidence);
    const eligible = item.rsi_eligible
      ? "结构化智能体回答 · 可由复核人指定进入技能改进实验"
      : "工具生成或开放问答 · 可记录数据或工具问题，不进入技能实验";
    card.append(element("p", "feedback-eligibility", eligible));
    if (item.status === "pending") {
      const actions = element("div", "review-actions");
      if (item.rsi_eligible) {
        const skill = element("button", "approve", "确认技能问题");
        skill.type = "button";
        skill.addEventListener("click", () => reviewFeedback(item, "approve", "skill"));
        actions.append(skill);
      }
      const data = element("button", "", "确认数据问题");
      const tool = element("button", "", "确认工具问题");
      const reject = element("button", "", "不采纳");
      data.type = tool.type = reject.type = "button";
      data.addEventListener("click", () => reviewFeedback(item, "approve", "data"));
      tool.addEventListener("click", () => reviewFeedback(item, "approve", "tool"));
      reject.addEventListener("click", () => reviewFeedback(item, "reject", null));
      actions.append(data, tool, reject);
      card.append(actions);
    } else {
      const experimentRuns = item.experiment_runs || [];
      const status = item.status === "approved"
        ? (item.review_target === "skill" && experimentRuns.length
          ? `已用于技能实验：${experimentRuns.join("、")}`
          : { skill: "已确认 · 待下一次技能实验", data: "已确认 · 数据待修", tool: "已确认 · 工具待修" }[item.review_target] || "已确认 · 待分类")
        : "未采纳";
      card.append(element("p", "", status));
    }
    elements.feedbackList.append(card);
  }
}

async function reviewFeedback(item, decision, target) {
  try {
    const result = await postJSON("/api/feedback/review", { feedback_id: item.id, decision, target });
    for (const conversation of state.conversations) {
      for (const message of conversation.messages) {
        if (message.responseId === result.response_id) message.feedbackStatus = result.status;
      }
    }
    persist();
    render();
    await refreshFeedback();
  } catch (error) {
    elements.reviewSummary.textContent = error.message || "复核失败，请重试";
  }
}

async function sendMessage(value) {
  const question = String(value || "").trim();
  if (!question || state.busy || !state.status) return;
  const model = state.status.models.find((row) => row.id === state.model);
  if (!model?.available && !question.includes("数据")) {
    setNotice("选中的本地模型暂不可用，请切换模型。", true);
    return;
  }
  const conversation = activeConversation();
  const history = conversation.messages.slice(-8).map((message) => ({ role: message.role, content: message.text })).filter((row) => row.role === "user" || row.role === "assistant");
  conversation.messages.push({ role: "user", text: question });
  if (conversation.messages.length === 1) conversation.title = question.length > 20 ? `${question.slice(0, 20)}…` : question;
  conversation.updatedAt = Date.now();
  elements.input.value = "";
  state.busy = true;
  resizeInput();
  render();
  persist();
  closeSidebar();
  try {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 180000);
    let response;
    try {
      response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: question, history, model: state.model }),
        signal: controller.signal,
      });
    } finally { clearTimeout(timeout); }
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || "本地智能体暂时无法回答");
    conversation.messages.push({ role: "assistant", text: payload.answer, citations: payload.citations || [], steps: payload.steps || [], followUp: payload.follow_up, route: payload.route, model: payload.model, elapsedMs: payload.total_elapsed_ms, responseId: payload.response_id });
  } catch (error) {
    const text = error.name === "AbortError" ? "本次回答超时了。你可以换个简短的问题重试。" : (error.message || "连接暂时中断，请重试。");
    conversation.messages.push({ role: "assistant", text, error: true, model: state.model });
  } finally {
    state.busy = false;
    conversation.updatedAt = Date.now();
    render();
    persist();
    elements.input.focus();
  }
}

elements.newChat.addEventListener("click", newChat);
elements.menu.addEventListener("click", () => document.body.classList.add("sidebar-open"));
elements.sidebarClose.addEventListener("click", closeSidebar);
elements.overlay.addEventListener("click", closeSidebar);
elements.aboutData.addEventListener("click", () => sendMessage("这份数据有什么局限？"));
elements.feedbackCenter.addEventListener("click", () => { closeSidebar(); elements.reviewDialog.showModal(); refreshFeedback(); });
elements.reviewClose.addEventListener("click", () => elements.reviewDialog.close());
elements.feedbackClose.addEventListener("click", () => elements.feedbackDialog.close());
elements.feedbackCancel.addEventListener("click", () => elements.feedbackDialog.close());
elements.feedbackDialog.addEventListener("close", () => { state.feedbackTarget = null; });
elements.feedbackForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const target = state.feedbackTarget;
  if (!target) return;
  elements.feedbackError.textContent = "";
  elements.feedbackSubmit.disabled = true;
  try {
    const result = await postJSON("/api/feedback", {
      response_id: target.responseId,
      category: elements.feedbackCategory.value,
      issue: elements.feedbackIssue.value,
      correction: elements.feedbackCorrection.value,
    });
    target.feedbackStatus = result.status;
    target.feedbackId = result.id;
    persist();
    render();
    elements.feedbackDialog.close();
    refreshFeedback();
  } catch (error) {
    elements.feedbackError.textContent = error.message || "保存失败，请重试";
  } finally {
    elements.feedbackSubmit.disabled = false;
  }
});
elements.theme.addEventListener("click", () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem(THEME_KEY, next); } catch { /* optional */ }
});
elements.modelSelect.addEventListener("change", () => { state.model = elements.modelSelect.value; persist(); });
elements.input.addEventListener("input", resizeInput);
elements.input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    sendMessage(elements.input.value);
  }
});
elements.composer.addEventListener("submit", (event) => { event.preventDefault(); sendMessage(elements.input.value); });
document.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") { event.preventDefault(); newChat(); }
  if (event.key === "Escape") closeSidebar();
});

try {
  if (localStorage.getItem(THEME_KEY) === "dark") document.documentElement.dataset.theme = "dark";
} catch { /* optional */ }
render();
renderSuggestions(["WorkBuddy 的使用问题占比有变化吗？", "最近几条笔记提到了什么？", "给我几条可以核查的笔记", "这份数据有什么局限？"]);
loadStatus();
