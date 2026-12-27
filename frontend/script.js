/* PDF Chat frontend: vanilla JS + fetch, no build step. All dynamic text is inserted as text, never HTML. */
(() => {
  "use strict";

  // config.js sets this for a separately hosted frontend. Otherwise: same origin, or the default
  // local server when index.html is opened straight from disk.
  const API_BASE = (window.PDFCHAT_CONFIG?.apiBase || (location.protocol === "file:" ? "http://127.0.0.1:8000" : ""))
    .replace(/\/+$/, "");

  const $ = (id) => document.getElementById(id);
  const els = {
    sidebar: $("sidebar"), scrim: $("scrim"), menuBtn: $("menu-btn"), closeDrawer: $("close-drawer"),
    dropzone: $("dropzone"), chooseBtn: $("choose-btn"), attachBtn: $("attach-btn"), fileInput: $("file-input"),
    docList: $("doc-list"), docsEmpty: $("docs-empty"), docCount: $("doc-count"),
    messages: $("messages"), thread: $("thread"), empty: $("empty-state"), banner: $("banner"),
    composer: $("composer"), input: $("input"), send: $("send"),
    clearBtn: $("clear-chat"), toasts: $("toasts"), overlay: $("drop-overlay"),
  };

  const state = {
    sessionId: loadSessionId(),
    documents: [],
    uploads: [],        // queued, in-flight or failed: {name, status, message}
    loading: true,      // until documents and history have been fetched
    waiting: false,     // a question is being answered
    clearing: false,
  };

  /* ---------- helpers ---------- */
  // The session id is the key to this browser's private workspace, so it must be unguessable.
  function newSessionId() {
    if (crypto.randomUUID) return crypto.randomUUID();
    const bytes = crypto.getRandomValues(new Uint8Array(24));
    return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
  }

  function loadSessionId() {
    try {
      let id = localStorage.getItem("pdfchat.session");
      if (!/^[A-Za-z0-9_-]{32,64}$/.test(id || "")) { // a damaged value would fail every request
        id = newSessionId();
        localStorage.setItem("pdfchat.session", id);
      }
      return id;
    } catch (_) {
      return newSessionId(); // storage blocked: workspace lasts until reload
    }
  }

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function button(className, text, onClick) {
    const b = el("button", className, text);
    b.type = "button";
    b.addEventListener("click", onClick);
    return b;
  }

  const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

  function formatSize(bytes) {
    if (bytes < 1024 * 1024) return Math.max(1, Math.round(bytes / 1024)) + " KB";
    return (bytes / (1024 * 1024)).toFixed(1) + " MB";
  }

  function toast(message, isError = false) {
    const t = el("div", "toast" + (isError ? " is-error" : ""));
    t.setAttribute("role", isError ? "alert" : "status");
    const close = button("", "×", () => t.remove());
    close.setAttribute("aria-label", "Dismiss notification");
    t.append(el("span", "", message), close);
    els.toasts.appendChild(t);
    while (els.toasts.children.length > 4) els.toasts.firstChild.remove();
    setTimeout(() => t.remove(), isError ? 8000 : 3500);
  }

  async function api(path, options = {}) {
    const headers = new Headers(options.headers || {});
    headers.set("X-Session-ID", state.sessionId);
    let res;
    try {
      res = await fetch(API_BASE + path, { ...options, headers });
    } catch (_) {
      // An oversized upload can also end up here if the server closes the connection early.
      throw new Error(path === "/upload"
        ? "Upload failed. Check that the server is running and the file is within the size limit."
        : "Can't reach the server. Check that it is running.");
    }
    let data = null;
    try { data = await res.json(); } catch (_) { /* non-JSON body */ }
    if (!res.ok) throw new Error(data?.error?.message || `Request failed (HTTP ${res.status}).`);
    if (data === null) throw new Error("The server sent an unreadable response.");
    return data;
  }

  /* ---------- safe rich text (paragraphs, lists, **bold**, `code`) ---------- */
  function appendInline(parent, text) {
    text.split(/(\*\*[^*\n]+\*\*|`[^`\n]+`)/g).forEach((part) => {
      if (/^\*\*[^*]+\*\*$/.test(part)) parent.appendChild(el("strong", "", part.slice(2, -2)));
      else if (/^`[^`]+`$/.test(part)) parent.appendChild(el("code", "", part.slice(1, -1)));
      else if (part) parent.appendChild(document.createTextNode(part));
    });
  }

  function renderRichText(container, text) {
    let para = null;
    let list = null;
    text.split(/\r?\n/).forEach((line) => {
      const bullet = line.match(/^\s*[-*•]\s+(.*)$/);
      const numbered = line.match(/^\s*(\d+)[.)]\s+(.*)$/);
      if (!line.trim()) { para = list = null; return; }
      if (bullet || numbered) {
        const tag = bullet ? "UL" : "OL";
        if (!list || list.tagName !== tag) {
          list = el(tag.toLowerCase());
          if (numbered) list.start = Number(numbered[1]);
          container.appendChild(list);
        }
        para = null;
        const li = el("li");
        appendInline(li, bullet ? bullet[1] : numbered[2]);
        list.appendChild(li);
        return;
      }
      list = null;
      if (para) para.appendChild(el("br"));
      else para = container.appendChild(el("p"));
      appendInline(para, line.trim());
    });
  }

  /* ---------- messages ---------- */
  const scrollToEnd = () => { els.messages.scrollTop = els.messages.scrollHeight; };

  function addMessage(role, fill) {
    const msg = el("div", "msg " + (role === "user" ? "msg-user" : "msg-bot"));
    if (role !== "user") {
      const avatar = el("div", "avatar", "AI");
      avatar.setAttribute("aria-hidden", "true");
      msg.appendChild(avatar);
    }
    const content = el("div", "msg-content");
    content.appendChild(el("span", "sr-only", role === "user" ? "You:" : "Assistant:"));
    fill(content, msg);
    msg.appendChild(content);
    els.thread.appendChild(msg);
    renderEmptyState();
    updateControls();
    scrollToEnd();
    return msg;
  }

  const addUser = (text) => addMessage("user", (c) => c.appendChild(el("div", "bubble", text)));

  function addAnswer(data) {
    addMessage("bot", (c) => {
      const bubble = el("div", "bubble");
      renderRichText(bubble, data.answer);
      c.appendChild(bubble);
      if (!data.sources?.length) return;
      const row = el("div", "sources");
      row.appendChild(el("span", "", "Sources:"));
      data.sources.forEach((s) => {
        const chip = el("span", "source");
        const pages = (s.pages.length === 1 ? "page " : "pages ") + s.pages.join(", ");
        chip.append(el("b", "", s.filename), ` · ${pages}`);
        row.appendChild(chip);
      });
      c.appendChild(row);
    });
  }

  const addTyping = () => addMessage("bot", (c) => {
    const bubble = el("div", "bubble typing");
    bubble.append(el("span", "", "Searching your documents"), el("i"), el("i"), el("i"));
    c.appendChild(bubble);
  });

  function addError(message, question) {
    addMessage("bot", (c, msg) => {
      msg.classList.add("msg-error");
      c.appendChild(el("div", "bubble", message));
      c.appendChild(button("btn retry-btn", "Try again", () => {
        if (!canAsk()) return;
        const isLast = msg === els.thread.lastElementChild;
        msg.remove();
        ask(question, !isLast); // repeat the question if newer messages came after it
      }));
    });
  }

  function renderEmptyState() {
    const hasMessages = els.thread.childElementCount > 0;
    els.empty.hidden = hasMessages;
    if (hasMessages) return;
    els.empty.replaceChildren();
    if (state.loading) {
      els.empty.appendChild(el("p", "", "Loading…"));
    } else if (!state.documents.length) {
      els.empty.append(
        el("h2", "", "Upload a PDF to get started"),
        el("p", "", "Drag a file anywhere onto this window, or pick one from your device."),
        button("btn", "Browse files", () => els.fileInput.click())
      );
    } else {
      const ideas = el("div", "suggestions");
      ["Summarize the main points", "What are the key dates and numbers?", "What conclusions are drawn?"]
        .forEach((q) => ideas.appendChild(button("btn", q, () => { if (canAsk()) ask(q); })));
      els.empty.append(
        el("h2", "", "What would you like to know?"),
        el("p", "", `${plural(state.documents.length, "document")} ready. Answers show their file and page numbers.`),
        ideas
      );
    }
  }

  /* ---------- documents ---------- */
  function docItem({ kind, name, status, meta, note, busy, removeLabel, onRemove }) {
    const li = el("li", "doc" + (kind ? " is-" + kind : ""));
    const body = el("div", "doc-body");
    body.append(el("span", "doc-name", name), el("span", "doc-status", status));
    if (meta) body.appendChild(el("span", "doc-meta", meta));
    if (note) body.appendChild(el("span", "doc-note", note));
    if (busy) body.appendChild(el("span", "progress"));
    li.appendChild(body);
    if (onRemove) {
      const x = button("icon-btn", "×", onRemove);
      x.setAttribute("aria-label", removeLabel);
      x.title = removeLabel;
      li.appendChild(x);
    }
    return li;
  }

  function renderDocuments() {
    const items = state.uploads.map((u) => docItem({
      kind: u.status === "error" ? "error" : "",
      name: u.name,
      status: { queued: "Waiting…", uploading: "Uploading and processing…", error: "Upload failed" }[u.status],
      note: u.message,
      busy: u.status === "uploading",
      removeLabel: "Dismiss " + u.name,
      onRemove: u.status === "error"
        ? () => { state.uploads = state.uploads.filter((i) => i !== u); renderDocuments(); }
        : null,
    }));
    state.documents.forEach((d) => items.push(docItem({
      kind: d.text_status === "partial" ? "partial" : "",
      name: d.filename,
      status: d.text_status === "partial" ? "Ready (some pages skipped)" : "Ready",
      meta: `${plural(d.pages, "page")} · ${formatSize(d.size_bytes)}`,
      note: d.warning,
      removeLabel: "Remove " + d.filename,
      onRemove: () => removeDocument(d),
    })));
    els.docList.replaceChildren(...items);
    els.docCount.textContent = state.documents.length ? `(${state.documents.length})` : "";
    els.docsEmpty.hidden = items.length > 0;
    els.docsEmpty.textContent = state.loading ? "Loading documents…" : "No documents yet.";
    renderEmptyState();
    updateControls();
  }

  async function loadDocuments() {
    try {
      state.documents = (await api("/documents")).documents;
    } catch (err) {
      toast(err.message, true);
    }
    renderDocuments();
  }

  async function removeDocument(doc) {
    if (!confirm(`Remove "${doc.filename}"? Its content will no longer be searchable.`)) return;
    try {
      await api("/documents/" + doc.id, { method: "DELETE" });
      toast("Removed " + doc.filename);
    } catch (err) {
      toast(err.message, true);
    }
    await loadDocuments();
  }

  // One upload at a time, even if more files are dropped while one is still processing.
  let uploadQueue = Promise.resolve();

  function uploadFiles(fileList) {
    Array.from(fileList).forEach((file) => {
      const entry = { name: file.name, status: "queued", message: "" };
      state.uploads.push(entry);
      if (!/\.pdf$/i.test(file.name)) {
        fail(entry, "Only PDF files are supported.");
        return;
      }
      uploadQueue = uploadQueue.then(() => uploadOne(file, entry));
    });
    renderDocuments();
  }

  function fail(entry, message) {
    entry.status = "error";
    entry.message = message;
    toast(`${entry.name}: ${message}`, true);
  }

  async function uploadOne(file, entry) {
    entry.status = "uploading";
    renderDocuments();
    try {
      const form = new FormData();
      form.append("file", file);
      const info = await api("/upload", { method: "POST", body: form });
      state.uploads = state.uploads.filter((u) => u !== entry);
      toast(`${info.filename} is ready`);
      await loadDocuments();
    } catch (err) {
      fail(entry, err.message);
      renderDocuments();
    }
  }

  /* ---------- chat ---------- */
  const canAsk = () => !state.loading && !state.waiting && !state.clearing && state.documents.length > 0;

  function updateControls() {
    const ready = state.documents.length > 0;
    // The box stays typeable while an answer loads so the next question can be drafted.
    els.input.disabled = state.loading || !ready;
    els.send.disabled = !canAsk() || !els.input.value.trim();
    els.clearBtn.disabled = state.loading || state.waiting || state.clearing || !els.thread.childElementCount;
    els.input.placeholder = state.loading ? "Connecting…" : ready ? "Ask about your PDFs" : "Upload a PDF first";
  }

  function autosize() {
    els.input.style.height = "auto";
    if (els.input.value) els.input.style.height = Math.min(els.input.scrollHeight, 160) + "px";
  }

  async function ask(question, showQuestion = true) {
    state.waiting = true;
    if (showQuestion) addUser(question);
    const typing = addTyping();
    try {
      const data = await api("/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question }),
      });
      typing.remove();
      addAnswer(data);
    } catch (err) {
      typing.remove();
      addError(err.message, question);
      toast(err.message, true);
    } finally {
      state.waiting = false;
      updateControls();
    }
  }

  async function clearChat() {
    if (!confirm("Clear this conversation? Your uploaded documents will be kept.")) return;
    state.clearing = true;
    updateControls();
    try {
      await api("/chat/" + encodeURIComponent(state.sessionId), { method: "DELETE" });
      els.thread.replaceChildren();
      toast("Chat cleared");
    } catch (err) {
      toast("Couldn't clear the chat. " + err.message, true);
    } finally {
      state.clearing = false;
      renderEmptyState();
      updateControls();
    }
  }

  async function restoreHistory() {
    try {
      const { messages } = await api("/chat/history");
      messages.forEach((m) => (m.role === "user" ? addUser(m.content) : addAnswer({ answer: m.content, sources: m.sources })));
    } catch (err) {
      toast("Couldn't load your earlier chat. " + err.message, true);
    }
  }

  async function checkHealth() {
    try {
      const health = await api("/health");
      if (!health.llm_configured) {
        showBanner("The Gemini API key isn't set. Add GEMINI_API_KEY to your .env file and restart the server.");
      }
    } catch (_) {
      showBanner("Can't reach the server. Start it, then reload this page.");
    }
  }

  function showBanner(message) {
    els.banner.textContent = message;
    els.banner.hidden = false;
  }

  /* ---------- mobile drawer ---------- */
  function setDrawer(open) {
    document.body.classList.toggle("drawer-open", open);
    els.menuBtn.setAttribute("aria-expanded", String(open));
  }

  /* ---------- events ---------- */
  const browse = () => els.fileInput.click();
  els.attachBtn.addEventListener("click", browse);
  els.dropzone.addEventListener("click", browse); // includes clicks on the "Browse files" button inside it
  els.fileInput.addEventListener("click", (e) => e.stopPropagation()); // don't re-trigger the dropzone
  els.fileInput.addEventListener("change", () => {
    uploadFiles(els.fileInput.files);
    els.fileInput.value = "";
  });

  const hasFiles = (e) => Array.from(e.dataTransfer?.types || []).includes("Files");
  let dragDepth = 0;
  function showDropTarget(on) {
    els.overlay.hidden = !on;
    els.dropzone.classList.toggle("is-over", on);
  }
  window.addEventListener("dragenter", (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    dragDepth += 1;
    showDropTarget(true);
  });
  window.addEventListener("dragover", (e) => { if (hasFiles(e)) e.preventDefault(); });
  window.addEventListener("dragleave", (e) => {
    if (!hasFiles(e)) return;
    dragDepth = Math.max(0, dragDepth - 1);
    if (!dragDepth) showDropTarget(false);
  });
  window.addEventListener("drop", (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    dragDepth = 0;
    showDropTarget(false);
    uploadFiles(e.dataTransfer.files);
  });

  els.input.addEventListener("input", () => { autosize(); updateControls(); });
  els.input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      els.composer.requestSubmit();
    }
  });
  els.composer.addEventListener("submit", (e) => {
    e.preventDefault();
    const question = els.input.value.trim();
    if (!question || !canAsk()) return;
    els.input.value = "";
    autosize();
    ask(question);
  });

  els.clearBtn.addEventListener("click", clearChat);
  els.menuBtn.addEventListener("click", () => setDrawer(true));
  els.closeDrawer.addEventListener("click", () => setDrawer(false));
  els.scrim.addEventListener("click", () => setDrawer(false));
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") setDrawer(false); });

  /* ---------- init ---------- */
  async function init() {
    renderDocuments();
    checkHealth();
    await Promise.all([loadDocuments(), restoreHistory()]);
    state.loading = false;
    renderDocuments();
  }
  init();
})();
