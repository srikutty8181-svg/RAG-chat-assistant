// ── Session management ────────────────────────────────────────────────────

const SESSION_KEY = "rag_session_id";

function getOrCreateSession() {
  let id = localStorage.getItem(SESSION_KEY);
  if (!id) {
    id = "sess_" + Math.random().toString(36).slice(2, 11);
    localStorage.setItem(SESSION_KEY, id);
  }
  return id;
}

function newSession() {
  const id = "sess_" + Math.random().toString(36).slice(2, 11);
  localStorage.setItem(SESSION_KEY, id);
  return id;
}

let sessionId = getOrCreateSession();

// ── DOM refs ──────────────────────────────────────────────────────────────

const messagesEl  = document.getElementById("messages");
const inputEl     = document.getElementById("messageInput");
const sendBtn     = document.getElementById("sendBtn");
const newChatBtn  = document.getElementById("newChatBtn");
const inputMeta   = document.getElementById("inputMeta");
const statusChunks   = document.getElementById("statusChunks");
const statusProvider = document.getElementById("statusProvider");
const statusSession  = document.getElementById("statusSession");
const sidebarToggle  = document.getElementById("sidebarToggle");
const sidebar        = document.querySelector(".sidebar");

// ── Init ──────────────────────────────────────────────────────────────────

updateSessionDisplay();
fetchHealth();

// ── Event listeners ───────────────────────────────────────────────────────

inputEl.addEventListener("input", () => {
  sendBtn.disabled = inputEl.value.trim().length === 0;
  // Auto-resize
  inputEl.style.height = "auto";
  inputEl.style.height = Math.min(inputEl.scrollHeight, 180) + "px";
});

inputEl.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    if (!sendBtn.disabled) handleSend();
  }
});

sendBtn.addEventListener("click", handleSend);

newChatBtn.addEventListener("click", () => {
  sessionId = newSession();
  updateSessionDisplay();
  messagesEl.innerHTML = "";
  appendWelcome();
  inputEl.value = "";
  inputEl.style.height = "auto";
  sendBtn.disabled = true;
  inputMeta.textContent = "";
});

sidebarToggle.addEventListener("click", () => {
  sidebar.classList.toggle("open");
});

document.addEventListener("click", (e) => {
  if (sidebar.classList.contains("open") &&
      !sidebar.contains(e.target) &&
      !sidebarToggle.contains(e.target)) {
    sidebar.classList.remove("open");
  }
});

// ── Core functions ────────────────────────────────────────────────────────

async function handleSend() {
  const text = inputEl.value.trim();
  if (!text) return;

  // Clear input
  inputEl.value = "";
  inputEl.style.height = "auto";
  sendBtn.disabled = true;
  inputMeta.textContent = "";

  // Remove welcome if present
  const welcome = messagesEl.querySelector(".welcome");
  if (welcome) welcome.remove();

  // Render user message
  appendMessage("user", text);

  // Render loading indicator
  const loadingEl = appendLoading();

  // Call API
  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sessionId, message: text }),
    });

    const data = await res.json();

    loadingEl.remove();

    if (!res.ok) {
      appendMessage("bot", data.detail || data.error || "Something went wrong.", true);
      return;
    }

    appendMessage("bot", data.reply, false, {
      tokens: data.tokensUsed,
      chunks: data.retrievedChunks,
    });

    if (data.tokensUsed) {
      inputMeta.textContent = `↑ Last response: ${data.tokensUsed} tokens · ${data.retrievedChunks} chunks retrieved`;
    }

  } catch (err) {
    loadingEl.remove();
    appendMessage("bot", "Network error. Is the server running?", true);
    console.error(err);
  }
}

function appendMessage(role, text, isError = false, meta = null) {
  const div = document.createElement("div");
  div.className = `message ${role}`;

  const avatar = document.createElement("div");
  avatar.className = "avatar";
  avatar.textContent = role === "user" ? "U" : "◈";

  const bubble = document.createElement("div");
  bubble.className = "bubble" + (isError ? " error" : "");
  bubble.innerHTML = formatText(text);

  const wrapper = document.createElement("div");
  wrapper.style.cssText = "display:flex;flex-direction:column;max-width:calc(100% - 44px);";
  wrapper.appendChild(bubble);

  if (meta && role === "bot") {
    const metaEl = document.createElement("div");
    metaEl.className = "meta";
    const time = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    metaEl.innerHTML = `<span>${time}</span>`;
    if (meta.chunks !== undefined) {
      metaEl.innerHTML += `<span class="meta-chunk">${meta.chunks} chunk${meta.chunks !== 1 ? "s" : ""} retrieved</span>`;
    }
    if (meta.tokens) {
      metaEl.innerHTML += `<span>${meta.tokens} tokens</span>`;
    }
    wrapper.appendChild(metaEl);
  }

  div.appendChild(avatar);
  div.appendChild(wrapper);
  messagesEl.appendChild(div);
  scrollToBottom();
  return div;
}

function appendLoading() {
  const div = document.createElement("div");
  div.className = "message bot";
  div.innerHTML = `
    <div class="avatar">◈</div>
    <div class="bubble">
      <div class="loading-dots">
        <span></span><span></span><span></span>
      </div>
    </div>`;
  messagesEl.appendChild(div);
  scrollToBottom();
  return div;
}

function appendWelcome() {
  messagesEl.innerHTML = `
    <div class="welcome">
      <div class="welcome-icon">◈</div>
      <h2>Hello! I'm your RAG Assistant.</h2>
      <p>Ask me anything about your knowledge base. I retrieve relevant documents and generate grounded answers.</p>
      <div class="suggestions">
        <button class="suggestion-chip" onclick="sendSuggestion('How do I reset my password?')">Reset password</button>
        <button class="suggestion-chip" onclick="sendSuggestion('What subscription plans are available?')">Subscription plans</button>
        <button class="suggestion-chip" onclick="sendSuggestion('How do I enable two-factor authentication?')">Enable 2FA</button>
        <button class="suggestion-chip" onclick="sendSuggestion('How can I contact support?')">Contact support</button>
      </div>
    </div>`;
}

// ── Suggestion chips ──────────────────────────────────────────────────────

function sendSuggestion(text) {
  inputEl.value = text;
  sendBtn.disabled = false;
  handleSend();
}

// ── Health check ──────────────────────────────────────────────────────────

async function fetchHealth() {
  try {
    const res = await fetch("/health");
    const data = await res.json();
    statusChunks.textContent   = data.chunks_indexed + " chunks";
    statusProvider.textContent = data.llm_provider + " / " + data.embedding_provider;
  } catch {
    statusChunks.textContent = "unavailable";
  }
}

function updateSessionDisplay() {
  statusSession.textContent = sessionId.slice(-8);
}

// ── Helpers ───────────────────────────────────────────────────────────────

function scrollToBottom() {
  requestAnimationFrame(() => {
    messagesEl.scrollTop = messagesEl.scrollHeight;
  });
}

function formatText(text) {
  // Basic markdown: **bold**, `code`, line breaks
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/`([^`]+)`/g, "<code style='background:#252b3b;padding:2px 5px;border-radius:4px;font-family:monospace;font-size:12px'>$1</code>")
    .replace(/\n/g, "<br>");
}
