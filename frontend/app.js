const config = {
  // API-first mode (recommended): frontend talks directly to FastAPI.
  apiEndpoint: "/chat",
  n8nEndpoint: "http://localhost:5678/webhook/tn-college-chat",
  useN8nFallback: false
};

const chatLog = document.getElementById("chat-log");
const chatForm = document.getElementById("chat-form");
const messageInput = document.getElementById("message-input");
const statusText = document.getElementById("status-text");
const newChatBtn = document.getElementById("new-chat-btn");
const promptButtons = document.querySelectorAll(".prompt-btn");

let sessionId = crypto.randomUUID();

function addMessage(text, role = "bot") {
  const el = document.createElement("div");
  el.className = `msg ${role}`;
  el.textContent = text;
  chatLog.appendChild(el);
  chatLog.scrollTop = chatLog.scrollHeight;
}

async function postMessage(endpoint, message) {
  const response = await fetch(endpoint, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      message,
      session_id: sessionId
    })
  });

  if (!response.ok) {
    const body = await response.text();
    throw new Error(body || `HTTP ${response.status}`);
  }

  return response.json();
}

async function checkStatus() {
  try {
    await fetch("/health");
    statusText.textContent = "API online. Ready for chat.";
  } catch {
    statusText.textContent = "API not reachable yet. Start app.py first.";
  }
}

async function handleSend(message) {
  if (!message.trim()) return;

  addMessage(message, "user");
  addMessage("Thinking...", "system");

  try {
    let data = await postMessage(config.apiEndpoint, message);

    if (!data && config.useN8nFallback) {
      data = await postMessage(config.n8nEndpoint, message);
    }

    sessionId = data.session_id || sessionId;
    chatLog.querySelector(".msg.system:last-child")?.remove();

    addMessage(data.answer || "No response", "bot");
  } catch (error) {
    if (config.useN8nFallback) {
      try {
        const data = await postMessage(config.n8nEndpoint, message);
        sessionId = data.session_id || sessionId;
        chatLog.querySelector(".msg.system:last-child")?.remove();
        addMessage(data.answer || "No response", "bot");
        return;
      } catch {
        // Fall through to error UI.
      }
    }

    chatLog.querySelector(".msg.system:last-child")?.remove();
    addMessage("Request failed. Check API URL and try again.", "system");
    console.error(error);
  }
}

chatForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const message = messageInput.value;
  messageInput.value = "";
  await handleSend(message);
});

promptButtons.forEach((btn) => {
  btn.addEventListener("click", async () => {
    await handleSend(btn.textContent || "");
  });
});

newChatBtn.addEventListener("click", () => {
  sessionId = crypto.randomUUID();
  chatLog.innerHTML = "";
  addMessage("New session started. Ask your college question.", "system");
});

addMessage("Welcome. Ask about eligibility, documents, deadlines, or course options.", "system");
checkStatus();
