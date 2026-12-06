/* GovAgent frontend controller
 * Connects the browser UI to the FastAPI endpoints:
 *   GET  /api/health
 *   POST /api/ask
 */

"use strict";

const API_BASE = "";
const MAX_QUESTION_LENGTH = 2000;

const elements = {
  form: document.getElementById("question-form"),
  input: document.getElementById("question-input"),
  sendButton: document.getElementById("send-button"),
  messageList: document.getElementById("message-list"),
  welcomePanel: document.getElementById("welcome-panel"),
  newChatButton: document.getElementById("new-chat-button"),
  characterCount: document.getElementById("character-count"),
  connectionIndicator: document.getElementById("connection-indicator"),
  connectionLabel: document.getElementById("connection-label"),
  connectionDetail: document.getElementById("connection-detail"),
};

let isSending = false;

// Check whether required HTML elements exist.
function requiredElement(element, name) {
  if (!element) {
    throw new Error(`GovAgent UI is missing the required element: ${name}`);
  }

  return element;
}

// Update the backend connection indicator.
function setConnection(status, detail) {
  const indicator = elements.connectionIndicator;
  const label = elements.connectionLabel;
  const detailElement = elements.connectionDetail;

  if (!indicator || !label || !detailElement) return;

  indicator.classList.remove("online", "offline");

  if (status === "online") {
    indicator.classList.add("online");
  }

  if (status === "offline") {
    indicator.classList.add("offline");
  }

  label.textContent =
    status === "online"
      ? "Services connected"
      : status === "offline"
        ? "Service unavailable"
        : "Checking services…";

  detailElement.textContent = detail || "";
}

// Check whether FastAPI, ChromaDB and Ollama are available.
async function checkHealth() {
  setConnection("checking", "Connecting to local backend");

  try {
    const response = await fetch(`${API_BASE}/api/health`, {
      method: "GET",
      headers: {
        Accept: "application/json",
      },
    });

    if (!response.ok) {
      throw new Error(`Health check failed (${response.status})`);
    }

    const data = await response.json();

    const databaseReady = data.database?.status === "connected";

    const ollamaReady = data.ollama?.status === "reachable";

    if (databaseReady && ollamaReady) {
      const count = Number.isFinite(data.database?.documents)
        ? data.database.documents.toLocaleString()
        : "—";

      const model = data.ollama?.model || "Ollama";

      setConnection("online", `${count} indexed chunks · ${model}`);
    } else {
      setConnection("offline", "Database or Ollama is unavailable");
    }
  } catch (error) {
    console.error("GovAgent health check:", error);

    setConnection("offline", "Start FastAPI and Ollama, then refresh");
  }
}

// Safely create HTML elements.
function createElement(tag, className = "", text = undefined) {
  const node = document.createElement(tag);

  if (className) {
    node.className = className;
  }

  if (text !== undefined && text !== null) {
    node.textContent = String(text);
  }

  return node;
}

// Scroll to the latest message.
function scrollToLatest() {
  window.requestAnimationFrame(() => {
    window.scrollTo({
      top: document.documentElement.scrollHeight,
      behavior: "smooth",
    });
  });
}

// Display the user's message.
function addUserMessage(question) {
  const row = createElement("article", "message user");
  const body = createElement("div", "message-body");

  body.append(createElement("div", "message-text", question));

  row.append(body);
  elements.messageList.append(row);

  scrollToLatest();
}

// Display the typing animation.
function addTypingIndicator() {
  const row = createElement("article", "message assistant");

  row.id = "typing-message";

  const avatar = createElement("div", "message-avatar", "G");

  avatar.setAttribute("aria-hidden", "true");

  const body = createElement("div", "message-body");

  body.append(createElement("div", "message-label", "GOVAGENT"));

  const dots = createElement("div", "typing-indicator");

  dots.setAttribute("role", "status");

  dots.setAttribute("aria-label", "GovAgent is generating an answer");

  for (let index = 0; index < 3; index += 1) {
    dots.append(createElement("span"));
  }

  body.append(dots);
  row.append(avatar, body);

  elements.messageList.append(row);

  scrollToLatest();

  return row;
}

// Display retrieved legal references.
function addSources(body, sources) {
  if (!Array.isArray(sources) || sources.length === 0) {
    return;
  }

  const panel = createElement("section", "source-panel");

  panel.setAttribute("aria-label", "Legal references");

  const heading = createElement("div", "source-heading");

  heading.append(createElement("span", "", "LEGAL REFERENCES"));

  heading.append(
    createElement(
      "span",
      "source-count",
      `${sources.length} retrieved source${sources.length === 1 ? "" : "s"}`,
    ),
  );

  panel.append(heading);

  const list = createElement("div", "source-list");

  sources.forEach((source) => {
    const card = createElement("article", "source-card");

    const top = createElement("div", "source-top");

    const documentName =
      source.document || source.source_document || "Legal document";

    const title = source.title || source.annex_title || "Untitled provision";

    top.append(
      createElement("div", "source-name", `${documentName} · ${title}`),
    );

    if (
      typeof source.similarity === "number" &&
      Number.isFinite(source.similarity)
    ) {
      top.append(
        createElement(
          "span",
          "source-score",
          `Match ${(source.similarity * 100).toFixed(1)}%`,
        ),
      );
    }

    card.append(top);

    const details = [];

    if (source.chapter !== null && source.chapter !== undefined) {
      details.push(`Chapter ${source.chapter}`);
    }

    if (source.clause_number !== null && source.clause_number !== undefined) {
      details.push(`Clause ${source.clause_number}`);
    }

    if (source.annex_number !== null && source.annex_number !== undefined) {
      details.push(`Schedule ${source.annex_number}`);
    }

    if (source.pdf_pages && source.pdf_pages !== "N/A") {
      details.push(`PDF pages ${source.pdf_pages}`);
    }

    if (Number(source.matching_parts) > 1) {
      details.push(`${source.matching_parts} matching annex parts`);
    }

    if (details.length > 0) {
      card.append(createElement("div", "source-detail", details.join(" · ")));
    }

    card.append(
      createElement(
        "code",
        "source-id",
        `[${source.chunk_id || "unknown ID"}]`,
      ),
    );

    if (source.unverified === true) {
      card.append(
        createElement(
          "div",
          "source-warning",
          "Unverified OCR draft — verify against the original PDF",
        ),
      );
    }

    list.append(card);
  });

  panel.append(list);
  body.append(panel);
}

// Display citation validation notes.
function addValidationNotes(body, validation) {
  if (!Array.isArray(validation) || validation.length === 0) {
    return;
  }

  const note = createElement("div", "validation-note");

  note.append(createElement("strong", "", "Verification notes"));

  validation.forEach((problem) => {
    note.append(createElement("div", "", `• ${problem}`));
  });

  body.append(note);
}

// Display the assistant's answer.
function addAssistantMessage(data) {
  const row = createElement("article", "message assistant");

  const avatar = createElement("div", "message-avatar", "G");

  avatar.setAttribute("aria-hidden", "true");

  const body = createElement("div", "message-body");

  body.append(createElement("div", "message-label", "GOVAGENT"));

  body.append(
    createElement(
      "div",
      "message-text",
      data?.answer || "No answer was returned by the backend.",
    ),
  );

  addSources(body, data?.sources);

  addValidationNotes(body, data?.validation);

  row.append(avatar, body);

  elements.messageList.append(row);

  scrollToLatest();
}

// Display errors.
function addErrorMessage(message) {
  const row = createElement("article", "message assistant");

  const avatar = createElement("div", "message-avatar", "!");

  const body = createElement("div", "message-body");

  body.append(createElement("div", "message-label", "GOVAGENT"));

  body.append(
    createElement(
      "div",
      "message-text error-note",
      message || "Something went wrong. Please try again.",
    ),
  );

  row.append(avatar, body);

  elements.messageList.append(row);

  scrollToLatest();
}

// Update the character counter and textarea height.
function updateComposer() {
  const input = elements.input;

  if (!input) return;

  if (elements.characterCount) {
    elements.characterCount.textContent = `${input.value.length} / ${MAX_QUESTION_LENGTH}`;
  }

  input.style.height = "auto";

  input.style.height = `${Math.min(input.scrollHeight, 150)}px`;
}

// Disable the input while the backend generates an answer.
function setSending(sending) {
  isSending = sending;

  elements.sendButton.disabled = sending;
  elements.input.disabled = sending;

  elements.sendButton.innerHTML = sending
    ? '<span aria-hidden="true">…</span>'
    : '<span aria-hidden="true">↑</span>';

  elements.sendButton.setAttribute(
    "aria-label",
    sending ? "Sending question" : "Send question",
  );
}

// Send the question to FastAPI.
async function submitQuestion(rawQuestion) {
  const question = String(rawQuestion || "").trim();

  if (!question || isSending) return;

  if (question.length > MAX_QUESTION_LENGTH) {
    addErrorMessage(
      `Please keep your question under ${MAX_QUESTION_LENGTH} characters.`,
    );

    return;
  }

  elements.welcomePanel.hidden = true;

  addUserMessage(question);

  elements.input.value = "";

  updateComposer();

  setSending(true);

  const typingMessage = addTypingIndicator();

  try {
    const response = await fetch(`${API_BASE}/api/ask`, {
      method: "POST",

      headers: {
        "Content-Type": "application/json",
        Accept: "application/json",
      },

      body: JSON.stringify({
        question: question,
      }),
    });

    const data = await response.json().catch(() => null);

    if (!response.ok) {
      const detail =
        typeof data?.detail === "string"
          ? data.detail
          : `The request failed with status ${response.status}.`;

      throw new Error(detail);
    }

    if (!data || typeof data.answer !== "string") {
      throw new Error(
        "The backend returned an unexpected response. Check /docs and the server terminal.",
      );
    }

    addAssistantMessage(data);
  } catch (error) {
    console.error("GovAgent question request:", error);

    addErrorMessage(
      error.message ||
        "Unable to contact GovAgent. Check that the backend is running.",
    );
  } finally {
    typingMessage?.remove();

    setSending(false);

    elements.input.focus();
  }
}

// Start a fresh conversation.
function startNewConversation() {
  if (isSending) return;

  elements.messageList.replaceChildren();

  elements.welcomePanel.hidden = false;

  elements.input.value = "";

  updateComposer();

  elements.input.focus();
}

// Initialize the frontend.
function initialize() {
  requiredElement(elements.form, "question-form");
  requiredElement(elements.input, "question-input");
  requiredElement(elements.sendButton, "send-button");
  requiredElement(elements.messageList, "message-list");
  requiredElement(elements.welcomePanel, "welcome-panel");
  requiredElement(elements.newChatButton, "new-chat-button");

  // Handle form submission.
  elements.form.addEventListener("submit", (event) => {
    event.preventDefault();

    submitQuestion(elements.input.value);
  });

  // Update the character counter while typing.
  elements.input.addEventListener("input", updateComposer);

  // Enter sends; Shift + Enter creates a new line.
  elements.input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();

      elements.form.requestSubmit();
    }
  });

  // Handle suggested questions.
  document.querySelectorAll("[data-question]").forEach((button) => {
    button.addEventListener("click", () => {
      submitQuestion(button.dataset.question || "");
    });
  });

  // Handle new conversation button.
  elements.newChatButton.addEventListener("click", startNewConversation);

  updateComposer();

  checkHealth();
}

// Wait until HTML has loaded before accessing elements.
if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", initialize, { once: true });
} else {
  initialize();
}
