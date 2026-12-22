const API_BASE = (import.meta.env.VITE_API_BASE || "").replace(/\/$/, "");
const SESSION_KEY = "quasar_session_id";
let memorySessionId = null;

export function apiUrl(path) {
  return `${API_BASE}${path}`;
}

export function getSessionId() {
  if (memorySessionId) return memorySessionId;
  let sid = null;
  try {
    sid = localStorage.getItem(SESSION_KEY);
  } catch {
    sid = null;
  }
  if (!sid) {
    sid =
      typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
        ? crypto.randomUUID()
        : `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
    try {
      localStorage.setItem(SESSION_KEY, sid);
    } catch {
      // storage blocked (private mode): fall back to in-memory session id for this tab
    }
  }
  memorySessionId = sid;
  return sid;
}

function sessionHeaders(extra = {}) {
  return { "X-Session-ID": getSessionId(), ...extra };
}

export async function fetchHealth() {
  const res = await fetch(apiUrl("/api/health"));
  if (!res.ok) throw new Error(`Health check failed (${res.status})`);
  return res.json();
}

export async function callTool(toolName, payload) {
  const res = await fetch(apiUrl(`/api/tools/${toolName}`), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(`Tool ${toolName} failed (${res.status})`);
  return res.json();
}

export async function callIdentify(payload) {
  const res = await fetch(apiUrl("/api/identify"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(`Identify failed (${res.status})`);
  return res.json();
}

export async function listChats(query = "") {
  const qs = query.trim() ? `?q=${encodeURIComponent(query.trim())}` : "";
  const res = await fetch(apiUrl(`/api/chats${qs}`), { headers: sessionHeaders() });
  if (!res.ok) throw new Error(`Failed to list chats (${res.status})`);
  const data = await res.json();
  return data.chats || [];
}

export async function getChat(chatId) {
  const res = await fetch(apiUrl(`/api/chats/${encodeURIComponent(chatId)}`), {
    headers: sessionHeaders(),
  });
  if (!res.ok) throw new Error(`Failed to load chat (${res.status})`);
  return res.json();
}

export async function saveChat(payload) {
  const res = await fetch(apiUrl("/api/chats"), {
    method: "POST",
    headers: sessionHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(`Failed to save chat (${res.status})`);
  return res.json();
}

export async function patchChat(chatId, payload) {
  const res = await fetch(apiUrl(`/api/chats/${encodeURIComponent(chatId)}`), {
    method: "PATCH",
    headers: sessionHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(`Failed to update chat (${res.status})`);
  return res.json();
}

export async function deleteChat(chatId) {
  const res = await fetch(apiUrl(`/api/chats/${encodeURIComponent(chatId)}`), {
    method: "DELETE",
    headers: sessionHeaders(),
  });
  if (!res.ok) throw new Error(`Failed to delete chat (${res.status})`);
  return res.json();
}

export async function streamChat(payload, handlers, { signal } = {}) {
  const res = await fetch(apiUrl("/api/chat"), {
    method: "POST",
    headers: sessionHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
    signal,
  });
  if (!res.ok || !res.body) {
    throw new Error(`Chat request failed (${res.status})`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  function dispatchBlock(block) {
    if (!block.trim()) return;
    let eventName = "message";
    const dataLines = [];
    for (const line of block.split("\n")) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }
    if (!dataLines.length) return;
    let parsed;
    try {
      parsed = JSON.parse(dataLines.join("\n"));
    } catch {
      return;
    }
    handlers[eventName]?.(parsed);
  }

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const blocks = buffer.split("\n\n");
    buffer = blocks.pop() || "";

    for (const block of blocks) {
      dispatchBlock(block);
    }
  }
  buffer += decoder.decode();
  if (buffer.trim()) {
    for (const block of buffer.split("\n\n")) {
      dispatchBlock(block);
    }
  }
}
