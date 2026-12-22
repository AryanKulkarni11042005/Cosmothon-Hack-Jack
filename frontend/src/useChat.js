import { useCallback, useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import { deleteChat, getChat, listChats, patchChat, streamChat } from "./api";

const ACTIVE_CHAT_KEY = "quasar_active_chat_id";

function readActiveId() {
  try {
    return localStorage.getItem(ACTIVE_CHAT_KEY);
  } catch {
    return null;
  }
}

function writeActiveId(id) {
  try {
    if (id) localStorage.setItem(ACTIVE_CHAT_KEY, id);
    else localStorage.removeItem(ACTIVE_CHAT_KEY);
  } catch {
    // storage blocked (private mode): the chat still works, it just is not restored on reload
  }
}

// The user's local time as ISO 8601 with UTC offset ("2026-12-11T21:00:00+05:30"): the models were trained to read
// "tonight at 9 pm" against this line, so it must be local time, not UTC.
export function localIsoNow(d = new Date()) {
  const pad = (n) => String(Math.trunc(Math.abs(n))).padStart(2, "0");
  const off = -d.getTimezoneOffset();
  const sign = off >= 0 ? "+" : "-";
  return (
    `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}` +
    `T${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}` +
    `${sign}${pad(off / 60)}:${pad(off % 60)}`
  );
}

/** Chat history + the active conversation + streaming. Shared by the sidebar and the chat view. */
export default function useChat({ location, model }) {
  const [chats, setChats] = useState([]);
  const [loadingChats, setLoadingChats] = useState(true);
  const [searchQuery, setSearchQuery] = useState("");
  const [activeChatId, setActiveChatId] = useState(() => readActiveId());
  const [activeTitle, setActiveTitle] = useState("New chat");
  const [messages, setMessages] = useState([]);
  const [streaming, setStreaming] = useState(false);
  const [statusText, setStatusText] = useState("");
  const [useRag, setUseRag] = useState(true);
  const [useTools, setUseTools] = useState(true);

  const abortRef = useRef(null);
  // Messages at or after this index animate in; older ones (loaded from history) render instantly.
  const liveStartIdxRef = useRef(Infinity);

  const refreshChats = useCallback(async (query = "") => {
    try {
      setChats(await listChats(query));
    } catch {
      // keep the current list if the backend is briefly unreachable
    } finally {
      setLoadingChats(false);
    }
  }, []);

  useEffect(() => {
    const timer = setTimeout(() => refreshChats(searchQuery), searchQuery ? 160 : 0);
    return () => clearTimeout(timer);
  }, [searchQuery, refreshChats]);

  useEffect(() => {
    const initialId = readActiveId();
    if (!initialId) return undefined;
    let cancelled = false;
    getChat(initialId)
      .then((chat) => {
        if (cancelled) return;
        const loaded = chat.messages || [];
        liveStartIdxRef.current = loaded.length;
        setActiveChatId(chat.id);
        setActiveTitle(chat.title || "Chat");
        setMessages(loaded);
      })
      .catch(() => {
        if (cancelled) return;
        writeActiveId(null);
        setActiveChatId(null);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const selectChat = useCallback(
    async (chatId) => {
      if (streaming || chatId === activeChatId) return;
      try {
        const chat = await getChat(chatId);
        const loaded = chat.messages || [];
        liveStartIdxRef.current = loaded.length;
        setActiveChatId(chat.id);
        setActiveTitle(chat.title || "Chat");
        setMessages(loaded);
        writeActiveId(chat.id);
      } catch {
        toast.error("Could not open that chat");
      }
    },
    [streaming, activeChatId],
  );

  const newChat = useCallback(() => {
    if (streaming) return;
    liveStartIdxRef.current = Infinity;
    setActiveChatId(null);
    setActiveTitle("New chat");
    setMessages([]);
    setStatusText("");
    writeActiveId(null);
  }, [streaming]);

  const renameChat = useCallback(
    async (chatId, title) => {
      try {
        const updated = await patchChat(chatId, { title });
        setChats((prev) => prev.map((c) => (c.id === chatId ? { ...c, title: updated.title } : c)));
        if (chatId === activeChatId) setActiveTitle(updated.title);
      } catch {
        toast.error("Could not rename the chat");
      }
    },
    [activeChatId],
  );

  const togglePin = useCallback(
    async (chatId, pinned) => {
      try {
        await patchChat(chatId, { pinned });
        await refreshChats(searchQuery);
      } catch {
        toast.error("Could not update the pin");
      }
    },
    [refreshChats, searchQuery],
  );

  const removeChat = useCallback(
    async (chatId) => {
      try {
        await deleteChat(chatId);
        if (chatId === activeChatId) newChat();
        await refreshChats(searchQuery);
      } catch {
        toast.error("Could not delete the chat");
      }
    },
    [activeChatId, newChat, refreshChats, searchQuery],
  );

  const stop = useCallback(() => {
    abortRef.current?.abort();
  }, []);

  async function runTurn(history, { forceWeb = false, forceNew = false } = {}) {
    const assistantIdx = history.length;
    liveStartIdxRef.current = Math.min(liveStartIdxRef.current, Math.max(0, history.length - 1));
    const controller = new AbortController();
    abortRef.current = controller;

    const patch = (fn) => setMessages((prev) => prev.map((m, i) => (i === assistantIdx ? fn(m) : m)));

    setStreaming(true);
    setStatusText(forceWeb ? "Searching live web..." : "Starting");
    setMessages([
      ...history,
      { role: "assistant", content: "", sources: [], toolCalls: [], claims: [], offerWebSearch: false, usedWeb: forceWeb },
    ]);

    try {
      await streamChat(
        {
          messages: history.map(({ role, content }) => ({ role, content })),
          location,
          model,
          local_time: localIsoNow(),
          use_rag: forceWeb ? false : useRag,
          use_tools: forceWeb ? false : useTools,
          use_web: forceWeb,
          chat_id: forceNew ? "new" : activeChatId || "new",
        },
        {
          status: (d) => setStatusText(d.detail || d.stage || ""),
          sources: (d) => patch((m) => ({ ...m, sources: d.sources || [] })),
          tool_result: (d) => patch((m) => ({ ...m, toolCalls: [...(m.toolCalls || []), d] })),
          token: (d) => patch((m) => ({ ...m, content: (m.content || "") + (d.text || "") })),
          done: (d) => {
            patch((m) => ({
              ...m,
              content: d.answer || m.content,
              sources: d.sources || m.sources,
              toolCalls: d.tool_calls || m.toolCalls,
              claims: d.claims || [],
              offerWebSearch: Boolean(d.offer_web_search),
              usedWeb: forceWeb || m.usedWeb,
            }));
            setStatusText("");
            if (d.chat_id) {
              setActiveChatId(d.chat_id);
              writeActiveId(d.chat_id);
              if (d.title) setActiveTitle(d.title);
              refreshChats(searchQuery);
            }
          },
          error: (d) => {
            patch((m) => ({ ...m, content: m.content || "", error: d.message || "Request failed." }));
            setStatusText("");
          },
        },
        { signal: controller.signal },
      );
    } catch (err) {
      if (err.name === "AbortError") {
        patch((m) => ({ ...m, stopped: true }));
      } else {
        patch((m) => ({ ...m, error: `Connection error: ${err.message}` }));
      }
    } finally {
      abortRef.current = null;
      setStreaming(false);
      setStatusText("");
    }
  }

  async function send(text) {
    const content = (text || "").trim();
    if (!content || streaming) return;
    await runTurn([...messages, { role: "user", content }]);
  }

  async function askFresh(text) {
    const content = (text || "").trim();
    if (!content || streaming) return;
    liveStartIdxRef.current = 0;
    setActiveChatId(null);
    setActiveTitle("New chat");
    setStatusText("");
    writeActiveId(null);
    await runTurn([{ role: "user", content }], { forceNew: true });
  }

  async function regenerate() {
    if (streaming || messages.length < 2) return;
    const trimmed = messages[messages.length - 1]?.role === "assistant" ? messages.slice(0, -1) : messages;
    await runTurn(trimmed);
  }

  async function searchWeb(assistantIdx) {
    if (streaming || assistantIdx <= 0) return;
    const history = messages.slice(0, assistantIdx);
    if (!history.length || history[history.length - 1]?.role !== "user") return;
    await runTurn(history, { forceWeb: true });
  }

  return {
    chats,
    loadingChats,
    searchQuery,
    setSearchQuery,
    activeChatId,
    activeTitle,
    messages,
    streaming,
    statusText,
    useRag,
    setUseRag,
    useTools,
    setUseTools,
    liveStartIdx: liveStartIdxRef.current,
    selectChat,
    newChat,
    renameChat,
    togglePin,
    removeChat,
    send,
    askFresh,
    regenerate,
    searchWeb,
    stop,
  };
}
