import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AlertTriangle, CheckCircle2, PanelLeftOpen, Plus, Send, Wrench } from "lucide-react";
import { deleteChat, getChat, listChats, patchChat, streamChat } from "../api";
import ChatSidebar from "./ChatSidebar";

const ACTIVE_CHAT_KEY = "quasar_active_chat_id";

const STARTERS = [
  "Why does Mars appear red, and how is that different from why sunsets are red?",
  "What planets and bright stars can I see tonight from my location?",
  "If I use a 200mm aperture, 1200mm focal length Dobsonian with a 25mm eyepiece, what magnification do I get?",
  "Tell me about M42 and whether a beginner can spot it without a telescope.",
];

export default function ChatView({ location }) {
  const [chats, setChats] = useState([]);
  const [activeChatId, setActiveChatId] = useState(() => localStorage.getItem(ACTIVE_CHAT_KEY) || null);
  const [activeTitle, setActiveTitle] = useState("New chat");
  const [loadingChats, setLoadingChats] = useState(true);
  const [searchQuery, setSearchQuery] = useState("");
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [useRag, setUseRag] = useState(true);
  const [useTools, setUseTools] = useState(true);
  const [streaming, setStreaming] = useState(false);
  const [statusText, setStatusText] = useState("");
  const [selectedMsgIdx, setSelectedMsgIdx] = useState(null);
  const endRef = useRef(null);

  const refreshChats = useCallback(async (query = "") => {
    try {
      const items = await listChats(query);
      setChats(items);
    } catch {
      // Keep existing list if backend is temporarily unreachable
    } finally {
      setLoadingChats(false);
    }
  }, []);

  useEffect(() => {
    const timer = setTimeout(() => {
      refreshChats(searchQuery);
    }, searchQuery ? 160 : 0);
    return () => clearTimeout(timer);
  }, [searchQuery, refreshChats]);

  useEffect(() => {
    const initialId = localStorage.getItem(ACTIVE_CHAT_KEY);
    if (!initialId) return;
    let cancelled = false;
    getChat(initialId)
      .then((chat) => {
        if (cancelled) return;
        const loaded = chat.messages || [];
        setActiveChatId(chat.id);
        setActiveTitle(chat.title || "Chat");
        setMessages(loaded);
        setSelectedMsgIdx(loaded.length ? loaded.length - 1 : null);
      })
      .catch(() => {
        if (cancelled) return;
        localStorage.removeItem(ACTIVE_CHAT_KEY);
        setActiveChatId(null);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  async function handleSelectChat(chatId) {
    if (streaming || chatId === activeChatId) return;
    try {
      const chat = await getChat(chatId);
      const loaded = chat.messages || [];
      setActiveChatId(chat.id);
      setActiveTitle(chat.title || "Chat");
      setMessages(loaded);
      setSelectedMsgIdx(loaded.length ? loaded.length - 1 : null);
      localStorage.setItem(ACTIVE_CHAT_KEY, chat.id);
    } catch {
      // Ignore if deleted concurrently
    }
  }

  function handleNewChat() {
    if (streaming) return;
    setActiveChatId(null);
    setActiveTitle("New chat");
    setMessages([]);
    setSelectedMsgIdx(null);
    setStatusText("");
    localStorage.removeItem(ACTIVE_CHAT_KEY);
  }

  async function handleRenameChat(chatId, newTitle) {
    try {
      const updated = await patchChat(chatId, { title: newTitle });
      setChats((prev) => prev.map((c) => (c.id === chatId ? { ...c, title: updated.title } : c)));
      if (chatId === activeChatId) {
        setActiveTitle(updated.title);
      }
    } catch {
      // Ignore transient failure
    }
  }

  async function handleTogglePin(chatId, pinned) {
    try {
      await patchChat(chatId, { pinned });
      await refreshChats(searchQuery);
    } catch {
      // Ignore transient failure
    }
  }

  async function handleDeleteChat(chatId) {
    try {
      await deleteChat(chatId);
      if (chatId === activeChatId) {
        handleNewChat();
      }
      await refreshChats(searchQuery);
    } catch {
      // Ignore transient failure
    }
  }

  const activeEvidence = useMemo(() => {
    const idx = selectedMsgIdx ?? messages.length - 1;
    for (let i = idx; i >= 0; i--) {
      if (messages[i]?.role === "assistant") {
        return messages[i];
      }
    }
    return null;
  }, [messages, selectedMsgIdx]);

  async function sendMessage(textOverride) {
    const content = (textOverride ?? input).trim();
    if (!content || streaming) return;

    const userMsg = { role: "user", content };
    const nextHistory = [...messages, userMsg];
    const assistantIdx = nextHistory.length;

    setInput("");
    setStreaming(true);
    setStatusText("Starting...");
    setMessages([
      ...nextHistory,
      { role: "assistant", content: "", sources: [], toolCalls: [], claims: [] },
    ]);
    setSelectedMsgIdx(assistantIdx);

    try {
      await streamChat(
        {
          messages: nextHistory.map(({ role, content: c }) => ({ role, content: c })),
          location,
          use_rag: useRag,
          use_tools: useTools,
          chat_id: activeChatId || "new",
        },
        {
          status: (d) => setStatusText(d.detail || d.stage),
          sources: (d) => {
            setMessages((prev) =>
              prev.map((m, i) => (i === assistantIdx ? { ...m, sources: d.sources || [] } : m)),
            );
          },
          tool_result: (d) => {
            setMessages((prev) =>
              prev.map((m, i) =>
                i === assistantIdx ? { ...m, toolCalls: [...(m.toolCalls || []), d] } : m,
              ),
            );
          },
          token: (d) => {
            setMessages((prev) =>
              prev.map((m, i) =>
                i === assistantIdx ? { ...m, content: (m.content || "") + (d.text || "") } : m,
              ),
            );
            endRef.current?.scrollIntoView({ behavior: "smooth" });
          },
          done: (d) => {
            setMessages((prev) =>
              prev.map((m, i) =>
                i === assistantIdx
                  ? {
                      ...m,
                      content: d.answer || m.content,
                      sources: d.sources || m.sources,
                      toolCalls: d.tool_calls || m.toolCalls,
                      claims: d.claims || [],
                    }
                  : m,
              ),
            );
            setStatusText("");
            if (d.chat_id) {
              setActiveChatId(d.chat_id);
              localStorage.setItem(ACTIVE_CHAT_KEY, d.chat_id);
              if (d.title) setActiveTitle(d.title);
              refreshChats(searchQuery);
            }
          },
          error: (d) => {
            setMessages((prev) =>
              prev.map((m, i) =>
                i === assistantIdx ? { ...m, content: `Error: ${d.message || "Request failed."}` } : m,
              ),
            );
            setStatusText("");
            if (d.chat_id) {
              setActiveChatId(d.chat_id);
              localStorage.setItem(ACTIVE_CHAT_KEY, d.chat_id);
              if (d.title) setActiveTitle(d.title);
              refreshChats(searchQuery);
            }
          },
        },
      );
    } catch (err) {
      setMessages((prev) =>
        prev.map((m, i) =>
          i === assistantIdx ? { ...m, content: `Connection error: ${err.message}` } : m,
        ),
      );
    } finally {
      setStreaming(false);
      setStatusText("");
    }
  }

  return (
    <div className={`workspace ${sidebarCollapsed ? "sidebar-collapsed" : ""}`}>
      {!sidebarCollapsed && (
        <ChatSidebar
          chats={chats}
          activeChatId={activeChatId}
          loading={loadingChats}
          streaming={streaming}
          mobileOpen={mobileSidebarOpen}
          searchQuery={searchQuery}
          onSearchChange={setSearchQuery}
          onNewChat={handleNewChat}
          onSelectChat={handleSelectChat}
          onRenameChat={handleRenameChat}
          onTogglePin={handleTogglePin}
          onDeleteChat={handleDeleteChat}
          onCollapse={() => setSidebarCollapsed(true)}
          onCloseMobile={() => setMobileSidebarOpen(false)}
        />
      )}

      <section className="chat-pane">
        <div className="chat-subheader">
          <div className="chat-subheader-left">
            {sidebarCollapsed ? (
              <button
                type="button"
                className="icon-btn"
                title="Show chat history"
                aria-label="Show chat history"
                onClick={() => setSidebarCollapsed(false)}
              >
                <PanelLeftOpen size={16} />
              </button>
            ) : (
              <button
                type="button"
                className="icon-btn mobile-only"
                title="Open chat history"
                aria-label="Open chat history"
                onClick={() => setMobileSidebarOpen(true)}
              >
                <PanelLeftOpen size={16} />
              </button>
            )}
            <span className="chat-subheader-title" title={activeTitle}>
              {activeTitle}
            </span>
          </div>
          {sidebarCollapsed && (
            <button
              type="button"
              className="btn-ghost compact"
              disabled={streaming}
              onClick={handleNewChat}
            >
              <Plus size={14} /> New chat
            </button>
          )}
        </div>

        <div className="messages-scroll">
          {messages.length === 0 ? (
            <div className="chat-empty">
              <div className="chat-empty-hero">
                <img src="/quasar-logo.jpg" alt="Quasar logo" className="chat-hero-logo" />
                <div>
                  <h1>Ask anything about the night sky</h1>
                  <p>
                    Answers draw from cleaned astronomy references, deterministic Skyfield
                    calculations, and explicit claim verification.
                  </p>
                </div>
              </div>
              <div className="starter-grid">
                {STARTERS.map((q) => (
                  <button key={q} className="starter-btn" onClick={() => sendMessage(q)}>
                    {q}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            messages.map((msg, idx) => (
              <div
                key={idx}
                className={`msg-row ${msg.role}`}
                onClick={() => msg.role === "assistant" && setSelectedMsgIdx(idx)}
              >
                <div className="msg-role">
                  <span>{msg.role === "user" ? "You" : "Quasar"}</span>
                  {msg.toolCalls?.length > 0 && (
                    <span className="badge verified">
                      <Wrench size={12} /> {msg.toolCalls.map((t) => t.tool).join(", ")}
                    </span>
                  )}
                </div>
                <div className="msg-bubble">
                  {msg.content || (streaming && idx === messages.length - 1 ? statusText || "Thinking..." : "")}
                  {msg.claims?.length > 0 && (
                    <div className="claims-strip">
                      {msg.claims.map((c, ci) => (
                        <span
                          key={ci}
                          className={`badge ${c.badge}`}
                          title={c.text}
                        >
                          {c.badge === "verified" ? (
                            <CheckCircle2 size={12} />
                          ) : (
                            <AlertTriangle size={12} />
                          )}
                          {c.badge === "verified" ? "Grounded claim" : "Check claim"}
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            ))
          )}
          <div ref={endRef} />
        </div>

        <div className="composer-wrap">
          <div className="composer-controls">
            <label>
              <input type="checkbox" checked={useRag} onChange={(e) => setUseRag(e.target.checked)} />
              Use RAG corpus
            </label>
            <label>
              <input
                type="checkbox"
                checked={useTools}
                onChange={(e) => setUseTools(e.target.checked)}
              />
              Enable Skyfield & optics tools
            </label>
            {statusText && <span>{statusText}</span>}
          </div>
          <div className="composer-box">
            <textarea
              rows={1}
              placeholder="Ask about a planet, nebula, telescope eyepiece, or tonight's sky..."
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  sendMessage();
                }
              }}
            />
            <button
              className="btn-primary"
              disabled={streaming || !input.trim()}
              onClick={() => sendMessage()}
            >
              <Send size={16} />
              Send
            </button>
          </div>
        </div>
      </section>

      <aside className="evidence-drawer">
        <h3 className="drawer-heading">Evidence & Citations</h3>
        {!activeEvidence ? (
          <p className="evidence-snippet">
            Retrieved corpus passages, tool outputs, and sentence-level verification badges appear
            here as Quasar answers.
          </p>
        ) : (
          <>
            {activeEvidence.toolCalls?.map((tc, i) => (
              <div key={`tool-${i}`} className="evidence-card">
                <h4>Tool: {tc.tool}</h4>
                <div className="evidence-meta">{JSON.stringify(tc.args)}</div>
                <pre>{JSON.stringify(tc.result, null, 2)}</pre>
              </div>
            ))}

            {activeEvidence.sources?.map((s, i) => (
              <div key={`src-${i}`} className="evidence-card">
                <h4>[{i + 1}] {s.title || s.chunk_id}</h4>
                <div className="evidence-meta">
                  {s.source} · {s.license} · score {s.score}
                </div>
                <p className="evidence-snippet">{s.text.slice(0, 260)}...</p>
                {s.url && (
                  <a href={s.url} target="_blank" rel="noreferrer">
                    Open source
                  </a>
                )}
              </div>
            ))}

            {activeEvidence.claims?.length > 0 && (
              <div className="evidence-card">
                <h4>Claim Audit</h4>
                {activeEvidence.claims.map((c, i) => (
                  <p key={i} className="evidence-snippet" style={{ marginBottom: 6 }}>
                    <strong style={{ color: c.badge === "verified" ? "var(--status-ok)" : "var(--status-warn)" }}>
                      {c.badge === "verified" ? "Verified:" : "Caution:"}
                    </strong>{" "}
                    {c.text}
                  </p>
                ))}
              </div>
            )}
          </>
        )}
      </aside>
    </div>
  );
}
