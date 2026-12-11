import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  Copy,
  MapPin,
  PanelLeftOpen,
  Plus,
  RotateCcw,
  Send,
  Square,
  Wrench,
} from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { toast } from "sonner";
import clsx from "clsx";
import { deleteChat, getChat, listChats, patchChat, streamChat } from "../api";
import ChatSidebar from "./ChatSidebar";

const ACTIVE_CHAT_KEY = "quasar_active_chat_id";

const STARTERS = [
  "Why does Mars appear red, and how is that different from why sunsets are red?",
  "What planets and bright stars can I see tonight from my location?",
  "If I use a 200mm aperture, 1200mm focal length Dobsonian with a 25mm eyepiece, what magnification do I get?",
  "Tell me about M42 and whether a beginner can spot it without a telescope.",
];

const STARTER_DELAYS = ["75ms", "130ms", "170ms", "200ms"];

function renderInline(text, keyPrefix, onCiteClick) {
  const tokenRe = /(\*\*[^*]+\*\*|`[^`]+`|\[(\d+)\])/g;
  const parts = [];
  let last = 0;
  let match;
  let idx = 0;

  while ((match = tokenRe.exec(text)) !== null) {
    if (match.index > last) {
      parts.push(text.slice(last, match.index));
    }
    const raw = match[0];
    if (match[2]) {
      const n = Number(match[2]);
      parts.push(
        <button
          key={`${keyPrefix}-cite-${idx++}`}
          type="button"
          className="citation-pill"
          title={`Jump to source [${n}]`}
          onClick={(e) => {
            e.stopPropagation();
            onCiteClick?.(n);
          }}
        >
          [{n}]
        </button>,
      );
    } else if (raw.startsWith("**") && raw.endsWith("**")) {
      parts.push(<strong key={`${keyPrefix}-b-${idx++}`}>{raw.slice(2, -2)}</strong>);
    } else if (raw.startsWith("`") && raw.endsWith("`")) {
      parts.push(
        <code key={`${keyPrefix}-c-${idx++}`} className="inline-code">
          {raw.slice(1, -1)}
        </code>,
      );
    }
    last = tokenRe.lastIndex;
  }
  if (last < text.length) {
    parts.push(text.slice(last));
  }
  return parts;
}

function splitTableRow(line) {
  return line
    .trim()
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split("|")
    .map((c) => c.trim());
}

function RichMessage({ text, onCiteClick }) {
  const segments = useMemo(() => (text || "").split(/(```[\s\S]*?```)/g), [text]);

  return (
    <div className="msg-md">
      {segments.map((seg, sIdx) => {
        if (!seg) return null;
        if (seg.startsWith("```") && seg.endsWith("```")) {
          const code = seg.replace(/^```[^\n]*\n?/, "").replace(/\n?```$/, "");
          return (
            <pre key={sIdx} className="code-block">
              <code>{code}</code>
            </pre>
          );
        }

        const blocks = seg.trim().split(/\n{2,}/);
        return blocks.map((block, bIdx) => {
          const lines = block.split("\n").filter((l) => l.trim().length > 0);
          if (!lines.length) return null;

          if (lines.length === 1 && /^#{1,3}\s+/.test(lines[0])) {
            return (
              <h4 key={`${sIdx}-${bIdx}`} className="md-heading">
                {renderInline(lines[0].replace(/^#{1,3}\s+/, ""), `${sIdx}-${bIdx}-h`, onCiteClick)}
              </h4>
            );
          }

          if (
            lines.length >= 2 &&
            lines[0].includes("|") &&
            /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[1])
          ) {
            const headers = splitTableRow(lines[0]);
            const rows = lines.slice(2).map(splitTableRow);
            return (
              <div key={`${sIdx}-${bIdx}`} className="md-table-wrap">
                <table className="md-table">
                  <thead>
                    <tr>
                      {headers.map((h, hi) => (
                        <th key={hi}>{renderInline(h, `${sIdx}-${bIdx}-th-${hi}`, onCiteClick)}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((row, ri) => (
                      <tr key={ri}>
                        {headers.map((_, ci) => (
                          <td key={ci}>
                            {renderInline(row[ci] || "", `${sIdx}-${bIdx}-td-${ri}-${ci}`, onCiteClick)}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            );
          }

          if (lines.every((l) => /^\s*[-*]\s+/.test(l))) {
            return (
              <ul key={`${sIdx}-${bIdx}`}>
                {lines.map((l, li) => (
                  <li key={li}>
                    {renderInline(l.replace(/^\s*[-*]\s+/, ""), `${sIdx}-${bIdx}-${li}`, onCiteClick)}
                  </li>
                ))}
              </ul>
            );
          }

          if (lines.every((l) => /^\s*\d+\.\s+/.test(l))) {
            return (
              <ol key={`${sIdx}-${bIdx}`}>
                {lines.map((l, li) => (
                  <li key={li}>
                    {renderInline(l.replace(/^\s*\d+\.\s+/, ""), `${sIdx}-${bIdx}-${li}`, onCiteClick)}
                  </li>
                ))}
              </ol>
            );
          }

          return (
            <p key={`${sIdx}-${bIdx}`}>
              {lines.map((line, li) => (
                <span key={li}>
                  {li > 0 && <br />}
                  {renderInline(line, `${sIdx}-${bIdx}-${li}`, onCiteClick)}
                </span>
              ))}
            </p>
          );
        });
      })}
    </div>
  );
}

function CopyButton({ text }) {
  const [copied, setCopied] = useState(false);

  async function handleCopy(e) {
    e.stopPropagation();
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      toast.success("Copied response");
      setTimeout(() => setCopied(false), 1600);
    } catch {
      toast.error("Could not copy to clipboard");
    }
  }

  return (
    <button
      type="button"
      className="icon-btn tiny"
      title="Copy response"
      aria-label="Copy response"
      onClick={handleCopy}
    >
      <span className="icon-morph">
        <AnimatePresence mode="wait" initial={false}>
          {copied ? (
            <motion.span
              key="check"
              initial={{ opacity: 0, filter: "blur(2px)", scale: 0.9 }}
              animate={{ opacity: 1, filter: "blur(0px)", scale: 1 }}
              exit={{ opacity: 0, filter: "blur(2px)", scale: 0.9 }}
              transition={{ duration: 0.14, ease: [0.23, 1, 0.32, 1] }}
              style={{ display: "inline-flex", color: "var(--status-ok)" }}
            >
              <Check size={13} />
            </motion.span>
          ) : (
            <motion.span
              key="copy"
              initial={{ opacity: 0, filter: "blur(2px)", scale: 0.9 }}
              animate={{ opacity: 1, filter: "blur(0px)", scale: 1 }}
              exit={{ opacity: 0, filter: "blur(2px)", scale: 0.9 }}
              transition={{ duration: 0.14, ease: [0.23, 1, 0.32, 1] }}
              style={{ display: "inline-flex" }}
            >
              <Copy size={13} />
            </motion.span>
          )}
        </AnimatePresence>
      </span>
    </button>
  );
}

export default function ChatView({ location, onUpdateLocation }) {
  const [chats, setChats] = useState([]);
  const [activeChatId, setActiveChatId] = useState(() => localStorage.getItem(ACTIVE_CHAT_KEY) || null);
  const [activeTitle, setActiveTitle] = useState("New chat");
  const [loadingChats, setLoadingChats] = useState(true);
  const [searchQuery, setSearchQuery] = useState("");
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);
  const [locOpen, setLocOpen] = useState(false);
  const [locDraft, setLocDraft] = useState(() => ({ lat: location.lat, lon: location.lon }));
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [useRag, setUseRag] = useState(true);
  const [useTools, setUseTools] = useState(true);
  const [streaming, setStreaming] = useState(false);
  const [statusText, setStatusText] = useState("");
  const [selectedMsgIdx, setSelectedMsgIdx] = useState(null);
  const [highlightedSrc, setHighlightedSrc] = useState(null);

  const endRef = useRef(null);
  const textareaRef = useRef(null);
  const abortRef = useRef(null);
  const liveStartIdxRef = useRef(Infinity);
  const sourceCardRefs = useRef({});
  const locWrapRef = useRef(null);

  useEffect(() => {
    setLocDraft({ lat: location.lat, lon: location.lon });
  }, [location.lat, location.lon]);

  useEffect(() => {
    if (!locOpen) return;
    function onDocDown(e) {
      if (locWrapRef.current && !locWrapRef.current.contains(e.target)) {
        setLocOpen(false);
      }
    }
    function onKey(e) {
      if (e.key === "Escape") setLocOpen(false);
    }
    document.addEventListener("pointerdown", onDocDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("pointerdown", onDocDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [locOpen]);

  function useBrowserGPS() {
    if (!navigator.geolocation) {
      toast.error("Geolocation unsupported in this browser");
      return;
    }
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        const lat = Number(pos.coords.latitude.toFixed(4));
        const lon = Number(pos.coords.longitude.toFixed(4));
        onUpdateLocation?.({ lat, lon });
        setLocOpen(false);
        toast.success(`Observer set to ${lat}, ${lon}`);
      },
      (err) => toast.error(`GPS error: ${err.message}`),
    );
  }

  function applyManualLocation(e) {
    e.preventDefault();
    const lat = Number(locDraft.lat);
    const lon = Number(locDraft.lon);
    if (!Number.isFinite(lat) || lat < -90 || lat > 90 || !Number.isFinite(lon) || lon < -180 || lon > 180) {
      toast.error("Enter lat (-90..90) and lon (-180..180)");
      return;
    }
    onUpdateLocation?.({ lat: Number(lat.toFixed(4)), lon: Number(lon.toFixed(4)) });
    setLocOpen(false);
    toast.success(`Observer updated to ${lat.toFixed(2)}, ${lon.toFixed(2)}`);
  }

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
        liveStartIdxRef.current = loaded.length;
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

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
  }, [input]);

  const { activeEvidence, activeEvidenceIdx } = useMemo(() => {
    const idx = selectedMsgIdx ?? messages.length - 1;
    for (let i = idx; i >= 0; i--) {
      if (messages[i]?.role === "assistant") {
        return { activeEvidence: messages[i], activeEvidenceIdx: i };
      }
    }
    return { activeEvidence: null, activeEvidenceIdx: -1 };
  }, [messages, selectedMsgIdx]);

  async function handleSelectChat(chatId) {
    if (streaming || chatId === activeChatId) return;
    try {
      const chat = await getChat(chatId);
      const loaded = chat.messages || [];
      liveStartIdxRef.current = loaded.length;
      setActiveChatId(chat.id);
      setActiveTitle(chat.title || "Chat");
      setMessages(loaded);
      setSelectedMsgIdx(loaded.length ? loaded.length - 1 : null);
      setHighlightedSrc(null);
      localStorage.setItem(ACTIVE_CHAT_KEY, chat.id);
    } catch {
      toast.error("Failed to open chat");
    }
  }

  function handleNewChat() {
    if (streaming) return;
    liveStartIdxRef.current = Infinity;
    setActiveChatId(null);
    setActiveTitle("New chat");
    setMessages([]);
    setSelectedMsgIdx(null);
    setHighlightedSrc(null);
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
      toast.success("Chat renamed");
    } catch {
      toast.error("Failed to rename chat");
    }
  }

  async function handleTogglePin(chatId, pinned) {
    try {
      await patchChat(chatId, { pinned });
      await refreshChats(searchQuery);
      toast.success(pinned ? "Pinned chat" : "Unpinned chat");
    } catch {
      toast.error("Failed to update pin");
    }
  }

  async function handleDeleteChat(chatId) {
    try {
      await deleteChat(chatId);
      if (chatId === activeChatId) {
        handleNewChat();
      }
      await refreshChats(searchQuery);
      toast("Chat deleted");
    } catch {
      toast.error("Failed to delete chat");
    }
  }

  function stopStreaming() {
    abortRef.current?.abort();
    toast("Stopped response");
  }

  function focusCitation(msgIdx, num) {
    setSelectedMsgIdx(msgIdx);
    const targetIdx = num - 1;
    setHighlightedSrc(targetIdx);
    setTimeout(() => {
      sourceCardRefs.current[targetIdx]?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }, 60);
    setTimeout(() => setHighlightedSrc(null), 2200);
  }

  async function runTurn(historyMessages) {
    const assistantIdx = historyMessages.length;
    liveStartIdxRef.current = Math.min(liveStartIdxRef.current, Math.max(0, historyMessages.length - 1));

    const controller = new AbortController();
    abortRef.current = controller;

    setStreaming(true);
    setStatusText("Starting...");
    setHighlightedSrc(null);
    setMessages([
      ...historyMessages,
      { role: "assistant", content: "", sources: [], toolCalls: [], claims: [] },
    ]);
    setSelectedMsgIdx(assistantIdx);

    try {
      await streamChat(
        {
          messages: historyMessages.map(({ role, content: c }) => ({ role, content: c })),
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
          },
        },
        { signal: controller.signal },
      );
    } catch (err) {
      if (err.name !== "AbortError") {
        setMessages((prev) =>
          prev.map((m, i) =>
            i === assistantIdx ? { ...m, content: `Connection error: ${err.message}` } : m,
          ),
        );
      }
    } finally {
      abortRef.current = null;
      setStreaming(false);
      setStatusText("");
    }
  }

  async function sendMessage(textOverride) {
    const content = (textOverride ?? input).trim();
    if (!content || streaming) return;
    setInput("");
    await runTurn([...messages, { role: "user", content }]);
  }

  async function regenerateLast() {
    if (streaming || messages.length < 2) return;
    const trimmed = messages[messages.length - 1]?.role === "assistant" ? messages.slice(0, -1) : messages;
    await runTurn(trimmed);
  }

  return (
    <div className={clsx("workspace", sidebarCollapsed && "sidebar-collapsed")}>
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
                {STARTERS.map((q, si) => (
                  <button
                    key={q}
                    type="button"
                    className="starter-btn"
                    style={{ "--delay": STARTER_DELAYS[si] || "200ms" }}
                    onClick={() => sendMessage(q)}
                  >
                    {q}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            messages.map((msg, idx) => {
              const shouldAnimate = idx >= liveStartIdxRef.current;
              const isSelected = msg.role === "assistant" && idx === activeEvidenceIdx;
              const isLastAssistant = msg.role === "assistant" && idx === messages.length - 1;

              return (
                <motion.div
                  key={`${activeChatId || "live"}-${idx}`}
                  initial={shouldAnimate ? { opacity: 0, y: 6, scale: 0.985 } : false}
                  animate={{ opacity: 1, y: 0, scale: 1 }}
                  transition={{ duration: 0.2, ease: [0.23, 1, 0.32, 1] }}
                  className={clsx("msg-row", msg.role, isSelected && "selected")}
                  onClick={() => msg.role === "assistant" && setSelectedMsgIdx(idx)}
                >
                  <div className="msg-role">
                    <div className="msg-role-left">
                      <span>{msg.role === "user" ? "You" : "Quasar"}</span>
                      {msg.toolCalls?.length > 0 && (
                        <span className="badge verified">
                          <Wrench size={12} /> {msg.toolCalls.map((t) => t.tool).join(", ")}
                        </span>
                      )}
                    </div>
                    {msg.role === "assistant" && msg.content && (
                      <div className="msg-actions">
                        <CopyButton text={msg.content} />
                        {isLastAssistant && !streaming && (
                          <button
                            type="button"
                            className="icon-btn tiny"
                            title="Regenerate response"
                            aria-label="Regenerate response"
                            onClick={(e) => {
                              e.stopPropagation();
                              regenerateLast();
                            }}
                          >
                            <RotateCcw size={13} />
                          </button>
                        )}
                      </div>
                    )}
                  </div>

                  <div className="msg-bubble">
                    {msg.content ? (
                      msg.role === "assistant" ? (
                        <RichMessage
                          text={msg.content}
                          onCiteClick={(num) => focusCitation(idx, num)}
                        />
                      ) : (
                        msg.content
                      )
                    ) : streaming && idx === messages.length - 1 ? (
                      <span className="thinking-pill">
                        <span className="thinking-spinner" />
                        {statusText || "Thinking..."}
                      </span>
                    ) : (
                      ""
                    )}

                    {msg.claims?.length > 0 && (
                      <div className="claims-strip">
                        {msg.claims.map((c, ci) => (
                          <span key={ci} className={clsx("badge", c.badge)} title={c.text}>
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
                </motion.div>
              );
            })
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
            <div ref={locWrapRef} className="loc-wrap">
              <button
                type="button"
                className="loc-btn num-readout"
                title="Set observer latitude/longitude for sky tools"
                onClick={() => setLocOpen((o) => !o)}
              >
                <MapPin size={13} /> {location.lat.toFixed(2)}, {location.lon.toFixed(2)}
              </button>
              <AnimatePresence>
                {locOpen && (
                  <motion.form
                    initial={{ opacity: 0, scale: 0.95 }}
                    animate={{ opacity: 1, scale: 1 }}
                    exit={{ opacity: 0, scale: 0.95 }}
                    transition={{ duration: 0.16, ease: [0.23, 1, 0.32, 1] }}
                    className="loc-popover"
                    onSubmit={applyManualLocation}
                  >
                    <button type="button" className="btn-ghost compact" onClick={useBrowserGPS}>
                      <MapPin size={13} /> Use Browser GPS
                    </button>
                    <div className="field-row" style={{ margin: "8px 0" }}>
                      <label className="field-group">
                        <span>Lat</span>
                        <input
                          type="number"
                          step="0.01"
                          value={locDraft.lat}
                          onChange={(e) => setLocDraft((d) => ({ ...d, lat: e.target.value }))}
                        />
                      </label>
                      <label className="field-group">
                        <span>Lon</span>
                        <input
                          type="number"
                          step="0.01"
                          value={locDraft.lon}
                          onChange={(e) => setLocDraft((d) => ({ ...d, lon: e.target.value }))}
                        />
                      </label>
                    </div>
                    <button type="submit" className="btn-primary compact-submit">
                      Apply location
                    </button>
                  </motion.form>
                )}
              </AnimatePresence>
            </div>
            {statusText && <span>{statusText}</span>}
          </div>
          <div className="composer-box">
            <textarea
              ref={textareaRef}
              rows={1}
              enterKeyHint="send"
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
            {streaming ? (
              <button type="button" className="btn-stop" onClick={stopStreaming}>
                <Square size={14} />
                Stop
              </button>
            ) : (
              <button
                type="button"
                className="btn-primary"
                disabled={!input.trim()}
                onClick={() => sendMessage()}
              >
                <Send size={16} />
                Send
              </button>
            )}
          </div>
        </div>
      </section>

      <aside className="evidence-drawer">
        <h3 className="drawer-heading">Evidence & Citations</h3>
        <AnimatePresence mode="popLayout" initial={false}>
          {!activeEvidence ? (
            <motion.p
              key="empty"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.16, ease: [0.23, 1, 0.32, 1] }}
              className="evidence-snippet"
            >
              Retrieved corpus passages, tool outputs, and sentence-level verification badges appear
              here as Quasar answers.
            </motion.p>
          ) : (
            <motion.div
              key={`ev-${activeChatId || "live"}-${activeEvidenceIdx}`}
              initial={{ opacity: 0, y: 4 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -4 }}
              transition={{ duration: 0.18, ease: [0.23, 1, 0.32, 1] }}
            >
              {activeEvidence.toolCalls?.map((tc, i) => (
                <div key={`tool-${i}`} className="evidence-card">
                  <h4>Tool: {tc.tool}</h4>
                  <div className="evidence-meta">{JSON.stringify(tc.args)}</div>
                  <pre>{JSON.stringify(tc.result, null, 2)}</pre>
                </div>
              ))}

              {activeEvidence.sources?.map((s, i) => (
                <div
                  key={`src-${i}`}
                  ref={(el) => {
                    sourceCardRefs.current[i] = el;
                  }}
                  className={clsx("evidence-card", highlightedSrc === i && "highlighted")}
                >
                  <h4>
                    [{i + 1}] {s.title || s.chunk_id}
                  </h4>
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
                      <strong
                        style={{
                          color: c.badge === "verified" ? "var(--status-ok)" : "var(--status-warn)",
                        }}
                      >
                        {c.badge === "verified" ? "Verified:" : "Caution:"}
                      </strong>{" "}
                      {c.text}
                    </p>
                  ))}
                </div>
              )}
            </motion.div>
          )}
        </AnimatePresence>
      </aside>
    </div>
  );
}
