import { useEffect, useMemo, useRef, useState } from "react";
import { Check, Compass, MessageSquare, PanelLeftClose, Pencil, Pin, PinOff, Plus, Search, Trash2, X } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import clsx from "clsx";
import { BRAND } from "../brand";
import { ScrambleText } from "./TextMotion";

function groupChats(chats) {
  const now = new Date();
  const todayStart = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  const day = 24 * 60 * 60 * 1000;
  const buckets = { Pinned: [], Today: [], Yesterday: [], "Previous 7 days": [], "Previous 30 days": [], Older: [] };
  for (const chat of chats) {
    if (chat.pinned) {
      buckets.Pinned.push(chat);
      continue;
    }
    const ts = new Date(chat.updated_at || chat.created_at || Date.now()).getTime();
    if (ts >= todayStart) buckets.Today.push(chat);
    else if (ts >= todayStart - day) buckets.Yesterday.push(chat);
    else if (ts >= todayStart - 7 * day) buckets["Previous 7 days"].push(chat);
    else if (ts >= todayStart - 30 * day) buckets["Previous 30 days"].push(chat);
    else buckets.Older.push(chat);
  }
  return Object.entries(buckets).filter(([, items]) => items.length > 0);
}

const VIEWS = [
  { id: "chat", label: "Chat", Icon: MessageSquare },
  { id: "point", label: "Point & Ask", Icon: Compass },
];

export default function ChatSidebar({ chat, view, onNavigate, health, activeModel, mobileOpen, onCloseMobile, onCollapse }) {
  const [editingId, setEditingId] = useState(null);
  const [draftTitle, setDraftTitle] = useState("");
  const [confirmDeleteId, setConfirmDeleteId] = useState(null);
  const editInputRef = useRef(null);
  const groups = useMemo(() => groupChats(chat.chats), [chat.chats]);

  useEffect(() => {
    if (editingId) {
      editInputRef.current?.focus();
      editInputRef.current?.select();
    }
  }, [editingId]);

  function commitEdit(c) {
    const trimmed = draftTitle.trim();
    setEditingId(null);
    if (trimmed && trimmed !== c.title) chat.renameChat(c.id, trimmed);
  }

  // Status of the model currently picked in the chat header (falls back to the backend default's status).
  const llmLive = activeModel ? activeModel.reachable : Boolean(health?.llm_reachable);
  const modelLabel = activeModel?.label || BRAND.model;

  return (
    <>
      <div className={clsx("sidebar-backdrop", mobileOpen && "open")} onClick={onCloseMobile} aria-hidden={!mobileOpen} />
      <aside className={clsx("sidebar", mobileOpen && "mobile-open")} aria-label="Navigation and chat history">
        <div className="sidebar-head">
          <div className="brand">
            <img src={BRAND.logo} alt="" className="brand-logo" />
            <span className="brand-name">
              <ScrambleText text={BRAND.name} trigger="hover" duration={0.28} />
            </span>
          </div>
          <button
            type="button"
            className="icon-btn"
            title="Close sidebar"
            aria-label="Close sidebar"
            onClick={() => {
              onCollapse();
              onCloseMobile();
            }}
          >
            <PanelLeftClose size={17} />
          </button>
        </div>

        <button
          type="button"
          className="new-chat-btn"
          disabled={chat.streaming}
          onClick={() => {
            chat.newChat();
            onNavigate("chat");
            onCloseMobile();
          }}
        >
          <Plus size={16} />
          New chat
        </button>

        <nav className="view-nav" aria-label="Views">
          {VIEWS.map(({ id, label, Icon }) => (
            <button
              key={id}
              type="button"
              className={clsx("view-nav-item", view === id && "active")}
              aria-current={view === id ? "page" : undefined}
              onClick={() => {
                onNavigate(id);
                onCloseMobile();
              }}
            >
              <Icon size={16} />
              {label}
            </button>
          ))}
        </nav>

        <div className="sidebar-search">
          <Search size={14} className="sidebar-search-icon" />
          <input
            type="text"
            placeholder="Search chats"
            aria-label="Search chats"
            value={chat.searchQuery}
            onChange={(e) => chat.setSearchQuery(e.target.value)}
          />
          {chat.searchQuery && (
            <button type="button" className="icon-btn tiny" aria-label="Clear search" onClick={() => chat.setSearchQuery("")}>
              <X size={13} />
            </button>
          )}
        </div>

        <div className="sidebar-list">
          {chat.loadingChats && chat.chats.length === 0 ? (
            <div className="sidebar-empty">Loading chats</div>
          ) : groups.length === 0 ? (
            <div className="sidebar-empty">{chat.searchQuery ? "No matching chats." : "Your chats will show up here."}</div>
          ) : (
            groups.map(([label, items]) => (
              <div key={label} className="chat-group">
                <div className="chat-group-label">{label}</div>
                <AnimatePresence initial={false}>
                  {items.map((c) => {
                    const isActive = c.id === chat.activeChatId && view === "chat";
                    const isEditing = editingId === c.id;
                    const isConfirming = confirmDeleteId === c.id;
                    return (
                      <motion.div
                        key={c.id}
                        layout="position"
                        exit={{ opacity: 0, height: 0 }}
                        transition={{ duration: 0.16, ease: [0.23, 1, 0.32, 1] }}
                        className={clsx("chat-item", isActive && "active")}
                        onClick={() => {
                          if (isEditing || chat.streaming) return;
                          setConfirmDeleteId(null);
                          chat.selectChat(c.id);
                          onNavigate("chat");
                          onCloseMobile();
                        }}
                      >
                        {isEditing ? (
                          <input
                            ref={editInputRef}
                            className="chat-rename-input"
                            value={draftTitle}
                            aria-label="Chat title"
                            onChange={(e) => setDraftTitle(e.target.value)}
                            onClick={(e) => e.stopPropagation()}
                            onKeyDown={(e) => {
                              if (e.key === "Enter") commitEdit(c);
                              if (e.key === "Escape") setEditingId(null);
                            }}
                            onBlur={() => commitEdit(c)}
                          />
                        ) : (
                          <span className="chat-item-title" title={c.title}>
                            {c.title}
                          </span>
                        )}

                        {!isEditing && (
                          <div className={clsx("chat-item-actions", isConfirming && "show")} onClick={(e) => e.stopPropagation()}>
                            {isConfirming ? (
                              <>
                                <button
                                  type="button"
                                  className="icon-btn tiny danger"
                                  title="Delete"
                                  aria-label="Confirm delete"
                                  onClick={() => {
                                    setConfirmDeleteId(null);
                                    chat.removeChat(c.id);
                                  }}
                                >
                                  <Check size={13} />
                                </button>
                                <button type="button" className="icon-btn tiny" title="Cancel" aria-label="Cancel delete" onClick={() => setConfirmDeleteId(null)}>
                                  <X size={13} />
                                </button>
                              </>
                            ) : (
                              <>
                                <button
                                  type="button"
                                  className="icon-btn tiny"
                                  title={c.pinned ? "Unpin" : "Pin"}
                                  aria-label={c.pinned ? "Unpin chat" : "Pin chat"}
                                  onClick={() => chat.togglePin(c.id, !c.pinned)}
                                >
                                  {c.pinned ? <PinOff size={13} /> : <Pin size={13} />}
                                </button>
                                <button
                                  type="button"
                                  className="icon-btn tiny"
                                  title="Rename"
                                  aria-label="Rename chat"
                                  onClick={() => {
                                    setConfirmDeleteId(null);
                                    setEditingId(c.id);
                                    setDraftTitle(c.title);
                                  }}
                                >
                                  <Pencil size={13} />
                                </button>
                                <button
                                  type="button"
                                  className="icon-btn tiny danger"
                                  title="Delete"
                                  aria-label="Delete chat"
                                  onClick={() => setConfirmDeleteId(c.id)}
                                >
                                  <Trash2 size={13} />
                                </button>
                              </>
                            )}
                          </div>
                        )}
                      </motion.div>
                    );
                  })}
                </AnimatePresence>
              </div>
            ))
          )}
        </div>

        <div className="sidebar-foot">
          <span className={clsx("status-dot", llmLive && "live")} aria-hidden="true" />
          <div className="sidebar-foot-text">
            <span className="sidebar-foot-model">{modelLabel}</span>
            <span className="sidebar-foot-sub">
              {health == null
                ? "Connecting"
                : llmLive
                  ? `Online · ${health.rag_chunks.toLocaleString()} passages`
                  : "Model offline · library and tools only"}
            </span>
          </div>
        </div>
      </aside>
    </>
  );
}
