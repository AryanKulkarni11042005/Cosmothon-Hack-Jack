import { useEffect, useMemo, useRef, useState } from "react";
import {
  Check,
  MessageSquare,
  PanelLeftClose,
  Pencil,
  Pin,
  PinOff,
  Plus,
  Search,
  Trash2,
  X,
} from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import clsx from "clsx";

function groupChats(chats) {
  const now = new Date();
  const todayStart = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  const oneDay = 24 * 60 * 60 * 1000;

  const buckets = {
    Pinned: [],
    Today: [],
    Yesterday: [],
    "Previous 7 Days": [],
    "Previous 30 Days": [],
    Older: [],
  };

  for (const chat of chats) {
    if (chat.pinned) {
      buckets.Pinned.push(chat);
      continue;
    }
    const ts = new Date(chat.updated_at || chat.created_at || Date.now()).getTime();
    if (ts >= todayStart) {
      buckets.Today.push(chat);
    } else if (ts >= todayStart - oneDay) {
      buckets.Yesterday.push(chat);
    } else if (ts >= todayStart - 7 * oneDay) {
      buckets["Previous 7 Days"].push(chat);
    } else if (ts >= todayStart - 30 * oneDay) {
      buckets["Previous 30 Days"].push(chat);
    } else {
      buckets.Older.push(chat);
    }
  }

  return Object.entries(buckets).filter(([, items]) => items.length > 0);
}

export default function ChatSidebar({
  chats,
  activeChatId,
  loading,
  streaming,
  mobileOpen,
  searchQuery,
  onSearchChange,
  onNewChat,
  onSelectChat,
  onRenameChat,
  onTogglePin,
  onDeleteChat,
  onCollapse,
  onCloseMobile,
}) {
  const [editingId, setEditingId] = useState(null);
  const [draftTitle, setDraftTitle] = useState("");
  const [confirmDeleteId, setConfirmDeleteId] = useState(null);
  const editInputRef = useRef(null);

  useEffect(() => {
    if (editingId) {
      editInputRef.current?.focus();
      editInputRef.current?.select();
    }
  }, [editingId]);

  const groups = useMemo(() => groupChats(chats), [chats]);

  function startEdit(chat, e) {
    e.stopPropagation();
    setConfirmDeleteId(null);
    setEditingId(chat.id);
    setDraftTitle(chat.title);
  }

  function commitEdit(chat) {
    const trimmed = draftTitle.trim();
    setEditingId(null);
    if (trimmed && trimmed !== chat.title) {
      onRenameChat(chat.id, trimmed);
    }
  }

  return (
    <>
      <div
        className={clsx("sidebar-backdrop", mobileOpen && "open")}
        onClick={onCloseMobile}
        aria-hidden={!mobileOpen}
      />
      <aside className={clsx("chat-sidebar", mobileOpen && "mobile-open")} aria-label="Chat history">
        <div className="sidebar-top">
          <button
            type="button"
            className="btn-new-chat"
            disabled={streaming}
            onClick={() => {
              onNewChat();
              onCloseMobile();
            }}
          >
            <Plus size={15} />
            New chat
          </button>
          <button
            type="button"
            className="icon-btn"
            title="Collapse sidebar"
            aria-label="Collapse sidebar"
            onClick={() => {
              onCollapse();
              onCloseMobile();
            }}
          >
            <PanelLeftClose size={16} />
          </button>
        </div>

        <div className="sidebar-search">
          <Search size={14} className="sidebar-search-icon" />
          <input
            type="text"
            placeholder="Search chats..."
            value={searchQuery}
            onChange={(e) => onSearchChange(e.target.value)}
          />
          {searchQuery && (
            <button
              type="button"
              className="icon-btn tiny"
              aria-label="Clear search"
              onClick={() => onSearchChange("")}
            >
              <X size={13} />
            </button>
          )}
        </div>

        <div className="sidebar-list">
          {loading && chats.length === 0 ? (
            <div className="sidebar-empty">Loading history...</div>
          ) : groups.length === 0 ? (
            <div className="sidebar-empty">
              {searchQuery ? "No matching chats." : "No saved chats yet. Ask a question to start."}
            </div>
          ) : (
            groups.map(([label, items]) => (
              <div key={label} className="chat-group">
                <div className="chat-group-label">{label}</div>
                <AnimatePresence mode="popLayout" initial={false}>
                  {items.map((chat) => {
                    const isActive = chat.id === activeChatId;
                    const isEditing = editingId === chat.id;
                    const isConfirming = confirmDeleteId === chat.id;

                    return (
                      <motion.div
                        key={chat.id}
                        layout="position"
                        exit={{ opacity: 0, scale: 0.96 }}
                        transition={{ duration: 0.18, ease: [0.23, 1, 0.32, 1] }}
                        className={clsx("chat-item", isActive && "active")}
                        onClick={() => {
                          if (!isEditing && !streaming) {
                            setConfirmDeleteId(null);
                            onSelectChat(chat.id);
                            onCloseMobile();
                          }
                        }}
                      >
                        <MessageSquare size={14} className="chat-item-icon" />

                        {isEditing ? (
                          <input
                            ref={editInputRef}
                            className="chat-rename-input"
                            value={draftTitle}
                            onChange={(e) => setDraftTitle(e.target.value)}
                            onClick={(e) => e.stopPropagation()}
                            onKeyDown={(e) => {
                              if (e.key === "Enter") commitEdit(chat);
                              if (e.key === "Escape") setEditingId(null);
                            }}
                            onBlur={() => commitEdit(chat)}
                          />
                        ) : (
                          <>
                            <span className="chat-item-title" title={chat.title}>
                              {chat.title}
                            </span>
                            {chat.pinned && <Pin size={12} className="chat-pin-mark" aria-label="Pinned" />}
                          </>
                        )}

                        {!isEditing && (
                          <div className="chat-item-actions" onClick={(e) => e.stopPropagation()}>
                            {isConfirming ? (
                              <>
                                <button
                                  type="button"
                                  className="icon-btn tiny danger"
                                  title="Confirm delete"
                                  aria-label="Confirm delete"
                                  onClick={() => {
                                    setConfirmDeleteId(null);
                                    onDeleteChat(chat.id);
                                  }}
                                >
                                  <Check size={13} />
                                </button>
                                <button
                                  type="button"
                                  className="icon-btn tiny"
                                  title="Cancel delete"
                                  aria-label="Cancel delete"
                                  onClick={() => setConfirmDeleteId(null)}
                                >
                                  <X size={13} />
                                </button>
                              </>
                            ) : (
                              <>
                                <button
                                  type="button"
                                  className="icon-btn tiny"
                                  title={chat.pinned ? "Unpin chat" : "Pin chat"}
                                  aria-label={chat.pinned ? "Unpin chat" : "Pin chat"}
                                  onClick={() => onTogglePin(chat.id, !chat.pinned)}
                                >
                                  {chat.pinned ? <PinOff size={13} /> : <Pin size={13} />}
                                </button>
                                <button
                                  type="button"
                                  className="icon-btn tiny"
                                  title="Rename chat"
                                  aria-label="Rename chat"
                                  onClick={(e) => startEdit(chat, e)}
                                >
                                  <Pencil size={13} />
                                </button>
                                <button
                                  type="button"
                                  className="icon-btn tiny danger"
                                  title="Delete chat"
                                  aria-label="Delete chat"
                                  onClick={() => setConfirmDeleteId(chat.id)}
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
      </aside>
    </>
  );
}
