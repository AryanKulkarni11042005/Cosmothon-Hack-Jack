"""SQLite persistence for Quasar chat sessions (history, search, pin, rename, delete)."""
from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def derive_title(messages: list[dict[str, Any]], fallback: str = "New Chat") -> str:
    """Derive a concise sidebar title from the first user message."""
    for m in messages:
        if m.get("role") == "user":
            raw = " ".join(str(m.get("content") or "").split())
            if raw:
                if len(raw) <= 48:
                    return raw
                cut = raw[:48].rsplit(" ", 1)[0].strip()
                return (cut or raw[:45]) + "..."
    return fallback


def _preview_text(messages: list[dict[str, Any]]) -> str:
    for m in reversed(messages):
        txt = " ".join(str(m.get("content") or "").split())
        if txt:
            return txt[:90]
    return ""


def _build_search_text(title: str, messages: list[dict[str, Any]]) -> str:
    """Plain searchable text (title + message contents only, excluding JSON metadata keys)."""
    parts = [title or ""]
    for m in messages:
        content = m.get("content")
        if isinstance(content, str) and content.strip():
            parts.append(content)
    return " ".join(parts).lower()


class ChatStore:
    """Thread-safe SQLite store for persisted chat conversations."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chats (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL DEFAULT 'default',
                    title TEXT NOT NULL,
                    pinned INTEGER NOT NULL DEFAULT 0,
                    messages_json TEXT NOT NULL DEFAULT '[]',
                    search_text TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            cols = {row["name"] for row in conn.execute("PRAGMA table_info(chats)").fetchall()}
            if "session_id" not in cols:
                conn.execute("ALTER TABLE chats ADD COLUMN session_id TEXT NOT NULL DEFAULT 'default'")
            if "search_text" not in cols:
                conn.execute("ALTER TABLE chats ADD COLUMN search_text TEXT NOT NULL DEFAULT ''")
                rows = conn.execute("SELECT id, title, messages_json FROM chats").fetchall()
                for row in rows:
                    msgs = json.loads(row["messages_json"] or "[]")
                    conn.execute(
                        "UPDATE chats SET search_text = ? WHERE id = ?",
                        (_build_search_text(row["title"], msgs), row["id"]),
                    )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chats_order ON chats (session_id, pinned DESC, updated_at DESC)"
            )
            conn.commit()

    def _row_to_summary(self, row: sqlite3.Row) -> dict[str, Any]:
        msgs = json.loads(row["messages_json"] or "[]")
        return {
            "id": row["id"],
            "title": row["title"],
            "pinned": bool(row["pinned"]),
            "message_count": len(msgs),
            "preview": _preview_text(msgs),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def _row_to_detail(self, row: sqlite3.Row) -> dict[str, Any]:
        msgs = json.loads(row["messages_json"] or "[]")
        return {
            "id": row["id"],
            "title": row["title"],
            "pinned": bool(row["pinned"]),
            "messages": msgs,
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def list_chats(
        self, query: str | None = None, limit: int = 100, session_id: str = "default"
    ) -> list[dict[str, Any]]:
        q = (query or "").strip().lower()
        with self._lock, self._connect() as conn:
            if q:
                escaped = q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
                rows = conn.execute(
                    "SELECT id, title, pinned, messages_json, created_at, updated_at "
                    "FROM chats WHERE session_id = ? AND search_text LIKE ? ESCAPE '\\' "
                    "ORDER BY pinned DESC, updated_at DESC LIMIT ?",
                    (session_id, f"%{escaped}%", limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, title, pinned, messages_json, created_at, updated_at "
                    "FROM chats WHERE session_id = ? ORDER BY pinned DESC, updated_at DESC LIMIT ?",
                    (session_id, limit),
                ).fetchall()
        return [self._row_to_summary(row) for row in rows]

    def get_chat(self, chat_id: str, session_id: str = "default") -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT id, title, pinned, messages_json, created_at, updated_at "
                "FROM chats WHERE id = ? AND session_id = ?",
                (chat_id, session_id),
            ).fetchone()
        return self._row_to_detail(row) if row is not None else None

    def save_chat(
        self,
        *,
        chat_id: str | None = None,
        session_id: str = "default",
        title: str | None = None,
        messages: list[dict[str, Any]] | None = None,
        pinned: bool | None = None,
    ) -> dict[str, Any]:
        cid = (chat_id or "").strip() or uuid.uuid4().hex
        now = _now_iso()
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT id, title, pinned, messages_json, created_at, updated_at "
                "FROM chats WHERE id = ? AND session_id = ?",
                (cid, session_id),
            ).fetchone()

            if existing is None:
                # Avoid cross-session PK collision if a random ID is missing in this session
                collision = conn.execute("SELECT 1 FROM chats WHERE id = ?", (cid,)).fetchone()
                if collision is not None:
                    cid = uuid.uuid4().hex
                msgs = messages or []
                clean_title = (title or "").strip() or derive_title(msgs)
                pin_val = 1 if pinned else 0
                search_text = _build_search_text(clean_title, msgs)
                conn.execute(
                    """
                    INSERT INTO chats (id, session_id, title, pinned, messages_json, search_text, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (cid, session_id, clean_title, pin_val, json.dumps(msgs, ensure_ascii=False), search_text, now, now),
                )
            else:
                msgs = messages if messages is not None else json.loads(existing["messages_json"] or "[]")
                cur_title = existing["title"]
                if title is not None and title.strip():
                    clean_title = title.strip()
                elif cur_title == "New Chat" and msgs:
                    clean_title = derive_title(msgs)
                else:
                    clean_title = cur_title
                pin_val = (1 if pinned else 0) if pinned is not None else existing["pinned"]
                search_text = _build_search_text(clean_title, msgs)
                conn.execute(
                    """
                    UPDATE chats
                    SET title = ?, pinned = ?, messages_json = ?, search_text = ?, updated_at = ?
                    WHERE id = ? AND session_id = ?
                    """,
                    (clean_title, pin_val, json.dumps(msgs, ensure_ascii=False), search_text, now, cid, session_id),
                )
            conn.commit()
            saved = conn.execute(
                "SELECT id, title, pinned, messages_json, created_at, updated_at FROM chats WHERE id = ?",
                (cid,),
            ).fetchone()
        return self._row_to_detail(saved)

    def update_chat(
        self,
        chat_id: str,
        *,
        session_id: str = "default",
        title: str | None = None,
        pinned: bool | None = None,
        messages: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT id, title, pinned, messages_json, created_at, updated_at "
                "FROM chats WHERE id = ? AND session_id = ?",
                (chat_id, session_id),
            ).fetchone()
            if existing is None:
                return None
            new_title = title.strip() if title is not None and title.strip() else existing["title"]
            new_pinned = (1 if pinned else 0) if pinned is not None else existing["pinned"]
            new_msgs = (
                json.dumps(messages, ensure_ascii=False)
                if messages is not None
                else existing["messages_json"]
            )
            msgs_for_search = messages if messages is not None else json.loads(existing["messages_json"] or "[]")
            new_search = _build_search_text(new_title, msgs_for_search)
            now = _now_iso()
            conn.execute(
                "UPDATE chats SET title = ?, pinned = ?, messages_json = ?, search_text = ?, updated_at = ? "
                "WHERE id = ? AND session_id = ?",
                (new_title, new_pinned, new_msgs, new_search, now, chat_id, session_id),
            )
            conn.commit()
            saved = conn.execute(
                "SELECT id, title, pinned, messages_json, created_at, updated_at FROM chats WHERE id = ?",
                (chat_id,),
            ).fetchone()
        return self._row_to_detail(saved)

    def delete_chat(self, chat_id: str, session_id: str = "default") -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM chats WHERE id = ? AND session_id = ?", (chat_id, session_id)
            )
            conn.commit()
            return cur.rowcount > 0
