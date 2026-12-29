"""Thread-safe SQLite conversation state store."""

from __future__ import annotations

import sqlite3
import threading
import time


class ConversationStore:
    """Stores multi-turn chat history per `session_id` (e.g. phone number)."""

    def __init__(self, db_path: str = "wa_state.db", max_turns: int = 8) -> None:
        self.db_path = db_path
        self.max_turns = max_turns
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS mensajes ("
            "id INTEGER PRIMARY KEY, session_id TEXT, role TEXT, content TEXT, ts REAL)"
        )
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_session_id ON mensajes(session_id, id)")
        self.conn.commit()

    def save(self, session_id: str, role: str, content: str) -> None:
        with self._lock:
            self.conn.execute(
                "INSERT INTO mensajes(session_id, role, content, ts) VALUES (?, ?, ?, ?)",
                (session_id, role, content, time.time()),
            )
            self.conn.commit()

    def history(self, session_id: str, limit: int | None = None) -> list[dict]:
        max_rows = self.max_turns if limit is None else limit
        with self._lock:
            rows = self.conn.execute(
                "SELECT role, content FROM mensajes WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                (session_id, max_rows),
            ).fetchall()
        return [{"role": role, "content": content} for role, content in reversed(rows)]

    def clear(self, session_id: str) -> None:
        with self._lock:
            self.conn.execute("DELETE FROM mensajes WHERE session_id = ?", (session_id,))
            self.conn.commit()

    def close(self) -> None:
        with self._lock:
            self.conn.close()
