import json
import uuid
import logging
from typing import List, Dict, Any, Optional
from memory.database import DatabaseManager

logger = logging.getLogger("chitragupt.conversation_memory")


class ConversationMemory:
    """Manages persistent chat sessions and multi-turn message history in SQLite."""

    def __init__(self, db_manager: Optional[DatabaseManager] = None):
        self.db = db_manager or DatabaseManager()

    def create_session(self, title: str = "New Conversation") -> str:
        session_id = str(uuid.uuid4())[:8]
        with self.db.get_connection() as conn:
            conn.execute(
                "INSERT INTO sessions (id, title) VALUES (?, ?)",
                (session_id, title)
            )
        return session_id

    def list_sessions(self) -> List[Dict[str, Any]]:
        with self.db.get_connection() as conn:
            cursor = conn.execute("SELECT id, title, created_at, updated_at FROM sessions ORDER BY updated_at DESC")
            return [dict(row) for row in cursor.fetchall()]

    def get_latest_session_id(self) -> Optional[str]:
        """Returns the most recently updated session ID if one exists."""
        with self.db.get_connection() as conn:
            cursor = conn.execute("SELECT id FROM sessions ORDER BY updated_at DESC LIMIT 1")
            row = cursor.fetchone()
            return row["id"] if row else None

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        reasoning_content: Optional[str] = None,
        tool_calls: Optional[List[Dict[str, Any]]] = None
    ) -> None:
        tc_json = json.dumps(tool_calls) if tool_calls else None
        with self.db.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO messages (session_id, role, content, reasoning_content, tool_calls)
                VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, role, content, reasoning_content, tc_json)
            )
            conn.execute(
                "UPDATE sessions SET updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                (session_id,)
            )

    def get_messages(self, session_id: str, limit: int = 30) -> List[Dict[str, Any]]:
        """Retrieves ordered messages for the active session formatted for OpenAI API."""
        with self.db.get_connection() as conn:
            cursor = conn.execute(
                """
                SELECT role, content, reasoning_content, tool_calls
                FROM messages
                WHERE session_id = ?
                ORDER BY id ASC
                LIMIT ?
                """,
                (session_id, limit)
            )
            rows = cursor.fetchall()

        formatted = []
        for r in rows:
            msg: Dict[str, Any] = {"role": r["role"], "content": r["content"] or ""}
            if r["reasoning_content"]:
                msg["reasoning_content"] = r["reasoning_content"]
            if r["tool_calls"]:
                try:
                    msg["tool_calls"] = json.loads(r["tool_calls"])
                except Exception:
                    pass
            formatted.append(msg)
        return formatted

    def clear_session(self, session_id: str) -> None:
        with self.db.get_connection() as conn:
            conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))

