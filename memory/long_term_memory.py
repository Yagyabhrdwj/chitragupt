import logging
from typing import Dict, Any, List, Optional
from memory.database import DatabaseManager

logger = logging.getLogger("chitragupt.long_term_memory")


class LongTermMemory:
    """
    Maintains persistent user preferences, project facts, repeated instructions,
    and guidelines across agent sessions.
    """

    def __init__(self, db_manager: Optional[DatabaseManager] = None):
        self.db = db_manager or DatabaseManager()

    def store_fact(self, category: str, key: str, value: str) -> None:
        """Stores or updates a persistent piece of knowledge."""
        with self.db.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO long_term_memories (category, key, value, updated_at)
                VALUES (?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    category = excluded.category,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (category, key, value)
            )
        logger.info(f"Stored long-term memory: [{category}] {key} = {value[:60]}")

    def get_fact(self, key: str) -> Optional[str]:
        with self.db.get_connection() as conn:
            cursor = conn.execute(
                "SELECT value FROM long_term_memories WHERE key = ?", (key,)
            )
            row = cursor.fetchone()
            return row["value"] if row else None

    def list_facts(self, category: Optional[str] = None) -> List[Dict[str, Any]]:
        with self.db.get_connection() as conn:
            if category:
                cursor = conn.execute(
                    "SELECT category, key, value, updated_at FROM long_term_memories WHERE category = ?",
                    (category,)
                )
            else:
                cursor = conn.execute(
                    "SELECT category, key, value, updated_at FROM long_term_memories ORDER BY category, key"
                )
            return [dict(row) for row in cursor.fetchall()]

    def delete_fact(self, key: str) -> bool:
        with self.db.get_connection() as conn:
            cursor = conn.execute("DELETE FROM long_term_memories WHERE key = ?", (key,))
            return cursor.rowcount > 0

    def reset_all(self) -> None:
        with self.db.get_connection() as conn:
            conn.execute("DELETE FROM long_term_memories")

    def to_system_prompt_context(self) -> str:
        """Formats long-term memory facts for inclusion in the system prompt."""
        facts = self.list_facts()
        if not facts:
            return ""

        lines = ["\n### User & Project Long-Term Memory:"]
        for f in facts:
            lines.append(f"- [{f['category'].upper()}] {f['key']}: {f['value']}")
        return "\n".join(lines)
