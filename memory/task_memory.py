import json
import logging
from typing import List, Dict, Any, Optional
from memory.database import DatabaseManager

logger = logging.getLogger("chitragupt.task_memory")


class TaskMemory:
    """Manages persistent history of autonomous tasks, plans, and outcomes across agent restarts."""

    def __init__(self, db_manager: Optional[DatabaseManager] = None):
        self.db = db_manager or DatabaseManager()

    def record_task(
        self,
        task_goal: str,
        status: str,
        plan: Optional[List[Dict[str, Any]]] = None,
        final_output: str = ""
    ) -> int:
        """Records a completed or attempted task into SQLite."""
        plan_str = json.dumps(plan) if plan else None
        with self.db.get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO task_history (task_goal, plan_json, status, final_output, completed_at)
                VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
                """,
                (task_goal, plan_str, status, final_output[:3000])
            )
            task_id = cursor.lastrowid
        logger.info(f"Recorded task #{task_id} in persistent history: {task_goal[:60]} -> {status}")
        return task_id

    def list_recent_tasks(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Returns the most recent tasks executed across all sessions."""
        with self.db.get_connection() as conn:
            cursor = conn.execute(
                """
                SELECT id, task_goal, plan_json, status, final_output, created_at, completed_at
                FROM task_history
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,)
            )
            rows = cursor.fetchall()

        tasks = []
        for r in rows:
            t = dict(r)
            if t["plan_json"]:
                try:
                    t["plan"] = json.loads(t["plan_json"])
                except Exception:
                    t["plan"] = []
            else:
                t["plan"] = []
            tasks.append(t)
        return tasks

    def clear_history(self) -> None:
        with self.db.get_connection() as conn:
            conn.execute("DELETE FROM task_history")

