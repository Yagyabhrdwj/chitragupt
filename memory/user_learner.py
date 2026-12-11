import re
import json
import logging
from typing import Dict, Any, List, Optional, Tuple
from memory.database import DatabaseManager
from memory.long_term_memory import LongTermMemory

logger = logging.getLogger("chitragupt.user_learner")

# Standard technical domain definitions
DOMAIN_DEFINITIONS = {
    "python_development": {
        "label": "Python & Backend Engineering",
        "keywords": ["python", "def ", "class ", "pytest", "fastapi", "script", "import ", "async ", "venv", "pip", "pandas", "numpy", "code", "bug", "syntax"],
        "tools": ["execute_python"]
    },
    "full_stack_web": {
        "label": "Full-Stack & Web Development",
        "keywords": ["javascript", "html", "css", "frontend", "backend", "react", "node", "rest", "api", "endpoint", "web app", "dom", "ui", "server"],
        "tools": ["http_request"]
    },
    "system_and_hardware": {
        "label": "System Administration & Hardware",
        "keywords": ["ram", "cpu", "gpu", "nvidia", "cuda", "vram", "powershell", "windows", "hardware", "temperature", "gb", "process", "load"],
        "tools": ["get_system_info", "execute_powershell"]
    },
    "mathematics_and_logic": {
        "label": "Mathematical & Algorithmic Logic",
        "keywords": ["calculate", "math", "arithmetic", "multiply", "sum", "formula", "statistics", "prime", "algorithm", "equation", "number"],
        "tools": ["calculate_math"]
    },
    "filesystem_and_docs": {
        "label": "Document Analysis & Workspace I/O",
        "keywords": ["read_file", "write_file", "pdf", "assignment", "directory", "scan", "search_files", "workspace", "document", "file", "folder"],
        "tools": ["read_file", "write_file", "list_directory", "search_files"]
    },
    "autonomous_agentics": {
        "label": "Autonomous Agent Workflows",
        "keywords": ["pipeline", "hermes", "tool_call", "multi-task", "autonomous", "agent", "batch", "plan"],
        "tools": []
    }
}


# Pre-compiled preference patterns for high-throughput regex matching
PREFERENCE_PATTERNS = [
    (re.compile(r"always\s+([a-zA-Z0-9_\s\-\,\.]+)", re.IGNORECASE), "rule_always"),
    (re.compile(r"remember\s+to\s+([a-zA-Z0-9_\s\-\,\.]+)", re.IGNORECASE), "rule_remember"),
    (re.compile(r"never\s+([a-zA-Z0-9_\s\-\,\.]+)", re.IGNORECASE), "rule_never"),
    (re.compile(r"i\s+prefer\s+([a-zA-Z0-9_\s\-\,\.]+)", re.IGNORECASE), "rule_prefer"),
    (re.compile(r"my\s+name\s+is\s+([a-zA-Z0-9_\s]+)", re.IGNORECASE), "user_name"),
    (re.compile(r"i\s+am\s+(?:a|an)\s+([a-zA-Z0-9_\s]+)", re.IGNORECASE), "user_role")
]


class UserLearner:
    """
    Continuously learns about the user and how Chitragupt is being used across interactions.
    Progressively tracks domain specialization, user preferences, coding styles,
    and workflow habits, adapting future model generations to the user's specific context.
    Features an in-memory cache to eliminate disk I/O on hot path prompt generation.
    """

    def __init__(
        self,
        db_manager: Optional[DatabaseManager] = None,
        long_term_memory: Optional[LongTermMemory] = None
    ):
        self.db = db_manager or DatabaseManager()
        self.ltm = long_term_memory or LongTermMemory(self.db)
        self._profile_cache: Optional[List[Dict[str, Any]]] = None
        self._domain_cache: Optional[List[Dict[str, Any]]] = None
        self._adaptive_context_cache: Optional[str] = None
        self._ensure_baseline_profile()

    def _invalidate_cache(self) -> None:
        """Invalidates in-memory caches upon updates."""
        self._profile_cache = None
        self._domain_cache = None
        self._adaptive_context_cache = None

    def _ensure_baseline_profile(self) -> None:
        """Seeds default user baseline if not already present."""
        existing = self.get_profile()
        if not existing:
            self.set_preference("system_environment", "Windows 11 with NVIDIA GeForce GTX 1650 CUDA acceleration", "system")
            self.set_preference("default_language", "Python 3.12 with type hints and clean formatting", "coding")
            self.set_preference("workflow_preference", "Prefers high-efficiency batch pipeline execution with intermediate tool verification", "workflow")

    def detect_domains(self, goal: str, tools_used: List[str] = None) -> List[str]:
        """Classifies an interaction into relevant domain categories."""
        tools_used = tools_used or []
        detected = set()
        goal_lower = goal.lower()

        for domain, defs in DOMAIN_DEFINITIONS.items():
            # Check tools used
            for tool in defs["tools"]:
                if tool in tools_used:
                    detected.add(domain)
                    break

            # Check keyword matches
            for kw in defs["keywords"]:
                if kw in goal_lower:
                    detected.add(domain)
                    break

        return list(detected) if detected else ["general_inquiry"]

    def record_domain_interaction(self, domain: str, success: bool = True) -> None:
        """Records usage and updates mastery score for a domain."""
        label = DOMAIN_DEFINITIONS.get(domain, {}).get("label", domain.replace("_", " ").title())
        success_val = 1 if success else 0

        with self.db.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO domain_mastery (domain, domain_label, interaction_count, success_count, mastery_level, last_used)
                VALUES (?, ?, 1, ?, 1, CURRENT_TIMESTAMP)
                ON CONFLICT(domain) DO UPDATE SET
                    interaction_count = interaction_count + 1,
                    success_count = success_count + ?,
                    mastery_level = MIN(5, 1 + (interaction_count / 5)),
                    last_used = CURRENT_TIMESTAMP
                """,
                (domain, label, success_val, success_val)
            )
        self._invalidate_cache()
        logger.debug(f"Recorded domain interaction: {domain} (success={success})")

    def extract_implicit_preferences(self, goal: str, final_output: str) -> None:
        """Extracts implicit preferences and patterns from user goals."""
        lower_goal = goal.lower()

        # Format preferences
        if "concise" in lower_goal or "brief" in lower_goal or "short answer" in lower_goal:
            self.set_preference("response_format", "User prefers concise, direct answers with minimal fluff", "format")
        elif "detailed" in lower_goal or "in depth" in lower_goal or "step by step" in lower_goal:
            self.set_preference("response_format", "User values detailed step-by-step breakdowns and explanations", "format")

        # Explicit instructions using pre-compiled regex patterns
        for pattern, key_prefix in PREFERENCE_PATTERNS:
            match = pattern.search(lower_goal)
            if match:
                val = match.group(1).strip()
                if 3 < len(val) < 120:
                    clean_key = f"{key_prefix}_{re.sub(r'[^a-zA-Z0-9]', '_', val[:24])}"
                    self.set_preference(clean_key, f"User noted: {val.capitalize()}", "explicit_rule")

    def set_preference(self, key: str, value: str, category: str = "preference", confidence: float = 1.0) -> None:
        """Stores or updates a learned user preference in SQLite."""
        with self.db.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO user_profile (key, category, value, confidence, updated_at)
                VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    category = excluded.category,
                    confidence = excluded.confidence,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (key, category, value, confidence)
            )
        # Mirror to long term memories for unified lookup
        self.ltm.store_fact(category, key, value)
        self._invalidate_cache()
        logger.info(f"Learned user trait: [{category}] {key} = {value[:60]}")

    def get_profile(self) -> List[Dict[str, Any]]:
        """Returns all learned user profile traits (cached)."""
        if self._profile_cache is not None:
            return self._profile_cache

        with self.db.get_connection() as conn:
            cursor = conn.execute(
                "SELECT key, category, value, confidence, updated_at FROM user_profile ORDER BY updated_at DESC"
            )
            self._profile_cache = [dict(row) for row in cursor.fetchall()]
            return self._profile_cache

    def get_domain_mastery(self) -> List[Dict[str, Any]]:
        """Returns domain proficiency metrics ordered by experience (cached)."""
        if self._domain_cache is not None:
            return self._domain_cache

        with self.db.get_connection() as conn:
            cursor = conn.execute(
                """
                SELECT domain, domain_label, interaction_count, success_count, mastery_level, last_used
                FROM domain_mastery
                ORDER BY interaction_count DESC
                """
            )
            rows = cursor.fetchall()
            stats = []
            for r in rows:
                item = dict(r)
                ic = item["interaction_count"]
                sc = item["success_count"]
                item["success_rate_pct"] = round((sc / ic) * 100 if ic > 0 else 100, 1)
                item["proficiency_pct"] = min(100, int((ic / 15.0) * 100))
                stats.append(item)
            self._domain_cache = stats
            return self._domain_cache

    def delete_preference(self, key: str) -> bool:
        """Removes a learned preference."""
        with self.db.get_connection() as conn:
            cursor = conn.execute("DELETE FROM user_profile WHERE key = ?", (key,))
            self.ltm.delete_fact(key)
            self._invalidate_cache()
            return cursor.rowcount > 0

    def reset(self) -> None:
        """Resets all learned user data and domain metrics."""
        with self.db.get_connection() as conn:
            conn.execute("DELETE FROM user_profile")
            conn.execute("DELETE FROM domain_mastery")
        self.ltm.reset_all()
        self._invalidate_cache()
        self._ensure_baseline_profile()
        logger.info("Reset user learning data.")

    async def learn_from_interaction(
        self,
        goal: str,
        result: Any
    ) -> None:
        """
        Asynchronously called after each task execution to update domain experience
        and extract new user preferences without delaying the user response.
        """
        try:
            # Extract tools used
            tools_used = []
            final_output = ""
            success = True

            if hasattr(result, "steps_executed"):
                tools_used = [s.tool for s in result.steps_executed]
                final_output = getattr(result, "compiled_response", "")
            elif hasattr(result, "working_plan"):
                final_output = getattr(result, "final_response", "")
                success = getattr(result, "status", None) != "failed"

            # 1. Update Domain Experience
            domains = self.detect_domains(goal, tools_used)
            for d in domains:
                self.record_domain_interaction(d, success=success)

            # 2. Extract Implicit / Stated Preferences
            self.extract_implicit_preferences(goal, final_output)

        except Exception as e:
            logger.warning(f"Error during user learning reflection: {e}")

    def generate_adaptive_context(self) -> str:
        """
        Synthesizes learned user facts and top domain proficiencies into a concise,
        high-impact system prompt context block (cached in memory).
        """
        if self._adaptive_context_cache is not None:
            return self._adaptive_context_cache

        domains = self.get_domain_mastery()
        profile = self.get_profile()

        if not domains and not profile:
            self._adaptive_context_cache = ""
            return ""

        lines = ["\n### Learned User Context & Adaptive Guidelines:"]

        # Top mastered domains
        if domains:
            top_domains = [d for d in domains if d["interaction_count"] >= 1][:3]
            if top_domains:
                domain_summaries = []
                for td in top_domains:
                    level_title = ["Novice", "Practitioner", "Proficient", "Advanced", "Master"][min(td["mastery_level"] - 1, 4)]
                    domain_summaries.append(f"{td['domain_label']} ({level_title}, {td['interaction_count']} tasks)")
                lines.append(f"- User Focus Areas: {', '.join(domain_summaries)}")

        # Active user preferences
        if profile:
            lines.append("- Stored Preferences & Habits:")
            for p in profile[:6]:
                lines.append(f"  * {p['key']}: {p['value']}")

        lines.append("- Instruction: Seamlessly adapt your answers, code style, and explanations to align with these learned user traits.")
        self._adaptive_context_cache = "\n".join(lines)
        return self._adaptive_context_cache

