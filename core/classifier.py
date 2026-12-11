import re
import logging
from typing import List, Tuple, Optional
from core.state import TaskComplexity, AgentMode

logger = logging.getLogger("chitragupt.classifier")


class TaskComplexityClassifier:
    """
    Lightweight, deterministic task complexity classifier.
    Directs user instructions to the simplest and most efficient execution strategy,
    preventing 4B quantized models from being forced into unnecessary complex loops.
    """

    # Pure conversational / general knowledge patterns that need 0 tools
    CONVERSATIONAL_PATTERNS = [
        re.compile(r"^(?:hi|hello|hey|greetings|good\s+(?:morning|afternoon|evening))\b", re.IGNORECASE),
        re.compile(r"^(?:who\s+are\s+you|what\s+is\s+your\s+name|are\s+you\s+up|how\s+are\s+you)\b", re.IGNORECASE),
        re.compile(r"^(?:explain|describe|what\s+is|what\s+are|how\s+does|why\s+is|tell\s+me\s+about)\s+(?!.*?\b(?:file|files|dir|directory|system|ram|gpu|script|scripts|assignment|assignments|test|tests)\b).*$", re.IGNORECASE)
    ]

    # Single tool triggers
    MATH_PATTERNS = re.compile(r"^(?:what\s+is|calculate|evaluate)\s+([\d\.\s\+\-\*\/\^\(\)]+)$", re.IGNORECASE)
    SYSTEM_PATTERNS = re.compile(r"^(?:get\s+system\s+info|system\s+status|hardware\s+status|check\s+(?:ram|gpu|hardware|cpu)|get_system_info)\b", re.IGNORECASE)
    SINGLE_FILE_READ = re.compile(r"^(?:read|inspect|show|display|cat)\s+(?:file\s+)?([a-zA-Z0-9_\-\.\:\/\\]+\.[a-zA-Z0-9]+)$", re.IGNORECASE)
    SINGLE_DIR_LIST = re.compile(r"^(?:list|scan|show)\s+(?:files|directory|folder)(?:\s+in\s+([a-zA-Z0-9_\-\.\:\/\\]+))?$", re.IGNORECASE)

    # Complex multi-part triggers (overload risks for 4B models)
    COMPLEX_INDICATORS = [
        re.compile(r"(?:questions?\s+\d+\s+to\s+\d+|parts?\s+\d+\s+to\s+\d+)", re.IGNORECASE),
        re.compile(r"(?:solve|complete|implement|develop|build|refactor).*(?:and\s+(?:test|verify|write|run))", re.IGNORECASE),
        re.compile(r"(?:for\s+each|all\s+files|multiple\s+steps|multi-task|end\s+to\s+end)", re.IGNORECASE),
        re.compile(r"(?:and\s+then\s+|after\s+that\s+|finally\s+)", re.IGNORECASE)
    ]

    @classmethod
    def classify(
        cls,
        goal: str,
        mode: AgentMode = AgentMode.PIPELINE,
        available_tools: Optional[List[str]] = None
    ) -> Tuple[TaskComplexity, str, Optional[str]]:
        """
        Classifies task complexity into:
        - DIRECT_RESPONSE: Skip planning, go straight to direct answer
        - SINGLE_TOOL: Fast 1-action execution
        - MULTI_STEP: Standard batch pipeline
        - COMPLEX_AGENTIC: Multi-stage with decomposition & independent verification
        """
        stripped = goal.strip()
        tools = available_tools or []

        # 1. Mode overrides
        if mode == AgentMode.CONVERSATIONAL:
            return TaskComplexity.DIRECT_RESPONSE, "Mode is set to conversational", None

        # 2. Check for complex agentic multi-part tasks first (prevent over-assignment)
        for pattern in cls.COMPLEX_INDICATORS:
            if pattern.search(stripped):
                return (
                    TaskComplexity.COMPLEX_AGENTIC,
                    "Multi-part objective detected requiring workload decomposition and independent verification",
                    None
                )

        # 3. Check for single tool operations
        if "calculate_math" in tools or not tools:
            math_m = cls.MATH_PATTERNS.match(stripped)
            if math_m and any(op in math_m.group(1) for op in ["+", "-", "*", "/", "^"]):
                return TaskComplexity.SINGLE_TOOL, "Direct arithmetic calculation", "calculate_math"

        if "get_system_info" in tools or not tools:
            if cls.SYSTEM_PATTERNS.search(stripped):
                return TaskComplexity.SINGLE_TOOL, "Hardware telemetry retrieval", "get_system_info"

        if "read_file" in tools or not tools:
            file_m = cls.SINGLE_FILE_READ.match(stripped)
            if file_m and not any(kw in stripped.lower() for kw in ["and", "then", "modify", "write"]):
                return TaskComplexity.SINGLE_TOOL, f"Single file inspection ({file_m.group(1)})", "read_file"

        if "list_directory" in tools or not tools:
            dir_m = cls.SINGLE_DIR_LIST.match(stripped)
            if dir_m and not any(kw in stripped.lower() for kw in ["and", "then", "modify", "search"]):
                return TaskComplexity.SINGLE_TOOL, "Single directory listing", "list_directory"

        # 4. Check for pure conversational / non-tool questions
        for pattern in cls.CONVERSATIONAL_PATTERNS:
            if pattern.search(stripped):
                return TaskComplexity.DIRECT_RESPONSE, "General knowledge question / conversational greeting", None

        # 5. Default to multi-step batch pipeline
        return TaskComplexity.MULTI_STEP, "Standard multi-step tool execution task", None
