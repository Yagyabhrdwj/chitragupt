import re
import logging
from typing import List, Dict, Any, Optional
from core.state import SubTask, AgentRole, AgentStatus

logger = logging.getLogger("chitragupt.decomposer")


class WorkloadDecomposer:
    """
    Decomposes large or multi-part objectives into bite-sized, sequential SubTask units.
    Prevents cognitive over-assignment on 4B quantized models by ensuring each subtask
    requires no more than 1-3 tool actions and has clear completion criteria.
    """

    # Detects ranges like "questions 1 to 6", "questions 1-5", "parts 1 to 4", "steps 1 to 3"
    RANGE_PATTERN = re.compile(
        r"(?:questions?|parts?|steps?|items?|problems?)\s+(\d+)\s*(?:to|-|through)\s*(\d+)",
        re.IGNORECASE
    )

    # Detects enumerated lists like "1. ..., 2. ..., 3. ..." in the prompt
    ENUMERATED_PATTERN = re.compile(
        r"(?:^|\n)\s*(\d+)[\.\)]\s+([^\n]+)",
        re.MULTILINE
    )

    @classmethod
    def decompose(
        cls,
        goal: str,
        available_tools: Optional[List[str]] = None
    ) -> List[SubTask]:
        """
        Analyzes the user goal and breaks it down into structured SubTasks.
        """
        tools = available_tools or []
        subtasks: List[SubTask] = []

        # 1. Check for Question / Part Range (e.g. "questions 1 to 6")
        range_match = cls.RANGE_PATTERN.search(goal)
        if range_match:
            start_num = int(range_match.group(1))
            end_num = int(range_match.group(2))
            if 1 <= start_num < end_num and (end_num - start_num) <= 20:
                logger.info(f"Detected range workload: items {start_num} to {end_num}")
                # Step 0: Inspect/gather context or source document if a file is referenced
                file_match = re.search(r"([a-zA-Z0-9_\-\.\:\/\\]+\.(?:pdf|txt|py|json|md))\b", goal)
                sub_id = 1
                if file_match:
                    subtasks.append(SubTask(
                        subtask_id=sub_id,
                        title=f"Inspect source document ({file_match.group(1)})",
                        assigned_role=AgentRole.RESEARCHER,
                        tools_required=["read_file", "search_files"],
                        expected_outcome="Retrieve document contents and questions text.",
                        status=AgentStatus.PENDING
                    ))
                    sub_id += 1

                # Individual question subtasks
                for q_num in range(start_num, end_num + 1):
                    subtasks.append(SubTask(
                        subtask_id=sub_id,
                        title=f"Process and answer Question {q_num}",
                        assigned_role=AgentRole.EXECUTOR,
                        tools_required=[t for t in ["calculate_math", "read_file", "execute_command", "write_file"] if t in tools or not tools],
                        dependencies=[sub_id - 1] if sub_id > 1 else [],
                        expected_outcome=f"Complete solution and verification for Question {q_num}.",
                        status=AgentStatus.PENDING
                    ))
                    sub_id += 1

                # Final Synthesis subtask
                subtasks.append(SubTask(
                    subtask_id=sub_id,
                    title="Synthesize and compile final comprehensive report",
                    assigned_role=AgentRole.SYNTHESIZER,
                    tools_required=[],
                    dependencies=[s.subtask_id for s in subtasks],
                    expected_outcome="Complete, verified final response compiled.",
                    status=AgentStatus.PENDING
                ))
                return subtasks

        # 2. Check for explicit enumerated items (e.g., 1. Do X, 2. Do Y, 3. Do Z)
        enum_matches = list(cls.ENUMERATED_PATTERN.finditer(goal))
        if len(enum_matches) >= 2:
            logger.info(f"Detected {len(enum_matches)} enumerated sub-goals in prompt.")
            sub_id = 1
            for m in enum_matches:
                item_desc = m.group(2).strip()
                subtasks.append(SubTask(
                    subtask_id=sub_id,
                    title=f"Step {m.group(1)}: {item_desc[:60]}",
                    assigned_role=AgentRole.EXECUTOR,
                    tools_required=[t for t in ["read_file", "write_file", "execute_command"] if t in tools or not tools],
                    dependencies=[sub_id - 1] if sub_id > 1 else [],
                    expected_outcome=f"Successfully execute step: {item_desc}",
                    status=AgentStatus.PENDING
                ))
                sub_id += 1

            subtasks.append(SubTask(
                subtask_id=sub_id,
                title="Synthesize and compile verified output",
                assigned_role=AgentRole.SYNTHESIZER,
                tools_required=[],
                dependencies=[s.subtask_id for s in subtasks],
                expected_outcome="Final verified response compiled.",
                status=AgentStatus.PENDING
            ))
            return subtasks

        # 3. Standard 3-Phase Agentic Decomposition for complex tasks
        # Stage 1: Research & Discovery
        # Stage 2: Execution & Implementation
        # Stage 3: Independent Verification & Synthesis
        subtasks = [
            SubTask(
                subtask_id=1,
                title="Context Discovery & Information Gathering",
                assigned_role=AgentRole.RESEARCHER,
                tools_required=[t for t in ["read_file", "list_directory", "search_files", "get_system_info"] if t in tools or not tools],
                expected_outcome="Collect necessary background context and system state.",
                status=AgentStatus.PENDING
            ),
            SubTask(
                subtask_id=2,
                title="Action & Execution",
                assigned_role=AgentRole.EXECUTOR,
                tools_required=[t for t in ["write_file", "execute_command", "calculate_math"] if t in tools or not tools],
                dependencies=[1],
                expected_outcome="Execute primary task operations.",
                status=AgentStatus.PENDING
            ),
            SubTask(
                subtask_id=3,
                title="Validation & Synthesis",
                assigned_role=AgentRole.VALIDATOR,
                tools_required=[],
                dependencies=[2],
                expected_outcome="Verify task results and compile final output.",
                status=AgentStatus.PENDING
            )
        ]
        return subtasks

