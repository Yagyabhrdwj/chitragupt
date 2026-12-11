import time
import json
import logging
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

logger = logging.getLogger("chitragupt.working_memory")


class PlanStep(BaseModel):
    step_number: int
    description: str
    status: str = "pending"  # pending, in_progress, completed, failed
    result: Optional[str] = None


class WorkingMemory:
    """
    Maintains transient in-memory state during an active agent reasoning and execution cycle.
    """

    def __init__(self):
        self.current_goal: str = ""
        self.plan: List[PlanStep] = []
        self.step_history: List[Dict[str, Any]] = []
        self.scratchpad: Dict[str, Any] = {}
        self.iteration_count: int = 0
        self.start_time: float = 0.0

    def start_task(self, goal: str):
        """Initializes working memory for a new task."""
        self.current_goal = goal
        self.plan = []
        self.step_history = []
        self.scratchpad = {}
        self.iteration_count = 0
        self.start_time = time.time()

    def set_plan(self, step_descriptions: List[str]):
        """Sets the sequence of planned execution steps."""
        self.plan = [
            PlanStep(step_number=i + 1, description=desc)
            for i, desc in enumerate(step_descriptions)
        ]

    def update_step_status(self, step_number: int, status: str, result: Optional[str] = None):
        """Updates the status and output of a specific plan step."""
        for step in self.plan:
            if step.step_number == step_number:
                step.status = status
                if result:
                    step.result = result
                break

    def record_action(self, action_name: str, args: Dict[str, Any], output: str, is_success: bool = True):
        """Records a tool execution turn into the working history."""
        self.iteration_count += 1
        record = {
            "iteration": self.iteration_count,
            "action": action_name,
            "args": args,
            "output": output,
            "success": is_success,
            "timestamp": time.time()
        }
        self.step_history.append(record)

    def to_context_prompt(self) -> str:
        """Serializes the current working memory into a prompt section for the LLM."""
        if not self.current_goal:
            return ""

        sections = [f"### Current Objective: {self.current_goal}"]

        if self.plan:
            sections.append("### Execution Plan:")
            for s in self.plan:
                mark = "[x]" if s.status == "completed" else ("[!] FAILED" if s.status == "failed" else "[ ]")
                sections.append(f"{mark} Step {s.step_number}: {s.description}")

        if self.step_history:
            sections.append("### Recent Actions & Observations:")
            # Show last 3 tool actions to preserve context
            for act in self.step_history[-3:]:
                sections.append(f"- Action: `{act['action']}`")
                sections.append(f"  Result: {str(act['output'])[:500]}")

        return "\n".join(sections)

    def reset(self):
        """Clears working memory."""
        self.current_goal = ""
        self.plan = []
        self.step_history = []
        self.scratchpad = {}
        self.iteration_count = 0
        self.start_time = 0.0

