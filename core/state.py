from enum import Enum
import time
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


class AgentMode(str, Enum):
    CONVERSATIONAL = "conversational"
    TOOL_ASSISTED = "tool_assisted"
    AUTONOMOUS = "autonomous"
    PIPELINE = "pipeline"
    HERMES = "hermes"
    RESEARCH = "research"
    CODING = "coding"
    SYSTEM = "system"


class TaskComplexity(str, Enum):
    """Adaptive execution strategies tailored to task complexity."""
    DIRECT_RESPONSE = "direct_response"       # Conversational, explanations, factual Q&A (0 tools)
    SINGLE_TOOL = "single_tool"               # Simple file read, single calculation, info retrieval (1 tool)
    MULTI_STEP = "multi_step"                 # 2-4 dependent tool operations (batch pipeline)
    COMPLEX_AGENTIC = "complex_agentic"       # Multi-stage technical workflows with decomposition & validation


class AgentRole(str, Enum):
    """Specialized logical agent roles executed on the single model instance."""
    PLANNER = "planner"                       # Understands objectives, decomposes tasks
    RESEARCHER = "researcher"                 # Retrieves and analyzes context/data
    EXECUTOR = "executor"                     # Formulates tool parameters and invokes tools
    VALIDATOR = "validator"                   # Independently evaluates evidence vs expected outcome
    SYNTHESIZER = "synthesizer"               # Compiles final verified answer


class AgentStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    PLANNING = "planning"
    EXECUTING_TOOL = "executing_tool"
    VALIDATING = "validating"
    EVALUATING = "evaluating"
    RETRYING = "retrying"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    WAITING_FOR_APPROVAL = "waiting_for_approval"
    IDLE = "idle"


class SubTask(BaseModel):
    """A bounded, bite-sized unit of work preventing 4B model cognitive over-assignment."""
    subtask_id: int
    title: str
    assigned_role: AgentRole = AgentRole.EXECUTOR
    tools_required: List[str] = Field(default_factory=list)
    dependencies: List[int] = Field(default_factory=list)
    expected_outcome: str = ""
    status: AgentStatus = AgentStatus.PENDING
    actual_output: Optional[str] = None
    verified: bool = False
    verification_notes: Optional[str] = None
    retry_count: int = 0
    max_retries: int = 2


class TaskState(BaseModel):
    task_id: str
    goal: str
    mode: AgentMode = AgentMode.AUTONOMOUS
    complexity: TaskComplexity = TaskComplexity.MULTI_STEP
    active_role: AgentRole = AgentRole.PLANNER
    status: AgentStatus = AgentStatus.IDLE
    current_iteration: int = 0
    max_iterations: int = 15
    start_time: float = Field(default_factory=time.time)
    timeout_seconds: float = 600.0
    error_count: int = 0
    max_errors: int = 3
    final_response: Optional[str] = None
    subtasks: List[SubTask] = Field(default_factory=list)
    current_subtask_index: int = 0
    intermediate_outputs: Dict[str, Any] = Field(default_factory=dict)

    def is_timed_out(self) -> bool:
        return (time.time() - self.start_time) > self.timeout_seconds

    def has_exceeded_iterations(self) -> bool:
        return self.current_iteration >= self.max_iterations

    def has_exceeded_errors(self) -> bool:
        return self.error_count >= self.max_errors

    def get_current_subtask(self) -> Optional[SubTask]:
        if 0 <= self.current_subtask_index < len(self.subtasks):
            return self.subtasks[self.current_subtask_index]
        return None


