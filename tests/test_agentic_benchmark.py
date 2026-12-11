import pytest
import os
import sys
from unittest.mock import AsyncMock, MagicMock

# Add project root to sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.state import TaskComplexity, AgentRole, AgentStatus, SubTask, AgentMode
from core.classifier import TaskComplexityClassifier
from core.validator import ExecutionValidator, ExecutionFailureType
from core.decomposer import WorkloadDecomposer
from core.orchestrator import AgentOrchestrator, OrchestrationResult
from core.pipeline import PipelineEngine, PipelineStep
from core.executor import ToolExecutor
from tools.registry import ToolRegistry, BaseTool
from inference.engine import InferenceEngine, ChatResponse


# --- 1. Task Complexity Classification Tests ---

def test_classifier_direct_response():
    queries = [
        "Hello, who are you?",
        "Good morning!",
        "What is quantum computing?",
        "Explain the concept of recursion in programming"
    ]
    for q in queries:
        complexity, reason, tool = TaskComplexityClassifier.classify(q)
        assert complexity == TaskComplexity.DIRECT_RESPONSE, f"Failed for query: {q}"


def test_classifier_single_tool():
    math_q = "Calculate 25 * 40 + 15"
    complexity, reason, tool = TaskComplexityClassifier.classify(math_q, available_tools=["calculate_math"])
    assert complexity == TaskComplexity.SINGLE_TOOL
    assert tool == "calculate_math"

    sys_q = "check gpu and system status"
    complexity, reason, tool = TaskComplexityClassifier.classify(sys_q, available_tools=["get_system_info"])
    assert complexity == TaskComplexity.SINGLE_TOOL
    assert tool == "get_system_info"

    file_q = "read file main.py"
    complexity, reason, tool = TaskComplexityClassifier.classify(file_q, available_tools=["read_file"])
    assert complexity == TaskComplexity.SINGLE_TOOL
    assert tool == "read_file"


def test_classifier_complex_agentic():
    complex_queries = [
        "Please solve questions 1 to 6 in full_stack_assignment.pdf and run the code",
        "Implement a web scraper and test it against all endpoints",
        "Refactor the authentication module and then verify with unit tests",
        "For each file in the workspace, inspect syntax and generate docs"
    ]
    for q in complex_queries:
        complexity, reason, _ = TaskComplexityClassifier.classify(q)
        assert complexity == TaskComplexity.COMPLEX_AGENTIC, f"Expected COMPLEX_AGENTIC for: {q}"


# --- 2. Workload Decomposer Tests ---

def test_decomposer_question_range():
    goal = "Answer questions 1 to 6 in assignment.pdf"
    subtasks = WorkloadDecomposer.decompose(goal, available_tools=["read_file", "calculate_math", "execute_command"])
    
    # Expected: 1 inspect file + 6 questions + 1 synthesizer = 8 subtasks
    assert len(subtasks) == 8
    assert subtasks[0].assigned_role == AgentRole.RESEARCHER
    assert "assignment.pdf" in subtasks[0].title
    
    for i in range(1, 7):
        assert f"Question {i}" in subtasks[i].title
        assert subtasks[i].assigned_role == AgentRole.EXECUTOR

    assert subtasks[-1].assigned_role == AgentRole.SYNTHESIZER


def test_decomposer_enumerated_steps():
    goal = """Please complete the following:
1. Inspect the database schema
2. Add a new migration script
3. Run tests to verify the migration
"""
    subtasks = WorkloadDecomposer.decompose(goal)
    assert len(subtasks) == 4  # 3 steps + 1 synthesizer
    assert "Step 1" in subtasks[0].title
    assert "Step 2" in subtasks[1].title
    assert "Step 3" in subtasks[2].title
    assert subtasks[-1].assigned_role == AgentRole.SYNTHESIZER


def test_decomposer_generic_complex_fallback():
    goal = "Build a complete REST API with authentication and test suite"
    subtasks = WorkloadDecomposer.decompose(goal)
    assert len(subtasks) == 3
    assert subtasks[0].assigned_role == AgentRole.RESEARCHER
    assert subtasks[1].assigned_role == AgentRole.EXECUTOR
    assert subtasks[2].assigned_role == AgentRole.VALIDATOR


# --- 3. Execution Validator Tests ---

def test_validator_file_not_found():
    err_out = "FileNotFoundError: [Errno 2] No such file or directory: 'missing_file.py'"
    val = ExecutionValidator.validate_tool_execution(
        tool_name="read_file",
        arguments={"path": "missing_file.py"},
        success=False,
        output=err_out
    )
    assert val.is_valid is False
    assert val.failure_type == ExecutionFailureType.FILE_NOT_FOUND
    assert "list_directory" in val.recovery_hint or "search_files" in val.recovery_hint


def test_validator_syntax_error():
    err_out = "SyntaxError: invalid syntax at line 42, unexpected token"
    val = ExecutionValidator.validate_tool_execution(
        tool_name="execute_command",
        arguments={"command": "python test.py"},
        success=False,
        output=err_out
    )
    assert val.is_valid is False
    assert val.failure_type == ExecutionFailureType.SYNTAX_ERROR
    assert "syntax or indentation" in val.recovery_hint.lower()


def test_validator_timeout():
    err_out = "Task exceeded configured timeout limit of 30 seconds."
    val = ExecutionValidator.validate_tool_execution(
        tool_name="execute_command",
        arguments={"command": "python heavy.py"},
        success=False,
        output=err_out
    )
    assert val.is_valid is False
    assert val.failure_type == ExecutionFailureType.TIMEOUT


def test_validator_empty_output():
    val = ExecutionValidator.validate_tool_execution(
        tool_name="read_file",
        arguments={"path": "empty.txt"},
        success=True,
        output="   \n  "
    )
    assert val.is_valid is False
    assert val.failure_type == ExecutionFailureType.EMPTY_OUTPUT


def test_validator_successful_execution():
    val = ExecutionValidator.validate_tool_execution(
        tool_name="calculate_math",
        arguments={"expression": "10 * 20"},
        success=True,
        output="Result: 200"
    )
    assert val.is_valid is True
    assert val.failure_type == ExecutionFailureType.SUCCESS


# --- 4. Orchestrator End-to-End Routing Benchmarks ---

@pytest.mark.anyio
async def test_orchestrator_direct_response_routing():
    mock_engine = MagicMock(spec=InferenceEngine)
    mock_engine.chat_completion = AsyncMock(return_value=ChatResponse(
        content="Antigravity is an advanced agentic coding assistant.",
        tool_calls=[]
    ))
    mock_engine.context_manager = MagicMock()
    mock_engine.context_manager.compress_tool_output = MagicMock(side_effect=lambda x, **kw: x)

    registry = ToolRegistry()
    executor = ToolExecutor(registry)

    orchestrator = AgentOrchestrator(
        engine=mock_engine,
        registry=registry,
        executor=executor
    )

    result = await orchestrator.run("What is recursion?")
    assert result.complexity == TaskComplexity.DIRECT_RESPONSE
    assert result.tool_calls_executed == 0
    assert result.status == AgentStatus.COMPLETED
    assert "Antigravity" in result.final_response
    assert result.verified is True


@pytest.mark.anyio
async def test_orchestrator_single_tool_routing():
    mock_engine = MagicMock(spec=InferenceEngine)
    mock_engine.chat_completion = AsyncMock(return_value=ChatResponse(
        content="The arithmetic result is 400.",
        tool_calls=[]
    ))
    mock_engine.context_manager = MagicMock()
    mock_engine.context_manager.compress_tool_output = MagicMock(side_effect=lambda x, **kw: x)

    registry = ToolRegistry()
    def fake_math(expression: str):
        return f"Evaluated: {expression} = 400"
    
    registry.register(BaseTool(
        name="calculate_math",
        description="Math calculator",
        func=fake_math
    ))

    executor = ToolExecutor(registry)

    orchestrator = AgentOrchestrator(
        engine=mock_engine,
        registry=registry,
        executor=executor
    )

    result = await orchestrator.run("calculate 20 * 20")
    assert result.complexity == TaskComplexity.SINGLE_TOOL
    assert result.tool_calls_executed == 1
    assert result.status == AgentStatus.COMPLETED
    assert result.verified is True


def test_python_runner_auto_sanitization():
    from tools.python_tool import PythonRunner
    runner = PythonRunner()
    
    # Code with irregular root-level indentation and un-commented English headers
    bad_code = """import os
 c = 100 + 200
Calculate total sum
 total = c * 2
Save result to variable
 print(f"TOTAL={total}")
"""
    clean = runner.sanitize_code(bad_code)
    res = runner.execute_python(clean)
    assert "[Process exited with code 0" in res
    assert "TOTAL=600" in res



@pytest.mark.anyio
async def test_orchestrator_complex_agentic_decomposition_and_validation():
    mock_engine = MagicMock(spec=InferenceEngine)
    
    # Planner response: outputs a JSON step for subtasks
    plan_json = '[{"tool": "calculate_math", "arguments": {"expression": "100 + 1"}, "purpose": "Solve question"}]'
    mock_engine.chat_completion = AsyncMock(side_effect=[
        # Subtask 1: Inspect source document plan
        ChatResponse(content=plan_json, tool_calls=[]),
        # Subtask 2: Question 1 plan
        ChatResponse(content=plan_json, tool_calls=[]),
        # Subtask 3: Question 2 plan
        ChatResponse(content=plan_json, tool_calls=[]),
        # Final synthesis
        ChatResponse(content="### Final Verified Report\nAll 2 questions solved and verified successfully.", tool_calls=[])
    ])
    mock_engine.context_manager = MagicMock()
    mock_engine.context_manager.compress_tool_output = MagicMock(side_effect=lambda x, **kw: x)

    registry = ToolRegistry()
    def fake_calc(expression: str):
        return f"Result: {expression}"
    registry.register(BaseTool(
        name="calculate_math",
        description="Math calculator",
        func=fake_calc
    ))

    executor = ToolExecutor(registry)

    orchestrator = AgentOrchestrator(
        engine=mock_engine,
        registry=registry,
        executor=executor
    )

    status_events = []
    def track_status(event_type, data):
        status_events.append((event_type, data))

    result = await orchestrator.run(
        user_goal="Solve questions 1 to 2 in assignment.txt",
        status_callback=track_status
    )

    assert result.complexity == TaskComplexity.COMPLEX_AGENTIC
    assert len(result.subtasks) == 4  # 1 inspect doc + 2 questions + 1 synthesizer
    assert result.status == AgentStatus.COMPLETED
    assert result.verified is True
    assert "Final Verified Report" in result.final_response

    # Verify status events emitted
    event_names = [e[0] for e in status_events]
    assert "task_classified" in event_names
    assert "workload_decomposed" in event_names
    assert "subtask_started" in event_names
    assert "subtask_completed" in event_names


@pytest.mark.anyio
async def test_orchestrator_subtask_retry_with_validation_hint():
    mock_engine = MagicMock(spec=InferenceEngine)
    mock_engine.context_manager = MagicMock()
    mock_engine.context_manager.compress_tool_output = MagicMock(side_effect=lambda x, **kw: x)

    # First attempt plans read of missing file; second attempt (retry) plans read of valid file
    plan_fail = '[{"tool": "read_file", "arguments": {"path": "missing.py"}, "purpose": "Inspect code"}]'
    plan_recover = '[{"tool": "read_file", "arguments": {"path": "existing.py"}, "purpose": "Inspect code"}]'

    attempts = {"count": 0}

    async def dynamic_chat_completion(messages, **kwargs):
        attempts["count"] += 1
        if attempts["count"] == 1:
            return ChatResponse(content=plan_fail, tool_calls=[])
        elif attempts["count"] == 2:
            return ChatResponse(content=plan_recover, tool_calls=[])
        elif attempts["count"] in [3, 4]:
            return ChatResponse(content="[]", tool_calls=[])
        else:
            return ChatResponse(content="Successfully verified existing.py content.", tool_calls=[])

    mock_engine.chat_completion = AsyncMock(side_effect=dynamic_chat_completion)

    registry = ToolRegistry()
    def fake_read(path: str):
        if path == "missing.py":
            return "FileNotFoundError: [Errno 2] No such file or directory: 'missing.py'"
        return "def test_ok(): pass"

    registry.register(BaseTool(
        name="read_file",
        description="Read file content",
        func=fake_read
    ))

    executor = ToolExecutor(registry)
    orchestrator = AgentOrchestrator(
        engine=mock_engine,
        registry=registry,
        executor=executor
    )

    status_events = []
    def track_status(event_type, data):
        status_events.append((event_type, data))

    # Goal triggers complex agentic
    result = await orchestrator.run(
        user_goal="Refactor code and test with unit tests",
        status_callback=track_status
    )

    event_names = [e[0] for e in status_events]
    assert "subtask_retrying" in event_names
    assert result.status == AgentStatus.COMPLETED
    assert result.verified is True
    assert "subtask_completed" in event_names


@pytest.mark.anyio
async def test_orchestrator_claude_thinking_and_hermes_pipeline():
    """Verifies that the orchestrator pipeline cleanly handles Claude structured thinking and Hermes tool calls."""
    mock_engine = MagicMock(spec=InferenceEngine)
    mock_engine.context_manager = MagicMock()
    mock_engine.context_manager.compress_tool_output = MagicMock(side_effect=lambda x, **kw: x)

    # Phase 1: Planning with Claude thinking and Hermes tool call
    p1_resp = ChatResponse(
        content=(
            "<thinking>\n"
            "1. Goal Deconstruction: Retrieve system information.\n"
            "2. State & Tool Selection: Tool 'get_system_info' provides hardware metrics.\n"
            "3. Parameter Formulation: Empty arguments dict required.\n"
            "</thinking>\n"
            "<tool_call>\n"
            '{"name": "get_system_info", "arguments": {}}\n'
            "</tool_call>"
        ),
        tool_calls=[]
    )
    # Phase 2 intermediate check: No further tools needed
    p2_resp = ChatResponse(
        content="<thinking>System facts collected. Ready to compile response.</thinking>\n[]",
        tool_calls=[]
    )
    # Phase 3 synthesis: Final report with thinking block
    p3_resp = ChatResponse(
        content=(
            "<thinking>Drafting clean summary based on system telemetry.</thinking>\n"
            "## System Telemetry Report\nCPU: 8 cores active. RAM: 15.71 GB total."
        ),
        tool_calls=[]
    )

    mock_engine.chat_completion = AsyncMock(side_effect=[p1_resp, p2_resp, p3_resp])

    registry = ToolRegistry()
    registry.register(BaseTool(
        name="get_system_info",
        description="Inspect hardware telemetry",
        func=lambda: "CPU: 8 cores, 12 threads | RAM: 15.71 GB | GPU: GTX 1650"
    ))

    executor = ToolExecutor(registry)
    orchestrator = AgentOrchestrator(
        engine=mock_engine,
        registry=registry,
        executor=executor
    )

    result = await orchestrator.run("Generate a report of the system hardware facts", mode=AgentMode.PIPELINE)
    assert result.status == AgentStatus.COMPLETED
    assert result.tool_calls_executed == 1
    assert result.verified is True
    # Verify Claude <thinking> tags are cleanly stripped from user-facing final_response
    assert "<thinking>" not in result.final_response
    assert "System Telemetry Report" in result.final_response
    # Verify reasoning was captured in result.reasoning
    assert "Drafting clean summary" in result.reasoning
