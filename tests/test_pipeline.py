import os
import sys
import asyncio
from unittest.mock import AsyncMock, MagicMock

# Add project root to sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.pipeline import PipelineEngine, PipelineStep, PipelineStepResult, PipelineResult
from inference.thinking_filter import ThinkingStreamFilter
from tools.registry import ToolRegistry, BaseTool
from security.permissions import PermissionLevel


def create_test_setup():
    reg = ToolRegistry()

    def add(a: int, b: int) -> int:
        return a + b

    def echo(text: str) -> str:
        return f"echo: {text}"

    reg.register(BaseTool("add", "Adds two numbers", add, PermissionLevel.SAFE))
    reg.register(BaseTool("echo", "Echoes input text", echo, PermissionLevel.SAFE))

    executor = MagicMock()
    async def mock_execute(tool_name: str, args: dict):
        tool = reg.get(tool_name)
        if not tool:
            return False, f"Tool {tool_name} not found"
        try:
            res = await tool.execute(**args)
            return True, str(res)
        except Exception as e:
            return False, str(e)

    executor.execute_tool_call = AsyncMock(side_effect=mock_execute)

    engine = MagicMock()
    ctx_mgr = MagicMock()
    ctx_mgr.compress_tool_output = MagicMock(side_effect=lambda out, max_chars=4000: out[:max_chars])
    engine.context_manager = ctx_mgr

    return engine, reg, executor


def test_pipeline_plan_parsing():
    async def _run():
        engine, reg, executor = create_test_setup()
        pipe = PipelineEngine(engine, reg, executor)

        # 1. Clean JSON array
        mock_resp = MagicMock()
        mock_resp.content = '[{"tool": "add", "arguments": {"a": 2, "b": 3}, "purpose": "Add two numbers"}]'
        engine.chat_completion = AsyncMock(return_value=mock_resp)

        steps = await pipe.plan_pipeline("What is 2 + 3?")
        assert len(steps) == 1
        assert steps[0].tool == "add"
        assert steps[0].arguments == {"a": 2, "b": 3}
        assert steps[0].purpose == "Add two numbers"

        # 2. Markdown fence wrapping
        mock_resp.content = '```json\n[{"tool": "echo", "arguments": {"text": "hello"}, "purpose": "test"}]\n```'
        steps = await pipe.plan_pipeline("Echo hello")
        assert len(steps) == 1
        assert steps[0].tool == "echo"
        assert steps[0].arguments == {"text": "hello"}

        # 3. Preamble and postamble with JSON inside
        mock_resp.content = 'Here is the plan:\n[{"tool": "add", "arguments": {"a": 10, "b": 20}}]\nHope that helps!'
        steps = await pipe.plan_pipeline("Add 10 and 20")
        assert len(steps) == 1
        assert steps[0].tool == "add"
        assert steps[0].arguments == {"a": 10, "b": 20}

        # 4. Invalid JSON fallback
        mock_resp.content = 'I cannot plan this.'
        steps = await pipe.plan_pipeline("Unknown")
        assert steps == []

    asyncio.run(_run())


def test_pipeline_batch_execution():
    async def _run():
        engine, reg, executor = create_test_setup()
        pipe = PipelineEngine(engine, reg, executor)

        steps = [
            PipelineStep(tool="add", arguments={"a": 5, "b": 7}, purpose="Calculate sum"),
            PipelineStep(tool="echo", arguments={"text": "Pipeline test"}, purpose="Echo message")
        ]

        events = []
        def on_event(ev_type, data):
            events.append((ev_type, data))

        results = await pipe.execute_batch(steps, phase_offset=0, status_callback=on_event)

        assert len(results) == 2
        assert results[0].success is True
        assert results[0].output == "12"
        assert results[0].step_number == 1

        assert results[1].success is True
        assert results[1].output == "echo: Pipeline test"
        assert results[1].step_number == 2

        assert len(events) == 4
        assert events[0][0] == "pipeline_step_executing"
        assert events[1][0] == "pipeline_step_completed"
        assert events[2][0] == "pipeline_step_executing"
        assert events[3][0] == "pipeline_step_completed"

    asyncio.run(_run())


def test_pipeline_compile_and_synthesize():
    async def _run():
        engine, reg, executor = create_test_setup()
        pipe = PipelineEngine(engine, reg, executor)

        mock_resp = MagicMock()
        mock_resp.content = "The sum of 5 and 7 is 12."
        engine.chat_completion = AsyncMock(return_value=mock_resp)

        step_results = [
            PipelineStepResult(
                step_number=1,
                tool="add",
                arguments={"a": 5, "b": 7},
                success=True,
                output="12",
                elapsed_sec=0.01
            )
        ]

        # Non-streaming synthesis
        compiled, reasoning = await pipe.compile_and_synthesize("What is 5 + 7?", step_results)
        assert compiled == "The sum of 5 and 7 is 12."
        assert reasoning == ""
        assert engine.chat_completion.called

        # Streaming synthesis
        async def mock_stream(*args, **kwargs):
            for token in ["The ", "sum ", "is ", "12."]:
                yield {"content": token}

        engine.stream_chat_completion = mock_stream
        streamed_tokens = []
        def on_token(t):
            streamed_tokens.append(t)

        compiled_stream, reasoning_stream = await pipe.compile_and_synthesize(
            "What is 5 + 7?",
            step_results,
            token_callback=on_token
        )
        assert compiled_stream == "The sum is 12."
        assert reasoning_stream == ""
        assert streamed_tokens == ["The ", "sum ", "is ", "12."]

    asyncio.run(_run())


def test_full_pipeline_run():
    async def _run():
        engine, reg, executor = create_test_setup()
        pipe = PipelineEngine(engine, reg, executor)

        # Stage 1 plan response
        mock_plan_resp = MagicMock()
        mock_plan_resp.content = '[{"tool": "add", "arguments": {"a": 100, "b": 200}, "purpose": "Sum"}]'

        # Intermediate phase check: no further tools needed
        mock_intermediate_resp = MagicMock()
        mock_intermediate_resp.content = '[]'

        # Stage 3 compile response
        mock_compile_resp = MagicMock()
        mock_compile_resp.content = "Result is 300."

        engine.chat_completion = AsyncMock(side_effect=[mock_plan_resp, mock_intermediate_resp, mock_compile_resp])

        result = await pipe.run_pipeline("Calculate 100 + 200")
        assert isinstance(result, PipelineResult)
        assert result.goal == "Calculate 100 + 200"
        assert len(result.steps_executed) == 1
        assert result.steps_executed[0].output == "300"
        assert result.compiled_response == "Result is 300."
        assert result.total_execution_time >= 0

    asyncio.run(_run())


def test_multiphase_pipeline_run():
    """Tests multi-phase execution where intermediate evaluation schedules follow-up batch actions."""
    async def _run():
        engine, reg, executor = create_test_setup()
        pipe = PipelineEngine(engine, reg, executor)

        # Phase 1 plan: echo initial message
        mock_p1_plan = MagicMock()
        mock_p1_plan.content = '[{"tool": "echo", "arguments": {"text": "Phase 1"}, "purpose": "Explore"}]'

        # Intermediate check 1: need calculation based on Phase 1 output
        mock_p2_plan = MagicMock()
        mock_p2_plan.content = '[{"tool": "add", "arguments": {"a": 40, "b": 2}, "purpose": "Calculate"}]'

        # Intermediate check 2: all tasks complete
        mock_p3_check = MagicMock()
        mock_p3_check.content = '[]'

        # Stage 3 compile response
        mock_final = MagicMock()
        mock_final.content = "Multi-task workflow successfully completed with answer 42."

        engine.chat_completion = AsyncMock(side_effect=[mock_p1_plan, mock_p2_plan, mock_p3_check, mock_final])

        result = await pipe.run_pipeline("Explore and calculate 40 + 2")
        assert len(result.steps_executed) == 2
        assert result.steps_executed[0].step_number == 1
        assert result.steps_executed[0].tool == "echo"
        assert result.steps_executed[1].step_number == 2
        assert result.steps_executed[1].tool == "add"
        assert result.steps_executed[1].output == "42"
        assert "42" in result.compiled_response

    asyncio.run(_run())


def test_thinking_filter_xml_streaming():
    """Verifies that XML <think>...</think> tags and thinking tokens are withheld from terminal output."""
    streamed_tokens = []
    events = []

    def on_token(t: str):
        streamed_tokens.append(t)

    def on_event(ev: str, data: dict):
        events.append((ev, data))

    tf = ThinkingStreamFilter(
        token_callback=on_token,
        status_callback=on_event,
        show_thinking=False
    )

    # Chunks split across tag boundaries
    chunks = [
        {"content": "<th"},
        {"content": "ink>Analyzing calculation steps...\nChecking values.</th"},
        {"content": "ink>\nThe final answer is "},
        {"content": "42."}
    ]

    for chunk in chunks:
        tf.process_chunk(chunk)

    clean_content, reasoning = tf.finish()

    # User screen should only receive final answer
    assert "".join(streamed_tokens) == "The final answer is 42."
    assert clean_content == "The final answer is 42."
    # Backend retains full deliberation
    assert "Analyzing calculation steps..." in reasoning
    assert "Checking values." in reasoning
    # Event callbacks fired
    assert any(e[0] == "thinking_started" for e in events)
    assert any(e[0] == "thinking_finished" for e in events)


def test_thinking_filter_reasoning_content():
    """Verifies that native reasoning_content deltas are intercepted and preserved."""
    streamed_tokens = []
    events = []

    def on_token(t: str):
        streamed_tokens.append(t)

    def on_event(ev: str, data: dict):
        events.append((ev, data))

    tf = ThinkingStreamFilter(
        token_callback=on_token,
        status_callback=on_event,
        show_thinking=False
    )

    chunks = [
        {"reasoning_content": "Pondering the solution... "},
        {"reasoning_content": "Considering edge cases."},
        {"content": "All "},
        {"content": "tests pass."}
    ]

    for chunk in chunks:
        tf.process_chunk(chunk)

    clean_content, reasoning = tf.finish()

    assert "".join(streamed_tokens) == "All tests pass."
    assert clean_content == "All tests pass."
    assert reasoning == "Pondering the solution... Considering edge cases."
    assert any(e[0] == "thinking_started" for e in events)
    assert any(e[0] == "thinking_finished" for e in events)


def test_pipeline_synthesis_with_thinking():
    """Verifies that PipelineEngine strips thinking from live streaming and stores it in PipelineResult."""
    async def _run():
        engine, reg, executor = create_test_setup()
        pipe = PipelineEngine(engine, reg, executor)

        # Stage 1 plan
        mock_plan = MagicMock()
        mock_plan.content = '[{"tool": "add", "arguments": {"a": 20, "b": 22}, "purpose": "Add numbers"}]'
        # Intermediate check
        mock_inter = MagicMock()
        mock_inter.content = '[]'
        engine.chat_completion = AsyncMock(side_effect=[mock_plan, mock_inter])

        # Stage 3 streaming with embedded <think> tags
        async def mock_stream(*args, **kwargs):
            chunks = [
                {"content": "<think>Let me add 20 and 22. Sum is 42.</think>\n"},
                {"content": "The result is "},
                {"content": "42."}
            ]
            for c in chunks:
                yield c

        engine.stream_chat_completion = mock_stream

        streamed = []
        result = await pipe.run_pipeline(
            "What is 20 + 22?",
            token_callback=lambda t: streamed.append(t)
        )

        assert "".join(streamed) == "The result is 42."
        assert result.compiled_response == "The result is 42."
        assert result.reasoning == "Let me add 20 and 22. Sum is 42."

    asyncio.run(_run())


def test_pipeline_plan_parsing_claude_thinking_and_hermes_tool_call():
    """Verifies that Claude-style <thinking> and Hermes <tool_call> tags are cleanly parsed into pipeline steps."""
    async def _run():
        engine, reg, executor = create_test_setup()
        pipe = PipelineEngine(engine, reg, executor)

        mock_resp = MagicMock()
        mock_resp.content = (
            "<thinking>\n"
            "1. Goal Deconstruction: Add two numbers 50 and 75.\n"
            "2. State & Tool Selection: Tool 'add' is available.\n"
            "3. Parameter Formulation: Pass a=50, b=75.\n"
            "</thinking>\n"
            "<tool_call>\n"
            '{"name": "add", "arguments": {"a": 50, "b": 75}, "purpose": "Add 50 and 75"}\n'
            "</tool_call>"
        )
        mock_resp.reasoning_content = None
        engine.chat_completion = AsyncMock(return_value=mock_resp)

        steps = await pipe.plan_pipeline("Compute 50 + 75 using tools")
        assert len(steps) == 1
        assert steps[0].tool == "add"
        assert steps[0].arguments == {"a": 50, "b": 75}
        assert steps[0].purpose == "Add 50 and 75"

    asyncio.run(_run())


def test_thinking_filter_claude_and_hermes_tags():
    """Verifies that Claude <thinking> and Hermes <thought> tags are properly intercepted in streaming."""
    # Test Claude <thinking> tag streaming
    streamed_tokens = []
    tf_claude = ThinkingStreamFilter(
        token_callback=lambda t: streamed_tokens.append(t),
        show_thinking=False
    )
    chunks_claude = [
        {"content": "<thin"},
        {"content": "king>Analyzing the mathematical steps.\nPlanning action.</thin"},
        {"content": "king>\nThe calculated answer is "},
        {"content": "125."}
    ]
    for c in chunks_claude:
        tf_claude.process_chunk(c)
    clean, reasoning = tf_claude.finish()

    assert "".join(streamed_tokens) == "The calculated answer is 125."
    assert clean == "The calculated answer is 125."
    assert "Analyzing the mathematical steps." in reasoning

    # Test Hermes <thought> tag streaming
    streamed_hermes = []
    tf_hermes = ThinkingStreamFilter(
        token_callback=lambda t: streamed_hermes.append(t),
        show_thinking=False
    )
    chunks_hermes = [
        {"content": "<thou"},
        {"content": "ght>Formulating Hermes tool call.</thought>\nDone!"}
    ]
    for c in chunks_hermes:
        tf_hermes.process_chunk(c)
    clean_h, reasoning_h = tf_hermes.finish()

    assert "".join(streamed_hermes) == "Done!"
    assert clean_h == "Done!"
    assert "Formulating Hermes tool call." in reasoning_h


def test_pipeline_multiphase_with_hermes_followup():
    """Verifies multi-phase pipeline planning where Phase 2 uses Hermes tool calling."""
    async def _run():
        engine, reg, executor = create_test_setup()
        pipe = PipelineEngine(engine, reg, executor)

        # Phase 1: gather data with echo
        mock_phase1 = MagicMock()
        mock_phase1.content = '<tool_call>{"name": "echo", "arguments": {"text": "telemetry data"}}</tool_call>'
        mock_phase1.reasoning_content = None

        # Phase 2: perform follow-up computation with add
        mock_phase2 = MagicMock()
        mock_phase2.content = (
            "<thinking>Observed telemetry data. Now perform calculation.</thinking>\n"
            '<tool_call>{"name": "add", "arguments": {"a": 100, "b": 200}}</tool_call>'
        )
        mock_phase2.reasoning_content = None

        # Phase 3 check: finished
        mock_phase3 = MagicMock()
        mock_phase3.content = "<thinking>All steps verified.</thinking>\n[]"
        mock_phase3.reasoning_content = None

        # Final synthesis
        mock_synth = MagicMock()
        mock_synth.content = "All tasks completed successfully. Final sum: 300."
        mock_synth.reasoning_content = None

        engine.chat_completion = AsyncMock(side_effect=[mock_phase1, mock_phase2, mock_phase3, mock_synth])

        result = await pipe.run_pipeline("Process telemetry and sum 100 + 200")
        assert len(result.steps_executed) == 2
        assert result.steps_executed[0].tool == "echo"
        assert result.steps_executed[1].tool == "add"
        assert result.steps_executed[1].output == "300"
        assert "Final sum: 300" in result.compiled_response

    asyncio.run(_run())


def test_pipeline_planning_error_and_native_tool_calls():
    """Verifies native tool_calls extraction and explicit error surfacing when planning fails."""
    async def _run():
        from inference.engine import ToolCall

        engine, reg, executor = create_test_setup()
        pipe = PipelineEngine(engine, reg, executor)

        # 1. Native OpenAI tool_calls object extraction
        mock_native = MagicMock()
        mock_native.tool_calls = [ToolCall(name="add", arguments={"a": 7, "b": 8})]
        mock_native.content = ""
        mock_native.reasoning_content = None
        engine.chat_completion = AsyncMock(return_value=mock_native)

        steps = await pipe.plan_pipeline("Add 7 and 8")
        assert len(steps) == 1
        assert steps[0].tool == "add"
        assert steps[0].arguments == {"a": 7, "b": 8}
        assert pipe.last_planning_error is None

        # 2. Inference timeout / exception surfaces error instead of silent success
        engine.chat_completion = AsyncMock(side_effect=RuntimeError("ReadTimeout"))
        events = []
        steps_err = await pipe.plan_pipeline("Inspect something", status_callback=lambda e, d: events.append((e, d)))
        assert steps_err == []
        assert pipe.last_planning_error is not None
        assert "ReadTimeout" in pipe.last_planning_error
        assert any(e[0] == "pipeline_planning_error" for e in events)

    asyncio.run(_run())
