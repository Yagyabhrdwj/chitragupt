import uuid
import json
import time
import re
import logging
from typing import List, Dict, Any, Optional, Callable
from pydantic import BaseModel, Field

from core.state import AgentMode, AgentStatus, TaskState, TaskComplexity, AgentRole, SubTask
from core.classifier import TaskComplexityClassifier
from core.validator import ExecutionValidator, ValidationResult, ExecutionFailureType
from core.decomposer import WorkloadDecomposer
from core.planner import TaskPlanner
from core.executor import ToolExecutor
from core.pipeline import PipelineEngine, PipelineStepResult
from tools.registry import ToolRegistry
from memory.working_memory import WorkingMemory
from memory.conversation_memory import ConversationMemory
from memory.long_term_memory import LongTermMemory
from memory.task_memory import TaskMemory
from inference.engine import InferenceEngine, ChatResponse
from inference.thinking_filter import ThinkingStreamFilter
from config.loader import get_settings

logger = logging.getLogger("chitragupt.orchestrator")


class OrchestrationResult(BaseModel):
    task_id: str
    goal: str
    status: AgentStatus
    iterations: int
    total_time: float
    final_response: str
    reasoning: str = ""
    tool_calls_executed: int
    working_plan: List[Dict[str, Any]] = []
    complexity: TaskComplexity = TaskComplexity.MULTI_STEP
    subtasks: List[Dict[str, Any]] = []
    verified: bool = True


class AgentOrchestrator:
    """
    Central Orchestration Engine for Chitragupt.
    Dynamically routes user objectives to the most resource-efficient strategy:
    1. Direct Response (0 tools, instant answer)
    2. Single-Tool Fast-Path (0 planning overhead, native run + synthesis)
    3. Multi-Step Batch Pipeline (multi-tool native batch execution)
    4. Complex Agentic Execution (workload decomposition, logical agent roles, validation gates)
    """

    def __init__(
        self,
        engine: InferenceEngine,
        registry: ToolRegistry,
        executor: ToolExecutor,
        working_memory: Optional[WorkingMemory] = None,
        conversation_memory: Optional[ConversationMemory] = None,
        long_term_memory: Optional[LongTermMemory] = None,
        task_memory: Optional[TaskMemory] = None,
        user_learner: Optional[Any] = None
    ):
        self.engine = engine
        self.registry = registry
        self.executor = executor
        self.working_memory = working_memory or WorkingMemory()
        self.conversation_memory = conversation_memory
        self.long_term_memory = long_term_memory
        self.task_memory = task_memory
        self.user_learner = user_learner
        self.planner = TaskPlanner(engine)
        self.pipeline_engine = PipelineEngine(engine, registry, executor)
        self.settings = get_settings()

    def _get_context_string(self) -> str:
        """Returns learned preferences or long-term memory facts."""
        if self.user_learner:
            return self.user_learner.generate_adaptive_context()
        elif self.long_term_memory:
            return self.long_term_memory.to_system_prompt_context()
        return ""

    def _build_system_prompt(self, mode: AgentMode, role: AgentRole = AgentRole.EXECUTOR) -> str:
        """Constructs a targeted system prompt tailored to the agent mode and active role."""
        role_directives = {
            AgentRole.PLANNER: (
                "Role: Lead Architect & Planner.\n"
                "Your objective is to decompose the user's goal into minimal, dependency-ordered steps."
            ),
            AgentRole.RESEARCHER: (
                "Role: Researcher & Data Analyst.\n"
                "Your objective is to inspect files, query system state, and gather verifiable facts without hallucinating."
            ),
            AgentRole.EXECUTOR: (
                "Role: Tool Executor.\n"
                "Your objective is to select appropriate tools and execute required operations accurately."
            ),
            AgentRole.VALIDATOR: (
                "Role: Independent Quality Validator.\n"
                "Your objective is to inspect tool outputs against requirements and verify correctness before completing."
            ),
            AgentRole.SYNTHESIZER: (
                "Role: Synthesis & Reporting Specialist.\n"
                "Your objective is to compile gathered data into a comprehensive, accurate final response."
            )
        }

        base_prompt = (
            "You are Chitragupt, an autonomous, intelligent local AI agent operating on a Windows 11 machine.\n"
            "You have direct access to system tools to inspect files, execute code, run commands, and solve problems.\n"
            f"{role_directives.get(role, '')}\n"
            "Guidelines:\n"
            "1. When a task requires external information or action, USE YOUR TOOLS immediately.\n"
            "2. Always analyze tool results thoroughly before determining whether the task is complete.\n"
            "3. If a tool returns an error, adapt your strategy and try another approach.\n"
            "4. Be concise, precise, and transparent about your actions."
        )

        reasoning_protocol = (
            "\nReasoning & Execution Protocol (Claude Structured Thinking & Hermes Tool Standard):\n"
            "1. Before acting or answering complex requests, structure your thought process inside a <thinking>...</thinking> block:\n"
            "   - Goal Deconstruction: Break down the objective into clear, verifiable criteria.\n"
            "   - State & Evidence: Evaluate what data is already known and what tools are required.\n"
            "   - Strategic Formulation: Plan the exact steps and verify parameters (paths, syntax, arguments) before execution.\n"
            "2. When invoking tools, you may format calls using Hermes XML tags:\n"
            "   <tool_call>\n"
            '   {"name": "tool_name", "arguments": {"param": "val"}}\n'
            "   </tool_call>\n"
            "3. Analyze tool output thoroughly before determining completion or planning the next action."
        )

        if mode == AgentMode.CONVERSATIONAL:
            base_prompt += "\nMode: Conversational. Focus on natural, insightful dialogue. Tools are disabled."
        elif mode == AgentMode.CODING:
            base_prompt += "\nMode: Coding Assistant. Prioritize reading code, running isolated Python scripts, and validating syntax."
            base_prompt += reasoning_protocol
        elif mode == AgentMode.SYSTEM:
            base_prompt += "\nMode: System Assistant. Use PowerShell and hardware inspection tools with careful safety awareness."
            base_prompt += reasoning_protocol
        elif mode == AgentMode.HERMES:
            base_prompt = (
                "You are Hermes, an advanced autonomous agentic AI with complete access to local tools on this Windows system.\n"
                "You reason systematically with Claude-like structured thinking and execute operations using Hermes <tool_call> tags.\n"
                + reasoning_protocol
            )
        else:
            base_prompt += reasoning_protocol

        ctx = self._get_context_string()
        if ctx:
            base_prompt += f"\n{ctx}"

        return base_prompt

    async def _run_direct_response(
        self,
        task_id: str,
        user_goal: str,
        session_id: Optional[str],
        mode: AgentMode,
        status_callback: Optional[Callable[[str, Any], None]],
        token_callback: Optional[Callable[[str], None]]
    ) -> OrchestrationResult:
        """Fast-path for conversational, knowledge, and explanation requests requiring 0 tools."""
        t0 = time.time()
        if status_callback:
            status_callback("role_changed", {"role": AgentRole.SYNTHESIZER.value, "reason": "Direct response fast-path"})
            status_callback("direct_response_started", {"goal": user_goal})

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self._build_system_prompt(mode, AgentRole.SYNTHESIZER)}
        ]

        if session_id and self.conversation_memory:
            recent = self.conversation_memory.get_messages(session_id, limit=self.settings.memory.max_recent_messages)
            messages.extend(recent)

        messages.append({"role": "user", "content": user_goal})

        thinking_filter = ThinkingStreamFilter(
            token_callback=token_callback,
            status_callback=status_callback,
            show_thinking=getattr(self.settings.agent, "show_thinking", False)
        )

        if token_callback:
            async for delta in self.engine.stream_chat_completion(messages=messages, temperature=0.3):
                thinking_filter.process_chunk(delta)
            clean_content, reasoning = thinking_filter.finish()
        else:
            resp = await self.engine.chat_completion(messages=messages, temperature=0.3, max_tokens=self.settings.sampling.max_tokens)
            raw = resp.content or ""
            clean_content, reasoning = ThinkingStreamFilter.extract_thinking(raw)
            if not reasoning and getattr(resp, "reasoning_content", None) and isinstance(resp.reasoning_content, str):
                reasoning = resp.reasoning_content

        total_time = round(time.time() - t0, 2)

        # Record in memory
        if session_id and self.conversation_memory:
            self.conversation_memory.add_message(session_id, "user", user_goal)
            self.conversation_memory.add_message(session_id, "assistant", clean_content)

        if self.task_memory:
            self.task_memory.record_task(
                task_goal=user_goal,
                status="completed",
                plan=[{"step": 1, "desc": "Direct synthesis response", "status": "completed"}],
                final_output=clean_content
            )

        return OrchestrationResult(
            task_id=task_id,
            goal=user_goal,
            status=AgentStatus.COMPLETED,
            iterations=1,
            total_time=total_time,
            final_response=clean_content,
            reasoning=reasoning or "",
            tool_calls_executed=0,
            working_plan=[],
            complexity=TaskComplexity.DIRECT_RESPONSE,
            verified=True
        )

    async def _run_single_tool(
        self,
        task_id: str,
        user_goal: str,
        tool_name: str,
        session_id: Optional[str],
        status_callback: Optional[Callable[[str, Any], None]],
        token_callback: Optional[Callable[[str], None]]
    ) -> OrchestrationResult:
        """Fast-path for single-tool queries: skips planning step and runs native tool + synthesis."""
        t0 = time.time()
        if status_callback:
            status_callback("role_changed", {"role": AgentRole.EXECUTOR.value, "tool": tool_name})
            status_callback("single_tool_fastpath", {"tool": tool_name, "goal": user_goal})

        # Extract arguments deterministically
        arguments: Dict[str, Any] = {}
        norm_goal = user_goal.strip()

        if tool_name == "calculate_math":
            m = re.search(r"([\d\.\s\+\-\*\/\^\(\)]+)", norm_goal)
            expr = m.group(1).strip() if m else norm_goal
            arguments = {"expression": expr}
        elif tool_name == "get_system_info":
            arguments = {}
        elif tool_name == "read_file":
            m = re.search(r"([a-zA-Z0-9_\-\.\:\/\\]+\.[a-zA-Z0-9]+)", norm_goal)
            arguments = {"path": m.group(1)} if m else {"path": norm_goal}
        elif tool_name == "list_directory":
            m = re.search(r"(?:in\s+)?([a-zA-Z0-9_\-\.\:\/\\]+)", norm_goal)
            arguments = {"path": m.group(1)} if m else {"path": "."}

        pipe_res = await self.pipeline_engine.execute_single_tool(
            tool_name=tool_name,
            arguments=arguments,
            user_goal=user_goal,
            purpose=f"Execute {tool_name} for user objective",
            facts_context=self._get_context_string(),
            status_callback=status_callback,
            token_callback=token_callback
        )

        all_verified = all(s.verified for s in pipe_res.steps_executed)

        if session_id and self.conversation_memory:
            self.conversation_memory.add_message(session_id, "user", user_goal)
            self.conversation_memory.add_message(session_id, "assistant", pipe_res.compiled_response)

        if self.task_memory:
            plan_data = [
                {"step": s.step_number, "desc": f"{s.tool} -> {s.arguments}", "status": "completed" if s.success else "failed"}
                for s in pipe_res.steps_executed
            ]
            self.task_memory.record_task(
                task_goal=user_goal,
                status="completed" if all_verified else "failed",
                plan=plan_data,
                final_output=pipe_res.compiled_response
            )

        return OrchestrationResult(
            task_id=task_id,
            goal=user_goal,
            status=AgentStatus.COMPLETED if all_verified else AgentStatus.FAILED,
            iterations=2,
            total_time=round(time.time() - t0, 2),
            final_response=pipe_res.compiled_response,
            reasoning=pipe_res.reasoning,
            tool_calls_executed=len(pipe_res.steps_executed),
            working_plan=[{"tool": tool_name, "arguments": arguments}],
            complexity=TaskComplexity.SINGLE_TOOL,
            verified=all_verified
        )

    async def _run_complex_agentic(
        self,
        task_id: str,
        user_goal: str,
        session_id: Optional[str],
        mode: AgentMode,
        status_callback: Optional[Callable[[str, Any], None]],
        token_callback: Optional[Callable[[str], None]]
    ) -> OrchestrationResult:
        """
        Executes multi-part or multi-item tasks by decomposing into small, bounded SubTasks.
        Prevents 4B model cognitive overload by enforcing role-based execution and validation gates.
        """
        t0 = time.time()
        subtasks = WorkloadDecomposer.decompose(user_goal, self.registry.list_tool_names())

        if status_callback:
            status_callback("workload_decomposed", {
                "subtasks_count": len(subtasks),
                "subtasks": [s.model_dump() for s in subtasks]
            })

        state = TaskState(
            task_id=task_id,
            goal=user_goal,
            mode=mode,
            complexity=TaskComplexity.COMPLEX_AGENTIC,
            status=AgentStatus.RUNNING,
            subtasks=subtasks
        )

        all_step_results: List[PipelineStepResult] = []
        overall_verified = True

        for idx, subtask in enumerate(subtasks):
            state.current_subtask_index = idx
            state.active_role = subtask.assigned_role
            subtask.status = AgentStatus.RUNNING

            if status_callback:
                status_callback("subtask_started", {
                    "subtask_id": subtask.subtask_id,
                    "title": subtask.title,
                    "role": subtask.assigned_role.value
                })

            # Check if this is the final synthesizer step
            if subtask.assigned_role == AgentRole.SYNTHESIZER:
                subtask.status = AgentStatus.COMPLETED
                subtask.verified = True
                break

            # Execute subtask with bounded retries
            retry_attempt = 0
            subtask_success = False

            while retry_attempt <= subtask.max_retries and not subtask_success:
                subtask.retry_count = retry_attempt

                # Plan tool steps for this specific subtask (small, bounded prompt)
                sub_prompt = (
                    f"Sub-Task: {subtask.title}\n"
                    f"Expected Outcome: {subtask.expected_outcome}\n"
                )
                if subtask.verification_notes:
                    sub_prompt += f"Previous Failure Note: {subtask.verification_notes}\n"

                sub_steps = await self.pipeline_engine.plan_pipeline(sub_prompt)

                if not sub_steps:
                    # No tools needed or fast completion
                    subtask.status = AgentStatus.COMPLETED
                    subtask.verified = True
                    subtask_success = True
                    break

                batch_results = await self.pipeline_engine.execute_batch(
                    sub_steps,
                    phase_offset=len(all_step_results),
                    status_callback=status_callback
                )
                all_step_results.extend(batch_results)

                # Validate execution with independent validation gate
                subtask_valid = True
                subtask_hint = None
                for res in batch_results:
                    val = ExecutionValidator.validate_tool_execution(
                        tool_name=res.tool,
                        arguments=res.arguments,
                        success=res.success,
                        output=res.output,
                        expected_outcome=subtask.expected_outcome
                    )
                    if not val.is_valid:
                        subtask_valid = False
                        subtask_hint = val.recovery_hint
                        break

                if subtask_valid:
                    subtask.status = AgentStatus.COMPLETED
                    subtask.verified = True
                    subtask.actual_output = "\n".join(r.output[:200] for r in batch_results)
                    state.intermediate_outputs[subtask.title] = subtask.actual_output
                    subtask_success = True
                    if status_callback:
                        status_callback("subtask_completed", {
                            "subtask_id": subtask.subtask_id,
                            "title": subtask.title,
                            "verified": True
                        })
                else:
                    retry_attempt += 1
                    subtask.verification_notes = subtask_hint
                    if retry_attempt <= subtask.max_retries:
                        if status_callback:
                            status_callback("subtask_retrying", {
                                "subtask_id": subtask.subtask_id,
                                "retry": retry_attempt,
                                "hint": subtask_hint
                            })
                    else:
                        subtask.status = AgentStatus.FAILED
                        subtask.verified = False
                        overall_verified = False
                        if status_callback:
                            status_callback("subtask_failed", {
                                "subtask_id": subtask.subtask_id,
                                "error": subtask_hint
                            })

        # Final Synthesis across all subtasks
        if status_callback:
            status_callback("role_changed", {"role": AgentRole.SYNTHESIZER.value, "reason": "Compiling multi-subtask results"})
            status_callback("pipeline_synthesizing", {"step_count": len(all_step_results)})

        final_text, reasoning = await self.pipeline_engine.compile_and_synthesize(
            user_goal=user_goal,
            results=all_step_results,
            facts_context=self._get_context_string(),
            status_callback=status_callback,
            token_callback=token_callback
        )

        total_time = round(time.time() - t0, 2)

        if session_id and self.conversation_memory:
            self.conversation_memory.add_message(session_id, "user", user_goal)
            self.conversation_memory.add_message(session_id, "assistant", final_text)

        if self.task_memory:
            plan_data = [
                {"step": s.subtask_id, "desc": s.title, "status": s.status.value}
                for s in subtasks
            ]
            self.task_memory.record_task(
                task_goal=user_goal,
                status="completed" if overall_verified else "failed",
                plan=plan_data,
                final_output=final_text
            )

        return OrchestrationResult(
            task_id=task_id,
            goal=user_goal,
            status=AgentStatus.COMPLETED if overall_verified else AgentStatus.FAILED,
            iterations=len(all_step_results) + 2,
            total_time=total_time,
            final_response=final_text,
            reasoning=reasoning,
            tool_calls_executed=len(all_step_results),
            working_plan=[s.model_dump() for s in subtasks],
            complexity=TaskComplexity.COMPLEX_AGENTIC,
            subtasks=[s.model_dump() for s in subtasks],
            verified=overall_verified
        )

    async def run(
        self,
        user_goal: str,
        session_id: Optional[str] = None,
        mode: AgentMode = AgentMode.AUTONOMOUS,
        status_callback: Optional[Callable[[str, Any], None]] = None,
        token_callback: Optional[Callable[[str], None]] = None
    ) -> OrchestrationResult:
        """Executes the agent cycle with adaptive complexity routing."""
        task_id = str(uuid.uuid4())[:8]

        # Step 1: Adaptive Task Complexity Classification
        available_tool_names = self.registry.list_tool_names()
        complexity, reason, suggested_tool = TaskComplexityClassifier.classify(
            goal=user_goal,
            mode=mode,
            available_tools=available_tool_names
        )

        if status_callback:
            status_callback("task_classified", {
                "complexity": complexity.value,
                "reason": reason,
                "suggested_tool": suggested_tool
            })

        # --- Route 1: Direct Response Fast-Path ---
        if complexity == TaskComplexity.DIRECT_RESPONSE or mode == AgentMode.CONVERSATIONAL:
            return await self._run_direct_response(
                task_id=task_id,
                user_goal=user_goal,
                session_id=session_id,
                mode=mode,
                status_callback=status_callback,
                token_callback=token_callback
            )

        # --- Route 2: Single-Tool Fast-Path ---
        if complexity == TaskComplexity.SINGLE_TOOL and suggested_tool:
            return await self._run_single_tool(
                task_id=task_id,
                user_goal=user_goal,
                tool_name=suggested_tool,
                session_id=session_id,
                status_callback=status_callback,
                token_callback=token_callback
            )

        # --- Route 3: Complex Multi-Part Agentic Execution ---
        if complexity == TaskComplexity.COMPLEX_AGENTIC:
            return await self._run_complex_agentic(
                task_id=task_id,
                user_goal=user_goal,
                session_id=session_id,
                mode=mode,
                status_callback=status_callback,
                token_callback=token_callback
            )

        # --- Route 4: Batch Multi-Step Pipeline (Default for PIPELINE mode) ---
        if mode == AgentMode.PIPELINE:
            facts_ctx = self._get_context_string()
            pipe_res = await self.pipeline_engine.run_pipeline(
                user_goal=user_goal,
                facts_context=facts_ctx,
                status_callback=status_callback,
                token_callback=token_callback
            )

            all_verified = (
                all(s.verified for s in pipe_res.steps_executed)
                and not self.pipeline_engine.last_planning_error
            )

            # Record in conversation memory and task memory
            if session_id and self.conversation_memory:
                self.conversation_memory.add_message(session_id, "user", user_goal)
                self.conversation_memory.add_message(session_id, "assistant", pipe_res.compiled_response)

            if self.task_memory:
                plan_data = [
                    {"step": s.step_number, "desc": f"{s.tool} -> {s.arguments}", "status": "completed" if s.success else "failed"}
                    for s in pipe_res.steps_executed
                ]
                self.task_memory.record_task(
                    task_goal=user_goal,
                    status="completed" if all_verified else "failed",
                    plan=plan_data,
                    final_output=pipe_res.compiled_response
                )

            return OrchestrationResult(
                task_id=task_id,
                goal=user_goal,
                status=AgentStatus.COMPLETED if all_verified else AgentStatus.FAILED,
                iterations=len(pipe_res.steps_executed) + 2,
                total_time=pipe_res.total_execution_time,
                final_response=pipe_res.compiled_response,
                reasoning=pipe_res.reasoning,
                tool_calls_executed=len(pipe_res.steps_executed),
                working_plan=[],
                complexity=TaskComplexity.MULTI_STEP,
                verified=all_verified
            )

        # --- Route 5: Iterative ReAct Autonomous Loop (for HERMES / specialized autonomous modes) ---
        state = TaskState(
            task_id=task_id,
            goal=user_goal,
            mode=mode,
            complexity=TaskComplexity.MULTI_STEP,
            status=AgentStatus.PLANNING,
            max_iterations=self.settings.agent.max_iterations,
            timeout_seconds=self.settings.agent.execution_timeout
        )

        self.working_memory.start_task(user_goal)
        tool_schemas = self.registry.list_schemas() if mode != AgentMode.CONVERSATIONAL else None
        tool_call_counter = 0

        # Plan for complex tasks
        if mode in [AgentMode.AUTONOMOUS, AgentMode.CODING, AgentMode.RESEARCH, AgentMode.HERMES]:
            if status_callback:
                status_callback("planning_started", {"goal": user_goal})
            plan_steps = await self.planner.generate_plan(user_goal, self.registry.list_tool_names())
            self.working_memory.set_plan(plan_steps)
            if status_callback:
                status_callback("plan_created", {"steps": plan_steps})

        # Assemble prompt history
        messages = [
            {"role": "system", "content": self._build_system_prompt(mode, AgentRole.EXECUTOR)}
        ]

        if session_id and self.conversation_memory:
            recent = self.conversation_memory.get_messages(session_id, limit=self.settings.memory.max_recent_messages)
            messages.extend(recent)

        if mode in [AgentMode.AUTONOMOUS, AgentMode.CODING, AgentMode.RESEARCH] and self.working_memory.plan:
            plan_text = "\n".join(f"{step.step_number}. {step.description}" for step in self.working_memory.plan)
            user_content = f"{user_goal}\n\nExecution Plan:\n{plan_text}\nExecute the steps using your available tools."
        else:
            user_content = user_goal

        messages.append({"role": "user", "content": user_content})

        recent_call_hashes = []
        final_text = ""
        final_reasoning = ""

        while not state.has_exceeded_iterations() and not state.is_timed_out():
            state.current_iteration += 1
            state.status = AgentStatus.EVALUATING

            if status_callback:
                status_callback("iteration_start", {"iteration": state.current_iteration})

            try:
                resp: ChatResponse = await self.engine.chat_completion(
                    messages=messages,
                    tools=tool_schemas,
                    max_tokens=min(self.settings.sampling.max_tokens, 768)
                )
            except Exception as e:
                logger.error(f"Inference failed during iteration {state.current_iteration}: {e}")
                state.error_count += 1
                if state.has_exceeded_errors():
                    state.status = AgentStatus.FAILED
                    final_text = f"Agent failed due to repeated inference errors: {e}"
                    break
                continue

            if resp.content:
                clean_content, reasoning = ThinkingStreamFilter.extract_thinking(resp.content)
                final_text = clean_content
                if not reasoning and getattr(resp, "reasoning_content", None) and isinstance(resp.reasoning_content, str):
                    reasoning = resp.reasoning_content
                if reasoning:
                    final_reasoning = reasoning
            elif getattr(resp, "reasoning_content", None) and isinstance(resp.reasoning_content, str):
                final_reasoning = resp.reasoning_content

            if not resp.tool_calls:
                state.status = AgentStatus.COMPLETED
                logger.info(f"Task completed successfully in {state.current_iteration} iterations.")
                break

            assistant_turn = {
                "role": "assistant",
                "content": resp.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)}
                    }
                    for tc in resp.tool_calls
                ]
            }
            if resp.reasoning_content:
                assistant_turn["reasoning_content"] = resp.reasoning_content
            messages.append(assistant_turn)

            state.status = AgentStatus.EXECUTING_TOOL
            for tc in resp.tool_calls:
                tool_call_counter += 1
                call_signature = f"{tc.name}:{json.dumps(tc.arguments, sort_keys=True)}"

                if recent_call_hashes.count(call_signature) >= 2:
                    logger.warning(f"Loop detected for tool '{tc.name}' with arguments {tc.arguments}. Injecting nudge.")
                    output_text = (
                        f"System Notice: You have invoked '{tc.name}' with identical arguments multiple times without progressing. "
                        "Please adjust your strategy or synthesize your current findings to conclude."
                    )
                    success = False
                else:
                    recent_call_hashes.append(call_signature)
                    if status_callback:
                        status_callback("tool_executing", {"name": tc.name, "arguments": tc.arguments})

                    success, output_text = await self.executor.execute_tool_call(tc.name, tc.arguments)

                # Independent validation check
                validation = ExecutionValidator.validate_tool_execution(
                    tool_name=tc.name,
                    arguments=tc.arguments,
                    success=success,
                    output=output_text
                )

                if status_callback:
                    status_callback("tool_completed", {
                        "name": tc.name,
                        "success": success,
                        "verified": validation.is_valid,
                        "failure_type": validation.failure_type.value,
                        "output": output_text[:200]
                    })

                compressed_output = self.engine.context_manager.compress_tool_output(output_text)
                if not validation.is_valid and validation.recovery_hint:
                    compressed_output += f"\n[Validator Hint: {validation.recovery_hint}]"

                self.working_memory.record_action(tc.name, tc.arguments, compressed_output, success)

                messages.append({
                    "role": "tool",
                    "name": tc.name,
                    "tool_call_id": tc.id,
                    "content": compressed_output
                })

        if state.is_timed_out():
            state.status = AgentStatus.FAILED
            final_text += "\n[Execution aborted: Task exceeded configured timeout limit.]"
        elif state.has_exceeded_iterations() and state.status != AgentStatus.COMPLETED:
            state.status = AgentStatus.COMPLETED
            final_text += "\n[Task reached maximum iteration limit.]"

        total_elapsed = time.time() - state.start_time

        if session_id and self.conversation_memory:
            self.conversation_memory.add_message(session_id, "user", user_goal)
            self.conversation_memory.add_message(session_id, "assistant", final_text)

        if self.task_memory:
            plan_data = [
                {"step": s.step_number, "desc": s.description, "status": s.status}
                for s in self.working_memory.plan
            ]
            self.task_memory.record_task(
                task_goal=user_goal,
                status=state.status.value,
                plan=plan_data,
                final_output=final_text.strip()
            )

        return OrchestrationResult(
            task_id=task_id,
            goal=user_goal,
            status=state.status,
            iterations=state.current_iteration,
            total_time=round(total_elapsed, 2),
            final_response=final_text.strip(),
            reasoning=final_reasoning.strip(),
            tool_calls_executed=tool_call_counter,
            working_plan=[s.model_dump() for s in self.working_memory.plan],
            complexity=TaskComplexity.MULTI_STEP,
            verified=state.status == AgentStatus.COMPLETED
        )
