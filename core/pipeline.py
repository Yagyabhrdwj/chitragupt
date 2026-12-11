import json
import time
import re
import logging
from typing import List, Dict, Any, Optional, Callable, AsyncGenerator, Tuple
from pydantic import BaseModel, Field

from inference.engine import InferenceEngine, ChatResponse, ToolCall
from inference.thinking_filter import ThinkingStreamFilter
from core.executor import ToolExecutor
from core.validator import ExecutionValidator, ValidationResult, ExecutionFailureType
from tools.registry import ToolRegistry
from config.loader import get_settings

logger = logging.getLogger("chitragupt.pipeline")


class PipelineStep(BaseModel):
    tool: str
    arguments: Dict[str, Any] = Field(default_factory=dict)
    purpose: str = ""


class PipelineStepResult(BaseModel):
    step_number: int
    tool: str
    arguments: Dict[str, Any]
    success: bool
    output: str
    elapsed_sec: float
    verified: bool = True
    failure_type: Optional[str] = None
    recovery_hint: Optional[str] = None


class PipelineResult(BaseModel):
    goal: str
    steps_executed: List[PipelineStepResult]
    total_execution_time: float
    compiled_response: str
    reasoning: str = ""


class PipelineEngine:
    """
    Executes tasks using an Adaptive Multi-Phase Pipeline:
    Phase 1: Generate initial batch of exploratory/data-gathering tools (1 fast LLM call)
    Phase 2: Native batch execution in Python (0 LLM round-trips, machine speed)
    Intermediate Check: In multi-task projects, checks intermediate data and executes
                        subsequent tool batches (e.g. writing files, running tests) if required.
    Final Stage: Synthesis & live token streaming directly to the terminal.
    """

    def __init__(self, engine: InferenceEngine, registry: ToolRegistry, executor: ToolExecutor):
        self.engine = engine
        self.registry = registry
        self.executor = executor
        self.settings = get_settings()
        self._cached_tool_docs_str: Optional[str] = None
        self._plan_cache: Dict[str, List[PipelineStep]] = {}
        self.last_planning_error: Optional[str] = None

    def _format_tool_docs(self) -> str:
        """Formats active tool names, parameters, and descriptions with in-memory caching."""
        if self._cached_tool_docs_str is not None:
            return self._cached_tool_docs_str

        tool_docs = []
        for name in self.registry.list_tool_names():
            t = self.registry.get(name)
            if t:
                params = t.schema.get("function", {}).get("parameters", {}).get("properties", {})
                required = t.schema.get("function", {}).get("parameters", {}).get("required", [])
                param_strs = []
                for p_name, p_info in params.items():
                    req_mark = "*" if p_name in required else ""
                    param_strs.append(f"{p_name}{req_mark}: {p_info.get('type', 'any')}")
                params_formatted = f"({', '.join(param_strs)})" if param_strs else "()"
                tool_docs.append(f"- {t.name}{params_formatted}: {t.description}")

        self._cached_tool_docs_str = "\n".join(tool_docs)
        return self._cached_tool_docs_str

    def _parse_json_steps(self, raw: str) -> List[PipelineStep]:
        """
        Extracts executable pipeline tool steps supporting:
        1. Hermes Agent XML format: <tool_call>{"name": "...", "arguments": {...}}</tool_call>
        2. Standard JSON arrays: [{"tool": "...", "arguments": {...}}]
        3. Single JSON objects: {"tool": "...", "arguments": {...}}
        4. Markdown fenced blocks with Claude-like <thinking>...</thinking> prefixes
        """
        if not raw:
            return []

        steps: List[PipelineStep] = []

        # 1. Hermes XML <tool_call> parser (robust against surrounding thinking or text)
        if "<tool_call>" in raw:
            matches = re.findall(r"<tool_call>([\s\S]*?)(?:</tool_call>|$)", raw)
            for m in matches:
                block = m.strip()
                if not block:
                    continue
                try:
                    data = json.loads(block)
                except json.JSONDecodeError:
                    s_idx = block.find("{")
                    e_idx = block.rfind("}")
                    if s_idx != -1 and e_idx != -1 and e_idx > s_idx:
                        try:
                            data = json.loads(block[s_idx : e_idx + 1])
                        except Exception:
                            continue
                    else:
                        continue

                if isinstance(data, dict):
                    tool_name = data.get("name") or data.get("tool")
                    args = data.get("arguments", data.get("args", data.get("parameters", {})))
                    purpose = data.get("purpose", "")
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except Exception:
                            args = {"raw_arguments": args}
                    if tool_name:
                        steps.append(PipelineStep(tool=tool_name, arguments=args, purpose=purpose))

            if steps:
                return steps

        # 2. Extract after removing any <thinking>...</thinking> or <thought>...</thought> blocks
        cleaned = re.sub(r"<(?:think|thinking|thought)>[\s\S]*?</(?:think|thinking|thought)>", "", raw, flags=re.IGNORECASE).strip()
        if not cleaned:
            cleaned = raw

        # Strip markdown fences if present
        fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned)
        if fence_match:
            cleaned = fence_match.group(1).strip()
        elif cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            cleaned = "\n".join(lines).strip()

        # Extract array from [ to ] or object from { to }
        data = None
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            start_idx = cleaned.find("[")
            end_idx = cleaned.rfind("]")
            if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
                try:
                    data = json.loads(cleaned[start_idx : end_idx + 1])
                except Exception:
                    pass

            if data is None:
                start_obj = cleaned.find("{")
                end_obj = cleaned.rfind("}")
                if start_obj != -1 and end_obj != -1 and end_obj > start_obj:
                    try:
                        obj = json.loads(cleaned[start_obj : end_obj + 1])
                        if isinstance(obj, dict):
                            data = [obj]
                    except Exception:
                        pass

        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    tool_name = item.get("tool") or item.get("name")
                    args = item.get("arguments", item.get("args", item.get("parameters", {})))
                    purpose = item.get("purpose", "")
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except Exception:
                            args = {"raw_arguments": args}
                    if tool_name:
                        steps.append(PipelineStep(
                            tool=tool_name,
                            arguments=args,
                            purpose=purpose
                        ))
            return steps
        elif isinstance(data, dict):
            tool_name = data.get("tool") or data.get("name")
            args = data.get("arguments", data.get("args", data.get("parameters", {})))
            purpose = data.get("purpose", "")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {"raw_arguments": args}
            if tool_name:
                return [PipelineStep(tool=tool_name, arguments=args, purpose=purpose)]

        return []

    def _extract_steps_from_response(self, resp: ChatResponse) -> List[PipelineStep]:
        """Extracts PipelineStep objects from native OpenAI tool_calls or XML/JSON text."""
        tool_calls = getattr(resp, "tool_calls", None)
        if isinstance(tool_calls, (list, tuple)) and tool_calls:
            steps = [
                PipelineStep(tool=tc.name, arguments=tc.arguments or {})
                for tc in tool_calls
                if isinstance(getattr(tc, "name", None), str) and tc.name
            ]
            if steps:
                return steps

        raw = (resp.content or "").strip()
        if not raw and getattr(resp, "reasoning_content", None):
            raw = resp.reasoning_content.strip()

        logger.info(f"Pipeline planner raw output ({len(raw)} chars): {raw[:200]}")
        return self._parse_json_steps(raw)

    async def plan_pipeline(
        self,
        user_goal: str,
        status_callback: Optional[Callable[[str, Any], None]] = None
    ) -> List[PipelineStep]:
        """Phase 1: Creates an initial structured pipeline using concise Hermes tool calling."""
        self.last_planning_error = None
        norm_key = user_goal.strip().lower()

        # 1. Fast parametric matchers (only if the tool is registered in this environment)
        if self.registry.get("calculate_math"):
            math_match = re.match(r"^(?:what\s+is|calculate|evaluate)\s+([\d\.\s\+\-\*\/\^\(\)]+)$", norm_key)
            if math_match:
                expr = math_match.group(1).strip()
                if any(op in expr for op in ["+", "-", "*", "/", "^"]):
                    return [PipelineStep(tool="calculate_math", arguments={"expression": expr}, purpose="Calculate arithmetic expression")]

        if self.registry.get("get_system_info") and norm_key in ["get_system_info", "get system info", "system status", "hardware status", "check ram", "check gpu"]:
            return [PipelineStep(tool="get_system_info", arguments={}, purpose="Inspect system hardware")]

        # 2. Plan Cache lookup
        if norm_key in self._plan_cache:
            logger.debug(f"Plan cache hit for goal: {user_goal[:50]}")
            return [s.model_copy() for s in self._plan_cache[norm_key]]

        # 3. Dynamic Planning (concise by default so CPU/RAM PCs stay fast)
        tools_str = self._format_tool_docs()
        show_thinking = getattr(self.settings.agent, "show_thinking", False)

        thinking_guidance = (
            "First reason briefly inside <thinking>...</thinking> about which tools and parameters are needed.\n\n"
            if show_thinking
            else "Do NOT write lengthy explanations or <thinking> monologues. Emit tool calls immediately.\n\n"
        )

        system_prompt = (
            "You are Chitragupt, an autonomous local AI planner.\n"
            "Select the minimal INITIAL tool calls required for the user goal.\n"
            f"{thinking_guidance}"
            "ACTION PROTOCOL:\n"
            "Emit tool calls using Hermes <tool_call> tags or a JSON array:\n"
            "<tool_call>\n"
            '{"name": "tool_name", "arguments": {"param1": "val1"}}\n'
            "</tool_call>\n\n"
            "If no tools are required, output [] only."
        )

        no_think_suffix = "" if show_thinking else "\n/no_think"
        user_prompt = (
            f"Available Tools (* = required parameter):\n{tools_str}\n\n"
            f"User Goal: {user_goal}\n\n"
            f"Output your tool call(s) (or [] if none needed):{no_think_suffix}"
        )

        try:
            resp = await self.engine.chat_completion(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.1,
                max_tokens=512
            )
            steps = self._extract_steps_from_response(resp)
            logger.info(f"Planned initial pipeline with {len(steps)} steps for goal: {user_goal[:60]}")
            if steps:
                if len(self._plan_cache) >= 128:
                    self._plan_cache.pop(next(iter(self._plan_cache)))
                self._plan_cache[norm_key] = [s.model_copy() for s in steps]
            return steps
        except Exception as e:
            err_msg = str(e) or type(e).__name__
            self.last_planning_error = f"Phase 1 planning failed: {err_msg}"
            logger.warning(f"Pipeline planning failed ({err_msg}), falling back to direct synthesis.")
            if status_callback:
                status_callback("pipeline_planning_error", {"phase": 1, "error": err_msg})

        return []

    async def plan_next_phase(
        self,
        user_goal: str,
        executed_steps: List[PipelineStepResult],
        phase: int,
        status_callback: Optional[Callable[[str, Any], None]] = None
    ) -> List[PipelineStep]:
        """
        Intermediate multi-task coordinator:
        Inspects results of previous tools and determines if a follow-up batch of tools is required.
        """
        tools_str = self._format_tool_docs()

        obs_lines = []
        failed_steps = []
        for r in executed_steps:
            short_out = r.output.strip().replace("\n", " ")
            if len(short_out) > 300:
                short_out = short_out[:300] + "..."
            status_tag = "VERIFIED" if r.verified else f"FAILED ({r.failure_type})"
            hint_tag = f" [Hint: {r.recovery_hint}]" if r.recovery_hint else ""
            obs_lines.append(f"- Step {r.step_number} [{r.tool}]: {status_tag} -> {short_out}{hint_tag}")
            if not r.verified:
                failed_steps.append(r)
        obs_summary = "\n".join(obs_lines)

        failure_alert = ""
        if failed_steps:
            failure_alert = (
                "\n\nCRITICAL ATTENTION: Some previous steps FAILED verification:\n" +
                "\n".join(f"- Step {f.step_number} [{f.tool}]: {f.failure_type}. Hint: {f.recovery_hint}" for f in failed_steps) +
                "\nGenerate a corrected tool call to complete the failed step."
            )

        show_thinking = getattr(self.settings.agent, "show_thinking", False)
        thinking_guidance = (
            "Briefly evaluate progress in <thinking>...</thinking> first.\n\n"
            if show_thinking
            else "Do NOT write lengthy explanations or <thinking> monologues.\n\n"
        )

        system_prompt = (
            "You are Chitragupt, an autonomous local AI coordinator.\n"
            "Review the user goal and previous tool results.\n"
            f"{thinking_guidance}"
            "ACTION PROTOCOL:\n"
            "If further tools are needed, emit Hermes <tool_call> tags or a JSON array:\n"
            "<tool_call>\n"
            '{"name": "tool_name", "arguments": {"param": "val"}}\n'
            "</tool_call>\n\n"
            "If all operations are finished and ready for final synthesis, output [] only."
        )

        no_think_suffix = "" if show_thinking else "\n/no_think"
        user_prompt = (
            f"User Goal: {user_goal}\n\n"
            f"Completed Tool Results:\n{obs_summary}{failure_alert}\n\n"
            f"Available Tools (* = required parameter):\n{tools_str}\n\n"
            f"Emit follow-up <tool_call> tags if actions remain, or [] to finish:{no_think_suffix}"
        )

        try:
            resp = await self.engine.chat_completion(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.1,
                max_tokens=512
            )
            steps = self._extract_steps_from_response(resp)
            if steps:
                logger.info(f"Phase {phase} intermediate planner scheduled {len(steps)} additional tool action(s).")
                return steps
        except Exception as e:
            err_msg = str(e) or type(e).__name__
            logger.warning(f"Intermediate phase {phase} planning check failed ({err_msg}), proceeding to synthesis.")
            if status_callback:
                status_callback("pipeline_planning_error", {"phase": phase, "error": err_msg})

        return []

    async def execute_batch(
        self,
        steps: List[PipelineStep],
        phase_offset: int = 0,
        status_callback: Optional[Callable[[str, Any], None]] = None
    ) -> List[PipelineStepResult]:
        """Stage 2: Executes all pipeline steps in batch natively without querying LLM."""
        results: List[PipelineStepResult] = []

        for i, step in enumerate(steps, phase_offset + 1):
            if status_callback:
                status_callback("pipeline_step_executing", {
                    "step": i,
                    "total": phase_offset + len(steps),
                    "tool": step.tool,
                    "purpose": step.purpose
                })

            t0 = time.time()
            success, output = await self.executor.execute_tool_call(step.tool, step.arguments)
            elapsed = time.time() - t0

            # Independent validation check
            validation = ExecutionValidator.validate_tool_execution(
                tool_name=step.tool,
                arguments=step.arguments,
                success=success,
                output=output,
                expected_outcome=step.purpose
            )

            # Truncate very large tool outputs safely for the synthesis prompt
            compressed = self.engine.context_manager.compress_tool_output(output, max_chars=4000)

            step_res = PipelineStepResult(
                step_number=i,
                tool=step.tool,
                arguments=step.arguments,
                success=success,
                output=compressed,
                elapsed_sec=round(elapsed, 3),
                verified=validation.is_valid,
                failure_type=validation.failure_type.value,
                recovery_hint=validation.recovery_hint
            )
            results.append(step_res)

            if status_callback:
                status_callback("pipeline_step_completed", {
                    "step": i,
                    "tool": step.tool,
                    "success": success,
                    "verified": validation.is_valid,
                    "failure_type": validation.failure_type.value,
                    "output_preview": compressed[:120]
                })

        return results

    async def compile_and_synthesize(
        self,
        user_goal: str,
        results: List[PipelineStepResult],
        facts_context: str = "",
        status_callback: Optional[Callable[[str, Any], None]] = None,
        token_callback: Optional[Callable[[str], None]] = None
    ) -> Tuple[str, str]:
        """Stage 3: Compiles all observations into a comprehensive final answer, streaming tokens live."""
        observations_block = []
        for r in results:
            status_tag = "VERIFIED SUCCESS" if r.verified else f"FAILED ({r.failure_type})"
            observations_block.append(
                f"### [Step {r.step_number}: {r.tool} - {status_tag}]\n"
                f"Arguments: {json.dumps(r.arguments)}\n"
                f"Result:\n{r.output}\n"
            )

        if observations_block:
            obs_text = "\n".join(observations_block)
        elif self.last_planning_error:
            obs_text = f"PLANNING ERROR: {self.last_planning_error}. Tools could not be planned or executed."
        else:
            obs_text = "No tools were required."

        system_prompt = (
            "You are Chitragupt, an expert AI assistant and senior engineer operating on a local Windows 11 machine.\n"
            "Your task is to analyze the gathered pipeline data and compile a comprehensive, precise, and truthful response to the user's objective.\n"
            "Answer all questions based strictly on the observed data. Format with clear headings and markdown.\n"
            "CRITICAL TRUTHFULNESS: If any tool execution failed, truthfully state what failed. NEVER claim a file was saved or generated if the tool execution failed."
        )
        if facts_context:
            system_prompt += f"\n{facts_context}"

        user_content = (
            f"User Objective:\n{user_goal}\n\n"
            f"Collected System & Tool Data:\n{obs_text}\n\n"
            "Please compile the final comprehensive response to the objective:"
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}
        ]

        thinking_filter = ThinkingStreamFilter(
            token_callback=token_callback,
            status_callback=status_callback,
            show_thinking=getattr(self.settings.agent, "show_thinking", False)
        )

        if token_callback:
            async for delta in self.engine.stream_chat_completion(messages=messages, temperature=0.2):
                thinking_filter.process_chunk(delta)
            clean_content, reasoning = thinking_filter.finish()
            return clean_content, reasoning
        else:
            resp = await self.engine.chat_completion(
                messages=messages,
                temperature=0.2,
                max_tokens=self.settings.sampling.max_tokens
            )
            raw = resp.content or ""
            clean_content, reasoning = ThinkingStreamFilter.extract_thinking(raw)
            if not reasoning and getattr(resp, "reasoning_content", None) and isinstance(resp.reasoning_content, str):
                reasoning = resp.reasoning_content
            return clean_content, reasoning or ""

    async def execute_single_tool(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        user_goal: str,
        purpose: str = "",
        facts_context: str = "",
        status_callback: Optional[Callable[[str, Any], None]] = None,
        token_callback: Optional[Callable[[str], None]] = None
    ) -> PipelineResult:
        """Executes a single tool directly with 0 planning overhead and streams final synthesis."""
        t_start = time.time()
        step = PipelineStep(tool=tool_name, arguments=arguments, purpose=purpose)
        if status_callback:
            status_callback("single_tool_executing", {"tool": tool_name, "arguments": arguments})

        results = await self.execute_batch([step], phase_offset=0, status_callback=status_callback)

        if status_callback:
            status_callback("pipeline_synthesizing", {"step_count": 1})

        final_text, reasoning = await self.compile_and_synthesize(
            user_goal=user_goal,
            results=results,
            facts_context=facts_context,
            status_callback=status_callback,
            token_callback=token_callback
        )
        return PipelineResult(
            goal=user_goal,
            steps_executed=results,
            total_execution_time=round(time.time() - t_start, 2),
            compiled_response=final_text,
            reasoning=reasoning
        )

    async def run_pipeline(
        self,
        user_goal: str,
        facts_context: str = "",
        status_callback: Optional[Callable[[str, Any], None]] = None,
        token_callback: Optional[Callable[[str], None]] = None
    ) -> PipelineResult:
        """
        Runs the complete Adaptive Multi-Phase Pipeline:
        Phase 1: Initial Batch Plan -> Native Batch Run
        Phase 2+: Intermediate Check & Follow-Up Batch Runs if required
        Final Stage: Fast Compilation & Synthesis with live token streaming.
        """
        t_start = time.time()
        all_results: List[PipelineStepResult] = []
        max_phases = getattr(self.settings.agent, "max_pipeline_phases", 3)

        current_phase = 1

        # Phase 1: Plan
        if status_callback:
            status_callback("pipeline_phase_started", {"phase": 1, "max_phases": max_phases, "goal": user_goal})
        steps = await self.plan_pipeline(user_goal, status_callback=status_callback)

        while steps and current_phase <= max_phases:
            if status_callback:
                status_callback("pipeline_plan_created", {
                    "steps": [s.model_dump() for s in steps],
                    "phase": current_phase,
                    "max_phases": max_phases
                })
                status_callback("pipeline_execution_start", {
                    "step_count": len(steps),
                    "phase": current_phase
                })

            # Execute batch natively in Python (0 LLM round-trips)
            phase_results = await self.execute_batch(
                steps,
                phase_offset=len(all_results),
                status_callback=status_callback
            )
            all_results.extend(phase_results)

            # Check if multi-task project needs intermediate follow-up tools
            if current_phase < max_phases:
                if status_callback:
                    status_callback("pipeline_evaluating_next_phase", {
                        "current_phase": current_phase,
                        "completed_steps": len(all_results)
                    })
                next_steps = await self.plan_next_phase(
                    user_goal,
                    all_results,
                    phase=current_phase + 1,
                    status_callback=status_callback,
                )
                if next_steps:
                    steps = next_steps
                    current_phase += 1
                    if status_callback:
                        status_callback("pipeline_phase_started", {"phase": current_phase, "max_phases": max_phases})
                else:
                    break
            else:
                break

        # Final Synthesis and Live Token Streaming
        if status_callback:
            status_callback("pipeline_synthesizing", {"step_count": len(all_results)})
        final_text, reasoning = await self.compile_and_synthesize(
            user_goal=user_goal,
            results=all_results,
            facts_context=facts_context,
            status_callback=status_callback,
            token_callback=token_callback
        )

        total_time = round(time.time() - t_start, 2)
        return PipelineResult(
            goal=user_goal,
            steps_executed=all_results,
            total_execution_time=total_time,
            compiled_response=final_text,
            reasoning=reasoning
        )
