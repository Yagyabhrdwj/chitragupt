import logging
from typing import List, Optional
from inference.engine import InferenceEngine

logger = logging.getLogger("chitragupt.planner")


class TaskPlanner:
    """Generates structured step-by-step execution plans for complex tasks."""

    def __init__(self, engine: InferenceEngine):
        self.engine = engine

    async def generate_plan(self, task_goal: str, available_tools: List[str]) -> List[str]:
        """Queries the model to produce a numbered execution plan for the goal."""
        prompt = (
            f"You are the planner component of an autonomous AI agent.\n"
            f"Analyze the following user objective and generate a minimal, focused step-by-step plan (3 to 6 steps).\n"
            f"Objective: {task_goal}\n"
            f"Available Tools: {', '.join(available_tools)}\n\n"
            f"Format your response as a numbered list only, e.g.:\n"
            f"1. Explore directory\n"
            f"2. Inspect target files\n"
            f"3. Generate final report\n"
            f"Do not include conversational preamble."
        )

        messages = [
            {"role": "system", "content": "You are a concise task planner. Output numbered steps only."},
            {"role": "user", "content": prompt}
        ]

        try:
            resp = await self.engine.chat_completion(messages, temperature=0.1, max_tokens=300)
            lines = [line.strip() for line in resp.content.splitlines() if line.strip()]
            steps = []
            for line in lines:
                if line[0].isdigit() and ("." in line[:3] or ")" in line[:3]):
                    clean = line.lstrip("0123456789.) ").strip()
                    if clean:
                        steps.append(clean)
            
            if not steps:
                # Fallback default plan
                steps = [
                    f"Analyze requirements for: {task_goal}",
                    "Execute necessary tools and collect results",
                    "Synthesize findings and provide final answer"
                ]
            logger.info(f"Generated plan with {len(steps)} steps for goal: {task_goal}")
            return steps
        except Exception as e:
            logger.warning(f"Error generating plan: {e}. Using fallback default plan.")
            return [
                "Execute tool actions for task objective",
                "Evaluate observations and finalize response"
            ]

