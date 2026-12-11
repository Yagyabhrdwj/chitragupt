import ast
import json
import math
import operator
import logging
from typing import Dict, Any, Optional
from tools.registry import BaseTool
from security.permissions import PermissionLevel
from inference.resource_manager import ResourceManager

logger = logging.getLogger("chitragupt.document_tool")

# Safe math operators for AST evaluation
SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

SAFE_FUNCS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "exp": math.exp,
    "ceil": math.ceil,
    "floor": math.floor,
}


def _safe_eval(node):
    if isinstance(node, ast.Constant):
        return node.value
    elif isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type in SAFE_OPS:
            return SAFE_OPS[op_type](_safe_eval(node.left), _safe_eval(node.right))
    elif isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type in SAFE_OPS:
            return SAFE_OPS[op_type](_safe_eval(node.operand))
    elif isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id in SAFE_FUNCS:
            args = [_safe_eval(a) for a in node.args]
            return SAFE_FUNCS[node.func.id](*args)
    raise ValueError(f"Unsupported math operation: {ast.dump(node)}")


class UtilityTools:
    def __init__(self):
        self.res_mgr = ResourceManager()

    def calculate_math(self, expression: str) -> str:
        """Safely evaluates an algebraic or arithmetic expression without dangerous eval."""
        try:
            tree = ast.parse(expression, mode="eval")
            result = _safe_eval(tree.body)
            return f"Result: {result}"
        except Exception as e:
            return f"Math Evaluation Error for '{expression}': {e}"

    def process_json(self, json_string: str, query_key: str = "") -> str:
        """Parses a JSON string, validates syntax, and extracts a specified key if requested."""
        try:
            data = json.loads(json_string)
            if query_key:
                # Support simple dot navigation e.g. "a.b"
                parts = query_key.split(".")
                cur = data
                for p in parts:
                    if isinstance(cur, dict) and p in cur:
                        cur = cur[p]
                    elif isinstance(cur, list) and p.isdigit() and int(p) < len(cur):
                        cur = cur[int(p)]
                    else:
                        return f"Key '{query_key}' not found in JSON."
                return json.dumps(cur, indent=2)
            return json.dumps(data, indent=2)
        except Exception as e:
            return f"JSON Processing Error: {e}"

    def get_system_info(self) -> str:
        """Retrieves real-time CPU, RAM, and NVIDIA GPU status."""
        cpu = self.res_mgr.get_cpu_info()
        ram = self.res_mgr.get_ram_info()
        gpu = self.res_mgr.get_gpu_info()

        info = [
            "=== SYSTEM HARDWARE STATUS ===",
            f"CPU: {cpu['logical_cores']} logical threads ({cpu['physical_cores']} physical cores) | Load: {cpu['cpu_percent']}%",
            f"RAM: Total: {ram['total_gb']} GB | Available: {ram['available_gb']} GB | Used: {ram['used_gb']} GB ({ram['percent']}%)",
        ]
        if gpu:
            info.append(
                f"GPU: {gpu['name']} | VRAM Total: {gpu['total_vram_mb']} MB | Free: {gpu['free_vram_mb']} MB | "
                f"Used: {gpu['used_vram_mb']} MB | Temp: {gpu['temperature_c']}°C | GPU Util: {gpu['gpu_utilization_pct']}%"
            )
        else:
            info.append("GPU: Dedicated GPU monitoring not active or not present.")

        return "\n".join(info)

    def get_task_history(self, limit: int = 5) -> str:
        """Retrieves recent autonomous tasks, objectives, and outcomes across previous sessions."""
        from memory.task_memory import TaskMemory
        tm = TaskMemory()
        tasks = tm.list_recent_tasks(limit=limit)
        if not tasks:
            return "No previous tasks found in task history."
        lines = ["=== RECENT TASK HISTORY ==="]
        for t in tasks:
            lines.append(f"Task #{t['id']} [{t['status'].upper()}] Goal: {t['task_goal']}")
            if t.get("final_output"):
                lines.append(f"  Result summary: {t['final_output'][:150]}...")
        return "\n".join(lines)


def register_utility_tools(registry):
    ut = UtilityTools()
    registry.register(BaseTool(
        name="calculate_math",
        description="Performs safe mathematical calculations (+, -, *, /, **, sqrt, sin, cos, abs, etc.).",
        func=ut.calculate_math,
        permission_level=PermissionLevel.SAFE
    ))
    registry.register(BaseTool(
        name="process_json",
        description="Parses, formats, or extracts fields from a JSON string.",
        func=ut.process_json,
        permission_level=PermissionLevel.SAFE
    ))
    registry.register(BaseTool(
        name="get_system_info",
        description="Retrieves live system hardware metrics (CPU load, RAM usage, GPU VRAM & temperature).",
        func=ut.get_system_info,
        permission_level=PermissionLevel.SAFE
    ))
    registry.register(BaseTool(
        name="get_task_history",
        description="Retrieves past autonomous tasks, goals, and outcomes from previous runs.",
        func=ut.get_task_history,
        permission_level=PermissionLevel.SAFE
    ))

