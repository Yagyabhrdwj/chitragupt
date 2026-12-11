import inspect
import json
import logging
from typing import Dict, Any, Callable, List, Optional
from pydantic import BaseModel, create_model

from security.permissions import PermissionLevel

logger = logging.getLogger("chitragupt.tools")


class BaseTool:
    """Standard base class for all Chitragupt agent tools."""

    def __init__(
        self,
        name: str,
        description: str,
        func: Callable[..., Any],
        permission_level: PermissionLevel = PermissionLevel.SAFE,
        timeout: int = 120
    ):
        self.name = name
        self.description = description
        self.func = func
        self.permission_level = permission_level
        self.timeout = timeout
        self.schema = self._generate_schema()

    def _generate_schema(self) -> Dict[str, Any]:
        """Automatically derive OpenAI/Qwen function calling schema from python function signature."""
        sig = inspect.signature(self.func)
        properties = {}
        required = []

        type_mapping = {
            str: "string",
            int: "integer",
            float: "number",
            bool: "boolean",
            list: "array",
            dict: "object",
        }

        for param_name, param in sig.parameters.items():
            if param_name in ["self", "cls"]:
                continue
            
            p_type = type_mapping.get(param.annotation, "string")
            param_def: Dict[str, Any] = {"type": p_type}

            # Extract docstring or param description if available
            param_def["description"] = f"Parameter {param_name}"

            if param.default is inspect.Parameter.empty:
                required.append(param_name)
            else:
                param_def["default"] = param.default

            properties[param_name] = param_def

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required
                }
            }
        }

    async def execute(self, **kwargs) -> Any:
        """Executes the tool function."""
        if inspect.iscoroutinefunction(self.func):
            return await self.func(**kwargs)
        else:
            return self.func(**kwargs)


class ToolRegistry:
    """Registry maintaining active agent tools."""

    def __init__(self):
        self._tools: Dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        self._tools[tool.name] = tool
        logger.debug(f"Registered tool: {tool.name}")

    def get(self, name: str) -> Optional[BaseTool]:
        return self._tools.get(name)

    def list_schemas(self) -> List[Dict[str, Any]]:
        """Return the function definitions in OpenAI format for the model prompt."""
        return [tool.schema for tool in self._tools.values()]

    def list_tool_names(self) -> List[str]:
        return list(self._tools.keys())

