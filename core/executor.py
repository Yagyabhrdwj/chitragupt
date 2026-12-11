import asyncio
import logging
from typing import Dict, Any, Tuple, Optional
from tools.registry import ToolRegistry, BaseTool
from security.permissions import PermissionManager, PermissionLevel
from security.audit import AuditLogger
from config.loader import get_settings

logger = logging.getLogger("chitragupt.executor")


class ToolExecutor:
    """Validates tool arguments, checks permissions, and executes tool actions."""

    def __init__(
        self,
        registry: ToolRegistry,
        perm_manager: Optional[PermissionManager] = None,
        audit_logger: Optional[AuditLogger] = None
    ):
        self.registry = registry
        settings = get_settings()
        self.perm_manager = perm_manager or PermissionManager(settings.security.confirm_destructive)
        self.audit_logger = audit_logger or AuditLogger(settings.logging.audit_file)

    async def execute_tool_call(
        self,
        tool_name: str,
        arguments: Dict[str, Any]
    ) -> Tuple[bool, str]:
        """
        Validates and executes a tool call.
        Returns (success: bool, output: str).
        """
        tool = self.registry.get(tool_name)
        if not tool:
            err_msg = f"Tool '{tool_name}' not found. Available tools: {self.registry.list_tool_names()}"
            logger.warning(err_msg)
            self.audit_logger.log_event("TOOL_CALL", tool_name, arguments, "FAILED_NOT_FOUND", err_msg)
            return False, err_msg

        # Check permissions
        desc = f"Execute {tool_name} with args {arguments}"
        target_path = arguments.get("path") or arguments.get("file_path")
        allowed = self.perm_manager.check_permission(tool_name, tool.permission_level, desc, target_path)
        if not allowed:
            err_msg = f"Permission denied by user policy for tool '{tool_name}'"
            self.audit_logger.log_event("TOOL_CALL", tool_name, arguments, "DENIED", err_msg)
            return False, err_msg

        logger.info(f"Executing tool '{tool_name}' with arguments: {arguments}")
        try:
            # Enforce tool-level execution timeout
            res = await asyncio.wait_for(tool.execute(**arguments), timeout=tool.timeout)
            output_str = str(res)
            self.audit_logger.log_event("TOOL_CALL", tool_name, arguments, "SUCCESS", f"Output len: {len(output_str)}")
            return True, output_str
        except asyncio.TimeoutError:
            err_msg = f"Execution of tool '{tool_name}' timed out after {tool.timeout} seconds."
            logger.error(err_msg)
            self.audit_logger.log_event("TOOL_CALL", tool_name, arguments, "TIMEOUT", err_msg)
            return False, err_msg
        except Exception as e:
            err_msg = f"Execution error in tool '{tool_name}': {type(e).__name__}: {e}"
            logger.error(err_msg, exc_info=True)
            self.audit_logger.log_event("TOOL_CALL", tool_name, arguments, "EXCEPTION", str(e))
            return False, err_msg

