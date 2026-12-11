from enum import Enum
import logging
from typing import Dict, Any, Callable, Optional

logger = logging.getLogger("chitragupt.security")


class PermissionLevel(str, Enum):
    SAFE = "safe"                          # Read-only operations, search, math
    WORKSPACE_WRITE = "workspace_write"    # Creating or editing files in project workspace
    COMMAND_EXECUTION = "command_exec"     # Running Python code or standard shell commands
    DESTRUCTIVE = "destructive"            # Deleting files, modifying system configs, installing pkgs


class PermissionManager:
    """Manages authorization and user confirmation for agent actions."""

    def __init__(self, confirm_destructive: bool = True, confirm_callback: Optional[Callable[[str], bool]] = None):
        self.confirm_destructive = confirm_destructive
        self.confirm_callback = confirm_callback or self._default_cli_confirm

    def _default_cli_confirm(self, prompt_text: str) -> bool:
        """Terminal interactive prompt for action confirmation."""
        print(f"\n[SECURITY WARNING] {prompt_text}")
        try:
            choice = input("Authorize this action? [y/N]: ").strip().lower()
            return choice in ["y", "yes"]
        except (KeyboardInterrupt, EOFError):
            return False

    def check_permission(
        self,
        tool_name: str,
        level: PermissionLevel,
        description: str,
        target_path: Optional[str] = None
    ) -> bool:
        """Evaluates whether an action is permitted or requires explicit user approval."""
        if level == PermissionLevel.SAFE:
            return True

        if level == PermissionLevel.DESTRUCTIVE and self.confirm_destructive:
            prompt = f"Agent requests destructive tool '{tool_name}': {description}"
            if target_path:
                prompt += f" on target: {target_path}"
            granted = self.confirm_callback(prompt)
            if not granted:
                logger.warning(f"User denied destructive action for tool '{tool_name}'")
            return granted

        return True

