import subprocess
import time
import logging
from typing import Optional
from tools.registry import BaseTool
from security.permissions import PermissionLevel
from security.validation import SecurityValidator
from config.loader import get_settings

logger = logging.getLogger("chitragupt.powershell_tool")


class PowerShellRunner:
    def __init__(self, validator: Optional[SecurityValidator] = None):
        settings = get_settings()
        self.validator = validator or SecurityValidator(settings.security.allowed_directories)

    def execute_powershell(self, command: str, timeout: int = 30) -> str:
        """Executes a PowerShell command after security validation."""
        ok, msg = self.validator.validate_command(command)
        if not ok:
            return f"Security Error: {msg}"

        t0 = time.time()
        try:
            res = subprocess.run(
                ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", command],
                capture_output=True,
                text=True,
                timeout=timeout
            )
            elapsed = time.time() - t0
            output = []
            if res.stdout:
                output.append(f"STDOUT:\n{res.stdout}")
            if res.stderr:
                output.append(f"STDERR:\n{res.stderr}")
            output.append(f"\n[Command exited with code {res.returncode} in {elapsed:.2f}s]")
            return "\n".join(output)
        except subprocess.TimeoutExpired:
            return f"Error: Command execution timed out after {timeout} seconds."
        except Exception as e:
            return f"Error running PowerShell command: {e}"


def register_powershell_tool(registry):
    runner = PowerShellRunner()
    registry.register(BaseTool(
        name="execute_powershell",
        description="Executes a PowerShell terminal command on the host Windows machine.",
        func=runner.execute_powershell,
        permission_level=PermissionLevel.COMMAND_EXECUTION,
        timeout=35
    ))

