import os
import time
import logging
from typing import Dict, Any, Optional

logger = logging.getLogger("chitragupt.audit")


class AuditLogger:
    """Logs security-relevant tool invocations and user authorization decisions."""

    def __init__(self, audit_file: str):
        self.audit_file = audit_file
        os.makedirs(os.path.dirname(self.audit_file), exist_ok=True)

    def log_event(
        self,
        event_type: str,
        tool_name: str,
        arguments: Dict[str, Any],
        status: str,
        details: Optional[str] = None
    ) -> None:
        """Appends an audit record to the security log."""
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        entry = (
            f"[{timestamp}] EVENT={event_type} TOOL={tool_name} STATUS={status} "
            f"ARGS={arguments} DETAILS={details or ''}\n"
        )
        try:
            with open(self.audit_file, "a", encoding="utf-8") as f:
                f.write(entry)
        except Exception as e:
            logger.error(f"Failed to write to audit log: {e}")

