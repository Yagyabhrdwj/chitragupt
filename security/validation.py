import os
import re
import logging
from typing import List, Tuple

logger = logging.getLogger("chitragupt.validation")

# High risk command patterns that should never be executed without explicit flag
DANGEROUS_PATTERNS = [
    r"\bformat\b\s+[a-zA-Z]:",
    r"\bdiskpart\b",
    r"\bdel\b.*(?:system32|windows)",
    r"\brmdir\b.*/s.*/q\s+[c-zC-Z]:\\",
    r"\bshutdown\b",
    r"\breg\b\s+delete",
    r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:", # Fork bomb
]


class SecurityValidator:
    """Validates command strings and paths to prevent path traversal and system damage."""

    def __init__(self, allowed_directories: List[str]):
        self.allowed_directories = [
            os.path.normcase(os.path.abspath(d)) for d in allowed_directories if os.path.exists(d)
        ]

    def validate_path(self, path_str: str) -> Tuple[bool, str]:
        """Ensures target path does not escape allowed directories or attempt traversal."""
        try:
            abs_path = os.path.abspath(path_str)
        except Exception as e:
            return False, f"Invalid path string: {e}"

        # If allowed_directories is empty, allow current workspace
        allowed = self.allowed_directories or [os.path.normcase(os.path.abspath("."))]
        
        norm_path = os.path.normcase(abs_path)
        is_safe = any(
            norm_path == a or norm_path.startswith(a + os.sep) for a in allowed
        )
        if not is_safe:
            return False, f"Access denied: '{abs_path}' is outside permitted directories: {allowed}"

        return True, abs_path

    def validate_command(self, cmd: str) -> Tuple[bool, str]:
        """Detects potentially catastrophic or blocked system commands."""
        lowered = cmd.lower()
        for pattern in DANGEROUS_PATTERNS:
            if re.search(pattern, lowered):
                logger.error(f"Blocked dangerous command matching pattern '{pattern}': {cmd}")
                return False, f"Blocked dangerous command matching pattern: {pattern}"

        return True, ""

