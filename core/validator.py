import re
import logging
from enum import Enum
from typing import Dict, Any, Optional, List
from pydantic import BaseModel, Field

logger = logging.getLogger("chitragupt.validator")


class ExecutionFailureType(str, Enum):
    SUCCESS = "success"
    FILE_NOT_FOUND = "file_not_found"
    SYNTAX_ERROR = "syntax_error"
    TIMEOUT = "timeout"
    EMPTY_OUTPUT = "empty_output"
    PERMISSION_DENIED = "permission_denied"
    COMMAND_ERROR = "command_error"
    UNEXPECTED_OUTPUT = "unexpected_output"


class ValidationResult(BaseModel):
    is_valid: bool
    failure_type: ExecutionFailureType = ExecutionFailureType.SUCCESS
    confidence: float = 1.0
    details: str = ""
    recovery_hint: Optional[str] = None


class ExecutionValidator:
    """
    Independent, deterministic validation gate for tool executions.
    Prevents 4B quantized models from claiming false successes by verifying
    actual tool output, exit codes, and semantic content against expected outcomes.
    """

    FILE_NOT_FOUND_PATTERNS = [
        re.compile(r"FileNotFoundError", re.IGNORECASE),
        re.compile(r"No such file or directory", re.IGNORECASE),
        re.compile(r"The system cannot find the (?:file|path) specified", re.IGNORECASE),
        re.compile(r"Path does not exist", re.IGNORECASE),
        re.compile(r"cannot find path", re.IGNORECASE),
    ]

    SYNTAX_ERROR_PATTERNS = [
        re.compile(r"SyntaxError:\s*(.*)", re.IGNORECASE),
        re.compile(r"IndentationError:\s*(.*)", re.IGNORECASE),
        re.compile(r"TabError:\s*(.*)", re.IGNORECASE),
        re.compile(r"invalid syntax", re.IGNORECASE),
        re.compile(r"unexpected EOF while parsing", re.IGNORECASE),
    ]

    TIMEOUT_PATTERNS = [
        re.compile(r"TimeoutError", re.IGNORECASE),
        re.compile(r"timed out after", re.IGNORECASE),
        re.compile(r"execution timed out", re.IGNORECASE),
        re.compile(r"Task exceeded configured timeout", re.IGNORECASE),
    ]

    PERMISSION_PATTERNS = [
        re.compile(r"PermissionError", re.IGNORECASE),
        re.compile(r"Access is denied", re.IGNORECASE),
        re.compile(r"Permission denied", re.IGNORECASE),
        re.compile(r"SecurityViolation", re.IGNORECASE),
    ]

    COMMAND_ERROR_PATTERNS = [
        re.compile(r"Traceback \(most recent call last\):", re.IGNORECASE),
        re.compile(r"is not recognized as an internal or external command", re.IGNORECASE),
        re.compile(r"command not found", re.IGNORECASE),
        re.compile(r"returned non-zero exit status", re.IGNORECASE),
        re.compile(r"failed with exit code [1-9]\d*", re.IGNORECASE),
    ]

    @classmethod
    def validate_tool_execution(
        cls,
        tool_name: str,
        arguments: Dict[str, Any],
        success: bool,
        output: str,
        expected_outcome: Optional[str] = None
    ) -> ValidationResult:
        """
        Validates the actual tool execution result.
        Returns a ValidationResult with failure classification and a concrete recovery hint.
        """
        raw_output = output or ""
        clean_out = raw_output.strip()

        # 1. Check for explicit or implicit timeout
        for pat in cls.TIMEOUT_PATTERNS:
            if pat.search(clean_out):
                return ValidationResult(
                    is_valid=False,
                    failure_type=ExecutionFailureType.TIMEOUT,
                    confidence=1.0,
                    details=f"Tool '{tool_name}' timed out during execution.",
                    recovery_hint="Break down the operation into smaller chunks or increase the timeout limit."
                )

        # 2. Check for File Not Found
        for pat in cls.FILE_NOT_FOUND_PATTERNS:
            if pat.search(clean_out):
                target_path = arguments.get("path") or arguments.get("file_path") or "specified path"
                return ValidationResult(
                    is_valid=False,
                    failure_type=ExecutionFailureType.FILE_NOT_FOUND,
                    confidence=1.0,
                    details=f"Target file or path not found: {target_path}",
                    recovery_hint=f"Verify the file path with 'list_directory' or 'search_files' before retrying."
                )

        # 3. Check for Syntax Errors
        for pat in cls.SYNTAX_ERROR_PATTERNS:
            m = pat.search(clean_out)
            if m:
                err_detail = m.group(0)
                return ValidationResult(
                    is_valid=False,
                    failure_type=ExecutionFailureType.SYNTAX_ERROR,
                    confidence=1.0,
                    details=f"Code syntax error: {err_detail}",
                    recovery_hint="Inspect the code content, fix the syntax or indentation error, and re-execute."
                )

        # 4. Check for Permission / Security Errors
        for pat in cls.PERMISSION_PATTERNS:
            if pat.search(clean_out):
                return ValidationResult(
                    is_valid=False,
                    failure_type=ExecutionFailureType.PERMISSION_DENIED,
                    confidence=1.0,
                    details=f"Access or permission denied for '{tool_name}'",
                    recovery_hint="Ensure the requested path is within the allowed workspace and has read/write permissions."
                )

        # 5. Check for General Command / Runtime Errors
        for pat in cls.COMMAND_ERROR_PATTERNS:
            if pat.search(clean_out):
                return ValidationResult(
                    is_valid=False,
                    failure_type=ExecutionFailureType.COMMAND_ERROR,
                    confidence=0.95,
                    details=f"Runtime exception or command failure detected in tool output.",
                    recovery_hint="Review traceback error messages, correct script arguments or environment dependencies, and retry."
                )

        # 6. Check explicit failure flag from executor
        if not success:
            return ValidationResult(
                is_valid=False,
                failure_type=ExecutionFailureType.COMMAND_ERROR,
                confidence=0.9,
                details=f"Tool '{tool_name}' indicated failure: {clean_out[:200]}",
                recovery_hint="Check input parameters and adapt execution approach."
            )

        # 7. Check for Empty Output where data was expected
        data_producing_tools = {"read_file", "search_files", "list_directory", "get_system_info", "calculate_math"}
        if tool_name in data_producing_tools and not clean_out:
            return ValidationResult(
                is_valid=False,
                failure_type=ExecutionFailureType.EMPTY_OUTPUT,
                confidence=0.85,
                details=f"Tool '{tool_name}' completed successfully but produced empty output.",
                recovery_hint="Target resource may be empty or query did not match any results. Check target name."
            )

        # 8. Check Expected Outcome (semantic check against requirements)
        if expected_outcome:
            expected_lower = expected_outcome.lower().strip()
            # If expected outcome specifies non-empty results and output is trivial
            if "non-empty" in expected_lower and len(clean_out) < 5:
                return ValidationResult(
                    is_valid=False,
                    failure_type=ExecutionFailureType.UNEXPECTED_OUTPUT,
                    confidence=0.8,
                    details="Output does not meet expected non-empty requirement.",
                    recovery_hint="Inspect previous steps to ensure required input data was generated."
                )

        # All checks passed
        return ValidationResult(
            is_valid=True,
            failure_type=ExecutionFailureType.SUCCESS,
            confidence=1.0,
            details="Execution verified successfully against output criteria."
        )

