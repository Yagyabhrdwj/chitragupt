import os
import glob
import logging
from typing import Dict, Any, List, Optional
from tools.registry import BaseTool, ToolRegistry
from security.permissions import PermissionLevel
from security.validation import SecurityValidator
from config.loader import get_settings

logger = logging.getLogger("chitragupt.filesystem_tool")


class FileSystemTools:
    def __init__(self, validator: Optional[SecurityValidator] = None):
        settings = get_settings()
        self.validator = validator or SecurityValidator(settings.security.allowed_directories)

    def read_file(self, path: str, start_line: int = 1, end_line: int = -1) -> str:
        """Reads text from a file, optionally bounded by line numbers."""
        ok, res = self.validator.validate_path(path)
        if not ok:
            return f"Error: {res}"

        if not os.path.exists(res):
            return f"Error: File not found: {res}"

        try:
            if res.lower().endswith(".pdf"):
                try:
                    from pypdf import PdfReader
                    reader = PdfReader(res)
                    pages_text = []
                    for idx, page in enumerate(reader.pages):
                        txt = page.extract_text() or ""
                        pages_text.append(f"--- PAGE {idx+1} ---\n{txt.strip()}")
                    full_text = "\n\n".join(pages_text)
                    lines = full_text.splitlines(keepends=True)
                except Exception as pdf_err:
                    return f"Error extracting text from PDF '{res}': {pdf_err}"
            else:
                with open(res, "r", encoding="utf-8", errors="replace") as f:
                    lines = f.readlines()
            
            total_lines = len(lines)
            start_idx = max(0, start_line - 1)
            end_idx = total_lines if end_line == -1 else min(total_lines, end_line)

            selected = lines[start_idx:end_idx]
            numbered = [f"{i+start_idx+1:4d} | {line}" for i, line in enumerate(selected)]
            return "".join(numbered)
        except Exception as e:
            return f"Error reading file '{res}': {e}"

    def write_file(self, path: str, content: str, overwrite: bool = True) -> str:
        """Writes or appends text to a file."""
        ok, res = self.validator.validate_path(path)
        if not ok:
            return f"Error: {res}"

        if os.path.exists(res) and not overwrite:
            return f"Error: File already exists at '{res}' and overwrite=False."

        try:
            os.makedirs(os.path.dirname(os.path.abspath(res)), exist_ok=True)
            mode = "w" if overwrite else "a"
            with open(res, mode, encoding="utf-8") as f:
                f.write(content)
            return f"Successfully wrote {len(content)} characters to '{res}'."
        except Exception as e:
            return f"Error writing file '{res}': {e}"

    def list_directory(self, path: str = ".", max_depth: int = 2) -> str:
        """Explores directories and files within the target path up to max_depth."""
        ok, res = self.validator.validate_path(path)
        if not ok:
            return f"Error: {res}"

        if not os.path.isdir(res):
            return f"Error: Path '{res}' is not a directory."

        output = [f"Directory listing for: {res}"]
        base_depth = res.rstrip(os.sep).count(os.sep)

        for root, dirs, files in os.walk(res):
            cur_depth = root.count(os.sep) - base_depth
            if cur_depth >= max_depth:
                dirs.clear()
                continue

            indent = "  " * cur_depth
            output.append(f"{indent}[DIR] {os.path.basename(root) or root}")
            for f in files:
                file_path = os.path.join(root, f)
                try:
                    sz = os.path.getsize(file_path)
                    output.append(f"{indent}  [FILE] {f} ({sz} bytes)")
                except Exception:
                    output.append(f"{indent}  [FILE] {f}")

        return "\n".join(output)

    def search_files(self, path: str = ".", pattern: str = "*.py", content_search: str = "") -> str:
        """Searches for files matching a filename pattern, optionally checking their contents."""
        ok, res = self.validator.validate_path(path)
        if not ok:
            return f"Error: {res}"

        matches = []
        for root, _, files in os.walk(res):
            for file in files:
                if glob.fnmatch.fnmatch(file, pattern):
                    full = os.path.join(root, file)
                    if content_search:
                        try:
                            with open(full, "r", encoding="utf-8", errors="ignore") as f:
                                for line_no, line in enumerate(f, 1):
                                    if content_search in line:
                                        matches.append(f"{full}:{line_no}: {line.strip()[:100]}")
                        except Exception:
                            pass
                    else:
                        matches.append(full)

        if not matches:
            return f"No matches found in '{res}' for pattern='{pattern}' (content_search='{content_search}')"
        return "\n".join(matches[:100])


def register_filesystem_tools(registry: ToolRegistry):
    fs = FileSystemTools()
    registry.register(BaseTool(
        name="read_file",
        description="Reads the text contents of a file with line numbers.",
        func=fs.read_file,
        permission_level=PermissionLevel.SAFE
    ))
    registry.register(BaseTool(
        name="write_file",
        description="Writes content to a file in the workspace.",
        func=fs.write_file,
        permission_level=PermissionLevel.WORKSPACE_WRITE
    ))
    registry.register(BaseTool(
        name="list_directory",
        description="Explores the files and directories inside a given directory.",
        func=fs.list_directory,
        permission_level=PermissionLevel.SAFE
    ))
    registry.register(BaseTool(
        name="search_files",
        description="Searches for files by pattern and optional content text.",
        func=fs.search_files,
        permission_level=PermissionLevel.SAFE
    ))
