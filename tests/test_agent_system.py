import pytest
import os
import sys

# Add project root to sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.loader import get_settings
from tools import create_default_registry
from memory.database import DatabaseManager
from memory.conversation_memory import ConversationMemory
from memory.long_term_memory import LongTermMemory
from memory.task_memory import TaskMemory
from inference.context_manager import ContextManager
from inference.resource_manager import ResourceManager
from security.validation import SecurityValidator


def test_config_loader():
    settings = get_settings()
    assert settings.app_name == "Chitragupt"
    assert settings.inference.context_length == 4096
    assert settings.inference.gpu_layers == 32
    assert os.path.exists(settings.models.get_resolved_path())


def test_tool_registry_and_math():
    registry = create_default_registry()
    tool_names = registry.list_tool_names()
    assert "read_file" in tool_names
    assert "calculate_math" in tool_names
    assert "execute_python" in tool_names

    math_tool = registry.get("calculate_math")
    result = math_tool.func("100 * 2 + 50 / 2")
    assert "Result: 225.0" in result


def test_memory_persistence(tmp_path):
    test_db = os.path.join(tmp_path, "test.db")
    db = DatabaseManager(test_db)
    
    # Test conversation memory
    conv = ConversationMemory(db)
    sid = conv.create_session("Unit Test")
    conv.add_message(sid, "user", "What is the GPU model?")
    conv.add_message(sid, "assistant", "GTX 1650 Mobile.")
    messages = conv.get_messages(sid)
    assert len(messages) == 2
    assert messages[0]["content"] == "What is the GPU model?"

    # Test long term memory
    ltm = LongTermMemory(db)
    ltm.store_fact("hardware", "GPU", "GTX 1650")
    fact = ltm.get_fact("GPU")
    assert fact == "GTX 1650"

    # Test latest session retrieval
    assert conv.get_latest_session_id() == sid

    # Test task history memory
    tm = TaskMemory(db)
    tid = tm.record_task("Test task goal", "completed", [{"step": 1, "desc": "Do work"}], "Done successfully")
    assert tid > 0
    recent = tm.list_recent_tasks()
    assert len(recent) == 1
    assert recent[0]["task_goal"] == "Test task goal"
    assert recent[0]["status"] == "completed"


def test_security_validator():
    validator = SecurityValidator([r"d:\Code\Projects\Chitragupt"])
    
    # Path inside workspace (lowercase drive letter)
    ok, _ = validator.validate_path(r"d:\Code\Projects\Chitragupt\main.py")
    assert ok is True

    # Path inside workspace (uppercase drive letter - Windows case insensitivity)
    ok_upper, _ = validator.validate_path(r"D:\Code\Projects\Chitragupt\main.py")
    assert ok_upper is True

    # Workspace directory itself (both cases)
    ok_dir_upper, _ = validator.validate_path(r"D:\Code\Projects\Chitragupt")
    assert ok_dir_upper is True
    ok_dir_lower, _ = validator.validate_path(r"d:\Code\Projects\Chitragupt")
    assert ok_dir_lower is True

    # Path outside workspace
    ok_ext, _ = validator.validate_path(r"C:\Windows\System32\cmd.exe")
    assert ok_ext is False

    # Dangerous command detection
    safe_cmd, _ = validator.validate_command("dir")
    assert safe_cmd is True

    danger_cmd, _ = validator.validate_command("format C: /fs:NTFS")
    assert danger_cmd is False


def test_context_manager():
    ctx = ContextManager(configured_context=4096)
    tokens = ctx.estimate_tokens("Hello world this is a test.")
    assert tokens > 0

    long_output = "A" * 10000
    compressed = ctx.compress_tool_output(long_output, max_chars=1000)
    assert len(compressed) < 2000
    assert "TRUNCATED" in compressed


def test_resource_manager():
    res = ResourceManager()
    cpu = res.get_cpu_info()
    ram = res.get_ram_info()
    assert cpu["logical_cores"] > 0
    assert ram["total_gb"] > 0

