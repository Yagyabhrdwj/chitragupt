import os
import sys
import json
import pytest
from unittest.mock import MagicMock, AsyncMock
from fastapi.testclient import TestClient

# Add project root to sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from interface.web_server import create_app
from core.state import AgentMode, AgentStatus
from core.orchestrator import OrchestrationResult


@pytest.fixture
def mock_agent():
    agent = MagicMock()
    agent.current_mode = AgentMode.PIPELINE
    agent.current_session_id = "test-session-123"
    
    mock_model = MagicMock()
    mock_model.filename = "Qwen3-4B-Q6_K.gguf"
    mock_model.size_gb = 3.08
    mock_model.architecture = "qwen3"
    mock_model.quantization = "Q6_K"
    mock_model.context_length = 8192
    
    agent.get_active_model_info = MagicMock(return_value=mock_model)
    agent.list_models = MagicMock(return_value=[mock_model])
    agent.load_model = MagicMock(return_value=True)
    agent.list_sessions = MagicMock(return_value=[
        {"id": "test-session-123", "title": "Interactive Session", "created_at": "2026-11-04T12:00:00"}
    ])
    agent.new_session = MagicMock(return_value="new-session-456")
    agent.switch_session = MagicMock(return_value=True)
    agent.list_tasks = MagicMock(return_value=[
        {"id": 1, "task_goal": "What is 15 * 18?", "status": "completed", "created_at": "2026-11-04T12:00:00"}
    ])
    agent.set_mode = MagicMock()
    agent.get_user_profile = MagicMock(return_value=[{"key": "test_pref", "value": "test_val", "category": "preference"}])
    agent.get_domain_mastery = MagicMock(return_value=[{"domain": "python_development", "domain_label": "Python", "interaction_count": 5, "mastery_level": 2}])
    agent.set_user_preference = MagicMock()
    agent.delete_user_preference = MagicMock(return_value=True)
    agent.reset_user_learning = MagicMock()
    
    # Mock execute_task
    async def mock_exec_task(prompt, status_callback=None, token_callback=None):
        if status_callback:
            status_callback("pipeline_plan_created", {
                "steps": [{"tool": "calculate_math", "purpose": "Multiply numbers"}],
                "phase": 1,
                "max_phases": 1
            })
        if token_callback:
            token_callback("The answer is ")
            token_callback("270.")
        return OrchestrationResult(
            task_id="abc12345",
            goal=prompt,
            status=AgentStatus.COMPLETED,
            iterations=1,
            total_time=1.5,
            final_response="The answer is 270.",
            reasoning="15 times 18 is 270.",
            tool_calls_executed=1,
            working_plan=[]
        )

    agent.execute_task = AsyncMock(side_effect=mock_exec_task)
    return agent


@pytest.fixture
def client(mock_agent):
    app = create_app(mock_agent)
    return TestClient(app)


def test_index_page(client):
    res = client.get("/")
    assert res.status_code == 200
    assert "Chitragupt" in res.text
    assert "app.js" in res.text


def test_api_status(client):
    res = client.get("/api/status")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ready"
    assert data["active_model"] == "Qwen3-4B-Q6_K.gguf"
    assert data["current_mode"] == "pipeline"
    assert "hardware" in data
    assert "cpu" in data["hardware"]
    assert "ram" in data["hardware"]


def test_api_models(client, mock_agent):
    res = client.get("/api/models")
    assert res.status_code == 200
    data = res.json()
    assert data["active_model"] == "Qwen3-4B-Q6_K.gguf"
    assert len(data["available_models"]) == 1
    assert data["available_models"][0]["filename"] == "Qwen3-4B-Q6_K.gguf"

    # Test load model
    load_res = client.post("/api/models/load", json={"model_name": "Qwen3-4B-Q6_K.gguf"})
    assert load_res.status_code == 200
    assert load_res.json()["success"] is True
    mock_agent.load_model.assert_called_with("Qwen3-4B-Q6_K.gguf", gpu_layers=None)


def test_api_sessions(client, mock_agent):
    res = client.get("/api/sessions")
    assert res.status_code == 200
    sessions = res.json()
    assert len(sessions) == 1
    assert sessions[0]["id"] == "test-session-123"

    # Create new session
    new_res = client.post("/api/sessions/new", json={"title": "Test Chat"})
    assert new_res.status_code == 200
    assert new_res.json()["session_id"] == "new-session-456"

    # Switch session
    sw_res = client.post("/api/sessions/switch", json={"session_id": "test-session-123"})
    assert sw_res.status_code == 200
    assert sw_res.json()["success"] is True


def test_api_mode_switch(client, mock_agent):
    res = client.post("/api/mode", json={"mode": "hermes"})
    assert res.status_code == 200
    assert res.json()["mode"] == "hermes"
    mock_agent.set_mode.assert_called_with(AgentMode.HERMES)

    # Invalid mode
    bad_res = client.post("/api/mode", json={"mode": "invalid_mode"})
    assert bad_res.status_code == 400


def test_api_chat_stream(client):
    res = client.post("/api/chat/stream", json={"prompt": "Calculate 15 * 18", "mode": "pipeline"})
    assert res.status_code == 200
    assert "text/event-stream" in res.headers["content-type"]
    
    # Read SSE events
    lines = res.text.split("\n\n")
    events = []
    for line in lines:
        if line.startswith("data: "):
            events.append(json.loads(line[6:]))

    assert any(e.get("type") == "status" for e in events)
    assert any(e.get("type") == "token" for e in events)
    assert any(e.get("type") == "done" for e in events)

    # Verify done event contents
    done_ev = next(e for e in events if e.get("type") == "done")
    assert done_ev["final_response"] == "The answer is 270."
    assert done_ev["reasoning"] == "15 times 18 is 270."
    assert done_ev["tool_calls_executed"] == 1


def test_api_user_learning(client, mock_agent):
    # GET profile
    res = client.get("/api/user/profile")
    assert res.status_code == 200
    data = res.json()
    assert "profile" in data
    assert "domains" in data
    assert len(data["domains"]) == 1

    # POST preference
    set_res = client.post("/api/user/preference", json={"key": "my_rule", "value": "always format code", "category": "preference"})
    assert set_res.status_code == 200
    assert set_res.json()["success"] is True
    mock_agent.set_user_preference.assert_called_with("my_rule", "always format code", "preference")

    # DELETE preference
    del_res = client.delete("/api/user/preference/my_rule")
    assert del_res.status_code == 200
    assert del_res.json()["success"] is True
    mock_agent.delete_user_preference.assert_called_with("my_rule")

    # POST reset
    reset_res = client.post("/api/user/reset")
    assert reset_res.status_code == 200
    assert reset_res.json()["success"] is True
    mock_agent.reset_user_learning.assert_called_once()


