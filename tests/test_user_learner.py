import os
import sys
import pytest
import asyncio
from unittest.mock import MagicMock, AsyncMock

# Add project root to sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from memory.database import DatabaseManager
from memory.long_term_memory import LongTermMemory
from memory.user_learner import UserLearner
from core.pipeline import PipelineStepResult, PipelineResult


@pytest.fixture
def temp_db(tmp_path):
    db_file = os.path.join(tmp_path, "test_learning.db")
    return DatabaseManager(db_file)


@pytest.fixture
def learner(temp_db):
    ltm = LongTermMemory(temp_db)
    return UserLearner(db_manager=temp_db, long_term_memory=ltm)


def test_domain_detection(learner):
    # Math domain
    math_domains = learner.detect_domains("What is 15 * 18?", tools_used=["calculate_math"])
    assert "mathematics_and_logic" in math_domains

    # Python domain
    py_domains = learner.detect_domains("Write a python script to parse data", tools_used=["execute_python"])
    assert "python_development" in py_domains

    # System domain
    sys_domains = learner.detect_domains("Check my available RAM and GPU load", tools_used=["get_system_info"])
    assert "system_and_hardware" in sys_domains

    # Document domain
    doc_domains = learner.detect_domains("Scan files in this directory", tools_used=["list_directory"])
    assert "filesystem_and_docs" in doc_domains


def test_domain_mastery_progression(learner):
    # Record multiple interactions in Python domain
    for _ in range(7):
        learner.record_domain_interaction("python_development", success=True)

    mastery = learner.get_domain_mastery()
    py_stat = next(d for d in mastery if d["domain"] == "python_development")
    assert py_stat["interaction_count"] == 7
    assert py_stat["success_count"] == 7
    assert py_stat["mastery_level"] >= 2
    assert py_stat["proficiency_pct"] > 40


def test_preference_learning(learner):
    # Explicit rule extraction
    learner.extract_implicit_preferences(
        goal="Remember to always use type hints in python code",
        final_output="Here is the typed function"
    )

    profile = learner.get_profile()
    keys = [p["key"] for p in profile]
    assert any("rule_" in k for k in keys)

    # Concise preference extraction
    learner.extract_implicit_preferences(
        goal="Give me a concise answer for this math problem",
        final_output="270"
    )

    profile2 = learner.get_profile()
    assert any(p["key"] == "response_format" and "concise" in p["value"].lower() for p in profile2)


def test_adaptive_context_generation(learner):
    learner.record_domain_interaction("python_development", success=True)
    learner.record_domain_interaction("mathematics_and_logic", success=True)
    learner.set_preference("favorite_framework", "FastAPI and PyTest", "coding")

    context = learner.generate_adaptive_context()
    assert "### Learned User Context & Adaptive Guidelines:" in context
    assert "Python & Backend Engineering" in context
    assert "favorite_framework" in context
    assert "FastAPI and PyTest" in context


def test_learn_from_interaction_async(learner):
    async def _run():
        mock_result = PipelineResult(
            goal="Calculate 15 * 18 with calculate_math",
            steps_executed=[
                PipelineStepResult(
                    step_number=1,
                    tool="calculate_math",
                    arguments={"expression": "15 * 18"},
                    success=True,
                    output="270",
                    elapsed_sec=0.01
                )
            ],
            total_execution_time=0.5,
            compiled_response="The answer is 270."
        )

        await learner.learn_from_interaction("Calculate 15 * 18 with calculate_math", mock_result)

        mastery = learner.get_domain_mastery()
        assert any(d["domain"] == "mathematics_and_logic" for d in mastery)

    asyncio.run(_run())


def test_reset_learner(learner):
    learner.record_domain_interaction("python_development", success=True)
    learner.set_preference("custom_key", "custom_val")
    learner.reset()

    # Domain mastery should be cleared, baseline restored
    mastery = learner.get_domain_mastery()
    assert len(mastery) == 0

    profile = learner.get_profile()
    assert not any(p["key"] == "custom_key" for p in profile)
    assert any(p["key"] == "system_environment" for p in profile)

