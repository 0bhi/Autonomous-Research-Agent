"""Unit tests for validation"""

import pytest
from src.validation.agent_validators import PlannerValidator, WriterValidator


@pytest.mark.asyncio
async def test_planner_validator():
    """Test planner validator"""
    validator = PlannerValidator()

    # Valid output
    valid_output = {"subtasks": ["Task 1", "Task 2", "Task 3"]}
    result = await validator.validate(valid_output)
    assert result.is_valid

    # Invalid output - missing subtasks
    invalid_output = {}
    result = await validator.validate(invalid_output)
    assert not result.is_valid
    assert len(result.schema_errors) > 0


@pytest.mark.asyncio
async def test_writer_validator():
    """Test writer validator"""
    validator = WriterValidator()

    # Valid output
    valid_output = {
        "report": "This is a test report with citations.",
        "citations": [
            {"text": "Test citation", "url": "https://example.com", "source": "Example"}
        ],
    }
    result = await validator.validate(valid_output)
    assert result.is_valid

    # Invalid output - missing citations
    invalid_output = {"report": "Test report"}
    result = await validator.validate(invalid_output)
    assert not result.is_valid

