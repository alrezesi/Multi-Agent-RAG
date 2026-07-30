
import pytest
from src.models import Query, AgentResponse

def test_query_creation():
    """Test that the Query schema enforces required fields."""
    q = Query(user_id="user123", session_id="sess456", text="Hello world!")
    assert q.user_id == "user123"
    assert q.text == "Hello world!"
    assert q.metadata == {}  # Default empty dict

def test_agent_response_with_error():
    """Test that AgentResponse handles error states properly."""
    resp = AgentResponse(
        agent_name="TestAgent",
        success=False,
        error="Something went wrong"
    )
    assert resp.success is False
    assert resp.error == "Something went wrong"
    assert resp.data is None