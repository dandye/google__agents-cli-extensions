"""Unit tests for the starter Goose agent configuration and weather MCP tool."""

from __future__ import annotations

from pathlib import Path

from app.agent import root_agent
from app.weather_mcp import get_weather, handle_request


def test_root_agent_uses_vertex_ai_gemini_3_1_pro_preview() -> None:
    assert root_agent.provider == "gcp_vertex_ai"
    assert root_agent.model == "gemini-3.1-pro-preview"
    assert root_agent.recipe_path == Path("agent_config/recipes/default.yaml")
    assert root_agent.max_turns == 10


def test_get_weather_returns_expected_forecasts() -> None:
    assert "60" in get_weather("San Francisco")
    assert "foggy" in get_weather("SF").lower()
    assert "90" in get_weather("New York")
    assert "sunny" in get_weather("Austin").lower()


def test_weather_mcp_handles_tools_list_and_call() -> None:
    listed = handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert listed is not None
    tools = listed["result"]["tools"]
    assert [tool["name"] for tool in tools] == ["get_weather"]

    called = handle_request(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "get_weather", "arguments": {"city": "San Francisco"}},
        }
    )
    assert called is not None
    assert called["result"]["isError"] is False
    assert "60" in called["result"]["content"][0]["text"]
