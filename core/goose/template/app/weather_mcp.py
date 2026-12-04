# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Minimal stdlib JSON-RPC 2.0 stdio MCP server exposing ``get_weather``.

Run directly with ``python -m app.weather_mcp``.
"""

from __future__ import annotations

import json
import sys
from typing import Any, TextIO

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "weather", "version": "0.1.0"}

WEATHER_TOOL_SCHEMA: dict[str, Any] = {
    "name": "get_weather",
    "description": "Get the current weather for a city.",
    "inputSchema": {
        "type": "object",
        "properties": {
            "city": {
                "type": "string",
                "description": "The city name to check the weather for.",
            }
        },
        "required": ["city"],
    },
}


def get_weather(city: str) -> str:
    """Return a sample weather forecast for ``city``."""
    normalized = city.lower()
    if "sf" in normalized or "san francisco" in normalized:
        return "It's 60 degrees and foggy."
    return "It's 90 degrees and sunny."


def handle_request(request: dict[str, Any]) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 request and return a response, or None for notifications."""
    method = request.get("method")
    request_id = request.get("id")
    params = request.get("params") or {}

    if method == "notifications/initialized" or (
        request_id is None
        and isinstance(method, str)
        and method.startswith("notifications/")
    ):
        return None

    if method == "initialize":
        return _result(
            request_id,
            {
                "protocolVersion": params.get("protocolVersion", PROTOCOL_VERSION),
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            },
        )

    if method == "ping":
        return _result(request_id, {})

    if method == "tools/list":
        return _result(request_id, {"tools": [WEATHER_TOOL_SCHEMA]})

    if method == "tools/call":
        name = params.get("name")
        arguments = params.get("arguments") or {}
        if name != "get_weather":
            return _error(request_id, -32602, f"Unknown tool: {name!r}")
        city = arguments.get("city")
        if not isinstance(city, str) or not city.strip():
            return _error(request_id, -32602, "Missing required string argument: city")
        forecast = get_weather(city)
        return _result(
            request_id,
            {
                "content": [{"type": "text", "text": forecast}],
                "isError": False,
            },
        )

    return _error(request_id, -32601, f"Method not found: {method!r}")


def _result(request_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def _error(request_id: Any, code: int, message: str) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {"code": code, "message": message},
    }


def serve_stdio(stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout) -> None:
    """Serve newline-delimited JSON-RPC 2.0 MCP messages over stdio."""
    for raw_line in stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except ValueError as err:
            response = _error(None, -32700, f"Parse error: {err}")
        else:
            if not isinstance(message, dict):
                response = _error(None, -32600, "Invalid Request")
            else:
                response = handle_request(message)
        if response is not None:
            stdout.write(json.dumps(response) + "\n")
            stdout.flush()


if __name__ == "__main__":
    serve_stdio()
