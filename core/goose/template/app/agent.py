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

"""Goose agent: a weather assistant with one local stdio MCP tool.

Uses Vertex AI Gemini (``gemini-3.1-pro-preview`` on ``global``) through Goose's
``gcp_vertex_ai`` provider with Application Default Credentials.
"""

from __future__ import annotations

import sys
from pathlib import Path

from app.app_utils.goose import GooseAgentOptions

root_agent = GooseAgentOptions(
    provider="gcp_vertex_ai",
    model="gemini-3.1-pro-preview",
    recipe_path=Path("agent_config/recipes/default.yaml"),
    system_prompt=(
        "You are Skye, a helpful assistant running on Goose. "
        "Use get_weather for weather questions."
    ),
    max_turns=10,
    extensions=[f"{sys.executable} -m app.weather_mcp"],
)
