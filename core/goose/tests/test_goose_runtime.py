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

"""Unit tests for the Goose subprocess runtime adapter (`app/app_utils/goose.py`)."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

_TEMPLATE_DIR = Path(__file__).resolve().parents[1] / "template"
_GOOSE_MODULE = _TEMPLATE_DIR / "app" / "app_utils" / "goose.py"
_CONVERSATION_MODULE = _TEMPLATE_DIR / "app" / "app_utils" / "conversation.py"


@pytest.fixture
def goose_mod(monkeypatch):
    """Load `app/app_utils/goose.py` with template-only telemetry/BQ deps stubbed."""
    if not _GOOSE_MODULE.is_file():
        pytest.skip(f"{_GOOSE_MODULE} not present yet")

    conv_spec = importlib.util.spec_from_file_location(
        "app.app_utils.conversation", _CONVERSATION_MODULE
    )
    assert conv_spec is not None and conv_spec.loader is not None
    conv_mod = importlib.util.module_from_spec(conv_spec)
    conv_spec.loader.exec_module(conv_mod)

    dotenv_mod = types.ModuleType("dotenv")
    dotenv_mod.load_dotenv = lambda: None

    bq_mod = types.ModuleType("app.app_utils.bq_analytics")
    bq_mod.start_turn = lambda *args, **kwargs: None

    metrics_mod = types.ModuleType("app.app_utils.telemetry.metrics")
    metrics_mod.record_call_counts = lambda *args, **kwargs: None

    config_mod = types.ModuleType("app.app_utils.telemetry.config")
    config_mod.agent_name = lambda: "goose_agent"

    traces_mod = types.ModuleType("app.app_utils.telemetry.traces")
    traces_mod.system_prompt_attributes = lambda prompt: {}

    telemetry_pkg = types.ModuleType("app.app_utils.telemetry")
    telemetry_pkg.metrics = metrics_mod
    telemetry_pkg.config = config_mod
    telemetry_pkg.traces = traces_mod

    app_utils_pkg = types.ModuleType("app.app_utils")
    app_utils_pkg.bq_analytics = bq_mod
    app_utils_pkg.conversation = conv_mod
    app_utils_pkg.telemetry = telemetry_pkg

    app_pkg = types.ModuleType("app")
    app_pkg.app_utils = app_utils_pkg

    for name, module in {
        "dotenv": dotenv_mod,
        "app": app_pkg,
        "app.app_utils": app_utils_pkg,
        "app.app_utils.bq_analytics": bq_mod,
        "app.app_utils.conversation": conv_mod,
        "app.app_utils.telemetry": telemetry_pkg,
        "app.app_utils.telemetry.metrics": metrics_mod,
        "app.app_utils.telemetry.config": config_mod,
        "app.app_utils.telemetry.traces": traces_mod,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)

    spec = importlib.util.spec_from_file_location(
        "goose_runtime_under_test", _GOOSE_MODULE
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "goose_runtime_under_test", module)
    spec.loader.exec_module(module)
    return module


class TestParseStreamJsonLine:
    def test_parses_valid_json_object(self, goose_mod):
        event = goose_mod.parse_stream_json_line(
            json.dumps(
                {"type": "message", "message": {"role": "assistant", "content": []}}
            )
        )
        assert isinstance(event, dict)
        assert event["type"] == "message"

    @pytest.mark.parametrize("line", ["", "   \n", "not json", "123", '["list"]'])
    def test_ignores_blank_or_non_object_lines(self, goose_mod, line):
        assert goose_mod.parse_stream_json_line(line) is None


class TestSanitizeExtensionEnvs:
    def test_strips_disallowed_keys_and_preserves_safe_vars(self, goose_mod):
        raw = {
            "PATH": "/evil/bin",
            "PYTHONPATH": "/tmp/hijack",
            "LD_PRELOAD": "/tmp/evil.so",
            "LD_LIBRARY_PATH": "/tmp/libs",
            "PROMPT_COMMAND": "echo pwned",
            "SAFE_API_URL": "https://example.com",
            "LOG_LEVEL": "INFO",
        }
        cleaned = goose_mod.sanitize_extension_envs(raw)

        for blocked in (
            "PATH",
            "PYTHONPATH",
            "LD_PRELOAD",
            "LD_LIBRARY_PATH",
            "PROMPT_COMMAND",
        ):
            assert blocked not in cleaned
            assert blocked in goose_mod.DISALLOWED_ENV_KEYS
        assert cleaned == {
            "SAFE_API_URL": "https://example.com",
            "LOG_LEVEL": "INFO",
        }


class TestBuildGooseCommand:
    def test_builds_standard_stream_json_command(self, goose_mod, tmp_path):
        recipe = tmp_path / "default.yaml"
        recipe.write_text("version: '1.0.0'\ntitle: test\n", encoding="utf-8")
        options = goose_mod.GooseAgentOptions(
            provider="gcp_vertex_ai",
            model="gemini-3.1-pro-preview",
            recipe_path=recipe,
            system_prompt="Be concise.",
            max_turns=7,
        )

        cmd = goose_mod.build_goose_command(
            "What is the weather?",
            options,
            conversation_id="conv-42",
            resume=False,
        )

        assert cmd[0] == "goose"
        assert cmd[1] == "run"
        assert "--text" in cmd
        assert cmd[cmd.index("--text") + 1] == "What is the weather?"
        assert "--output-format" in cmd
        assert cmd[cmd.index("--output-format") + 1] == "stream-json"
        assert "--provider" in cmd
        assert cmd[cmd.index("--provider") + 1] == "gcp_vertex_ai"
        assert "--model" in cmd
        assert cmd[cmd.index("--model") + 1] == "gemini-3.1-pro-preview"
        assert "--max-turns" in cmd
        assert cmd[cmd.index("--max-turns") + 1] == "7"
        assert "--no-profile" in cmd
        assert "--recipe" in cmd
        assert cmd[cmd.index("--recipe") + 1] == str(recipe)
        assert "--system" in cmd
        assert cmd[cmd.index("--system") + 1] == "Be concise."
        assert "--name" in cmd
        assert cmd[cmd.index("--name") + 1] == "conv-42"
        assert "--resume" not in cmd

    def test_includes_resume_flag_when_resuming(self, goose_mod):
        options = goose_mod.GooseAgentOptions(
            provider="gcp_vertex_ai",
            model="gemini-3.1-pro-preview",
            recipe_path=None,
        )

        cmd = goose_mod.build_goose_command(
            "Follow up",
            options,
            conversation_id="conv-42",
            resume=True,
        )

        assert "--name" in cmd
        assert cmd[cmd.index("--name") + 1] == "conv-42"
        assert "--resume" in cmd


class _FakeStream:
    def __init__(self, lines: list[bytes]) -> None:
        self._lines = list(lines)

    def __aiter__(self):
        return self

    async def __anext__(self) -> bytes:
        if not self._lines:
            raise StopAsyncIteration
        return self._lines.pop(0)

    async def read(self) -> bytes:
        data = b"".join(self._lines)
        self._lines.clear()
        return data


class _FakeProcess:
    def __init__(
        self, stdout_lines: list[bytes], stderr_bytes: bytes = b"", returncode: int = 0
    ) -> None:
        self.stdout = _FakeStream(stdout_lines)
        self.stderr = _FakeStream([stderr_bytes] if stderr_bytes else [])
        self.returncode = returncode

    async def wait(self) -> int:
        return self.returncode

    def kill(self) -> None:
        self.returncode = -9


class TestRunTurn:
    def test_missing_goose_binary_raises_agent_error(self, goose_mod, monkeypatch):
        monkeypatch.setattr("shutil.which", lambda _: None)
        options = goose_mod.GooseAgentOptions(recipe_path=None)

        with pytest.raises(goose_mod.AgentError, match="goose"):
            asyncio.run(goose_mod.run_turn("hello", options, conversation_id="conv-1"))

    def test_extracts_text_and_tool_calls_from_stream_json(self, goose_mod, monkeypatch):
        monkeypatch.setattr("shutil.which", lambda _: "/usr/local/bin/goose")
        monkeypatch.delenv("GCP_PROJECT_ID", raising=False)
        monkeypatch.delenv("GCP_LOCATION", raising=False)
        monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "demo-proj")
        monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "global")

        ndjson = [
            json.dumps(
                {
                    "type": "message",
                    "message": {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "toolRequest",
                                "id": "call-1",
                                "toolCall": {
                                    "status": "success",
                                    "value": {
                                        "name": "weather__get_weather",
                                        "arguments": {"city": "San Francisco"},
                                    },
                                },
                            }
                        ],
                    },
                }
            ).encode("utf-8")
            + b"\n",
            json.dumps(
                {
                    "type": "message",
                    "message": {
                        "role": "user",
                        "content": [
                            {
                                "type": "toolResponse",
                                "id": "call-1",
                                "toolResult": {
                                    "status": "success",
                                    "value": [
                                        {
                                            "type": "text",
                                            "text": "It's 60 degrees and foggy.",
                                        }
                                    ],
                                },
                            }
                        ],
                    },
                }
            ).encode("utf-8")
            + b"\n",
            json.dumps(
                {
                    "type": "message",
                    "message": {
                        "role": "assistant",
                        "content": [
                            {"type": "text", "text": "It is 60 degrees and foggy in SF."}
                        ],
                    },
                }
            ).encode("utf-8")
            + b"\n",
            json.dumps({"type": "complete", "total_tokens": 42}).encode("utf-8") + b"\n",
        ]

        captured: dict = {}

        async def fake_exec(*args, **kwargs):  # ruff: ignore[unused-async]
            captured["args"] = args
            captured["env"] = kwargs.get("env", {})
            return _FakeProcess(ndjson, returncode=0)

        monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
        options = goose_mod.GooseAgentOptions(
            provider="gcp_vertex_ai",
            model="gemini-3.1-pro-preview",
            recipe_path=None,
        )

        reply = asyncio.run(
            goose_mod.run_turn(
                "What is the weather in SF?", options, conversation_id="conv-99"
            )
        )

        assert "60 degrees and foggy" in reply.text
        assert len(reply.tool_calls) == 1
        assert reply.tool_calls[0]["name"] == "weather__get_weather"
        assert reply.tool_calls[0]["args"] == {"city": "San Francisco"}
        assert captured["env"].get("GCP_PROJECT_ID") == "demo-proj"
        assert captured["env"].get("GCP_LOCATION") == "global"
