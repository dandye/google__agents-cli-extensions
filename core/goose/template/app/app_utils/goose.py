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

"""Run ``root_agent`` through the Goose CLI (``goose run --output-format stream-json``).

``stream_turn`` runs one turn and yields every parsed JSON event from Goose's
stream-json output; ``run_turn`` runs one turn to completion and returns a
``TurnReply`` with the final text, tool calls, and session identifier.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import os
import shutil
import weakref
from collections.abc import AsyncIterator, Mapping
from contextlib import ExitStack, aclosing
from pathlib import Path
from typing import Any

import anyio
from dotenv import load_dotenv
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from app.app_utils import bq_analytics
from app.app_utils.conversation import current_conversation, current_user
from app.app_utils.telemetry import metrics
from app.app_utils.telemetry.config import agent_name
from app.app_utils.telemetry.traces import system_prompt_attributes

__all__ = [
    "DISALLOWED_ENV_KEYS",
    "AgentError",
    "GooseAgentOptions",
    "TurnReply",
    "build_goose_command",
    "configure_model_access",
    "current_conversation",
    "current_user",
    "extract_error",
    "extract_text",
    "extract_tool_calls",
    "extract_tool_results",
    "parse_stream_json_line",
    "run_turn",
    "sanitize_extension_envs",
    "stream_turn",
]

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_PROVIDER = "gcp_vertex_ai"
DEFAULT_MODEL = "gemini-3.1-pro-preview"
DEFAULT_LOCATION = "global"

# Mirrors Goose's Envs::DISALLOWED_KEYS (31 keys) that Goose refuses to pass to
# stdio MCP extensions to prevent dynamic-linker and interpreter injection.
DISALLOWED_ENV_KEYS: frozenset[str] = frozenset(
    {
        "BASH_ENV",
        "BINARY_PATH",
        "DYLD_FALLBACK_LIBRARY_PATH",
        "DYLD_INSERT_LIBRARIES",
        "DYLD_LIBRARY_PATH",
        "ENV",
        "GCONV_PATH",
        "GEM_PATH",
        "GOPATH",
        "HOSTALIASES",
        "IFS",
        "LD_AUDIT",
        "LD_LIBRARY_PATH",
        "LD_PRELOAD",
        "LOCALDOMAIN",
        "LOCPATH",
        "MALLOC_CONF",
        "NODE_OPTIONS",
        "NODE_PATH",
        "PATH",
        "PERL5LIB",
        "PERL5OPT",
        "PROMPT_COMMAND",
        "PYTHONHOME",
        "PYTHONPATH",
        "PYTHONSTARTUP",
        "RES_OPTIONS",
        "RUBYLIB",
        "RUBYOPT",
        "SHELL",
        "SHELLOPTS",
    }
)

# Serializes turns of one conversation so two concurrent turns cannot race on
# the same Goose session transcript.
_turn_locks: weakref.WeakValueDictionary[str, anyio.Lock] = (
    weakref.WeakValueDictionary()
)
# Conversations that have completed at least one turn in this process.
_known_sessions: set[str] = set()

_tracer = trace.get_tracer(__name__)


class AgentError(RuntimeError):
    """The Goose turn failed, or could not start because a preflight check failed."""


@dataclasses.dataclass
class TurnReply:
    """What one Goose turn produced: the reply text, tool calls, and session id."""

    text: str = ""
    tool_calls: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    session_id: str | None = None


@dataclasses.dataclass
class GooseAgentOptions:
    """Configuration for running an agent turn through the Goose CLI."""

    provider: str = DEFAULT_PROVIDER
    model: str = DEFAULT_MODEL
    recipe_path: Path | None = None
    system_prompt: str | None = None
    max_turns: int = 10
    extensions: list[str] = dataclasses.field(default_factory=list)
    streamable_http_extensions: list[str] = dataclasses.field(default_factory=list)
    env: dict[str, str] = dataclasses.field(default_factory=dict)
    cwd: str | Path | None = None
    cli_path: str | None = None
    no_profile: bool = True
    output_format: dict[str, Any] | None = None


def sanitize_extension_envs(envs: Mapping[str, str]) -> dict[str, str]:
    """Return a copy of ``envs`` with Goose's ``DISALLOWED_ENV_KEYS`` removed."""
    return {
        key: value
        for key, value in envs.items()
        if key.upper() not in DISALLOWED_ENV_KEYS
    }


def parse_stream_json_line(line: str) -> dict[str, Any] | None:
    """Parse one NDJSON line from ``goose run --output-format stream-json``.

    Returns ``None`` for blank lines or non-JSON diagnostic output.
    """
    stripped = line.strip()
    if not stripped or not stripped.startswith("{"):
        return None
    try:
        parsed = json.loads(stripped)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def build_goose_command(
    prompt: str,
    options: GooseAgentOptions,
    conversation_id: str,
    resume: bool = False,
) -> list[str]:
    """Build the ``goose run`` argv list for one turn."""
    cli = options.cli_path or "goose"
    provider = options.provider or os.environ.get("GOOSE_PROVIDER", DEFAULT_PROVIDER)
    model = options.model or os.environ.get("GOOSE_MODEL", DEFAULT_MODEL)
    cmd = [
        cli,
        "run",
        "--text",
        prompt,
        "--output-format",
        "stream-json",
        "--provider",
        provider,
        "--model",
        model,
        "--max-turns",
        str(options.max_turns),
    ]
    if options.no_profile:
        cmd.append("--no-profile")

    recipe = _resolve_recipe_path(options.recipe_path)
    if recipe is not None:
        cmd.extend(["--recipe", str(recipe)])

    if options.system_prompt:
        cmd.extend(["--system", options.system_prompt])

    if conversation_id:
        cmd.extend(["--name", conversation_id])
        if resume:
            cmd.append("--resume")

    for extension in options.extensions:
        cmd.extend(["--with-extension", extension])

    for url in options.streamable_http_extensions:
        cmd.extend(["--with-streamable-http-extension", url])

    return cmd


def configure_model_access() -> None:
    """Configure Vertex AI / Goose environment variables using ADC.

    Mirrors ``GOOGLE_CLOUD_PROJECT`` to ``GCP_PROJECT_ID`` and
    ``GOOGLE_CLOUD_LOCATION`` to ``GCP_LOCATION`` (defaulting to ``global``).
    """
    load_dotenv()
    os.environ.setdefault("GOOSE_PROVIDER", DEFAULT_PROVIDER)
    os.environ.setdefault("GOOSE_MODEL", DEFAULT_MODEL)
    location = os.environ.get("GOOGLE_CLOUD_LOCATION") or DEFAULT_LOCATION
    os.environ.setdefault("GOOGLE_CLOUD_LOCATION", location)
    os.environ.setdefault("GCP_LOCATION", location)

    project = os.environ.get("GOOGLE_CLOUD_PROJECT") or os.environ.get("GCP_PROJECT_ID")
    if not project:
        try:
            import google.auth

            _, project = google.auth.default()
        except Exception as err:
            logging.debug("ADC project lookup skipped: %s", err)
    if project:
        os.environ.setdefault("GOOGLE_CLOUD_PROJECT", project)
        os.environ.setdefault("GCP_PROJECT_ID", project)


async def stream_turn(
    prompt: str,
    options: GooseAgentOptions,
    conversation_id: str,
    user_id: str | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """Run one Goose CLI turn and yield each parsed stream-json event dict."""
    configure_model_access()
    cli_name = options.cli_path or "goose"
    resolved_cli = shutil.which(cli_name)
    if resolved_cli is None:
        raise AgentError(
            f"Goose CLI binary {cli_name!r} was not found on PATH. "
            "Install Goose from https://github.com/block/goose/releases "
            "(or install it in the Dockerfile) and ensure `goose` is on PATH."
        )

    scoped_key = f"{user_id}\x00{conversation_id}" if user_id else conversation_id
    memory_user = user_id or f"A2A_USER_{conversation_id}"
    current_agent = agent_name()

    async with _turn_locks.setdefault(scoped_key, anyio.Lock()):
        resume = scoped_key in _known_sessions
        cmd = build_goose_command(prompt, options, conversation_id, resume=resume)
        cmd[0] = resolved_cli

        env = _subprocess_env(options)
        cwd = str(options.cwd) if options.cwd else str(PROJECT_ROOT)

        with ExitStack() as cleanup:
            cleanup.callback(
                current_conversation.reset, current_conversation.set(scoped_key)
            )
            cleanup.callback(current_user.reset, current_user.set(memory_user))

            span_attrs: dict[str, Any] = {
                "gen_ai.operation.name": "invoke_agent",
                "gen_ai.agent.name": current_agent,
                "gen_ai.request.model": options.model,
                "gen_ai.provider.name": options.provider,
                "gen_ai.conversation.id": conversation_id,
                **system_prompt_attributes(options.system_prompt),
            }
            with _tracer.start_as_current_span(
                f"invoke_agent {current_agent}", attributes=span_attrs
            ) as span:
                recorder = bq_analytics.start_turn(
                    prompt,
                    options,
                    conversation_id,
                    conversation_id,
                    user_id,
                    current_agent,
                    instruction=options.system_prompt,
                )
                error: BaseException | None = None
                text_parts: list[str] = []
                tool_count = 0
                inference_count = 0
                process: asyncio.subprocess.Process | None = None
                try:
                    process = await asyncio.create_subprocess_exec(
                        *cmd,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                        cwd=cwd,
                        env=env,
                    )
                    assert process.stdout is not None
                    assert process.stderr is not None

                    async for raw_line in process.stdout:
                        event = parse_stream_json_line(
                            raw_line.decode("utf-8", errors="replace")
                        )
                        if event is None:
                            continue
                        err_msg = extract_error(event)
                        if err_msg:
                            raise AgentError(f"Goose turn failed: {err_msg}")

                        text = extract_text(event)
                        if text:
                            text_parts.append(text)
                            inference_count = max(inference_count, 1)
                            if recorder is not None:
                                recorder.record_text(text)

                        for call in extract_tool_calls(event):
                            tool_count += 1
                            if recorder is not None:
                                recorder.record_tool_start(
                                    call["id"], call["name"], call["args"]
                                )

                        for result in extract_tool_results(event):
                            if recorder is not None:
                                recorder.record_tool_end(
                                    result["id"],
                                    result["result"],
                                    is_error=result["is_error"],
                                )

                        if event.get("type") == "complete":
                            total_tokens = event.get("total_tokens")
                            if isinstance(total_tokens, int) and recorder is not None:
                                recorder.record_complete(total_tokens)

                        yield event

                    stderr_bytes = await process.stderr.read()
                    returncode = await process.wait()
                    if returncode != 0:
                        stderr_text = stderr_bytes.decode(
                            "utf-8", errors="replace"
                        ).strip()
                        detail = stderr_text or f"exit code {returncode}"
                        raise AgentError(f"Goose CLI failed: {detail}")

                    _known_sessions.add(scoped_key)
                except BaseException as exc:
                    error = exc
                    span.record_exception(exc)
                    span.set_status(Status(StatusCode.ERROR, str(exc)))
                    raise
                finally:
                    if process is not None and process.returncode is None:
                        process.terminate()
                        try:
                            await asyncio.wait_for(process.wait(), timeout=5.0)
                        except TimeoutError:
                            process.kill()
                            await process.wait()
                    metrics.record_call_counts(
                        [(current_agent, max(inference_count, 1), tool_count)]
                    )
                    if recorder is not None:
                        recorder.finish(
                            final_text="".join(text_parts),
                            error=None if isinstance(error, GeneratorExit) else error,
                        )


async def run_turn(
    prompt: str,
    options: GooseAgentOptions,
    conversation_id: str,
    user_id: str | None = None,
) -> TurnReply:
    """Run one Goose turn to completion and return its ``TurnReply``."""
    reply = TurnReply(session_id=conversation_id)
    text_chunks: list[str] = []
    calls_by_id: dict[str, dict[str, Any]] = {}

    async with aclosing(
        stream_turn(prompt, options, conversation_id, user_id=user_id)
    ) as stream:
        async for event in stream:
            if isinstance(event.get("session_id"), str) and event["session_id"]:
                reply.session_id = event["session_id"]

            text = extract_text(event)
            if text:
                text_chunks.append(text)

            for call in extract_tool_calls(event):
                entry = {
                    "id": call["id"],
                    "name": call["name"],
                    "args": call["args"],
                }
                reply.tool_calls.append(entry)
                if call["id"]:
                    calls_by_id[call["id"]] = entry

            for result in extract_tool_results(event):
                target = calls_by_id.get(result["id"])
                if target is not None and "result" not in target:
                    target["result"] = result["result"]

    reply.text = "".join(text_chunks).strip()
    return reply


def extract_text(event: Mapping[str, Any]) -> str:
    """Extract assistant text from one Goose stream-json event."""
    kind = event.get("type")
    if kind == "text" and isinstance(event.get("text"), str):
        return event["text"]
    if kind != "message":
        return ""
    message = event.get("message")
    if not isinstance(message, Mapping):
        return ""
    role = message.get("role")
    if role not in (None, "assistant"):
        return ""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for item in content:
        if isinstance(item, Mapping) and item.get("type") == "text":
            text = item.get("text")
            if isinstance(text, str):
                parts.append(text)
    return "".join(parts)


def extract_tool_calls(event: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Extract tool call requests from one Goose stream-json event."""
    calls: list[dict[str, Any]] = []
    kind = event.get("type")
    if kind in ("tool_call", "toolRequest", "tool_use"):
        name = str(event.get("name") or "")
        if name:
            calls.append(
                {
                    "id": str(event.get("id") or ""),
                    "name": name,
                    "args": event.get("args") or event.get("arguments") or {},
                }
            )
        return calls

    if kind != "message":
        return calls
    message = event.get("message")
    if not isinstance(message, Mapping):
        return calls
    content = message.get("content")
    if not isinstance(content, list):
        return calls
    for item in content:
        if not isinstance(item, Mapping):
            continue
        item_type = item.get("type")
        if item_type == "toolRequest":
            tool_call = item.get("toolCall")
            if isinstance(tool_call, Mapping):
                value = (
                    tool_call.get("value")
                    if isinstance(tool_call.get("value"), Mapping)
                    else tool_call
                )
                name = str(value.get("name") or "")
                args = value.get("arguments") or value.get("args") or {}
                if name:
                    calls.append(
                        {"id": str(item.get("id") or ""), "name": name, "args": args}
                    )
        elif item_type == "tool_use":
            name = str(item.get("name") or "")
            if name:
                calls.append(
                    {
                        "id": str(item.get("id") or ""),
                        "name": name,
                        "args": item.get("input") or item.get("args") or {},
                    }
                )
    return calls


def extract_tool_results(event: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Extract tool responses from one Goose stream-json event."""
    results: list[dict[str, Any]] = []
    kind = event.get("type")
    if kind in ("tool_result", "toolResponse"):
        results.append(
            {
                "id": str(event.get("id") or event.get("tool_use_id") or ""),
                "result": _flatten_tool_output(
                    event.get("result") or event.get("content") or ""
                ),
                "is_error": bool(event.get("is_error") or event.get("isError")),
            }
        )
        return results

    if kind != "message":
        return results
    message = event.get("message")
    if not isinstance(message, Mapping):
        return results
    content = message.get("content")
    if not isinstance(content, list):
        return results
    for item in content:
        if not isinstance(item, Mapping):
            continue
        item_type = item.get("type")
        if item_type == "toolResponse":
            tool_result = item.get("toolResult")
            is_error = False
            payload: Any = ""
            if isinstance(tool_result, Mapping):
                status = tool_result.get("status")
                if status == "error":
                    is_error = True
                    payload = tool_result.get("error") or tool_result.get("value") or ""
                else:
                    value = tool_result.get("value")
                    if isinstance(value, Mapping):
                        is_error = bool(value.get("isError"))
                        payload = value.get("content", value)
                    else:
                        payload = value if value is not None else tool_result
            results.append(
                {
                    "id": str(item.get("id") or ""),
                    "result": _flatten_tool_output(payload),
                    "is_error": is_error,
                }
            )
        elif item_type == "tool_result":
            results.append(
                {
                    "id": str(item.get("tool_use_id") or item.get("id") or ""),
                    "result": _flatten_tool_output(item.get("content") or ""),
                    "is_error": bool(item.get("is_error")),
                }
            )
    return results


def extract_error(event: Mapping[str, Any]) -> str | None:
    """Return the error message if ``event`` represents a stream error."""
    if event.get("type") == "error":
        detail = event.get("error") or event.get("message") or "unknown Goose error"
        return str(detail)
    return None


def _flatten_tool_output(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        texts = [
            str(item.get("text", ""))
            for item in value
            if isinstance(item, Mapping) and "text" in item
        ]
        if texts:
            return "".join(texts)
        return json.dumps(value, default=str)
    if isinstance(value, Mapping):
        if "text" in value and isinstance(value["text"], str):
            return value["text"]
        if "content" in value:
            return _flatten_tool_output(value["content"])
        return json.dumps(value, default=str)
    return str(value) if value is not None else ""


def _resolve_recipe_path(recipe_path: Path | None) -> Path | None:
    if recipe_path is None:
        return None
    candidate = Path(recipe_path)
    if candidate.is_file():
        return candidate
    if not candidate.is_absolute():
        project_candidate = PROJECT_ROOT / candidate
        if project_candidate.is_file():
            return project_candidate
    return None


def _subprocess_env(options: GooseAgentOptions) -> dict[str, str]:
    env = dict(os.environ)
    env.update(sanitize_extension_envs(options.env))
    env["GOOSE_PROVIDER"] = options.provider
    env["GOOSE_MODEL"] = options.model
    location = (
        env.get("GCP_LOCATION") or env.get("GOOGLE_CLOUD_LOCATION") or DEFAULT_LOCATION
    )
    env["GOOGLE_CLOUD_LOCATION"] = location
    env["GCP_LOCATION"] = location
    project = env.get("GCP_PROJECT_ID") or env.get("GOOGLE_CLOUD_PROJECT")
    if project:
        env["GOOGLE_CLOUD_PROJECT"] = project
        env["GCP_PROJECT_ID"] = project
    return env
