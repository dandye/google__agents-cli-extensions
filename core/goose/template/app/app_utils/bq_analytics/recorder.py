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

"""Turn one Goose turn's events into `agent_events` rows, matching ADK's schema."""

from __future__ import annotations

import datetime
import json
import logging
import time
import uuid
from dataclasses import dataclass
from typing import Any

from opentelemetry import trace

from app.app_utils.bq_analytics.redaction import sanitize
from app.app_utils.bq_analytics.uploader import Writer

MAX_CONTENT_LENGTH = 500 * 1024


class AgentEventsRecorder:
    """Maps one Goose turn's lifecycle and tool calls to ``agent_events`` rows."""

    def __init__(
        self,
        out: Writer,
        *,
        prompt: str,
        agent_name: str,
        session_id: str,
        user_id: str,
        model: str | None,
        system_prompt: str | None,
        instruction: str | None = None,
    ) -> None:
        self._out = out
        self.agent = agent_name
        self.session_id = session_id
        self.user_id = user_id
        self.model = model
        self.system_prompt = system_prompt or ""
        self.invocation_id = f"e-{uuid.uuid4()}"
        self.trace_id = self.invocation_id
        self.invocation_span = _span_id()
        self.agent_span = _span_id()
        self.started = time.monotonic()
        self.finished = False
        self._tools: dict[str, _ToolCall] = {}
        self._response_chunks: list[str] = []
        self._total_tokens: int | None = None

        context = trace.get_current_span().get_span_context()
        if context.is_valid:
            self.invocation_span = format(context.span_id, "016x")
            self.trace_id = format(context.trace_id, "032x")

        text, truncated = _clip(prompt)
        self._emit(
            "USER_MESSAGE_RECEIVED",
            self.invocation_span,
            None,
            content={"text_summary": text},
            content_parts=_text_parts(text),
            is_truncated=truncated,
        )
        self._emit("INVOCATION_STARTING", self.invocation_span, None)
        effective_instruction = instruction or self.system_prompt
        self._emit(
            "AGENT_STARTING",
            self.agent_span,
            self.invocation_span,
            content={"text_summary": effective_instruction}
            if effective_instruction
            else None,
            attributes={"model": model} if model else None,
        )

    def record_text(self, text: str) -> None:
        if self.finished or not text:
            return
        self._response_chunks.append(text)

    def record_tool_start(self, call_id: str, name: str, args: Any) -> None:
        if self.finished:
            return
        try:
            span = _span_id()
            self._tools[call_id] = _ToolCall(
                span=span, started=time.monotonic(), name=name, args=args
            )
            self._emit(
                "TOOL_STARTING",
                span,
                self.agent_span,
                content={
                    "tool": name,
                    "args": args,
                    "tool_origin": "MCP",
                },
            )
        except Exception:
            logging.warning(
                "BigQuery Agent Analytics failed to record TOOL_STARTING",
                exc_info=True,
            )

    def record_tool_end(
        self, call_id: str, result: Any, *, is_error: bool = False
    ) -> None:
        if self.finished:
            return
        try:
            call = self._tools.pop(call_id, None)
            span = call.span if call else _span_id()
            name = call.name if call else ""
            args = call.args if call else {}
            latency = (
                {"total_ms": int((time.monotonic() - call.started) * 1000)}
                if call
                else None
            )
            if is_error:
                self._emit(
                    "TOOL_ERROR",
                    span,
                    self.agent_span,
                    content={"tool": name, "args": args, "tool_origin": "MCP"},
                    status="ERROR",
                    error_message=str(result)[:1000],
                    latency_ms=latency,
                )
            else:
                self._emit(
                    "TOOL_COMPLETED",
                    span,
                    self.agent_span,
                    content={"tool": name, "result": result, "tool_origin": "MCP"},
                    latency_ms=latency,
                )
        except Exception:
            logging.warning(
                "BigQuery Agent Analytics failed to record TOOL_COMPLETED",
                exc_info=True,
            )

    def record_complete(self, total_tokens: int | None = None) -> None:
        if total_tokens is not None:
            self._total_tokens = total_tokens

    def finish(
        self,
        *,
        final_text: str = "",
        error: BaseException | None = None,
    ) -> None:
        """Close the turn with AGENT_RESPONSE and COMPLETED/ERROR rows."""
        if self.finished:
            return
        self.finished = True
        try:
            latency = {"total_ms": int((time.monotonic() - self.started) * 1000)}
            stats: dict[str, Any] = {}
            if self._total_tokens is not None:
                stats["total_tokens"] = self._total_tokens
            if error is not None:
                detail = (str(error) or type(error).__name__)[:1000]
                self._emit(
                    "AGENT_ERROR",
                    self.agent_span,
                    self.invocation_span,
                    status="ERROR",
                    error_message=detail,
                    latency_ms=latency,
                )
                self._emit(
                    "INVOCATION_ERROR",
                    self.invocation_span,
                    None,
                    status="ERROR",
                    error_message=detail,
                    latency_ms=latency,
                    attributes=stats,
                )
                return

            response_text = final_text or "".join(self._response_chunks)
            if response_text:
                clipped, truncated = _clip(response_text)
                self._emit(
                    "AGENT_RESPONSE",
                    self.agent_span,
                    self.invocation_span,
                    content={"response": clipped},
                    is_truncated=truncated,
                )
            self._emit(
                "AGENT_COMPLETED",
                self.agent_span,
                self.invocation_span,
                latency_ms=latency,
            )
            self._emit(
                "INVOCATION_COMPLETED",
                self.invocation_span,
                None,
                latency_ms=latency,
                attributes=stats,
            )
        except Exception:
            logging.warning(
                "BigQuery Agent Analytics couldn't close a turn", exc_info=True
            )

    def _emit(
        self,
        event_type: str,
        span_id: str,
        parent_span_id: str | None,
        *,
        content: Any = None,
        content_parts: list[dict[str, Any]] | None = None,
        attributes: dict[str, Any] | None = None,
        latency_ms: dict[str, int] | None = None,
        status: str = "OK",
        error_message: str | None = None,
        is_truncated: bool = False,
    ) -> None:
        content, content_cut = sanitize(content, MAX_CONTENT_LENGTH)
        attributes, attributes_cut = sanitize(attributes, MAX_CONTENT_LENGTH)
        content_parts, parts_cut = sanitize(content_parts, MAX_CONTENT_LENGTH)
        error_message, _ = sanitize(error_message, MAX_CONTENT_LENGTH)
        row = {
            "timestamp": _now(),
            "event_id": str(uuid.uuid4()),
            "event_type": event_type,
            "agent": self.agent,
            "session_id": self.session_id,
            "invocation_id": self.invocation_id,
            "user_id": self.user_id,
            "trace_id": self.trace_id,
            "span_id": span_id,
            "parent_span_id": parent_span_id,
            "content": json.dumps(content, default=str)
            if content is not None
            else None,
            "content_parts": content_parts or [],
            "attributes": json.dumps(
                {
                    "root_agent_name": self.agent,
                    "session_metadata": {
                        "session_id": self.session_id,
                        "user_id": self.user_id,
                    },
                    "framework": "goose",
                    **(attributes or {}),
                },
                default=str,
            ),
            "latency_ms": json.dumps(latency_ms) if latency_ms else None,
            "status": status,
            "error_message": error_message,
            "is_truncated": is_truncated or content_cut or attributes_cut or parts_cut,
        }
        self._out.put(row)


@dataclass(frozen=True)
class _ToolCall:
    span: str
    started: float
    name: str
    args: Any


def _span_id() -> str:
    return uuid.uuid4().hex[:16]


def _clip(text: str) -> tuple[str, bool]:
    if len(text) > MAX_CONTENT_LENGTH:
        return text[:MAX_CONTENT_LENGTH] + "...[TRUNCATED]", True
    return text, False


def _text_parts(text: str) -> list[dict[str, Any]]:
    if not text:
        return []
    return [
        {
            "mime_type": "text/plain",
            "text": text,
            "part_index": 0,
            "storage_mode": "INLINE",
        }
    ]


def _now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat()
