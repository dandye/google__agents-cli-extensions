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

"""The server's spans: OpenTelemetry TracerProvider exported to Cloud Trace."""

from __future__ import annotations

import os
from typing import Any

from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from opentelemetry.trace import NoOpTracer
from opentelemetry.util.genai.types import TextPart
from opentelemetry.util.genai.utils import gen_ai_json_dumps

from app.app_utils.telemetry import config


def setup_cloud_tracing(
    credentials: Any, resource: Any, project_id: str
) -> TracerProvider:
    """A tracer provider that names the agent's spans and exports them to Cloud Trace."""
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
        OTLPSpanExporter,
    )
    from opentelemetry.sdk.resources import OTELResourceDetector, Resource
    from opentelemetry.sdk.trace.export import BatchSpanProcessor
    from opentelemetry.sdk.trace.sampling import ALWAYS_ON

    # Cloud Run and Agent Runtime front ends usually mark traceparent not
    # sampled, so a parent-based sampler would drop every span.
    sampler = None if os.environ.get("OTEL_TRACES_SAMPLER") else ALWAYS_ON
    # Spans only: logs and metrics need the detected resource to map to their
    # Cloud Logging and Cloud Monitoring resources.
    span_resource = resource.merge(
        Resource(config.agent_runtime_attributes(project_id))
    ).merge(OTELResourceDetector().detect())
    tracer_provider = _TracerProvider(resource=span_resource, sampler=sampler)
    tracer_provider.add_span_processor(AgentNameProcessor(config.agent_name()))
    session, upstream = config.telemetry_session(credentials)
    tracer_provider.add_span_processor(
        BatchSpanProcessor(
            OTLPSpanExporter(session=session, endpoint=f"{upstream}/v1/traces")
        )
    )
    return tracer_provider


class AgentNameProcessor(SpanProcessor):
    """Adds gen_ai.agent.name to GenAI spans when unset."""

    def __init__(self, agent_name: str) -> None:
        self._agent_name = agent_name

    def on_start(self, span: Any, parent_context: Any = None) -> None:
        attributes = span.attributes or {}
        if "gen_ai.operation.name" not in attributes:
            return
        if "gen_ai.agent.name" not in attributes:
            span.set_attribute("gen_ai.agent.name", self._agent_name)


def system_prompt_attributes(system_prompt: str | None) -> dict[str, str]:
    """The turn span's record of the system prompt the model got, as ADK's.

    Empty unless content capture is on.
    """
    if not system_prompt or not config.capture_content():
        return {}
    return {
        "gen_ai.system_instructions": gen_ai_json_dumps(
            [TextPart(content=system_prompt)]
        )
    }


# BigQuery spans come from BigQuery Agent Analytics' own writes.
_UNRECORDED_SCOPES = ("google.cloud.bigquery",)


class _TracerProvider(TracerProvider):
    """Gives _UNRECORDED_SCOPES no-op tracers so child spans keep a valid parent."""

    def get_tracer(self, instrumenting_module_name: str, *args: Any, **kwargs: Any):
        if instrumenting_module_name.startswith(_UNRECORDED_SCOPES):
            return NoOpTracer()
        return super().get_tracer(instrumenting_module_name, *args, **kwargs)
