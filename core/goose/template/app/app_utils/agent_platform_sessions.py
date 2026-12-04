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

"""Sessions kept in Agent Platform Sessions, selected by ``SESSION_TYPE``.

``settings.SESSION_TYPE`` (from ``--session-type`` at scaffold time, overridable
by ``SESSION_TYPE`` in the environment) selects the backend (``in_memory``,
``cloud_sql``, or ``agent_platform_sessions``).
"""

from __future__ import annotations

import asyncio
import datetime
import json
import logging
import os
import threading
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any

import anyio
from google.api_core.client_options import ClientOptions
from google.api_core.exceptions import AlreadyExists, InvalidArgument, NotFound
from google.auth.transport import mtls
from google.cloud.aiplatform_v1 import (
    AppendEventRequest,
    Content,
    CreateSessionRequest,
    ListEventsRequest,
    ListSessionsRequest,
    Session,
    SessionEvent,
    SessionServiceAsyncClient,
)

from app.app_utils import settings
from app.app_utils.goose import AgentError
from app.app_utils.telemetry.config import agent_name, on_agent_runtime

SESSION_TYPES = ("in_memory", "cloud_sql", "agent_platform_sessions")

_client: SessionServiceAsyncClient | None = None
_client_loop: asyncio.AbstractEventLoop | None = None
_engine_name: str | None = None
_engine_lock = threading.Lock()
_last_seq: dict[str, int] = {}


class SessionExistsError(Exception):
    """A session with the id exists already."""


def session_type() -> str:
    """The configured session backend."""
    for raw in (os.environ.get("SESSION_TYPE", ""), settings.SESSION_TYPE):
        value = raw.strip()
        if value and value != "none" and "{{" not in value:
            if value not in SESSION_TYPES:
                raise AgentError(
                    f"Invalid SESSION_TYPE={value!r}. "
                    f"Valid options: {', '.join(SESSION_TYPES)}."
                )
            return value
    if os.environ.get("INSTANCE_CONNECTION_NAME") and os.environ.get("DB_PASS"):
        return "cloud_sql"
    if on_agent_runtime():
        return "agent_platform_sessions"
    return "in_memory"


def enabled() -> bool:
    """Whether sessions go to Agent Platform Sessions."""
    return session_type() == "agent_platform_sessions"


async def create_session(
    user_id: str,
    session_id: str | None = None,
    state: Mapping[str, Any] | None = None,
) -> Session:
    """Create a session; the API picks its id when ``session_id`` is None."""
    request = CreateSessionRequest(
        parent=await _engine(),
        session=Session(
            user_id=user_id,
            display_name=agent_name(),
            session_state=dict(state or {}),
        ),
        session_id=session_id or "",
    )
    try:
        operation = await _api().create_session(request=request)
        return await operation.result()
    except (AlreadyExists, InvalidArgument) as err:
        if isinstance(err, InvalidArgument) and "already exists" not in str(err):
            raise
        raise SessionExistsError(f"Session {session_id} exists already.") from err


async def ensure_session(user_id: str, session_id: str) -> None:
    """Create the user's session unless it exists."""
    if await get_session(user_id, session_id) is not None:
        return
    try:
        await create_session(user_id, session_id)
    except SessionExistsError as err:
        if await get_session(user_id, session_id) is None:
            raise AgentError(f"Session {session_id} is another user's.") from err


async def get_session(user_id: str, session_id: str) -> Session | None:
    """The user's session, or None when it doesn't exist or is another user's."""
    try:
        session = await _api().get_session(name=await _name(session_id))
    except NotFound:
        return None
    return session if session.user_id == user_id else None


async def list_sessions(user_id: str) -> list[Session]:
    escaped = user_id.replace("\\", "\\\\").replace('"', '\\"')
    pager = await _api().list_sessions(
        request=ListSessionsRequest(
            parent=await _engine(), filter=f'user_id="{escaped}"'
        )
    )
    return [session async for session in pager]


async def delete_session(session_id: str) -> None:
    operation = await _api().delete_session(name=await _name(session_id))
    await operation.result()
    _last_seq.pop(session_id, None)


async def append_views(session_id: str, views: Sequence[Mapping[str, Any]]) -> None:
    """Append ``async_stream_query`` events, so readers of the session see them."""
    for view in views:
        event = SessionEvent(
            author=view["author"],
            invocation_id=view["invocation_id"],
            timestamp=_at(_next_seq(session_id)),
            raw_event=dict(view),
        )
        if content := view.get("content"):
            event.content = Content.from_json(
                json.dumps(content), ignore_unknown_fields=True
            )
        if error_code := view.get("error_code"):
            event.error_code = error_code
            event.error_message = view.get("error_message", "")
        await _append(session_id, event)


async def views(session_id: str) -> list[dict[str, Any]]:
    """The views of the session, in the order they were appended."""
    return [view async for view in _events(session_id) if view]


def session_json(session: Session, events: Sequence[Mapping[str, Any]]) -> dict:
    """A session as Agent Runtime's session methods return it."""
    return {
        "id": session.name.split("/")[-1],
        "app_name": agent_name(),
        "user_id": session.user_id,
        "state": Session.to_dict(session).get("session_state") or {},
        "events": list(events),
        "last_update_time": session.update_time.timestamp(),
    }


async def _append(session_id: str, event: SessionEvent) -> None:
    await _api().append_event(
        request=AppendEventRequest(name=await _name(session_id), event=event)
    )


async def _events(session_id: str) -> AsyncIterator[dict[str, Any] | None]:
    pager = await _api().list_events(
        request=ListEventsRequest(parent=await _name(session_id), order_by="timestamp")
    )
    async for event in pager:
        data = SessionEvent.to_dict(event)
        yield data.get("raw_event")


def _api() -> SessionServiceAsyncClient:
    global _client, _client_loop
    loop = asyncio.get_running_loop()
    if _client is None or _client_loop is not loop:
        _client = SessionServiceAsyncClient(client_options=_client_options())
        _client_loop = loop
    return _client


def _client_options() -> ClientOptions:
    location = _location()
    if mtls.should_use_client_cert() and mtls.has_default_client_cert_source():
        return ClientOptions(
            api_endpoint=f"{location}-aiplatform.mtls.googleapis.com",
            client_cert_source=mtls.default_client_cert_source(),
        )
    return ClientOptions(api_endpoint=f"{location}-aiplatform.googleapis.com")


def _location() -> str:
    if location := os.environ.get("GOOGLE_CLOUD_AGENT_ENGINE_LOCATION"):
        return location
    location = os.environ.get("GOOGLE_CLOUD_LOCATION")
    if location and location != "global":
        return location
    return "us-east1"


async def _engine() -> str:
    if engine_id := os.environ.get("GOOGLE_CLOUD_AGENT_ENGINE_ID"):
        project = os.environ.get("GOOGLE_CLOUD_PROJECT")
        if not project:
            import google.auth

            _, project = await anyio.to_thread.run_sync(google.auth.default)
        if not project:
            raise AgentError(
                "No Google Cloud project; set GOOGLE_CLOUD_PROJECT for Agent Platform Sessions."
            )
        return (
            f"projects/{project}/locations/{_location()}/reasoningEngines/{engine_id}"
        )
    return await anyio.to_thread.run_sync(_resolve_engine)


def _resolve_engine() -> str:
    global _engine_name
    with _engine_lock:
        if _engine_name is None:
            _engine_name = _find_or_create_engine()
        return _engine_name


def _find_or_create_engine() -> str:
    import agentplatform

    name = os.environ.get("AGENT_ENGINE_SESSION_NAME") or agent_name()
    client = agentplatform.Client(location=_location())
    found = list(client.runtimes.list(config={"filter": f"display_name={name}"}))
    if found:
        return found[0].api_resource.name
    logging.info("Creating Agent Runtime %r for Agent Platform Sessions", name)
    return client.runtimes.create(config={"display_name": name}).api_resource.name


async def _name(session_id: str) -> str:
    if "/" in session_id:
        raise InvalidArgument(f"Invalid session id {session_id!r}.")
    return f"{await _engine()}/sessions/{session_id}"


def _next_seq(session_id: str) -> int:
    seq = max(time.time_ns() // 1_000_000, _last_seq.get(session_id, 0) + 1)
    _last_seq[session_id] = seq
    return seq


def _at(seq: int) -> datetime.datetime:
    return datetime.datetime.fromtimestamp(seq / 1000, datetime.UTC)
