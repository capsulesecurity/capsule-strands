"""Runs real Strands agents with the plugin against a scripted model and a fake Capsule.

From plugins/strands-plugin:

    pip install "strands-agents==<version>" -e . -r tests/requirements.txt
    pytest tests
"""

from __future__ import annotations

import json
import threading
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from strands.models import Model

CAPSULE_TOKEN = "capsule-test-token"
EVENTS_PATH = "/v1/strands/hooks/events"

Verdict = Callable[[dict[str, Any]], tuple[int, dict[str, Any] | None]]


def allow_everything(event: dict[str, Any]) -> tuple[int, dict[str, Any] | None]:
    if event["event_type"] in ("user_message", "tool_invocation", "tool_result"):
        return 200, {"apiVersion": "1", "response": {"action": "allow"}}
    return 202, None


@dataclass
class FakeCapsule:
    url: str
    received: list[dict[str, Any]] = field(default_factory=list)
    authorizations: list[str | None] = field(default_factory=list)
    verdict: Verdict = allow_everything

    def events(self, event_type: str) -> list[dict[str, Any]]:
        return [event for event in self.received if event["event_type"] == event_type]


@pytest.fixture
def capsule() -> Iterator[FakeCapsule]:
    state = FakeCapsule(url="")

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            event = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state.received.append(event)
            state.authorizations.append(self.headers.get("Authorization"))
            status, body = state.verdict(event)
            payload = json.dumps(body).encode() if body is not None else b""
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    state.url = f"http://127.0.0.1:{server.server_address[1]}{EVENTS_PATH}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield state
    server.shutdown()


@dataclass
class ToolCall:
    tool_use_id: str
    name: str
    input: dict[str, Any]


class ScriptedModel(Model):
    """Answers each model call with the next scripted turn: a tool call or a text reply."""

    def __init__(self, turns: list[ToolCall | str], model_id: str = "acme-model-1") -> None:
        self.turns = list(turns)
        self.requests: list[list[dict[str, Any]]] = []
        self.config: dict[str, Any] = {"model_id": model_id}

    def update_config(self, **model_config: Any) -> None:
        self.config.update(model_config)

    def get_config(self) -> dict[str, Any]:
        return self.config

    async def structured_output(self, output_model: Any, prompt: Any, *_args: Any, **_kwargs: Any) -> AsyncIterator[dict[str, Any]]:
        self.requests.append(json.loads(json.dumps(prompt, default=str)))
        yield {"output": output_model()}

    async def stream(self, messages: Any, *_args: Any, **_kwargs: Any) -> AsyncIterator[dict[str, Any]]:
        self.requests.append(json.loads(json.dumps(messages, default=str)))
        turn = self.turns.pop(0) if self.turns else "Done."
        yield {"messageStart": {"role": "assistant"}}
        if isinstance(turn, ToolCall):
            yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": turn.tool_use_id, "name": turn.name}}}}
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(turn.input)}}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
        else:
            yield {"contentBlockStart": {"start": {}}}
            yield {"contentBlockDelta": {"delta": {"text": turn}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "end_turn"}}
        yield {"metadata": {"usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}, "metrics": {"latencyMs": 1}}}

    def saw(self, marker: str) -> bool:
        return marker in json.dumps(self.requests, ensure_ascii=False)
