"""HTTP transport from the plugin to the Capsule Strands hooks endpoint."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from typing import Any

import httpx

from .config import CapsuleConfig


@dataclass(frozen=True)
class CapsuleResponse:
    ok: bool
    status: int
    body: Any


class CapsuleTransport:
    """Posts one event per request. Non-2xx responses come back as `ok=False`; the caller decides fail-open or fail-closed."""

    def __init__(self, config: CapsuleConfig) -> None:
        self._config = config
        self._timeout = config.timeout_ms / 1000

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._config.token}",
            "Content-Type": "application/json",
            "X-Correlation-Id": str(uuid.uuid4()),
        }

    @staticmethod
    def _response(response: httpx.Response) -> CapsuleResponse:
        try:
            body = response.json() if response.content else None
        except ValueError:
            body = response.text
        return CapsuleResponse(ok=response.is_success, status=response.status_code, body=body)

    async def post_async(self, event: dict[str, Any]) -> CapsuleResponse:
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            response = await client.post(self._config.endpoint, content=_body(event), headers=self._headers())
        return self._response(response)

    def post(self, event: dict[str, Any]) -> CapsuleResponse:
        with httpx.Client(timeout=self._timeout) as client:
            response = client.post(self._config.endpoint, content=_body(event), headers=self._headers())
        return self._response(response)


def _body(event: dict[str, Any]) -> bytes:
    return json.dumps(event, ensure_ascii=True, allow_nan=False).encode("ascii")
