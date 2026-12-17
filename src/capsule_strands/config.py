"""Configuration for the Capsule Strands plugin."""

from __future__ import annotations

import os
from dataclasses import dataclass

_ENV_PREFIX = "CAPSULE_STRANDS_"
_TRUE_VALUES = {"1", "true", "yes", "on"}
DEFAULT_TIMEOUT_MS = 30_000


def _env(key: str) -> str | None:
    value = os.environ.get(f"{_ENV_PREFIX}{key}")
    return value if value else None


def _env_bool(key: str, default: bool) -> bool:
    value = _env(key)
    return default if value is None else value.strip().lower() in _TRUE_VALUES


def _env_int(key: str, default: int) -> int:
    value = _env(key)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError as error:
        raise ValueError(f"capsule_strands: {_ENV_PREFIX}{key} must be an integer, got {value!r}") from error


@dataclass(frozen=True)
class CapsuleConfig:
    """Plugin settings. Constructor arguments win; `CAPSULE_STRANDS_*` environment variables fill in the rest."""

    endpoint: str
    token: str
    block_on_risk: bool
    fail_open: bool
    timeout_ms: int

    @classmethod
    def load(
        cls,
        *,
        endpoint: str | None = None,
        token: str | None = None,
        block_on_risk: bool | None = None,
        fail_open: bool | None = None,
        timeout_ms: int | None = None,
    ) -> CapsuleConfig:
        resolved_endpoint = endpoint or _env("ENDPOINT")
        resolved_token = token or _env("TOKEN")
        if not resolved_endpoint:
            raise ValueError(f"capsule_strands: endpoint missing (pass endpoint= or set {_ENV_PREFIX}ENDPOINT)")
        if not resolved_token:
            raise ValueError(f"capsule_strands: token missing (pass token= or set {_ENV_PREFIX}TOKEN)")
        return cls(
            endpoint=resolved_endpoint,
            token=resolved_token,
            block_on_risk=block_on_risk if block_on_risk is not None else _env_bool("BLOCK_ON_RISK", True),
            fail_open=fail_open if fail_open is not None else _env_bool("FAIL_OPEN", True),
            timeout_ms=timeout_ms if timeout_ms is not None else _env_int("TIMEOUT_MS", DEFAULT_TIMEOUT_MS),
        )
