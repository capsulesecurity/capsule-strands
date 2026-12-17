"""Strands Agents plugin that puts an agent's prompts and tool calls behind Capsule policies."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import threading
import uuid
import weakref
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from strands import Agent
from strands.hooks import (
    AfterInvocationEvent,
    AfterToolCallEvent,
    AfterToolsEvent,
    BeforeInvocationEvent,
    BeforeToolCallEvent,
)
from strands.plugins import Plugin, hook

from .config import CapsuleConfig
from .transport import CapsuleTransport

PLUGIN_VERSION = "0.2.1"
# Strands gives every agent this id unless the caller sets `agent_id`.
_SDK_DEFAULT_AGENT_ID = "default"
_DEFAULT_BLOCK_REASON = "Blocked by Capsule policy"
_UNAVAILABLE_REASON = "Capsule policy unavailable"
_UNMASKABLE_REASON = "Capsule could not mask the flagged values"

logger = logging.getLogger("capsule_strands")


@dataclass(frozen=True)
class _Block:
    reason: str


@dataclass(frozen=True)
class _Rewrite:
    redactions: tuple[tuple[str, str], ...]


_Decision = _Block | _Rewrite | None


class CapsuleBlockedError(RuntimeError):
    """Raised by the deprecated `Agent.structured_output()` when Capsule blocks its prompt."""


@dataclass
class _Session:
    id: str
    started: bool = False
    last_report: threading.Thread | None = None
    blocked_tool_results: dict[str, str] = field(default_factory=dict)
    tool_decisions: dict[str, _Decision] = field(default_factory=dict)


class CapsulePlugin(Plugin):
    """Sends each prompt and tool call to Capsule for an allow, block or rewrite verdict, and reports the rest of the session.

    Prompts, tool calls and tool results wait for the verdict. Replies are posted in the background.
    """

    name = "capsule"

    def __init__(
        self,
        *,
        endpoint: str | None = None,
        token: str | None = None,
        block_on_risk: bool | None = None,
        fail_open: bool | None = None,
        timeout_ms: int | None = None,
    ) -> None:
        super().__init__()
        self._config = CapsuleConfig.load(
            endpoint=endpoint, token=token, block_on_risk=block_on_risk, fail_open=fail_open, timeout_ms=timeout_ms
        )
        self._transport = CapsuleTransport(self._config)
        self._sessions: weakref.WeakKeyDictionary[Agent, _Session] = weakref.WeakKeyDictionary()

    def init_agent(self, agent: Agent) -> None:
        # The deprecated structured_output() hands hooks neither its prompt nor a cancel, so it is gated here instead.
        structured_output_async = agent.structured_output_async

        async def gated_structured_output_async(output_model: Any, prompt: Any = None) -> Any:
            decision = await self._judge_prompt(agent, _input_text(prompt))
            if isinstance(decision, _Rewrite):
                masked = _mask_prompt(prompt, decision.redactions)
                if _still_carries(_input_text(masked), decision.redactions):
                    decision = _Block(_UNMASKABLE_REASON)
                else:
                    prompt = masked
            if isinstance(decision, _Block):
                raise CapsuleBlockedError(decision.reason)
            return await structured_output_async(output_model, prompt)

        agent.structured_output_async = gated_structured_output_async

    @hook
    async def gate_prompt(self, event: BeforeInvocationEvent) -> None:
        self._session(event.agent).blocked_tool_results.clear()
        decision = await self._judge_prompt(event.agent, _prompt_text(event.messages))
        if isinstance(decision, _Rewrite) and event.messages is not None:
            messages = _mask_messages(event.messages, decision.redactions)
            if _still_carries(_prompt_text(messages), decision.redactions):
                decision = _Block(_UNMASKABLE_REASON)
            else:
                event.messages = messages
        if isinstance(decision, _Block):
            event.cancel = decision.reason

    @hook
    async def gate_tool_call(self, event: BeforeToolCallEvent) -> None:
        if event.cancel_tool:
            return
        session = self._session(event.agent)
        tool_use_id = event.tool_use["toolUseId"]
        if tool_use_id in session.tool_decisions:
            decision = session.tool_decisions[tool_use_id]
        else:
            tool = {"tool_use_id": tool_use_id, "name": event.tool_use["name"], "input": _tool_input(event.tool_use)}
            decision = await self._decide(self._event("tool_invocation", event.agent, session, tool=tool))
            session.tool_decisions[tool_use_id] = decision
        if isinstance(decision, _Rewrite):
            tool_use = {**event.tool_use, "input": _mask(event.tool_use.get("input"), decision.redactions)}
            if _still_carries(_tool_input(tool_use), decision.redactions):
                decision = _Block(_UNMASKABLE_REASON)
            else:
                event.tool_use = tool_use
        if isinstance(decision, _Block):
            event.cancel_tool = decision.reason

    @hook
    async def gate_tool_result(self, event: AfterToolCallEvent) -> None:
        session = self._session(event.agent)
        tool_use_id = event.tool_use["toolUseId"]
        session.tool_decisions.pop(tool_use_id, None)
        session.blocked_tool_results.pop(tool_use_id, None)
        # A cancelled call never ran, and Capsule already recorded why when it blocked it.
        if event.cancel_message is not None:
            return
        tool = {
            "tool_use_id": tool_use_id,
            "name": event.tool_use["name"],
            "input": _tool_input(event.tool_use),
            "output": _content_text(event.result.get("content", [])),
            "status": _tool_status(event.result.get("status")),
        }
        decision = await self._decide(self._event("tool_result", event.agent, session, tool=tool))
        if isinstance(decision, _Rewrite):
            content = _mask_content(event.result.get("content", []), decision.redactions)
            if _still_carries(_content_text(content), decision.redactions):
                decision = _Block(_UNMASKABLE_REASON)
            else:
                event.result = {**event.result, "content": content}
        if isinstance(decision, _Block):
            event.result = {**event.result, "status": "error", "content": [{"text": decision.reason}]}
            session.blocked_tool_results[tool_use_id] = decision.reason

    @hook
    def end_turn_after_blocked_tool_result(self, event: AfterToolsEvent) -> None:
        session = self._session(event.agent)
        if session.blocked_tool_results:
            event.end_turn = next(iter(session.blocked_tool_results.values()))
            session.blocked_tool_results.clear()

    @hook
    def report_reply(self, event: AfterInvocationEvent) -> None:
        # No result means the invocation was cancelled or failed before the model answered.
        if event.result is None:
            return
        reply = _content_text(event.result.message.get("content", []))
        if reply:
            session = self._session(event.agent)
            self._observe(session, self._event("agent_message", event.agent, session, message={"content": reply}))

    def _session(self, agent: Agent) -> _Session:
        session = self._sessions.get(agent)
        if session is None:
            session = _Session(id=_session_id(agent))
            self._sessions[agent] = session
        return session

    def _event(self, event_type: str, agent: Agent, session: _Session, **fields: Any) -> dict[str, Any]:
        return _jsonable(
            {
                "event_type": event_type,
                "session_id": session.id,
                "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                "agent": _agent_info(agent),
                "plugin_version": PLUGIN_VERSION,
                **fields,
            }
        )

    async def _judge_prompt(self, agent: Agent, prompt: str | None) -> _Decision:
        session = self._session(agent)
        if not session.started:
            session.started = True
            # Capsule timestamps each event when it arrives, so the session start must land before the first prompt.
            start = self._event("session_start", agent, session, tools=_tool_specs(agent))
            await asyncio.to_thread(self._post_quietly, start)
        if prompt is None:
            return None
        return await self._decide(self._event("user_message", agent, session, message={"content": prompt}))

    async def _decide(self, event: dict[str, Any]) -> _Decision:
        """What Capsule does with the event: block it, rewrite it, or None to let it through."""
        unavailable: _Decision = (
            _Block(_UNAVAILABLE_REASON) if self._config.block_on_risk and not self._config.fail_open else None
        )
        try:
            response = await self._transport.post_async(event)
        except Exception as error:
            logger.warning("capsule_strands: Capsule unreachable for %s: %r", event["event_type"], error)
            return unavailable
        if not response.ok:
            logger.warning("capsule_strands: Capsule answered %s for %s", response.status, event["event_type"])
            return unavailable
        verdict = response.body.get("response") if isinstance(response.body, Mapping) else None
        if not isinstance(verdict, Mapping):
            return None
        action = verdict.get("action")
        decision: _Decision
        if action == "block":
            decision = _Block(verdict.get("reason") or _DEFAULT_BLOCK_REASON)
        elif action == "rewrite":
            redactions = _redactions(verdict.get("redactions"))
            decision = _Rewrite(redactions) if redactions else _Block(_UNMASKABLE_REASON)
        else:
            return None
        if not self._config.block_on_risk:
            logger.info("capsule_strands: observe-only, letting through %s Capsule would %s", event["event_type"], action)
            return None
        return decision

    def _observe(self, session: _Session, event: dict[str, Any]) -> None:
        # Not a daemon thread: the interpreter waits for it at exit, so a short-lived script still reports its last events.
        thread = threading.Thread(
            target=self._post_after, args=(session.last_report, event), name=f"capsule-{event['event_type']}"
        )
        session.last_report = thread
        thread.start()

    def _post_after(self, previous: threading.Thread | None, event: dict[str, Any]) -> None:
        # Capsule timestamps each event when it arrives, so a session's reports go out one after another, in order.
        if previous is not None:
            previous.join()
        self._post_quietly(event)

    def _post_quietly(self, event: dict[str, Any]) -> None:
        try:
            response = self._transport.post(event)
        except Exception as error:
            logger.warning("capsule_strands: could not report %s: %r", event["event_type"], error)
            return
        if not response.ok:
            logger.warning("capsule_strands: Capsule answered %s for %s", response.status, event["event_type"])


def _agent_info(agent: Agent) -> dict[str, Any]:
    return {
        "id": agent.name if agent.agent_id == _SDK_DEFAULT_AGENT_ID else agent.agent_id,
        "name": agent.name,
        "description": agent.description,
        "instructions": agent.system_prompt,
        "model": _model_id(agent),
    }


def _model_id(agent: Agent) -> str | None:
    try:
        config = agent.model.get_config()
    except Exception:
        return None
    model_id = config.get("model_id") if isinstance(config, Mapping) else None
    return model_id if isinstance(model_id, str) and model_id else None


def _session_id(agent: Agent) -> str:
    trace_session_id = agent.trace_attributes.get("session.id")
    if isinstance(trace_session_id, str) and trace_session_id:
        return trace_session_id
    # Agent keeps its session manager private; reading it keeps a restored session on the same id across processes.
    manager_session_id = getattr(getattr(agent, "_session_manager", None), "session_id", None)
    if isinstance(manager_session_id, str) and manager_session_id:
        return manager_session_id
    return str(uuid.uuid4())


def _tool_specs(agent: Agent) -> list[dict[str, Any]]:
    return [
        {"name": spec["name"], "description": spec.get("description")} for spec in agent.tool_registry.get_all_tool_specs()
    ]


def _tool_input(tool_use: Mapping[str, Any]) -> dict[str, Any]:
    tool_input = tool_use.get("input")
    return dict(tool_input) if isinstance(tool_input, Mapping) else {"input": tool_input}


def _prompt_text(messages: list[Mapping[str, Any]] | None) -> str | None:
    texts = [_content_text(message.get("content", [])) for message in messages or []]
    prompt = "\n".join(text for text in texts if text)
    return prompt or None


def _input_text(prompt: Any) -> str | None:
    """The text of an agent input: a string, a list of content blocks, or a list of messages."""
    if isinstance(prompt, str):
        return prompt or None
    if isinstance(prompt, list) and all(isinstance(item, Mapping) for item in prompt):
        if all("role" in item for item in prompt):
            return _prompt_text(prompt)
        return _content_text(prompt) or None
    return None


def _redactions(raw: Any) -> tuple[tuple[str, str], ...]:
    if not isinstance(raw, list):
        return ()
    return tuple(
        (item["value"], item["replacement"])
        for item in raw
        if isinstance(item, Mapping)
        and isinstance(item.get("value"), str)
        and item["value"]
        and isinstance(item.get("replacement"), str)
    )


def _mask_text(text: str, redactions: tuple[tuple[str, str], ...]) -> str:
    replacements: dict[str, str] = {}
    for index, (value, replacement) in enumerate(redactions):
        if value in text:
            placeholder = f"\0CAPSULE_REDACTED_{index}\0"
            text = text.replace(value, placeholder)
            replacements[placeholder] = replacement
    for placeholder, replacement in replacements.items():
        text = text.replace(placeholder, replacement)
    return text


def _mask(value: Any, redactions: tuple[tuple[str, str], ...]) -> Any:
    if isinstance(value, str):
        return _mask_text(value, redactions)
    if isinstance(value, list):
        return [_mask(item, redactions) for item in value]
    if isinstance(value, Mapping):
        return {key: _mask(item, redactions) for key, item in value.items()}
    return value


def _mask_block(block: Any, redactions: tuple[tuple[str, str], ...]) -> Any:
    if isinstance(block, Mapping) and "text" in block:
        return {**block, "text": _mask_text(str(block["text"]), redactions)}
    if isinstance(block, Mapping) and "json" in block:
        masked = _mask_text(json.dumps(block["json"], ensure_ascii=False, default=str), redactions)
        try:
            return {**block, "json": json.loads(masked)}
        except json.JSONDecodeError:
            return {"text": masked}
    return block


def _mask_content(content: list[Any], redactions: tuple[tuple[str, str], ...]) -> list[Any]:
    return [_mask_block(block, redactions) for block in content]


def _mask_messages(messages: list[Any], redactions: tuple[tuple[str, str], ...]) -> list[Any]:
    return [
        {**message, "content": _mask_content(message.get("content", []), redactions)} if isinstance(message, Mapping) else message
        for message in messages
    ]


def _mask_prompt(prompt: Any, redactions: tuple[tuple[str, str], ...]) -> Any:
    if isinstance(prompt, str):
        return _mask_text(prompt, redactions)
    if isinstance(prompt, list) and all(isinstance(item, Mapping) for item in prompt):
        if all("role" in item for item in prompt):
            return _mask_messages(prompt, redactions)
        return _mask_content(prompt, redactions)
    return prompt


def _content_text(content: list[Mapping[str, Any]]) -> str:
    parts = []
    for block in content:
        if "text" in block:
            parts.append(str(block["text"]))
        elif "json" in block:
            parts.append(json.dumps(block["json"], ensure_ascii=False, default=str))
    return "\n".join(parts)


def _tool_status(status: Any) -> str:
    return status if status in ("success", "error") else "error"


def _still_carries(sent: Any, redactions: tuple[tuple[str, str], ...]) -> bool:
    replacements = {replacement for _, replacement in redactions if replacement}
    return any(
        _has_unmasked(text, value, replacements) for value, _ in redactions for text in _strings(_jsonable(sent))
    )


def _has_unmasked(text: str, value: str, replacements: set[str]) -> bool:
    masked_spans = [
        (start, start + len(replacement))
        for replacement in replacements
        for start in _occurrences(text, replacement)
    ]
    return any(
        not any(span_start <= start and start + len(value) <= span_end for span_start, span_end in masked_spans)
        for start in _occurrences(text, value)
    )


def _occurrences(text: str, value: str) -> list[int]:
    starts = []
    start = text.find(value)
    while start != -1:
        starts.append(start)
        start = text.find(value, start + 1)
    return starts


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return [str(value)]
    if isinstance(value, list):
        return [text for item in value for text in _strings(item)]
    if isinstance(value, Mapping):
        return [text for key, item in value.items() for text in [str(key), *_strings(item)]]
    return []


def _jsonable(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(item) for item in value]
    return str(value)
