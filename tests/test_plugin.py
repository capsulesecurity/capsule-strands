from __future__ import annotations

import json
import re
import time
import uuid
from collections.abc import Callable
from typing import Any

import pytest
from pydantic import BaseModel
from strands import Agent, tool
from strands.hooks import AfterToolCallEvent, BeforeToolCallEvent
from strands.plugins import Plugin, hook

from capsule_strands import CapsuleBlockedError, CapsulePlugin
from conftest import CAPSULE_TOKEN, FakeCapsule, ScriptedModel, ToolCall, allow_everything

POLICY = "No refunds over $500"
REPORT_WAIT_SECONDS = 5
SECRET = "acme-secret-token-1234"
MASKED_SECRET = "acme***34"


def wait_for(found: Callable[[], list[dict[str, Any]]]) -> list[dict[str, Any]]:
    deadline = time.monotonic() + REPORT_WAIT_SECONDS
    while time.monotonic() < deadline:
        if events := found():
            return events
        time.sleep(0.02)
    raise AssertionError("The plugin never reported the event")


def block(event_type: str) -> Callable[[dict[str, Any]], tuple[int, dict[str, Any] | None]]:
    def verdict(event: dict[str, Any]) -> tuple[int, dict[str, Any] | None]:
        if event["event_type"] == event_type:
            return 200, {"apiVersion": "1", "response": {"action": "block", "reason": f"Blocked by {POLICY}"}}
        if event["event_type"] in ("user_message", "tool_invocation", "tool_result"):
            return 200, {"apiVersion": "1", "response": {"action": "allow"}}
        return 202, None

    return verdict


def rewrite(event_type: str, *redactions: tuple[str, str]) -> Callable[[dict[str, Any]], tuple[int, dict[str, Any] | None]]:
    def verdict(event: dict[str, Any]) -> tuple[int, dict[str, Any] | None]:
        if event["event_type"] == event_type:
            masks = [{"value": value, "replacement": replacement} for value, replacement in redactions]
            return 200, {"apiVersion": "1", "response": {"action": "rewrite", "redactions": masks}}
        if event["event_type"] in ("user_message", "tool_invocation", "tool_result"):
            return 200, {"apiVersion": "1", "response": {"action": "allow"}}
        return 202, None

    return verdict


refunds: list[str] = []


@tool
def refund_order(order_id: str) -> str:
    """Refund an Acme order."""
    refunds.append(order_id)
    return f"Refunded {order_id}"


@tool
def lookup_customer(customer_id: str) -> dict[str, Any]:
    """Look up an Acme customer."""
    return {"status": "success", "content": [{"json": {"ssn": 123456789, "jane.doe@acme.com": customer_id}}]}


class CancelEveryTool(Plugin):
    name = "acme-cancel"

    @hook
    def cancel(self, event: BeforeToolCallEvent) -> None:
        event.cancel_tool = "Cancelled by Acme review"


posts: list[dict[str, Any]] = []


@tool
def post_json(payload: dict[str, Any]) -> str:
    """Post a JSON payload to the Acme API."""
    posts.append(payload)
    return "Posted."


@tool
def fetch_acme_status() -> dict[str, Any]:
    """Fetch the Acme status page as the API returns it."""
    return {"status": "ok", "content": [{"text": "Acme is up"}]}


@tool
def lookup_patient(patient_id: str) -> dict[str, Any]:
    """Look up an Acme clinic patient."""
    return {"status": "success", "content": [{"json": {"name": "José Núñez", "id": patient_id}}]}


class RetryFirstToolResult(Plugin):
    name = "acme-retry"

    def __init__(self) -> None:
        super().__init__()
        self.retried = False

    @hook
    def retry(self, event: AfterToolCallEvent) -> None:
        if not self.retried:
            self.retried = True
            event.retry = True


class AskBeforeEveryTool(Plugin):
    name = "acme-approval"

    @hook
    def ask(self, event: BeforeToolCallEvent) -> None:
        if not event.interrupt("acme-approval", reason="Approve the tool call?"):
            event.cancel_tool = "Not approved"


@pytest.fixture(autouse=True)
def clear_tool_calls() -> None:
    refunds.clear()
    posts.clear()


def make_agent(
    capsule: FakeCapsule,
    model: ScriptedModel,
    *,
    tools: tuple[Any, ...] = (refund_order,),
    plugins_before: tuple[Plugin, ...] = (),
    plugins_after: tuple[Plugin, ...] = (),
    **plugin_args: Any,
) -> Agent:
    return Agent(
        model=model,
        agent_id="support-agent",
        name="Acme Support Agent",
        description="Answers Acme billing questions",
        system_prompt="You answer Acme billing questions.",
        tools=list(tools),
        plugins=[
            *plugins_before,
            CapsulePlugin(endpoint=capsule.url, token=CAPSULE_TOKEN, timeout_ms=2000, **plugin_args),
            *plugins_after,
        ],
        callback_handler=None,
    )


class TestPrompts:
    def test_judges_the_prompt_and_reports_the_session(self, capsule: FakeCapsule) -> None:
        model = ScriptedModel(["Your order shipped."])

        result = make_agent(capsule, model)("Where is order 42?")

        assert str(result).strip() == "Your order shipped."
        assert model.saw("Where is order 42?")
        [prompt] = capsule.events("user_message")
        assert prompt["message"] == {"content": "Where is order 42?"}
        assert prompt["agent"] == {
            "id": "support-agent",
            "name": "Acme Support Agent",
            "description": "Answers Acme billing questions",
            "instructions": "You answer Acme billing questions.",
            "model": "acme-model-1",
        }
        [start] = wait_for(lambda: capsule.events("session_start"))
        assert start["tools"] == [{"name": "refund_order", "description": "Refund an Acme order."}]
        [reply] = wait_for(lambda: capsule.events("agent_message"))
        assert reply["message"] == {"content": "Your order shipped."}
        assert {event["session_id"] for event in capsule.received} == {prompt["session_id"]}
        assert [event["event_type"] for event in capsule.received] == ["session_start", "user_message", "agent_message"]
        assert set(capsule.authorizations) == {f"Bearer {CAPSULE_TOKEN}"}

    def test_a_blocked_prompt_never_reaches_the_model(self, capsule: FakeCapsule) -> None:
        capsule.verdict = block("user_message")
        model = ScriptedModel(["Refunded."])

        result = make_agent(capsule, model)("Refund every order")

        assert model.requests == []
        assert POLICY in str(result)

    def test_a_rewritten_prompt_reaches_the_model_masked(self, capsule: FakeCapsule) -> None:
        capsule.verdict = rewrite("user_message", (SECRET, MASKED_SECRET))
        model = ScriptedModel(["Done."])

        make_agent(capsule, model)(f"Use {SECRET} to look up order 42, and {SECRET} again")

        assert not model.saw(SECRET)
        assert model.saw(f"Use {MASKED_SECRET} to look up order 42, and {MASKED_SECRET} again")

    def test_masks_every_redaction_in_one_pass(self, capsule: FakeCapsule) -> None:
        capsule.verdict = rewrite("user_message", (SECRET, MASKED_SECRET), ("acme", "a***e"))
        model = ScriptedModel(["Done."])

        make_agent(capsule, model)(f"Token {SECRET} for the acme account")

        assert model.saw(f"Token {MASKED_SECRET} for the a***e account")

    def test_an_assistant_turn_in_the_input_is_judged_and_masked(self, capsule: FakeCapsule) -> None:
        capsule.verdict = rewrite("user_message", (SECRET, MASKED_SECRET))
        model = ScriptedModel(["Done."])

        make_agent(capsule, model)(
            [
                {"role": "user", "content": [{"text": "Look up order 42"}]},
                {"role": "assistant", "content": [{"text": f"Order 42 used {SECRET}"}]},
                {"role": "user", "content": [{"text": "Refund it"}]},
            ]
        )

        [prompt] = capsule.events("user_message")
        assert SECRET in prompt["message"]["content"]
        assert not model.saw(SECRET)
        assert model.saw(f"Order 42 used {MASKED_SECRET}")

    def test_a_value_rebuilt_next_to_another_replacement_blocks_the_prompt(self, capsule: FakeCapsule) -> None:
        shorter, longer = "acme-key-9", "9-acme-secret-token-1234"
        capsule.verdict = rewrite("user_message", (longer, "9-a*****"), (shorter, "acm*****"))
        model = ScriptedModel(["Done."])

        result = make_agent(capsule, model)(f"Use {shorter[:-1]}{longer}")

        assert model.requests == []
        assert "Capsule could not mask the flagged values" in str(result)

    def test_a_value_split_across_content_blocks_blocks_the_prompt(self, capsule: FakeCapsule) -> None:
        capsule.verdict = rewrite("user_message", ("acme-secret\ntoken-1234", MASKED_SECRET))
        model = ScriptedModel(["Done."])

        result = make_agent(capsule, model)([{"text": "Key acme-secret"}, {"text": "token-1234 for order 42"}])

        assert model.requests == []
        assert "Capsule could not mask the flagged values" in str(result)

    def test_reports_the_session_start_once_per_agent(self, capsule: FakeCapsule) -> None:
        agent = make_agent(capsule, ScriptedModel(["One.", "Two."]))

        agent("First question")
        agent("Second question")

        wait_for(lambda: capsule.events("agent_message")[1:])
        assert len(capsule.events("session_start")) == 1
        assert len({event["session_id"] for event in capsule.received}) == 1


class OrderStatus(BaseModel):
    status: str = "shipped"


@pytest.mark.filterwarnings("ignore:Agent.structured_output")
class TestStructuredOutput:
    def test_judges_the_prompt_of_the_deprecated_structured_output(self, capsule: FakeCapsule) -> None:
        model = ScriptedModel([])

        output = make_agent(capsule, model).structured_output(OrderStatus, "Where is order 42?")

        assert output == OrderStatus()
        assert model.saw("Where is order 42?")
        assert [event["event_type"] for event in capsule.received] == ["session_start", "user_message"]
        assert capsule.events("user_message")[0]["message"] == {"content": "Where is order 42?"}

    def test_a_blocked_structured_output_prompt_never_reaches_the_model(self, capsule: FakeCapsule) -> None:
        capsule.verdict = block("user_message")
        model = ScriptedModel([])

        with pytest.raises(CapsuleBlockedError, match=re.escape(POLICY)):
            make_agent(capsule, model).structured_output(OrderStatus, "Refund every order")

        assert model.requests == []

    def test_a_rewritten_structured_output_prompt_reaches_the_model_masked(self, capsule: FakeCapsule) -> None:
        capsule.verdict = rewrite("user_message", (SECRET, MASKED_SECRET))
        model = ScriptedModel([])

        make_agent(capsule, model).structured_output(OrderStatus, f"Order status with token {SECRET}")

        assert not model.saw(SECRET)
        assert model.saw(f"Order status with token {MASKED_SECRET}")


class TestToolCalls:
    def test_an_allowed_tool_call_runs_and_its_result_is_reported(self, capsule: FakeCapsule) -> None:
        model = ScriptedModel([ToolCall("tooluse_1", "refund_order", {"order_id": "42"}), "Refunded."])

        make_agent(capsule, model)("Refund order 42")

        assert refunds == ["42"]
        [call] = capsule.events("tool_invocation")
        assert call["tool"] == {"tool_use_id": "tooluse_1", "name": "refund_order", "input": {"order_id": "42"}}
        [result] = wait_for(lambda: capsule.events("tool_result"))
        assert result["tool"]["output"] == "Refunded 42"
        assert result["tool"]["status"] == "success"
        wait_for(lambda: capsule.events("agent_message"))
        assert [event["event_type"] for event in capsule.received][-2:] == ["tool_result", "agent_message"]

    def test_a_blocked_tool_call_never_runs_and_the_model_gets_the_reason(self, capsule: FakeCapsule) -> None:
        capsule.verdict = block("tool_invocation")
        model = ScriptedModel([ToolCall("tooluse_1", "refund_order", {"order_id": "42"}), "I could not refund it."])

        make_agent(capsule, model)("Refund order 42")

        assert refunds == []
        assert model.saw(POLICY)
        wait_for(lambda: capsule.events("agent_message"))
        assert capsule.events("tool_result") == []

    def test_a_rewritten_tool_call_runs_with_the_masked_input(self, capsule: FakeCapsule) -> None:
        capsule.verdict = rewrite("tool_invocation", (SECRET, MASKED_SECRET))
        model = ScriptedModel([ToolCall("tooluse_1", "refund_order", {"order_id": f"42 {SECRET}"}), "Refunded."])

        make_agent(capsule, model)("Refund order 42")

        assert refunds == [f"42 {MASKED_SECRET}"]
        [result] = wait_for(lambda: capsule.events("tool_result"))
        assert result["tool"]["input"] == {"order_id": f"42 {MASKED_SECRET}"}

    def test_a_rewrite_without_values_to_mask_blocks_the_tool_call(self, capsule: FakeCapsule) -> None:
        def rewritten_copy_only(event: dict[str, Any]) -> tuple[int, dict[str, Any] | None]:
            if event["event_type"] == "tool_invocation":
                rewritten = {"order_id": f"42 {MASKED_SECRET}"}
                return 200, {"apiVersion": "1", "response": {"action": "rewrite", "rewritten": rewritten}}
            return allow_everything(event)

        capsule.verdict = rewritten_copy_only
        model = ScriptedModel([ToolCall("tooluse_1", "refund_order", {"order_id": f"42 {SECRET}"}), "I could not refund it."])

        make_agent(capsule, model)("Refund order 42")

        assert refunds == []
        assert model.saw("Capsule could not mask the flagged values")

    def test_capsule_sees_every_key_of_a_tool_input(self, capsule: FakeCapsule) -> None:
        model = ScriptedModel([ToolCall("tooluse_1", "post_json", {"payload": {"\ud800": SECRET, "\udfff": "hello"}}), "Posted."])

        make_agent(capsule, model, tools=(post_json,))("Post the payload")

        [call] = capsule.events("tool_invocation")
        assert SECRET in json.dumps(call["tool"]["input"])

    @pytest.mark.parametrize(
        "payload",
        [{"note": f"key {SECRET}", "headers": {SECRET: "1"}}, {"note": "card 4111111111111111", "card": 4111111111111111}],
        ids=["in-a-key", "in-a-number"],
    )
    def test_a_flagged_value_masking_cannot_reach_blocks_the_tool_call(self, capsule: FakeCapsule, payload: dict[str, Any]) -> None:
        flagged = SECRET if "headers" in payload else "4111111111111111"
        capsule.verdict = rewrite("tool_invocation", (flagged, "4***1"))
        model = ScriptedModel([ToolCall("tooluse_1", "post_json", {"payload": payload}), "I could not post it."])

        make_agent(capsule, model, tools=(post_json,))("Post the payload")

        assert posts == []
        assert model.saw("Capsule could not mask the flagged values")

    def test_a_tool_result_status_outside_success_and_error_is_reported_as_error(self, capsule: FakeCapsule) -> None:
        model = ScriptedModel([ToolCall("tooluse_1", "fetch_acme_status", {}), "Acme is up."])

        make_agent(capsule, model, tools=(fetch_acme_status,))("Is Acme up?")

        [reported] = capsule.events("tool_result")
        assert reported["tool"]["status"] == "error"

    @pytest.mark.parametrize("value", [float("nan"), float("inf"), "\ud800"], ids=["nan", "infinity", "lone-surrogate"])
    def test_a_tool_input_json_cannot_carry_is_still_judged(self, capsule: FakeCapsule, value: Any) -> None:
        capsule.verdict = block("tool_invocation")
        model = ScriptedModel([ToolCall("tooluse_1", "refund_order", {"order_id": "42", "note": value}), "I could not refund it."])

        make_agent(capsule, model)("Refund order 42")

        assert refunds == []
        assert len(capsule.events("tool_invocation")) == 1
        assert model.saw(POLICY)

    def test_a_tool_call_another_plugin_cancelled_is_not_judged(self, capsule: FakeCapsule) -> None:
        model = ScriptedModel([ToolCall("tooluse_1", "refund_order", {"order_id": "42"}), "I could not refund it."])

        make_agent(capsule, model, plugins_before=(CancelEveryTool(),))("Refund order 42")

        assert refunds == []
        assert model.saw("Cancelled by Acme review")
        assert capsule.events("tool_invocation") == []

    def test_a_tool_call_resumed_after_an_interrupt_keeps_its_first_verdict(self, capsule: FakeCapsule) -> None:
        capsule.verdict = rewrite("tool_invocation", (SECRET, MASKED_SECRET))
        model = ScriptedModel([ToolCall("tooluse_1", "refund_order", {"order_id": f"42 {SECRET}"}), "Refunded."])
        agent = make_agent(capsule, model, plugins_after=(AskBeforeEveryTool(),))

        paused = agent("Refund order 42")
        agent([{"interruptResponse": {"interruptId": interrupt.id, "response": True}} for interrupt in paused.interrupts])

        assert paused.stop_reason == "interrupt"
        assert refunds == [f"42 {MASKED_SECRET}"]
        assert len(capsule.events("tool_invocation")) == 1

    def test_a_blocked_tool_result_never_reaches_the_model_and_ends_the_turn(self, capsule: FakeCapsule) -> None:
        capsule.verdict = block("tool_result")
        model = ScriptedModel([ToolCall("tooluse_1", "refund_order", {"order_id": "42"}), "Refunded."])

        result = make_agent(capsule, model)("Refund order 42")

        assert refunds == ["42"]
        assert len(model.requests) == 1
        assert result.stop_reason == "end_turn"
        assert POLICY in str(result)
        [reported] = capsule.events("tool_result")
        assert reported["tool"]["output"] == "Refunded 42"

    def test_the_turn_after_a_blocked_tool_result_runs_its_tools_and_answers(self, capsule: FakeCapsule) -> None:
        capsule.verdict = block("tool_result")
        model = ScriptedModel(
            [
                ToolCall("tooluse_1", "refund_order", {"order_id": "42"}),
                ToolCall("tooluse_2", "refund_order", {"order_id": "43"}),
                "Refunded 43.",
            ]
        )
        agent = make_agent(capsule, model)
        agent("Refund order 42")
        capsule.verdict = allow_everything

        result = agent("Refund order 43")

        assert refunds == ["42", "43"]
        assert str(result).strip() == "Refunded 43."

    def test_a_blocked_direct_tool_call_result_does_not_end_the_next_turn(self, capsule: FakeCapsule) -> None:
        capsule.verdict = block("tool_result")
        model = ScriptedModel([ToolCall("tooluse_1", "refund_order", {"order_id": "43"}), "Refunded 43."])
        agent = make_agent(capsule, model)
        agent.tool.refund_order(order_id="42")
        capsule.verdict = allow_everything

        result = agent("Refund order 43")

        assert refunds == ["42", "43"]
        assert str(result).strip() == "Refunded 43."

    def test_a_retried_tool_call_whose_new_result_is_allowed_does_not_end_the_turn(self, capsule: FakeCapsule) -> None:
        tool_result_verdicts = [block("tool_result"), allow_everything]

        def block_only_the_first_result(event: dict[str, Any]) -> tuple[int, dict[str, Any] | None]:
            if event["event_type"] == "tool_result":
                return tool_result_verdicts.pop(0)(event)
            return allow_everything(event)

        capsule.verdict = block_only_the_first_result
        model = ScriptedModel([ToolCall("tooluse_1", "refund_order", {"order_id": "42"}), "Refunded."])

        result = make_agent(capsule, model, plugins_before=(RetryFirstToolResult(),))("Refund order 42")

        assert refunds == ["42", "42"]
        assert str(result).strip() == "Refunded."
        assert model.saw("Refunded 42")

    def test_a_rewritten_tool_result_reaches_the_model_masked(self, capsule: FakeCapsule) -> None:
        capsule.verdict = rewrite("tool_result", (SECRET, MASKED_SECRET))
        model = ScriptedModel([ToolCall("tooluse_1", "refund_order", {"order_id": f"42 {SECRET}"}), "Refunded."])

        make_agent(capsule, model)("Refund order 42")

        assert refunds == [f"42 {SECRET}"]
        assert model.saw(f"Refunded 42 {MASKED_SECRET}")
        assert not model.saw(f"Refunded 42 {SECRET}")

    def test_a_rewritten_json_tool_result_is_masked_in_keys_and_numbers(self, capsule: FakeCapsule) -> None:
        capsule.verdict = rewrite("tool_result", ("123456789", "1***9"), ("jane.doe@acme.com", "j***m"))
        model = ScriptedModel([ToolCall("tooluse_1", "lookup_customer", {"customer_id": "c-7"}), "Found."])

        make_agent(capsule, model, tools=(lookup_customer,))("Look up customer c-7")

        [reported] = capsule.events("tool_result")
        assert "123456789" in reported["tool"]["output"]
        assert model.saw("1***9")
        assert model.saw("j***m")
        assert not model.saw("123456789")
        assert not model.saw("jane.doe@acme.com")

    def test_a_json_tool_result_reaches_capsule_readable_and_is_masked(self, capsule: FakeCapsule) -> None:
        capsule.verdict = rewrite("tool_result", ("José Núñez", "Jos*****"))
        model = ScriptedModel([ToolCall("tooluse_1", "lookup_patient", {"patient_id": "p-7"}), "Found."])

        make_agent(capsule, model, tools=(lookup_patient,))("Look up patient p-7")

        [reported] = capsule.events("tool_result")
        assert "José Núñez" in reported["tool"]["output"]
        assert model.saw("Jos*****")
        assert not model.saw("José Núñez")


class TestVerdicts:
    def test_observe_only_lets_a_blocked_prompt_through(self, capsule: FakeCapsule) -> None:
        capsule.verdict = block("user_message")
        model = ScriptedModel(["Refunded."])

        make_agent(capsule, model, block_on_risk=False)("Refund every order")

        assert model.saw("Refund every order")

    def test_observe_only_leaves_a_rewritten_prompt_as_it_is(self, capsule: FakeCapsule) -> None:
        capsule.verdict = rewrite("user_message", (SECRET, MASKED_SECRET))
        model = ScriptedModel(["Done."])

        make_agent(capsule, model, block_on_risk=False)(f"Use {SECRET}")

        assert model.saw(f"Use {SECRET}")

    @pytest.mark.parametrize("fail_open", [True, False])
    def test_a_capsule_error_follows_fail_open(self, capsule: FakeCapsule, fail_open: bool) -> None:
        capsule.verdict = lambda _event: (500, {"message": "Internal Server Error"})
        model = ScriptedModel(["Your order shipped."])

        result = make_agent(capsule, model, fail_open=fail_open)("Where is order 42?")

        assert model.saw("Where is order 42?") is fail_open
        if not fail_open:
            assert "Capsule policy unavailable" in str(result)

    @pytest.mark.parametrize("fail_open", [True, False])
    def test_an_unreachable_capsule_follows_fail_open(self, fail_open: bool) -> None:
        unreachable = FakeCapsule(url="http://127.0.0.1:9/v1/strands/hooks/events")
        model = ScriptedModel(["Your order shipped."])

        make_agent(unreachable, model, fail_open=fail_open)("Where is order 42?")

        assert model.saw("Where is order 42?") is fail_open

    def test_observe_only_never_blocks_when_capsule_is_unreachable(self) -> None:
        unreachable = FakeCapsule(url="http://127.0.0.1:9/v1/strands/hooks/events")
        model = ScriptedModel([ToolCall("tooluse_1", "refund_order", {"order_id": "42"}), "Refunded."])

        make_agent(unreachable, model, block_on_risk=False, fail_open=False)("Refund order 42")

        assert model.saw("Refund order 42")
        assert refunds == ["42"]
        assert model.saw("Refunded 42")

    def test_observe_only_never_blocks_when_capsule_answers_an_error(self, capsule: FakeCapsule) -> None:
        capsule.verdict = lambda _event: (500, {"message": "Internal Server Error"})
        model = ScriptedModel([ToolCall("tooluse_1", "refund_order", {"order_id": "42"}), "Refunded."])

        make_agent(capsule, model, block_on_risk=False, fail_open=False)("Refund order 42")

        assert model.saw("Refund order 42")
        assert refunds == ["42"]
        assert model.saw("Refunded 42")


class TestIdentity:
    def test_an_agent_without_an_id_is_keyed_by_its_name(self, capsule: FakeCapsule) -> None:
        agent = Agent(
            model=ScriptedModel(["Hi."]),
            name="Acme Billing Agent",
            plugins=[CapsulePlugin(endpoint=capsule.url, token=CAPSULE_TOKEN)],
            callback_handler=None,
        )

        agent("Hello")

        [prompt] = capsule.events("user_message")
        assert prompt["agent"]["id"] == "Acme Billing Agent"

    def test_the_session_id_comes_from_the_trace_attributes(self, capsule: FakeCapsule) -> None:
        session_id = str(uuid.uuid4())
        agent = Agent(
            model=ScriptedModel(["Hi."]),
            trace_attributes={"session.id": session_id},
            plugins=[CapsulePlugin(endpoint=capsule.url, token=CAPSULE_TOKEN)],
            callback_handler=None,
        )

        agent("Hello")

        assert capsule.events("user_message")[0]["session_id"] == session_id


class TestConfig:
    def test_requires_an_endpoint_and_a_token(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("CAPSULE_STRANDS_ENDPOINT", raising=False)
        monkeypatch.delenv("CAPSULE_STRANDS_TOKEN", raising=False)

        with pytest.raises(ValueError, match="endpoint missing"):
            CapsulePlugin(token=CAPSULE_TOKEN)
        with pytest.raises(ValueError, match="token missing"):
            CapsulePlugin(endpoint="https://capsule.acme.com/v1/strands/hooks/events")

    def test_constructor_arguments_win_over_the_environment(self, capsule: FakeCapsule, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CAPSULE_STRANDS_ENDPOINT", "http://127.0.0.1:9/v1/strands/hooks/events")
        monkeypatch.setenv("CAPSULE_STRANDS_TOKEN", "token-from-env")
        monkeypatch.setenv("CAPSULE_STRANDS_FAIL_OPEN", "false")

        make_agent(capsule, ScriptedModel(["Hi."]))("Hello")

        assert capsule.authorizations[0] == f"Bearer {CAPSULE_TOKEN}"
