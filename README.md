# capsule-strands

Capsule plugin for [Strands Agents](https://strandsagents.com). It sends every prompt, tool call and tool result of a Strands agent to Capsule for a verdict before the model or tool sees it (allow, block, or mask the leaked values it carries), and reports the rest of the session for audit.

## Install

```bash
pip install capsule-strands
```

It requires `strands-agents` 1.62 or later.

## Configure

Attach the plugin to each agent:

```python
from strands import Agent
from capsule_strands import CapsulePlugin

agent = Agent(
    agent_id="support-agent",
    name="Acme Support Agent",
    system_prompt="You answer Acme billing questions.",
    tools=[...],
    plugins=[CapsulePlugin()],
)
```

Set the endpoint and token where the agent runs:

```bash
export CAPSULE_STRANDS_ENDPOINT="https://agents.capsule.security/v1/strands/hooks/events"
export CAPSULE_STRANDS_TOKEN="<token from the Capsule portal>"
```

The `endpoint` and `token` values are issued by Capsule when you install the Strands Agents integration in the portal (**Integrations → Strands Agents**). The token is a JWT scoped to your tenant and environment, so treat it as a secret.

Every setting can also be passed to `CapsulePlugin(...)`. A constructor argument wins over its environment variable.

| Argument        | Environment variable            | Default | Description                                                                                                                   |
| --------------- | ------------------------------- | ------- | ----------------------------------------------------------------------------------------------------------------------------- |
| `endpoint`      | `CAPSULE_STRANDS_ENDPOINT`      |         | Required.                                                                                                                     |
| `token`         | `CAPSULE_STRANDS_TOKEN`         |         | Required.                                                                                                                     |
| `block_on_risk` | `CAPSULE_STRANDS_BLOCK_ON_RISK` | `true`  | Apply Capsule's `block` and mask verdicts. Set to `false` to only report events.                                              |
| `fail_open`     | `CAPSULE_STRANDS_FAIL_OPEN`     | `true`  | Let a prompt, tool call or tool result through when Capsule is unreachable or answers with an error. Set to `false` to block. |
| `timeout_ms`    | `CAPSULE_STRANDS_TIMEOUT_MS`    | `30000` | How long to wait for Capsule's verdict. When it passes first, the prompt, tool call or tool result follows `fail_open`.       |

## How it works

| Strands hook            | Type        | Event             | What happens on a block                                                               |
| ----------------------- | ----------- | ----------------- | ------------------------------------------------------------------------------------- |
| `BeforeInvocationEvent` | Blocking    | `user_message`    | The invocation is cancelled before the model is called; the agent returns the reason. |
| `BeforeToolCallEvent`   | Blocking    | `tool_invocation` | The tool never runs; the model gets an error tool result carrying the reason.         |
| `AfterToolCallEvent`    | Blocking    | `tool_result`     | The model never sees the output; the turn ends with the reason as the agent's reply.  |
| `AfterInvocationEvent`  | Observation | `agent_message`   |                                                                                       |

The first invocation of each agent also reports a `session_start` with the agent's system prompt, model id and registered tools, before its prompt is judged. Replies are posted from a background thread, in the order they happened, so they never slow the agent down.

The deprecated `Agent.structured_output()` method is gated too. Strands gives hooks neither its prompt nor a way to cancel it, so the plugin judges the prompt before the call and raises `capsule_strands.CapsuleBlockedError` with the reason when Capsule blocks it.

Every event carries the agent's identity: its `agent_id`, or its `name` when `agent_id` is left at the Strands default. Set `agent_id` on each agent so Capsule keeps them apart. The session id is `trace_attributes["session.id"]` when the agent sets one, then the session manager's session id, and otherwise a random id per `Agent` instance.

## Tests

```bash
pip install "strands-agents==<version>" -e . -r tests/requirements.txt
pytest tests
```

The tests run real Strands agents against a scripted model and a fake Capsule. The end-to-end suite against the real Capsule backend lives in `apps/agentsecurity` (`nx run agentsecurity:test:strands-evals`).

## License

Capsule Security Commercial License. See [LICENSE](./LICENSE).
