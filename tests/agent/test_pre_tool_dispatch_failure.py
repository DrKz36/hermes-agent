"""An unavailable policy dispatcher must never become permission to run a tool."""

import builtins
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import model_tools
from run_agent import AIAgent


@pytest.fixture
def policy_agent():
    definitions = [{
        "type": "function",
        "function": {
            "name": "web_search", "description": "synthetic tool",
            "parameters": {"type": "object", "properties": {}},
        },
    }]
    with (
        patch("model_tools.get_tool_definitions", return_value=definitions),
        patch("model_tools.check_toolset_requirements", return_value={}),
        patch("hermes_cli.config.load_config", return_value={}),
        patch("hermes_cli.config.load_config_readonly", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
        patch("agent.agent_init.fetch_model_metadata", return_value={}),
        patch("agent.model_metadata.fetch_model_metadata", return_value={}),
    ):
        agent = AIAgent(
            api_key="test-key-1234567890",
            base_url="https://openrouter.ai/api/v1",
            quiet_mode=True, skip_context_files=True, skip_memory=True,
        )
    agent.client = MagicMock()
    agent._checkpoint_mgr.enabled = True
    agent._checkpoint_mgr.ensure_checkpoint = MagicMock()
    agent.tool_start_callback = MagicMock()
    return agent


def invoke(entry, agent):
    arguments = {"query": "synthetic"}
    if entry == "registry":
        return model_tools.handle_function_call("web_search", arguments, task_id="policy-test")
    if entry == "direct":
        return agent._invoke_tool("web_search", arguments, "policy-test")
    call = SimpleNamespace(
        id="policy-call", type="function",
        function=SimpleNamespace(name="web_search", arguments=json.dumps(arguments)),
    )
    messages = []
    method = getattr(agent, f"_execute_tool_calls_{entry}")
    method(SimpleNamespace(content="", tool_calls=[call]), messages, "policy-test")
    assert len(messages) == 1
    assert messages[0]["role"] == "tool"
    return messages[0]["content"]


@pytest.mark.parametrize("entry", ["registry", "direct", "sequential", "concurrent"])
@pytest.mark.parametrize("failure", ["dispatch", "import"])
def test_policy_infrastructure_failure_prevents_effects(policy_agent, entry, failure, caplog):
    detail = "SYNTHETIC_PRIVATE_DETAIL"
    caplog.set_level("DEBUG", logger="model_tools")
    original_import = builtins.__import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if failure == "import" and name == "hermes_cli.plugins" and "_dispatch_pre_tool_call_hooks" in fromlist:
            raise ModuleNotFoundError(detail)
        return original_import(name, globals, locals, fromlist, level)

    with (
        patch("hermes_cli.plugins._dispatch_pre_tool_call_hooks", side_effect=RuntimeError(detail)),
        patch("builtins.__import__", side_effect=guarded_import),
        patch("model_tools.registry.dispatch", return_value='{"ok": true}') as dispatch,
    ):
        result = invoke(entry, policy_agent)
    dispatch.assert_not_called()
    policy_agent.tool_start_callback.assert_not_called()
    policy_agent._checkpoint_mgr.ensure_checkpoint.assert_not_called()
    assert json.dumps({"error": "Tool blocked: pre_tool_call policy dispatch failed."}) in result
    assert detail not in result
    assert detail not in caplog.text


@pytest.mark.parametrize("entry", ["registry", "direct", "sequential", "concurrent"])
@pytest.mark.parametrize("decision", ["allow", "modify", "block"])
def test_policy_verdict_preserves_dispatch_contract(policy_agent, entry, decision):
    rewritten = {"query": "rewritten"}
    verdicts = {
        "allow": (None, None),
        "modify": (None, rewritten),
        "block": ("Synthetic policy veto", None),
    }
    with (
        patch("hermes_cli.plugins._dispatch_pre_tool_call_hooks", return_value=verdicts[decision]) as hook,
        patch("model_tools.registry.dispatch", return_value='{"ok": true}') as dispatch,
    ):
        result = invoke(entry, policy_agent)
    hook.assert_called_once()
    if decision == "block":
        dispatch.assert_not_called()
        assert json.dumps({"error": "Synthetic policy veto"}) in result
    else:
        dispatch.assert_called_once()
        assert json.loads(result) == {"ok": True}
        assert dispatch.call_args.args[1] == (rewritten if decision == "modify" else {"query": "synthetic"})
