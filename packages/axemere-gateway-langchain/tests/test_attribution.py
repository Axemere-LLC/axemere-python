"""Tests for per-call attribution overrides (workload_id, project_id) on ChatAiGateway."""

from langchain_core.messages import HumanMessage

from axemere.gateway import AiGatewayConfig
from axemere.gateway.langchain._client import ChatAiGateway

MESSAGES = [HumanMessage(content="hello")]


def _config(**overrides) -> AiGatewayConfig:
    defaults = {
        "gateway_url": "http://localhost:7080",
        "gateway_token": None,
        "project_id": "prj_config_default",
    }
    defaults.update(overrides)
    return AiGatewayConfig(**defaults)


class TestProjectIdAttribution:
    def test_falls_back_to_config_project_id_when_unset(self):
        cfg = _config()
        llm = ChatAiGateway(provider="openai", model="test-model", config=cfg)
        action_request = llm._build_action_request(MESSAGES, cfg)
        assert action_request["attribution"]["project_id"] == "prj_config_default"

    def test_per_call_override_takes_precedence_over_config(self):
        cfg = _config()
        llm = ChatAiGateway(
            provider="openai",
            model="test-model",
            config=cfg,
            project_id="prj_call_override",
        )
        action_request = llm._build_action_request(MESSAGES, cfg)
        assert action_request["attribution"]["project_id"] == "prj_call_override"

    def test_one_config_shared_across_instances_with_different_project_ids(self):
        """The scenario this override exists for: one AiGatewayConfig reused
        across several ChatAiGateway instances, each attributed to its own
        project without constructing a new config per instance."""
        cfg = _config()
        security_llm = ChatAiGateway(
            provider="openai", model="m", config=cfg, project_id="prj_security"
        )
        style_llm = ChatAiGateway(
            provider="openai", model="m", config=cfg, project_id="prj_style"
        )

        assert security_llm._build_action_request(MESSAGES, cfg)["attribution"]["project_id"] == "prj_security"
        assert style_llm._build_action_request(MESSAGES, cfg)["attribution"]["project_id"] == "prj_style"
