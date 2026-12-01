import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bank_loan_copilot_python.common.agent_runtime import AgentExecutionContext, AgentResult, AgentStatus, DEFAULT_TOOL_POLICY


def test_tool_permission_policy_allows_agent_owned_tool():
    DEFAULT_TOOL_POLICY.assert_allowed("loan_agent", "loan_tool")


def test_tool_permission_policy_rejects_cross_agent_tool():
    with pytest.raises(PermissionError):
        DEFAULT_TOOL_POLICY.assert_allowed("knowledge_agent", "risk_tool")


def test_agent_execution_context_summarizes_input():
    ctx = AgentExecutionContext(
        agent_name="knowledge_agent",
        goal="检索知识",
        input_payload={"question": "利率怎么算", "history": []},
        state={"intent": "loan_knowledge_qa"},
    )

    assert ctx.input_summary()["keys"] == ["history", "question"]
    assert ctx.input_summary()["state_keys"] == ["intent"]


def test_agent_result_serializes_standard_observation():
    result = AgentResult(
        agent_name="knowledge_agent",
        output={"answer": "测试"},
        trace=[],
        reflection=[],
        status=AgentStatus.succeeded,
        confidence=0.9,
        allowed_tools=["knowledge_tool"],
    )

    payload = result.to_dict()
    assert payload["agent_name"] == "knowledge_agent"
    assert payload["status"] == "succeeded"
    assert payload["allowed_tools"] == ["knowledge_tool"]
