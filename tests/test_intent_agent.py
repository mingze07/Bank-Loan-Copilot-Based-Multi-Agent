import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bank_loan_copilot_python.supervisor_app.agents.agent_context import AgentContext
from bank_loan_copilot_python.supervisor_app.agents.agent_registry import AgentRegistry
from bank_loan_copilot_python.supervisor_app.agents.intent_recognition_agent import IntentRecognitionAgent


class DummyLLM:
    def __init__(self, content):
        self.content = content

    def can_chat(self):
        return True

    def chat_completion(self, *args, **kwargs):
        return self.content


def test_intent_agent_returns_structured_llm_intent(monkeypatch):
    monkeypatch.setenv("LLM_INTENT_ENABLED", "true")
    llm = DummyLLM(
        '{"intent":"PRODUCT_RECOMMEND","confidence":0.95,'
        '"needRag":false,"needCustomerProfile":true,'
        '"needRiskAssessment":true,"needProductRecommend":true,'
        '"missingFields":[],"query":"我月薪8000，想看看能贷哪些产品",'
        '"reason":"用户希望获得贷款产品推荐",'
        '"slots":{"monthlyIncome":8000}}'
    )
    agent = IntentRecognitionAgent(llm, AgentRegistry())

    result = agent.run(AgentContext(sessionId="s1", userMessage="我月薪8000，想看看能贷哪些产品"))

    assert result.intent == "PRODUCT_RECOMMEND"
    assert result.confidence == 0.95
    assert result.needCustomerProfile is True
    assert result.needRiskAssessment is True
    assert result.needProductRecommend is True
    assert result.slots["monthlyIncome"] == 8000


def test_intent_agent_does_not_keyword_classify_when_llm_json_is_invalid(monkeypatch):
    monkeypatch.setenv("LLM_INTENT_ENABLED", "true")
    agent = IntentRecognitionAgent(DummyLLM("not-json"), AgentRegistry())

    result = agent.run(AgentContext(sessionId="s1", userMessage="贷款利息怎么算？"))

    assert result.intent == "GENERAL_CHAT"
    assert result.confidence == 0.0
