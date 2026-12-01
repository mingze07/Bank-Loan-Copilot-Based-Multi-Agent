import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bank_loan_copilot_python.supervisor_app.agents.agent_context import AgentContext
from bank_loan_copilot_python.supervisor_app.services.general_llm_service import GeneralLLMService


class CapturingLLM:
    def __init__(self, response="已回答"):
        self.response = response
        self.calls = []

    def can_chat(self):
        return True

    def chat_completion(self, messages, **kwargs):
        self.calls.append({"messages": messages, "kwargs": kwargs})
        return self.response


def test_identity_question_uses_deterministic_bank_assistant_answer():
    llm = CapturingLLM()
    service = GeneralLLMService(llm)
    context = AgentContext(sessionId="s1", userMessage="你是谁")

    answer = service.answer(context)

    assert "银行的全能 AI 助手" in answer
    assert "贷款产品智能推荐助手" in answer
    assert "不代表任何金融机构" not in answer
    assert "通用中文助手" not in answer
    assert llm.calls == []


def test_general_fallback_prompt_keeps_bank_assistant_identity():
    llm = CapturingLLM(response="我是银行的全能 AI 助手，可以继续帮你。")
    service = GeneralLLMService(llm)
    context = AgentContext(sessionId="s1", userMessage="帮我解释一下复利")

    answer = service.answer(context)

    assert "银行的全能 AI 助手" in answer
    assert len(llm.calls) == 1
    messages = llm.calls[0]["messages"]
    assert messages[0]["role"] == "system"
    assert "银行的全能 AI 助手" in messages[0]["content"]
    assert "不要自称通用中文助手" in messages[0]["content"]
    assert "不要说自己不代表任何金融机构" in messages[0]["content"]
    assert "不要切换为通用中文助手" in messages[1]["content"]
