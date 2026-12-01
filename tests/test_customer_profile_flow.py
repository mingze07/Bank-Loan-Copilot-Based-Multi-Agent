import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bank_loan_copilot_python.supervisor_app.agents.agent_context import IntentResult
from bank_loan_copilot_python.supervisor_app.models.dialogue_context import DialogueMessageRequest
from bank_loan_copilot_python.supervisor_app.services import dialogue_service as ds_module


class FakeLLMClient:
    def can_chat(self):
        return False

    def can_embed(self):
        return False

    def embed_text(self, texts):
        return [[0.0] * 4 for _ in texts]


class FakeKnowledgeService:
    def __init__(self):
        self.llm_client = FakeLLMClient()


class FakeLoanService:
    def _load_customer(self, customer_id: str):
        customers = {
            "C001": {
                "customer_id": "C001",
                "name": "张三",
                "age": 35,
                "income": 18000,
                "deposit_amount": 100000,
                "existing_loan_amount": 0,
                "credit_score": 720,
                "job_type": "保安",
                "work_years": 5,
                "loan_purpose": "资金周转",
                "expectedAmount": 200000,
                "expectedTerm": 60,
            }
        }
        if customer_id in customers:
            return customers[customer_id]
        return {"customer_id": customer_id, "name": "未知客户"}


class DummyIntentAgent:
    name = "IntentRecognitionAgent"

    def run(self, context):
        return IntentResult(
            intent="PRODUCT_RECOMMEND",
            confidence=0.95,
            query=context.userMessage,
            needCustomerProfile=True,
            needRiskAssessment=True,
            needProductRecommend=True,
            slots=dict(context.intentResult.slots if context.intentResult else {}),
        )


def _build_service(monkeypatch):
    session_store = {}

    monkeypatch.setattr(ds_module, "LLMClient", FakeLLMClient)
    monkeypatch.setattr(ds_module, "KnowledgeService", FakeKnowledgeService)
    monkeypatch.setattr(ds_module, "LoanService", FakeLoanService)
    monkeypatch.setattr(ds_module, "load_session", lambda session_id: session_store.get(session_id))
    monkeypatch.setattr(ds_module, "save_session", lambda session, expire_seconds=7 * 24 * 3600: session_store.__setitem__(session.session_id, session))

    service = ds_module.DialogueService()
    service.intent_agent = DummyIntentAgent()
    return service, session_store


def test_phone_then_manual_info_can_continue_to_recommendation(monkeypatch):
    service, session_store = _build_service(monkeypatch)
    session_id = "flow-1"

    first = service.handle_message(DialogueMessageRequest(user_id="u1", session_id=session_id, message="手机号17777777777"))
    assert "暂未查询到对应客户画像" in first["response"]
    assert "您也可以直接补充" in first["response"]

    second = service.handle_message(
        DialogueMessageRequest(
            user_id="u1",
            session_id=session_id,
            message="月收入18000，存款100000，没有负债，征信良好，工作是保安，5年工作经验，期望能贷200000，分5年还清",
        )
    )
    assert "暂未查询到对应客户画像" not in second["response"]
    assert "推荐结果" in second["response"] or "根据当前客户画像" in second["response"]

    saved = session_store[session_id]
    assert saved.agent_context["profileNotFound"] is False
    assert saved.agent_context["profileStatus"] == "temporary_ready"
    assert saved.agent_context["temporaryCustomerProfile"] is not None
    assert saved.agent_context["riskAssessmentResult"]["passed"] is True
    assert saved.agent_context["productRecommendationResult"]["items"]


def test_incomplete_manual_info_only_prompts_missing_fields(monkeypatch):
    service, session_store = _build_service(monkeypatch)
    session_id = "flow-2"

    service.handle_message(DialogueMessageRequest(user_id="u1", session_id=session_id, message="手机号17777777777"))
    second = service.handle_message(
        DialogueMessageRequest(
            user_id="u1",
            session_id=session_id,
            message="月收入18000，存款100000",
        )
    )

    assert "暂未查询到对应客户画像" not in second["response"]
    assert "您还需要补充" in second["response"]
    assert "当前负债" in second["response"]
    assert "征信情况" in second["response"]
    assert "工作类型" in second["response"]
    assert "期望贷款金额" in second["response"]
    assert "期望贷款期限" in second["response"]

    saved = session_store[session_id]
    assert saved.agent_context["profileStatus"] in {"lookup_failed", "temporary_partial"}
    assert saved.agent_context["profileNotFound"] is True
    assert saved.agent_context["customerProfileMissingFields"]


def test_only_loan_purpose_does_not_build_temporary_profile(monkeypatch):
    service, session_store = _build_service(monkeypatch)
    session_id = "flow-4"

    result = service.handle_message(
        DialogueMessageRequest(
            user_id="u1",
            session_id=session_id,
            message="我想贷一笔钱周转一下，可以推荐一下吗？",
        )
    )

    assert "请先提供客户手机号" in result["response"]
    assert "月收入/月薪" in result["response"]
    assert "暂未查询到对应客户画像" not in result["response"]

    saved = session_store[session_id]
    assert saved.agent_context["temporaryCustomerProfile"] is None
    assert saved.agent_context["customerProfile"] is None
    assert saved.agent_context["profileStatus"] == "need_identity"


def test_formal_profile_found_still_runs_risk_and_recommendation(monkeypatch):
    service, session_store = _build_service(monkeypatch)
    session_id = "flow-3"

    result = service.handle_message(DialogueMessageRequest(user_id="u1", session_id=session_id, message="客户编号C001 我想看看能贷哪些产品"))

    assert "推荐结果" in result["response"] or "根据当前客户画像" in result["response"]
    saved = session_store[session_id]
    assert saved.agent_context["formalCustomerProfile"] is not None
    assert saved.agent_context["temporaryCustomerProfile"] is None
    assert saved.agent_context["profileNotFound"] is False
    assert saved.agent_context["riskAssessmentResult"]["passed"] is True
    assert saved.agent_context["productRecommendationResult"]["items"]


def test_profile_fields_can_merge_across_turns_and_continue(monkeypatch):
    service, session_store = _build_service(monkeypatch)
    session_id = "flow-merge"

    first = service.handle_message(DialogueMessageRequest(user_id="u1", session_id=session_id, message="月薪15000"))
    assert "您还需要补充" in first["response"]

    second = service.handle_message(DialogueMessageRequest(user_id="u1", session_id=session_id, message="存款3万，当前没有负债"))
    assert "月收入/月薪" not in second["response"]
    assert "当前负债" not in second["response"]

    third = service.handle_message(
        DialogueMessageRequest(
            user_id="u1",
            session_id=session_id,
            message="征信良好，工作是做服务员，工作5年，期望贷款金额100000，期望贷款期限5年",
        )
    )

    assert "推荐结果" in third["response"] or "根据当前客户画像" in third["response"]

    saved = session_store[session_id]
    profile = saved.agent_context["temporaryCustomerProfile"]
    assert profile["monthlyIncome"] == 15000
    assert profile["depositAmount"] == 30000
    assert profile["debtAmount"] == 0
    assert "debtAmount" not in saved.agent_context["customerProfileMissingFields"]
    assert saved.agent_context["canProceedToRisk"] is True


def test_current_turn_correction_overwrites_previous_temporary_value(monkeypatch):
    service, session_store = _build_service(monkeypatch)
    session_id = "flow-correct"

    service.handle_message(DialogueMessageRequest(user_id="u1", session_id=session_id, message="月薪1800"))
    service.handle_message(DialogueMessageRequest(user_id="u1", session_id=session_id, message="月薪8000"))

    saved = session_store[session_id]
    profile = saved.agent_context["temporaryCustomerProfile"]
    assert profile["monthlyIncome"] == 8000


def test_temporary_profile_incremental_update_invalidates_and_recommends(monkeypatch):
    service, session_store = _build_service(monkeypatch)
    session_id = "flow-incremental-update"

    first = service.handle_message(
        DialogueMessageRequest(
            user_id="u1",
            session_id=session_id,
            message="月薪五千，存款3万、当前没有负债、征信良好、工作是服务员、工作5年、期望贷款金额100000、期望贷款期限5年",
        )
    )
    assert "当前月收入 5000 元" in first["response"]

    second = service.handle_message(
        DialogueMessageRequest(
            user_id="u1",
            session_id=session_id,
            message="如果把月薪提高到1万呢",
        )
    )

    saved = session_store[session_id]
    profile = saved.agent_context["temporaryCustomerProfile"]
    assert profile["monthlyIncome"] == 10000
    assert profile["depositAmount"] == 30000
    assert profile["debtAmount"] == 0
    assert profile["creditScore"] == 720
    assert profile["jobType"] == "服务员"
    assert profile["workYears"] == 5
    assert profile["expectedAmount"] == 100000
    assert profile["expectedTerm"] == 60
    assert saved.agent_context["profileChanged"] is True
    assert saved.agent_context["riskAssessmentResult"]["passed"] is True
    assert saved.agent_context["productRecommendationResult"]["items"]
    assert "当前月收入 5000 元" not in second["response"]
    assert "根据当前客户画像、风险评估和产品配置" in second["response"]


def test_formal_profile_is_not_overwritten_by_manual_input(monkeypatch):
    service, session_store = _build_service(monkeypatch)
    session_id = "flow-formal-protect"

    service.handle_message(DialogueMessageRequest(user_id="u1", session_id=session_id, message="客户编号C001"))
    service.handle_message(DialogueMessageRequest(user_id="u1", session_id=session_id, message="月薪8000"))

    saved = session_store[session_id]
    profile = saved.agent_context["formalCustomerProfile"]
    assert profile["monthlyIncome"] == 18000


def test_formal_profile_is_not_overwritten_by_incremental_update(monkeypatch):
    service, session_store = _build_service(monkeypatch)
    session_id = "flow-formal-protect-incremental"

    service.handle_message(DialogueMessageRequest(user_id="u1", session_id=session_id, message="客户编号C001"))
    service.handle_message(DialogueMessageRequest(user_id="u1", session_id=session_id, message="如果把月薪提高到1万呢"))

    saved = session_store[session_id]
    profile = saved.agent_context["formalCustomerProfile"]
    assert profile["monthlyIncome"] == 18000
