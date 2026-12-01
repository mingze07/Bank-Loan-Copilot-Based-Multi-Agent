import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bank_loan_copilot_python.supervisor_app.models.dialogue_context import DialogueMessageRequest
from bank_loan_copilot_python.supervisor_app.models.task_context import LoanApplicationRequest, TaskContext, TaskStatus
try:
    from bank_loan_copilot_python.supervisor_app.services.dialogue_service import DialogueService
    import bank_loan_copilot_python.supervisor_app.services.dialogue_service as dialogue_module
except RuntimeError as exc:
    pytest.skip(f"Redis is required for DialogueService tests: {exc}", allow_module_level=True)


class DummyRouterLLM:
    provider = "dummy"
    model = "dummy-router"

    def __init__(self, payload):
        self.payload = payload

    def can_chat(self):
        return True

    def chat_completion(self, *args, **kwargs):
        return self.payload


class SequentialDummyLLM:
    def __init__(self, payloads):
        self.payloads = list(payloads)

    def can_chat(self):
        return True

    def chat_completion(self, *args, **kwargs):
        if self.payloads:
            return self.payloads.pop(0)
        return "{}"


def test_dialogue_greeting_does_not_collect_application_fields(monkeypatch):
    monkeypatch.setenv("LLM_API_URL", "")
    service = DialogueService()

    result = service.handle_message(DialogueMessageRequest(user_id="u1", message="你好"))

    assert "贷款产品智能推荐助手" in result["response"]
    assert "为了做贷款产品资格校验" not in result["response"]
    assert result["status"] == "collecting"


def test_dialogue_identity_question_does_not_collect_application_fields(monkeypatch):
    monkeypatch.setenv("LLM_API_URL", "")
    service = DialogueService()

    result = service.handle_message(DialogueMessageRequest(user_id="u1", message="你是谁"))

    assert "贷款产品智能推荐助手" in result["response"]
    assert "customer_id" not in result["response"]


def test_dialogue_loan_message_still_collects_missing_fields(monkeypatch):
    monkeypatch.setenv("LLM_API_URL", "")
    service = DialogueService()

    result = service.handle_message(DialogueMessageRequest(user_id="u1", message="我想申请贷款"))

    assert "为了做贷款产品资格校验和推荐" in result["response"]
    assert "手机号或客户编号" in result["response"]
    assert "姓名或企业名称" in result["response"]
    assert "customer_id" not in result["response"]


def test_dialogue_accepts_phone_as_customer_identifier(monkeypatch):
    monkeypatch.setenv("LLM_API_URL", "")
    service = DialogueService()

    result = service.handle_message(DialogueMessageRequest(user_id="u1", message="我想申请贷款，手机号13800138000"))

    assert "手机号或客户编号" not in result["response"]
    assert result["slots"]["customer_id"] == "13800138000"


def test_dialogue_answers_interest_question_without_application_flow(monkeypatch):
    monkeypatch.setenv("LLM_API_URL", "")
    service = DialogueService()

    result = service.handle_message(DialogueMessageRequest(user_id="u1", message="贷款利息怎么算？"))

    assert "等额本息" in result["response"]
    assert "手机号或客户编号" not in result["response"]
    assert result["status"] == "advising"


def test_dialogue_routes_debt_interest_question_away_from_loan_knowledge(monkeypatch):
    monkeypatch.setenv("LLM_API_URL", "")
    service = DialogueService()

    result = service.handle_message(
        DialogueMessageRequest(user_id="u1", message="别人欠我钱 我需要计算利息 可以帮我计算一下利息吗")
    )

    assert "普通欠款/借款利息" in result["response"]
    assert "贷款产品" not in result["response"]
    assert "等额本息" not in result["response"]
    assert result["conversation_route"] == "interest_calculation"
    assert result["status"] == "advising"


def test_llm_router_overrides_keyword_fallback_for_intent(monkeypatch):
    monkeypatch.setenv("LLM_INTENT_ENABLED", "true")
    service = DialogueService()
    service.intent_agent.llm_client = DummyRouterLLM(
        '{"domain":"general_finance","intent":"general_interest_calculation","route":"interest_calculation",'
        '"confidence":0.94,"reason":"普通欠款利息计算","required_slots":["principal","annual_rate","days"],'
        '"extracted_slots":{},"next_action":"ask_clarification"}'
    )

    result = service.handle_message(
        DialogueMessageRequest(user_id="u-router", message="别人欠我钱，能不能帮我算一下利息")
    )

    assert result["conversation_route"] == "interest_calculation"
    assert "普通欠款/借款利息" in result["response"]


def test_low_confidence_llm_router_falls_back(monkeypatch):
    monkeypatch.setenv("LLM_INTENT_ENABLED", "true")
    service = DialogueService()
    service.intent_agent.llm_client = DummyRouterLLM(
        '{"domain":"general","intent":"general_qa","route":"general",'
        '"confidence":0.2,"reason":"不确定","required_slots":[],"extracted_slots":{},"next_action":"answer"}'
    )

    result = service.handle_message(
        DialogueMessageRequest(user_id="u-router-low", message="贷款利息怎么算？")
    )

    assert result["conversation_route"] == "general"
    assert "等额本息" in result["response"]


def test_dialogue_calculates_debt_interest_when_inputs_are_complete(monkeypatch):
    monkeypatch.setenv("LLM_API_URL", "")
    service = DialogueService()

    result = service.handle_message(
        DialogueMessageRequest(user_id="u1", message="别人欠我10000元，年利率6%，90天，帮我计算利息")
    )

    assert "利息约 147.95 元" in result["response"]
    assert "本息合计约 10147.95 元" in result["response"]
    assert result["conversation_route"] == "interest_calculation"


def test_dialogue_explains_missing_rate_for_debt_interest(monkeypatch):
    monkeypatch.setenv("LLM_API_URL", "")
    service = DialogueService()

    result = service.handle_message(
        DialogueMessageRequest(user_id="u-debt-rate", message="别人欠我18000，欠了90天 利息应该怎么算？")
    )

    assert "本金 18000.00 元" in result["response"]
    assert "计息 90 天" in result["response"]
    assert "还缺约定利率" in result["response"]
    assert "利息 = 18000.00 × 年利率 × 90 / 365" in result["response"]
    assert result["conversation_route"] == "interest_calculation"


def test_dialogue_interest_calculation_keeps_context_across_turns(monkeypatch):
    monkeypatch.setenv("LLM_INTENT_ENABLED", "true")
    service = DialogueService()
    service.intent_agent.llm_client = SequentialDummyLLM([
        '{"intent":"general_interest_calculation","confidence":0.95,"reason":"计算欠款利息",'
        '"need_clarification":true,"missing_info":["annual_rate"],'
        '"slots":{"principal":18000,"days":90},"target_agent":"calculator_agent",'
        '"workflow":"interest_calculation_workflow","route":"interest_calculation",'
        '"next_action":"ask_clarification","domain":"general_finance"}',
        '{"principal":18000,"days":90,"missing_fields":["annual_rate"],"reasoning":"缺少利率"}',
        '{"intent":"general_interest_calculation","confidence":0.95,"reason":"继续计算欠款利息",'
        '"need_clarification":true,"missing_info":["annual_rate"],'
        '"slots":{},"target_agent":"calculator_agent","workflow":"interest_calculation_workflow",'
        '"route":"interest_calculation","next_action":"ask_clarification","domain":"general_finance"}',
        '{"principal":18000,"days":90,"rate_policy":"no_agreed_rate","missing_fields":[],"reasoning":"用户说没有约定利率"}',
    ])

    first = service.handle_message(
        DialogueMessageRequest(user_id="u-debt-context", message="别人欠我18000，欠了90天 利息应该怎么算？")
    )
    second = service.handle_message(
        DialogueMessageRequest(
            user_id="u-debt-context",
            session_id=first["session_id"],
            message="没有约定利率，按照民间借贷正常利率计算",
        )
    )

    assert second["conversation_route"] == "interest_calculation"
    assert "本金 18000.00 元" in second["response"]
    assert "计息 90 天" in second["response"]
    assert "请补充：本金/欠款金额" not in second["response"]
    assert "没有约定利率" in second["response"]


def test_dialogue_extracts_phone_name_and_plain_amount(monkeypatch):
    monkeypatch.setenv("LLM_API_URL", "")
    service = DialogueService()

    result = service.handle_message(
        DialogueMessageRequest(user_id="u1", message="手机号是17777777777，姓名李四、申请金额100000")
    )

    assert result["slots"]["customer_id"] == "17777777777"
    assert result["slots"]["customer_name"] == "李四"
    assert result["slots"]["loan_amount"] == 100000.0
    assert "手机号或客户编号" not in result["response"]
    assert "申请金额" not in result["response"]


def test_dialogue_extracts_slots_when_labels_have_no_separator(monkeypatch):
    monkeypatch.setenv("LLM_API_URL", "")
    service = DialogueService()

    result = service.handle_message(
        DialogueMessageRequest(user_id="u1", message="手机号17777777777 姓名李四 申请金额100000")
    )

    assert result["slots"]["customer_id"] == "17777777777"
    assert result["slots"]["customer_name"] == "李四"
    assert result["slots"]["loan_amount"] == 100000.0
    assert "手机号或客户编号" not in result["response"]
    assert "姓名或企业名称" not in result["response"]
    assert "申请金额" not in result["response"]


def test_dialogue_does_not_treat_income_as_loan_amount(monkeypatch):
    monkeypatch.setenv("LLM_API_URL", "")
    service = DialogueService()

    result = service.handle_message(
        DialogueMessageRequest(user_id="u1", message="信用分720，月收入2万，存款10万，想贷10万经营周转")
    )

    assert result["slots"]["loan_amount"] == 100000.0
    assert result["slots"]["monthly_income"] == 20000.0
    assert result["slots"]["deposit_amount"] == 100000.0


def test_query_result_explains_failed_reason(monkeypatch):
    failed_ctx = TaskContext(
        task_id="TFAILED",
        request_data=LoanApplicationRequest(
            customer_id="17777777777",
            customer_name="李四",
            loan_amount=100000,
            loan_purpose="经营周转",
            product_type="经营贷",
            credit_info={"score": 0},
            application_channel="chat",
        ),
        current_step="rejected",
        status=TaskStatus.failed,
        agent_results={
            "decision": {"action": "reject", "reason": "推荐额度不足，直接拒绝。"},
            "loan": {
                "recommended_plan": {"product_name": "经营贷", "recommended_amount": 0},
                "rejection_reasons": [{"product_name": "经营贷", "reasons": ["客户暂无可用授信额度。"]}],
            },
            "risk": {"risk_level": "高风险", "risk_reasons": ["信用信息不足。"]},
        },
    )

    service = DialogueService()
    session = service.create_session(DialogueMessageRequest(user_id="u1", message=""))
    session.task_id = "TFAILED"
    monkeypatch.setattr(dialogue_module, "load_context", lambda task_id: failed_ctx)

    result = service.handle_message(
        DialogueMessageRequest(user_id="u1", session_id=session.session_id, message="查询审批结果")
    )

    assert "暂不符合申请条件" in result["response"]
    assert "推荐额度不足" in result["response"]
    assert "客户暂无可用授信额度" in result["response"]
    assert "资格评估尚未完成" not in result["response"]


def test_query_result_localizes_completed_action(monkeypatch):
    completed_ctx = TaskContext(
        task_id="TDONE",
        request_data=LoanApplicationRequest(
            customer_id="17777777777",
            customer_name="李四",
            loan_amount=50000,
            loan_purpose="经营周转",
            product_type="经营贷",
            credit_info={"score": 760},
            application_channel="chat",
        ),
        current_step="completed",
        status=TaskStatus.completed,
        agent_results={
            "decision": {"action": "approve", "reason": "审批结果正常，建议通过。"},
            "loan": {"recommended_plan": {"product_name": "经营贷", "recommended_amount": 50000}},
            "risk": {"risk_level": "低风险"},
        },
    )

    service = DialogueService()
    session = service.create_session(DialogueMessageRequest(user_id="u1", message=""))
    session.task_id = "TDONE"
    monkeypatch.setattr(dialogue_module, "load_context", lambda task_id: completed_ctx)

    result = service.handle_message(
        DialogueMessageRequest(user_id="u1", session_id=session.session_id, message="查询审批结果")
    )

    assert "资格判断：建议通过" in result["response"]
    assert "approve" not in result["response"]


def test_reason_followup_does_not_resubmit_application(monkeypatch):
    failed_ctx = TaskContext(
        task_id="TFAILED2",
        request_data=LoanApplicationRequest(
            customer_id="17777777777",
            customer_name="李四",
            loan_amount=100000,
            loan_purpose="经营周转",
            product_type="经营贷",
            credit_info={"score": 0},
            application_channel="chat",
        ),
        current_step="rejected",
        status=TaskStatus.failed,
        agent_results={
            "decision": {"action": "reject", "reason": "推荐额度不足，直接拒绝。"},
            "loan": {
                "recommended_plan": {"product_name": "经营贷", "recommended_amount": 0},
                "rejection_reasons": [{"product_name": "经营贷", "reasons": ["客户暂无可用授信额度。"]}],
            },
        },
    )

    service = DialogueService()
    session = service.create_session(DialogueMessageRequest(user_id="u1", message=""))
    session.task_id = "TFAILED2"
    session.slots.update({
        "customer_id": "17777777777",
        "customer_name": "李四",
        "loan_amount": 100000,
        "loan_purpose": "经营周转",
        "product_type": "经营贷",
    })
    monkeypatch.setattr(dialogue_module, "load_context", lambda task_id: failed_ctx)

    result = service.handle_message(
        DialogueMessageRequest(user_id="u1", session_id=session.session_id, message="为什么没有授信额度？")
    )

    assert "暂不符合申请条件" in result["response"]
    assert "客户暂无可用授信额度" in result["response"]
    assert "已提交贷款产品资格评估" not in result["response"]


def test_product_recommendation_requires_profile_fields(monkeypatch):
    monkeypatch.setenv("LLM_API_URL", "")
    service = DialogueService()

    result = service.handle_message(DialogueMessageRequest(user_id="u1", message="我月薪2万能贷多少？"))

    assert "为了做贷款产品资格校验和推荐" in result["response"]
    assert "月收入/月薪" not in result["response"]
    assert "存款或资产情况" in result["response"]
    assert "当前负债" in result["response"]
    assert "征信情况" in result["response"]
    assert "工作类型" in result["response"]
    assert "工作年限" in result["response"]
    assert "申请金额" in result["response"]
    assert "期望贷款期限" in result["response"]
    assert "不会直接推荐具体产品" in result["response"]


def test_product_recommendation_outputs_detailed_plan(monkeypatch):
    monkeypatch.setenv("LLM_API_URL", "")
    monkeypatch.setenv("LOAN_USE_MCP", "false")
    monkeypatch.setenv("RISK_USE_MCP", "false")
    service = DialogueService()

    result = service.handle_message(
        DialogueMessageRequest(
            user_id="u1",
            message=(
                "客户编号CUST1，姓名张三，想贷10万，期限12个月，月收入2万，"
                "存款10万，负债5万，征信良好，工作类型上班族，工作年限5年，经营周转，帮我推荐产品"
            ),
        )
    )

    response = result["response"]
    assert "根据当前客户资质和产品规则" in response
    assert "可贷额度" in response
    assert "分期期限/贷款期限" in response
    assert "年化利率或利率区间" in response
    assert "预计月还款金额" in response
    assert "推荐理由" in response
    assert "风险提示/准入条件" in response
    assert result["status"] == "advising"


def test_stream_chat_result_emits_sse_events():
    from bank_loan_copilot_python.common.streaming import stream_chat_result

    events = list(stream_chat_result({"session_id": "S1", "response": "测试回答", "status": "advising"}))

    assert events[0].startswith("event: thinking")
    assert any(event.startswith("event: message_delta") for event in events)
    assert any(event.startswith("event: metadata") for event in events)
    assert events[-1].startswith("event: done")


def test_dialogue_service_emits_realtime_agent_events(monkeypatch):
    monkeypatch.setenv("LLM_API_URL", "")
    service = DialogueService()
    events = []

    service.handle_message(
        DialogueMessageRequest(user_id="u1", message="贷款利息怎么算？"),
        event_sink=lambda event, payload: events.append((event, payload)),
    )

    assert ("agent_started", {"agent": "intent_agent", "message": "正在识别用户意图。", "stage": "intent"}) in events
    assert any(event == "tool_called" and payload["agent"] == "knowledge_agent" for event, payload in events)
    assert any(event == "agent_finished" and payload["agent"] == "knowledge_agent" for event, payload in events)
