import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bank_loan_copilot_python.supervisor_app.orchestrator.agent_orchestrator import AgentOrchestrator
from bank_loan_copilot_python.supervisor_app.models.task_context import TaskContext, LoanApplicationRequest, TaskStatus


class DummyLoanService:
    def recommend(self, context):
        return {"recommended_plan": {"recommended_amount": 0}}


class DummyRiskService:
    def evaluate(self, context, loan_result=None):
        return {
            "risk_score": 30,
            "risk_level": "高风险",
            "approval_suggestion": "建议拒绝",
            "high_risk_items": [{"item": "信用风险", "detail": "信用分过低"}],
            "reflection_issues": ["风险结论与产品定价不一致"],
        }


class DummyKnowledgeService:
    def answer_question(self, context):
        return {"answer": "测试知识"}


def test_orchestrator_rejects_on_invalid_loan():
    orchestrator = AgentOrchestrator()
    orchestrator.loan_service = DummyLoanService()
    orchestrator.risk_service = DummyRiskService()
    orchestrator.knowledge_service = DummyKnowledgeService()

    ctx = TaskContext(
        task_id="T1",
        request_data=LoanApplicationRequest(
            customer_id="CUST1",
            customer_name="张三",
            loan_amount=100000,
            loan_purpose="经营周转",
            product_type="经营贷",
            credit_info={"score": 750},
            application_channel="chat",
        ),
    )
    orchestrator.run(ctx)

    assert ctx.status == TaskStatus.failed
    assert ctx.current_step == "rejected"
    assert ctx.agent_results["decision"]["action"] == "reject"


def test_orchestrator_manual_review_on_risk():
    orchestrator = AgentOrchestrator()
    orchestrator.loan_service = lambda ctx: {"recommended_plan": {"recommended_amount": 50000}}
    orchestrator.risk_service = DummyRiskService()
    orchestrator.knowledge_service = DummyKnowledgeService()

    ctx = TaskContext(
        task_id="T2",
        request_data=LoanApplicationRequest(
            customer_id="CUST2",
            customer_name="李四",
            loan_amount=50000,
            loan_purpose="购房",
            product_type="住房贷",
            credit_info={"score": 650},
            application_channel="web",
        ),
    )
    orchestrator.run(ctx)

    assert ctx.status == TaskStatus.manual_review
    assert ctx.current_step == "manual_review"
    assert ctx.agent_results["decision"]["action"] == "manual_review"
