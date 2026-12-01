import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bank_loan_copilot_python.common.skills import (
    DecisionSkill,
    CrossCheckSkill,
    KnowledgeSkill,
    LoanSkill,
    EvaluatorSkill,
    PlannerSkill,
    RiskSkill,
    SkillRegistry,
    SummarySkill,
)
from bank_loan_copilot_python.knowledge_app.services.knowledge_service import KnowledgeService
from bank_loan_copilot_python.loan_app.services.loan_service import LoanService
from bank_loan_copilot_python.risk_app.services.risk_service import RiskService
from bank_loan_copilot_python.supervisor_app.models.task_context import LoanApplicationRequest


class DummyLLMClient:
    def can_chat(self):
        return False


def _application():
    return {
        "customer_id": "CUST1",
        "customer_name": "张三",
        "loan_amount": 50000,
        "loan_purpose": "经营周转",
        "product_type": "经营贷",
        "credit_info": {"score": 760, "max_loan": 500000},
        "application_channel": "test",
    }


def test_skill_registry_runs_approval_skills():
    registry = SkillRegistry([
        PlannerSkill(),
        KnowledgeSkill(KnowledgeService()),
        LoanSkill(LoanService()),
        RiskSkill(RiskService()),
        CrossCheckSkill(),
        DecisionSkill(),
        EvaluatorSkill(),
        SummarySkill(DummyLLMClient()),
    ])
    payload = {"application": _application(), "instruction": "经营周转"}

    planner = registry.get("planner_tool").execute(payload)
    knowledge = registry.get("knowledge_tool").execute(payload)
    loan = registry.get("loan_tool").execute({**payload, "knowledge": knowledge})
    risk = registry.get("risk_tool").execute({**payload, "loan": loan})
    cross_check = registry.get("cross_check_tool").execute({**payload, "knowledge": knowledge, "loan": loan, "risk": risk})
    decision = registry.get("decision_tool").execute({"loan": loan, "risk": risk, "cross_check": cross_check})
    summary = registry.get("summary_tool").execute({
        **payload,
        "knowledge": knowledge,
        "loan": loan,
        "risk": risk,
        "cross_check": cross_check,
        "decision": decision,
    })
    evaluator = registry.get("evaluator_tool").execute({
        "current_agent": "summary",
        "latest_output": summary,
        "agent_results": {"summary": summary},
    })

    assert planner["next_agent"] == "knowledge"
    assert knowledge["hits"]
    assert loan["recommended_plan"]["recommended_amount"] > 0
    assert loan["candidate_plans"]
    assert cross_check["severity"] in {"none", "warning", "blocker"}
    assert decision["action"] == "approve"
    assert evaluator["next_action"] == "finalize"
    assert "资格判断：建议通过" in summary


def test_planner_can_skip_approval_agents_for_knowledge_goal():
    planner = PlannerSkill()
    payload = {
        "application": _application(),
        "workflow_goal": "knowledge_qa",
        "instruction": "经营贷申请条件是什么？",
    }

    first_plan = planner.execute(payload)
    second_plan = planner.execute({
        **payload,
        "completed_agents": ["knowledge"],
        "agent_results": {"knowledge": {"answer": "测试", "hits": [{"title": "政策"}]}},
    })

    assert first_plan["next_agent"] == "knowledge"
    assert first_plan["required_agents"] == ["knowledge", "summary"]
    assert {"loan", "risk", "cross_check", "decision"}.issubset(set(first_plan["skipped_agents"]))
    assert second_plan["next_agent"] == "summary"


def test_decision_ignores_reflection_false_positive_when_cross_check_passes():
    loan = {
        "recommended_plan": {"recommended_amount": 50000},
        "customer_info": {"max_loan": 500000},
    }
    risk = {
        "risk_level": "低风险",
        "approval_suggestion": "建议放款",
        "high_risk_items": [],
        "reflection_issues": ["推荐额度超过客户授信额度，应调整方案或重新评估。"],
    }
    cross_check = {"severity": "none", "issues": [], "passed": True}

    decision = DecisionSkill().execute({"loan": loan, "risk": risk, "cross_check": cross_check})

    assert decision["action"] == "approve"


def test_loan_service_uses_application_profile_for_unknown_customer(monkeypatch):
    monkeypatch.setenv("LOAN_USE_MCP", "false")
    service = LoanService()
    application = {
        "customer_id": "17777777777",
        "customer_name": "李四",
        "loan_amount": 100000,
        "loan_purpose": "经营周转",
        "product_type": "经营贷",
        "credit_info": {
            "score": 720,
            "monthly_income": 20000,
            "deposit_amount": 100000,
            "existing_debt": 0,
            "max_loan": 210000,
        },
        "application_channel": "test",
    }

    result = service.recommend(LoanApplicationRequest(**application))

    assert result["customer_info"]["name"] == "李四"
    assert result["customer_info"]["income"] == 20000
    assert result["customer_info"]["credit_score"] == 720
    assert result["recommended_plan"]["recommended_amount"] == 100000
