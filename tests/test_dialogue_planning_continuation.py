import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bank_loan_copilot_python.supervisor_app.agents.agent_context import AgentContext, CustomerProfile, IntentResult

try:
    from bank_loan_copilot_python.supervisor_app.services.dialogue_service import DialogueService
except RuntimeError as exc:  # pragma: no cover
    pytest.skip(f"DialogueService requires Redis: {exc}", allow_module_level=True)


def test_temporary_profile_continues_to_risk_and_recommendation():
    service = DialogueService()
    context = AgentContext(
        sessionId="S-continuation",
        userMessage="存款3万、当前没有负债、征信良好、工作是做服务员、工作5年、期望贷款金额100000、期望贷款期限5年",
        intentResult=IntentResult(intent="PRODUCT_RECOMMEND", confidence=0.97),
        customerProfile=CustomerProfile(
            customerId="TEMP-001",
            age=30,
            monthlyIncome=12000,
            depositAmount=30000,
            debtAmount=0,
            creditScore=720,
            hasOverdue=False,
            hasDishonestRecord=False,
            hasExecutedRecord=False,
            hasIllegalRecord=False,
            jobType="服务员",
            workYears=5,
            expectedAmount=100000,
            expectedTerm=60,
            loanPurpose="周转",
            name="",
        ),
        temporaryCustomerProfile=CustomerProfile(
            customerId="TEMP-001",
            age=30,
            monthlyIncome=12000,
            depositAmount=30000,
            debtAmount=0,
            creditScore=720,
            hasOverdue=False,
            hasDishonestRecord=False,
            hasExecutedRecord=False,
            hasIllegalRecord=False,
            jobType="服务员",
            workYears=5,
            expectedAmount=100000,
            expectedTerm=60,
            loanPurpose="周转",
            name="",
        ),
        profileStatus="temporary_ready",
        customerProfileMissingFields=[],
    )

    result = service._run_planned_loop(context, event_sink=None)

    assert result.riskAssessmentResult is not None
    assert result.productRecommendationResult is not None
    assert result.finalAnswer
    assert "已基于您提供的信息构建临时画像" not in result.finalAnswer
    assert "推荐结果" in result.finalAnswer or result.productRecommendationResult.items

