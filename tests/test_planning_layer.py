import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bank_loan_copilot_python.supervisor_app.agents.agent_context import (
    AgentContext,
    CustomerIdentity,
    CustomerProfile,
    IntentResult,
    ProductRecommendationItem,
    ProductRecommendationResult,
    RiskAssessmentResult,
)
from bank_loan_copilot_python.supervisor_app.planning.planner_models import PlanningAction
from bank_loan_copilot_python.supervisor_app.planning.planner_service import PlanningService


def test_planner_requests_identity_for_product_recommendation_without_profile():
    planner = PlanningService(max_iterations=3)
    context = AgentContext(
        sessionId="S1",
        userMessage="我想看看能贷哪些产品",
        intentResult=IntentResult(intent="PRODUCT_RECOMMEND", confidence=0.95),
    )

    decision = planner.plan(context)

    assert decision.nextAction == PlanningAction.REQUEST_CUSTOMER_IDENTITY
    assert decision.canProceed is False


def test_planner_requests_missing_fields_after_profile_not_found():
    planner = PlanningService(max_iterations=3)
    context = AgentContext(
        sessionId="S2",
        userMessage="手机号17777777777",
        intentResult=IntentResult(intent="PRODUCT_RECOMMEND", confidence=0.95),
        customerIdentity=CustomerIdentity(phone="17777777777"),
        profileNotFound=True,
        customerProfileMissingFields=["monthlyIncome", "debtAmount"],
    )

    decision = planner.plan(context)

    assert decision.nextAction == PlanningAction.REQUEST_MISSING_PROFILE_FIELDS
    assert decision.requiredFields == ["monthlyIncome", "debtAmount"]


def test_planner_assesses_risk_when_profile_is_complete():
    planner = PlanningService(max_iterations=3)
    context = AgentContext(
        sessionId="S3",
        userMessage="推荐贷款产品",
        intentResult=IntentResult(intent="PRODUCT_RECOMMEND", confidence=0.95),
        customerProfile=CustomerProfile(
            customerId="C1",
            age=35,
            monthlyIncome=8000,
            depositAmount=100000,
            debtAmount=0,
            creditScore=700,
            hasOverdue=False,
            hasDishonestRecord=False,
            hasExecutedRecord=False,
            hasIllegalRecord=False,
            jobType="保安",
            workYears=3,
            expectedAmount=200000,
            expectedTerm=60,
            loanPurpose="周转",
            name="张三",
        ),
    )
    context.riskAssessmentResult = None

    decision = planner.plan(context)

    assert decision.nextAction == PlanningAction.ASSESS_RISK


def test_planner_ends_when_recommendation_is_valid():
    planner = PlanningService(max_iterations=3)
    context = AgentContext(
        sessionId="S4",
        userMessage="推荐贷款产品",
        intentResult=IntentResult(intent="PRODUCT_RECOMMEND", confidence=0.95),
        customerProfile=CustomerProfile(
            customerId="C1",
            age=35,
            monthlyIncome=8000,
            depositAmount=100000,
            debtAmount=0,
            creditScore=700,
            hasOverdue=False,
            hasDishonestRecord=False,
            hasExecutedRecord=False,
            hasIllegalRecord=False,
            jobType="保安",
            workYears=3,
            expectedAmount=200000,
            expectedTerm=60,
            loanPurpose="周转",
            name="张三",
        ),
        riskAssessmentResult=RiskAssessmentResult(
            passed=True,
            riskLevel="LOW",
            reasons=["收入稳定"],
            rejectReasons=[],
        ),
        productRecommendationResult=ProductRecommendationResult(
            items=[
                ProductRecommendationItem(
                    productName="短期周转贷",
                    recommendedAmount=30000,
                    termMonths=12,
                    annualRate=0.074,
                    monthlyPayment=2600,
                    recommendReason="test",
                )
            ]
        ),
    )

    decision = planner.plan(context)

    assert decision.nextAction == PlanningAction.END_CONVERSATION


def test_planner_updates_temporary_profile_before_reusing_results():
    planner = PlanningService(max_iterations=3)
    profile = CustomerProfile(
        customerId="TEMP",
        monthlyIncome=5000,
        depositAmount=30000,
        debtAmount=0,
        creditScore=720,
        jobType="服务员",
        workYears=5,
        expectedAmount=100000,
        expectedTerm=60,
    )
    context = AgentContext(
        sessionId="S5",
        userMessage="如果把月薪提高到1万呢",
        intentResult=IntentResult(intent="PRODUCT_RECOMMEND", confidence=0.95),
        temporaryCustomerProfile=profile,
        customerProfile=profile,
        currentProfileUpdates={"monthlyIncome": 10000},
        riskAssessmentResult=RiskAssessmentResult(passed=True, riskLevel="LOW"),
        productRecommendationResult=ProductRecommendationResult(items=[]),
    )

    decision = planner.plan(context)

    assert decision.nextAction == PlanningAction.REQUEST_MISSING_PROFILE_FIELDS
    assert "更新了临时客户画像字段" in decision.reason


def test_planner_does_not_update_formal_profile_from_current_turn_fields():
    planner = PlanningService(max_iterations=3)
    profile = CustomerProfile(
        customerId="C1",
        monthlyIncome=18000,
        depositAmount=100000,
        debtAmount=0,
        creditScore=720,
        jobType="保安",
        workYears=5,
        expectedAmount=200000,
        expectedTerm=60,
    )
    context = AgentContext(
        sessionId="S6",
        userMessage="如果把月薪提高到1万呢",
        intentResult=IntentResult(intent="PRODUCT_RECOMMEND", confidence=0.95),
        formalCustomerProfile=profile,
        customerProfile=profile,
        currentProfileUpdates={"monthlyIncome": 10000},
    )

    decision = planner.plan(context)

    assert decision.nextAction == PlanningAction.ASSESS_RISK
