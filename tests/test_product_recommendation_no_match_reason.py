import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bank_loan_copilot_python.supervisor_app.agents.agent_context import CustomerProfile
from bank_loan_copilot_python.supervisor_app.agents.product_recommendation_agent import ProductRecommendationAgent


def test_no_matching_product_explains_income_and_asset_blockers():
    agent = ProductRecommendationAgent()
    profile = CustomerProfile(
        customerId="TEMP-LOW-INCOME",
        age=30,
        monthlyIncome=5000,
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
        loanPurpose="",
        name="",
    )

    result = agent.recommend(profile)

    assert result.items == []
    assert "当前暂无满足条件的贷款产品" in result.message
    assert "当前月收入 5000 元" in result.message
    assert "最低月收入准入要求 6000 元" in result.message
    assert "当前存款或资产 30000 元" in result.message
    assert "最低资产准入要求 50000 元" in result.message
    assert "普惠小微贷款要求月收入不低于6000元" in result.message
    assert "汽车抵押贷款要求存款或资产不低于50000元" in result.message
