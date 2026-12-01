import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bank_loan_copilot_python.loan_app.models.customer_model import CustomerInfo
from bank_loan_copilot_python.loan_app.services.product_recommendation_engine import ProductRecommendationEngine


def test_recommendation_respects_monthly_payment_cap():
    engine = ProductRecommendationEngine()
    profile = CustomerInfo(
        customer_id="C9001",
        name="",
        age=35,
        income=8000,
        credit_score=700,
        existing_loan_amount=0,
        max_loan=0,
        loan_purpose="周转",
        deposit_amount=0,
        work_years=3,
        expected_amount=200000,
        expected_term=60,
    )

    drafts = engine.recommend(profile, product_type="短期周转贷", requested_amount=200000)

    assert drafts
    max_monthly_payment = round(profile.income / 3, 2)

    for draft in drafts:
        assert draft.monthlyPayment <= max_monthly_payment
        assert draft.amountCalculationBasis["maxMonthlyPayment"] == max_monthly_payment
        assert draft.repaymentCalculationBasis["monthlyPaymentCap"] == max_monthly_payment
        assert draft.repaymentCalculationBasis["downAdjustReason"]
