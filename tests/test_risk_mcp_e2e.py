import os
import sys
from pathlib import Path

# ensure repo root on path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bank_loan_copilot_python.loan_app.services.loan_service import LoanService
from bank_loan_copilot_python.risk_app.services.risk_service import RiskService
from bank_loan_copilot_python.supervisor_app.models.task_context import LoanApplicationRequest


def test_risk_service_via_mcp():
    os.environ["LOAN_USE_MCP"] = "true"
    os.environ["RISK_USE_MCP"] = "true"

    loan_service = LoanService()
    risk_service = RiskService()

    req = LoanApplicationRequest(
        customer_id="CUST002",
        customer_name="风险测试客户",
        loan_amount=80000,
        loan_purpose="设备采购",
        product_type="经营贷",
        credit_info={"score": 680},
        application_channel="web",
    )

    loan_result = loan_service.recommend(req)
    res = risk_service.evaluate(req, loan_result=loan_result)

    assert "risk_score" in res
    assert "approval_opinion" in res
    assert "high_risk_items" in res
 