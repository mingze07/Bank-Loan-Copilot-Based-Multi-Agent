import os
import sys
from pathlib import Path

# ensure project root is on sys.path for test imports
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bank_loan_copilot_python.loan_app.services.loan_service import LoanService
from bank_loan_copilot_python.supervisor_app.models.task_context import LoanApplicationRequest


def test_loan_service_via_mcp():
    # ensure MCP mode
    os.environ["LOAN_USE_MCP"] = "true"
    service = LoanService()

    req = LoanApplicationRequest(
        customer_id="CUST001",
        customer_name="测试客户",
        loan_amount=50000,
        loan_purpose="经营周转",
        product_type="经营贷",
        credit_info={"score": 720},
        application_channel="web",
    )

    result = service.recommend(req)

    assert "customer_info" in result
    assert "recommended_plan" in result
    assert "candidate_plans" in result
    assert result["candidate_plans"]
    assert "rejection_reasons" in result
    rp = result["recommended_plan"]
    assert "product_id" in rp or "product_name" in rp
    assert "monthly_payment" in rp
 
