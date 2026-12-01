from typing import Any, Dict

from fastapi import APIRouter
from pydantic import BaseModel
from bank_loan_copilot_python.common.errors import internal_error
from bank_loan_copilot_python.risk_app.services.risk_service import RiskService

router = APIRouter(prefix="/risk", tags=["risk"])
service = RiskService()

class RiskRequest(BaseModel):
    customer_id: str
    loan_amount: float
    product_type: str
    credit_info: dict

@router.post("/evaluate", response_model=Dict[str, Any])
def evaluate_risk(request: RiskRequest):
    """风险评估接口。

    接收贷款申请内的客户 ID、金额与授信信息，返回风险评分、风险等级和建议。
    """
    try:
        return service.evaluate(request)
    except Exception as e:
        raise internal_error(str(e))
