from typing import Any, Dict

from fastapi import APIRouter
from pydantic import BaseModel
from bank_loan_copilot_python.common.errors import internal_error
from bank_loan_copilot_python.loan_app.services.loan_service import LoanService

router = APIRouter(prefix="/loan", tags=["loan"])
service = LoanService()

class LoanRequest(BaseModel):
    customer_id: str
    loan_amount: float
    loan_purpose: str
    product_type: str
    credit_info: dict

@router.post("/recommend", response_model=Dict[str, Any])
def recommend_loan(request: LoanRequest):
    """贷款推荐接口。

    接收客户贷款申请请求，调用 LoanService 生成推荐方案。
    返回推荐方案结果或在失败时抛出 HTTP 500。
    """
    try:
        return service.recommend(request)
    except Exception as e:
        raise internal_error(str(e))
