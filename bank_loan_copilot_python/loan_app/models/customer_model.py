from typing import Optional

from pydantic import BaseModel

class CustomerInfo(BaseModel):
    customer_id: str
    phone: Optional[str] = None
    name: str
    age: int
    income: float
    credit_score: int
    existing_loan_amount: float
    max_loan: float
    loan_purpose: str
    deposit_amount: float = 0.0
    has_overdue: bool = False
    has_dishonest_record: bool = False
    has_executed_record: bool = False
    has_illegal_record: bool = False
    job_type: str = ""
    work_years: int = 0
    expected_amount: Optional[float] = None
    expected_term: Optional[int] = None
