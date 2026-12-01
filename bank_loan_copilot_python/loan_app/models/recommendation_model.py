from pydantic import BaseModel

class LoanRecommendation(BaseModel):
    product_id: str
    product_name: str
    recommended_amount: float
    rate: float
    term_months: int
    monthly_payment: float
    explanation: str
    product_description: str
    customer_summary: str
