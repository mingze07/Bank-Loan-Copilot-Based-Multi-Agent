from typing import Dict
from bank_loan_copilot_python.loan_app.tool_clients.customer_client import CustomerToolClient

class CreditToolClient:
    def __init__(self):
        self.customer_client = CustomerToolClient()

    def query_credit(self, customer_id: str) -> Dict[str, int]:
        """模拟信用查询，返回信用评分、授信额度和信用历史。"""
        customer = self.customer_client.query_customer_by_phone(customer_id)
        return {
            "customer_id": customer_id,
            "credit_score": customer.get("credit_score", 0),
            "max_loan": customer.get("max_loan", 0),
            "credit_history_years": max(0, min(20, customer.get("age", 0) - 22)),
        }
