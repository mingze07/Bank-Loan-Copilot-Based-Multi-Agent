from typing import Dict, Any
from bank_loan_copilot_python.mcp_gateway.providers import get_tool_provider

class LoanTool:
    def __init__(self):
        self.provider = get_tool_provider()

    def execute(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        request = payload.get("request", {}) or {}
        product_type = request.get("product_type") or request.get("loan_purpose") or ""
        products = self.provider.get_products(product_type)

        amount = float(request.get("loan_amount", 0) or 0)
        suitable = [product for product in products if amount <= product["max_amount"]]
        candidates = suitable or products
        ranked = sorted(candidates, key=lambda item: (item["rate"], abs(item["term"] - 12)))
        selected = dict(ranked[0])
        selected["candidates"] = ranked
        return selected
