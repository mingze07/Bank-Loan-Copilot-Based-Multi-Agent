from typing import Dict, Any
from bank_loan_copilot_python.mcp_gateway.providers import get_tool_provider

class CreditTool:
    def __init__(self):
        self.provider = get_tool_provider()

    def execute(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self.provider.get_credit(payload.get("customer_id"))
