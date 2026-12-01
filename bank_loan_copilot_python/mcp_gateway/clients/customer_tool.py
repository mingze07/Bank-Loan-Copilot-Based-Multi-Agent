from typing import Dict, Any
from bank_loan_copilot_python.mcp_gateway.providers import get_tool_provider

class CustomerTool:
    def __init__(self):
        self.provider = get_tool_provider()

    def execute(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        identifier = payload.get("phone") or payload.get("customer_id", "")
        return self.provider.get_customer(identifier)
