from typing import Dict, Any

class CalculatorTool:
    def execute(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        principal = payload.get("amount", 0)
        rate = payload.get("rate", 0)
        term = payload.get("term", 1)
        monthly_rate = rate / 12
        payment = round(principal * monthly_rate / (1 - (1 + monthly_rate) ** -term), 2)
        return {"monthly_payment": payment}
