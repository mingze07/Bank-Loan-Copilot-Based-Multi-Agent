from typing import Any, Dict
from bank_loan_copilot_python.risk_app.engine.reflection_service import ReflectionService

class ReflectionTool:
    def execute(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        application = payload.get("application")
        loan_result = payload.get("loan_result", {})
        risk_result = payload.get("risk_result", {})
        issues = ReflectionService().check(application, loan_result, risk_result)
        return {"reflection_issues": issues}
