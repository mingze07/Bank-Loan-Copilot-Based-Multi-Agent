from typing import Any, Dict
from bank_loan_copilot_python.risk_app.engine.opinion_generator import ApprovalOpinionGenerator

class OpinionTool:
    def execute(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        application = payload.get("application")
        credit = payload.get("credit", {})
        compliance = payload.get("compliance", {})
        risk_score = payload.get("risk_score", 0)
        high_risk_items = payload.get("high_risk_items", [])
        opinion = ApprovalOpinionGenerator().generate(application, credit, compliance, risk_score, high_risk_items)
        return {"approval_opinion": opinion}
