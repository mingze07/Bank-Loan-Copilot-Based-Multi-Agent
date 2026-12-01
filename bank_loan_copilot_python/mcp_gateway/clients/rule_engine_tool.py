from typing import Any, Dict
from bank_loan_copilot_python.risk_app.engine.rule_engine import RuleEngine

class RuleEngineTool:
    def execute(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        application = payload.get("application")
        credit = payload.get("credit", {})
        compliance = payload.get("compliance", {})
        engine = RuleEngine()
        score = engine.evaluate(application, credit, compliance)
        return {
            "risk_score": score,
            "risk_level": engine.level(score),
            "risk_reasons": engine.explain(application, credit, compliance),
            "high_risk_items": engine.high_risk_items(application, credit, compliance),
        }
