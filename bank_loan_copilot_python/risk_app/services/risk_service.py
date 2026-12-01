from typing import Dict, Any
from bank_loan_copilot_python.risk_app.engine.rule_engine import RuleEngine
from bank_loan_copilot_python.risk_app.engine.opinion_generator import ApprovalOpinionGenerator
from bank_loan_copilot_python.risk_app.engine.reflection_service import ReflectionService
from bank_loan_copilot_python.risk_app.tool_clients.compliance_client import ComplianceToolClient
from bank_loan_copilot_python.risk_app.tool_clients.credit_client import CreditToolClient
import os
from bank_loan_copilot_python.mcp_gateway.services.mcp_service import McpService
from bank_loan_copilot_python.mcp_gateway.services.response_adapter import (
    normalize_credit_response,
    normalize_compliance_response,
    normalize_rule_engine_response,
    normalize_opinion_response,
    normalize_reflection_response,
)

class RiskService:
    def __init__(self):
        self.rule_engine = RuleEngine()
        self.opinion_generator = ApprovalOpinionGenerator()
        self.reflection_service = ReflectionService()
        self.compliance_client = ComplianceToolClient()
        self.credit_client = CreditToolClient()
        self.use_mcp = os.getenv("RISK_USE_MCP", "true").lower() == "true"
        self.mcp_service = McpService() if self.use_mcp else None

    def evaluate(self, request_or_context, loan_result: Dict[str, Any] = None) -> Dict[str, Any]:
        """评估客户信用与合规风险，生成审批意见并检查逻辑一致性。"""
        if hasattr(request_or_context, 'request_data'):
            application = request_or_context.request_data
        else:
            application = request_or_context

        credit, compliance = self._load_credit_and_compliance(application)
        credit = self._merge_application_credit(credit, application)
        rule_result = self._compute_rule_result(application, credit, compliance)
        approval_opinion = self._compute_approval_opinion(application, credit, compliance, rule_result)
        reflection_issues = self._compute_reflection(application, loan_result, rule_result)

        return {
            "customer_id": application.customer_id,
            "loan_amount": application.loan_amount,
            "credit": credit,
            "compliance": compliance,
            "risk_score": rule_result["risk_score"],
            "risk_level": rule_result["risk_level"],
            "approval_suggestion": rule_result.get("approval_suggestion", self._approval_suggestion(rule_result["risk_score"])),
            "risk_reasons": rule_result["risk_reasons"],
            "high_risk_items": rule_result["high_risk_items"],
            "approval_opinion": approval_opinion,
            "reflection_issues": reflection_issues,
        }

    def _load_credit_and_compliance(self, application: Any):
        if self.use_mcp and self.mcp_service:
            credit = normalize_credit_response(self.mcp_service.invoke_tool("credit", {"customer_id": application.customer_id}))
            compliance = normalize_compliance_response(self.mcp_service.invoke_tool("compliance", {"customer_id": application.customer_id}))
            return credit, compliance
        return (
            self.credit_client.query_credit(application.customer_id),
            self.compliance_client.check_compliance(application.customer_id),
        )

    def _merge_application_credit(self, credit: Dict[str, Any], application: Any) -> Dict[str, Any]:
        merged = dict(credit or {})
        credit_info = getattr(application, "credit_info", {}) or {}
        if not merged.get("credit_score") and (credit_info.get("score") or credit_info.get("credit_score")):
            merged["credit_score"] = int(credit_info.get("score") or credit_info.get("credit_score"))
        if not merged.get("max_loan") and credit_info.get("max_loan") is not None:
            merged["max_loan"] = float(credit_info.get("max_loan") or 0)
        if credit_info.get("monthly_income") is not None:
            merged["monthly_income"] = float(credit_info.get("monthly_income") or 0)
        if credit_info.get("deposit_amount") is not None:
            merged["deposit_amount"] = float(credit_info.get("deposit_amount") or 0)
        if credit_info.get("existing_debt") is not None:
            merged["existing_debt"] = float(credit_info.get("existing_debt") or 0)
        return merged

    def _compute_rule_result(self, application: Any, credit: Dict[str, Any], compliance: Dict[str, Any]) -> Dict[str, Any]:
        if self.use_mcp and self.mcp_service:
            return normalize_rule_engine_response(
                self.mcp_service.invoke_tool("rule_engine", {"application": application, "credit": credit, "compliance": compliance})
            )

        risk_score = self.rule_engine.evaluate(application, credit, compliance)
        return {
            "risk_score": risk_score,
            "risk_level": self.rule_engine.level(risk_score),
            "approval_suggestion": self._approval_suggestion(risk_score),
            "risk_reasons": self.rule_engine.explain(application, credit, compliance),
            "high_risk_items": self.rule_engine.high_risk_items(application, credit, compliance),
        }

    def _approval_suggestion(self, risk_score: int) -> str:
        return "建议放款" if risk_score >= 60 else "建议拒绝"

    def _compute_approval_opinion(self, application: Any, credit: Dict[str, Any], compliance: Dict[str, Any], rule_result: Dict[str, Any]) -> Any:
        if self.use_mcp and self.mcp_service:
            return normalize_opinion_response(
                self.mcp_service.invoke_tool("opinion", {
                    "application": application,
                    "credit": credit,
                    "compliance": compliance,
                    "risk_score": rule_result["risk_score"],
                    "high_risk_items": rule_result["high_risk_items"],
                })
            )["approval_opinion"]

        return self.opinion_generator.generate(
            application,
            credit,
            compliance,
            rule_result["risk_score"],
            rule_result["high_risk_items"],
        )

    def _compute_reflection(self, application: Any, loan_result: Dict[str, Any], rule_result: Dict[str, Any]) -> Any:
        if loan_result is None:
            return []

        if self.use_mcp and self.mcp_service:
            return normalize_reflection_response(
                self.mcp_service.invoke_tool("reflection", {
                    "application": application,
                    "loan_result": loan_result,
                    "risk_result": {
                        "risk_score": rule_result["risk_score"],
                        "risk_level": rule_result["risk_level"],
                        "approval_suggestion": rule_result["approval_suggestion"],
                        "risk_reasons": rule_result["risk_reasons"],
                    },
                })
            )["reflection_issues"]

        return self.reflection_service.check(application, loan_result, {
            "risk_score": rule_result["risk_score"],
            "risk_level": rule_result["risk_level"],
            "approval_suggestion": rule_result["approval_suggestion"],
            "risk_reasons": rule_result["risk_reasons"],
        })
