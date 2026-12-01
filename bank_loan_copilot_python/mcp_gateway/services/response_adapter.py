from typing import Any, Dict, List


def normalize_loan_response(response: Dict[str, Any]) -> Dict[str, Any]:
    normalized = dict(response)
    normalized.setdefault("max_amount", 100000)
    normalized.setdefault("description", normalized.get("description", normalized.get("name", "贷款产品")))
    normalized.setdefault("term", normalized.get("term", 12))
    normalized.setdefault("rate", normalized.get("rate", 0.07))
    normalized.setdefault("type", normalized.get("type", normalized.get("name", "通用贷")))
    return normalized


def normalize_credit_response(response: Dict[str, Any]) -> Dict[str, Any]:
    normalized = dict(response)
    normalized.setdefault("credit_score", 0)
    normalized.setdefault("max_loan", 0)
    normalized.setdefault("credit_history_years", 0)
    return normalized


def normalize_compliance_response(response: Dict[str, Any]) -> Dict[str, Any]:
    normalized = dict(response)
    normalized.setdefault("blacklist", False)
    normalized.setdefault("court_default", False)
    normalized.setdefault("aml_flag", False)
    return normalized


def normalize_rule_engine_response(response: Dict[str, Any]) -> Dict[str, Any]:
    normalized = dict(response)
    normalized.setdefault("risk_score", 0)
    normalized.setdefault("risk_level", "中风险")
    normalized.setdefault("risk_reasons", [])
    normalized.setdefault("high_risk_items", [])
    if "approval_suggestion" not in normalized:
        normalized["approval_suggestion"] = "建议放款" if normalized["risk_score"] >= 60 else "建议拒绝"
    return normalized


def normalize_opinion_response(response: Dict[str, Any]) -> Dict[str, Any]:
    normalized = dict(response)
    normalized.setdefault("approval_opinion", "")
    return normalized


def normalize_reflection_response(response: Dict[str, Any]) -> Dict[str, Any]:
    normalized = dict(response)
    normalized.setdefault("reflection_issues", [])
    return normalized
