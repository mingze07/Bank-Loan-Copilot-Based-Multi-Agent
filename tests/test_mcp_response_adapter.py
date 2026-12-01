import os
import sys
from pathlib import Path

# ensure project root is on sys.path for test imports
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pytest
from bank_loan_copilot_python.mcp_gateway.services.response_adapter import (
    normalize_loan_response,
    normalize_credit_response,
    normalize_compliance_response,
    normalize_rule_engine_response,
    normalize_opinion_response,
    normalize_reflection_response,
)


def test_normalize_loan_response_fills_defaults():
    response = {"name": "测试产品"}
    normalized = normalize_loan_response(response)

    assert normalized["max_amount"] == 100000
    assert normalized["description"] == "测试产品"
    assert normalized["term"] == 12
    assert normalized["rate"] == 0.07
    assert normalized["type"] == "测试产品"


def test_normalize_credit_response_fills_defaults():
    response = {}
    normalized = normalize_credit_response(response)

    assert normalized["credit_score"] == 0
    assert normalized["max_loan"] == 0
    assert normalized["credit_history_years"] == 0


def test_normalize_compliance_response_fills_defaults():
    response = {}
    normalized = normalize_compliance_response(response)

    assert normalized["blacklist"] is False
    assert normalized["court_default"] is False
    assert normalized["aml_flag"] is False


def test_normalize_rule_engine_response_fills_defaults():
    response = {}
    normalized = normalize_rule_engine_response(response)

    assert normalized["risk_score"] == 0
    assert normalized["risk_level"] == "中风险"
    assert normalized["risk_reasons"] == []
    assert normalized["high_risk_items"] == []


def test_normalize_opinion_response_fills_defaults():
    response = {}
    normalized = normalize_opinion_response(response)

    assert normalized["approval_opinion"] == ""


def test_normalize_reflection_response_fills_defaults():
    response = {}
    normalized = normalize_reflection_response(response)

    assert normalized["reflection_issues"] == []
