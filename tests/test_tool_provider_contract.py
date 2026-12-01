import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bank_loan_copilot_python.mcp_gateway.providers import MockToolProvider, _validated_dict, ProductPayload


def test_mock_tool_provider_returns_contract_valid_payloads():
    provider = MockToolProvider()

    customer = provider.get_customer("C001")
    products = provider.get_products("经营贷")
    credit = provider.get_credit("C001")
    compliance = provider.get_compliance("C001")

    assert customer["customer_id"] == "C001"
    assert products and products[0]["max_amount"] > 0
    assert credit["credit_score"] > 0
    assert compliance["blacklist"] is False


def test_tool_provider_rejects_invalid_product_payload():
    with pytest.raises(ValueError):
        _validated_dict(ProductPayload, {"name": "bad"})
