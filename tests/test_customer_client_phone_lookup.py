from bank_loan_copilot_python.loan_app.tool_clients.customer_client import CustomerToolClient


def test_customer_lookup_prefers_phone():
    client = CustomerToolClient()

    customer = client.query_customer("17777777777")

    assert customer["customer_id"] == "C001"
    assert customer["phone"] == "17777777777"
    assert customer["name"] == "张三"
    assert customer["deposit_amount"] == 100000
    assert customer["has_overdue"] is True
    assert customer["job_type"] == "保安"


def test_customer_lookup_keeps_id_compatibility():
    client = CustomerToolClient()

    customer = client.query_customer("C001")

    assert customer["customer_id"] == "C001"
    assert customer["phone"] == "17777777777"
    assert customer["name"] == "张三"
