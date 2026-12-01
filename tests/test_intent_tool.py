import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bank_loan_copilot_python.mcp_gateway.clients.intent_tool import IntentTool


def test_intent_tool_fallback_parse_submit_application():
    tool = IntentTool()
    result = tool.execute({"message": "我想申请一笔 20万 的经营贷，姓名张三，客户编号 CUST123，信用分 720"})

    assert result["intent"] == "submit_application"
    assert result["action"] == "submit_application"
    assert result["slots"]["customer_id"] == "CUST123"
    assert result["slots"]["customer_name"] == "张三"
    assert result["slots"]["loan_amount"] == 200000.0
    assert result["slots"]["credit_info"]["score"] == 720


def test_intent_tool_fallback_parse_cancel_application():
    tool = IntentTool()
    result = tool.execute({"message": "请取消我的贷款申请"})

    assert result["intent"] == "cancel_application"
    assert result["action"] == "cancel_application"


def test_intent_tool_empty_message():
    tool = IntentTool()
    result = tool.execute({"message": ""})
    assert result["intent"] == "unknown"
    assert result["action"] is None
    assert result["slots"] == {}
