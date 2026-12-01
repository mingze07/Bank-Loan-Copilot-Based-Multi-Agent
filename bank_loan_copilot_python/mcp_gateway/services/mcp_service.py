from typing import Any, Dict
from bank_loan_copilot_python.common.audit import write_audit_event
from bank_loan_copilot_python.mcp_gateway.clients.customer_tool import CustomerTool
from bank_loan_copilot_python.mcp_gateway.clients.loan_tool import LoanTool
from bank_loan_copilot_python.mcp_gateway.clients.calculator_tool import CalculatorTool
from bank_loan_copilot_python.mcp_gateway.clients.compliance_tool import ComplianceTool
from bank_loan_copilot_python.mcp_gateway.clients.credit_tool import CreditTool
from bank_loan_copilot_python.mcp_gateway.clients.rule_engine_tool import RuleEngineTool
from bank_loan_copilot_python.mcp_gateway.clients.opinion_tool import OpinionTool
from bank_loan_copilot_python.mcp_gateway.clients.reflection_tool import ReflectionTool
from bank_loan_copilot_python.mcp_gateway.clients.intent_tool import IntentTool
from bank_loan_copilot_python.mcp_gateway.clients.agent_tool import AgentTool

class McpService:
    def __init__(self):
        self.tools = {
            "customer": CustomerTool(),
            "loan": LoanTool(),
            "calculator": CalculatorTool(),
            "compliance": ComplianceTool(),
            "credit": CreditTool(),
            "rule_engine": RuleEngineTool(),
            "opinion": OpinionTool(),
            "reflection": ReflectionTool(),
            "intent": IntentTool(),
            "agent": AgentTool(),
        }

    def invoke_tool(self, tool_name: str, payload: Dict[str, Any]) -> Any:
        """调用指定 MCP 工具。

        根据工具名称查找注册客户端，并将 payload 转发给对应工具执行。
        若工具名称未知，则抛出 ValueError。
        """
        tool = self.tools.get(tool_name)
        if not tool:
            raise ValueError(f"Unknown tool: {tool_name}")
        try:
            result = tool.execute(payload)
            write_audit_event({"event": "tool_invocation", "tool": tool_name, "status": "success"})
            return result
        except Exception:
            write_audit_event({"event": "tool_invocation", "tool": tool_name, "status": "failed"})
            raise
