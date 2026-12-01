from typing import Any, Dict, Optional

from fastapi import APIRouter
from pydantic import BaseModel
from bank_loan_copilot_python.common.errors import BusinessError, internal_error
from bank_loan_copilot_python.mcp_gateway.services.mcp_service import McpService
from bank_loan_copilot_python.common.pydantic_compat import model_to_dict

router = APIRouter(prefix="/mcp", tags=["mcp"])
service = McpService()

class McpInvokeRequest(BaseModel):
    tool_name: str
    payload: dict

class AgentRequest(BaseModel):
    application: dict
    instruction: Optional[str] = ""

@router.post("/invoke", response_model=Dict[str, Any])
def invoke_tool(request: McpInvokeRequest):
    """MCP 工具调用接口。

    接收工具名称和调用参数，代理请求到对应的工具客户端执行。
    """
    try:
        return service.invoke_tool(request.tool_name, request.payload)
    except ValueError as e:
        raise BusinessError(status_code=400, code="INVALID_TOOL", message=str(e))
    except Exception as e:
        raise internal_error(str(e))

@router.post("/agent", response_model=Dict[str, Any])
def run_agent(request: AgentRequest):
    """执行端到端贷款审批决策 Agent。"""
    try:
        return service.invoke_tool("agent", model_to_dict(request))
    except Exception as e:
        raise internal_error(str(e))
