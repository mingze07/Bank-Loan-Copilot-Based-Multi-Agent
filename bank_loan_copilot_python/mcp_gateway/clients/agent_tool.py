from typing import Any, Dict
import os

from bank_loan_copilot_python.common.agent_service import DecisionAgentService
from bank_loan_copilot_python.supervisor_app.models.task_context import TaskContext, LoanApplicationRequest


class AgentTool:
    def __init__(self, agent_service: DecisionAgentService = None):
        self.agent_service = agent_service or DecisionAgentService()

    def execute(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        instruction = payload.get("instruction", "")
        application = payload.get("application")
        if application is None:
            raise ValueError("Agent tool requires an `application` payload.")

        # If configured, use LangChain orchestrator instead of DecisionAgentService
        if os.getenv("AGENT_USE_LANGCHAIN", "false").lower() == "true":
            try:
                from bank_loan_copilot_python.supervisor_app.orchestrator.langchain_orchestrator import LangChainAgentOrchestrator

                orchestrator = LangChainAgentOrchestrator()
                # build a minimal TaskContext for orchestrator
                if isinstance(application, dict):
                    req = LoanApplicationRequest(**application)
                else:
                    req = application
                ctx = TaskContext(task_id=payload.get("task_id", "mcp-agent"), request_data=req)
                orchestrator.run(ctx)
                return ctx.agent_results
            except Exception:
                # fallback to legacy agent service on any error
                pass

        return self.agent_service.run(application, instruction)
