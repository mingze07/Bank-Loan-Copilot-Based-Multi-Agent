import os
from typing import Any, Dict

from bank_loan_copilot_python.common.llm_client import LLMClient
from bank_loan_copilot_python.knowledge_app.services.knowledge_service import KnowledgeService
from bank_loan_copilot_python.supervisor_app.models.task_context import LoanApplicationRequest


class DecisionAgentService:
    def __init__(self, llm_client: LLMClient = None):
        self.llm_client = llm_client or LLMClient()
        self.knowledge_service = KnowledgeService()
        self.loan_service = None
        self.risk_service = None
        self.use_langchain = os.getenv("AGENT_USE_LANGCHAIN", "false").lower() == "true"

    def _ensure_services_initialized(self) -> None:
        if self.loan_service is None:
            from bank_loan_copilot_python.loan_app.services.loan_service import LoanService

            self.loan_service = LoanService()
        if self.risk_service is None:
            from bank_loan_copilot_python.risk_app.services.risk_service import RiskService

            self.risk_service = RiskService()

    def run(self, application: Any, instruction: str = "") -> Dict[str, Any]:
        if isinstance(application, dict):
            application = LoanApplicationRequest(**application)

        self._ensure_services_initialized()
        knowledge = self.knowledge_service.answer_question(instruction or application.loan_purpose)
        loan_result = self.loan_service.recommend(application)
        risk_result = self.risk_service.evaluate(application, loan_result=loan_result)
        decision = self._summarize_decision(instruction, knowledge, loan_result, risk_result)

        from bank_loan_copilot_python.common.pydantic_compat import model_to_dict

        return {
            "application": model_to_dict(application),
            "knowledge": knowledge,
            "loan": loan_result,
            "risk": risk_result,
            "decision": decision,
        }

    def _summarize_decision(
        self,
        instruction: str,
        knowledge: Dict[str, Any],
        loan_result: Dict[str, Any],
        risk_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        summary_text = self._build_summary_text(instruction, knowledge, loan_result, risk_result)
        if self.llm_client.can_chat():
            prompt_messages = [
                {
                    "role": "system",
                    "content": (
                        "你是银行信贷审批助理，负责根据贷款推荐、信用合规信息以及用户说明生成简洁明确的审批建议。"
                    ),
                },
                {
                    "role": "user",
                    "content": summary_text,
                },
            ]
            llm_answer = self.llm_client.chat_completion(prompt_messages, temperature=0.0, max_tokens=250)
            return {
                "action": self._decide_action(loan_result, risk_result),
                "summary": llm_answer.strip(),
            }

        return {
            "action": self._decide_action(loan_result, risk_result),
            "summary": summary_text,
        }

    def _build_summary_text(
        self,
        instruction: str,
        knowledge: Dict[str, Any],
        loan_result: Dict[str, Any],
        risk_result: Dict[str, Any],
    ) -> str:
        return (
            f"用户指令：{instruction or '无特定指令'}\n"
            f"知识摘要：{knowledge.get('answer', '')}\n"
            f"推荐方案：{loan_result.get('recommended_plan', {})}\n"
            f"审批意见：{risk_result.get('approval_opinion', '')}\n"
            f"风险等级：{risk_result.get('risk_level', '')}, 风险得分：{risk_result.get('risk_score', '')}\n"
            f"反思结果：{risk_result.get('reflection_issues', [])}"
        )

    def _decide_action(self, loan_result: Dict[str, Any], risk_result: Dict[str, Any]) -> str:
        if not loan_result or not isinstance(loan_result, dict):
            return "reject"
        recommended_plan = loan_result.get("recommended_plan", {})
        if not recommended_plan or recommended_plan.get("recommended_amount", 0) <= 0:
            return "reject"
        if risk_result.get("risk_level") == "高风险" or risk_result.get("approval_suggestion") == "建议拒绝":
            return "reject"
        if risk_result.get("risk_level") == "中风险" or risk_result.get("reflection_issues"):
            return "manual_review"
        return "approve"
