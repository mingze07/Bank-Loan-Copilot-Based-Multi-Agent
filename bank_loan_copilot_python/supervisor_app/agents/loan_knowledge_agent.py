from __future__ import annotations

from bank_loan_copilot_python.common.llm_client import LLMClient
from bank_loan_copilot_python.knowledge_app.services.knowledge_service import KnowledgeService
from bank_loan_copilot_python.supervisor_app.agents.agent_context import AgentContext, RagResult


class LoanKnowledgeAgent:
    name = "LoanKnowledgeAgent"

    def __init__(self, knowledge_service: KnowledgeService, llm_client: LLMClient):
        self.knowledge_service = knowledge_service
        self.llm_client = llm_client

    def run(self, context: AgentContext) -> AgentContext:
        query = context.intentResult.query if context.intentResult and context.intentResult.query else context.userMessage
        knowledge = self.knowledge_service.answer_question(query)
        hits = knowledge.get("hits", []) if isinstance(knowledge, dict) else []
        has_reliable_hit = any(float(hit.get("score") or 0) >= 0.65 for hit in hits)
        answer = str(knowledge.get("answer") or "") if isinstance(knowledge, dict) else ""

        if not has_reliable_hit:
            answer = self._fallback_answer(query)

        context.ragResult = RagResult(
            query=query,
            hits=hits,
            answer=answer,
            hasReliableHit=has_reliable_hit,
        )
        context.finalAnswer = answer
        return context

    def _fallback_answer(self, query: str) -> str:
        if not self.llm_client.can_chat():
            return "当前知识库中未查询到明确政策。你可以补充具体产品、地区或业务场景后再查询。"
        prompt = (
            "用户正在咨询银行贷款知识。当前知识库中未查询到足够明确的本行政策。"
            "你可以回答通用贷款知识，但不能编造本行具体利率、准入条件、审批时效或政策。"
            "如果问题涉及本行具体政策，必须说明“当前知识库中未查询到明确政策”。\n"
            f"用户问题：{query}"
        )
        try:
            return self.llm_client.chat_completion(
                [
                    {"role": "system", "content": "你是严谨的银行信贷知识助手。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                max_tokens=1000,
            ).strip()
        except Exception:
            return "当前知识库中未查询到明确政策。你可以补充具体产品、地区或业务场景后再查询。"
