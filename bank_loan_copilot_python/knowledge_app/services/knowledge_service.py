import os
from typing import Dict, Any, List, Union
from bank_loan_copilot_python.common.llm_client import LLMClient
from bank_loan_copilot_python.common.vector_store import InMemoryVectorStore
from bank_loan_copilot_python.knowledge_app.prompt.prompt_builder import KnowledgePromptBuilder
from bank_loan_copilot_python.supervisor_app.models.task_context import TaskContext

class KnowledgeService:
    def __init__(self):
        self.llm_client = LLMClient()
        self.prompt_builder = KnowledgePromptBuilder()
        self.vector_store = InMemoryVectorStore(
            self.llm_client.embed_text,
            index_path=os.getenv("KNOWLEDGE_VECTOR_INDEX_PATH"),
        )
        self._load_knowledge_corpus()

    def _load_knowledge_corpus(self) -> None:
        documents = [
            {"id": "product_guide_1", "text": "经营贷适用于企业周转，通常期限较短，利率高于抵押贷。", "metadata": {"source": "product_guide"}},
            {"id": "product_guide_2", "text": "房产抵押贷款适合长期大额资金需求，审批时重点关注抵押物估值。", "metadata": {"source": "product_guide"}},
            {"id": "policy_db_1", "text": "信用贷款适合信用记录良好的客户，无抵押、审批速度快。", "metadata": {"source": "policy_db"}},
            {"id": "supply_chain_1", "text": "供应链贷款支持核心企业上下游客户，资金用于采购和支付流转。", "metadata": {"source": "policy_db"}},
        ]
        self.vector_store.add_documents(documents)

    def answer_question(self, question_or_context: Union[str, TaskContext]) -> Dict[str, Any]:
        """根据客户贷款用途或问题查询知识库，并返回结构化回答。"""
        if isinstance(question_or_context, str):
            question = question_or_context
        else:
            question = question_or_context.request_data.loan_purpose

        rewritten = self.prompt_builder.rewrite_query(question)
        hits = self.vector_store.query(rewritten, top_k=3)
        mapped_hits = [
            {"source": hit["metadata"].get("source", hit["id"]), "content": hit["text"], "score": hit["score"]}
            for hit in hits
        ]
        if self.llm_client.can_chat():
            prompt = (
                f"请基于以下知识片段回答用户问题：{question}\n"
                + "\n".join([f"[{hit['source']}] {hit['content']}" for hit in mapped_hits])
            )
            messages = [
                {"role": "system", "content": "你是银行信贷知识助手，基于检索结果给出明确的业务建议。"},
                {"role": "user", "content": prompt},
            ]
            try:
                answer = self.llm_client.chat_completion(messages, temperature=0.0, max_tokens=250)
            except Exception:
                answer = self.prompt_builder.build_answer(question, mapped_hits)
        else:
            answer = self.prompt_builder.build_answer(question, mapped_hits)

        return {
            "question": question,
            "rewritten_question": rewritten,
            "hits": mapped_hits,
            "answer": answer,
        }
