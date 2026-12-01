from typing import List, Dict

class KnowledgePromptBuilder:
    def rewrite_query(self, question: str) -> str:
        """对用户问题进行简单清洗与重写，保持语义不变。"""
        return question.strip()

    def build_answer(self, question: str, hits: List[Dict[str, str]]) -> str:
        """构建知识库回答，整合检索命中结果并给出建议。"""
        source_text = "\n".join([f"[{hit['source']}] {hit['content']}" for hit in hits])
        return f"根据知识库回答：\n问题：{question}\n检索结果：\n{source_text}"
