from typing import Any, Dict, List

from fastapi import APIRouter
from bank_loan_copilot_python.knowledge_app.services.knowledge_service import KnowledgeService
from pydantic import BaseModel
from bank_loan_copilot_python.common.errors import internal_error

router = APIRouter(prefix="/knowledge", tags=["knowledge"])
service = KnowledgeService()

class KnowledgeQuery(BaseModel):
    question: str

class KnowledgeHit(BaseModel):
    source: str
    content: str
    score: float

class KnowledgeResponse(BaseModel):
    question: str
    rewritten_question: str
    hits: List[KnowledgeHit]
    answer: str

@router.post("/query", response_model=KnowledgeResponse)
def query_knowledge(request: KnowledgeQuery):
    """知识库查询接口。

    接收用户问题，调用 KnowledgeService 进行知识检索与回答构建。
    返回知识检索结果和最终回答。
    """
    try:
        return service.answer_question(request.question)
    except Exception as e:
        raise internal_error(str(e))
