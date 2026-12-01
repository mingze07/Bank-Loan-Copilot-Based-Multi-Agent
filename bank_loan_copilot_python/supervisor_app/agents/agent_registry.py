from __future__ import annotations

from typing import Dict, List

from pydantic import BaseModel


class AgentCapability(BaseModel):
    name: str
    description: str
    intents: List[str]


class WorkflowDefinition(BaseModel):
    name: str
    intent: str
    agents: List[str]


class AgentRegistry:
    def __init__(self):
        self.capabilities: Dict[str, AgentCapability] = {
            "IntentRecognitionAgent": AgentCapability(
                name="IntentRecognitionAgent",
                description="使用 LLM 理解用户真实意图，抽取槽位，输出结构化 Intent JSON，不执行业务逻辑。",
                intents=["LOAN_KNOWLEDGE", "PRODUCT_RECOMMEND", "RISK_ASSESSMENT", "CUSTOMER_PROFILE_REQUIRED", "GENERAL_CHAT", "UNKNOWN"],
            ),
            "CustomerProfileAgent": AgentCapability(
                name="CustomerProfileAgent",
                description="判断会话是否已有客户身份和客户画像，查询客户画像，识别画像缺失字段并写入 AgentContext。",
                intents=["PRODUCT_RECOMMEND", "RISK_ASSESSMENT", "CUSTOMER_PROFILE_REQUIRED"],
            ),
            "LoanKnowledgeAgent": AgentCapability(
                name="LoanKnowledgeAgent",
                description="处理贷款知识、贷款政策、贷款规则、本行贷款策略咨询，优先使用 RAG 知识库。",
                intents=["LOAN_KNOWLEDGE"],
            ),
            "RiskAssessmentAgent": AgentCapability(
                name="RiskAssessmentAgent",
                description="根据客户画像评估收入、负债、征信、逾期、失信、被执行、违法记录和工作稳定性。",
                intents=["PRODUCT_RECOMMEND", "RISK_ASSESSMENT"],
            ),
            "ProductRecommendationAgent": AgentCapability(
                name="ProductRecommendationAgent",
                description="风险通过后根据客户画像和贷款产品规则匹配贷款产品、计算额度和月供。",
                intents=["PRODUCT_RECOMMEND"],
            ),
        }
        self.workflows: Dict[str, WorkflowDefinition] = {
            "LOAN_KNOWLEDGE": WorkflowDefinition(
                name="loan_knowledge_workflow",
                intent="LOAN_KNOWLEDGE",
                agents=["LoanKnowledgeAgent"],
            ),
            "PRODUCT_RECOMMEND": WorkflowDefinition(
                name="product_recommend_workflow",
                intent="PRODUCT_RECOMMEND",
                agents=["CustomerProfileAgent", "RiskAssessmentAgent", "ProductRecommendationAgent"],
            ),
            "RISK_ASSESSMENT": WorkflowDefinition(
                name="risk_assessment_workflow",
                intent="RISK_ASSESSMENT",
                agents=["CustomerProfileAgent", "RiskAssessmentAgent"],
            ),
            "CUSTOMER_PROFILE_REQUIRED": WorkflowDefinition(
                name="customer_profile_workflow",
                intent="CUSTOMER_PROFILE_REQUIRED",
                agents=["CustomerProfileAgent"],
            ),
        }

    def describe_capabilities(self) -> List[Dict[str, object]]:
        return [capability.model_dump() if hasattr(capability, "model_dump") else capability.dict() for capability in self.capabilities.values()]

    def workflow_for_intent(self, intent: str) -> WorkflowDefinition | None:
        return self.workflows.get(intent)
