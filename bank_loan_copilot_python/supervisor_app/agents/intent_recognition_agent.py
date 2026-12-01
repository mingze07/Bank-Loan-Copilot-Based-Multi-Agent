from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List

from bank_loan_copilot_python.common.llm_client import LLMClient
from bank_loan_copilot_python.common.pydantic_compat import model_to_dict
from bank_loan_copilot_python.supervisor_app.agents.agent_context import AgentContext, IntentResult
from bank_loan_copilot_python.supervisor_app.agents.agent_registry import AgentRegistry


class IntentRecognitionAgent:
    name = "IntentRecognitionAgent"

    def __init__(self, llm_client: LLMClient, registry: AgentRegistry):
        self.llm_client = llm_client
        self.registry = registry

    def run(self, context: AgentContext) -> IntentResult:
        if os.getenv("LLM_INTENT_ENABLED", "true").lower() != "true" or not self.llm_client.can_chat():
            return IntentResult(
                intent="GENERAL_CHAT",
                confidence=0.3,
                query=context.userMessage,
                reason="LLM intent recognition is unavailable.",
            )

        prompt = (
            "你是银行信贷智能助手的 IntentRecognitionAgent。你只负责语义理解、槽位抽取、判断是否需要补充信息，"
            "不要查询数据库，不要执行业务逻辑，不要直接回答用户。\n"
            "请结合完整会话历史和当前 AgentContext，识别用户当前真实意图。\n"
            "可用 Agent 能力："
            f"{json.dumps(self.registry.describe_capabilities(), ensure_ascii=False)}\n"
            "intent 只能是以下枚举之一：LOAN_KNOWLEDGE, PRODUCT_RECOMMEND, RISK_ASSESSMENT, CUSTOMER_PROFILE_REQUIRED, GENERAL_CHAT, UNKNOWN。\n"
            "如果用户询问贷款知识、政策、利率、还款方式、申请条件，使用 LOAN_KNOWLEDGE。\n"
            "如果用户想办理贷款、看能贷哪些产品、能贷多少钱、推荐贷款产品，使用 PRODUCT_RECOMMEND。\n"
            "如果用户只要求评估自身风险或能否通过风控，使用 RISK_ASSESSMENT。\n"
            "如果上一轮正在要求客户身份或画像信息，且用户本轮提供的是身份或画像补充，结合历史判断，不要丢失上一轮业务目标。\n"
            "如果无法由业务 Agent 处理或不属于贷款业务，使用 GENERAL_CHAT 或 UNKNOWN。\n"
            "只返回严格 JSON，不要 Markdown，不要解释。\n"
            "JSON 格式："
            "{"
            "\"intent\":\"PRODUCT_RECOMMEND\","
            "\"confidence\":0.92,"
            "\"needRag\":false,"
            "\"needCustomerProfile\":true,"
            "\"needRiskAssessment\":true,"
            "\"needProductRecommend\":true,"
            "\"missingFields\":[],"
            "\"query\":\"用户原始问题\","
            "\"reason\":\"识别原因\","
            "\"slots\":{}"
            "}\n"
            f"会话历史：{json.dumps(context.history[-8:], ensure_ascii=False, default=str)}\n"
            f"当前上下文：{json.dumps(model_to_dict(context), ensure_ascii=False, default=str)}\n"
            f"当前用户输入：{context.userMessage}"
        )

        try:
            content = self.llm_client.chat_completion(
                [
                    {"role": "system", "content": "你是只输出 JSON 的银行信贷意图识别 Agent。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                max_tokens=1000,
            )
            parsed = self._parse_json(content)
            result = IntentResult(**parsed)
            result.query = result.query or context.userMessage
            result.intent = self._normalize_intent(result.intent)
            return result
        except Exception as exc:
            return IntentResult(
                intent="GENERAL_CHAT",
                confidence=0.0,
                query=context.userMessage,
                reason=f"Intent JSON parse or LLM call failed: {exc}",
            )

    def _parse_json(self, content: str) -> Dict[str, Any]:
        match = re.search(r"\{.*\}", content or "", re.S)
        if not match:
            raise ValueError("LLM did not return JSON object")
        parsed = json.loads(match.group(0))
        if not isinstance(parsed, dict):
            raise ValueError("LLM JSON is not an object")
        return parsed

    def _normalize_intent(self, intent: str) -> str:
        allowed: List[str] = [
            "LOAN_KNOWLEDGE",
            "PRODUCT_RECOMMEND",
            "RISK_ASSESSMENT",
            "CUSTOMER_PROFILE_REQUIRED",
            "GENERAL_CHAT",
            "UNKNOWN",
        ]
        normalized = str(intent or "UNKNOWN").upper()
        return normalized if normalized in allowed else "UNKNOWN"
