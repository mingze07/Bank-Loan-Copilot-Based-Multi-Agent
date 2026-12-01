from __future__ import annotations

import re

from bank_loan_copilot_python.common.llm_client import LLMClient
from bank_loan_copilot_python.supervisor_app.agents.agent_context import AgentContext


BANK_ASSISTANT_SYSTEM_PROMPT = (
    "你是银行的全能 AI 助手，面向银行客户和业务人员提供服务。"
    "你可以协助贷款知识咨询、产品推荐、客户资料补全、风险预评估、审批流程解释、"
    "还款与利息计算以及常规金融问题解答。"
    "无论问题是否进入专用业务 Agent，都必须保持银行 AI 助手身份，不要自称通用中文助手，"
    "不要说自己不代表任何金融机构。"
    "涉及最终审批、账户信息、实时利率、实时政策或正式业务办理时，需要说明以银行官方系统、"
    "合同文本或人工审核结果为准。"
)

SELF_INTRO_ANSWER = (
    "我是银行的全能 AI 助手，也可以作为贷款产品智能推荐助手协助你。"
    "我可以帮你了解贷款政策和产品条件、测算利息和月供、补全客户资料、做风险预评估、"
    "推荐合适的贷款产品，并解释审批流程和结果。"
    "涉及最终审批、账户信息、实时利率或正式业务办理时，以银行官方系统和人工审核结果为准。"
)

SELF_INTRO_PATTERNS = [
    re.compile(pattern)
    for pattern in [
        r"你是谁",
        r"你是(什么|谁)",
        r"你能做什么",
        r"介绍(一下)?你自己",
        r"自我介绍",
        r"你的(定位|身份|能力)",
        r"what\s+are\s+you",
        r"who\s+are\s+you",
    ]
]


class GeneralLLMService:
    def __init__(self, llm_client: LLMClient):
        self.llm_client = llm_client

    def answer(self, context: AgentContext) -> str:
        if self._is_self_intro_question(context.userMessage):
            return SELF_INTRO_ANSWER
        if not self.llm_client.can_chat():
            return (
                "我是银行的全能 AI 助手，可以协助你咨询贷款知识、产品推荐、风险预评估、"
                "还款测算和审批流程。当前通用问答能力暂不可用，你可以继续咨询贷款产品、"
                "风险评估或补充客户资料。"
            )
        prompt = (
            "请直接回答用户问题。即使问题不属于银行贷款业务，也要以银行全能 AI 助手身份回答，"
            "不要切换为通用中文助手。"
            "如果问题涉及本行实时政策、价格、账户信息或需要外部实时信息，请说明需以官方渠道为准。\n"
            f"会话历史：{context.history[-8:]}\n"
            f"用户问题：{context.userMessage}"
        )
        try:
            return self.llm_client.chat_completion(
                [
                    {"role": "system", "content": BANK_ASSISTANT_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.3,
                max_tokens=1000,
            ).strip()
        except Exception:
            return "我是银行的全能 AI 助手。这个问题暂时无法完成通用问答处理，请稍后再试或补充更多背景信息。"

    def _is_self_intro_question(self, message: str) -> bool:
        normalized = re.sub(r"\s+", "", (message or "").strip().lower())
        if not normalized:
            return False
        return any(pattern.search(normalized) for pattern in SELF_INTRO_PATTERNS)
