from __future__ import annotations

from typing import List

from bank_loan_copilot_python.supervisor_app.agents.agent_context import AgentContext, CustomerProfile
from bank_loan_copilot_python.supervisor_app.planning.planner_models import PlanningAction, PlanningDecision


class PlanningService:
    def __init__(self, max_iterations: int = 3):
        self.max_iterations = max_iterations

    def plan(self, context: AgentContext, retry_count: int = 0) -> PlanningDecision:
        intent = (context.intentResult.intent if context.intentResult else "") or ""
        intent = intent.upper()
        current_goal = self._goal_for_intent(intent)

        if self._has_temporary_profile_updates(context):
            return PlanningDecision(
                currentGoal="更新临时客户画像并重新推荐贷款产品",
                nextAction=PlanningAction.REQUEST_MISSING_PROFILE_FIELDS,
                reason="用户本轮更新了临时客户画像字段，先合并画像并使旧评估结果失效。",
                canProceed=False,
                retryCount=retry_count,
                maxIterations=self.max_iterations,
            )

        if self._should_fallback_to_general(context):
            return PlanningDecision(
                currentGoal=current_goal or "回答通用问题",
                nextAction=PlanningAction.GENERATE_GENERAL_ANSWER,
                reason="意图置信度或路由结果不足，先走通用回答兜底。",
                canProceed=False,
                retryCount=retry_count,
                maxIterations=self.max_iterations,
            )

        if retry_count >= self.max_iterations:
            return PlanningDecision(
                currentGoal=current_goal,
                nextAction=PlanningAction.END_CONVERSATION,
                reason="已达到最大规划循环次数，直接结束。",
                canProceed=False,
                retryCount=retry_count,
                maxIterations=self.max_iterations,
            )

        if intent == "LOAN_KNOWLEDGE":
            if context.finalAnswer or (context.ragResult and context.ragResult.answer):
                return PlanningDecision(
                    currentGoal=current_goal,
                    nextAction=PlanningAction.END_CONVERSATION,
                    reason="贷款知识回答已生成，结束当前轮次。",
                    canProceed=False,
                    retryCount=retry_count,
                    maxIterations=self.max_iterations,
                )
            return PlanningDecision(
                currentGoal=current_goal,
                nextAction=PlanningAction.ANSWER_LOAN_KNOWLEDGE,
                reason="用户意图属于贷款知识咨询，直接进入知识问答。",
                canProceed=True,
                retryCount=retry_count,
                maxIterations=self.max_iterations,
            )

        if intent in {"PRODUCT_RECOMMEND", "RISK_ASSESSMENT", "CUSTOMER_PROFILE_REQUIRED"}:
            return self._plan_product_or_risk(context, current_goal, retry_count)

        if context.finalAnswer:
            return PlanningDecision(
                currentGoal=current_goal or "回答通用问题",
                nextAction=PlanningAction.END_CONVERSATION,
                reason="当前轮已形成最终回答。",
                canProceed=False,
                retryCount=retry_count,
                maxIterations=self.max_iterations,
            )

        return PlanningDecision(
            currentGoal=current_goal or "回答通用问题",
            nextAction=PlanningAction.GENERATE_GENERAL_ANSWER,
            reason="当前问题不适合业务 Agent 处理，交由通用 LLM 回答。",
            canProceed=False,
            retryCount=retry_count,
            maxIterations=self.max_iterations,
        )

    def _plan_product_or_risk(self, context: AgentContext, current_goal: str, retry_count: int) -> PlanningDecision:
        profile = context.available_customer_profile()
        missing_fields = self._missing_profile_fields(context, profile)

        if profile is None:
            if context.customerIdentity is None:
                return PlanningDecision(
                    currentGoal=current_goal,
                    nextAction=PlanningAction.REQUEST_CUSTOMER_IDENTITY,
                    reason="缺少客户身份信息，先请求用户提供可查询身份。",
                    requiredFields=["customerIdentity"],
                    canProceed=False,
                    retryCount=retry_count,
                    maxIterations=self.max_iterations,
                )
            if context.profileNotFound or context.profileStatus in {"lookup_failed", "temporary_partial", "formal_partial"} or missing_fields:
                return PlanningDecision(
                    currentGoal=current_goal,
                    nextAction=PlanningAction.REQUEST_MISSING_PROFILE_FIELDS,
                    reason="正式画像未命中或画像不完整，进入手动补充模式。",
                    requiredFields=missing_fields,
                    canProceed=False,
                    retryCount=retry_count,
                    maxIterations=self.max_iterations,
                )
            return PlanningDecision(
                currentGoal=current_goal,
                nextAction=PlanningAction.QUERY_CUSTOMER_PROFILE,
                reason="已有身份信息，先查询客户画像。",
                requiredFields=[],
                canProceed=False,
                retryCount=retry_count,
                maxIterations=self.max_iterations,
            )

        if missing_fields:
            return PlanningDecision(
                currentGoal=current_goal,
                nextAction=PlanningAction.REQUEST_MISSING_PROFILE_FIELDS,
                reason="当前客户画像仍有缺失字段，需要用户补充。",
                requiredFields=missing_fields,
                canProceed=False,
                retryCount=retry_count,
                maxIterations=self.max_iterations,
            )

        risk = context.riskAssessmentResult
        if risk is None:
            return PlanningDecision(
                currentGoal=current_goal,
                nextAction=PlanningAction.ASSESS_RISK,
                reason="客户画像已可用，先进行风险评估。",
                canProceed=True,
                retryCount=retry_count,
                maxIterations=self.max_iterations,
            )

        if not risk.passed:
            return PlanningDecision(
                currentGoal=current_goal,
                nextAction=PlanningAction.END_CONVERSATION,
                reason="风险评估未通过，不再进入产品推荐。",
                canProceed=False,
                retryCount=retry_count,
                maxIterations=self.max_iterations,
            )

        if context.intentResult and context.intentResult.intent == "RISK_ASSESSMENT":
            return PlanningDecision(
                currentGoal=current_goal,
                nextAction=PlanningAction.END_CONVERSATION,
                reason="风险评估目标已完成。",
                canProceed=False,
                retryCount=retry_count,
                maxIterations=self.max_iterations,
            )

        if context.productRecommendationResult is None:
            return PlanningDecision(
                currentGoal=current_goal,
                nextAction=PlanningAction.RECOMMEND_PRODUCT,
                reason="风险通过，进入产品推荐。",
                canProceed=True,
                retryCount=retry_count,
                maxIterations=self.max_iterations,
            )

        if not self._recommendation_valid(context):
            return PlanningDecision(
                currentGoal=current_goal,
                nextAction=PlanningAction.VALIDATE_RECOMMENDATION,
                reason="推荐结果未通过校验，需要重新验证。",
                canProceed=True,
                retryCount=retry_count,
                maxIterations=self.max_iterations,
                validationPassed=False,
            )

        return PlanningDecision(
            currentGoal=current_goal,
            nextAction=PlanningAction.END_CONVERSATION,
            reason="推荐结果已生成并通过校验，结束当前轮次。",
            canProceed=False,
            retryCount=retry_count,
            maxIterations=self.max_iterations,
        )

    def _goal_for_intent(self, intent: str) -> str:
        return {
            "LOAN_KNOWLEDGE": "回答贷款知识咨询",
            "PRODUCT_RECOMMEND": "为客户推荐合适的贷款产品",
            "RISK_ASSESSMENT": "评估客户风险",
            "CUSTOMER_PROFILE_REQUIRED": "补齐客户画像信息",
            "GENERAL_CHAT": "回答通用问题",
            "UNKNOWN": "回答通用问题",
        }.get(intent, "回答通用问题")

    def _missing_profile_fields(self, context: AgentContext, profile: CustomerProfile | None) -> List[str]:
        if context.customerProfileMissingFields:
            return list(context.customerProfileMissingFields)
        if getattr(context, "missingFields", None):
            return list(context.missingFields)
        if profile is None:
            return []
        return []

    def _recommendation_valid(self, context: AgentContext) -> bool:
        result = context.productRecommendationResult
        profile = context.available_customer_profile()
        if not result or not result.items or not profile:
            return False
        max_payment = profile.monthlyIncome / 3 if profile.monthlyIncome > 0 else 0
        if max_payment <= 0:
            return False
        return all(item.monthlyPayment <= max_payment for item in result.items)

    def _should_fallback_to_general(self, context: AgentContext) -> bool:
        if context.routeFallbackReason not in {"low_confidence", "no_matching_agent"}:
            return False
        if context.has_available_customer_profile():
            return False
        if context.ragResult or context.productRecommendationResult or context.riskAssessmentResult:
            return False
        return True

    def _has_temporary_profile_updates(self, context: AgentContext) -> bool:
        if context.formalCustomerProfile is not None:
            return False
        if context.temporaryCustomerProfile is None and context.customerProfile is None:
            return False
        return bool(getattr(context, "currentProfileUpdates", {}) or {})
