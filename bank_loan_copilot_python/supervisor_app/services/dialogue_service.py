from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Callable, Dict, Optional

from bank_loan_copilot_python.common.llm_client import LLMClient
from bank_loan_copilot_python.common.pydantic_compat import model_to_dict
from bank_loan_copilot_python.knowledge_app.services.knowledge_service import KnowledgeService
from bank_loan_copilot_python.loan_app.services.loan_service import LoanService
from bank_loan_copilot_python.supervisor_app.agents.agent_context import AgentContext, IntentResult
from bank_loan_copilot_python.supervisor_app.agents.agent_registry import AgentRegistry
from bank_loan_copilot_python.supervisor_app.agents.customer_profile_agent import CustomerProfileAgent
from bank_loan_copilot_python.supervisor_app.agents.intent_recognition_agent import IntentRecognitionAgent
from bank_loan_copilot_python.supervisor_app.agents.loan_knowledge_agent import LoanKnowledgeAgent
from bank_loan_copilot_python.supervisor_app.agents.product_recommendation_agent import ProductRecommendationAgent
from bank_loan_copilot_python.supervisor_app.agents.risk_assessment_agent import RiskAssessmentAgent
from bank_loan_copilot_python.supervisor_app.models.dialogue_context import DialogueMessageRequest, DialogueSession
from bank_loan_copilot_python.supervisor_app.orchestrator.intent_router import IntentRouter
from bank_loan_copilot_python.supervisor_app.planning.planner_models import PlanningAction
from bank_loan_copilot_python.supervisor_app.planning.planner_service import PlanningService
from bank_loan_copilot_python.supervisor_app.services.general_llm_service import GeneralLLMService
from bank_loan_copilot_python.supervisor_app.services.persistence import load_session, save_session

EventSink = Optional[Callable[[str, Dict[str, Any]], None]]


def _emit(event_sink: EventSink, event: str, agent: str, message: str, **data: Any) -> None:
    if event_sink:
        event_sink(event, {"agent": agent, "message": message, **data})


class DialogueService:
    def __init__(self):
        self.sessions: Dict[str, DialogueSession] = {}
        self.llm_client = LLMClient()
        self.registry = AgentRegistry()
        self.intent_agent = IntentRecognitionAgent(self.llm_client, self.registry)
        self.intent_router = IntentRouter(self.registry)
        self.planner = PlanningService(max_iterations=3)
        self.knowledge_agent = LoanKnowledgeAgent(KnowledgeService(), self.llm_client)
        self.customer_profile_agent = CustomerProfileAgent(LoanService())
        self.risk_agent = RiskAssessmentAgent()
        self.product_recommendation_agent = ProductRecommendationAgent()
        self.general_llm_service = GeneralLLMService(self.llm_client)

    def create_session(self, request: DialogueMessageRequest) -> DialogueSession:
        session_id = request.session_id or str(uuid.uuid4())
        session = self.sessions.get(session_id)
        if not session and request.session_id:
            session = load_session(session_id)
            if session and session.user_id != request.user_id:
                session = None
        if not session:
            session = DialogueSession(session_id=session_id, user_id=request.user_id)
        self.sessions[session_id] = session
        save_session(session)
        return session

    def get_session(self, session_id: str) -> Optional[DialogueSession]:
        return self.sessions.get(session_id) or load_session(session_id)

    def handle_message(self, request: DialogueMessageRequest, event_sink: EventSink = None) -> Dict[str, Any]:
        session = self.create_session(request)
        session.history.append({"speaker": "user", "message": request.message})
        session.updated_at = datetime.utcnow()

        context = self._load_agent_context(session, request.message)
        context.clear_round_answer()
        context.history = session.history
        context.userMessage = request.message

        _emit(event_sink, "agent_started", self.intent_agent.name, "正在识别用户意图。", stage="intent")
        _emit(event_sink, "tool_called", self.intent_agent.name, "调用 LLM 生成结构化 Intent JSON。", tool="llm_intent_classifier")
        intent_result = self.intent_agent.run(context)
        context.intentResult = intent_result
        context.currentProfileUpdates = self.customer_profile_agent.extract_current_profile_updates(context)
        context.profileChanged = False
        _emit(
            event_sink,
            "agent_finished",
            self.intent_agent.name,
            "意图识别完成。",
            stage="intent",
            intent=intent_result.intent,
            confidence=intent_result.confidence,
        )

        route_plan = self.intent_router.route(intent_result)
        context.routeWorkflow = str(route_plan.get("workflow") or "")
        context.routeFallbackReason = str(route_plan.get("fallback_reason") or "")
        context = self._run_planned_loop(context, event_sink)

        response = context.finalAnswer or self.general_llm_service.answer(context)
        context.finalAnswer = response
        session.current_intent = intent_result.intent
        session.current_step = context.nextAction or str(route_plan.get("workflow") or "general_llm_fallback")
        session.status = self._status_for_context(context)
        session.agent_context = model_to_dict(context)
        session.slots = dict(intent_result.slots or {})
        session.history.append({"speaker": "assistant", "message": response})
        save_session(session)

        return {
            "session_id": session.session_id,
            "response": response,
            "status": session.status,
            "intent_result": model_to_dict(intent_result),
            "workflow": str(route_plan.get("workflow") or context.nextAction or "general_llm_fallback"),
            "workflow_agents": route_plan.get("agents", []),
            "fallback_reason": route_plan.get("fallback_reason"),
            "agent_context": session.agent_context,
            "planning_trace": list(context.planningTrace or []),
            "planner_goal": context.currentGoal,
            "planner_action": context.nextAction,
        }

    def _run_planned_loop(self, context: AgentContext, event_sink: EventSink) -> AgentContext:
        for iteration in range(self.planner.max_iterations):
            decision = self.planner.plan(context, retry_count=iteration)
            context.currentGoal = decision.currentGoal
            context.nextAction = decision.nextAction.value
            context.planningRetryCount = iteration
            context.planningTrace.append(
                {
                    "currentGoal": decision.currentGoal,
                    "nextAction": decision.nextAction.value,
                    "reason": decision.reason,
                    "requiredFields": list(decision.requiredFields or []),
                    "canProceed": decision.canProceed,
                    "retryCount": iteration,
                    "maxIterations": decision.maxIterations,
                    "validationPassed": decision.validationPassed,
                }
            )
            _emit(
                event_sink,
                "agent_started",
                "PlanningLayer",
                "正在根据上下文选择下一步动作。",
                stage="planning",
                current_goal=decision.currentGoal,
                next_action=decision.nextAction.value,
                reason=decision.reason,
            )

            if decision.nextAction == PlanningAction.END_CONVERSATION:
                if not context.finalAnswer:
                    context.finalAnswer = self._finalize_answer(context)
                _emit(event_sink, "agent_finished", "PlanningLayer", "当前轮规划结束。", stage="planning", final=True)
                return context

            context = self._execute_action(context, decision.nextAction, event_sink, iteration)

            if decision.nextAction in {
                PlanningAction.ANSWER_LOAN_KNOWLEDGE,
                PlanningAction.GENERATE_GENERAL_ANSWER,
            }:
                return context

            if decision.nextAction in {
                PlanningAction.REQUEST_CUSTOMER_IDENTITY,
                PlanningAction.REQUEST_MISSING_PROFILE_FIELDS,
                PlanningAction.QUERY_CUSTOMER_PROFILE,
            }:
                if self._profile_ready_for_next_step(context):
                    context.clear_round_answer()
                    continue
                return context

            if decision.nextAction == PlanningAction.RECOMMEND_PRODUCT:
                continue

            if decision.nextAction == PlanningAction.VALIDATE_RECOMMENDATION:
                if context.productRecommendationResult and self.planner._recommendation_valid(context):
                    return context
                continue

        if not context.finalAnswer:
            context.finalAnswer = self._finalize_answer(context)
        return context

    def _execute_action(
        self,
        context: AgentContext,
        action: PlanningAction,
        event_sink: EventSink,
        iteration: int,
    ) -> AgentContext:
        if action == PlanningAction.ANSWER_LOAN_KNOWLEDGE:
            _emit(event_sink, "agent_started", self.knowledge_agent.name, "正在检索贷款知识库。", stage="knowledge")
            _emit(event_sink, "tool_called", self.knowledge_agent.name, "调用 RAG 知识库。", tool="rag_knowledge_base")
            context = self.knowledge_agent.run(context)
            _emit(event_sink, "agent_finished", self.knowledge_agent.name, "贷款知识回答已生成。", stage="knowledge")
            return context

        if action in {
            PlanningAction.REQUEST_CUSTOMER_IDENTITY,
            PlanningAction.REQUEST_MISSING_PROFILE_FIELDS,
            PlanningAction.QUERY_CUSTOMER_PROFILE,
        }:
            _emit(event_sink, "agent_started", self.customer_profile_agent.name, "正在检查客户身份和客户画像。", stage="customer_profile")
            _emit(event_sink, "tool_called", self.customer_profile_agent.name, "查询并更新当前会话客户画像。", tool="customer_profile_query")
            context = self.customer_profile_agent.run(context)
            profile = context.available_customer_profile()
            missing = list(context.customerProfileMissingFields or [])
            _emit(
                event_sink,
                "agent_finished",
                self.customer_profile_agent.name,
                "客户画像检查完成。",
                stage="customer_profile",
                missing_fields=missing,
                profile_source=context.active_profile_source(),
            )
            if action == PlanningAction.QUERY_CUSTOMER_PROFILE and profile is not None and not missing:
                context.customerProfile = profile
            return context

        if action == PlanningAction.ASSESS_RISK:
            _emit(event_sink, "agent_started", self.risk_agent.name, "正在进行风险评估。", stage="risk")
            context = self.risk_agent.run(context)
            risk = context.riskAssessmentResult
            _emit(
                event_sink,
                "agent_finished",
                self.risk_agent.name,
                "风险评估完成。",
                stage="risk",
                risk_level=risk.riskLevel if risk else "",
                passed=risk.passed if risk else False,
            )
            return context

        if action == PlanningAction.RECOMMEND_PRODUCT:
            _emit(event_sink, "agent_started", self.product_recommendation_agent.name, "正在匹配贷款产品并计算月供。", stage="product_recommend")
            _emit(event_sink, "tool_called", self.product_recommendation_agent.name, "调用产品规则和月供计算工具。", tool="product_recommendation")
            context = self.product_recommendation_agent.run(context)
            count = len(context.productRecommendationResult.items) if context.productRecommendationResult else 0
            _emit(event_sink, "agent_finished", self.product_recommendation_agent.name, "产品推荐完成。", stage="product_recommend", candidate_count=count)
            return context

        if action == PlanningAction.VALIDATE_RECOMMENDATION:
            valid = self._validate_recommendation(context)
            _emit(
                event_sink,
                "agent_finished",
                "PlanningLayer",
                "推荐结果校验完成。",
                stage="planning",
                validation_passed=valid,
            )
            return context

        if action == PlanningAction.GENERATE_GENERAL_ANSWER:
            context.finalAnswer = self.general_llm_service.answer(context)
            return context

        return context

    def _profile_ready_for_next_step(self, context: AgentContext) -> bool:
        profile = context.available_customer_profile()
        if not profile:
            return False
        missing = context.customerProfileMissingFields or getattr(context, "missingFields", [])
        if missing:
            return False
        if context.profileStatus not in {"temporary_ready", "formal_ready"}:
            return False
        return True

    def _load_agent_context(self, session: DialogueSession, message: str) -> AgentContext:
        if session.agent_context:
            try:
                if hasattr(AgentContext, "model_validate"):
                    context = AgentContext.model_validate(session.agent_context)
                else:
                    context = AgentContext.parse_obj(session.agent_context)
                context.userMessage = message
                context.clear_round_answer()
                context.currentProfileUpdates = {}
                context.profileChanged = False
                context.customerProfile = context.available_customer_profile()
                if not context.customerProfileMissingFields and getattr(context, "missingFields", None):
                    context.customerProfileMissingFields = list(context.missingFields)
                if not getattr(context, "missingFields", None) and context.customerProfileMissingFields:
                    context.missingFields = list(context.customerProfileMissingFields)
                return context
            except Exception:
                pass
        return AgentContext(sessionId=session.session_id, userMessage=message, history=session.history)

    def _format_risk_answer(self, context: AgentContext) -> str:
        risk = context.riskAssessmentResult
        if not risk:
            return "暂无法完成风险评估。"
        if risk.passed:
            return (
                f"风险评估通过，风险等级：{risk.riskLevel}。"
                "主要依据：" + "；".join(risk.reasons or ["客户画像满足基础准入要求。"])
            )
        return "风险评估未通过，风险等级：" + risk.riskLevel + "。原因：" + "；".join(risk.rejectReasons)

    def _validate_recommendation(self, context: AgentContext) -> bool:
        profile = context.available_customer_profile()
        result = context.productRecommendationResult
        if not profile or not result or not result.items:
            context.productRecommendationResult = None
            return False
        max_monthly_payment = profile.monthlyIncome / 3 if profile.monthlyIncome > 0 else 0
        if max_monthly_payment <= 0:
            context.productRecommendationResult = None
            return False
        valid = all(item.monthlyPayment <= max_monthly_payment for item in result.items)
        if not valid:
            context.productRecommendationResult = None
            context.finalAnswer = ""
        return valid

    def _finalize_answer(self, context: AgentContext) -> str:
        if context.finalAnswer:
            return context.finalAnswer
        if context.riskAssessmentResult and not context.riskAssessmentResult.passed:
            return self._format_risk_answer(context)
        if context.productRecommendationResult:
            return self.product_recommendation_agent._format_answer(context.productRecommendationResult)
        if context.ragResult and context.ragResult.answer:
            return context.ragResult.answer
        return self.general_llm_service.answer(context)

    def _status_for_context(self, context: AgentContext) -> str:
        if context.profileStatus in {"need_identity", "temporary_partial", "lookup_failed", "formal_partial"}:
            return "collecting"
        if context.riskAssessmentResult and not context.riskAssessmentResult.passed:
            return "rejected"
        return "advising"
