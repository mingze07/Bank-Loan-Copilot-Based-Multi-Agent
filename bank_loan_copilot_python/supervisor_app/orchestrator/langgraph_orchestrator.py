from __future__ import annotations

from typing import Any, Dict, TypedDict

from langgraph.graph import END, StateGraph

from bank_loan_copilot_python.common.llm_client import LLMClient
from bank_loan_copilot_python.common.agents import (
    CrossCheckAgent,
    DecisionAgent,
    EvaluatorAgent,
    KnowledgeAgent,
    LoanRecommendationAgent,
    PlannerAgent,
    RiskAgent,
    SummaryAgent,
)
from bank_loan_copilot_python.common.pydantic_compat import model_to_dict
from bank_loan_copilot_python.common.skills import (
    CrossCheckSkill,
    DecisionSkill,
    KnowledgeSkill,
    LoanSkill,
    RiskSkill,
    SkillRegistry,
    SummarySkill,
    coerce_application,
)
from bank_loan_copilot_python.knowledge_app.services.knowledge_service import KnowledgeService
from bank_loan_copilot_python.loan_app.services.loan_service import LoanService
from bank_loan_copilot_python.risk_app.services.risk_service import RiskService
from bank_loan_copilot_python.supervisor_app.models.task_context import TaskContext, TaskStatus
from bank_loan_copilot_python.supervisor_app.services.persistence import push_manual_review, save_context


class LoanApprovalGraphState(TypedDict, total=False):
    context: TaskContext
    application: Dict[str, Any]
    instruction: str
    knowledge: Dict[str, Any]
    loan: Dict[str, Any]
    risk: Dict[str, Any]
    cross_check: Dict[str, Any]
    decision: Dict[str, str]
    summary: str
    action: str
    planner: Dict[str, Any]
    evaluation: Dict[str, Any]
    completed_agents: list[str]
    current_agent: str
    latest_output: Any
    iteration: int


class LangGraphAgentOrchestrator:
    """LangGraph-backed deterministic multi-agent workflow.

    LangGraph is used as the state machine for loan approval. LLM output is
    limited to summary generation, while risk and decision transitions remain
    deterministic and auditable.
    """

    def __init__(self, llm_client: LLMClient = None):
        self.llm_client = llm_client or LLMClient()
        self.knowledge_service = KnowledgeService()
        self.loan_service = LoanService()
        self.risk_service = RiskService()
        self.skill_registry = SkillRegistry([
            KnowledgeSkill(self.knowledge_service),
            LoanSkill(self.loan_service),
            RiskSkill(self.risk_service),
            CrossCheckSkill(),
            DecisionSkill(),
            SummarySkill(self.llm_client),
        ])
        self.agents = {
            "planner": PlannerAgent(),
            "knowledge": KnowledgeAgent(self.knowledge_service),
            "loan": LoanRecommendationAgent(self.loan_service),
            "risk": RiskAgent(self.risk_service),
            "cross_check": CrossCheckAgent(),
            "decision": DecisionAgent(),
            "summary": SummaryAgent(self.llm_client),
            "evaluator": EvaluatorAgent(),
        }
        self.graph = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(LoanApprovalGraphState)
        graph.add_node("planner_step", self._planner_node)
        graph.add_node("knowledge_step", self._knowledge_node)
        graph.add_node("loan_step", self._loan_node)
        graph.add_node("risk_step", self._risk_node)
        graph.add_node("cross_check_step", self._cross_check_node)
        graph.add_node("decision_step", self._decision_node)
        graph.add_node("summary_step", self._summary_node)
        graph.add_node("evaluator_step", self._evaluator_node)
        graph.add_node("ask_user_step", self._ask_user_node)
        graph.add_node("approve_step", self._approve_node)
        graph.add_node("manual_review_step", self._manual_review_node)
        graph.add_node("reject_step", self._reject_node)

        graph.set_entry_point("planner_step")
        graph.add_conditional_edges(
            "planner_step",
            self._route_after_planner,
            {
                "knowledge": "knowledge_step",
                "loan": "loan_step",
                "risk": "risk_step",
                "cross_check": "cross_check_step",
                "decision": "decision_step",
                "summary": "summary_step",
                "ask_user": "ask_user_step",
                "approve": "approve_step",
                "manual_review": "manual_review_step",
                "reject": "reject_step",
            },
        )
        graph.add_edge("knowledge_step", "evaluator_step")
        graph.add_edge("loan_step", "evaluator_step")
        graph.add_edge("risk_step", "evaluator_step")
        graph.add_edge("cross_check_step", "evaluator_step")
        graph.add_edge("decision_step", "evaluator_step")
        graph.add_edge("summary_step", "evaluator_step")
        graph.add_conditional_edges(
            "evaluator_step",
            self._route_after_evaluator,
            {
                "planner": "planner_step",
                "ask_user": "ask_user_step",
                "approve": "approve_step",
                "manual_review": "manual_review_step",
                "reject": "reject_step",
            },
        )
        graph.add_edge("ask_user_step", END)
        graph.add_edge("approve_step", END)
        graph.add_edge("manual_review_step", END)
        graph.add_edge("reject_step", END)
        return graph.compile()

    def _save_step(self, state: LoanApprovalGraphState, step: str) -> None:
        context = state["context"]
        context.current_step = step
        save_context(context)

    def _record_agent_execution(self, state: LoanApprovalGraphState, agent_key: str, execution) -> Any:
        context = state["context"]
        context.agent_results.setdefault("agent_traces", {})[agent_key] = execution.trace
        context.agent_results.setdefault("agent_reflections", {})[agent_key] = execution.reflection
        if hasattr(execution, "to_observation"):
            context.agent_results.setdefault("agent_observability", {})[agent_key] = execution.to_observation()
        return execution.output

    def _completed(self, state: LoanApprovalGraphState) -> list[str]:
        return list(state.get("completed_agents", []))

    def _mark_completed(self, state: LoanApprovalGraphState, agent_key: str, output: Any) -> Dict[str, Any]:
        completed_agents = self._completed(state)
        if agent_key not in completed_agents:
            completed_agents.append(agent_key)
        return {
            "completed_agents": completed_agents,
            "current_agent": agent_key,
            "latest_output": output,
        }

    def _planner_node(self, state: LoanApprovalGraphState) -> Dict[str, Any]:
        self._save_step(state, "planner")
        execution = self.agents["planner"].run({
            "application": state["application"],
            "agent_results": state["context"].agent_results,
            "completed_agents": state.get("completed_agents", []),
            "evaluation": state.get("evaluation", {}),
        })
        planner = self._record_agent_execution(state, "planner", execution)
        state["context"].agent_results["planner"] = planner
        save_context(state["context"])
        return {
            "planner": planner,
            "iteration": state.get("iteration", 0) + 1,
        }

    def _knowledge_node(self, state: LoanApprovalGraphState) -> Dict[str, Any]:
        self._save_step(state, "knowledge")
        execution = self.agents["knowledge"].run({
            "application": state["application"],
            "question": state.get("instruction", ""),
        })
        knowledge = self._record_agent_execution(state, "knowledge", execution)
        state["context"].agent_results["knowledge"] = knowledge
        save_context(state["context"])
        return {"knowledge": knowledge, **self._mark_completed(state, "knowledge", knowledge)}

    def _loan_node(self, state: LoanApprovalGraphState) -> Dict[str, Any]:
        self._save_step(state, "loan")
        execution = self.agents["loan"].run({
            "application": state["application"],
            "knowledge": state.get("knowledge", {}),
        })
        loan = self._record_agent_execution(state, "loan", execution)
        state["context"].agent_results["loan"] = loan
        save_context(state["context"])
        return {"loan": loan, **self._mark_completed(state, "loan", loan)}

    def _risk_node(self, state: LoanApprovalGraphState) -> Dict[str, Any]:
        self._save_step(state, "risk")
        execution = self.agents["risk"].run({
            "application": state["application"],
            "loan": state.get("loan", {}),
        })
        risk = self._record_agent_execution(state, "risk", execution)
        state["context"].agent_results["risk"] = risk
        save_context(state["context"])
        return {"risk": risk, **self._mark_completed(state, "risk", risk)}

    def _cross_check_node(self, state: LoanApprovalGraphState) -> Dict[str, Any]:
        self._save_step(state, "cross_check")
        execution = self.agents["cross_check"].run({
            "application": state["application"],
            "knowledge": state.get("knowledge", {}),
            "loan": state.get("loan", {}),
            "risk": state.get("risk", {}),
        })
        cross_check = self._record_agent_execution(state, "cross_check", execution)
        state["context"].agent_results["cross_check"] = cross_check
        save_context(state["context"])
        return {"cross_check": cross_check, **self._mark_completed(state, "cross_check", cross_check)}

    def _decision_node(self, state: LoanApprovalGraphState) -> Dict[str, Any]:
        self._save_step(state, "decision")
        execution = self.agents["decision"].run({
            "loan": state.get("loan", {}),
            "risk": state.get("risk", {}),
            "cross_check": state.get("cross_check", {}),
        })
        decision = self._record_agent_execution(state, "decision", execution)
        state["context"].agent_results["decision"] = decision
        save_context(state["context"])
        return {"decision": decision, "action": decision.get("action", "reject"), **self._mark_completed(state, "decision", decision)}

    def _summary_node(self, state: LoanApprovalGraphState) -> Dict[str, Any]:
        self._save_step(state, "summary")
        execution = self.agents["summary"].run({
            "instruction": state.get("instruction", ""),
            "knowledge": state.get("knowledge", {}),
            "loan": state.get("loan", {}),
            "risk": state.get("risk", {}),
            "cross_check": state.get("cross_check", {}),
            "decision": state.get("decision", {}),
        })
        summary = self._record_agent_execution(state, "summary", execution)
        state["context"].agent_results["summary"] = summary
        save_context(state["context"])
        return {"summary": summary, **self._mark_completed(state, "summary", summary)}

    def _evaluator_node(self, state: LoanApprovalGraphState) -> Dict[str, Any]:
        self._save_step(state, "evaluator")
        execution = self.agents["evaluator"].run({
            "current_agent": state.get("current_agent"),
            "latest_output": state.get("latest_output"),
            "agent_results": state["context"].agent_results,
        })
        evaluation = self._record_agent_execution(state, "evaluator", execution)
        state["context"].agent_results["evaluator"] = evaluation
        save_context(state["context"])
        return {"evaluation": evaluation}

    def _route_after_planner(self, state: LoanApprovalGraphState) -> str:
        planner = state.get("planner", {})
        next_action = planner.get("next_action")
        if next_action == "ask_user":
            return "ask_user"
        if next_action == "finalize":
            return self._route_by_decision(state)
        next_agent = planner.get("next_agent")
        return next_agent if next_agent in {"knowledge", "loan", "risk", "cross_check", "decision", "summary"} else "ask_user"

    def _route_after_evaluator(self, state: LoanApprovalGraphState) -> str:
        evaluation = state.get("evaluation", {})
        if state.get("current_agent") == "summary" or evaluation.get("next_action") == "finalize":
            return self._route_by_decision(state)
        if evaluation.get("next_action") == "ask_user":
            return "ask_user"
        return "planner"

    def _route_by_decision(self, state: LoanApprovalGraphState) -> str:
        planner = state.get("planner", {})
        required_agents = set(planner.get("required_agents") or [])
        if "decision" not in required_agents and state.get("summary"):
            return "approve"
        action = state.get("action") or state.get("decision", {}).get("action", "reject")
        return action if action in {"approve", "manual_review", "reject"} else "reject"

    def _ask_user_node(self, state: LoanApprovalGraphState) -> Dict[str, Any]:
        context = state["context"]
        planner = state.get("planner", {})
        context.current_step = "awaiting_input"
        context.status = TaskStatus.pending
        context.agent_results["clarification_request"] = {
            "missing_fields": planner.get("missing_fields", []),
            "message": self._build_clarification_message(planner.get("missing_fields", [])),
        }
        save_context(context)
        return {}

    def _build_clarification_message(self, missing_fields: list[str]) -> str:
        if not missing_fields:
            return "需要补充贷款申请信息后继续审批。"
        return "请补充以下贷款申请信息：" + ", ".join(missing_fields) + "。"

    def _approve_node(self, state: LoanApprovalGraphState) -> Dict[str, Any]:
        context = state["context"]
        context.current_step = "completed"
        context.status = TaskStatus.completed
        save_context(context)
        return {}

    def _manual_review_node(self, state: LoanApprovalGraphState) -> Dict[str, Any]:
        context = state["context"]
        context.current_step = "manual_review"
        context.status = TaskStatus.manual_review
        decision = state.get("decision", {})
        push_manual_review(
            context.task_id,
            decision.get("reason", "中风险或反思检查需人工复核"),
            {"risk_result": state.get("risk"), "loan_result": state.get("loan")},
        )
        save_context(context)
        return {}

    def _reject_node(self, state: LoanApprovalGraphState) -> Dict[str, Any]:
        context = state["context"]
        context.current_step = "rejected"
        context.status = TaskStatus.failed
        save_context(context)
        return {}

    def run(self, context: TaskContext) -> None:
        application = coerce_application(context.request_data)
        initial_state: LoanApprovalGraphState = {
            "context": context,
            "application": model_to_dict(application),
            "instruction": application.loan_purpose,
            "completed_agents": [],
            "iteration": 0,
        }
        context.current_step = "langgraph"
        save_context(context)
        self.graph.invoke(initial_state)
