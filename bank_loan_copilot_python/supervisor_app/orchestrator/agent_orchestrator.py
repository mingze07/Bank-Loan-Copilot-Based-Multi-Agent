from typing import Any, Dict
import os
from bank_loan_copilot_python.supervisor_app.models.task_context import TaskContext, TaskStatus
from bank_loan_copilot_python.knowledge_app.services.knowledge_service import KnowledgeService
from bank_loan_copilot_python.loan_app.services.loan_service import LoanService
from bank_loan_copilot_python.risk_app.services.risk_service import RiskService
from bank_loan_copilot_python.supervisor_app.services.persistence import save_context, push_manual_review
from bank_loan_copilot_python.mcp_gateway.services.mcp_service import McpService
from bank_loan_copilot_python.common.skills import CrossCheckSkill, EvaluatorSkill, PlannerSkill
from bank_loan_copilot_python.common.pydantic_compat import model_to_dict


class AgentOrchestrator:
    def __init__(self):
        self.knowledge_service = KnowledgeService()
        self.loan_service = LoanService()
        self.risk_service = RiskService()
        self.planner_skill = PlannerSkill()
        self.cross_check_skill = CrossCheckSkill()
        self.evaluator_skill = EvaluatorSkill()
        # 可选：通过 MCP 网关代理工具调用（用于灰度/集中治理）
        self.use_mcp_proxy = os.getenv("USE_MCP_PROXY", "false").lower() == "true"
        self.mcp_service = McpService() if self.use_mcp_proxy else None
        self.decision_handlers = {
            "reject": self._finalize_reject,
            "manual_review": self._finalize_manual_review,
            "approve": self._finalize_approve,
        }

    def run(self, context: TaskContext):
        """执行多 Agent 流程，依次调用知识、贷款、风险三个 Agent。

        结果按顺序写入 `TaskContext.agent_results`，并在每个步骤后持久化到 Redis 以支持断点恢复。
        """
        planner = self._run_planner_step(context)
        if planner.get("next_action") == "ask_user":
            self._finalize_awaiting_input(context, planner)
            return

        self._run_knowledge_step(context)
        loan_result = self._run_loan_step(context)

        if self._should_reject_after_loan(loan_result):
            self._finalize_reject(context, "loan stage returned no valid recommendation")
            return

        risk_result = self._run_risk_step(context, loan_result)
        cross_check = self._run_cross_check_step(context, loan_result, risk_result)
        decision = self._decide_after_risk(risk_result, cross_check)
        context.agent_results["decision"] = decision
        context.agent_results["evaluator"] = self.evaluator_skill.execute({
            "current_agent": "decision",
            "latest_output": decision,
            "agent_results": context.agent_results,
        })
        self.decision_handlers.get(decision["action"], self._finalize_approve)(context, loan_result, risk_result, decision)

    def _run_planner_step(self, context: TaskContext) -> Dict[str, Any]:
        context.current_step = "planner"
        planner = self.planner_skill.execute({
            "application": model_to_dict(context.request_data),
            "agent_results": context.agent_results,
        })
        context.agent_results["planner"] = planner
        save_context(context)
        return planner

    def _run_knowledge_step(self, context: TaskContext) -> None:
        context.current_step = "knowledge"
        knowledge_result = self.knowledge_service.answer_question(context)
        context.agent_results["knowledge"] = knowledge_result
        save_context(context)

    def _run_loan_step(self, context: TaskContext) -> Dict[str, Any]:
        context.current_step = "loan"
        loan_result = self._resolve_loan_result(context)
        context.agent_results["loan"] = loan_result
        save_context(context)
        return loan_result

    def _run_risk_step(self, context: TaskContext, loan_result: Dict[str, Any]) -> Dict[str, Any]:
        context.current_step = "risk"
        risk_result = self.risk_service.evaluate(context, loan_result=loan_result)
        context.agent_results["risk"] = risk_result
        save_context(context)
        return risk_result

    def _run_cross_check_step(self, context: TaskContext, loan_result: Dict[str, Any], risk_result: Dict[str, Any]) -> Dict[str, Any]:
        context.current_step = "cross_check"
        cross_check = self.cross_check_skill.execute({
            "application": model_to_dict(context.request_data),
            "knowledge": context.agent_results.get("knowledge", {}),
            "loan": loan_result,
            "risk": risk_result,
        })
        context.agent_results["cross_check"] = cross_check
        save_context(context)
        return cross_check

    def _finalize_awaiting_input(self, context: TaskContext, planner: Dict[str, Any]) -> None:
        context.current_step = "awaiting_input"
        context.status = TaskStatus.pending
        missing_fields = planner.get("missing_fields", [])
        context.agent_results["clarification_request"] = {
            "missing_fields": missing_fields,
            "message": "请补充以下贷款申请信息：" + ", ".join(missing_fields) + "。" if missing_fields else "需要补充贷款申请信息后继续审批。",
        }
        save_context(context)

    def _resolve_loan_result(self, context: TaskContext) -> Dict[str, Any]:
        if self.use_mcp_proxy and self.mcp_service:
            return self._invoke_mcp_loan(context)
        if callable(self.loan_service):
            return self.loan_service(context)
        if hasattr(self.loan_service, "recommend"):
            return self.loan_service.recommend(context)
        raise AttributeError("loan_service must be callable or provide a recommend(context) method")

    def _invoke_mcp_loan(self, context: TaskContext) -> Dict[str, Any]:
        from bank_loan_copilot_python.common.pydantic_compat import model_to_dict

        payload = {"request": model_to_dict(context.request_data), "agent_results": context.agent_results}
        return self.mcp_service.invoke_tool("loan", payload)

    def _finalize_reject(self, context: TaskContext, loan_result: Dict[str, Any] = None, risk_result: Dict[str, Any] = None, decision: Dict[str, str] = None):
        context.current_step = "rejected"
        context.status = TaskStatus.failed
        context.agent_results.setdefault("decision", {})["action"] = "reject"
        if decision and "reason" in decision:
            context.agent_results["decision"]["reason"] = decision["reason"]
        save_context(context)

    def _finalize_manual_review(self, context: TaskContext, loan_result: Dict[str, Any], risk_result: Dict[str, Any], decision: Dict[str, str]):
        context.current_step = "manual_review"
        context.status = TaskStatus.manual_review
        context.agent_results.setdefault("decision", {})["reason"] = decision.get("reason", "中风险或反思检查需人工复核")
        push_manual_review(context.task_id, "中风险或反思检查需人工复核", {
            "risk_result": risk_result,
            "loan_result": loan_result,
        })
        save_context(context)

    def _finalize_approve(self, context: TaskContext, loan_result: Dict[str, Any] = None, risk_result: Dict[str, Any] = None, decision: Dict[str, str] = None):
        context.current_step = "completed"
        context.status = TaskStatus.completed
        save_context(context)

    def _should_reject_after_loan(self, loan_result: Dict[str, Any]) -> bool:
        if not loan_result or not isinstance(loan_result, dict):
            return True
        recommended_plan = loan_result.get("recommended_plan")
        if not recommended_plan or not isinstance(recommended_plan, dict):
            return True
        return recommended_plan.get("recommended_amount", 0) <= 0

    def _decide_after_risk(self, risk_result: Dict[str, Any], cross_check: Dict[str, Any] = None) -> Dict[str, str]:
        cross_check = cross_check or {}
        rules = [
            (
                lambda result: not result or not isinstance(result, dict),
                lambda _: {"action": "reject", "reason": "risk evaluation failed"},
            ),
            (
                lambda result: cross_check.get("severity") == "blocker",
                lambda _: {"action": "reject", "reason": "二次校验存在阻断问题，直接拒绝"},
            ),
            (
                lambda result: result.get("risk_level") == "高风险" and (result.get("reflection_issues") or result.get("high_risk_items")),
                lambda _: {"action": "manual_review", "reason": "高风险且存在风险项，需人工复核"},
            ),
            (
                lambda result: result.get("risk_level") == "中风险" or result.get("high_risk_items") or cross_check.get("issues"),
                lambda _: {"action": "manual_review", "reason": "中风险或存在风险项，需人工复核"},
            ),
            (
                lambda result: result.get("reflection_issues") and cross_check.get("severity") != "none",
                lambda _: {"action": "manual_review", "reason": "反思问题未通过二次校验消解，需人工复核"},
            ),
            (
                lambda result: result.get("risk_level") == "高风险" or "拒绝" in result.get("approval_suggestion", ""),
                lambda _: {"action": "reject", "reason": "high risk or reject suggestion"},
            ),
        ]

        for condition, result_fn in rules:
            if condition(risk_result):
                return result_fn(risk_result)

        return {"action": "approve", "reason": "risk level acceptable"}
