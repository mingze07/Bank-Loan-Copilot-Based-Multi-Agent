from __future__ import annotations

import time
from typing import Any, Dict, List

from bank_loan_copilot_python.common.agent_runtime import (
    AgentExecutionContext,
    AgentExecution,
    AgentStatus,
    AgentStep,
    AgentTraceRecorder,
    DEFAULT_TOOL_POLICY,
)
from bank_loan_copilot_python.common.llm_client import LLMClient
from bank_loan_copilot_python.common.skills import (
    CrossCheckSkill,
    DecisionSkill,
    EvaluatorSkill,
    KnowledgeSkill,
    LoanSkill,
    PlannerSkill,
    RiskSkill,
    SummarySkill,
)
from bank_loan_copilot_python.knowledge_app.services.knowledge_service import KnowledgeService
from bank_loan_copilot_python.loan_app.services.loan_service import LoanService
from bank_loan_copilot_python.risk_app.services.risk_service import RiskService


class BaseLoanAgent:
    name = "base_agent"
    goal = ""
    tool_name = ""
    tool_catalog: Dict[str, str] = {}

    def run(self, payload: Dict[str, Any]) -> AgentExecution:
        execution_context = AgentExecutionContext(
            agent_name=self.name,
            goal=self.goal,
            input_payload=dict(payload),
            allowed_tools=DEFAULT_TOOL_POLICY.allowed_tools(self.name),
        )
        recorder = AgentTraceRecorder(self.name)
        trace = recorder.steps
        errors: List[str] = []
        missing_fields: List[str] = []
        status = AgentStatus.succeeded
        output: Any = {}
        reflection: List[str] = []
        confidence = 0.85
        retryable = False
        fallback_used = False
        recorder.record("start", "Agent 开始执行", {
            "goal": self.goal,
            "allowed_tools": execution_context.allowed_tools,
            "input": execution_context.input_summary(),
        })
        try:
            observation = self.perceive(payload, trace)
            plan = self.plan(observation, trace)
            output = self.act(observation, plan, trace)
            reflection = self.reflect(observation, output, trace)
            missing_fields = self._extract_missing_fields(output)
            if reflection:
                confidence = 0.65
            if missing_fields:
                status = AgentStatus.failed_recoverable
                confidence = min(confidence, 0.55)
                retryable = True
        except Exception as exc:
            errors.append(str(exc))
            reflection.append(str(exc))
            status = AgentStatus.failed_recoverable
            confidence = 0.2
            retryable = True
            recorder.record("error", "Agent 执行失败，进入可恢复失败状态", {"error": str(exc)})
        recorder.record("finish", "Agent 执行完成", {
            "status": status.value,
            "confidence": confidence,
            "error_count": len(errors),
            "missing_fields": missing_fields,
            "duration_ms": recorder.duration_ms(),
        })
        return AgentExecution(
            agent_name=self.name,
            output=output,
            trace=recorder.to_trace(),
            reflection=reflection,
            status=status,
            confidence=confidence,
            errors=errors,
            missing_fields=missing_fields,
            retryable=retryable,
            fallback_used=fallback_used,
            allowed_tools=DEFAULT_TOOL_POLICY.allowed_tools(self.name),
            duration_ms=recorder.duration_ms(),
        )

    def perceive(self, payload: Dict[str, Any], trace: List[AgentStep]) -> Dict[str, Any]:
        trace.append(AgentStep("perceive", "读取输入上下文", {"keys": sorted(payload.keys())}))
        return dict(payload)

    def plan(self, observation: Dict[str, Any], trace: List[AgentStep]) -> List[str]:
        plan = ["validate_input", "call_tools", "produce_structured_output", "reflect"]
        trace.append(AgentStep("plan", "生成执行计划", {"plan": plan}))
        return plan

    def act(self, observation: Dict[str, Any], plan: List[str], trace: List[AgentStep]) -> Any:
        raise NotImplementedError

    def choose_tool(self, observation: Dict[str, Any], plan: List[str], trace: List[AgentStep]) -> str:
        if not self.tool_name:
            raise ValueError(f"{self.name} has no tool_name configured.")
        allowed_tools = DEFAULT_TOOL_POLICY.allowed_tools(self.name)
        if self.tool_name not in allowed_tools:
            raise PermissionError(f"{self.name} is not allowed to call {self.tool_name}")
        trace.append(AgentStep("choose_tool", "根据当前计划选择工具", {
            "selected_tool": self.tool_name,
            "available_tools": allowed_tools,
            "tool_catalog": self.tool_catalog,
        }))
        return self.tool_name

    def call_skill(self, payload: Dict[str, Any], trace: List[AgentStep], tool_name: str = None, plan: List[str] = None) -> Any:
        selected_tool = tool_name or self.choose_tool(payload, plan or [], trace)
        DEFAULT_TOOL_POLICY.assert_allowed(self.name, selected_tool)
        started = time.time()
        trace.append(AgentStep("tool_call", "调用授权工具", {"tool": selected_tool}))
        result = self.skill.execute(payload)
        trace.append(AgentStep("tool_result", "授权工具调用完成", {
            "tool": selected_tool,
            "duration_ms": round((time.time() - started) * 1000, 2),
        }))
        return result

    def reflect(self, observation: Dict[str, Any], output: Any, trace: List[AgentStep]) -> List[str]:
        issues = []
        if output is None or output == {}:
            issues.append("输出为空，需要人工检查。")
        trace.append(AgentStep("reflect", "执行结果自检", {"issues": issues}))
        return issues

    def _extract_missing_fields(self, output: Any) -> List[str]:
        if not isinstance(output, dict):
            return []
        missing = output.get("missing_fields")
        if isinstance(missing, list):
            return [str(item) for item in missing]
        if output.get("next_action") == "ask_user" and isinstance(output.get("missing_fields"), list):
            return [str(item) for item in output["missing_fields"]]
        return []


class KnowledgeAgent(BaseLoanAgent):
    name = "knowledge_agent"
    goal = "检索贷款政策、产品和审批知识，形成可追溯知识摘要。"
    tool_name = "knowledge_tool"
    tool_catalog = {"knowledge_tool": "检索政策、产品和审批知识。"}

    def __init__(self, service: KnowledgeService):
        self.skill = KnowledgeSkill(service)

    def plan(self, observation: Dict[str, Any], trace: List[AgentStep]) -> List[str]:
        plan = ["extract_question", "rewrite_query", "retrieve_vector_knowledge", "answer_with_sources"]
        trace.append(AgentStep("plan", "规划知识检索链路", {"plan": plan}))
        return plan

    def act(self, observation: Dict[str, Any], plan: List[str], trace: List[AgentStep]) -> Dict[str, Any]:
        output = self.call_skill(observation, trace, plan=plan)
        trace.append(AgentStep("act", "调用知识检索工具", {"hits": len(output.get("hits", []))}))
        return output

    def reflect(self, observation: Dict[str, Any], output: Dict[str, Any], trace: List[AgentStep]) -> List[str]:
        issues = []
        if not output.get("hits"):
            issues.append("知识库没有命中内容。")
        if not output.get("answer"):
            issues.append("知识回答为空。")
        trace.append(AgentStep("reflect", "检查知识命中和回答质量", {"issues": issues}))
        return issues


class PlannerAgent(BaseLoanAgent):
    name = "planner_agent"
    goal = "根据任务上下文动态规划下一步 Agent 或触发补件。"
    tool_name = "planner_tool"
    tool_catalog = {
        "planner_tool": "生成下一步编排计划。",
        "knowledge_tool": "需要补充政策依据时可调度。",
        "loan_tool": "需要产品推荐或额度测算时可调度。",
        "risk_tool": "需要征信、合规和规则评估时可调度。",
        "cross_check_tool": "需要校验跨 Agent 输出冲突时可调度。",
        "decision_tool": "需要形成审批动作时可调度。",
        "summary_tool": "需要生成最终业务结论时可调度。",
    }

    def __init__(self):
        self.skill = PlannerSkill()

    def plan(self, observation: Dict[str, Any], trace: List[AgentStep]) -> List[str]:
        plan = ["inspect_context", "detect_missing_fields", "select_next_agent", "define_stop_condition"]
        trace.append(AgentStep("plan", "规划动态调度链路", {"plan": plan}))
        return plan

    def act(self, observation: Dict[str, Any], plan: List[str], trace: List[AgentStep]) -> Dict[str, Any]:
        output = self.call_skill(observation, trace, plan=plan)
        trace.append(AgentStep("act", "生成下一步执行计划", {
            "next_action": output.get("next_action"),
            "next_agent": output.get("next_agent"),
            "missing_fields": output.get("missing_fields", []),
        }))
        return output

    def reflect(self, observation: Dict[str, Any], output: Dict[str, Any], trace: List[AgentStep]) -> List[str]:
        issues = []
        if output.get("next_action") == "run_agent" and not output.get("next_agent"):
            issues.append("计划要求执行 Agent 但缺少 next_agent。")
        trace.append(AgentStep("reflect", "检查计划可执行性", {"issues": issues}))
        return issues


class EvaluatorAgent(BaseLoanAgent):
    name = "evaluator_agent"
    goal = "评估当前 Agent 输出质量，并决定继续、重规划、追问或结束。"
    tool_name = "evaluator_tool"
    tool_catalog = {"evaluator_tool": "评估 Agent 输出质量并决定下一步。"}

    def __init__(self):
        self.skill = EvaluatorSkill()

    def plan(self, observation: Dict[str, Any], trace: List[AgentStep]) -> List[str]:
        plan = ["inspect_latest_output", "check_quality", "estimate_confidence", "choose_next_action"]
        trace.append(AgentStep("plan", "规划输出评估链路", {"plan": plan}))
        return plan

    def act(self, observation: Dict[str, Any], plan: List[str], trace: List[AgentStep]) -> Dict[str, Any]:
        output = self.call_skill(observation, trace, plan=plan)
        trace.append(AgentStep("act", "评估 Agent 输出", {
            "confidence": output.get("confidence"),
            "next_action": output.get("next_action"),
            "issue_count": len(output.get("issues", [])),
        }))
        return output

    def reflect(self, observation: Dict[str, Any], output: Dict[str, Any], trace: List[AgentStep]) -> List[str]:
        issues = []
        if output.get("confidence", 0) < 0.5 and output.get("next_action") == "continue":
            issues.append("低置信度评估不应直接继续。")
        trace.append(AgentStep("reflect", "检查评估动作一致性", {"issues": issues}))
        return issues


class LoanRecommendationAgent(BaseLoanAgent):
    name = "loan_agent"
    goal = "结合客户画像和贷款产品，生成可解释的贷款推荐方案。"
    tool_name = "loan_tool"
    tool_catalog = {
        "customer_tool": "查询或补全客户画像。",
        "knowledge_tool": "补充产品和政策依据。",
        "loan_tool": "生成贷款推荐方案。",
        "calculator_tool": "测算月供和还款计划。",
    }

    def __init__(self, service: LoanService):
        self.skill = LoanSkill(service)

    def plan(self, observation: Dict[str, Any], trace: List[AgentStep]) -> List[str]:
        plan = ["validate_application", "load_customer", "load_products", "select_product", "calculate_payment", "explain"]
        trace.append(AgentStep("plan", "规划产品推荐链路", {"plan": plan}))
        return plan

    def act(self, observation: Dict[str, Any], plan: List[str], trace: List[AgentStep]) -> Dict[str, Any]:
        output = self.call_skill(observation, trace, plan=plan)
        recommended_plan = output.get("recommended_plan", {})
        trace.append(AgentStep("act", "调用贷款推荐工具", {
            "product_id": recommended_plan.get("product_id"),
            "recommended_amount": recommended_plan.get("recommended_amount"),
        }))
        return output

    def reflect(self, observation: Dict[str, Any], output: Dict[str, Any], trace: List[AgentStep]) -> List[str]:
        issues = []
        plan = output.get("recommended_plan", {})
        if not plan:
            issues.append("缺少推荐方案。")
        elif plan.get("recommended_amount", 0) <= 0:
            issues.append("推荐额度无效。")
        if not output.get("customer_info"):
            issues.append("缺少客户信息。")
        trace.append(AgentStep("reflect", "检查推荐方案完整性", {"issues": issues}))
        return issues


class RiskAgent(BaseLoanAgent):
    name = "risk_agent"
    goal = "综合征信、合规、规则和反思检查，生成风险评估。"
    tool_name = "risk_tool"
    tool_catalog = {
        "credit_tool": "查询征信信息。",
        "compliance_tool": "查询合规命中情况。",
        "rule_engine_tool": "执行风险规则评分。",
        "reflection_tool": "检查风险结论一致性。",
        "knowledge_tool": "补充风险政策依据。",
        "risk_tool": "生成综合风险评估。",
    }

    def __init__(self, service: RiskService):
        self.skill = RiskSkill(service)

    def plan(self, observation: Dict[str, Any], trace: List[AgentStep]) -> List[str]:
        plan = ["load_credit", "load_compliance", "run_rule_engine", "generate_opinion", "reflect_consistency"]
        trace.append(AgentStep("plan", "规划风险评估链路", {"plan": plan}))
        return plan

    def act(self, observation: Dict[str, Any], plan: List[str], trace: List[AgentStep]) -> Dict[str, Any]:
        output = self.call_skill(observation, trace, plan=plan)
        trace.append(AgentStep("act", "调用风险评估工具", {
            "risk_score": output.get("risk_score"),
            "risk_level": output.get("risk_level"),
            "high_risk_items": len(output.get("high_risk_items", [])),
        }))
        return output

    def reflect(self, observation: Dict[str, Any], output: Dict[str, Any], trace: List[AgentStep]) -> List[str]:
        issues = []
        if output.get("risk_level") == "高风险" and not output.get("high_risk_items"):
            issues.append("高风险结果缺少高风险项明细。")
        issues.extend(output.get("reflection_issues", []))
        trace.append(AgentStep("reflect", "检查风险结论一致性", {"issues": issues}))
        return issues


class CrossCheckAgent(BaseLoanAgent):
    name = "cross_check_agent"
    goal = "交叉校验知识依据、贷款推荐和风险结论，识别审批链路中的冲突。"
    tool_name = "cross_check_tool"
    tool_catalog = {
        "knowledge_tool": "复核政策依据。",
        "loan_tool": "复核推荐方案。",
        "risk_tool": "复核风险结论。",
        "cross_check_tool": "识别跨 Agent 冲突。",
    }

    def __init__(self):
        self.skill = CrossCheckSkill()

    def plan(self, observation: Dict[str, Any], trace: List[AgentStep]) -> List[str]:
        plan = ["collect_outputs", "check_policy_grounding", "check_amount_limits", "check_risk_conflicts"]
        trace.append(AgentStep("plan", "规划二次交叉校验链路", {"plan": plan}))
        return plan

    def act(self, observation: Dict[str, Any], plan: List[str], trace: List[AgentStep]) -> Dict[str, Any]:
        output = self.call_skill(observation, trace, plan=plan)
        trace.append(AgentStep("act", "执行二次交叉校验", {
            "severity": output.get("severity"),
            "issue_count": len(output.get("issues", [])),
        }))
        return output

    def reflect(self, observation: Dict[str, Any], output: Dict[str, Any], trace: List[AgentStep]) -> List[str]:
        issues = [item.get("message", "") for item in output.get("issues", []) if item.get("severity") == "blocker"]
        trace.append(AgentStep("reflect", "检查二次校验结果", {"issues": issues}))
        return issues


class DecisionAgent(BaseLoanAgent):
    name = "decision_agent"
    goal = "基于推荐方案和风险评估做出可解释审批动作。"
    tool_name = "decision_tool"
    tool_catalog = {
        "decision_tool": "生成审批动作。",
        "cross_check_tool": "核查冲突是否阻断。",
        "risk_tool": "复核风险等级和审批建议。",
    }

    def __init__(self):
        self.skill = DecisionSkill()

    def plan(self, observation: Dict[str, Any], trace: List[AgentStep]) -> List[str]:
        plan = ["validate_loan", "validate_risk", "apply_policy_rules", "route_action"]
        trace.append(AgentStep("plan", "规划审批决策链路", {"plan": plan}))
        return plan

    def act(self, observation: Dict[str, Any], plan: List[str], trace: List[AgentStep]) -> Dict[str, str]:
        output = self.call_skill(observation, trace, plan=plan)
        trace.append(AgentStep("act", "调用审批决策策略", {"action": output.get("action")}))
        return output

    def reflect(self, observation: Dict[str, Any], output: Dict[str, str], trace: List[AgentStep]) -> List[str]:
        issues = []
        if output.get("action") not in {"approve", "manual_review", "reject"}:
            issues.append("审批动作不在允许范围。")
        if not output.get("reason"):
            issues.append("审批动作缺少原因。")
        trace.append(AgentStep("reflect", "检查决策可解释性", {"issues": issues}))
        return issues


class SummaryAgent(BaseLoanAgent):
    name = "summary_agent"
    goal = "汇总所有 Agent 结果，形成面向业务人员的审批结论。"
    tool_name = "summary_tool"
    tool_catalog = {
        "summary_tool": "生成最终审批结论。",
        "knowledge_tool": "引用知识依据。",
        "loan_tool": "引用推荐方案。",
        "risk_tool": "引用风险评估。",
        "decision_tool": "引用审批动作。",
    }

    def __init__(self, llm_client: LLMClient):
        self.skill = SummarySkill(llm_client)

    def plan(self, observation: Dict[str, Any], trace: List[AgentStep]) -> List[str]:
        plan = ["collect_agent_outputs", "generate_summary", "verify_summary"]
        trace.append(AgentStep("plan", "规划总结生成链路", {"plan": plan}))
        return plan

    def act(self, observation: Dict[str, Any], plan: List[str], trace: List[AgentStep]) -> str:
        output = self.call_skill(observation, trace, plan=plan)
        trace.append(AgentStep("act", "生成审批结论", {"length": len(output)}))
        return output

    def reflect(self, observation: Dict[str, Any], output: str, trace: List[AgentStep]) -> List[str]:
        issues = []
        if not output:
            issues.append("审批结论为空。")
        if "资格判断" not in output and "审批动作" not in output and observation.get("decision"):
            issues.append("推荐结论未明确资格判断。")
        trace.append(AgentStep("reflect", "检查总结文本完整性", {"issues": issues}))
        return issues
