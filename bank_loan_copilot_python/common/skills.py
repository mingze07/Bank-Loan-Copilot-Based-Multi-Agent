from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any, Dict, List

from bank_loan_copilot_python.common.llm_client import LLMClient
from bank_loan_copilot_python.knowledge_app.services.knowledge_service import KnowledgeService
from bank_loan_copilot_python.loan_app.services.loan_service import LoanService
from bank_loan_copilot_python.risk_app.services.risk_service import RiskService
from bank_loan_copilot_python.supervisor_app.models.task_context import LoanApplicationRequest


class Skill(ABC):
    name: str
    description: str

    @abstractmethod
    def execute(self, payload: Dict[str, Any]) -> Any:
        raise NotImplementedError


AGENT_SEQUENCE = ["knowledge", "loan", "risk", "cross_check", "decision", "summary"]
AGENT_PREREQUISITES = {
    "knowledge": [],
    "loan": [],
    "risk": ["loan"],
    "cross_check": ["knowledge", "loan", "risk"],
    "decision": ["loan", "risk"],
    "summary": [],
}

ACTION_LABELS = {
    "approve": "建议通过",
    "reject": "建议拒绝",
    "manual_review": "转人工复核",
}


def format_action_label(action: Any) -> str:
    return ACTION_LABELS.get(str(action or ""), str(action or "未知"))


def coerce_application(application: Any) -> LoanApplicationRequest:
    if isinstance(application, LoanApplicationRequest):
        return application
    if isinstance(application, dict):
        return LoanApplicationRequest(**application)
    if all(hasattr(application, field) for field in ["customer_id", "loan_amount", "loan_purpose", "product_type", "credit_info"]):
        from bank_loan_copilot_python.common.pydantic_compat import model_to_dict

        data = model_to_dict(application)
        data.setdefault("customer_name", getattr(application, "customer_name", ""))
        data.setdefault("application_channel", getattr(application, "application_channel", "unknown"))
        return LoanApplicationRequest(**data)
    raise ValueError("application must be a LoanApplicationRequest-compatible object or dict.")


class PlannerSkill(Skill):
    name = "planner_tool"
    description = "根据任务上下文和已完成结果生成下一步执行计划。"

    REQUIRED_FIELDS = ["customer_id", "customer_name", "loan_amount", "loan_purpose", "product_type"]
    APPROVAL_GOALS = {"approval", "loan_approval", "submit_application", "full_approval"}
    KNOWLEDGE_GOALS = {"knowledge", "knowledge_qa", "policy_qa"}
    PRODUCT_GOALS = {"product_recommendation", "loan_recommendation", "quote"}
    RISK_GOALS = {"risk", "risk_assessment"}

    def execute(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        application = coerce_application(payload.get("application"))
        agent_results = payload.get("agent_results") or {}
        evaluation = payload.get("evaluation") or {}
        goal = self._normalize_goal(payload)
        required_agents = self._required_agents(goal, payload, agent_results, evaluation)
        completed_agents = payload.get("completed_agents") or [
            agent for agent in required_agents if agent in agent_results
        ]
        missing_fields = self._missing_fields(application)

        if missing_fields:
            return {
                "goal": "补齐贷款申请信息后再执行审批流程。",
                "next_action": "ask_user",
                "next_agent": None,
                "missing_fields": missing_fields,
                "steps": [],
                "stop_condition": "用户补充必要字段",
                "reason": "贷款申请信息不完整。",
                "workflow_goal": goal,
                "required_agents": required_agents,
                "skipped_agents": self._skipped_agents(required_agents),
            }

        if evaluation.get("next_action") == "replan" and evaluation.get("required_agent"):
            required_agent = evaluation["required_agent"]
            if required_agent in AGENT_SEQUENCE:
                required_agents = self._with_prerequisites(required_agents + [required_agent])
                return self._plan_for(
                    required_agent,
                    completed_agents,
                    required_agents,
                    goal,
                    reason=evaluation.get("reason", "评估器要求重新规划。"),
                )

        next_agent = self._select_next_agent(required_agents, completed_agents, agent_results, evaluation)
        if next_agent:
            return self._plan_for(next_agent, completed_agents, required_agents, goal, reason=self._reason_for_next_agent(next_agent, goal, evaluation))

        for agent_name in required_agents:
            if agent_name not in completed_agents:
                return self._plan_for(agent_name, completed_agents, required_agents, goal, reason="按当前目标选择下一步 Agent。")

        return {
            "goal": self._goal_text(goal),
            "next_action": "finalize",
            "next_agent": None,
            "missing_fields": [],
            "steps": [],
            "stop_condition": "当前目标的必要 Agent 已完成。",
            "reason": "所有必要 Agent 已完成。",
            "workflow_goal": goal,
            "required_agents": required_agents,
            "skipped_agents": self._skipped_agents(required_agents),
        }

    def _missing_fields(self, application: LoanApplicationRequest) -> List[str]:
        missing = []
        data = application.model_dump() if hasattr(application, "model_dump") else application.dict()
        for field in self.REQUIRED_FIELDS:
            value = data.get(field)
            if value is None or value == "" or value == 0:
                missing.append(field)
        credit_info = data.get("credit_info") or {}
        if not isinstance(credit_info, dict) or credit_info.get("score", credit_info.get("credit_score", 0)) in {"", None}:
            missing.append("credit_info.score")
        return missing

    def _normalize_goal(self, payload: Dict[str, Any]) -> str:
        raw_goal = payload.get("workflow_goal") or payload.get("intent") or payload.get("goal")
        if raw_goal:
            return str(raw_goal).strip().lower()
        instruction = str(payload.get("instruction") or "").lower()
        if any(keyword in instruction for keyword in ["政策", "利率", "条件", "材料", "要求", "怎么", "如何"]):
            return "knowledge_qa"
        if any(keyword in instruction for keyword in ["风险", "征信", "合规"]):
            return "risk_assessment"
        if any(keyword in instruction for keyword in ["推荐", "产品", "额度", "月供", "测算"]):
            return "loan_recommendation"
        return "loan_approval"

    def _required_agents(
        self,
        goal: str,
        payload: Dict[str, Any],
        agent_results: Dict[str, Any],
        evaluation: Dict[str, Any],
    ) -> List[str]:
        if goal in self.KNOWLEDGE_GOALS:
            required = ["knowledge", "summary"]
        elif goal in self.PRODUCT_GOALS:
            required = ["knowledge", "loan", "summary"]
        elif goal in self.RISK_GOALS:
            required = ["knowledge", "loan", "risk", "summary"]
        elif goal in self.APPROVAL_GOALS:
            required = ["knowledge", "loan", "risk", "cross_check", "decision", "summary"]
        else:
            required = ["knowledge", "loan", "risk", "cross_check", "decision", "summary"]

        latest_cross_check = agent_results.get("cross_check") or {}
        latest_risk = agent_results.get("risk") or {}
        if latest_cross_check.get("issues") or latest_risk.get("reflection_issues"):
            required = self._include(required, "cross_check")
        if latest_risk or agent_results.get("loan"):
            required = self._include(required, "decision") if goal in self.APPROVAL_GOALS else required
        required_agent = evaluation.get("required_agent")
        if required_agent in AGENT_SEQUENCE:
            required = self._include(required, required_agent)
        return self._with_prerequisites(required)

    def _include(self, agents: List[str], agent_name: str) -> List[str]:
        if agent_name in agents:
            return agents
        return [agent for agent in AGENT_SEQUENCE if agent in {*agents, agent_name}]

    def _with_prerequisites(self, agents: List[str]) -> List[str]:
        required = set(agents)
        changed = True
        while changed:
            changed = False
            for agent in list(required):
                for prerequisite in AGENT_PREREQUISITES.get(agent, []):
                    if prerequisite not in required:
                        required.add(prerequisite)
                        changed = True
        return [agent for agent in AGENT_SEQUENCE if agent in required]

    def _select_next_agent(
        self,
        required_agents: List[str],
        completed_agents: List[str],
        agent_results: Dict[str, Any],
        evaluation: Dict[str, Any],
    ) -> str | None:
        required_set = set(required_agents)
        if evaluation.get("next_action") == "ask_user":
            return None
        if evaluation.get("required_agent") in required_set:
            return evaluation["required_agent"]
        if "cross_check" in required_set and self._needs_cross_check(agent_results) and "cross_check" not in completed_agents:
            prerequisites = AGENT_PREREQUISITES["cross_check"]
            if all(agent in completed_agents for agent in prerequisites):
                return "cross_check"
        for agent_name in required_agents:
            if agent_name not in completed_agents:
                prerequisites = AGENT_PREREQUISITES.get(agent_name, [])
                if all(agent in completed_agents for agent in prerequisites):
                    return agent_name
        return None

    def _needs_cross_check(self, agent_results: Dict[str, Any]) -> bool:
        risk = agent_results.get("risk") or {}
        loan = agent_results.get("loan") or {}
        plan = loan.get("recommended_plan", {}) if isinstance(loan, dict) else {}
        return bool(risk.get("high_risk_items") or risk.get("reflection_issues") or plan)

    def _reason_for_next_agent(self, next_agent: str, goal: str, evaluation: Dict[str, Any]) -> str:
        if evaluation.get("required_agent") == next_agent:
            return evaluation.get("reason", "评估器要求重新执行该 Agent。")
        reasons = {
            "knowledge": "当前目标需要先补充可追溯知识依据。",
            "loan": "当前目标需要生成产品、额度和还款方案。",
            "risk": "当前目标需要完成征信、合规和规则风险评估。",
            "cross_check": "当前上下文需要校验知识、推荐和风险结论是否冲突。",
            "decision": "推荐和风险结果已具备，可以生成审批动作。",
            "summary": "必要 Agent 已完成，可以生成业务结论。",
        }
        return reasons.get(next_agent, f"按 {goal} 目标选择下一步 Agent。")

    def _plan_for(self, next_agent: str, completed_agents: List[str], required_agents: List[str], goal: str, reason: str) -> Dict[str, Any]:
        remaining = [agent for agent in required_agents if agent not in completed_agents]
        if next_agent not in remaining:
            remaining = [next_agent] + [agent for agent in remaining if agent != next_agent]
        return {
            "goal": self._goal_text(goal),
            "next_action": "run_agent",
            "next_agent": next_agent,
            "missing_fields": [],
            "steps": [{"agent": agent, "reason": self._reason_for_next_agent(agent, goal, {})} for agent in remaining],
            "stop_condition": "目标完成、需要补件、进入人工复核或达到终止状态。",
            "reason": reason,
            "workflow_goal": goal,
            "required_agents": required_agents,
            "skipped_agents": self._skipped_agents(required_agents),
            "decision_basis": {
                "completed_agents": completed_agents,
                "evaluation_next_action": None,
            },
        }

    def _goal_text(self, goal: str) -> str:
        if goal in self.KNOWLEDGE_GOALS:
            return "回答贷款相关问题并保持知识依据可追溯。"
        if goal in self.PRODUCT_GOALS:
            return "完成产品推荐、额度测算和结论解释。"
        if goal in self.RISK_GOALS:
            return "完成贷款风险评估并输出可解释结论。"
        return "完成贷款审批并保持全链路可审计。"

    def _skipped_agents(self, required_agents: List[str]) -> List[str]:
        required = set(required_agents)
        return [agent for agent in AGENT_SEQUENCE if agent not in required]


class KnowledgeSkill(Skill):
    name = "knowledge_tool"
    description = "根据贷款用途或客户问题检索政策、产品和审批知识，返回结构化知识摘要 JSON。"

    def __init__(self, service: KnowledgeService):
        self.service = service

    def execute(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        application = payload.get("application")
        question = payload.get("question")
        if application is not None:
            request = coerce_application(application)
            return self.service.answer_question(question or request.loan_purpose)
        return self.service.answer_question(question or "")


class LoanSkill(Skill):
    name = "loan_tool"
    description = "根据客户与贷款申请生成产品推荐、额度、利率、期限和月供方案 JSON。"

    def __init__(self, service: LoanService):
        self.service = service

    def execute(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        application = payload.get("application")
        if not application:
            raise ValueError("loan skill requires application payload.")
        return self.service.recommend(coerce_application(application))


class RiskSkill(Skill):
    name = "risk_tool"
    description = "根据贷款申请和推荐方案进行征信、合规、规则评分和反思检查，返回风险评估 JSON。"

    def __init__(self, service: RiskService):
        self.service = service

    def execute(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        application = payload.get("application")
        loan = payload.get("loan")
        if not application or not loan:
            raise ValueError("risk skill requires application and loan payloads.")
        return self.service.evaluate(coerce_application(application), loan_result=loan)


class CrossCheckSkill(Skill):
    name = "cross_check_tool"
    description = "交叉校验政策知识、贷款推荐和风险结论，返回二次校验问题列表 JSON。"

    def execute(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        application = payload.get("application")
        knowledge = payload.get("knowledge") or {}
        loan = payload.get("loan") or {}
        risk = payload.get("risk") or {}
        issues: List[Dict[str, str]] = []

        request = coerce_application(application) if application else None
        plan = loan.get("recommended_plan", {}) if isinstance(loan, dict) else {}
        customer = loan.get("customer_info", {}) if isinstance(loan, dict) else {}
        credit = risk.get("credit", {}) if isinstance(risk, dict) else {}
        recommended_amount = float(plan.get("recommended_amount", 0) or 0)

        if not knowledge.get("hits"):
            issues.append({
                "severity": "warning",
                "code": "KNOWLEDGE_NOT_GROUNDED",
                "message": "政策知识未命中，审批结论缺少知识依据。",
            })

        if request and recommended_amount > request.loan_amount:
            issues.append({
                "severity": "blocker",
                "code": "AMOUNT_EXCEEDS_REQUEST",
                "message": "推荐额度高于申请额度。",
            })

        max_loan = float(credit.get("max_loan") or customer.get("max_loan") or 0)
        if max_loan > 0 and recommended_amount > max_loan:
            issues.append({
                "severity": "blocker",
                "code": "AMOUNT_EXCEEDS_CREDIT_LIMIT",
                "message": "推荐额度超过客户授信上限。",
            })

        high_risk_items = risk.get("high_risk_items", []) if isinstance(risk, dict) else []
        if recommended_amount > 0 and high_risk_items:
            issues.append({
                "severity": "warning",
                "code": "LOAN_WITH_HIGH_RISK_ITEMS",
                "message": "存在高风险项时仍给出正向推荐额度，需人工复核。",
            })

        if risk.get("approval_suggestion") == "建议拒绝" and recommended_amount > 0:
            issues.append({
                "severity": "warning",
                "code": "RECOMMENDATION_CONFLICTS_WITH_RISK",
                "message": "风险建议拒绝，但贷款推荐仍有可放款方案。",
            })

        severity = "none"
        if any(issue["severity"] == "blocker" for issue in issues):
            severity = "blocker"
        elif issues:
            severity = "warning"

        return {
            "severity": severity,
            "issues": issues,
            "passed": not issues,
        }


class EvaluatorSkill(Skill):
    name = "evaluator_tool"
    description = "评估 Agent 输出质量，决定继续、重规划、追问、人工复核或结束。"

    def execute(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        current_agent = payload.get("current_agent")
        agent_results = payload.get("agent_results") or {}
        latest_output = payload.get("latest_output")
        issues: List[Dict[str, str]] = []
        next_action = "continue"
        required_agent = None
        confidence = 0.85

        if latest_output in (None, {}, []):
            issues.append({"severity": "blocker", "message": f"{current_agent} 输出为空。"})
            next_action = "replan"
            required_agent = current_agent
            confidence = 0.3

        if current_agent == "knowledge":
            knowledge = agent_results.get("knowledge", {})
            if not knowledge.get("hits"):
                issues.append({"severity": "warning", "message": "知识检索未命中，后续决策可信度下降。"})
                confidence = min(confidence, 0.65)

        if current_agent == "loan":
            plan = (agent_results.get("loan") or {}).get("recommended_plan", {})
            if not plan or plan.get("recommended_amount", 0) <= 0:
                issues.append({"severity": "blocker", "message": "贷款推荐无有效额度。"})
                confidence = min(confidence, 0.45)

        if current_agent == "cross_check":
            cross_check = agent_results.get("cross_check", {})
            if cross_check.get("severity") == "blocker":
                issues.extend(cross_check.get("issues", []))
                next_action = "continue"
                confidence = min(confidence, 0.4)
            elif cross_check.get("issues"):
                issues.extend(cross_check.get("issues", []))
                confidence = min(confidence, 0.7)

        if current_agent == "summary":
            summary = agent_results.get("summary", "")
            if summary:
                next_action = "finalize"
                confidence = max(confidence, 0.9)

        return {
            "confidence": confidence,
            "issues": issues,
            "next_action": next_action,
            "required_agent": required_agent,
            "reason": self._reason(current_agent, issues, next_action),
        }

    def _reason(self, current_agent: str, issues: List[Dict[str, str]], next_action: str) -> str:
        if issues:
            return f"{current_agent} 完成，但发现 {len(issues)} 个评估问题。"
        if next_action == "finalize":
            return "最终总结已生成，可以结束。"
        return f"{current_agent} 输出满足继续执行条件。"


class DecisionSkill(Skill):
    name = "decision_tool"
    description = "根据贷款推荐和风险评估生成 approve/manual_review/reject 决策 JSON。"

    def execute(self, payload: Dict[str, Any]) -> Dict[str, str]:
        loan = payload.get("loan")
        risk = payload.get("risk")
        cross_check = payload.get("cross_check") or {}
        cross_check_issues = cross_check.get("issues", []) if isinstance(cross_check, dict) else []
        if not loan or not isinstance(loan, dict):
            return {"action": "reject", "reason": "贷款推荐无效，直接拒绝。"}
        recommended_plan = loan.get("recommended_plan", {})
        if not recommended_plan or recommended_plan.get("recommended_amount", 0) <= 0:
            return {"action": "reject", "reason": "推荐额度不足，直接拒绝。"}
        if cross_check.get("severity") == "blocker":
            return {"action": "reject", "reason": "二次校验存在阻断问题，直接拒绝。"}
        if risk.get("risk_level") == "高风险" or "拒绝" in risk.get("approval_suggestion", ""):
            return {"action": "reject", "reason": "风险等级高或审批建议拒绝。"}
        if risk.get("risk_level") == "中风险" or risk.get("high_risk_items") or cross_check_issues:
            return {"action": "manual_review", "reason": "中风险、反思问题或二次校验问题，需人工复核。"}
        if risk.get("reflection_issues") and cross_check.get("severity") != "none":
            return {"action": "manual_review", "reason": "反思问题未通过二次校验消解，需人工复核。"}
        return {"action": "approve", "reason": "审批结果正常，建议通过。"}


class SummarySkill(Skill):
    name = "summary_tool"
    description = "基于知识、贷款、风险和决策结果生成最终审批结论文本。"

    def __init__(self, llm_client: LLMClient):
        self.llm_client = llm_client

    def execute(self, payload: Dict[str, Any]) -> str:
        knowledge = payload.get("knowledge", {})
        loan = payload.get("loan", {})
        risk = payload.get("risk", {})
        cross_check = payload.get("cross_check", {})
        decision = payload.get("decision", {})
        instruction = payload.get("instruction", "")

        if self.llm_client.can_chat():
            prompt = (
                "请基于以下结构化内容生成简洁审批结论：\n"
                f"用户指令：{instruction}\n"
                f"知识结果：{json.dumps(knowledge, ensure_ascii=False, default=str)}\n"
                f"贷款推荐：{json.dumps(loan, ensure_ascii=False, default=str)}\n"
                f"风险评估：{json.dumps(risk, ensure_ascii=False, default=str)}\n"
                f"二次校验：{json.dumps(cross_check, ensure_ascii=False, default=str)}\n"
                f"决策：{json.dumps(decision, ensure_ascii=False, default=str)}\n"
                "请只返回最终审批结论文本，不要输出额外说明。"
            )
            return self.llm_client.chat_completion(
                [{"role": "system", "content": "你是银行信贷审批助理。"}, {"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=250,
            ).strip()

        plan = loan.get("recommended_plan", {}) if isinstance(loan, dict) else {}
        product_name = plan.get("product_name") or plan.get("name") or "未匹配产品"
        amount = plan.get("recommended_amount", 0)
        risk_level = risk.get("risk_level", "未知风险") if isinstance(risk, dict) else "未知风险"
        reason = decision.get("reason", "")
        cross_check_text = ""
        if isinstance(cross_check, dict) and cross_check.get("issues"):
            cross_check_text = f" 二次校验问题：{len(cross_check.get('issues', []))} 项。"
        action_label = format_action_label(decision.get("action", "reject"))
        return f"资格判断：{action_label}。推荐产品：{product_name}，推荐额度：{amount} 元。风险等级：{risk_level}。原因：{reason}。{cross_check_text}"


class SkillRegistry:
    def __init__(self, skills: List[Skill]):
        self._skills = {skill.name: skill for skill in skills}

    def get(self, name: str) -> Skill:
        skill = self._skills.get(name)
        if not skill:
            raise KeyError(f"Unknown skill: {name}")
        return skill

    def all(self) -> List[Skill]:
        return list(self._skills.values())
