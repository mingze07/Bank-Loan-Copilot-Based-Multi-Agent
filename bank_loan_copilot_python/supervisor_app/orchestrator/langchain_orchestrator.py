from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Optional

try:
    from langchain.agents import AgentExecutor, AgentType, Tool, initialize_agent
    from langchain.llms.base import LLM

    LANGCHAIN_AVAILABLE = True
    LANGCHAIN_IMPORT_ERROR: Optional[Exception] = None
except Exception as exc:  # pragma: no cover - depends on local dependency versions
    AgentExecutor = Any
    AgentType = None
    initialize_agent = None
    LANGCHAIN_AVAILABLE = False
    LANGCHAIN_IMPORT_ERROR = exc

    class LLM:
        pass

    class Tool:
        def __init__(self, name: str, func: Callable[[str], str], description: str, **_: Any):
            self.name = name
            self.func = func
            self.description = description

        def run(self, tool_input: str) -> str:
            return self.func(tool_input)

from bank_loan_copilot_python.common.llm_client import LLMClient
from bank_loan_copilot_python.common.pydantic_compat import model_to_dict
from bank_loan_copilot_python.common.skills import (
    CrossCheckSkill,
    DecisionSkill,
    EvaluatorSkill,
    KnowledgeSkill,
    LoanSkill,
    PlannerSkill,
    RiskSkill,
    Skill,
    SkillRegistry,
    SummarySkill,
    coerce_application,
)
from bank_loan_copilot_python.knowledge_app.services.knowledge_service import KnowledgeService
from bank_loan_copilot_python.loan_app.services.loan_service import LoanService
from bank_loan_copilot_python.risk_app.services.risk_service import RiskService
from bank_loan_copilot_python.supervisor_app.models.task_context import TaskContext, TaskStatus
from bank_loan_copilot_python.supervisor_app.services.persistence import save_context, push_manual_review


class LangChainLLM(LLM):
    """LangChain LLM wrapper for the project统一LLM客户端。"""

    llm_client: Any

    def __init__(self, llm_client: LLMClient):
        if LANGCHAIN_AVAILABLE:
            super().__init__(llm_client=llm_client)
        else:
            self.llm_client = llm_client

    class Config:
        arbitrary_types_allowed = True

    @property
    def _llm_type(self) -> str:
        return "bank_loan_copilot_llm"

    def _call(self, prompt: str, stop: Optional[List[str]] = None) -> str:
        messages = [
            {"role": "system", "content": "你是银行信贷审批助理，负责调用工具执行知识检索、贷款推荐、风险评估和审批结论生成。"},
            {"role": "user", "content": prompt},
        ]
        return self.llm_client.chat_completion(messages, temperature=0.0, max_tokens=350)

    @property
    def _identifying_params(self) -> Dict[str, Any]:
        return {"provider": self.llm_client.provider, "model": self.llm_client.model}


class LangChainAgentOrchestrator:
    """LangChain-backed workflow orchestrator.

    生产审批流程不应依赖 LLM 自由选择下一步，因此这里使用 LangChain Tool
    作为统一工具封装，但由确定性代码控制执行顺序。
    """

    def __init__(self, llm_client: LLMClient = None):
        self.llm_client = llm_client or LLMClient()
        self.knowledge_service = KnowledgeService()
        self.loan_service = LoanService()
        self.risk_service = RiskService()
        self.llm = LangChainLLM(self.llm_client)
        self.state: Dict[str, Any] = {}
        self.skill_registry = SkillRegistry([
            PlannerSkill(),
            KnowledgeSkill(self.knowledge_service),
            LoanSkill(self.loan_service),
            RiskSkill(self.risk_service),
            CrossCheckSkill(),
            DecisionSkill(),
            EvaluatorSkill(),
            SummarySkill(self.llm_client),
        ])
        self.tools = self._build_tools()
        self.tool_map = {tool.name: tool for tool in self.tools}
        self.agent = self._build_agent() if self.llm_client.can_chat() else None

    def _build_tools(self) -> List[Tool]:
        return [self._build_tool_from_skill(skill) for skill in self.skill_registry.all()]

    def _build_tool_from_skill(self, skill: Skill) -> Tool:
        return Tool(
            name=skill.name,
            func=lambda tool_input, skill_name=skill.name: self._execute_skill_tool(skill_name, tool_input),
            description=skill.description + " 输入必须是 JSON 字符串。",
        )

    def _build_agent(self) -> AgentExecutor:
        if not LANGCHAIN_AVAILABLE:
            return None

        prefix = (
            "你是一名银行信贷审批协调员。你有一组工具用于完成信贷审批流程：\n"
            "planner_tool: 规划下一步执行 Agent；\n"
            "knowledge_tool: 生成知识摘要；\n"
            "loan_tool: 生成最佳贷款推荐方案；\n"
            "risk_tool: 进行风险评估；\n"
            "cross_check_tool: 交叉校验知识、贷款推荐和风险结论；\n"
            "decision_tool: 生成审批决策；\n"
            "evaluator_tool: 评估当前 Agent 输出质量；\n"
            "summary_tool: 生成最终审批结论文本。\n"
            "请严格按照『planner -> knowledge -> loan -> risk -> cross_check -> decision -> summary -> evaluator』顺序使用工具，并且每次工具调用都使用 JSON 格式输入。\n"
            "最终输出应为 summary_tool 的结果。"
        )

        suffix = (
            "输入数据为：{input}。\n"
            "请先调用 planner_tool，然后依次调用 knowledge_tool、loan_tool、risk_tool、cross_check_tool、decision_tool、summary_tool、evaluator_tool。\n"
            "请不要跳过任何步骤。"
        )

        return initialize_agent(
            tools=self.tools,
            llm=self.llm,
            agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
            verbose=False,
            max_iterations=10,
            early_stopping_method="generate",
            agent_kwargs={
                "prefix": prefix,
                "suffix": suffix,
                "input_variables": ["input"],
            },
        )

    def _parse_tool_input(self, text: str) -> Dict[str, Any]:
        if isinstance(text, dict):
            return text
        try:
            payload = json.loads(text)
            if isinstance(payload, dict):
                return payload
        except Exception:
            pass
        return {"question": text}

    def _tool_payload(self, payload: Dict[str, Any]) -> str:
        return json.dumps(payload, ensure_ascii=False, default=str)

    def _run_json_tool(self, name: str, payload: Dict[str, Any]) -> Any:
        raw = self.tool_map[name].run(self._tool_payload(payload))
        if name == "summary_tool":
            return raw
        return json.loads(raw)

    def _execute_skill_tool(self, skill_name: str, tool_input: str) -> str:
        payload = self._parse_tool_input(tool_input)
        payload = self._enrich_payload(skill_name, payload)
        result = self.skill_registry.get(skill_name).execute(payload)
        self._remember_skill_result(skill_name, result)
        if skill_name == "summary_tool":
            return str(result)
        return json.dumps(result, ensure_ascii=False, default=str)

    def _enrich_payload(self, skill_name: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        enriched = dict(payload)
        if skill_name == "risk_tool":
            enriched.setdefault("loan", self.state.get("loan"))
        elif skill_name == "cross_check_tool":
            enriched.setdefault("knowledge", self.state.get("knowledge"))
            enriched.setdefault("loan", self.state.get("loan"))
            enriched.setdefault("risk", self.state.get("risk"))
        elif skill_name == "decision_tool":
            enriched.setdefault("loan", self.state.get("loan"))
            enriched.setdefault("risk", self.state.get("risk"))
            enriched.setdefault("cross_check", self.state.get("cross_check"))
        elif skill_name == "summary_tool":
            enriched.setdefault("knowledge", self.state.get("knowledge"))
            enriched.setdefault("loan", self.state.get("loan"))
            enriched.setdefault("risk", self.state.get("risk"))
            enriched.setdefault("cross_check", self.state.get("cross_check"))
            enriched.setdefault("decision", self.state.get("decision"))
        elif skill_name == "planner_tool":
            enriched.setdefault("agent_results", self.state)
            enriched.setdefault("completed_agents", [key for key in ["knowledge", "loan", "risk", "cross_check", "decision", "summary"] if key in self.state])
            enriched.setdefault("evaluation", self.state.get("evaluation"))
        elif skill_name == "evaluator_tool":
            enriched.setdefault("current_agent", self.state.get("current_agent", "summary"))
            enriched.setdefault("latest_output", self.state.get("summary"))
            enriched.setdefault("agent_results", self.state)
        return enriched

    def _remember_skill_result(self, skill_name: str, result: Any) -> None:
        state_key = {
            "knowledge_tool": "knowledge",
            "loan_tool": "loan",
            "risk_tool": "risk",
            "cross_check_tool": "cross_check",
            "decision_tool": "decision",
            "planner_tool": "planner",
            "evaluator_tool": "evaluator",
            "summary_tool": "summary",
        }.get(skill_name)
        if state_key:
            self.state[state_key] = result

    def _run_deterministic_workflow(self, input_payload: Dict[str, Any]) -> str:
        self.state["planner"] = self._run_json_tool("planner_tool", {**input_payload, "agent_results": self.state})
        self.state["knowledge"] = self._run_json_tool("knowledge_tool", input_payload)
        self.state["current_agent"] = "knowledge"
        loan_payload = {**input_payload, "knowledge": self.state["knowledge"]}
        self.state["loan"] = self._run_json_tool("loan_tool", loan_payload)
        self.state["current_agent"] = "loan"
        risk_payload = {**input_payload, "loan": self.state["loan"]}
        self.state["risk"] = self._run_json_tool("risk_tool", risk_payload)
        self.state["current_agent"] = "risk"
        cross_check_payload = {
            **input_payload,
            "knowledge": self.state["knowledge"],
            "loan": self.state["loan"],
            "risk": self.state["risk"],
        }
        self.state["cross_check"] = self._run_json_tool("cross_check_tool", cross_check_payload)
        self.state["current_agent"] = "cross_check"
        decision_payload = {"loan": self.state["loan"], "risk": self.state["risk"], "cross_check": self.state["cross_check"]}
        self.state["decision"] = self._run_json_tool("decision_tool", decision_payload)
        self.state["current_agent"] = "decision"
        summary_payload = {
            **input_payload,
            "knowledge": self.state["knowledge"],
            "loan": self.state["loan"],
            "risk": self.state["risk"],
            "cross_check": self.state["cross_check"],
            "decision": self.state["decision"],
        }
        self.state["summary"] = self._run_json_tool("summary_tool", summary_payload)
        self.state["current_agent"] = "summary"
        self.state["evaluator"] = self._run_json_tool("evaluator_tool", {
            "current_agent": "summary",
            "latest_output": self.state["summary"],
            "agent_results": self.state,
        })
        return self.state["summary"]

    def _run_agent_executor_workflow(self, input_payload: Dict[str, Any]) -> str:
        if not self.agent:
            return self._run_deterministic_workflow(input_payload)

        agent_input = (
            "请完成银行信贷审批工作流。必须按顺序调用 knowledge_tool、loan_tool、risk_tool、"
            "cross_check_tool、decision_tool、summary_tool。每次工具输入都使用 JSON。初始 JSON："
            f"{self._tool_payload(input_payload)}"
        )
        try:
            summary = self.agent.run(agent_input)
        except Exception:
            self.state = {}
            return self._run_deterministic_workflow(input_payload)

        if all(key in self.state for key in ["knowledge", "loan", "risk", "cross_check", "decision", "summary"]):
            self.state.setdefault("evaluator", self._run_json_tool("evaluator_tool", {
                "current_agent": "summary",
                "latest_output": self.state.get("summary"),
                "agent_results": self.state,
            }))
            return self.state.get("summary") or summary

        # LLM 没有完整执行指定步骤时，回退到确定性工作流，保证信贷流程不缺步骤。
        self.state = {}
        return self._run_deterministic_workflow(input_payload)

    def run(self, context: TaskContext) -> None:
        self.state = {}
        application = coerce_application(context.request_data)
        input_payload = {
            "instruction": application.loan_purpose,
            "application": model_to_dict(application),
        }

        context.current_step = "agent_executor" if self.agent else "workflow"
        save_context(context)
        summary = self._run_agent_executor_workflow(input_payload)

        context.agent_results["knowledge"] = self.state.get("knowledge")
        context.agent_results["loan"] = self.state.get("loan")
        context.agent_results["risk"] = self.state.get("risk")
        context.agent_results["cross_check"] = self.state.get("cross_check")
        context.agent_results["decision"] = self.state.get("decision")
        context.agent_results["summary"] = summary
        context.agent_results["planner"] = self.state.get("planner")
        context.agent_results["evaluator"] = self.state.get("evaluator")

        action = self.state.get("decision", {}).get("action", "reject")
        if action == "reject":
            context.current_step = "rejected"
            context.status = TaskStatus.failed
        elif action == "manual_review":
            context.current_step = "manual_review"
            context.status = TaskStatus.manual_review
            push_manual_review(
                context.task_id,
                self.state.get("decision", {}).get("reason", "中风险或反思检查需人工复核"),
                {"risk_result": self.state.get("risk"), "loan_result": self.state.get("loan")},
            )
        else:
            context.current_step = "completed"
            context.status = TaskStatus.completed

        save_context(context)
