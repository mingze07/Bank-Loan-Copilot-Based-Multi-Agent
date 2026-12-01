from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class AgentStatus(str, Enum):
    succeeded = "succeeded"
    failed_recoverable = "failed_recoverable"
    failed_terminal = "failed_terminal"


@dataclass
class AgentStep:
    stage: str
    detail: str
    data: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def to_dict(self, agent_name: str) -> Dict[str, Any]:
        return {
            "agent": agent_name,
            "stage": self.stage,
            "detail": self.detail,
            "data": self.data,
            "timestamp": self.timestamp,
        }


class AgentTraceRecorder:
    def __init__(self, agent_name: str):
        self.agent_name = agent_name
        self.trace_id = str(uuid.uuid4())
        self.started_at = time.time()
        self.steps: List[AgentStep] = []

    def record(self, stage: str, detail: str, data: Optional[Dict[str, Any]] = None) -> None:
        payload = dict(data or {})
        payload.setdefault("trace_id", self.trace_id)
        self.steps.append(AgentStep(stage=stage, detail=detail, data=payload))

    def to_trace(self) -> List[Dict[str, Any]]:
        return [step.to_dict(self.agent_name) for step in self.steps]

    def duration_ms(self) -> float:
        return round((time.time() - self.started_at) * 1000, 2)


@dataclass
class AgentExecutionContext:
    agent_name: str
    goal: str
    input_payload: Dict[str, Any]
    trace_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    state: Dict[str, Any] = field(default_factory=dict)
    allowed_tools: List[str] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)

    def input_summary(self) -> Dict[str, Any]:
        return {
            "keys": sorted(self.input_payload.keys()),
            "state_keys": sorted(self.state.keys()),
        }


class ToolPermissionPolicy:
    def __init__(self, permissions: Dict[str, List[str]]):
        self.permissions = {agent: set(tools) for agent, tools in permissions.items()}

    def allowed_tools(self, agent_name: str) -> List[str]:
        return sorted(self.permissions.get(agent_name, set()))

    def assert_allowed(self, agent_name: str, tool_name: str) -> None:
        allowed = self.permissions.get(agent_name, set())
        if tool_name not in allowed:
            raise PermissionError(f"{agent_name} is not allowed to call {tool_name}")


DEFAULT_TOOL_POLICY = ToolPermissionPolicy({
    "planner_agent": ["planner_tool", "knowledge_tool", "loan_tool", "risk_tool", "cross_check_tool", "decision_tool", "summary_tool"],
    "knowledge_agent": ["knowledge_tool"],
    "loan_agent": ["customer_tool", "knowledge_tool", "loan_tool", "calculator_tool"],
    "risk_agent": ["credit_tool", "compliance_tool", "risk_tool", "rule_engine_tool", "reflection_tool", "knowledge_tool"],
    "cross_check_agent": ["knowledge_tool", "loan_tool", "risk_tool", "cross_check_tool"],
    "decision_agent": ["decision_tool", "cross_check_tool", "risk_tool"],
    "summary_agent": ["summary_tool", "knowledge_tool", "loan_tool", "risk_tool", "decision_tool"],
    "evaluator_agent": ["evaluator_tool"],
    "intent_agent": ["intent_classifier", "llm_intent_classifier"],
    "customer_profile_agent": ["customer_tool", "profile_validator"],
    "product_match_agent": ["loan_tool", "calculator_tool"],
    "response_agent": ["response_formatter"],
})


@dataclass
class AgentResult:
    agent_name: str
    output: Any
    trace: List[Dict[str, Any]]
    reflection: List[str]
    status: AgentStatus = AgentStatus.succeeded
    confidence: float = 0.85
    errors: List[str] = field(default_factory=list)
    missing_fields: List[str] = field(default_factory=list)
    retryable: bool = False
    fallback_used: bool = False
    allowed_tools: List[str] = field(default_factory=list)
    duration_ms: float = 0.0

    def to_observation(self) -> Dict[str, Any]:
        return {
            "status": self.status.value,
            "confidence": self.confidence,
            "errors": self.errors,
            "missing_fields": self.missing_fields,
            "retryable": self.retryable,
            "fallback_used": self.fallback_used,
            "allowed_tools": self.allowed_tools,
            "duration_ms": self.duration_ms,
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "agent_name": self.agent_name,
            "output": self.output,
            "trace": self.trace,
            "reflection": self.reflection,
            **self.to_observation(),
        }


class AgentExecution(AgentResult):
    """Backward-compatible alias for existing orchestrator code."""
