from __future__ import annotations

from typing import Dict

from bank_loan_copilot_python.supervisor_app.agents.agent_context import IntentResult
from bank_loan_copilot_python.supervisor_app.agents.agent_registry import AgentRegistry


class IntentRouter:
    def __init__(self, registry: AgentRegistry = None, min_confidence: float = 0.7):
        self.registry = registry or AgentRegistry()
        self.min_confidence = min_confidence

    def route(self, intent_result: IntentResult) -> Dict[str, object]:
        if intent_result.confidence < self.min_confidence:
            return {"workflow": "general_llm_fallback", "agents": [], "fallback_reason": "low_confidence"}

        workflow = self.registry.workflow_for_intent(intent_result.intent)
        if not workflow:
            return {"workflow": "general_llm_fallback", "agents": [], "fallback_reason": "no_matching_agent"}

        return {"workflow": workflow.name, "agents": workflow.agents, "fallback_reason": None}
