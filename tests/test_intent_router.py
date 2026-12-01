import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bank_loan_copilot_python.supervisor_app.agents.agent_context import IntentResult
from bank_loan_copilot_python.supervisor_app.agents.agent_registry import AgentRegistry
from bank_loan_copilot_python.supervisor_app.orchestrator.intent_router import IntentRouter


def test_agent_registry_describes_five_business_agents():
    registry = AgentRegistry()

    capabilities = registry.describe_capabilities()
    names = {item["name"] for item in capabilities}

    assert names == {
        "IntentRecognitionAgent",
        "CustomerProfileAgent",
        "LoanKnowledgeAgent",
        "RiskAssessmentAgent",
        "ProductRecommendationAgent",
    }


def test_intent_router_maps_product_recommend_to_workflow():
    router = IntentRouter(min_confidence=0.7)
    result = IntentResult(intent="PRODUCT_RECOMMEND", confidence=0.95)

    route = router.route(result)

    assert route["workflow"] == "product_recommend_workflow"
    assert route["agents"] == ["CustomerProfileAgent", "RiskAssessmentAgent", "ProductRecommendationAgent"]
    assert route["fallback_reason"] is None


def test_intent_router_uses_general_llm_for_unknown_supported_confident_intent():
    router = IntentRouter(min_confidence=0.7)
    result = IntentResult(intent="UNKNOWN", confidence=0.91)

    route = router.route(result)

    assert route["workflow"] == "general_llm_fallback"
    assert route["agents"] == []
    assert route["fallback_reason"] == "no_matching_agent"


def test_intent_router_uses_general_llm_for_low_confidence():
    router = IntentRouter(min_confidence=0.7)
    result = IntentResult(intent="LOAN_KNOWLEDGE", confidence=0.4)

    route = router.route(result)

    assert route["workflow"] == "general_llm_fallback"
    assert route["agents"] == []
    assert route["fallback_reason"] == "low_confidence"
