import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bank_loan_copilot_python.supervisor_app.models.dialogue_context import DialogueSession
from bank_loan_copilot_python.supervisor_app.orchestrator.conversation_orchestrator import ConversationGraphOrchestrator


def _graph(route):
    def classify(message, slots, has_task):
        return {"intent": route, "action": route, "slots": slots}

    def planner(intent_result, slots):
        if route == "loan_knowledge_qa":
            return "knowledge"
        if route == "loan_product_recommendation":
            return "product_recommendation"
        return "insufficient_information"

    def handler(name):
        return lambda session, intent_result: {"response": name, "status": "advising"}

    return ConversationGraphOrchestrator(
        classify_intent=classify,
        route_planner=planner,
        handlers={
            "knowledge": handler("knowledge"),
            "product_recommendation": handler("product"),
            "insufficient_information": handler("missing"),
            "general": handler("general"),
        },
        evaluate_result=lambda result: {"next_action": "finalize", "confidence": 0.9},
    )


def test_conversation_graph_routes_knowledge_path():
    session = DialogueSession(session_id="S1", user_id="U1")
    result = _graph("loan_knowledge_qa").run({"session": session, "message": "利率怎么算", "slots": {}})

    assert result["route"] == "knowledge"
    assert result["result"]["response"] == "knowledge"


def test_conversation_graph_routes_product_path():
    session = DialogueSession(session_id="S2", user_id="U1")
    result = _graph("loan_product_recommendation").run({"session": session, "message": "推荐产品", "slots": {}})

    assert result["route"] == "product_recommendation"
    assert result["result"]["response"] == "product"


def test_conversation_graph_routes_insufficient_information_path():
    session = DialogueSession(session_id="S3", user_id="U1")
    result = _graph("other").run({"session": session, "message": "能贷多少", "slots": {}})

    assert result["route"] == "insufficient_information"
    assert result["result"]["response"] == "missing"
