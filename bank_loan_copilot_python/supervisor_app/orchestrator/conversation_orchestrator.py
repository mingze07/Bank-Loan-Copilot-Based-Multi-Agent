from __future__ import annotations

from typing import Any, Callable, Dict, TypedDict

from langgraph.graph import END, StateGraph

from bank_loan_copilot_python.supervisor_app.models.dialogue_context import DialogueSession


class ConversationGraphState(TypedDict, total=False):
    session: DialogueSession
    message: str
    slots: Dict[str, Any]
    has_task: bool
    intent_result: Dict[str, Any]
    route: str
    result: Dict[str, Any]
    evaluation: Dict[str, Any]


class ConversationGraphOrchestrator:
    """LangGraph state machine for chat scenarios.

    The graph owns routing for knowledge QA, product recommendation and
    insufficient-information paths. Business handlers remain injected so this
    layer does not duplicate domain logic.
    """

    def __init__(
        self,
        classify_intent: Callable[[str, Dict[str, Any], bool], Dict[str, Any]],
        route_planner: Callable[[Dict[str, Any], Dict[str, Any]], str],
        handlers: Dict[str, Callable[[DialogueSession, Dict[str, Any]], Dict[str, Any]]],
        evaluate_result: Callable[[Dict[str, Any]], Dict[str, Any]],
    ):
        self.classify_intent = classify_intent
        self.route_planner = route_planner
        self.handlers = handlers
        self.evaluate_result = evaluate_result
        self.graph = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(ConversationGraphState)
        graph.add_node("intent", self._intent_node)
        graph.add_node("planner", self._planner_node)
        graph.add_node("knowledge", self._handler_node("knowledge"))
        graph.add_node("interest_calculation", self._handler_node("interest_calculation"))
        graph.add_node("product_recommendation", self._handler_node("product_recommendation"))
        graph.add_node("insufficient_information", self._handler_node("insufficient_information"))
        graph.add_node("general", self._handler_node("general"))
        graph.add_node("status", self._handler_node("status"))
        graph.add_node("query_result", self._handler_node("result"))
        graph.add_node("legacy", self._handler_node("legacy"))
        graph.add_node("evaluator", self._evaluator_node)

        graph.set_entry_point("intent")
        graph.add_edge("intent", "planner")
        graph.add_conditional_edges(
            "planner",
            lambda state: state.get("route", "general"),
            {
                "knowledge": "knowledge",
                "interest_calculation": "interest_calculation",
                "product_recommendation": "product_recommendation",
                "insufficient_information": "insufficient_information",
                "general": "general",
                "status": "status",
                "result": "query_result",
                "legacy": "legacy",
            },
        )
        for node in [
            "knowledge",
            "interest_calculation",
            "product_recommendation",
            "insufficient_information",
            "general",
            "status",
            "query_result",
            "legacy",
        ]:
            graph.add_edge(node, "evaluator")
        graph.add_edge("evaluator", END)
        return graph.compile()

    def _intent_node(self, state: ConversationGraphState) -> Dict[str, Any]:
        intent_result = self.classify_intent(
            state.get("message", ""),
            state.get("slots", {}),
            bool(state.get("has_task")),
        )
        return {"intent_result": intent_result}

    def _planner_node(self, state: ConversationGraphState) -> Dict[str, Any]:
        route = self.route_planner(state.get("intent_result", {}), state.get("slots", {}))
        return {"route": route}

    def _handler_node(self, route: str):
        def node(state: ConversationGraphState) -> Dict[str, Any]:
            handler = self.handlers.get(route) or self.handlers["general"]
            result = handler(state["session"], state.get("intent_result", {}))
            return {"result": result}

        return node

    def _evaluator_node(self, state: ConversationGraphState) -> Dict[str, Any]:
        return {"evaluation": self.evaluate_result(state.get("result", {}))}

    def run(self, state: ConversationGraphState) -> ConversationGraphState:
        return self.graph.invoke(state)
