import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bank_loan_copilot_python.supervisor_app.models.task_context import (
    LoanApplicationRequest,
    TaskContext,
    TaskStatus,
)
from bank_loan_copilot_python.supervisor_app.orchestrator.langgraph_orchestrator import (
    LangGraphAgentOrchestrator,
)


class DummyLLMClient:
    provider = "dummy"
    model = "dummy-model"

    def can_chat(self):
        return False

    def chat_completion(self, *args, **kwargs):
        raise AssertionError("fallback summary should not call chat completion")


def _context(task_id="LG1", customer_id="CUST1", loan_amount=50000):
    return TaskContext(
        task_id=task_id,
        request_data=LoanApplicationRequest(
            customer_id=customer_id,
            customer_name="张三",
            loan_amount=loan_amount,
            loan_purpose="经营周转",
            product_type="经营贷",
            credit_info={"score": 720, "max_loan": 100000},
            application_channel="test",
        ),
        status=TaskStatus.running,
    )


def test_langgraph_orchestrator_runs_graph_workflow(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "")
    orchestrator = LangGraphAgentOrchestrator(llm_client=DummyLLMClient())
    ctx = _context()

    orchestrator.run(ctx)

    assert ctx.status == TaskStatus.completed
    assert ctx.current_step == "completed"
    assert set(ctx.agent_results) == {
        "knowledge",
        "loan",
        "risk",
        "cross_check",
        "decision",
        "summary",
        "planner",
        "evaluator",
        "agent_traces",
        "agent_reflections",
        "agent_observability",
    }
    assert "planner" in ctx.agent_results["agent_traces"]
    assert "knowledge" in ctx.agent_results["agent_traces"]
    assert "cross_check" in ctx.agent_results["agent_traces"]
    assert "evaluator" in ctx.agent_results["agent_traces"]
    assert ctx.agent_results["agent_observability"]["loan"]["status"] == "succeeded"
    assert "loan_tool" in ctx.agent_results["agent_observability"]["loan"]["allowed_tools"]
    assert "calculator_tool" in ctx.agent_results["agent_observability"]["loan"]["allowed_tools"]
    assert ctx.agent_results["agent_observability"]["loan"]["duration_ms"] >= 0
    assert ctx.agent_results["decision"]["action"] == "approve"
    assert "资格判断：建议通过" in ctx.agent_results["summary"]


def test_langgraph_orchestrator_routes_manual_review(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "")
    orchestrator = LangGraphAgentOrchestrator(llm_client=DummyLLMClient())
    ctx = _context(task_id="LG2", customer_id="C019", loan_amount=50000)

    orchestrator.run(ctx)

    assert ctx.status == TaskStatus.manual_review
    assert ctx.current_step == "manual_review"
    assert ctx.agent_results["decision"]["action"] == "manual_review"
    assert "cross_check" in ctx.agent_results


def test_langgraph_orchestrator_asks_for_missing_information(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "")
    orchestrator = LangGraphAgentOrchestrator(llm_client=DummyLLMClient())
    ctx = _context(task_id="LG3")
    ctx.request_data.customer_name = ""

    orchestrator.run(ctx)

    assert ctx.status == TaskStatus.pending
    assert ctx.current_step == "awaiting_input"
    assert ctx.agent_results["planner"]["next_action"] == "ask_user"
    assert "customer_name" in ctx.agent_results["clarification_request"]["missing_fields"]
