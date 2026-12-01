import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bank_loan_copilot_python.supervisor_app.models.task_context import (
    LoanApplicationRequest,
    TaskContext,
    TaskStatus,
)
from bank_loan_copilot_python.supervisor_app.orchestrator.langchain_orchestrator import (
    LangChainAgentOrchestrator,
)
from bank_loan_copilot_python.supervisor_app.workers.celery_worker import get_orchestrator
from bank_loan_copilot_python.supervisor_app.orchestrator.langgraph_orchestrator import LangGraphAgentOrchestrator


class DummyLLMClient:
    provider = "dummy"
    model = "dummy-model"

    def can_chat(self):
        return False

    def chat_completion(self, *args, **kwargs):
        raise AssertionError("fallback summary should not call chat completion")

    def embed_text(self, texts):
        return [[float(index)] for index, _ in enumerate(texts)]


def _context(task_id="LC1"):
    return TaskContext(
        task_id=task_id,
        request_data=LoanApplicationRequest(
            customer_id="CUST1",
            customer_name="张三",
            loan_amount=50000,
            loan_purpose="经营周转",
            product_type="经营贷",
            credit_info={"score": 720, "max_loan": 100000},
            application_channel="test",
        ),
        status=TaskStatus.running,
    )


def test_langchain_orchestrator_runs_deterministic_workflow():
    orchestrator = LangChainAgentOrchestrator(llm_client=DummyLLMClient())
    ctx = _context()

    orchestrator.run(ctx)

    assert ctx.status == TaskStatus.completed
    assert ctx.current_step == "completed"
    assert set(ctx.agent_results) == {"knowledge", "loan", "risk", "cross_check", "decision", "summary", "planner", "evaluator"}
    assert ctx.agent_results["decision"]["action"] == "approve"
    assert ctx.agent_results["planner"]["next_action"] == "run_agent"
    assert ctx.agent_results["evaluator"]["next_action"] == "finalize"
    assert "资格判断：建议通过" in ctx.agent_results["summary"]


def test_worker_selects_langgraph_orchestrator(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setenv("AGENT_ENGINE", "langgraph")

    orchestrator = get_orchestrator()

    assert isinstance(orchestrator, LangGraphAgentOrchestrator)
