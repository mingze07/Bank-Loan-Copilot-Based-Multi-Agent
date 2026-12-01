import queue
import threading

from fastapi import APIRouter, HTTPException
from bank_loan_copilot_python.common.streaming import agent_event, sse_event, streaming_response
from bank_loan_copilot_python.supervisor_app.services.dialogue_service import DialogueService
from bank_loan_copilot_python.supervisor_app.services.streaming_response_service import StreamingResponseService
from bank_loan_copilot_python.supervisor_app.services.supervisor_service import SupervisorService
from bank_loan_copilot_python.supervisor_app.models.dialogue_context import DialogueMessageRequest
from bank_loan_copilot_python.supervisor_app.models.task_context import LoanApplicationRequest

router = APIRouter(prefix="/supervisor", tags=["supervisor"])
dialogue_service = DialogueService()
supervisor_service = SupervisorService()
streaming_service = StreamingResponseService()

@router.post("/chat")
def chat_message(request: DialogueMessageRequest):
    """对话式处理用户输入，识别意图并驱动贷款审批流程。"""
    try:
        return dialogue_service.handle_message(request)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/chat/stream")
def chat_message_stream(request: DialogueMessageRequest):
    """对话式处理用户输入，并以 SSE 形式流式返回最终回答。"""
    def events():
        events_queue: queue.Queue = queue.Queue()

        def event_sink(event: str, payload: dict) -> None:
            events_queue.put(("event", sse_event(event, payload)))

        def worker() -> None:
            try:
                result = dialogue_service.handle_message(request, event_sink=event_sink)
                events_queue.put(("result", result))
            except Exception as exc:
                events_queue.put(("error", exc))

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()

        while True:
            event_type, payload = events_queue.get()
            if event_type == "event":
                yield payload
                continue
            if event_type == "result":
                yield agent_event("agent_started", "response_agent", "正在组织最终回答。", stage="response")
                yield from streaming_service.stream_final_answer(payload)
                yield agent_event("agent_finished", "response_agent", "最终回答已生成。", stage="response")
                break
            yield sse_event("error", {"message": str(payload)})
            yield sse_event("done", {"status": "error"})
            break

    return streaming_response(events())

@router.get("/session/{session_id}")
def get_session(session_id: str):
    """查询对话会话状态。"""
    session = dialogue_service.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="session not found")
    return session


@router.post("/submit")
def submit_application(request: LoanApplicationRequest):
    """提交结构化贷款审批申请。"""
    try:
        return supervisor_service.submit_application(request)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/status/{task_id}")
def get_status(task_id: str):
    """查询贷款审批任务状态。"""
    result = supervisor_service.get_status(task_id)
    if "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])
    return result


@router.get("/result/{task_id}")
def get_result(task_id: str):
    """查询贷款审批任务结果。"""
    result = supervisor_service.get_result(task_id)
    if "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])
    return result
