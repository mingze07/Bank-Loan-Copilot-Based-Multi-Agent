import json
import time
from typing import Any, Dict, Iterable

from fastapi.responses import StreamingResponse


def sse_event(event: str, data: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


def agent_event(event: str, agent: str, message: str, **data: Any) -> str:
    return sse_event(event, {"agent": agent, "message": message, **data})


def chunk_text(text: str, size: int = 6) -> Iterable[str]:
    if not text:
        return
    for index in range(0, len(text), size):
        yield text[index:index + size]


def stream_chat_result(result: Dict[str, Any], include_thinking: bool = True) -> Iterable[str]:
    if include_thinking:
        yield sse_event("thinking", {"message": "正在识别意图并整理回答。"})
    response = str(result.get("response") or "")
    for chunk in chunk_text(response):
        yield sse_event("message_delta", {"content": chunk})
        time.sleep(0.035)
    metadata = {key: value for key, value in result.items() if key != "response"}
    if metadata:
        yield sse_event("metadata", metadata)
    yield sse_event("done", {"status": result.get("status")})


def streaming_response(events: Iterable[str]) -> StreamingResponse:
    return StreamingResponse(
        events,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
