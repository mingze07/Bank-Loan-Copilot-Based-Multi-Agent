from __future__ import annotations

from typing import Any, Dict, Iterable

from bank_loan_copilot_python.common.streaming import sse_event, stream_chat_result


class StreamingResponseService:
    def stream_final_answer(self, result: Dict[str, Any]) -> Iterable[str]:
        yield from stream_chat_result(result, include_thinking=False)

    def event(self, event: str, payload: Dict[str, Any]) -> str:
        return sse_event(event, payload)
