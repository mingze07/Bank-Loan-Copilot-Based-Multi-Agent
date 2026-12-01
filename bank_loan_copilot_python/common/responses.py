from __future__ import annotations

from typing import Any, Dict, Optional


def error_response(
    *,
    code: str,
    message: str,
    request_id: Optional[str] = None,
    details: Any = None,
) -> Dict[str, Any]:
    error: Dict[str, Any] = {
        "code": code,
        "message": message,
    }
    if request_id:
        error["request_id"] = request_id
    if details is not None:
        error["details"] = details
    return {
        "success": False,
        "error": error,
    }
