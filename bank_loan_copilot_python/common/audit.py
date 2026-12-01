from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from bank_loan_copilot_python.supervisor_app.services.config import get_settings


SENSITIVE_KEYS = {
    "api_key",
    "api_keys",
    "authorization",
    "x-api-key",
    "llm_api_key",
    "openai_api_key",
    "password",
    "redis_url",
    "secret",
    "token",
}


def redact_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    redacted: Dict[str, Any] = {}
    for key, value in payload.items():
        if key.lower() in SENSITIVE_KEYS:
            redacted[key] = "***"
        elif isinstance(value, dict):
            redacted[key] = redact_payload(value)
        elif isinstance(value, list):
            redacted[key] = [redact_payload(item) if isinstance(item, dict) else item for item in value]
        else:
            redacted[key] = value
    return redacted


def write_audit_event(event: Dict[str, Any], path: Optional[str] = None) -> None:
    settings = get_settings()
    target = Path(path or settings.audit_log_path)
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **redact_payload(event),
    }
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as file:
            file.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
    except Exception:
        pass
