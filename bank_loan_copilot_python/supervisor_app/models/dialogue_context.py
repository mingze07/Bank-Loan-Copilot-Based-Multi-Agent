from __future__ import annotations
from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class DialogueMessageRequest(BaseModel):
    user_id: str
    message: str
    session_id: Optional[str] = None


class DialogueSession(BaseModel):
    session_id: str
    user_id: str
    slots: Dict[str, Any] = Field(default_factory=dict)
    agent_context: Dict[str, Any] = Field(default_factory=dict)
    current_intent: str = "idle"
    current_step: str = "collecting_application"
    task_id: Optional[str] = None
    status: str = "collecting"
    history: List[Dict[str, str]] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
