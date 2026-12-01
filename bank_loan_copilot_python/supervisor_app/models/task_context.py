from __future__ import annotations
from datetime import datetime
from enum import Enum
from typing import Any, Dict, Optional
from pydantic import BaseModel, Field

class TaskStatus(str, Enum):
    pending = "pending"
    running = "running"
    completed = "completed"
    failed = "failed"
    manual_review = "manual_review"
    cancelled = "cancelled"

class LoanApplicationRequest(BaseModel):
    customer_id: str
    customer_name: str
    loan_amount: float
    loan_purpose: str
    product_type: str
    credit_info: Dict[str, Any]
    application_channel: str

class AgentResult(BaseModel):
    step: str
    result: Dict[str, Any]

class TaskContext(BaseModel):
    task_id: str
    request_data: LoanApplicationRequest
    agent_results: Dict[str, Any] = {}
    current_step: str = "init"
    status: TaskStatus = TaskStatus.pending
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
