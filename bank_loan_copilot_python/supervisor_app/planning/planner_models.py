from __future__ import annotations

from enum import Enum
from typing import List

from pydantic import BaseModel, Field


class PlanningAction(str, Enum):
    ANSWER_LOAN_KNOWLEDGE = "ANSWER_LOAN_KNOWLEDGE"
    REQUEST_CUSTOMER_IDENTITY = "REQUEST_CUSTOMER_IDENTITY"
    REQUEST_MISSING_PROFILE_FIELDS = "REQUEST_MISSING_PROFILE_FIELDS"
    QUERY_CUSTOMER_PROFILE = "QUERY_CUSTOMER_PROFILE"
    ASSESS_RISK = "ASSESS_RISK"
    RECOMMEND_PRODUCT = "RECOMMEND_PRODUCT"
    VALIDATE_RECOMMENDATION = "VALIDATE_RECOMMENDATION"
    GENERATE_GENERAL_ANSWER = "GENERATE_GENERAL_ANSWER"
    END_CONVERSATION = "END_CONVERSATION"


class PlanningDecision(BaseModel):
    currentGoal: str = ""
    nextAction: PlanningAction = PlanningAction.END_CONVERSATION
    reason: str = ""
    requiredFields: List[str] = Field(default_factory=list)
    canProceed: bool = True
    retryCount: int = 0
    maxIterations: int = 3
    validationPassed: bool = True

