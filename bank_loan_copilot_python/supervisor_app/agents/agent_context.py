from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class IntentResult(BaseModel):
    intent: str = "UNKNOWN"
    confidence: float = 0.0
    needRag: bool = False
    needCustomerProfile: bool = False
    needRiskAssessment: bool = False
    needProductRecommend: bool = False
    missingFields: List[str] = Field(default_factory=list)
    query: str = ""
    reason: str = ""
    slots: Dict[str, Any] = Field(default_factory=dict)


class CustomerIdentity(BaseModel):
    customerId: Optional[str] = None
    phone: Optional[str] = None
    idCardLast4: Optional[str] = None


class CustomerProfile(BaseModel):
    customerId: str
    age: int = 0
    monthlyIncome: float = 0
    depositAmount: float = 0
    debtAmount: float = 0
    creditScore: int = 0
    hasOverdue: bool = False
    hasDishonestRecord: bool = False
    hasExecutedRecord: bool = False
    hasIllegalRecord: bool = False
    jobType: str = ""
    workYears: int = 0
    expectedAmount: Optional[float] = None
    expectedTerm: Optional[int] = None
    loanPurpose: str = ""
    name: str = ""


class RiskAssessmentResult(BaseModel):
    passed: bool
    riskLevel: str
    reasons: List[str] = Field(default_factory=list)
    rejectReasons: List[str] = Field(default_factory=list)


class ProductRecommendationItem(BaseModel):
    productCode: str = ""
    productName: str
    productType: str = ""
    matchReason: str = ""
    recommendedAmount: float
    termMonths: int
    annualRate: float
    monthlyPayment: float
    recommendReason: str
    amountCalculationBasis: Dict[str, Any] = Field(default_factory=dict)
    rateCalculationBasis: Dict[str, Any] = Field(default_factory=dict)
    repaymentCalculationBasis: Dict[str, Any] = Field(default_factory=dict)
    admissionConditions: List[str] = Field(default_factory=list)
    riskTips: List[str] = Field(default_factory=list)
    productDescription: str = ""


class ProductRecommendationResult(BaseModel):
    items: List[ProductRecommendationItem] = Field(default_factory=list)
    message: str = ""


class RagResult(BaseModel):
    query: str = ""
    hits: List[Dict[str, Any]] = Field(default_factory=list)
    answer: str = ""
    hasReliableHit: bool = False


class AgentContext(BaseModel):
    sessionId: str
    userMessage: str = ""
    history: List[Dict[str, str]] = Field(default_factory=list)
    intentResult: Optional[IntentResult] = None
    customerIdentity: Optional[CustomerIdentity] = None
    formalCustomerProfile: Optional[CustomerProfile] = None
    temporaryCustomerProfile: Optional[CustomerProfile] = None
    customerProfile: Optional[CustomerProfile] = None
    customerProfileMissingFields: List[str] = Field(default_factory=list)
    missingFields: List[str] = Field(default_factory=list)
    profileStatus: str = "none"
    profileNotFound: bool = False
    canProceedToRisk: bool = False
    riskAssessmentResult: Optional[RiskAssessmentResult] = None
    productRecommendationResult: Optional[ProductRecommendationResult] = None
    ragResult: Optional[RagResult] = None
    finalAnswer: str = ""
    currentGoal: str = ""
    nextAction: str = ""
    planningRetryCount: int = 0
    planningTrace: List[Dict[str, Any]] = Field(default_factory=list)
    routeWorkflow: str = ""
    routeFallbackReason: str = ""
    currentProfileUpdates: Dict[str, Any] = Field(default_factory=dict)
    profileChanged: bool = False

    def available_customer_profile(self) -> Optional[CustomerProfile]:
        return self.formalCustomerProfile or self.temporaryCustomerProfile or self.customerProfile

    def has_available_customer_profile(self) -> bool:
        return self.available_customer_profile() is not None

    def active_profile_source(self) -> str:
        if self.formalCustomerProfile is not None:
            return "formal"
        if self.temporaryCustomerProfile is not None:
            return "temporary"
        if self.customerProfile is not None:
            return "legacy"
        return ""

    def clear_round_answer(self) -> None:
        self.finalAnswer = ""

    def sync_customer_profile_alias(self) -> None:
        self.customerProfile = self.available_customer_profile()
