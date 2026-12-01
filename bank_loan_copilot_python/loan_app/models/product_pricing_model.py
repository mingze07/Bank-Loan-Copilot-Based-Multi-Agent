from __future__ import annotations

from typing import Any, Dict, List

from pydantic import BaseModel, Field


class AmountCalculationResult(BaseModel):
    recommendedAmount: float
    reason: str
    basis: Dict[str, Any] = Field(default_factory=dict)


class RateCalculationResult(BaseModel):
    annualRate: float
    reason: str
    basis: Dict[str, Any] = Field(default_factory=dict)


class RepaymentCalculationResult(BaseModel):
    monthlyPayment: float
    reason: str
    basis: Dict[str, Any] = Field(default_factory=dict)


class ProductRecommendationDraft(BaseModel):
    productCode: str
    productName: str
    productType: str
    matchReason: str
    recommendedAmount: float
    termMonths: int
    annualRate: float
    monthlyPayment: float
    amountCalculationBasis: Dict[str, Any] = Field(default_factory=dict)
    rateCalculationBasis: Dict[str, Any] = Field(default_factory=dict)
    repaymentCalculationBasis: Dict[str, Any] = Field(default_factory=dict)
    admissionConditions: List[str] = Field(default_factory=list)
    riskTips: List[str] = Field(default_factory=list)
    productDescription: str = ""
    score: float = 0.0

