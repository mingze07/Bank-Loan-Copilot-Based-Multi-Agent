from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class AdmissionRuleModel(BaseModel):
    minCreditScore: Optional[int] = None
    minMonthlyIncome: Optional[float] = None
    minDepositAmount: Optional[float] = None
    minWorkYears: Optional[int] = None
    maxDebtRatio: Optional[float] = None
    requireNoOverdue: bool = False
    requireNoDishonestRecord: bool = False
    requireNoExecutedRecord: bool = False
    requireNoIllegalRecord: bool = False
    allowedLoanPurposes: List[str] = Field(default_factory=list)

    def matches(self, profile: Any) -> bool:
        if self.minCreditScore is not None and getattr(profile, "credit_score", 0) > 0 and getattr(profile, "credit_score", 0) < self.minCreditScore:
            return False
        if self.minMonthlyIncome is not None and getattr(profile, "income", 0) > 0 and getattr(profile, "income", 0) < self.minMonthlyIncome:
            return False
        if self.minDepositAmount is not None and getattr(profile, "deposit_amount", 0) > 0 and getattr(profile, "deposit_amount", 0) < self.minDepositAmount:
            return False
        if self.minWorkYears is not None and getattr(profile, "work_years", 0) > 0 and getattr(profile, "work_years", 0) < self.minWorkYears:
            return False
        if self.maxDebtRatio is not None and getattr(profile, "income", 0) > 0:
            debt_ratio = getattr(profile, "existing_loan_amount", 0) / max(getattr(profile, "income", 0) * 12, 1)
            if debt_ratio > self.maxDebtRatio:
                return False
        if self.requireNoOverdue and getattr(profile, "has_overdue", False):
            return False
        if self.requireNoDishonestRecord and getattr(profile, "has_dishonest_record", False):
            return False
        if self.requireNoExecutedRecord and getattr(profile, "has_executed_record", False):
            return False
        if self.requireNoIllegalRecord and getattr(profile, "has_illegal_record", False):
            return False
        if self.allowedLoanPurposes:
            purpose = getattr(profile, "loan_purpose", "") or ""
            if not any(str(item) in purpose for item in self.allowedLoanPurposes):
                return False
        return True

    def describe_conditions(self) -> List[str]:
        conditions: List[str] = []
        if self.minCreditScore is not None:
            conditions.append(f"征信评分不低于 {self.minCreditScore}。")
        if self.minMonthlyIncome is not None:
            conditions.append(f"月收入不低于 {self.minMonthlyIncome} 元。")
        if self.minDepositAmount is not None:
            conditions.append(f"存款或资产不低于 {self.minDepositAmount} 元。")
        if self.minWorkYears is not None:
            conditions.append(f"工作年限不低于 {self.minWorkYears} 年。")
        if self.maxDebtRatio is not None:
            conditions.append(f"负债率不高于 {self.maxDebtRatio * 100:.0f}%。")
        if self.requireNoOverdue:
            conditions.append("无当前逾期。")
        if self.requireNoDishonestRecord:
            conditions.append("无失信记录。")
        if self.requireNoExecutedRecord:
            conditions.append("无被执行记录。")
        if self.requireNoIllegalRecord:
            conditions.append("无违法记录。")
        if self.allowedLoanPurposes:
            conditions.append("贷款用途需符合：" + "、".join(self.allowedLoanPurposes) + "。")
        if not conditions:
            conditions.append("满足产品基础准入要求。")
        return conditions


class LoanProductConfig(BaseModel):
    productCode: str
    productName: str
    productType: str
    admissionRules: AdmissionRuleModel = Field(default_factory=AdmissionRuleModel)
    amountModelType: str
    rateModelType: str
    repaymentModelType: str
    amountCap: float = 0.0
    rateRange: List[float] = Field(default_factory=list)
    termRange: List[int] = Field(default_factory=list)
    modelParameters: Dict[str, Any] = Field(default_factory=dict)
    description: str = ""
    legacyType: str = ""
    legacyRate: float = 0.0
    legacyTerm: int = 0
