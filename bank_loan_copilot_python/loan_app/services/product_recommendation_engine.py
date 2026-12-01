from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from bank_loan_copilot_python.common.pydantic_compat import model_to_dict
from bank_loan_copilot_python.loan_app.models.customer_model import CustomerInfo
from bank_loan_copilot_python.loan_app.models.product_catalog_model import LoanProductConfig
from bank_loan_copilot_python.loan_app.models.product_pricing_model import ProductRecommendationDraft
from bank_loan_copilot_python.loan_app.services.product_catalog_service import ProductCatalogService
from bank_loan_copilot_python.loan_app.services.product_pricing_models import (
    AmountModelRegistry,
    RateModelRegistry,
    RepaymentModelRegistry,
)


class ProductRecommendationEngine:
    def __init__(
        self,
        catalog_service: Optional[ProductCatalogService] = None,
        amount_registry: Optional[AmountModelRegistry] = None,
        rate_registry: Optional[RateModelRegistry] = None,
        repayment_registry: Optional[RepaymentModelRegistry] = None,
    ):
        self.catalog_service = catalog_service or ProductCatalogService()
        self.amount_registry = amount_registry or AmountModelRegistry()
        self.rate_registry = rate_registry or RateModelRegistry()
        self.repayment_registry = repayment_registry or RepaymentModelRegistry()

    def recommend(
        self,
        profile: CustomerInfo,
        product_type: str = "",
        requested_amount: float | None = None,
    ) -> List[ProductRecommendationDraft]:
        products = self.catalog_service.get_products()
        if product_type:
            filtered = [
                product
                for product in products
                if product_type in product.productType or product_type in product.productName or product_type in product.productCode
            ]
            products = filtered or products
        if not products:
            return []

        drafts: List[ProductRecommendationDraft] = []
        for product in products:
            if not self._match_admission_rules(profile, product):
                continue
            amount_result = self.amount_registry.get(product.amountModelType).calculate(profile, product)
            target_amount = max(0.0, float(requested_amount or 0))
            recommended_amount = amount_result.recommendedAmount
            if target_amount > 0 and recommended_amount > 0:
                recommended_amount = min(recommended_amount, target_amount)
            elif recommended_amount <= 0 and target_amount > 0:
                recommended_amount = target_amount
            recommended_amount = min(recommended_amount, product.amountCap)
            if recommended_amount <= 0:
                continue
            rate_result = self.rate_registry.get(product.rateModelType).calculate(profile, product, amount_result)
            term_months = self._select_term(profile, product, recommended_amount)
            repayment_model = self.repayment_registry.get(product.repaymentModelType)
            max_monthly_payment = self._max_monthly_payment(profile)
            repayment_result = repayment_model.calculate(
                recommended_amount,
                rate_result.annualRate,
                term_months,
                profile,
                product,
                amount_result,
                rate_result,
            )
            down_adjust_reason = ""
            payment_cap_amount = recommended_amount
            payment_cap_basis: Dict[str, Any] = {}
            if max_monthly_payment > 0 and repayment_result.monthlyPayment > max_monthly_payment:
                payment_cap_amount, repayment_result, payment_cap_basis, down_adjust_reason = self._apply_monthly_payment_cap(
                    recommended_amount,
                    rate_result.annualRate,
                    term_months,
                    max_monthly_payment,
                    repayment_model,
                    profile,
                    product,
                    amount_result,
                    rate_result,
                )
                if payment_cap_amount <= 0:
                    continue
            recommended_amount = payment_cap_amount
            match_reason = self._build_match_reason(profile, product, amount_result, rate_result, term_months)
            if down_adjust_reason:
                match_reason += down_adjust_reason
            amount_basis = dict(amount_result.basis)
            amount_basis.update(
                {
                    "requestedAmount": target_amount if target_amount > 0 else None,
                    "initialRecommendedAmount": round(amount_result.recommendedAmount, 2),
                    "finalRecommendedAmount": round(recommended_amount, 2),
                    "maxMonthlyPayment": round(max_monthly_payment, 2) if max_monthly_payment > 0 else None,
                    "maxAmountByMonthlyPayment": payment_cap_basis.get("maxAmountByMonthlyPayment"),
                    "downAdjustReason": down_adjust_reason or "",
                }
            )
            amount_basis = self._clean_basis(amount_basis)
            repayment_basis = dict(repayment_result.basis)
            repayment_basis.update(
                {
                    "monthlyPaymentCap": round(max_monthly_payment, 2) if max_monthly_payment > 0 else None,
                    "requestedAmount": target_amount if target_amount > 0 else None,
                    "initialRecommendedAmount": round(amount_result.recommendedAmount, 2),
                    "finalRecommendedAmount": round(recommended_amount, 2),
                    "maxAmountByMonthlyPayment": payment_cap_basis.get("maxAmountByMonthlyPayment"),
                    "downAdjustReason": down_adjust_reason or "",
                }
            )
            repayment_basis = self._clean_basis(repayment_basis)
            drafts.append(
                ProductRecommendationDraft(
                    productCode=product.productCode,
                    productName=product.productName,
                    productType=product.productType,
                    matchReason=match_reason,
                    recommendedAmount=round(recommended_amount, 2),
                    termMonths=term_months,
                    annualRate=round(rate_result.annualRate, 6),
                    monthlyPayment=repayment_result.monthlyPayment,
                    amountCalculationBasis=amount_basis,
                    rateCalculationBasis=dict(rate_result.basis),
                    repaymentCalculationBasis=repayment_basis,
                    admissionConditions=self._build_admission_conditions(product),
                    riskTips=self._build_risk_tips(profile, product),
                    productDescription=product.description,
                    score=self._score(profile, product, recommended_amount, rate_result.annualRate, term_months),
                )
            )

        drafts.sort(key=lambda item: (-item.recommendedAmount, item.annualRate, item.termMonths))
        return drafts[:3]

    def _match_admission_rules(self, profile: CustomerInfo, product: LoanProductConfig) -> bool:
        return product.admissionRules.matches(profile)

    def _select_term(self, profile: CustomerInfo, product: LoanProductConfig, recommended_amount: float) -> int:
        term_range = product.termRange or [12]
        min_term = int(term_range[0])
        max_term = int(term_range[-1])
        expected = int(getattr(profile, "expected_term", 0) or 0)
        if expected:
            return max(min_term, min(max_term, expected))
        if recommended_amount >= product.amountCap * 0.8:
            return max_term
        if recommended_amount >= product.amountCap * 0.5:
            return max(min_term, (min_term + max_term) // 2)
        return min_term

    def _max_monthly_payment(self, profile: CustomerInfo) -> float:
        if profile.income <= 0:
            return 0.0
        return profile.income / 3

    def _apply_monthly_payment_cap(
        self,
        amount: float,
        annual_rate: float,
        term_months: int,
        max_monthly_payment: float,
        repayment_model,
        profile: CustomerInfo,
        product: LoanProductConfig,
        amount_result,
        rate_result,
    ) -> tuple[float, Any, Dict[str, Any], str]:
        max_amount_by_payment = repayment_model.max_loan_amount_by_monthly_payment(max_monthly_payment, annual_rate, term_months)
        adjusted_amount = min(amount, max_amount_by_payment, product.amountCap)
        adjusted_amount = math.floor(max(adjusted_amount, 0.0) * 100) / 100
        repayment_result = repayment_model.calculate(
            adjusted_amount,
            annual_rate,
            term_months,
            profile,
            product,
            amount_result,
            rate_result,
        )
        guard = 0
        while repayment_result.monthlyPayment > max_monthly_payment and adjusted_amount > 0 and guard < 200:
            adjusted_amount = max(0.0, round(adjusted_amount - 0.01, 2))
            repayment_result = repayment_model.calculate(
                adjusted_amount,
                annual_rate,
                term_months,
                profile,
                product,
                amount_result,
                rate_result,
            )
            guard += 1
        down_adjust_reason = ""
        if adjusted_amount < amount:
            down_adjust_reason = f"受月供上限 {max_monthly_payment:.2f} 元约束，额度从 {amount:.2f} 元下调至 {adjusted_amount:.2f} 元。"
        return adjusted_amount, repayment_result, {"maxAmountByMonthlyPayment": round(max_amount_by_payment, 2)}, down_adjust_reason

    def _build_match_reason(
        self,
        profile: CustomerInfo,
        product: LoanProductConfig,
        amount_result,
        rate_result,
        term_months: int,
    ) -> str:
        parts = [amount_result.reason]
        if profile.loan_purpose and any(keyword in product.productName for keyword in [profile.loan_purpose, "周转", "经营", "抵押", "消费"]):
            parts.append("贷款用途与产品定位较匹配。")
        parts.append(f"利率按{product.rateModelType}在区间内测算。")
        parts.append(f"期限已在 {min(product.termRange or [term_months])}-{max(product.termRange or [term_months])} 个月范围内选择。")
        return "".join(parts)

    def _build_admission_conditions(self, product: LoanProductConfig) -> List[str]:
        return product.admissionRules.describe_conditions()

    def _build_risk_tips(self, profile: CustomerInfo, product: LoanProductConfig) -> List[str]:
        tips = [
            "额度和月供仅为测算结果，最终以审批为准。",
            "请确认贷款用途、收入、负债和征信信息真实完整。",
        ]
        if profile.has_overdue:
            tips.append("当前存在逾期历史，额度和利率可能受到影响。")
        if profile.credit_score < 650:
            tips.append("征信评分偏低，审批通过率可能下降。")
        if profile.existing_loan_amount > profile.income * 12 * 0.8:
            tips.append("负债压力较高，建议优先控制月供。")
        return tips

    def _score(self, profile: CustomerInfo, product: LoanProductConfig, amount: float, rate: float, term_months: int) -> float:
        score = amount / max(product.amountCap, 1) * 100
        score -= rate * 100
        score -= abs(term_months - (max(product.termRange or [term_months]) + min(product.termRange or [term_months])) / 2)
        if profile.credit_score >= 700:
            score += 5
        if profile.has_overdue:
            score -= 3
        return score

    def _clean_basis(self, basis: Dict[str, Any]) -> Dict[str, Any]:
        return {key: value for key, value in basis.items() if value not in (None, "")}
