from __future__ import annotations

from typing import List

from bank_loan_copilot_python.loan_app.models.customer_model import CustomerInfo
from bank_loan_copilot_python.loan_app.models.product_pricing_model import ProductRecommendationDraft
from bank_loan_copilot_python.loan_app.services.product_recommendation_engine import ProductRecommendationEngine
from bank_loan_copilot_python.supervisor_app.agents.agent_context import (
    AgentContext,
    ProductRecommendationItem,
    ProductRecommendationResult,
)


class ProductRecommendationAgent:
    name = "ProductRecommendationAgent"

    def __init__(self, recommendation_engine: ProductRecommendationEngine = None):
        self.recommendation_engine = recommendation_engine or ProductRecommendationEngine()

    def run(self, context: AgentContext) -> AgentContext:
        profile = context.customerProfile
        risk = context.riskAssessmentResult
        if not profile:
            context.finalAnswer = "缺少客户画像，暂无法推荐贷款产品。"
            return context
        if risk and not risk.passed:
            context.finalAnswer = "暂不推荐办理贷款产品。原因：" + "；".join(risk.rejectReasons)
            return context

        result = self.recommend(profile)
        context.productRecommendationResult = result
        context.finalAnswer = self._format_answer(result)
        return context

    def recommend(self, profile) -> ProductRecommendationResult:
        customer_info = self._to_customer_info(profile)
        requested_amount = float(getattr(profile, "expectedAmount", 0) or 0)
        drafts = self.recommendation_engine.recommend(customer_info, customer_info.loan_purpose or "", requested_amount=requested_amount)
        items = [self._to_item(draft) for draft in drafts]
        if not items:
            return ProductRecommendationResult(items=[], message=self._build_no_match_message(customer_info))
        return ProductRecommendationResult(items=items[:3])

    def _build_no_match_message(self, profile: CustomerInfo) -> str:
        products = self.recommendation_engine.catalog_service.get_products()
        reasons: List[str] = []

        income_rules = [
            (product.productName, product.admissionRules.minMonthlyIncome)
            for product in products
            if product.admissionRules.minMonthlyIncome is not None
        ]
        failed_income_rules = [
            (name, threshold)
            for name, threshold in income_rules
            if profile.income > 0 and profile.income < float(threshold)
        ]
        min_income = min((float(threshold) for _, threshold in income_rules), default=None)
        if min_income is not None and profile.income > 0 and profile.income < min_income:
            reasons.append(f"当前月收入 {profile.income:.0f} 元，低于当前产品最低月收入准入要求 {min_income:.0f} 元。")
        elif profile.income <= 0 and income_rules:
            reasons.append("当前缺少有效月收入信息，无法判断收入类产品准入。")

        deposit_rules = [
            (product.productName, product.admissionRules.minDepositAmount)
            for product in products
            if product.admissionRules.minDepositAmount is not None
        ]
        failed_deposit_rules = [
            (name, threshold)
            for name, threshold in deposit_rules
            if profile.deposit_amount > 0 and profile.deposit_amount < float(threshold)
        ]
        min_deposit = min((float(threshold) for _, threshold in deposit_rules), default=None)
        if min_deposit is not None and profile.deposit_amount > 0 and profile.deposit_amount < min_deposit:
            reasons.append(
                f"当前存款或资产 {profile.deposit_amount:.0f} 元，低于抵押类产品最低资产准入要求 {min_deposit:.0f} 元。"
            )
        elif profile.deposit_amount <= 0 and deposit_rules:
            reasons.append("当前缺少有效存款或资产信息，无法判断抵押类产品准入。")

        if failed_income_rules:
            reasons.append("未通过收入门槛：" + "；".join(self._format_thresholds(failed_income_rules, "月收入不低于")) + "。")
        if failed_deposit_rules:
            reasons.append(
                "未通过资产门槛：" + "；".join(self._format_thresholds(failed_deposit_rules, "存款或资产不低于")) + "。"
            )

        if not reasons:
            reasons.append("当前客户画像未满足产品准入、额度、期限或月供约束。")

        return (
            "当前暂无满足条件的贷款产品。"
            + "".join(reasons)
            + "建议补充更完整的资产、收入或担保信息，或调整贷款金额和期限后重新测算。"
        )

    def _format_thresholds(self, thresholds, label: str) -> List[str]:
        return [
            f"{name}要求{label}{float(threshold):.0f}元"
            for name, threshold in sorted(thresholds, key=lambda item: (float(item[1]), item[0]))[:5]
        ]

    def _to_customer_info(self, profile) -> CustomerInfo:
        return CustomerInfo(
            customer_id=str(getattr(profile, "customerId", "") or getattr(profile, "customer_id", "") or ""),
            phone=str(getattr(profile, "phone", "") or ""),
            name=str(getattr(profile, "name", "") or ""),
            age=int(getattr(profile, "age", 0) or 0),
            income=float(getattr(profile, "monthlyIncome", getattr(profile, "income", 0)) or 0),
            credit_score=int(getattr(profile, "creditScore", getattr(profile, "credit_score", 0)) or 0),
            existing_loan_amount=float(getattr(profile, "debtAmount", getattr(profile, "existing_loan_amount", 0)) or 0),
            max_loan=float(getattr(profile, "max_loan", 0) or 0),
            loan_purpose=str(getattr(profile, "loanPurpose", getattr(profile, "loan_purpose", "")) or ""),
            deposit_amount=float(getattr(profile, "depositAmount", getattr(profile, "deposit_amount", 0)) or 0),
            has_overdue=bool(getattr(profile, "hasOverdue", getattr(profile, "has_overdue", False)) or False),
            has_dishonest_record=bool(getattr(profile, "hasDishonestRecord", getattr(profile, "has_dishonest_record", False)) or False),
            has_executed_record=bool(getattr(profile, "hasExecutedRecord", getattr(profile, "has_executed_record", False)) or False),
            has_illegal_record=bool(getattr(profile, "hasIllegalRecord", getattr(profile, "has_illegal_record", False)) or False),
            job_type=str(getattr(profile, "jobType", getattr(profile, "job_type", "")) or ""),
            work_years=int(getattr(profile, "workYears", getattr(profile, "work_years", 0)) or 0),
            expected_amount=float(getattr(profile, "expectedAmount", getattr(profile, "expected_amount", 0)) or 0),
            expected_term=int(getattr(profile, "expectedTerm", getattr(profile, "expected_term", 0)) or 0),
        )

    def _to_item(self, draft: ProductRecommendationDraft) -> ProductRecommendationItem:
        match_reason = draft.matchReason or "按产品配置和通用测算模型综合评估。"
        return ProductRecommendationItem(
            productCode=draft.productCode,
            productName=draft.productName,
            productType=draft.productType,
            matchReason=match_reason,
            recommendedAmount=round(draft.recommendedAmount, 2),
            termMonths=draft.termMonths,
            annualRate=draft.annualRate,
            monthlyPayment=draft.monthlyPayment,
            recommendReason=match_reason,
            amountCalculationBasis=dict(draft.amountCalculationBasis),
            rateCalculationBasis=dict(draft.rateCalculationBasis),
            repaymentCalculationBasis=dict(draft.repaymentCalculationBasis),
            admissionConditions=list(draft.admissionConditions),
            riskTips=list(draft.riskTips),
            productDescription=draft.productDescription,
        )

    def _format_answer(self, result: ProductRecommendationResult) -> str:
        if not result.items:
            return result.message or "当前暂无满足条件的贷款产品。"
        lines = ["根据当前客户画像、风险评估和产品配置，推荐结果如下："]
        for index, item in enumerate(result.items, start=1):
            amount_basis = item.amountCalculationBasis or {}
            repayment_basis = item.repaymentCalculationBasis or {}
            lines.extend([
                f"{index}. {item.productName}",
                self._format_optional_money("用户期望额度", amount_basis.get("requestedAmount")),
                f"推荐贷款额度：{item.recommendedAmount:.2f} 元",
                f"贷款期限/分期期限：{item.termMonths} 个月",
                f"年化利率或利率区间：{item.annualRate * 100:.2f}%",
                self._format_optional_money("月供上限", repayment_basis.get("monthlyPaymentCap")),
                f"预计月还款金额：{item.monthlyPayment:.2f} 元",
                f"匹配原因：{item.matchReason}",
                "额度计算依据：" + self._format_basis(item.amountCalculationBasis),
                self._format_optional_text("下调原因", repayment_basis.get("downAdjustReason")),
                "风险提示：" + "；".join(item.riskTips),
            ])
        return "\n".join(lines)

    def _format_optional_money(self, label: str, value) -> str:
        if value is None:
            return f"{label}：未提供"
        return f"{label}：{float(value):.2f} 元"

    def _format_optional_text(self, label: str, value) -> str:
        if not value:
            return f"{label}：无"
        return f"{label}：{value}"

    def _format_basis(self, basis) -> str:
        if not basis:
            return "通用模型测算"
        parts: List[str] = []
        for key, value in basis.items():
            parts.append(f"{key}={value}")
        return "；".join(parts)
