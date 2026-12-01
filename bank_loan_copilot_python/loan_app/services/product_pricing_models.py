from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict

from bank_loan_copilot_python.common.pydantic_compat import model_to_dict
from bank_loan_copilot_python.loan_app.models.customer_model import CustomerInfo
from bank_loan_copilot_python.loan_app.models.product_catalog_model import LoanProductConfig
from bank_loan_copilot_python.loan_app.models.product_pricing_model import (
    AmountCalculationResult,
    RateCalculationResult,
    RepaymentCalculationResult,
)
from bank_loan_copilot_python.loan_app.tool_clients.calculator_client import CalculatorToolClient


class AmountModel(ABC):
    @abstractmethod
    def calculate(self, profile: CustomerInfo, product: LoanProductConfig) -> AmountCalculationResult:
        raise NotImplementedError


class PersonalCreditAmountModel(AmountModel):
    def calculate(self, profile: CustomerInfo, product: LoanProductConfig) -> AmountCalculationResult:
        params = product.modelParameters or {}
        income_multiplier = float(params.get("incomeMultiplier", 8))
        deposit_multiplier = float(params.get("depositMultiplier", 0.3))
        debt_penalty_weight = float(params.get("debtPenaltyWeight", 0.4))
        risk_penalty = float(params.get("riskPenalty", 0))

        base_by_income = profile.income * income_multiplier
        base_by_deposit = profile.deposit_amount * deposit_multiplier
        debt_penalty = profile.existing_loan_amount * debt_penalty_weight
        amount = max(0.0, min(product.amountCap, base_by_income + base_by_deposit - debt_penalty - risk_penalty))

        return AmountCalculationResult(
            recommendedAmount=amount,
            reason="按月收入、存款和负债综合测算。",
            basis={
                "incomeMultiplier": income_multiplier,
                "depositMultiplier": deposit_multiplier,
                "debtPenaltyWeight": debt_penalty_weight,
                "riskPenalty": risk_penalty,
                "baseByIncome": round(base_by_income, 2),
                "baseByDeposit": round(base_by_deposit, 2),
                "debtPenalty": round(debt_penalty, 2),
            },
        )


class EnterpriseWorkingCapitalAmountModel(AmountModel):
    def calculate(self, profile: CustomerInfo, product: LoanProductConfig) -> AmountCalculationResult:
        params = product.modelParameters or {}
        income_multiplier = float(params.get("incomeMultiplier", 10))
        deposit_multiplier = float(params.get("depositMultiplier", 0.4))
        debt_penalty_weight = float(params.get("debtPenaltyWeight", 0.3))
        stability_bonus = float(params.get("stabilityBonus", 0))

        base_by_income = profile.income * income_multiplier
        base_by_deposit = profile.deposit_amount * deposit_multiplier
        debt_penalty = profile.existing_loan_amount * debt_penalty_weight
        stability_adjustment = min(profile.work_years, 10) * stability_bonus
        amount = max(0.0, min(product.amountCap, base_by_income + base_by_deposit + stability_adjustment - debt_penalty))

        return AmountCalculationResult(
            recommendedAmount=amount,
            reason="按经营现金流、存款资产和工龄稳定性综合测算。",
            basis={
                "incomeMultiplier": income_multiplier,
                "depositMultiplier": deposit_multiplier,
                "debtPenaltyWeight": debt_penalty_weight,
                "stabilityBonus": stability_bonus,
                "baseByIncome": round(base_by_income, 2),
                "baseByDeposit": round(base_by_deposit, 2),
                "stabilityAdjustment": round(stability_adjustment, 2),
                "debtPenalty": round(debt_penalty, 2),
            },
        )


class MortgageAmountModel(AmountModel):
    def calculate(self, profile: CustomerInfo, product: LoanProductConfig) -> AmountCalculationResult:
        params = product.modelParameters or {}
        ltv = float(params.get("ltv", 0.7))
        debt_penalty_weight = float(params.get("debtPenaltyWeight", 0.2))

        collateral_base = profile.deposit_amount * ltv
        debt_penalty = profile.existing_loan_amount * debt_penalty_weight
        income_support = profile.income * 2
        amount = max(0.0, min(product.amountCap, collateral_base + income_support - debt_penalty))

        return AmountCalculationResult(
            recommendedAmount=amount,
            reason="按抵押物价值、收入支撑和负债情况综合测算。",
            basis={
                "ltv": ltv,
                "debtPenaltyWeight": debt_penalty_weight,
                "collateralBase": round(collateral_base, 2),
                "incomeSupport": round(income_support, 2),
                "debtPenalty": round(debt_penalty, 2),
            },
        )


class TaxLoanAmountModel(AmountModel):
    def calculate(self, profile: CustomerInfo, product: LoanProductConfig) -> AmountCalculationResult:
        params = product.modelParameters or {}
        tax_multiplier = float(params.get("taxMultiplier", 3))
        deposit_multiplier = float(params.get("depositMultiplier", 0.25))
        debt_penalty_weight = float(params.get("debtPenaltyWeight", 0.25))

        base_by_income = profile.income * tax_multiplier * 12
        base_by_deposit = profile.deposit_amount * deposit_multiplier
        debt_penalty = profile.existing_loan_amount * debt_penalty_weight
        amount = max(0.0, min(product.amountCap, base_by_income + base_by_deposit - debt_penalty))

        return AmountCalculationResult(
            recommendedAmount=amount,
            reason="按纳税贡献、资产情况和负债情况综合测算。",
            basis={
                "taxMultiplier": tax_multiplier,
                "depositMultiplier": deposit_multiplier,
                "debtPenaltyWeight": debt_penalty_weight,
                "baseByIncome": round(base_by_income, 2),
                "baseByDeposit": round(base_by_deposit, 2),
                "debtPenalty": round(debt_penalty, 2),
            },
        )


class SalaryLoanAmountModel(AmountModel):
    def calculate(self, profile: CustomerInfo, product: LoanProductConfig) -> AmountCalculationResult:
        params = product.modelParameters or {}
        salary_multiplier = float(params.get("salaryMultiplier", 8))
        deposit_multiplier = float(params.get("depositMultiplier", 0.2))
        debt_penalty_weight = float(params.get("debtPenaltyWeight", 0.3))

        base_by_income = profile.income * salary_multiplier
        base_by_deposit = profile.deposit_amount * deposit_multiplier
        debt_penalty = profile.existing_loan_amount * debt_penalty_weight
        amount = max(0.0, min(product.amountCap, base_by_income + base_by_deposit - debt_penalty))

        return AmountCalculationResult(
            recommendedAmount=amount,
            reason="按工资收入、存款资产和负债情况综合测算。",
            basis={
                "salaryMultiplier": salary_multiplier,
                "depositMultiplier": deposit_multiplier,
                "debtPenaltyWeight": debt_penalty_weight,
                "baseByIncome": round(base_by_income, 2),
                "baseByDeposit": round(base_by_deposit, 2),
                "debtPenalty": round(debt_penalty, 2),
            },
        )


class RateModel(ABC):
    @abstractmethod
    def calculate(
        self,
        profile: CustomerInfo,
        product: LoanProductConfig,
        amount_result: AmountCalculationResult,
    ) -> RateCalculationResult:
        raise NotImplementedError


class RiskAdjustedRateModel(RateModel):
    def calculate(
        self,
        profile: CustomerInfo,
        product: LoanProductConfig,
        amount_result: AmountCalculationResult,
    ) -> RateCalculationResult:
        rate_range = product.rateRange or [0.0, 0.0]
        low = float(rate_range[0]) if rate_range else 0.0
        high = float(rate_range[-1]) if rate_range else low
        score = max(0, min(850, profile.credit_score))
        score_factor = (score - 550) / 250 if score else 0.0
        score_factor = max(0.0, min(1.0, score_factor))
        rate = high - (high - low) * score_factor
        if profile.has_overdue:
            rate += 0.004
        if profile.has_dishonest_record or profile.has_executed_record or profile.has_illegal_record:
            rate = high
        rate = max(low, min(high, rate))
        return RateCalculationResult(
            annualRate=round(rate, 6),
            reason="根据征信评分和风险情况在产品利率区间内定价。",
            basis={
                "low": low,
                "high": high,
                "creditScore": profile.credit_score,
                "hasOverdue": profile.has_overdue,
            },
        )


class RepaymentModel(ABC):
    @abstractmethod
    def calculate(
        self,
        amount: float,
        annual_rate: float,
        term_months: int,
        profile: CustomerInfo,
        product: LoanProductConfig,
        amount_result: AmountCalculationResult,
        rate_result: RateCalculationResult,
    ) -> RepaymentCalculationResult:
        raise NotImplementedError


class EqualInstallmentRepaymentModel(RepaymentModel):
    def __init__(self):
        self.calculator = CalculatorToolClient()

    def max_loan_amount_by_monthly_payment(self, max_monthly_payment: float, annual_rate: float, term_months: int) -> float:
        if max_monthly_payment <= 0 or term_months <= 0:
            return 0.0
        monthly_rate = annual_rate / 12
        if monthly_rate <= 0:
            return max_monthly_payment * term_months
        growth_factor = (1 + monthly_rate) ** term_months
        denominator = monthly_rate * growth_factor
        if denominator <= 0:
            return 0.0
        return max_monthly_payment * (growth_factor - 1) / denominator

    def calculate(
        self,
        amount: float,
        annual_rate: float,
        term_months: int,
        profile: CustomerInfo,
        product: LoanProductConfig,
        amount_result: AmountCalculationResult,
        rate_result: RateCalculationResult,
    ) -> RepaymentCalculationResult:
        monthly_payment = self.calculator.calculate_monthly_payment(amount, annual_rate, term_months)
        return RepaymentCalculationResult(
            monthlyPayment=monthly_payment,
            reason="采用等额本息还款模型测算月供。",
            basis={
                "formula": "等额本息",
                "amount": round(amount, 2),
                "annualRate": round(annual_rate, 6),
                "termMonths": term_months,
            },
        )


class AmountModelRegistry:
    def __init__(self):
        self.models: Dict[str, AmountModel] = {
            "PERSONAL_CREDIT_MODEL": PersonalCreditAmountModel(),
            "ENTERPRISE_WORKING_CAPITAL_MODEL": EnterpriseWorkingCapitalAmountModel(),
            "MORTGAGE_MODEL": MortgageAmountModel(),
            "TAX_LOAN_MODEL": TaxLoanAmountModel(),
            "SALARY_LOAN_MODEL": SalaryLoanAmountModel(),
        }

    def get(self, model_type: str) -> AmountModel:
        model = self.models.get(model_type)
        if not model:
            raise KeyError(f"Unknown amount model: {model_type}")
        return model


class RateModelRegistry:
    def __init__(self):
        self.models: Dict[str, RateModel] = {
            "RISK_ADJUSTED_RATE_MODEL": RiskAdjustedRateModel(),
        }

    def get(self, model_type: str) -> RateModel:
        model = self.models.get(model_type)
        if not model:
            raise KeyError(f"Unknown rate model: {model_type}")
        return model


class RepaymentModelRegistry:
    def __init__(self):
        self.models: Dict[str, RepaymentModel] = {
            "EQUAL_INSTALLMENT_MODEL": EqualInstallmentRepaymentModel(),
        }

    def get(self, model_type: str) -> RepaymentModel:
        model = self.models.get(model_type)
        if not model:
            raise KeyError(f"Unknown repayment model: {model_type}")
        return model
