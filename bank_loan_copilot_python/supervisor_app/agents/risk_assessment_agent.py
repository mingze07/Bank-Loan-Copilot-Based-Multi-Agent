from __future__ import annotations

from bank_loan_copilot_python.supervisor_app.agents.agent_context import AgentContext, CustomerProfile, RiskAssessmentResult


class RiskAssessmentAgent:
    name = "RiskAssessmentAgent"

    def run(self, context: AgentContext) -> AgentContext:
        profile = context.customerProfile
        if not profile:
            context.riskAssessmentResult = RiskAssessmentResult(
                passed=False,
                riskLevel="UNKNOWN",
                reasons=[],
                rejectReasons=["缺少客户画像，无法进行风险评估。"],
            )
            context.finalAnswer = "缺少客户画像，无法进行风险评估。"
            return context

        result = self.assess(profile)
        context.riskAssessmentResult = result
        if not result.passed:
            context.finalAnswer = "暂不推荐办理贷款产品。原因：" + "；".join(result.rejectReasons)
        return context

    def assess(self, profile: CustomerProfile) -> RiskAssessmentResult:
        reasons = []
        reject_reasons = []
        score = 100

        if profile.hasDishonestRecord:
            reject_reasons.append("存在失信记录。")
        if profile.hasExecutedRecord:
            reject_reasons.append("存在被执行记录。")
        if profile.hasIllegalRecord:
            reject_reasons.append("存在违法记录。")
        if profile.hasOverdue:
            score -= 25
            reasons.append("存在逾期记录，需重点关注。")

        if profile.creditScore < 600:
            reject_reasons.append("征信评分较低。")
        elif profile.creditScore < 650:
            score -= 20
            reasons.append("征信评分偏低。")
        else:
            reasons.append("征信评分处于可接受范围。")

        if profile.monthlyIncome <= 0:
            reject_reasons.append("缺少有效月收入信息。")
        else:
            debt_ratio = profile.debtAmount / max(profile.monthlyIncome * 12, 1)
            if debt_ratio > 1.2:
                score -= 30
                reasons.append("负债相对收入偏高。")
            else:
                reasons.append("负债率整体可控。")

        if profile.workYears < 1:
            score -= 15
            reasons.append("工作年限较短，稳定性不足。")
        else:
            reasons.append("工作稳定性具备基础支撑。")

        if reject_reasons:
            return RiskAssessmentResult(passed=False, riskLevel="HIGH", reasons=reasons, rejectReasons=reject_reasons)

        if score >= 80:
            level = "LOW"
        elif score >= 60:
            level = "MEDIUM"
        else:
            level = "HIGH"

        passed = score >= 60
        if not passed:
            reject_reasons.append("综合风险评分未达到准入要求。")
        return RiskAssessmentResult(passed=passed, riskLevel=level, reasons=reasons, rejectReasons=reject_reasons)
