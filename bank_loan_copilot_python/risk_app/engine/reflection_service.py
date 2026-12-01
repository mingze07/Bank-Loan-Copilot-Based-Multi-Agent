from typing import Any, Dict, List

class ReflectionService:
    def check(self, application: Any, loan_result: Dict[str, Any], risk_result: Dict[str, Any]) -> List[str]:
        """检查贷款推荐与风险结论之间的逻辑冲突和遗漏项。"""
        issues: List[str] = []

        if loan_result["recommended_plan"]["recommended_amount"] > application.credit_info.get("max_loan", 0):
            issues.append("推荐额度超过客户授信额度，应调整方案或重新评估。")

        if loan_result["recommended_plan"]["rate"] > 0.08 and risk_result["risk_level"] == "低风险":
            issues.append("风险结论为低风险，但推荐产品利率较高，需核实定价合理性。")

        if risk_result["risk_score"] < 60 and risk_result["approval_suggestion"] == "建议放款":
            issues.append("风险得分与审批建议不一致，存在逻辑冲突。 ")

        if not risk_result.get("risk_reasons"):
            issues.append("风险结论缺少具体风险项说明。")

        if not loan_result.get("recommended_plan"):
            issues.append("贷款推荐结果缺少推荐方案。")

        if not application.loan_purpose:
            issues.append("贷款用途缺失，需补充业务场景说明。 ")

        return issues
