from typing import Dict, Any, List

class ApprovalOpinionGenerator:
    def generate(self, application: Any, credit: Dict[str, Any], compliance: Dict[str, Any], risk_score: int, high_risk_items: List[Dict[str, str]]) -> str:
        """根据客户资料、风险结果和规则引擎输出生成审批意见说明。"""
        opinion_lines = [
            f"客户 {application.customer_id} 的申请金额为 {application.loan_amount} 元，贷款用途为 {application.loan_purpose}。",
            f"当前信用评分为 {credit.get('credit_score')}，授信额度为 {credit.get('max_loan')} 元。",
        ]

        if compliance.get("blacklist"):
            opinion_lines.append("客户命中黑名单，建议拒绝或进一步核查。")
        if compliance.get("court_default"):
            opinion_lines.append("客户存在法院失信记录，需重点关注。")
        if compliance.get("aml_flag"):
            opinion_lines.append("客户存在反洗钱关注标记，建议补充风控材料。")

        if high_risk_items:
            opinion_lines.append("规则引擎发现以下高风险项：")
            for item in high_risk_items:
                opinion_lines.append(f"- {item['item']}: {item['detail']}")
        else:
            opinion_lines.append("规则引擎未发现显著高风险项。")

        if risk_score >= 80:
            opinion_lines.append("综合评估结论为低风险，可按照常规流程审批。")
        elif risk_score >= 60:
            opinion_lines.append("综合评估结论为中风险，建议补充材料或降低额度后审批。")
        else:
            opinion_lines.append("综合评估结论为高风险，建议拒绝或进一步人工审查。")

        return "\n".join(opinion_lines)
