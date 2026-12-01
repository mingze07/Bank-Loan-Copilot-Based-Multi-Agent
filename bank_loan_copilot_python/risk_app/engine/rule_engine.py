from typing import Dict, Any, List

class RuleEngine:
    def evaluate(self, application: Any, credit: Dict[str, Any], compliance: Dict[str, Any]) -> int:
        """根据信用和合规信息计算风险得分。"""
        score = 100
        score -= self._score_credit(credit.get("credit_score", 0))
        score -= self._score_loan_amount(application.loan_amount, application.credit_info.get("max_loan", 100000))
        score -= self._score_compliance(compliance)
        score += self._reward_low_utilization(application.loan_amount, application.credit_info.get("max_loan", 100000))
        return max(0, min(100, score))

    def _score_credit(self, credit_score: int) -> int:
        if credit_score < 600:
            return 40
        if credit_score < 650:
            return 20
        return 0

    def _score_loan_amount(self, loan_amount: float, max_loan: float) -> int:
        return 30 if loan_amount > max_loan else 0

    def _score_compliance(self, compliance: Dict[str, Any]) -> int:
        rules = [
            ("blacklist", 50),
            ("court_default", 40),
            ("aml_flag", 20),
        ]
        return sum(weight for key, weight in rules if compliance.get(key, False))

    def _reward_low_utilization(self, loan_amount: float, max_loan: float) -> int:
        return 5 if loan_amount <= max_loan * 0.5 else 0

    def level(self, score: int) -> str:
        if score >= 80:
            return "低风险"
        if score >= 60:
            return "中风险"
        return "高风险"

    def explain(self, application: Any, credit: Dict[str, Any], compliance: Dict[str, Any]) -> List[str]:
        reasons: List[str] = []
        reasons.extend(self._explain_credit(credit.get("credit_score", 0)))
        reasons.append(self._explain_loan_amount(application.loan_amount, application.credit_info.get("max_loan", 100000)))
        reasons.extend(self._explain_compliance(compliance))
        return reasons

    def _explain_credit(self, credit_score: int) -> List[str]:
        if credit_score < 600:
            return ["信用分较低，可能影响审批结果。"]
        if credit_score < 650:
            return ["信用分略低，建议提交更多辅助材料。"]
        return ["信用分良好，信用风险可控。"]

    def _explain_loan_amount(self, loan_amount: float, max_loan: float) -> str:
        if loan_amount > max_loan:
            return "贷款金额超过授信额度，存在额度风险。"
        return "贷款金额在授信额度范围内。"

    def _explain_compliance(self, compliance: Dict[str, Any]) -> List[str]:
        reasons = []
        compliance_map = {
            "blacklist": "客户命中黑名单或重大不良记录。",
            "court_default": "客户有法院失信记录。",
            "aml_flag": "客户存在反洗钱关注标记。",
        }
        for key, message in compliance_map.items():
            if compliance.get(key, False):
                reasons.append(message)
        if not any(compliance.get(key, False) for key in compliance_map):
            reasons.append("暂无重大合规风险。")
        return reasons

    def high_risk_items(self, application: Any, credit: Dict[str, Any], compliance: Dict[str, Any]) -> List[Dict[str, str]]:
        """识别并返回规则引擎发现的高风险项明细。"""
        items: List[Dict[str, str]] = []
        rule_items = [
            (credit.get("credit_score", 0) < 600, {"item": "信用分异常", "detail": "信用分低于 600，风险较高。"}),
            (application.loan_amount > application.credit_info.get("max_loan", 100000), {"item": "授信不足", "detail": "贷款金额超过客户授信额度。"}),
            (compliance.get("blacklist", False), {"item": "黑名单命中", "detail": "客户命中黑名单。"}),
            (compliance.get("court_default", False), {"item": "法院失信", "detail": "客户存在法院失信记录。"}),
            (compliance.get("aml_flag", False), {"item": "AML 关注", "detail": "客户存在反洗钱关注标记。"}),
        ]
        for condition, item in rule_items:
            if condition:
                items.append(item)
        return items
