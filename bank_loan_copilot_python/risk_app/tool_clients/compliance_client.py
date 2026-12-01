from typing import Dict

class ComplianceToolClient:
    RISK_FLAGS = {
        "C007": {"blacklist": False, "court_default": False, "aml_flag": True},
        "C014": {"blacklist": False, "court_default": True, "aml_flag": False},
        "C017": {"blacklist": True, "court_default": False, "aml_flag": False},
        "C019": {"blacklist": False, "court_default": False, "aml_flag": True},
    }

    def check_compliance(self, customer_id: str) -> Dict[str, bool]:
        """模拟合规检查，返回客户是否命中黑名单、法院失信或 AML 关注。"""
        return {
            "customer_id": customer_id,
            **self.RISK_FLAGS.get(customer_id, {"blacklist": False, "court_default": False, "aml_flag": False}),
        }
