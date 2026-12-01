class CalculatorToolClient:
    def calculate_monthly_payment(self, amount: float, rate: float, term: int) -> float:
        """计算贷款月供，采用等额本息公式。"""
        monthly_rate = rate / 12
        if term <= 0:
            raise ValueError("贷款期数必须大于 0")
        return round(amount * monthly_rate / (1 - (1 + monthly_rate) ** -term), 2)
