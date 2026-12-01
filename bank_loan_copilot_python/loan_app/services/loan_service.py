from typing import Dict, Any, List
import os
from bank_loan_copilot_python.loan_app.models.customer_model import CustomerInfo
from bank_loan_copilot_python.loan_app.tool_clients.customer_client import CustomerToolClient
from bank_loan_copilot_python.loan_app.tool_clients.product_client import ProductToolClient
from bank_loan_copilot_python.loan_app.tool_clients.calculator_client import CalculatorToolClient
from bank_loan_copilot_python.loan_app.models.recommendation_model import LoanRecommendation
from bank_loan_copilot_python.loan_app.services.product_recommendation_engine import ProductRecommendationEngine
from bank_loan_copilot_python.mcp_gateway.services.mcp_service import McpService
from bank_loan_copilot_python.mcp_gateway.services.response_adapter import normalize_loan_response
from bank_loan_copilot_python.common.pydantic_compat import model_to_dict

# 该服务可在本地调用工具客户端，也可以通过 MCP 网关调用工具（试点）

class LoanService:
    def __init__(self):
        self.customer_client = CustomerToolClient()
        self.product_client = ProductToolClient()
        self.calculator_client = CalculatorToolClient()
        self.recommendation_engine = ProductRecommendationEngine()
        self.use_mcp = os.getenv("LOAN_USE_MCP", "true").lower() == "true"
        self.mcp_service = McpService() if self.use_mcp else None

    def recommend(self, request_or_context) -> Dict[str, Any]:
        """根据请求或上下文执行贷款推荐流程。"""
        if hasattr(request_or_context, 'request_data'):
            application = request_or_context.request_data
        else:
            application = request_or_context

        customer = self._merge_application_profile(self._load_customer(application.customer_id), application)
        profile = self._customer_dict_to_profile(customer, application)
        drafts = self.recommendation_engine.recommend(profile, application.product_type or "", requested_amount=float(application.loan_amount or 0))
        recommendation = self._build_recommendation_from_drafts(application, customer, drafts)

        if self.use_mcp and self.mcp_service:
            calc = self.mcp_service.invoke_tool(
                "calculator",
                {
                    "amount": recommendation["recommended_plan"].get("recommended_amount", application.loan_amount),
                    "rate": recommendation["recommended_plan"].get("rate", 0.07),
                    "term": recommendation["recommended_plan"].get("term", 12),
                },
            )
            recommendation["recommended_plan"]["monthly_payment"] = calc.get("monthly_payment") if isinstance(calc, dict) else recommendation["recommended_plan"].get("monthly_payment")

        return recommendation

    def _load_customer(self, customer_id: str) -> Dict[str, Any]:
        if self.use_mcp and self.mcp_service:
            return self.mcp_service.invoke_tool("customer", {"phone": customer_id})
        return self.customer_client.query_customer_by_phone(customer_id)

    def _load_products(self, application: Any) -> List[Dict[str, Any]]:
        if self.use_mcp and self.mcp_service:
            product = self.mcp_service.invoke_tool("loan", {"request": model_to_dict(application)})
            candidates = product.get("candidates") if isinstance(product, dict) else None
            if isinstance(candidates, list) and candidates:
                return [normalize_loan_response(item) for item in candidates]
            return [normalize_loan_response(product)]
        return self.product_client.query_products(application.product_type)

    def _customer_dict_to_profile(self, customer: Dict[str, Any], application: Any) -> CustomerInfo:
        credit_info = getattr(application, "credit_info", {}) or {}
        return CustomerInfo(
            customer_id=str(customer.get("customer_id") or application.customer_id or ""),
            phone=str(customer.get("phone") or application.customer_id or ""),
            name=str(customer.get("name") or application.customer_name or "未知客户"),
            age=int(customer.get("age") or 0),
            income=float(customer.get("income") or credit_info.get("monthly_income") or 0),
            credit_score=int(customer.get("credit_score") or credit_info.get("score") or credit_info.get("credit_score") or 0),
            existing_loan_amount=float(customer.get("existing_loan_amount") or credit_info.get("existing_debt") or 0),
            max_loan=float(customer.get("max_loan") or credit_info.get("max_loan") or 0),
            loan_purpose=str(customer.get("loan_purpose") or getattr(application, "loan_purpose", "") or ""),
            deposit_amount=float(customer.get("deposit_amount") or credit_info.get("deposit_amount") or 0),
            has_overdue=bool(customer.get("has_overdue") or False),
            has_dishonest_record=bool(customer.get("has_dishonest_record") or False),
            has_executed_record=bool(customer.get("has_executed_record") or False),
            has_illegal_record=bool(customer.get("has_illegal_record") or False),
            job_type=str(customer.get("job_type") or ""),
            work_years=int(customer.get("work_years") or 0),
            expected_amount=float(customer.get("expected_amount") or getattr(application, "loan_amount", 0) or 0),
            expected_term=int(customer.get("expected_term") or 0),
        )

    def _build_recommendation_from_drafts(self, application: Any, customer: Dict[str, Any], drafts: List[Any]) -> Dict[str, Any]:
        if not drafts:
            default_plan = {
                "product_id": "L000",
                "product_name": "默认贷款产品",
                "recommended_amount": 0.0,
                "rate": 0.07,
                "term": 12,
                "monthly_payment": 0.0,
                "explanation": "当前暂无满足条件的贷款产品。",
                "product_description": "",
                "customer_summary": f"客户 {customer.get('name')}，年龄 {customer.get('age')}，月收入 {customer.get('income')} 元，信用分 {customer.get('credit_score')}，已有贷款 {customer.get('existing_loan_amount')} 元。",
            }
            return {"customer_info": customer, "recommended_plan": default_plan, "candidate_plans": [], "rejection_reasons": []}

        selected = drafts[0]
        recommended_plan = {
            "product_id": selected.productCode,
            "product_name": selected.productName,
            "recommended_amount": selected.recommendedAmount,
            "rate": selected.annualRate,
            "term": selected.termMonths,
            "monthly_payment": selected.monthlyPayment,
            "explanation": selected.matchReason,
            "product_description": selected.productDescription,
            "customer_summary": f"客户 {customer.get('name')}，年龄 {customer.get('age')}，月收入 {customer.get('income')} 元，信用分 {customer.get('credit_score')}，已有贷款 {customer.get('existing_loan_amount')} 元。",
            "amount_calculation_basis": selected.amountCalculationBasis,
        }
        return {
            "customer_info": customer,
            "recommended_plan": recommended_plan,
            "candidate_plans": [
                {
                    "product_id": item.productCode,
                    "product_name": item.productName,
                    "recommended_amount": item.recommendedAmount,
                    "rate": item.annualRate,
                    "term_months": item.termMonths,
                    "monthly_payment": item.monthlyPayment,
                    "score": round(item.score, 4),
                    "eligible": True,
                    "rejection_reasons": [],
                    "explanation": item.matchReason,
                    "amount_calculation_basis": item.amountCalculationBasis,
                }
                for item in drafts
            ],
            "rejection_reasons": [],
        }

    def _merge_application_profile(self, customer: Dict[str, Any], application: Any) -> Dict[str, Any]:
        merged = dict(customer or {})
        credit_info = getattr(application, "credit_info", {}) or {}
        if not merged.get("name") or merged.get("name") == "未知客户":
            merged["name"] = getattr(application, "customer_name", "") or merged.get("name", "未知客户")
        if not merged.get("loan_purpose"):
            merged["loan_purpose"] = getattr(application, "loan_purpose", "")
        if not merged.get("income") and credit_info.get("monthly_income"):
            merged["income"] = float(credit_info["monthly_income"])
        if not merged.get("credit_score") and (credit_info.get("score") or credit_info.get("credit_score")):
            merged["credit_score"] = int(credit_info.get("score") or credit_info.get("credit_score"))
        if not merged.get("existing_loan_amount") and credit_info.get("existing_debt") is not None:
            merged["existing_loan_amount"] = float(credit_info.get("existing_debt") or 0)
        if not merged.get("max_loan") and credit_info.get("max_loan") is not None:
            merged["max_loan"] = float(credit_info.get("max_loan") or 0)
        if credit_info.get("deposit_amount") is not None:
            merged["deposit_amount"] = float(credit_info.get("deposit_amount") or 0)
        return merged

    def _select_product(self, application: Any, customer: Dict[str, Any], products: List[Dict[str, Any]]) -> Dict[str, Any]:
        """根据客户信用、收入和额度需求选择最优产品。"""
        ranked = self._rank_products(application, customer, products)
        return ranked[0]["product"]

    def _build_recommendation(self, application: Any, customer: Dict[str, Any], products: List[Dict[str, Any]]) -> Dict[str, Any]:
        """构建结构化推荐结果，包括方案说明和客户摘要。"""
        ranked_products = self._rank_products(application, customer, products)
        product = ranked_products[0]["product"]
        amount = min(application.loan_amount, product["max_amount"], customer.get("max_loan", application.loan_amount))
        monthly = self.calculator_client.calculate_monthly_payment(amount, product["rate"], product["term"])

        explanation = self._build_explanation(application, customer, product, amount)
        customer_summary = (
            f"客户 {customer.get('name')}，年龄 {customer.get('age')}，月收入 {customer.get('income')} 元，"
            f"信用分 {customer.get('credit_score')}，已有贷款 {customer.get('existing_loan_amount')} 元。"
        )

        recommendation = LoanRecommendation(
            product_id=product["product_id"],
            product_name=product["name"],
            recommended_amount=amount,
            rate=product["rate"],
            term_months=product["term"],
            monthly_payment=monthly,
            explanation=explanation,
            product_description=product["description"],
            customer_summary=customer_summary,
        )

        return {
            "customer_info": customer,
            "recommended_plan": model_to_dict(recommendation),
            "candidate_plans": [
                self._build_candidate_plan(application, customer, item["product"], item["score"], item["rejection_reasons"])
                for item in ranked_products
            ],
            "rejection_reasons": self._build_rejection_reasons(application, customer, ranked_products),
        }

    def _rank_products(self, application: Any, customer: Dict[str, Any], products: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not products:
            products = [{
                "product_id": "L000",
                "name": "默认贷款产品",
                "type": "通用贷",
                "rate": 0.075,
                "term": 12,
                "max_amount": 100000,
                "description": "暂无匹配产品时的默认推荐。",
            }]

        ranked = []
        for product in products:
            rejection_reasons = self._product_rejection_reasons(application, customer, product)
            score = self._score_product(application, customer, product, rejection_reasons)
            ranked.append({
                "product": product,
                "score": score,
                "rejection_reasons": rejection_reasons,
            })

        ranked.sort(key=lambda item: (-item["score"], item["product"]["rate"], abs(item["product"]["term"] - 12)))
        return ranked

    def _score_product(self, application: Any, customer: Dict[str, Any], product: Dict[str, Any], rejection_reasons: List[str]) -> float:
        score = 100.0
        if rejection_reasons:
            score -= 50.0
        if application.product_type in product["type"] or application.product_type in product["name"]:
            score += 20.0
        if application.loan_purpose and application.loan_purpose in product["description"]:
            score += 8.0
        score -= product["rate"] * 100
        score -= min(abs(product["term"] - 12) / 12, 5)
        if customer.get("credit_score", 0) >= 700 and "信用" in product["type"]:
            score += 5.0
        return score

    def _product_rejection_reasons(self, application: Any, customer: Dict[str, Any], product: Dict[str, Any]) -> List[str]:
        reasons = []
        if application.loan_amount > product["max_amount"]:
            reasons.append("申请额度超过产品最高额度。")
        if customer.get("max_loan", application.loan_amount) <= 0:
            reasons.append("客户暂无可用授信额度。")
        elif application.loan_amount > customer.get("max_loan", application.loan_amount):
            reasons.append("申请额度超过客户授信上限。")
        if application.product_type and application.product_type not in product["type"] and application.product_type not in product["name"]:
            reasons.append("产品类型与申请类型不完全匹配。")
        return reasons

    def _build_candidate_plan(
        self,
        application: Any,
        customer: Dict[str, Any],
        product: Dict[str, Any],
        score: float,
        rejection_reasons: List[str],
    ) -> Dict[str, Any]:
        amount = min(application.loan_amount, product["max_amount"], customer.get("max_loan", application.loan_amount))
        amount = max(amount, 0)
        return {
            "product_id": product["product_id"],
            "product_name": product["name"],
            "recommended_amount": amount,
            "rate": product["rate"],
            "term_months": product["term"],
            "monthly_payment": self.calculator_client.calculate_monthly_payment(amount, product["rate"], product["term"]),
            "score": round(score, 4),
            "eligible": not rejection_reasons,
            "rejection_reasons": rejection_reasons,
            "explanation": self._build_explanation(application, customer, product, amount),
        }

    def _build_rejection_reasons(self, application: Any, customer: Dict[str, Any], ranked_products: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [
            {
                "product_id": item["product"]["product_id"],
                "product_name": item["product"]["name"],
                "reasons": item["rejection_reasons"],
            }
            for item in ranked_products
            if item["rejection_reasons"]
        ]

    def _build_explanation(self, application: Any, customer: Dict[str, Any], product: Dict[str, Any], amount: float) -> str:
        """生成推荐方案解释，说明为什么选择该产品。"""
        reasons = []
        reasons.append(f"贷款金额需求为 {application.loan_amount} 元，推荐额度为 {amount} 元。")
        reasons.append(f"产品利率为 {product['rate'] * 100:.2f}% ，期限 {product['term']} 个月。")

        if application.product_type in product["type"] or application.product_type in product["name"]:
            reasons.append("产品类型匹配客户需求。")
        else:
            reasons.append("当前未命中精准类型，选择最优匹配产品。")

        if customer.get("credit_score", 0) >= 700:
            reasons.append("客户信用良好，可获得较低利率产品。")
        else:
            reasons.append("客户信用一般，推荐满足审批规则的产品。")

        if amount < application.loan_amount:
            reasons.append("因客户授信额度或产品额度限制，推荐额度低于申请金额。")

        return " ".join(reasons)
