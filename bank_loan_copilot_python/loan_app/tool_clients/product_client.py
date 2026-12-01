from __future__ import annotations

from typing import Dict, List

from bank_loan_copilot_python.common.pydantic_compat import model_to_dict
from bank_loan_copilot_python.loan_app.services.product_catalog_service import ProductCatalogService


class ProductToolClient:
    def __init__(self):
        self.catalog_service = ProductCatalogService()

    def query_products(self, product_type: str) -> List[Dict[str, object]]:
        """根据产品类型或名称返回匹配产品配置，兼容旧的产品查询入口。"""
        products = self.catalog_service.get_products()
        if product_type:
            products = [
                product
                for product in products
                if product_type in product.productType or product_type in product.productName or product_type in product.productCode
            ]
        return [self._to_legacy_dict(product) for product in products]

    def _to_legacy_dict(self, product) -> Dict[str, object]:
        data = model_to_dict(product)
        data.update(
            {
                "product_id": product.productCode,
                "name": product.productName,
                "type": product.legacyType or product.productType,
                "rate": product.legacyRate,
                "term": product.legacyTerm,
                "max_amount": product.amountCap,
                "description": product.description,
            }
        )
        return data

