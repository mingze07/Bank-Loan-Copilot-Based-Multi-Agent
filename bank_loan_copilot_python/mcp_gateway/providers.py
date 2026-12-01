from __future__ import annotations

from abc import ABC, abstractmethod
import time
from typing import Any, Dict, List

import httpx
from pydantic import BaseModel, Field, ValidationError

from bank_loan_copilot_python.loan_app.tool_clients.customer_client import CustomerToolClient
from bank_loan_copilot_python.loan_app.tool_clients.product_client import ProductToolClient
from bank_loan_copilot_python.supervisor_app.services.config import get_settings


class CustomerPayload(BaseModel):
    customer_id: str
    phone: str = ""
    name: str = ""
    age: int = 0
    income: float = 0
    credit_score: int = Field(default=0, ge=0)
    existing_loan_amount: float = 0
    max_loan: float = 0
    loan_purpose: str = ""
    deposit_amount: float = 0
    has_overdue: bool = False
    has_dishonest_record: bool = False
    has_executed_record: bool = False
    has_illegal_record: bool = False
    job_type: str = ""
    work_years: int = 0


class ProductPayload(BaseModel):
    product_id: str = ""
    name: str
    type: str
    rate: float
    term: int
    max_amount: float
    description: str = ""


class CreditPayload(BaseModel):
    customer_id: str
    credit_score: int = Field(default=0, ge=0)
    max_loan: float = 0
    credit_history_years: int = 0


class CompliancePayload(BaseModel):
    customer_id: str
    blacklist: bool = False
    court_default: bool = False
    aml_flag: bool = False


def _validated_dict(model: type[BaseModel], payload: Dict[str, Any]) -> Dict[str, Any]:
    try:
        return model(**payload).model_dump()
    except ValidationError as exc:
        raise ValueError(f"Invalid provider response for {model.__name__}: {exc}") from exc


def _validated_list(model: type[BaseModel], payloads: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [_validated_dict(model, payload) for payload in payloads]


class ToolProvider(ABC):
    @abstractmethod
    def get_customer(self, customer_id: str) -> Dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def get_products(self, product_type: str) -> List[Dict[str, Any]]:
        raise NotImplementedError

    @abstractmethod
    def get_credit(self, customer_id: str) -> Dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def get_compliance(self, customer_id: str) -> Dict[str, Any]:
        raise NotImplementedError


class MockToolProvider(ToolProvider):
    COMPLIANCE_FLAGS = {
        "C007": {"blacklist": False, "court_default": False, "aml_flag": True},
        "C014": {"blacklist": False, "court_default": True, "aml_flag": False},
        "C017": {"blacklist": True, "court_default": False, "aml_flag": False},
        "C019": {"blacklist": False, "court_default": False, "aml_flag": True},
    }

    def __init__(self):
        self.customer_client = CustomerToolClient()
        self.product_client = ProductToolClient()

    def get_customer(self, customer_id: str) -> Dict[str, Any]:
        return _validated_dict(CustomerPayload, self.customer_client.query_customer(customer_id))

    def get_products(self, product_type: str) -> List[Dict[str, Any]]:
        products = self.product_client.query_products(product_type)
        return _validated_list(ProductPayload, products or self.product_client.query_products(""))

    def get_credit(self, customer_id: str) -> Dict[str, Any]:
        customer = self.get_customer(customer_id)
        return _validated_dict(CreditPayload, {
            "customer_id": customer_id,
            "credit_score": customer.get("credit_score", 0),
            "max_loan": customer.get("max_loan", 0),
            "credit_history_years": max(0, min(20, customer.get("age", 0) - 22)),
        })

    def get_compliance(self, customer_id: str) -> Dict[str, Any]:
        return _validated_dict(CompliancePayload, {
            "customer_id": customer_id,
            **self.COMPLIANCE_FLAGS.get(customer_id, {"blacklist": False, "court_default": False, "aml_flag": False}),
        })


class HttpToolProvider(ToolProvider):
    def __init__(
        self,
        base_url: str,
        timeout_seconds: float = 5.0,
        api_key: str | None = None,
        retries: int = 2,
    ):
        if not base_url:
            raise RuntimeError("TOOL_PROVIDER_BASE_URL is required for http tool provider.")
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.api_key = api_key
        self.retries = max(0, retries)
        self.client = httpx.Client(timeout=self.timeout_seconds)

    def _get(self, path: str, params: Dict[str, Any]) -> Any:
        headers = {"X-API-Key": self.api_key} if self.api_key else None
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                response = self.client.get(
                    f"{self.base_url}{path}",
                    params=params,
                    headers=headers,
                )
                if response.status_code >= 500 and attempt < self.retries:
                    time.sleep(0.1 * (2 ** attempt))
                    continue
                response.raise_for_status()
                return response.json()
            except httpx.RequestError as exc:
                last_error = exc
                if attempt >= self.retries:
                    break
                time.sleep(0.1 * (2 ** attempt))
        if last_error:
            raise last_error
        raise RuntimeError(f"HTTP tool provider request failed: {path}")

    def get_customer(self, customer_id: str) -> Dict[str, Any]:
        return _validated_dict(CustomerPayload, self._get("/customer", {"customer_id": customer_id}))

    def get_products(self, product_type: str) -> List[Dict[str, Any]]:
        result = self._get("/products", {"product_type": product_type})
        products = result if isinstance(result, list) else result.get("items", [])
        return _validated_list(ProductPayload, products)

    def get_credit(self, customer_id: str) -> Dict[str, Any]:
        return _validated_dict(CreditPayload, self._get("/credit", {"customer_id": customer_id}))

    def get_compliance(self, customer_id: str) -> Dict[str, Any]:
        return _validated_dict(CompliancePayload, self._get("/compliance", {"customer_id": customer_id}))


def get_tool_provider() -> ToolProvider:
    settings = get_settings()
    provider = settings.tool_provider.lower()
    if provider in {"mock", "provider"}:
        return MockToolProvider()
    if provider == "http":
        return HttpToolProvider(
            settings.tool_provider_base_url or "",
            settings.tool_provider_timeout_seconds,
            settings.tool_provider_api_key,
            settings.tool_provider_retries,
        )
    raise RuntimeError(f"Unsupported TOOL_PROVIDER: {settings.tool_provider}")
