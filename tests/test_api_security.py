import os
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _load_app(auth_enabled=False, api_key=None, api_keys=None):
    os.environ["AUTH_ENABLED"] = "true" if auth_enabled else "false"
    if api_key:
        os.environ["API_KEY"] = api_key
    else:
        os.environ.pop("API_KEY", None)
    if api_keys:
        os.environ["API_KEYS"] = api_keys
    else:
        os.environ.pop("API_KEYS", None)

    from bank_loan_copilot_python.supervisor_app.services.config import get_settings

    get_settings.cache_clear()
    from bank_loan_copilot_python.main import app

    return app


def test_api_v1_health_without_auth():
    app = _load_app(auth_enabled=False)
    client = TestClient(app)

    response = client.post("/api/v1/knowledge/query", json={"question": "经营贷"})

    assert response.status_code == 200
    assert response.json()["hits"]


def test_health_is_auth_exempt():
    app = _load_app(auth_enabled=True, api_key="test-secret")
    client = TestClient(app)

    response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.headers["X-Request-ID"]


def test_auth_enabled_rejects_missing_or_bad_key():
    app = _load_app(auth_enabled=True, api_key="test-secret")
    client = TestClient(app)

    missing = client.post("/api/v1/knowledge/query", json={"question": "经营贷"})
    bad = client.post("/api/v1/knowledge/query", headers={"X-API-Key": "bad"}, json={"question": "经营贷"})

    assert missing.status_code == 401
    assert bad.status_code == 401
    assert missing.json()["success"] is False
    assert missing.json()["error"]["code"] == "UNAUTHORIZED"


def test_auth_enabled_accepts_valid_key():
    app = _load_app(auth_enabled=True, api_key="test-secret")
    client = TestClient(app)

    response = client.post("/api/v1/knowledge/query", headers={"X-API-Key": "test-secret"}, json={"question": "经营贷"})

    assert response.status_code == 200


def test_auth_enabled_accepts_multi_key():
    app = _load_app(auth_enabled=True, api_keys="loan-api:test-secret:read,write;risk-api:other-secret:read")
    client = TestClient(app)

    response = client.post("/api/v1/knowledge/query", headers={"Authorization": "Bearer test-secret"}, json={"question": "经营贷"})

    assert response.status_code == 200
    assert response.headers["X-Request-ID"]


def test_auth_enabled_rejects_missing_scope():
    app = _load_app(auth_enabled=True, api_keys="knowledge-reader:test-secret:read")
    client = TestClient(app)

    response = client.post(
        "/api/v1/loan/recommend",
        headers={"X-API-Key": "test-secret"},
        json={
            "customer_id": "C001",
            "loan_amount": 100000,
            "loan_purpose": "经营周转",
            "product_type": "经营贷",
            "credit_info": {},
        },
    )

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "FORBIDDEN"
