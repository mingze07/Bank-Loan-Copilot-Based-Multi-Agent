from __future__ import annotations

import uuid
import time
from dataclasses import dataclass
from typing import Callable, Dict, Optional

from fastapi import Request
from fastapi.responses import JSONResponse

from bank_loan_copilot_python.common.audit import write_audit_event
from bank_loan_copilot_python.common.responses import error_response
from bank_loan_copilot_python.supervisor_app.services.config import get_settings


AUTH_EXEMPT_PATHS = {"/health", "/docs", "/redoc", "/openapi.json"}
SCOPE_RULES = [
    ("GET", "/supervisor/status/", "read"),
    ("GET", "/supervisor/result/", "read"),
    ("GET", "/supervisor/session/", "read"),
    ("POST", "/knowledge/query", "read"),
    ("POST", "/supervisor/chat", "write"),
    ("POST", "/supervisor/submit", "write"),
    ("POST", "/loan/recommend", "write"),
    ("POST", "/risk/evaluate", "write"),
    ("POST", "/mcp/", "write"),
]


@dataclass(frozen=True)
class AuthPrincipal:
    name: str
    scopes: tuple[str, ...]


def _extract_token(request: Request) -> str:
    api_key = request.headers.get("x-api-key")
    if api_key:
        return api_key
    authorization = request.headers.get("authorization", "")
    if authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return ""


def _parse_api_keys(raw: Optional[str]) -> Dict[str, AuthPrincipal]:
    principals: Dict[str, AuthPrincipal] = {}
    if not raw:
        return principals

    for item in raw.split(";"):
        item = item.strip()
        if not item:
            continue
        parts = [part.strip() for part in item.split(":", 2)]
        if len(parts) == 1:
            principals[parts[0]] = AuthPrincipal(name="service", scopes=("default",))
        elif len(parts) == 2:
            principals[parts[1]] = AuthPrincipal(name=parts[0] or "service", scopes=("default",))
        else:
            scopes = tuple(scope.strip() for scope in parts[2].split(",") if scope.strip())
            principals[parts[1]] = AuthPrincipal(name=parts[0] or "service", scopes=scopes or ("default",))
    return principals


def _resolve_principal(token: str) -> Optional[AuthPrincipal]:
    settings = get_settings()
    if settings.api_key and token == settings.api_key:
        return AuthPrincipal(name="default", scopes=("default",))
    return _parse_api_keys(settings.api_keys).get(token)


def _is_auth_exempt(path: str) -> bool:
    settings = get_settings()
    return path in AUTH_EXEMPT_PATHS or path == f"{settings.api_prefix}/health" or path.startswith("/app")


def _strip_api_prefix(path: str) -> str:
    settings = get_settings()
    prefix = settings.api_prefix.rstrip("/")
    if prefix and path.startswith(prefix + "/"):
        return path[len(prefix):]
    return path


def _required_scope(method: str, path: str) -> Optional[str]:
    normalized_path = _strip_api_prefix(path)
    for rule_method, rule_prefix, scope in SCOPE_RULES:
        if method.upper() == rule_method and normalized_path.startswith(rule_prefix):
            return scope
    return None


def _has_scope(principal: AuthPrincipal, required_scope: Optional[str]) -> bool:
    if required_scope is None:
        return True
    scopes = set(principal.scopes)
    return bool(scopes.intersection({"*", "admin", "default", required_scope}))


async def security_and_audit_middleware(request: Request, call_next: Callable):
    settings = get_settings()
    start = time.time()
    status_code = 500
    request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
    request.state.request_id = request_id
    request.state.auth_principal = None

    if settings.auth_enabled and not _is_auth_exempt(request.url.path):
        token = _extract_token(request)
        principal = _resolve_principal(token)
        if principal is None:
            status_code = 401
            write_audit_event({
                "event": "http_request",
                "method": request.method,
                "path": request.url.path,
                "status_code": status_code,
                "auth": "failed",
                "request_id": request_id,
                "client_ip": request.client.host if request.client else None,
                "duration_ms": round((time.time() - start) * 1000, 2),
            })
            return JSONResponse(
                status_code=401,
                headers={"X-Request-ID": request_id},
                content=error_response(code="UNAUTHORIZED", message="Unauthorized.", request_id=request_id),
            )
        required_scope = _required_scope(request.method, request.url.path)
        if not _has_scope(principal, required_scope):
            status_code = 403
            write_audit_event({
                "event": "http_request",
                "method": request.method,
                "path": request.url.path,
                "status_code": status_code,
                "auth": "forbidden",
                "principal": principal.name,
                "required_scope": required_scope,
                "request_id": request_id,
                "client_ip": request.client.host if request.client else None,
                "duration_ms": round((time.time() - start) * 1000, 2),
            })
            return JSONResponse(
                status_code=403,
                headers={"X-Request-ID": request_id},
                content=error_response(code="FORBIDDEN", message="Forbidden.", request_id=request_id),
            )
        request.state.auth_principal = principal

    response = await call_next(request)
    status_code = response.status_code
    response.headers["X-Request-ID"] = request_id
    principal = getattr(request.state, "auth_principal", None)
    write_audit_event({
        "event": "http_request",
        "method": request.method,
        "path": request.url.path,
        "status_code": status_code,
        "auth": "enabled" if settings.auth_enabled else "disabled",
        "principal": principal.name if principal else None,
        "scopes": list(principal.scopes) if principal else [],
        "request_id": request_id,
        "client_ip": request.client.host if request.client else None,
        "duration_ms": round((time.time() - start) * 1000, 2),
    })
    return response
