from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from bank_loan_copilot_python.supervisor_app.controllers.supervisor import router as supervisor_router
from bank_loan_copilot_python.knowledge_app.controllers.knowledge import router as knowledge_router
from bank_loan_copilot_python.loan_app.controllers.loan import router as loan_router
from bank_loan_copilot_python.risk_app.controllers.risk import router as risk_router
from bank_loan_copilot_python.mcp_gateway.controllers.mcp import router as mcp_router
from bank_loan_copilot_python.common.audit import write_audit_event
from bank_loan_copilot_python.common.responses import error_response
from bank_loan_copilot_python.common.security import security_and_audit_middleware
from bank_loan_copilot_python.supervisor_app.services.config import get_settings

settings = get_settings()
frontend_dir = Path(__file__).resolve().parents[1] / "frontend"

app = FastAPI(
    title=settings.app_name,
    description="基于多 Agent 的银行信贷智能审批系统",
    version=settings.app_version,
    author="mingze",
)

app.middleware("http")(security_and_audit_middleware)


def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", "") or request.headers.get("x-request-id", "")


def _health_payload():
    return {
        "status": "ok",
        "service": settings.app_name,
        "version": settings.app_version,
        "environment": settings.environment,
    }


@app.get("/health", include_in_schema=False)
def health():
    return _health_payload()


@app.get(f"{settings.api_prefix}/health", tags=["system"])
def api_health():
    return _health_payload()


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    detail = exc.detail
    if isinstance(detail, dict):
        code = str(detail.get("code") or ("HTTP_ERROR" if exc.status_code < 500 else "INTERNAL_ERROR"))
        message = str(detail.get("message") or detail)
    else:
        code = "HTTP_ERROR" if exc.status_code < 500 else "INTERNAL_ERROR"
        message = str(detail)
    return JSONResponse(
        status_code=exc.status_code,
        content=error_response(
            code=code,
            message=message,
            request_id=_request_id(request),
        ),
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content=error_response(
            code="VALIDATION_ERROR",
            message="Request validation failed.",
            request_id=_request_id(request),
            details=exc.errors(),
        ),
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    write_audit_event({
        "event": "unhandled_exception",
        "path": request.url.path,
        "method": request.method,
        "request_id": _request_id(request),
        "exception_type": type(exc).__name__,
    })
    return JSONResponse(
        status_code=500,
        content=error_response(
            code="INTERNAL_ERROR",
            message="Internal server error.",
            request_id=_request_id(request),
        ),
    )


routers = [supervisor_router, knowledge_router, loan_router, risk_router, mcp_router]

for router in routers:
    app.include_router(router)
    app.include_router(router, prefix=settings.api_prefix)

if frontend_dir.exists():
    app.mount("/app", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")
