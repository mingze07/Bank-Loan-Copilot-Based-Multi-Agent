from __future__ import annotations


import os
import traceback
import time
import logging
from celery import Celery

""" 异步审批架构 1.0.0版本不加，后续迭代时加入人工审批异步编排"""

from bank_loan_copilot_python.supervisor_app.services.config import get_redis_url
from bank_loan_copilot_python.supervisor_app.services.persistence import (
    load_context,
    save_context,
    acquire_lock,
    release_lock,
    lock_backend_available,
    push_manual_review,
)
from bank_loan_copilot_python.supervisor_app.orchestrator.agent_orchestrator import AgentOrchestrator

# 指标相关
from prometheus_client import Counter, Histogram, start_http_server


def get_orchestrator():
    engine = os.getenv("AGENT_ENGINE", "").lower()
    if engine == "langgraph":
        from bank_loan_copilot_python.supervisor_app.orchestrator.langgraph_orchestrator import LangGraphAgentOrchestrator

        return LangGraphAgentOrchestrator()
    if engine == "langchain" or os.getenv("AGENT_USE_LANGCHAIN", "false").lower() == "true":
        from bank_loan_copilot_python.supervisor_app.orchestrator.langchain_orchestrator import LangChainAgentOrchestrator

        return LangChainAgentOrchestrator()
    return AgentOrchestrator()

# 通过环境变量配置 Celery；开发环境未配置 Redis 时使用内存 broker，生产环境由 Settings 强制要求 REDIS_URL。
_REDIS_URL = get_redis_url()
_BROKER_URL = _REDIS_URL or "memory://"
_BACKEND_URL = _REDIS_URL or "cache+memory://"
celery_app = Celery("bank_loan_copilot", broker=_BROKER_URL, backend=_BACKEND_URL)


# Prometheus 导出端口
_PROM_PORT = int(os.getenv("PROMETHEUS_PORT", "8000"))

# 定义 Prometheus 指标
_TASK_PROCESSED = Counter("supervisor_tasks_processed_total", "Total supervisor tasks processed", ["status"])
_TASK_LOCKED = Counter("supervisor_tasks_locked_total", "Total supervisor tasks that were locked")
_TASK_DURATION = Histogram("supervisor_task_duration_seconds", "Duration of supervisor tasks in seconds")


def _start_metrics_server():
    try:
        # 启动一个简单的 Prometheus HTTP 服务，用于导出指标
        start_http_server(_PROM_PORT)
    except Exception:
        pass


# 在模块导入时尝试启动指标服务（尽量不影响主流程）
try:
    _start_metrics_server()
except Exception:
    pass


class SupervisorTask(celery_app.Task):
    """自定义 Celery Task 基类，用于在任务失败时执行额外处理（例如推送人工复核）。"""

    def on_failure(self, exc, task_id, args, kwargs, einfo):
        try:
            reason = str(exc)
            details = {"traceback": str(einfo)}
            # 将失败任务推到人工复核队列，供人工介入
            push_manual_review(task_id, reason, details)
            try:
                _TASK_PROCESSED.labels(status="manual_review").inc()
            except Exception:
                pass
            logging.exception("任务失败并推送人工复核：%s", task_id)
        except Exception:
            logging.exception("处理任务失败钩子时出错：%s", task_id)
        return super().on_failure(exc, task_id, args, kwargs, einfo)


from celery.exceptions import MaxRetriesExceededError
import httpx
import redis as _redis_lib
from pydantic import ValidationError

# configure retries
MAX_RETRIES = int(os.getenv("SUPERVISOR_MAX_RETRIES", "5"))


@celery_app.task(bind=True, base=SupervisorTask, name="supervisor.process_task", acks_late=True)
def process_task(self, task_id: str) -> dict:
    """Celery 任务：加载 `TaskContext`，执行 orchestrator，并持久化进度。

    使用 Redis 锁避免并发处理；针对不同异常类型应用不同的重试策略或转人工复核。
    """
    lock = None
    start = time.time()
    try:
        ctx = load_context(task_id)
        if ctx is None:
            _TASK_PROCESSED.labels(status="not_found").inc()
            return {"error": "task_not_found", "task_id": task_id}

        # Acquire lock to avoid concurrent processing
        lock = acquire_lock(task_id, timeout=60)
        if lock is None and lock_backend_available():
            _TASK_LOCKED.inc()
            _TASK_PROCESSED.labels(status="locked").inc()
            return {"status": "locked", "task_id": task_id}

        orchestrator = get_orchestrator()
        orchestrator.run(ctx)
        _TASK_PROCESSED.labels(status="completed").inc()
        return {"status": "completed", "task_id": task_id}
    except Exception as exc:
        # Differential retry handling
        tb = traceback.format_exc()
        # Data validation errors -> send to manual review immediately
        if isinstance(exc, (ValidationError, ValueError)):
            try:
                push_manual_review(task_id, reason=str(exc), details={"traceback": tb})
            except Exception:
                pass
            _TASK_PROCESSED.labels(status="manual_review").inc()
            return {"status": "manual_review", "task_id": task_id}

        # Network/transient errors -> retry with exponential backoff
        transient_exceptions = (
            httpx.RequestError,
            _redis_lib.exceptions.ConnectionError,
            ConnectionError,
            TimeoutError,
            OSError,
        )

        if isinstance(exc, transient_exceptions):
            retries = getattr(self.request, "retries", 0) or 0
            countdown = min(60, 2 ** retries)
            try:
                self.retry(exc=exc, countdown=countdown, max_retries=MAX_RETRIES)
            except MaxRetriesExceededError:
                # move to manual review after exhausting retries
                try:
                    push_manual_review(task_id, reason=f"retries_exhausted: {exc}", details={"traceback": tb})
                except Exception:
                    pass
                _TASK_PROCESSED.labels(status="manual_review").inc()
                raise

        # Other exceptions -> push to manual review and fail
        try:
            push_manual_review(task_id, reason=str(exc), details={"traceback": tb})
        except Exception:
            pass
        _TASK_PROCESSED.labels(status="manual_review").inc()
        raise
    finally:
        elapsed = time.time() - start
        try:
            _TASK_DURATION.observe(elapsed)
        except Exception:
            pass
        if lock:
            release_lock(lock)


def dispatch_process_task(task_id: str):
    """Dispatch task processing through Celery.

    Redis and a running Celery worker are required. The application fails fast
    during startup when Redis is missing or unreachable.
    """
    return process_task.delay(task_id)
