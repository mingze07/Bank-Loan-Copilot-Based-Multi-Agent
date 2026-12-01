from __future__ import annotations
import os
import json
from datetime import datetime
from typing import Optional, Dict, Any

try:
    import redis
except ImportError:  # pragma: no cover
    redis = None

from bank_loan_copilot_python.supervisor_app.models.task_context import TaskContext
from bank_loan_copilot_python.common.pydantic_compat import (
    model_to_json,
    model_validate_json_compat,
)
from bank_loan_copilot_python.supervisor_app.services.config import get_redis_url

# 通过环境变量 REDIS_URL 配置 Redis 连接。Redis 是必需依赖，不提供本地兜底存储。
_REDIS_URL = get_redis_url()
_r = None

if redis is None:
    raise RuntimeError("redis package is required.")

try:
    _r = redis.Redis.from_url(_REDIS_URL)
    _r.ping()
except Exception as exc:
    raise RuntimeError(f"Redis connection failed for REDIS_URL={_REDIS_URL!r}.") from exc


def _store_payload(key: str, payload: bytes, expire_seconds: int) -> None:
    _r.set(key, payload, ex=expire_seconds)


def _load_payload(key: str) -> Optional[bytes]:
    raw = _r.get(key)
    if raw:
        return raw
    return None


def save_context(ctx: TaskContext, expire_seconds: int = 7 * 24 * 3600) -> None:
    """序列化并将 `TaskContext` 保存到 Redis 或本地回退存储。"""
    ctx.updated_at = datetime.utcnow()
    key = f"task:{ctx.task_id}"
    _store_payload(key, model_to_json(ctx).encode("utf-8"), expire_seconds)


def load_context(task_id: str) -> Optional[TaskContext]:
    """从 Redis 或本地回退存储加载 `TaskContext` 并解析，找不到则返回 None。"""
    key = f"task:{task_id}"
    raw = _load_payload(key)
    if not raw:
        return None
    # raw may be bytes from Redis; decode to text for model_validate_json
    return model_validate_json_compat(TaskContext, raw)


def save_session(session: Any, expire_seconds: int = 7 * 24 * 3600) -> None:
    """将对话会话保存到 Redis 或本地回退存储。"""
    session.updated_at = datetime.utcnow()
    key = f"session:{session.session_id}"
    _store_payload(key, model_to_json(session).encode("utf-8"), expire_seconds)


def load_session(session_id: str) -> Optional[Any]:
    """从 Redis 或本地回退存储加载对话会话。"""
    key = f"session:{session_id}"
    raw = _load_payload(key)
    if not raw:
        return None
    from bank_loan_copilot_python.supervisor_app.models.dialogue_context import DialogueSession

    return model_validate_json_compat(DialogueSession, raw)


def acquire_lock(task_id: str, timeout: int = 60):
    """获取基于 Redis 的任务锁。成功返回 Lock 对象，失败返回 None。"""
    if _r is None:
        return None
    lock = _r.lock(f"lock:task:{task_id}", timeout=timeout)
    acquired = lock.acquire(blocking=False)
    if not acquired:
        return None
    return lock


def lock_backend_available() -> bool:
    return True


def release_lock(lock) -> None:
    """释放之前获取的 Redis 锁（如果存在）。"""
    try:
        if lock:
            lock.release()
    except Exception:
        pass


def push_manual_review(task_id: str, reason: str, details: Optional[Dict[str, Any]] = None) -> None:
    """将任务标记为人工复核并把通知负载推入 Redis 的列表。

    该函数会更新 TaskContext（如果存在），并把 JSON 负载推入 `manual_review_queue`，供运维/审核人员消费。
    """
    payload: Dict[str, Any] = {
        "task_id": task_id,
        "reason": reason,
        "details": details or {},
        "created_at": datetime.utcnow().isoformat(),
    }
    try:
        ctx = load_context(task_id)
        if ctx:
            ctx.status = "manual_review"
            ctx.agent_results.setdefault("manual_review", {})["reason"] = reason
            if details:
                ctx.agent_results["manual_review"]["details"] = details
            save_context(ctx)
            payload["task_context_saved"] = True
    except Exception:
        #（best-effort）更新上下文，如失败则忽略
        pass

    try:
        _r.lpush("manual_review_queue", json.dumps(payload))
    except Exception:
        pass
