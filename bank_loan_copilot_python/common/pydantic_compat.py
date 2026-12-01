"""Compatibility helpers for Pydantic v1/v2 differences.

为了暂时兼容 Pydantic v1 和 v2 的差异，提供了一些辅助函数来处理模型的序列化和反序列化。
"""
from typing import Any, Type


def model_to_dict(obj: Any) -> dict:
    if obj is None:
        return {}
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "dict"):
        return obj.dict()
    # fallback: try to convert via __dict__
    return getattr(obj, "__dict__", {}) or {}


def model_to_json(obj: Any) -> str:
    if obj is None:
        return "{}"
    if hasattr(obj, "model_dump_json"):
        return obj.model_dump_json()
    if hasattr(obj, "json"):
        return obj.json()
    try:
        import json

        return json.dumps(model_to_dict(obj), ensure_ascii=False)
    except Exception:
        return "{}"


def model_validate_json_compat(model_cls: Type[Any], raw: Any):
    """Parse JSON payload into model instance using v2 API when available.

    `raw` may be bytes or str.
    """
    text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw
    if hasattr(model_cls, "model_validate_json"):
        return model_cls.model_validate_json(text)
    if hasattr(model_cls, "parse_raw"):
        return model_cls.parse_raw(text)
    # As a last resort, try to construct from dict
    try:
        import json

        data = json.loads(text)
        if hasattr(model_cls, "model_validate"):
            return model_cls.model_validate(data)
        if hasattr(model_cls, "parse_obj"):
            return model_cls.parse_obj(data)
        return model_cls(**data)
    except Exception:
        raise
