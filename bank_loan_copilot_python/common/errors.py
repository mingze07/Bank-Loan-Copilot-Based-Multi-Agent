from __future__ import annotations

from fastapi import HTTPException


class BusinessError(HTTPException):
    def __init__(self, status_code: int, code: str, message: str):
        super().__init__(status_code=status_code, detail={"code": code, "message": message})
        self.code = code
        self.message = message


def internal_error(message: str = "Internal server error.") -> BusinessError:
    return BusinessError(status_code=500, code="INTERNAL_ERROR", message=message)
