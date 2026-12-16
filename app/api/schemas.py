"""FastAPI 请求体模型。"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class RegisterRequest(BaseModel):
    username: str = Field(min_length=3, max_length=32)
    password: str = Field(min_length=8, max_length=128)
    role: str = Field(default="auditor", description="auditor 或 investigator")
    display_name: str = Field(default="", max_length=64)


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=32)
    password: str = Field(min_length=1, max_length=128)


class DetectRequest(BaseModel):
    image_hash: str = Field(min_length=16, max_length=64, description="已入库图片的 SHA-256")
    source: str = Field(default="api")
    case_id: int | None = None


class BatchDetectRequest(BaseModel):
    image_hashes: list[str] = Field(min_length=1, max_length=1000)


class ReviewSubmitRequest(BaseModel):
    final_verdict: str = Field(description="real 或 forged")
    note: str = Field(default="", max_length=500)


class ReportCreateRequest(BaseModel):
    detection_id: int = Field(ge=1)
    title: str | None = Field(default=None, max_length=120)


class ConfigUpdateRequest(BaseModel):
    """管理员/审核员配置更新请求，支持规范字段名与常用别名。"""

    model_config = ConfigDict(extra="forbid")

    confidence_threshold: float | None = None
    threshold: float | None = None
    active_model_version: str | None = None
    model_version: str | None = None
    max_batch_size: int | None = None
    detection_budget: int | None = None

    def to_changes(self) -> dict[str, Any]:
        changes: dict[str, Any] = {}
        if self.confidence_threshold is not None:
            changes["confidence_threshold"] = self.confidence_threshold
        elif self.threshold is not None:
            changes["confidence_threshold"] = self.threshold
        if self.active_model_version is not None:
            changes["active_model_version"] = self.active_model_version
        elif self.model_version is not None:
            changes["active_model_version"] = self.model_version
        if self.max_batch_size is not None:
            changes["max_batch_size"] = self.max_batch_size
        elif self.detection_budget is not None:
            changes["max_batch_size"] = self.detection_budget
        return changes


class UserRoleUpdateRequest(BaseModel):
    role: str = Field(description="auditor / investigator / admin")


class UserActiveUpdateRequest(BaseModel):
    is_active: bool


class ResetPasswordRequest(BaseModel):
    new_password: str | None = Field(default=None, min_length=8, max_length=128)


class CaseCreateRequest(BaseModel):
    case_no: str = Field(min_length=1, max_length=64)
    title: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=500)
