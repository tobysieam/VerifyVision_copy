"""Streamlit 前端 HTTP 客户端，封装 FastAPI 接口调用。"""

from __future__ import annotations

from typing import Any, Literal

import requests


class ApiError(Exception):
    """接口调用异常，携带状态码与错误码。"""

    def __init__(self, message: str, *, status_code: int = 0, error_code: str = "request_failed") -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code


class ApiClient:
    """VerifyVision 后端接口客户端。"""

    def __init__(self, base_url: str, token: str | None = None, *, timeout: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = float(timeout)

    # ---------- 基础请求 ----------
    def _headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def _handle_response(self, response: requests.Response) -> Any:
        if response.ok:
            content_type = response.headers.get("Content-Type", "")
            if "application/json" in content_type:
                return response.json()
            return response.content
        message = f"请求失败（HTTP {response.status_code}）"
        error_code = "http_error"
        try:
            payload = response.json()
            if isinstance(payload, dict):
                error = payload.get("error") or {}
                message = str(error.get("message") or payload.get("detail") or message)
                error_code = str(error.get("code") or error_code)
        except ValueError:
            pass
        raise ApiError(message, status_code=response.status_code, error_code=error_code)

    def request(self, method: str, path: str, **kwargs: Any) -> Any:
        url = f"{self.base_url}{path}"
        headers = self._headers()
        headers.update(kwargs.pop("headers", {}) or {})
        try:
            response = requests.request(method, url, headers=headers, timeout=self.timeout, **kwargs)
        except requests.RequestException as exc:
            raise ApiError(f"无法连接后端服务：{exc}", status_code=0, error_code="connection_error") from exc
        return self._handle_response(response)

    # ---------- 认证 ----------
    def health(self) -> dict:
        return self.request("GET", "/api/health")

    def login(self, username: str, password: str) -> dict:
        return self.request("POST", "/api/auth/login", json={"username": username, "password": password})

    def register(self, username: str, password: str, role: str = "auditor", display_name: str = "") -> dict:
        return self.request(
            "POST",
            "/api/auth/register",
            json={"username": username, "password": password, "role": role, "display_name": display_name},
        )

    def logout(self) -> dict:
        return self.request("POST", "/api/auth/logout")

    def me(self) -> dict:
        return self.request("GET", "/api/auth/me")

    # ---------- 图片入库与案件 ----------
    def import_images(
        self,
        files: list[tuple[str, bytes]],
        *,
        source: str = "audit",
        case_id: int | None = None,
    ) -> dict:
        multipart = [
            ("files", (filename, data, "application/octet-stream")) for filename, data in files
        ]
        data: dict[str, Any] = {"source": source}
        if case_id is not None:
            data["case_id"] = str(case_id)
        return self.request("POST", "/api/images/import", files=multipart, data=data)

    def list_images(self, *, limit: int = 100, offset: int = 0, keyword: str | None = None) -> dict:
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if keyword:
            params["keyword"] = keyword
        return self.request("GET", "/api/images", params=params)

    def list_cases(self) -> dict:
        return self.request("GET", "/api/cases")

    def create_case(self, case_no: str, title: str, description: str = "") -> dict:
        return self.request(
            "POST",
            "/api/cases",
            json={"case_no": case_no, "title": title, "description": description},
        )

    # ---------- 检测 ----------
    def submit_detection(self, image_hash: str) -> dict:
        return self.request("POST", "/api/detect", json={"image_hash": image_hash})

    def submit_batch(self, image_hashes: list[str]) -> dict:
        return self.request("POST", "/api/detect/batch", json={"image_hashes": image_hashes})

    def get_task(self, task_id: str) -> dict:
        return self.request("GET", f"/api/detect/{task_id}")

    # ---------- 记录与复核 ----------
    def list_records(self, **params: Any) -> dict:
        cleaned = {key: value for key, value in params.items() if value is not None and value != ""}
        return self.request("GET", "/api/records", params=cleaned)

    def get_record(self, detection_id: int) -> dict:
        return self.request("GET", f"/api/records/{detection_id}")

    def list_pending_reviews(self) -> dict:
        return self.request("GET", "/api/reviews/pending")

    def list_low_confidence(self, include_reviewed: bool = True) -> dict:
        return self.request("GET", "/api/reviews/low-confidence", params={"include_reviewed": include_reviewed})

    def submit_review(self, detection_id: int, final_verdict: str, note: str = "") -> dict:
        return self.request(
            "POST",
            f"/api/reviews/{detection_id}",
            json={"final_verdict": final_verdict, "note": note},
        )

    # ---------- 报告 ----------
    def list_reports(self) -> dict:
        return self.request("GET", "/api/reports")

    def create_report(self, detection_id: int, title: str | None = None) -> dict:
        payload: dict[str, Any] = {"detection_id": detection_id}
        if title:
            payload["title"] = title
        return self.request("POST", "/api/reports", json=payload)

    def get_report(self, report_id: int) -> dict:
        return self.request("GET", f"/api/reports/{report_id}", params={"format": "detail"})

    def export_report(self, report_id: int, fmt: Literal["json", "pdf"]) -> bytes:
        content = self.request("GET", f"/api/reports/{report_id}", params={"format": fmt})
        if isinstance(content, bytes):
            return content
        return str(content).encode("utf-8")

    def verify_report(self, report_id: int, expected_hash: str | None = None) -> dict:
        params = {"expected_hash": expected_hash} if expected_hash else None
        return self.request("GET", f"/api/reports/{report_id}/verify", params=params)

    # ---------- 管理 ----------
    def get_config(self) -> dict:
        return self.request("GET", "/api/admin/config")

    def update_config(self, changes: dict[str, Any]) -> dict:
        return self.request("PUT", "/api/admin/config", json=changes)

    def reset_config(self) -> dict:
        return self.request("POST", "/api/admin/config/reset")

    def get_audit(self, **params: Any) -> dict:
        cleaned = {key: value for key, value in params.items() if value is not None and value != ""}
        return self.request("GET", "/api/admin/audit", params=cleaned)

    def get_overview(self, days: int = 7) -> dict:
        return self.request("GET", "/api/admin/overview", params={"days": days})

    def list_users(self) -> dict:
        return self.request("GET", "/api/admin/users")

    def update_user_role(self, user_id: int, role: str) -> dict:
        return self.request("PUT", f"/api/admin/users/{user_id}/role", json={"role": role})

    def update_user_active(self, user_id: int, is_active: bool) -> dict:
        return self.request("PUT", f"/api/admin/users/{user_id}/active", json={"is_active": is_active})

    def reset_user_password(self, user_id: int, new_password: str | None = None) -> dict:
        payload: dict[str, Any] = {}
        if new_password:
            payload["new_password"] = new_password
        return self.request("POST", f"/api/admin/users/{user_id}/reset-password", json=payload)
