"""Streamlit 登录态与会话状态管理。"""

from __future__ import annotations

from typing import Any

import streamlit as st

from app.web.api_client import ApiClient

DEFAULT_BASE_URL = "http://127.0.0.1:8000"


def get_base_url() -> str:
    """读取后端地址：环境变量优先，其次配置文件。"""
    import os

    env_url = os.environ.get("VERIFYVISION_API_URL")
    if env_url:
        return env_url.rstrip("/")
    try:
        from app.config import get_settings

        return get_settings().api_base_url
    except Exception:
        return DEFAULT_BASE_URL


def init_state() -> None:
    """初始化 session_state 字段。"""
    defaults = {
        "token": None,
        "user": None,
        "permissions": [],
        "current_page": "批量检测",
        "last_batch_tasks": [],
        "last_batch_summary": None,
        "active_report_id": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def set_login(payload: dict[str, Any]) -> None:
    st.session_state["token"] = payload.get("token")
    user = payload.get("user") or {}
    st.session_state["user"] = user
    st.session_state["permissions"] = list(user.get("permissions") or [])


def clear_login() -> None:
    st.session_state["token"] = None
    st.session_state["user"] = None
    st.session_state["permissions"] = []
    st.session_state["current_page"] = "批量检测"
    st.session_state["last_batch_tasks"] = []
    st.session_state["last_batch_summary"] = None
    st.session_state["active_report_id"] = None


def is_authenticated() -> bool:
    return bool(st.session_state.get("token"))


def current_user() -> dict[str, Any]:
    return st.session_state.get("user") or {}


def current_permissions() -> list[str]:
    return list(st.session_state.get("permissions") or [])


def has_permission(permission: str) -> bool:
    return permission in current_permissions()


def get_client() -> ApiClient:
    """构造携带当前令牌的 API 客户端。"""
    return ApiClient(get_base_url(), token=st.session_state.get("token"))
