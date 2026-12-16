"""Streamlit 通用界面组件。"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

VERDICT_TEXT = {"real": "真实", "forged": "伪造"}
VERDICT_ICON = {"real": "✅", "forged": "⚠️"}
SOURCE_TEXT = {
    "audit": "审核",
    "forensics": "取证",
    "crawl": "抓取",
    "api": "接口",
}
ROLE_TEXT = {"auditor": "审核员", "investigator": "取证人员", "admin": "系统管理员"}


def verdict_label(verdict: str | None) -> str:
    key = str(verdict or "")
    return f"{VERDICT_ICON.get(key, '')} {VERDICT_TEXT.get(key, key or '-')}".strip()


def pct(value: Any) -> str:
    try:
        return f"{float(value) * 100:.2f}%"
    except (TypeError, ValueError):
        return "-"


def short_hash(value: str | None, length: int = 12) -> str:
    text = str(value or "")
    if len(text) <= length:
        return text
    return text[:length] + "…"


def show_error(exc: Exception) -> None:
    st.error(f"操作失败：{exc}")


def show_success(message: str) -> None:
    st.success(message)


def metric_row(items: list[tuple[str, Any, str | None]]) -> None:
    columns = st.columns(len(items))
    for column, (label, value, help_text) in zip(columns, items):
        column.metric(label, value, help=help_text)


def render_sidebar_user() -> None:
    user = st.session_state.get("user") or {}
    if not user:
        return
    st.sidebar.markdown("### 当前用户")
    st.sidebar.write(f"**{user.get('display_name') or user.get('username')}**")
    st.sidebar.caption(f"账号：{user.get('username')} · 角色：{user.get('role_label') or ROLE_TEXT.get(user.get('role'), user.get('role'))}")


def records_dataframe(records: list[dict[str, Any]]) -> pd.DataFrame:
    """把检测记录列表转为展示用 DataFrame。"""
    rows = []
    for record in records:
        review_status = "已复核" if record.get("review_id") else ("待复核" if record.get("confidence", 1) < 0.85 else "-")
        rows.append(
            {
                "检测编号": record.get("detection_id"),
                "图片哈希": short_hash(record.get("image_hash")),
                "结论": verdict_label(record.get("verdict")),
                "置信度": pct(record.get("confidence")),
                "模型版本": record.get("model_version"),
                "来源": SOURCE_TEXT.get(str(record.get("source")), record.get("source")),
                "操作人": record.get("operator"),
                "复核": review_status,
                "时间": record.get("created_at"),
            }
        )
    return pd.DataFrame(rows)


def tasks_dataframe(tasks: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for task in tasks:
        rows.append(
            {
                "任务编号": task.get("task_id"),
                "状态": task.get("status"),
                "图片哈希": short_hash(task.get("image_hash")),
                "结论": verdict_label(task.get("verdict")) if task.get("verdict") else "-",
                "置信度": pct(task.get("confidence")) if task.get("confidence") is not None else "-",
                "模型版本": task.get("model_version") or "-",
                "错误信息": task.get("error") or "",
            }
        )
    return pd.DataFrame(rows)


def audit_dataframe(items: list[dict[str, Any]]) -> pd.DataFrame:
    rows = [
        {
            "日志编号": item.get("log_id"),
            "操作人": item.get("operator"),
            "动作": item.get("action"),
            "对象": item.get("target"),
            "结果": item.get("result"),
            "时间": item.get("created_at"),
        }
        for item in items
    ]
    return pd.DataFrame(rows)
