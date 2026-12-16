"""Streamlit 前端入口。

启动方式：
    streamlit run app/web/app.py --server.port 8501
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st  # noqa: E402

from app.web import components, state  # noqa: E402
from app.web.pages import admin, batch_detect, login, report, results  # noqa: E402


def _build_menu() -> list[tuple[str, object]]:
    menu: list[tuple[str, object]] = [
        ("批量检测", batch_detect.render),
        ("检测结果", results.render),
        ("报告", report.render),
    ]
    if any(
        state.has_permission(permission)
        for permission in ("stats:view", "audit:view", "user:manage", "config:update_threshold")
    ):
        menu.append(("后台管理", admin.render))
    return menu


def main() -> None:
    st.set_page_config(
        page_title="VerifyVision 图像伪造检测系统",
        page_icon="🔍",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    state.init_state()
    if not state.is_authenticated():
        login.render()
        return

    menu = _build_menu()
    menu_map = dict(menu)
    labels = [name for name, _ in menu]

    with st.sidebar:
        st.title("VerifyVision")
        st.caption("基于深度学习的图像伪造检测系统")
        components.render_sidebar_user()
        current = st.session_state.get("current_page")
        if current not in labels:
            current = labels[0]
        selected = st.radio("功能导航", labels, index=labels.index(current))
        st.session_state["current_page"] = selected
        st.divider()
        if st.button("退出登录", use_container_width=True):
            try:
                state.get_client().logout()
            except Exception:
                pass
            state.clear_login()
            st.rerun()

    renderer = menu_map.get(selected)
    if renderer is not None:
        renderer()


if __name__ == "__main__":
    main()
