"""登录页：用户登录与注册。"""

from __future__ import annotations

import streamlit as st

from app.web import state
from app.web.api_client import ApiError


def render() -> None:
    st.title("VerifyVision 图像伪造检测系统")
    st.caption("基于深度学习的图像伪造检测系统 · 请先登录")
    api = state.get_client()

    login_tab, register_tab = st.tabs(["登录", "注册"])

    with login_tab:
        with st.form("login_form"):
            username = st.text_input("用户名", key="login_username", placeholder="请输入用户名")
            password = st.text_input("密码", type="password", key="login_password", placeholder="请输入密码")
            submitted = st.form_submit_button("登录", type="primary", use_container_width=True)
        if submitted:
            if not username.strip() or not password:
                st.warning("请输入用户名与密码")
            else:
                try:
                    payload = api.login(username.strip(), password)
                    state.set_login(payload)
                    st.rerun()
                except ApiError as exc:
                    st.error(f"登录失败：{exc.message}")
                except Exception as exc:  # pragma: no cover - 界面兜底
                    st.error(f"登录失败：{exc}")

    with register_tab:
        with st.form("register_form"):
            new_username = st.text_input("用户名", key="reg_username", placeholder="字母开头，3-32 位字母数字下划线")
            new_password = st.text_input("密码", type="password", key="reg_password", placeholder="至少 8 位，包含字母与数字")
            confirm_password = st.text_input("确认密码", type="password", key="reg_confirm")
            role_label = st.selectbox("角色", ["审核员", "取证人员"], index=0)
            display_name = st.text_input("显示名称", key="reg_display", placeholder="可选")
            register_submitted = st.form_submit_button("注册", use_container_width=True)
        if register_submitted:
            role = "auditor" if role_label == "审核员" else "investigator"
            if new_password != confirm_password:
                st.warning("两次输入的密码不一致")
            elif len(new_password) < 8 or not any(ch.isdigit() for ch in new_password) or not any(ch.isalpha() for ch in new_password):
                st.warning("密码至少 8 位，且必须同时包含字母与数字")
            else:
                try:
                    api.register(new_username.strip(), new_password, role=role, display_name=display_name.strip())
                    st.success("注册成功，请切换到登录页登录。")
                except ApiError as exc:
                    st.error(f"注册失败：{exc.message}")
                except Exception as exc:  # pragma: no cover
                    st.error(f"注册失败：{exc}")

    with st.expander("演示账号说明"):
        st.markdown(
            "- 系统管理员：`admin` / `Admin@123456`\n"
            "- 审核员：`auditor` / `Auditor@123456`\n"
            "- 取证人员：`investigator` / `Investigator@123456`\n\n"
            "以上为 `scripts/init_db.py` 初始化生成的默认演示账号，实际部署请及时修改密码。"
        )
