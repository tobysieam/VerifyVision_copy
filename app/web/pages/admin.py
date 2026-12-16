"""后台管理页：概览统计、阈值与模型配置、审计日志、用户管理与案件管理。"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.web import components, state
from app.web.api_client import ApiError


def _render_overview(api) -> None:
    try:
        data = api.get_overview(days=7)
    except Exception as exc:
        st.error(f"读取概览失败：{exc}")
        return
    overview = data.get("overview") or {}
    components.metric_row(
        [
            ("入库图片", overview.get("images", 0), None),
            ("检测总数", overview.get("detections", 0), None),
            ("判定伪造", overview.get("forged", 0), None),
            ("判定真实", overview.get("real", 0), None),
            ("待复核", overview.get("pending_review", 0), None),
            ("今日检测", overview.get("today_detections", 0), None),
        ]
    )
    components.metric_row(
        [
            ("平均置信度", components.pct(overview.get("avg_confidence")), None),
            ("伪造占比", components.pct(overview.get("forged_ratio")), None),
            ("报告数量", overview.get("reports", 0), None),
            ("审计日志", overview.get("audit_logs", 0), None),
            ("用户数量", overview.get("users", 0), None),
            ("活跃会话", overview.get("active_sessions", 0), None),
        ]
    )
    st.markdown("#### 最近 7 天检测趋势")
    daily = data.get("daily") or []
    if daily:
        frame = pd.DataFrame(daily).set_index("date")[["total", "real", "forged"]]
        frame.columns = ["检测总量", "真实", "伪造"]
        st.line_chart(frame)
    distribution = data.get("verdict_distribution") or {}
    left, right = st.columns(2)
    with left:
        st.markdown("#### 真伪结论分布")
        dist_frame = pd.DataFrame(
            [{"结论": components.VERDICT_TEXT.get(key, key), "数量": value} for key, value in distribution.items()]
        )
        st.bar_chart(dist_frame.set_index("结论"))
    with right:
        st.markdown("#### 各模型版本检测量")
        models = data.get("model_distribution") or []
        if models:
            st.dataframe(pd.DataFrame(models), use_container_width=True, hide_index=True)
        else:
            st.info("暂无模型统计")
    audit_summary = data.get("audit_summary") or []
    if audit_summary:
        st.markdown("#### 近 7 天审计动作汇总")
        st.dataframe(pd.DataFrame(audit_summary), use_container_width=True, hide_index=True)
    config = data.get("config") or {}
    st.caption(
        f"当前生效配置：置信度阈值 {config.get('confidence_threshold')} · "
        f"模型版本 {config.get('active_model_version')} · 批量检测预算 {config.get('max_batch_size')}"
    )


def _render_config(api) -> None:
    try:
        payload = api.get_config()
    except Exception as exc:
        st.error(f"读取配置失败：{exc}")
        return
    effective = payload.get("effective") or {}
    versions = payload.get("versions") or []
    is_admin = state.has_permission("user:manage") or state.current_user().get("role") == "admin"

    components.metric_row(
        [
            ("置信度阈值", effective.get("confidence_threshold"), "低于该值的结果进入人工复核"),
            ("当前模型版本", effective.get("active_model_version"), None),
            ("批量检测预算", effective.get("max_batch_size"), None),
            ("最近更新", effective.get("updated_by") or "默认配置", effective.get("updated_at")),
        ]
    )
    st.markdown("#### 修改配置")
    with st.form("config_update_form"):
        threshold = st.slider(
            "置信度阈值",
            min_value=0.50,
            max_value=0.99,
            value=float(effective.get("confidence_threshold", 0.85)),
            step=0.01,
        )
        version = effective.get("active_model_version")
        max_batch = int(effective.get("max_batch_size", 200))
        if is_admin:
            version_options = [str(item.get("version")) for item in versions]
            display = {
                str(item.get("version")): f"{item.get('version')} · {item.get('backbone_display')} · 输入 {item.get('input_size')}"
                for item in versions
            }
            if version not in version_options and version_options:
                version = version_options[0]
            version = st.selectbox(
                "模型版本",
                options=version_options,
                index=version_options.index(version) if version in version_options else 0,
                format_func=lambda value: display.get(value, value),
            )
            max_batch = st.number_input("批量检测预算（张）", min_value=1, max_value=1000, value=max_batch, step=10)
        else:
            st.caption("审核员仅可修改置信度阈值；模型版本与批量检测预算由系统管理员配置。")
        submitted = st.form_submit_button("保存配置", type="primary")
    if submitted:
        changes = {"confidence_threshold": float(threshold)}
        if is_admin:
            changes["active_model_version"] = version
            changes["max_batch_size"] = int(max_batch)
        try:
            api.update_config(changes)
            st.success("配置已更新")
            st.rerun()
        except ApiError as exc:
            st.error(f"更新配置失败：{exc.message}")
    if is_admin and st.button("恢复默认配置"):
        try:
            api.reset_config()
            st.success("已恢复配置文件默认值")
            st.rerun()
        except ApiError as exc:
            st.error(f"恢复默认配置失败：{exc.message}")
    if versions:
        st.markdown("#### 模型版本注册表")
        st.dataframe(pd.DataFrame(versions), use_container_width=True, hide_index=True)


def _render_audit(api) -> None:
    st.markdown("#### 审计日志查询")
    page = int(st.session_state.get("audit_page", 1))
    columns = st.columns(4)
    action = columns[0].text_input("操作类型", placeholder="如 auth.login", key="audit_action")
    operator = columns[1].text_input("操作人", placeholder="用户名", key="audit_operator")
    keyword = columns[2].text_input("关键词", placeholder="对象/动作关键字", key="audit_keyword")
    page_size = columns[3].selectbox("每页条数", [20, 50, 100], index=1, key="audit_page_size")
    query_columns = st.columns([1, 1, 4])
    if query_columns[0].button("查询"):
        st.session_state["audit_page"] = 1
        st.rerun()
    try:
        data = api.get_audit(
            action=action.strip() or None,
            operator=operator.strip() or None,
            keyword=keyword.strip() or None,
            page=page,
            page_size=int(page_size),
        )
    except Exception as exc:
        st.error(f"查询审计日志失败：{exc}")
        return
    items = data.get("items") or []
    total = int(data.get("total", 0))
    pages = int(data.get("pages", 0))
    st.caption(f"共 {total} 条日志，第 {page} / {max(1, pages)} 页")
    if items:
        st.dataframe(components.audit_dataframe(items), use_container_width=True, hide_index=True)
    else:
        st.info("暂无符合条件的审计日志")
    nav_columns = st.columns(4)
    if nav_columns[0].button("上一页", disabled=page <= 1):
        st.session_state["audit_page"] = max(1, page - 1)
        st.rerun()
    if nav_columns[1].button("下一页", disabled=page >= max(1, pages)):
        st.session_state["audit_page"] = page + 1
        st.rerun()


def _render_users(api) -> None:
    try:
        payload = api.list_users()
    except Exception as exc:
        st.error(f"读取用户列表失败：{exc}")
        return
    items = payload.get("items") or []
    if not items:
        st.info("暂无用户")
        return
    frame = pd.DataFrame(
        [
            {
                "用户编号": item.get("user_id"),
                "用户名": item.get("username"),
                "显示名称": item.get("display_name"),
                "角色": item.get("role_label"),
                "状态": "启用" if item.get("is_active") else "停用",
                "创建时间": item.get("created_at"),
            }
            for item in items
        ]
    )
    st.dataframe(frame, use_container_width=True, hide_index=True)
    user_map = {int(item["user_id"]): item for item in items}
    selected_id = st.selectbox(
        "选择用户",
        options=list(user_map.keys()),
        format_func=lambda uid: f"#{uid} {user_map[uid]['username']}（{user_map[uid]['role_label']}）",
    )
    if selected_id is None:
        return
    target = user_map[selected_id]
    columns = st.columns(3)
    role_options = ["auditor", "investigator", "admin"]
    with columns[0]:
        new_role = st.selectbox(
            "调整角色",
            options=role_options,
            index=role_options.index(target["role"]) if target["role"] in role_options else 0,
            format_func=lambda value: components.ROLE_TEXT.get(value, value),
            key=f"role_{selected_id}",
        )
        if st.button("保存角色", key=f"save_role_{selected_id}"):
            try:
                api.update_user_role(selected_id, new_role)
                st.success("角色已更新")
                st.rerun()
            except ApiError as exc:
                st.error(f"更新角色失败：{exc.message}")
    with columns[1]:
        active = st.checkbox("账号启用", value=bool(target.get("is_active")), key=f"active_{selected_id}")
        if st.button("保存状态", key=f"save_active_{selected_id}"):
            try:
                api.update_user_active(selected_id, active)
                st.success("账号状态已更新")
                st.rerun()
            except ApiError as exc:
                st.error(f"更新状态失败：{exc.message}")
    with columns[2]:
        st.write("重置密码")
        if st.button("生成随机密码", key=f"reset_pwd_{selected_id}"):
            try:
                result = api.reset_user_password(selected_id)
                st.success(f"新密码：{result.get('password')}（请妥善告知用户）")
            except ApiError as exc:
                st.error(f"重置密码失败：{exc.message}")


def _render_cases(api) -> None:
    try:
        payload = api.list_cases()
    except Exception as exc:
        st.error(f"读取案件列表失败：{exc}")
        return
    items = payload.get("items") or []
    if items:
        st.dataframe(pd.DataFrame(items), use_container_width=True, hide_index=True)
    else:
        st.info("暂无案件")
    st.markdown("#### 新建案件")
    with st.form("create_case_form"):
        case_no = st.text_input("案件编号", placeholder="如 CASE-2026-001")
        title = st.text_area("案件标题", placeholder="如 电商商品图审核")
        description = st.text_input("案件说明（可选）")
        submitted = st.form_submit_button("创建案件")
    if submitted:
        try:
            api.create_case(case_no.strip(), title.strip(), description.strip())
            st.success("案件已创建")
            st.rerun()
        except ApiError as exc:
            st.error(f"创建案件失败：{exc.message}")


def render() -> None:
    st.subheader("后台管理")
    api = state.get_client()
    tabs: list[tuple[str, callable]] = []
    if state.has_permission("stats:view"):
        tabs.append(("概览", _render_overview))
    if state.has_permission("config:read"):
        tabs.append(("阈值与模型配置", _render_config))
    if state.has_permission("audit:view"):
        tabs.append(("审计日志", _render_audit))
    if state.has_permission("user:manage"):
        tabs.append(("用户管理", _render_users))
    if state.has_permission("case:manage"):
        tabs.append(("案件管理", _render_cases))
    if not tabs:
        st.info("当前角色没有后台管理权限")
        return
    labels = [name for name, _ in tabs]
    selected = st.tabs(labels)
    for tab, (_, renderer) in zip(selected, tabs):
        with tab:
            renderer(api)
