"""检测结果页：检测记录条件查询、详情查看与人工复核。"""

from __future__ import annotations

import streamlit as st

from app.auth.models import PERM_REVIEW_SUBMIT
from app.web import components, state
from app.web.api_client import ApiError


def _load_threshold(api) -> float:
    try:
        config = api.get_config()
        return float(config["effective"]["confidence_threshold"])
    except Exception:
        return 0.85


def render() -> None:
    st.subheader("检测结果")
    api = state.get_client()
    threshold = _load_threshold(api)

    with st.expander("查询条件", expanded=True):
        columns = st.columns(4)
        verdict_choice = columns[0].selectbox("真伪结论", ["全部", "forged", "real"], index=0)
        model_version = columns[1].text_input("模型版本", placeholder="如 v1")
        keyword = columns[2].text_input("关键词", placeholder="哈希 / 任务编号 / 操作人")
        limit = columns[3].selectbox("每页条数", [20, 50, 100], index=1)
        columns_second = st.columns(3)
        low_confidence = columns_second[0].checkbox(f"仅低置信度（< {threshold:.2f}）")
        pending_review = columns_second[1].checkbox("仅待复核")
        reviewed_choice = columns_second[2].selectbox("复核状态", ["全部", "已复核", "未复核"], index=0)

    params: dict = {
        "verdict": None if verdict_choice == "全部" else verdict_choice,
        "model_version": model_version.strip() or None,
        "keyword": keyword.strip() or None,
        "low_confidence": low_confidence or None,
        "pending_review": pending_review or None,
        "reviewed": True if reviewed_choice == "已复核" else (False if reviewed_choice == "未复核" else None),
        "limit": int(limit),
        "offset": 0,
    }
    try:
        payload = api.list_records(**params)
    except ApiError as exc:
        st.error(f"查询检测记录失败：{exc.message}")
        return
    except Exception as exc:  # pragma: no cover
        st.error(f"查询检测记录失败：{exc}")
        return

    items = payload.get("items", [])
    st.caption(f"共 {payload.get('total', 0)} 条检测记录")
    if not items:
        st.info("暂无符合条件的检测记录")
        return
    st.dataframe(components.records_dataframe(items), use_container_width=True, hide_index=True)

    detection_ids = [int(item["detection_id"]) for item in items]
    selected_id = st.selectbox(
        "查看记录详情",
        options=detection_ids,
        format_func=lambda value: f"检测记录 #{value}",
    )
    if selected_id is None:
        return
    try:
        record = api.get_record(selected_id)
    except ApiError as exc:
        st.error(f"读取记录详情失败：{exc.message}")
        return

    st.markdown(f"#### 检测记录 #{selected_id}")
    components.metric_row(
        [
            ("真伪结论", components.verdict_label(record.get("verdict")), None),
            ("置信度", components.pct(record.get("confidence")), None),
            ("模型版本", record.get("model_version") or "-", None),
            ("图片尺寸", f"{record.get('width')} × {record.get('height')}", None),
            ("操作人", record.get("operator") or "-", None),
        ]
    )
    st.code(
        f"图片 SHA-256: {record.get('image_hash')}\n"
        f"任务编号: {record.get('task_id')}\n"
        f"入库来源: {record.get('source')}  检测时间: {record.get('created_at')}",
        language="text",
    )

    if record.get("review_id"):
        st.success(
            f"已人工复核：最终判定 {components.verdict_label(record.get('final_verdict'))}，"
            f"复核人 {record.get('reviewer')}，备注：{record.get('review_note') or '无'}"
        )

    confidence = float(record.get("confidence") or 0.0)
    can_review = state.has_permission(PERM_REVIEW_SUBMIT)
    if can_review and confidence < threshold:
        st.warning(f"该结果置信度 {confidence:.4f} 低于阈值 {threshold:.2f}，需要审核员人工复核。")
        with st.form(f"review_form_{selected_id}"):
            final_verdict = st.radio(
                "最终判定",
                options=["real", "forged"],
                format_func=lambda value: components.VERDICT_TEXT.get(value, value),
                horizontal=True,
                index=0 if record.get("verdict") == "real" else 1,
            )
            note = st.text_area("复核备注", max_chars=500, placeholder="填写复核依据或说明")
            submitted = st.form_submit_button("提交复核意见", type="primary")
        if submitted:
            try:
                api.submit_review(selected_id, final_verdict, note)
                st.success("复核意见已提交")
                st.rerun()
            except ApiError as exc:
                st.error(f"提交复核失败：{exc.message}")
