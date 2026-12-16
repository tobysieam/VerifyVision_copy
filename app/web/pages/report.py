"""报告页：生成检测报告、查看内容、校验哈希与导出 PDF/JSON。"""

from __future__ import annotations

import streamlit as st

from app.web import components, state
from app.web.api_client import ApiError


def render() -> None:
    st.subheader("检测报告")
    st.caption("为检测记录生成报告，支持完整性哈希校验与 PDF/JSON 导出。")
    api = state.get_client()

    col_create, col_list = st.columns([1, 1])
    with col_create:
        st.markdown("#### 生成新报告")
        detection_id = st.number_input("检测记录编号", min_value=1, step=1, value=1)
        report_title = st.text_input("报告标题（可选）", placeholder="默认：图像伪造检测报告")
        if st.button("生成报告", type="primary", use_container_width=True):
            try:
                created = api.create_report(int(detection_id), report_title.strip() or None)
                st.session_state["active_report_id"] = int(created["report_id"])
                st.success("报告已生成" if created.get("created") else "该检测记录已存在报告，已打开")
                st.rerun()
            except ApiError as exc:
                st.error(f"生成报告失败：{exc.message}")
            except Exception as exc:  # pragma: no cover
                st.error(f"生成报告失败：{exc}")

    with col_list:
        st.markdown("#### 报告列表")
        try:
            reports_payload = api.list_reports()
            reports = reports_payload.get("items", [])
        except Exception as exc:
            reports = []
            st.warning(f"读取报告列表失败：{exc}")
        if reports:
            report_map = {int(item["report_id"]): item for item in reports}
            options = list(report_map.keys())
            active_id = st.session_state.get("active_report_id")
            index = options.index(active_id) if active_id in options else 0
            selected = st.selectbox(
                "选择报告",
                options=options,
                index=index,
                format_func=lambda rid: f"{report_map[rid]['report_no']} · 检测#{report_map[rid]['detection_id']} · {components.VERDICT_TEXT.get(report_map[rid].get('verdict'), '')}",
            )
            if selected is not None:
                st.session_state["active_report_id"] = int(selected)
        else:
            st.info("暂无报告，请先在左侧输入检测记录编号生成报告。")

    report_id = st.session_state.get("active_report_id")
    if not report_id:
        return
    try:
        detail = api.get_report(int(report_id))
    except ApiError as exc:
        st.error(f"读取报告失败：{exc.message}")
        return
    except Exception as exc:  # pragma: no cover
        st.error(f"读取报告失败：{exc}")
        return

    report = detail.get("report") or {}
    payload = detail.get("payload") or {}
    verification = detail.get("verification") or {}
    detection = payload.get("detection") or {}
    image = payload.get("image") or {}
    review = payload.get("review")

    st.divider()
    st.markdown(f"#### 报告 {report.get('report_no')}")
    components.metric_row(
        [
            ("报告编号", report.get("report_no") or "-", None),
            ("真伪结论", components.verdict_label(detection.get("verdict")), None),
            ("置信度", components.pct(detection.get("confidence")), None),
            ("完整性校验", "通过" if verification.get("valid") else "异常", None),
            ("内容哈希", components.short_hash(report.get("content_hash"), 16), report.get("content_hash")),
        ]
    )

    info_columns = st.columns(2)
    with info_columns[0]:
        st.markdown("**图片信息**")
        st.write(f"- SHA-256：`{image.get('image_hash')}`")
        st.write(f"- 尺寸：{image.get('width')} × {image.get('height')}")
        st.write(f"- 来源：{components.SOURCE_TEXT.get(str(image.get('source')), image.get('source'))}")
        st.write(f"- 案件编号：{image.get('case_id') or '未关联'}")
    with info_columns[1]:
        st.markdown("**检测与复核**")
        st.write(f"- 检测编号：{detection.get('detection_id')}")
        st.write(f"- 模型版本：{detection.get('model_version')}（{detection.get('backbone')}）")
        st.write(f"- 伪造概率：{components.pct(detection.get('forged_probability'))}")
        if review:
            st.write(f"- 复核：{components.verdict_label(review.get('final_verdict'))}，复核人 {review.get('reviewer')}，备注：{review.get('note') or '无'}")
        else:
            st.write("- 复核：无人工复核记录")

    with st.expander("查看报告 JSON 内容"):
        st.json(payload)

    action_columns = st.columns(3)
    with action_columns[0]:
        if st.button("校验完整性哈希", use_container_width=True):
            try:
                result = api.verify_report(int(report_id))
                if result.get("valid"):
                    st.success(f"校验通过：{result.get('computed_hash')}")
                else:
                    st.error(f"校验失败：computed={result.get('computed_hash')}")
            except ApiError as exc:
                st.error(f"校验失败：{exc.message}")
    with action_columns[1]:
        if st.button("生成 PDF 与 JSON 导出文件", use_container_width=True):
            try:
                pdf_bytes = api.export_report(int(report_id), "pdf")
                json_bytes = api.export_report(int(report_id), "json")
                st.session_state[f"report_files_{report_id}"] = {
                    "pdf": pdf_bytes,
                    "json": json_bytes,
                    "report_no": report.get("report_no") or f"report_{report_id}",
                    "content_hash": report.get("content_hash"),
                }
                st.success("导出文件已生成")
            except ApiError as exc:
                st.error(f"导出失败：{exc.message}")
            except Exception as exc:  # pragma: no cover
                st.error(f"导出失败：{exc}")

    files = st.session_state.get(f"report_files_{report_id}")
    if files:
        download_columns = st.columns(2)
        with download_columns[0]:
            st.download_button(
                "下载 PDF 报告",
                data=files["pdf"],
                file_name=f"{files['report_no']}.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        with download_columns[1]:
            st.download_button(
                "下载 JSON 报告",
                data=files["json"],
                file_name=f"{files['report_no']}.json",
                mime="application/json",
                use_container_width=True,
            )
        st.caption(f"导出文件的 SHA-256 内容哈希：`{files.get('content_hash')}`")
