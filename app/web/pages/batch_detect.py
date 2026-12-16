"""批量检测页：上传图片、批量入库并提交检测任务。"""

from __future__ import annotations

import time

import streamlit as st

from app.data_utils.importer import SOURCE_LABELS
from app.web import components, state
from app.web.api_client import ApiError


def render() -> None:
    st.subheader("批量检测")
    st.caption("上传一张或多张图片，系统将自动完成 SHA-256 判重入库、预处理与真伪检测。")
    api = state.get_client()

    case_options: dict[int, str] = {0: "不关联案件"}
    try:
        cases_payload = api.list_cases()
        for case in cases_payload.get("items", []):
            case_options[int(case["case_id"])] = f"{case['case_no']} - {case['title']}"
    except Exception:
        pass

    uploaded = st.file_uploader(
        "选择待检图片",
        type=["jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff"],
        accept_multiple_files=True,
        help="支持同时选择多张图片，单张不超过 20 MB",
    )
    col_source, col_case = st.columns(2)
    with col_source:
        source = st.selectbox(
            "图片来源",
            options=list(SOURCE_LABELS.keys()),
            format_func=lambda key: SOURCE_LABELS.get(key, key),
            index=0,
        )
    with col_case:
        case_id = st.selectbox(
            "关联案件（可选）",
            options=list(case_options.keys()),
            format_func=lambda key: case_options[key],
        )

    if st.button("开始导入并检测", type="primary", disabled=not uploaded, use_container_width=True):
        with st.spinner("正在导入图片并提交检测任务…"):
            payloads: list[tuple[str, bytes]] = []
            for index, upload in enumerate(uploaded or []):
                name = getattr(upload, "name", None) or f"upload_{index}.jpg"
                data = upload.getvalue() if hasattr(upload, "getvalue") else upload.read()
                payloads.append((name, data))
            try:
                import_result = api.import_images(payloads, source=source, case_id=int(case_id) or None)
                hashes: list[str] = []
                for item in import_result.get("items", []):
                    image_hash = item.get("image_hash")
                    if item.get("status") in ("imported", "duplicate") and image_hash and image_hash not in hashes:
                        hashes.append(image_hash)
                tasks: list[dict] = []
                if hashes:
                    batch = api.submit_batch(hashes)
                    deadline = time.time() + 90
                    for task_info in batch.get("tasks", []):
                        task_id = task_info["task_id"]
                        task = api.get_task(task_id)
                        while task.get("status") not in ("succeeded", "failed") and time.time() < deadline:
                            time.sleep(0.25)
                            task = api.get_task(task_id)
                        tasks.append(task)
                st.session_state["last_batch_summary"] = import_result
                st.session_state["last_batch_tasks"] = tasks
                st.rerun()
            except ApiError as exc:
                st.error(f"批量检测失败：{exc.message}")
            except Exception as exc:  # pragma: no cover
                st.error(f"批量检测失败：{exc}")

    summary = st.session_state.get("last_batch_summary")
    if summary:
        st.markdown("#### 最近一次批量检测")
        components.metric_row(
            [
                ("提交文件数", summary.get("total", 0), None),
                ("新入库", summary.get("imported", 0), None),
                ("重复跳过", summary.get("duplicated", 0), None),
                ("导入失败", summary.get("failed", 0), None),
                ("忽略文件", summary.get("skipped", 0), None),
            ]
        )
        failed_items = [item for item in summary.get("items", []) if item.get("status") == "failed"]
        if failed_items:
            with st.expander(f"导入失败明细（{len(failed_items)}）"):
                for item in failed_items:
                    st.write(f"- `{item.get('name')}`：{item.get('message')}")
        tasks = st.session_state.get("last_batch_tasks") or []
        if tasks:
            succeeded = sum(1 for task in tasks if task.get("status") == "succeeded")
            forged = sum(1 for task in tasks if task.get("verdict") == "forged")
            components.metric_row(
                [
                    ("检测任务数", len(tasks), None),
                    ("检测成功", succeeded, None),
                    ("检测失败", len(tasks) - succeeded, None),
                    ("判定伪造", forged, None),
                ]
            )
            st.dataframe(components.tasks_dataframe(tasks), use_container_width=True, hide_index=True)
            st.info("检测结果与低置信度复核可在「检测结果」页查看，报告可在「报告」页生成与导出。")
