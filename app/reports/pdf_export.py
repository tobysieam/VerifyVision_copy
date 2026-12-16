"""检测报告 PDF 排版与导出（reportlab，中文字体自动回退）。"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app.errors import ValidationError

_CJK_FONT_NAME: str | None = None

_FONT_CANDIDATES: tuple[str, ...] = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
)


def register_cjk_font() -> str:
    """注册可用的中文字体，优先 Noto Sans CJK，失败时回退到内置 CID 字体。"""
    global _CJK_FONT_NAME
    if _CJK_FONT_NAME:
        return _CJK_FONT_NAME
    for candidate in _FONT_CANDIDATES:
        path = Path(candidate)
        if not path.exists():
            continue
        try:
            pdfmetrics.registerFont(TTFont("VerifyVisionCJK", str(path), subfontIndex=2))
            _CJK_FONT_NAME = "VerifyVisionCJK"
            return _CJK_FONT_NAME
        except Exception:
            try:
                pdfmetrics.registerFont(TTFont("VerifyVisionCJK", str(path)))
                _CJK_FONT_NAME = "VerifyVisionCJK"
                return _CJK_FONT_NAME
            except Exception:
                continue
    font_name = "STSong-Light"
    try:
        pdfmetrics.registerFont(UnicodeCIDFont(font_name))
        _CJK_FONT_NAME = font_name
    except Exception as exc:  # pragma: no cover - 依赖 reportlab 内置字体
        raise ValidationError(f"无法注册中文字体: {exc}", error_code="pdf_font_error") from exc
    return _CJK_FONT_NAME


def _fmt(value: Any, default: str = "-") -> str:
    if value is None or value == "":
        return default
    return str(value)


def _percent(value: Any) -> str:
    try:
        return f"{float(value) * 100:.2f}%"
    except (TypeError, ValueError):
        return "-"


def _wrap_hash(text: str, width: int = 32) -> str:
    return "<br/>".join(text[index:index + width] for index in range(0, len(text), width))


class _TableFactory:
    def __init__(self, font_name: str) -> None:
        self.font_name = font_name
        self.body_style = ParagraphStyle(
            "vv_body",
            fontName=font_name,
            fontSize=9,
            leading=13,
            wordWrap="CJK",
        )
        self.small_style = ParagraphStyle(
            "vv_small",
            fontName=font_name,
            fontSize=8,
            leading=11,
            wordWrap="CJK",
        )
        self.header_style = ParagraphStyle(
            "vv_header",
            fontName=font_name,
            fontSize=9.5,
            leading=13,
            textColor=colors.HexColor("#1f2d3d"),
        )

    def build(self, rows: list[list[Any]], col_widths: list[float], *, header: bool = False) -> Table:
        converted = []
        for row_index, row in enumerate(rows):
            style = self.header_style if (header and row_index == 0) else self.body_style
            converted.append([Paragraph(_fmt(cell) if not isinstance(cell, str) else cell, style) for cell in row])
        table = Table(converted, colWidths=col_widths, repeatRows=1 if header else 0)
        commands = [
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#c8d0d8")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#edf2f7")),
        ]
        if not header:
            commands = [cmd for cmd in commands if cmd[0] != "BACKGROUND"]
        table.setStyle(TableStyle(commands))
        return table


def build_pdf_bytes(payload: dict[str, Any]) -> bytes:
    """根据报告字典生成 PDF 字节流。"""
    if not isinstance(payload, dict) or not payload.get("report_no"):
        raise ValidationError("报告内容缺少 report_no", error_code="report_payload_invalid")
    font_name = register_cjk_font()
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "vv_title",
        parent=styles["Title"],
        fontName=font_name,
        fontSize=18,
        leading=26,
        alignment=1,
        textColor=colors.HexColor("#12263a"),
        spaceAfter=6,
    )
    subtitle_style = ParagraphStyle(
        "vv_subtitle",
        fontName=font_name,
        fontSize=10,
        leading=15,
        alignment=1,
        textColor=colors.HexColor("#4a5568"),
    )
    heading_style = ParagraphStyle(
        "vv_heading",
        fontName=font_name,
        fontSize=12,
        leading=18,
        spaceBefore=10,
        spaceAfter=5,
        textColor=colors.HexColor("#1a365d"),
    )
    body_style = ParagraphStyle(
        "vv_body_text",
        fontName=font_name,
        fontSize=9.5,
        leading=14,
        wordWrap="CJK",
    )
    factory = _TableFactory(font_name)
    image_info = payload.get("image") or {}
    detection = payload.get("detection") or {}
    review = payload.get("review")
    integrity = payload.get("integrity") or {}
    generator = payload.get("generator") or {}

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title=str(payload.get("title") or "检测报告"),
        author=str(generator.get("name") or "VerifyVision"),
    )
    elements: list[Any] = []
    elements.append(Paragraph(_fmt(payload.get("title"), "图像伪造检测报告"), title_style))
    elements.append(Paragraph(f"报告编号：{_fmt(payload.get('report_no'))}　生成时间：{_fmt(payload.get('generated_at'))}", subtitle_style))
    elements.append(Spacer(1, 8))

    elements.append(Paragraph("一、报告基本信息", heading_style))
    rows = [
        ["项目", "内容"],
        ["报告编号", _fmt(payload.get("report_no"))],
        ["生成时间", _fmt(payload.get("generated_at"))],
        ["生成系统", _fmt(generator.get("name")) + " " + _fmt(generator.get("version"), "")],
        ["发起操作人", _fmt(payload.get("operator"))],
    ]
    elements.append(factory.build(rows, [45 * mm, 125 * mm], header=True))
    elements.append(Spacer(1, 6))

    elements.append(Paragraph("二、待检图片信息", heading_style))
    rows = [
        ["项目", "内容"],
        ["图片 SHA-256", _wrap_hash(_fmt(image_info.get("image_hash")))],
        ["图片尺寸", f"{_fmt(image_info.get('width'))} × {_fmt(image_info.get('height'))} 像素"],
        ["图片来源", _fmt(image_info.get("source"))],
        ["所属案件", _fmt(image_info.get("case_id"), "未关联")],
        ["入库时间", _fmt(image_info.get("created_at"))],
    ]
    elements.append(factory.build(rows, [45 * mm, 125 * mm], header=True))
    elements.append(Spacer(1, 6))

    verdict_label = _fmt(detection.get("verdict_label"), _fmt(detection.get("verdict")))
    elements.append(Paragraph("三、检测结论", heading_style))
    rows = [
        ["项目", "内容"],
        ["检测记录编号", _fmt(detection.get("detection_id"))],
        ["真伪结论", verdict_label],
        ["置信度", _percent(detection.get("confidence"))],
        ["伪造概率", _percent(detection.get("forged_probability"))],
        ["模型版本", _fmt(detection.get("model_version"))],
        ["骨干网络", _fmt(detection.get("backbone"))],
        ["检测时间", _fmt(detection.get("created_at"))],
    ]
    elements.append(factory.build(rows, [45 * mm, 125 * mm], header=True))
    elements.append(Spacer(1, 6))

    elements.append(Paragraph("四、人工复核信息", heading_style))
    if review:
        rows = [
            ["项目", "内容"],
            ["复核人", _fmt(review.get("reviewer"))],
            ["最终判定", _fmt(review.get("final_verdict"))],
            ["复核备注", _fmt(review.get("note"), "无")],
            ["复核时间", _fmt(review.get("updated_at") or review.get("reviewed_at"))],
        ]
        elements.append(factory.build(rows, [45 * mm, 125 * mm], header=True))
    else:
        elements.append(Paragraph("本检测结果未经过人工复核。", body_style))
    elements.append(Spacer(1, 6))

    elements.append(Paragraph("五、报告完整性校验", heading_style))
    integrity_hash = _fmt(integrity.get("content_hash"))
    rows = [
        ["项目", "内容"],
        ["摘要算法", _fmt(integrity.get("algorithm"), "SHA-256")],
        ["规范化方式", _fmt(integrity.get("canonicalization"), "json-sorted-compact-utf8")],
        ["内容哈希", _wrap_hash(integrity_hash)],
    ]
    elements.append(factory.build(rows, [45 * mm, 125 * mm], header=True))
    elements.append(Spacer(1, 4))
    elements.append(
        Paragraph(
            "校验说明：对报告 JSON 中去除 integrity 字段后的内容按 UTF-8 编码、键名排序、紧凑分隔序列化，"
            "计算 SHA-256 摘要；该摘要与报告元数据中的 content_hash 及本页展示的哈希一致。",
            body_style,
        )
    )
    elements.append(Spacer(1, 8))
    elements.append(
        Paragraph(
            "声明：本报告由 VerifyVision 图像伪造检测系统自动生成，检测结论基于深度学习模型输出，"
            "仅供内容审核与取证参考，最终认定可结合人工复核意见。",
            body_style,
        )
    )

    def _draw_footer(canvas: Any, document: Any) -> None:
        canvas.saveState()
        canvas.setFont(font_name, 8)
        canvas.setFillColor(colors.HexColor("#718096"))
        canvas.drawString(18 * mm, 10 * mm, f"VerifyVision 检测报告 · {payload.get('report_no')}")
        canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"第 {document.page} 页")
        canvas.restoreState()

    doc.build(elements, onFirstPage=_draw_footer, onLaterPages=_draw_footer)
    return buffer.getvalue()


def write_pdf_file(path: Path | str, payload: dict[str, Any]) -> Path:
    """生成 PDF 并写入本地文件。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    tmp_path.write_bytes(build_pdf_bytes(payload))
    tmp_path.replace(target)
    return target
