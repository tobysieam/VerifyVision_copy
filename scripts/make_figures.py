#!/usr/bin/env python3
"""根据真实实验数据生成《专业综合拓展报告》所需图表。

输出目录默认 docs/figures，生成内容全部来自 runs/experiments_summary.json、
各实验 runs/<run_name>/history.json 与最优模型在测试集上的真实预测结果。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from sklearn.metrics import confusion_matrix, roc_curve  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.training.evaluator import collect_split_predictions  # noqa: E402

CJK_FONT_CANDIDATES = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
)


def setup_font() -> None:
    from matplotlib import font_manager

    for candidate in CJK_FONT_CANDIDATES:
        if Path(candidate).exists():
            font_manager.fontManager.addfont(candidate)
            break
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.bbox"] = "tight"


def load_summary(runs_dir: Path) -> dict[str, Any]:
    path = runs_dir / "experiments_summary.json"
    if not path.exists():
        raise SystemExit(f"未找到实验汇总文件: {path}，请先运行 scripts/run_experiments.py")
    return json.loads(path.read_text(encoding="utf-8"))


def find_best_entry(summary: dict[str, Any]) -> dict[str, Any]:
    best = summary.get("best", {})
    backbone = best.get("backbone")
    img_size = int(best.get("img_size") or 256)
    for section in ("E1", "E2"):
        for entry in summary.get(section, []):
            if (
                entry.get("backbone") == backbone
                and int(entry.get("img_size") or 0) == img_size
                and entry.get("augmentation") == "full"
            ):
                return entry
    for section in ("E1", "E2"):
        if summary.get(section):
            return max(summary[section], key=lambda item: float((item.get("test") or {}).get("f1") or 0))
    raise SystemExit("实验汇总中没有可用结果")


def draw_box(ax, x, y, width, height, text, facecolor="#edf2f7", edgecolor="#2b6cb0", fontsize=9):
    box = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        linewidth=1.2,
        edgecolor=edgecolor,
        facecolor=facecolor,
    )
    ax.add_patch(box)
    ax.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=fontsize, color="#1a202c")
    return box


def draw_arrow(ax, start, end, color="#4a5568", text: str | None = None, label_offset: tuple[float, float] = (0.0, 0.015)):
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=10,
        linewidth=1.1,
        color=color,
        shrinkA=2,
        shrinkB=2,
    )
    ax.add_patch(arrow)
    if text:
        mid_x = (start[0] + end[0]) / 2 + label_offset[0]
        mid_y = (start[1] + end[1]) / 2 + label_offset[1]
        ax.text(mid_x, mid_y, text, ha="center", va="bottom", fontsize=7.5, color="#4a5568")


def figure_architecture(output: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    layers = [
        ("表现层", "Streamlit 五页面：登录页 · 批量检测页 · 检测结果页 · 报告页 · 后台管理页", "#e6f6ff"),
        ("接口层", "FastAPI REST（I1-I6）· JWT 风格签名令牌鉴权 · 线程池任务队列 · 统一异常处理", "#e8f8ef"),
        ("业务层", "用户权限 F1 · 图片入库 F2 · 检测任务 F4/F5 · 人工复核 F7 · 配置 F8 · 报告 F6 · 审计 F9", "#fff8e1"),
        ("算法层", "preprocess 预处理流水线 · EfficientNet-B0/ResNet18/Xception 骨干 · 训练/评估/对比实验", "#f3e8ff"),
        ("存储层", "SQLite（10 张表）· 本地图片文件 · 模型权重 checkpoints/ · 报告 JSON/PDF · 审计日志", "#ffe8e8"),
    ]
    top = 0.94
    height = 0.13
    gap = 0.035
    for index, (name, detail, color) in enumerate(layers):
        y = top - index * (height + gap) - height
        draw_box(ax, 0.04, y, 0.16, height, name, facecolor=color, fontsize=11)
        draw_box(ax, 0.23, y, 0.73, height, detail, facecolor="#ffffff", edgecolor="#a0aec0", fontsize=9)
        if index < len(layers) - 1:
            center_x = 0.12
            draw_arrow(ax, (center_x, y), (center_x, y - gap), color="#2b6cb0")
    ax.text(0.5, 0.985, "VerifyVision 系统五层架构与实现模块", ha="center", va="top", fontsize=14, fontweight="bold")
    path = output / "fig1_architecture.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def figure_database(output: Path) -> Path:
    fig, ax = plt.subplots(figsize=(11, 7.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.08)
    ax.axis("off")
    boxes = {
        "user 用户表": (0.02, 0.70, 0.22, 0.17, "user_id PK\nusername UNIQUE\npassword_hash / role\nis_active"),
        "session 会话表": (0.02, 0.37, 0.22, 0.17, "token_hash PK\nuser_id FK → user\nexpires_at / revoked_at"),
        "case_record 案件表": (0.02, 0.05, 0.22, 0.17, "case_id PK\ncase_no UNIQUE\nstatus / created_by"),
        "image 图片表": (0.35, 0.56, 0.26, 0.20, "image_hash PK (SHA-256)\nfile_path / width / height\nsource / case_id FK\ncreated_at"),
        "detection 检测表": (0.35, 0.20, 0.26, 0.22, "detection_id PK\nimage_hash FK → image\nverdict / confidence\nmodel_version / created_at"),
        "task 任务表": (0.70, 0.60, 0.28, 0.19, "task_id PK (T+16hex)\nimage_hash FK · detection_id FK\noperator / status / error"),
        "review 复核表": (0.70, 0.34, 0.28, 0.16, "review_id PK\ndetection_id FK UNIQUE\nreviewer / final_verdict / note"),
        "report 报告表": (0.70, 0.06, 0.28, 0.16, "report_id PK\ndetection_id FK UNIQUE\nreport_no / content_hash"),
        "audit 审计表": (0.35, 0.84, 0.26, 0.13, "log_id PK\noperator · action · target\nresult · created_at"),
    }
    for title, (x, y, w, h, detail) in boxes.items():
        draw_box(ax, x, y, w, h, f"{title}\n{detail}", facecolor="#f7fafc", edgecolor="#2b6cb0", fontsize=8.0)
    draw_arrow(ax, (0.24, 0.78), (0.35, 0.68), text="1:N 关联")
    draw_arrow(ax, (0.24, 0.44), (0.35, 0.62), text="登录会话", label_offset=(-0.02, 0.02))
    draw_arrow(ax, (0.61, 0.70), (0.70, 0.70), text="1:N")
    draw_arrow(ax, (0.48, 0.56), (0.48, 0.42), text="1:N (image_hash)")
    draw_arrow(ax, (0.61, 0.31), (0.70, 0.40), text="1:1 复核", label_offset=(0.02, 0.03))
    draw_arrow(ax, (0.61, 0.26), (0.70, 0.14), text="1:1 报告", label_offset=(-0.05, -0.04))
    draw_arrow(ax, (0.24, 0.14), (0.35, 0.60), text="归案", label_offset=(-0.02, 0.0))
    ax.text(0.5, 1.06, "SQLite 数据表关系（10 张表）", ha="center", va="top", fontsize=14, fontweight="bold")
    path = output / "fig2_database.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def figure_e1(summary: dict[str, Any], output: Path) -> Path:
    rows = summary.get("E1", [])
    if not rows:
        raise SystemExit("缺少 E1 实验数据")
    labels = [row.get("backbone_display") or row.get("backbone") for row in rows]
    acc = [float(row["test"]["accuracy"]) for row in rows]
    f1 = [float(row["test"]["f1"]) for row in rows]
    auc = [float(row["test"]["auc"] or 0) for row in rows]
    latency = [float(row.get("latency_ms_median") or 0) for row in rows]
    x = np.arange(len(labels))
    width = 0.26
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
    ax1.bar(x - width, acc, width, label="Accuracy", color="#3182ce")
    ax1.bar(x, f1, width, label="F1", color="#38a169")
    ax1.bar(x + width, auc, width, label="AUC", color="#d69e2e")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 1.08)
    ax1.set_ylabel("测试集指标")
    ax1.set_title("E1 三种骨干网络测试集指标对比")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    for idx in range(len(labels)):
        ax1.text(x[idx] - width, acc[idx] + 0.015, f"{acc[idx]:.3f}", ha="center", fontsize=7.5)
        ax1.text(x[idx], f1[idx] + 0.015, f"{f1[idx]:.3f}", ha="center", fontsize=7.5)
        ax1.text(x[idx] + width, auc[idx] + 0.015, f"{auc[idx]:.3f}", ha="center", fontsize=7.5)
    ax1.legend(loc="lower right", fontsize=8)
    ax2.barh(x, latency, color="#805ad5")
    ax2.set_yticks(x)
    ax2.set_yticklabels(labels)
    ax2.invert_yaxis()
    ax2.set_xlabel("单图模型时延 (ms)")
    ax2.set_title("E1 CPU 推理时延（4 线程）")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    for idx, value in enumerate(latency):
        ax2.text(value + max(latency) * 0.02, idx, f"{value:.1f} ms", va="center", fontsize=8)
    path = output / "fig3_e1_backbones.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def figure_training_curve(runs_dir: Path, best_entry: dict[str, Any], output: Path) -> Path:
    history_path = runs_dir / best_entry["run_name"] / "history.json"
    if not history_path.exists():
        raise SystemExit(f"缺少训练历史: {history_path}")
    history = json.loads(history_path.read_text(encoding="utf-8"))
    epochs = [entry["epoch"] for entry in history]
    train_loss = [entry["train"]["loss"] for entry in history]
    val_loss = [entry["val"]["loss"] for entry in history]
    train_acc = [entry["train"]["accuracy"] for entry in history]
    val_acc = [entry["val"]["accuracy"] for entry in history]
    fig, ax1 = plt.subplots(figsize=(8.2, 4.4))
    ax1.plot(epochs, train_loss, "o-", markersize=3, label="训练损失", color="#3182ce")
    ax1.plot(epochs, val_loss, "s-", markersize=3, label="验证损失", color="#e53e3e")
    ax1.set_xlabel("训练轮次")
    ax1.set_ylabel("BCE 损失")
    ax1.grid(linestyle="--", alpha=0.35)
    ax2 = ax1.twinx()
    ax2.plot(epochs, train_acc, "o--", markersize=3, label="训练准确率", color="#38a169")
    ax2.plot(epochs, val_acc, "s--", markersize=3, label="验证准确率", color="#d69e2e")
    ax2.set_ylabel("准确率")
    ax2.set_ylim(0.4, 1.02)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=8)
    best_epoch = best_entry.get("best_epoch")
    if best_epoch:
        ax1.axvline(best_epoch, linestyle=":", color="#718096", alpha=0.8)
        ax1.text(best_epoch + 0.2, max(val_loss) * 0.95, f"最优权重 epoch {best_epoch}", fontsize=8, color="#4a5568")
    ax1.set_title(
        f"最优模型训练曲线（{best_entry.get('backbone_display') or best_entry.get('backbone')}，"
        f"输入 {best_entry.get('img_size')}）"
    )
    path = output / "fig4_training_curve.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def figure_e2_e3(summary: dict[str, Any], output: Path) -> tuple[Path, Path]:
    e2 = sorted(summary.get("E2", []), key=lambda item: int(item.get("img_size") or 0))
    if not e2:
        raise SystemExit("缺少 E2 实验数据")
    sizes = [str(item["img_size"]) for item in e2]
    acc = [float(item["test"]["accuracy"]) for item in e2]
    f1 = [float(item["test"]["f1"]) for item in e2]
    latency = [float(item.get("latency_ms_median") or 0) for item in e2]
    x = np.arange(len(sizes))
    fig, ax1 = plt.subplots(figsize=(7.6, 4.2))
    width = 0.34
    ax1.bar(x - width / 2, acc, width, label="Accuracy", color="#3182ce")
    ax1.bar(x + width / 2, f1, width, label="F1", color="#38a169")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{size}×{size}" for size in sizes])
    ax1.set_ylim(0.7, 1.02)
    ax1.set_xlabel("输入尺寸")
    ax1.set_ylabel("测试集指标")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    for idx in range(len(sizes)):
        ax1.text(x[idx] - width / 2, acc[idx] + 0.008, f"{acc[idx]:.3f}", ha="center", fontsize=8)
        ax1.text(x[idx] + width / 2, f1[idx] + 0.008, f"{f1[idx]:.3f}", ha="center", fontsize=8)
    ax2 = ax1.twinx()
    ax2.plot(x, latency, "o-", color="#805ad5", label="单图时延 (ms)")
    ax2.set_ylabel("单图时延 (ms)")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower right", fontsize=8)
    ax1.set_title("E2 输入尺寸对精度与推理时延的影响")
    e2_path = output / "fig5_e2_size.png"
    fig.savefig(e2_path)
    plt.close(fig)

    e3 = summary.get("E3", [])
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    if e3:
        labels = []
        for item in e3:
            aug = item.get("augmentation")
            labels.append("完整增强" if aug == "full" else "仅水平翻转")
        acc3 = [float(item["test"]["accuracy"]) for item in e3]
        f13 = [float(item["test"]["f1"]) for item in e3]
        positions = np.arange(len(labels))
        width = 0.32
        ax.bar(positions - width / 2, acc3, width, label="Accuracy", color="#3182ce")
        ax.bar(positions + width / 2, f13, width, label="F1", color="#38a169")
        ax.set_xticks(positions)
        ax.set_xticklabels(labels)
        ax.set_ylim(0.7, 1.02)
        ax.set_ylabel("测试集指标")
        for idx in range(len(labels)):
            ax.text(positions[idx] - width / 2, acc3[idx] + 0.008, f"{acc3[idx]:.3f}", ha="center", fontsize=8)
            ax.text(positions[idx] + width / 2, f13[idx] + 0.008, f"{f13[idx]:.3f}", ha="center", fontsize=8)
        ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_title("E3 数据增强策略对比（随机裁剪 + JPEG 重压缩）")
    e3_path = output / "fig6_e3_augmentation.png"
    fig.savefig(e3_path)
    plt.close(fig)
    return e2_path, e3_path


def figure_confusion_roc(summary: dict[str, Any], best_entry: dict[str, Any], output: Path) -> Path:
    dataset_dir = summary.get("dataset_dir")
    if not dataset_dir:
        raise SystemExit("汇总文件缺少 dataset_dir")
    payload = collect_split_predictions(
        best_entry["checkpoint"],
        dataset_dir,
        split="test",
        batch_size=32,
        num_workers=0,
        device="cpu",
    )
    labels = [item["label"] for item in payload["predictions"]]
    probabilities = [item["probability"] for item in payload["predictions"]]
    threshold = float(payload.get("threshold") or 0.5)
    predictions = [1 if probability >= threshold else 0 for probability in probabilities]
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    fpr, tpr, _ = roc_curve(labels, probabilities)
    from sklearn.metrics import auc as auc_score

    roc_auc = auc_score(fpr, tpr) if len(set(labels)) == 2 else 0.0
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))
    image = ax1.imshow(matrix, cmap="Blues")
    ax1.set_xticks([0, 1])
    ax1.set_yticks([0, 1])
    ax1.set_xticklabels(["预测真实", "预测伪造"])
    ax1.set_yticklabels(["真实样本", "伪造样本"])
    for row in range(2):
        for col in range(2):
            ax1.text(col, row, str(int(matrix[row, col])), ha="center", va="center", fontsize=12,
                     color="white" if matrix[row, col] > matrix.max() / 2 else "#1a202c")
    ax1.set_title("最优模型测试集混淆矩阵")
    fig.colorbar(image, ax=ax1, fraction=0.046, pad=0.04)
    ax2.plot(fpr, tpr, color="#2b6cb0", linewidth=1.8, label=f"ROC 曲线 (AUC={roc_auc:.4f})")
    ax2.plot([0, 1], [0, 1], linestyle="--", color="#a0aec0", linewidth=1.0)
    ax2.set_xlabel("假正率（FPR）")
    ax2.set_ylabel("真正率（TPR）")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1.02)
    ax2.grid(linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8)
    ax2.set_title("最优模型测试集 ROC 曲线")
    path = output / "fig7_confusion_roc.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成综合拓展报告图表")
    parser.add_argument("--runs-dir", default="runs", help="实验记录目录")
    parser.add_argument("--output-dir", default="docs/figures", help="图表输出目录")
    args = parser.parse_args(argv)
    setup_font()
    runs_dir = Path(args.runs_dir)
    if not runs_dir.is_absolute():
        runs_dir = ROOT_DIR / runs_dir
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT_DIR / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = load_summary(runs_dir)
    best_entry = find_best_entry(summary)
    paths = [
        figure_architecture(output_dir),
        figure_database(output_dir),
        figure_e1(summary, output_dir),
        figure_training_curve(runs_dir, best_entry, output_dir),
        *figure_e2_e3(summary, output_dir),
        figure_confusion_roc(summary, best_entry, output_dir),
    ]
    print("已生成图表：")
    for path in paths:
        print(" -", path)
    for section in ("E1", "E2", "E3"):
        print(f"\n== {section} ==")
        for entry in summary.get(section, []):
            test = entry.get("test") or {}
            print(
                f"{entry.get('run_name'):<32} acc={test.get('accuracy')} f1={test.get('f1')} "
                f"auc={test.get('auc')} latency_ms={entry.get('latency_ms_median')}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
