# VerifyVision：基于深度学习的图像伪造检测系统

面向电商平台图片审核与取证场景的轻量级图像伪造检测系统。系统采用 B/S 单机部署，后端提供 FastAPI REST 接口，前端使用 Streamlit 搭建五个业务页面，SQLite 存储元数据、检测记录、报告与审计日志，PyTorch 负责模型训练与推理。

## 功能概览

| 编号 | 功能 | 说明 |
| --- | --- | --- |
| F1 | 用户与权限 | 注册、登录、三类角色鉴权（审核员/取证人员/系统管理员）、会话管理 |
| F2 | 图片入库 | 单图、批量与接口导入，SHA-256 内容哈希判重，登记元数据 |
| F3 | 预处理 | 解码校验、EXIF 方向校正、缩放 256×256、归一化 |
| F4 | 真伪检测 | 整图真伪二分类，输出结论与置信度 |
| F5 | 检测记录 | 保存检测结果，支持按结论、模型版本、时间等条件查询 |
| F6 | 检测报告 | 生成检测报告，支持 PDF 与 JSON 导出及内容哈希校验 |
| F7 | 人工复核 | 审核员对低置信度结果复核并备注 |
| F8 | 阈值与模型配置 | 管理员配置置信度阈值与模型版本 |
| F9 | 审计日志与概览 | 关键操作留痕、查询与检测量统计 |

## 目录结构

```
VerifyVision_copy/
├── config/settings.yaml      全局配置
├── docs/                     设计报告与综合拓展报告
├── app/
│   ├── config.py             配置加载与校验
│   ├── errors.py             统一异常体系
│   ├── db/                   数据库连接、建表与仓储
│   ├── auth/                 密码哈希、令牌与会话
│   ├── audit/                审计日志与统计
│   ├── data_utils/           入库、预处理、数据集与合成伪造
│   ├── models/               骨干网络、模型注册与推理
│   ├── training/             训练、评估与 E1–E3 实验
│   ├── services/             任务调度、检测、复核、配置、报告服务
│   ├── reports/              报告 JSON/PDF 导出与完整性校验
│   ├── api/                  FastAPI 接口（I1–I6）
│   └── web/                  Streamlit 前端（五个页面）
├── scripts/                  初始化、数据集生成、实验、基准与绘图脚本
├── tests/                    pytest 测试用例（T1–T5）
├── requirements.txt
└── README.md
```

## 环境要求

- Python 3.10 及以上（实测环境 Python 3.12.3）
- x86-64 CPU，8 核及以上，内存 16 GB 及以上；GPU 可选，CPU 即可完成推理
- SQLite（Python 标准库内置）
- 报告绘制需要中文字体 Noto Sans CJK SC

## 安装

```bash
python3 -m pip install -r requirements.txt
```

若系统 Python 启用了 PEP 668 外部管理保护，可创建虚拟环境或使用：

```bash
python3 -m pip install --user --break-system-packages -r requirements.txt
```

## 配置

配置文件位于 `config/settings.yaml`，包含应用端口、存储路径、认证参数、置信度阈值、模型版本注册表与训练超参数。可通过环境变量覆盖：

- `VERIFYVISION_CONFIG`：指定配置文件路径
- `VERIFYVISION_SECRET_KEY`：覆盖令牌签名密钥（生产环境必须设置）
- `VERIFYVISION_ENV`：覆盖运行环境标识（`development` / `production`）

检查环境与配置：

```bash
python3 scripts/check_env.py --init
```

## 初始化数据库

```bash
python3 scripts/init_db.py
```

脚本会创建全部数据表并写入默认管理员与演示账号（首次初始化时打印初始口令）。

## 启动服务

启动后端接口（默认端口 8000）：

```bash
uvicorn app.api.main:app --host 127.0.0.1 --port 8000
```

启动前端界面（默认端口 8501）：

```bash
streamlit run app/web/app.py --server.port 8501
```

浏览器访问 `http://127.0.0.1:8501`。

## 数据集

数据集不纳入版本库，可按以下方式生成或整理：

```bash
# 生成合成伪造数据集（copy / splice / noise / color 四类伪造方法）
# 本次实验使用：训练集每类 80 张、验证集每类 25 张、测试集每类 30 张，共 270 张
python3 scripts/generate_dataset.py --output data/datasets/synthetic \
    --train-per-class 80 --val-per-class 25 --test-per-class 30 --size 384 --seed 42 --clear

# 公开数据集（CASIA / coverage / IMD2020）下载说明与整理脚本
python3 scripts/download_dataset.py list
python3 scripts/download_dataset.py info --name coverage
python3 scripts/download_dataset.py organize --real-dir data/raw/real --fake-dir data/raw/fake \
    --output data/datasets/public_subset --max-per-class 400
```

## 模型训练与评估

```bash
# 单次训练（默认 EfficientNet-B0、输入 256、20 epochs、Adam lr=1e-4、batch=32）
python3 -m app.training.runner train --backbone efficientnet_b0 --img-size 256 --epochs 20

# 测试集评估
python3 -m app.training.runner evaluate --checkpoint checkpoints/efficientnet_b0_best.pt --split test

# 一键运行 E1/E2/E3 对比实验
python3 scripts/run_experiments.py --experiments E1 E2 E3 --num-workers 0 --device cpu
```

实验结果写入 `runs/` 目录，包含每次实验的 `metrics.json`、`history.json` 以及汇总文件
`runs/experiments_summary.json`。本次真实训练得到的主要结果如下（测试集 60 张，阈值 0.5）：

| 实验 | 配置 | Accuracy | F1 | AUC | 单图模型时延 |
| --- | --- | --- | --- | --- | --- |
| E1 | EfficientNet-B0 / 256 / 完整增强 | 0.9667 | 0.9667 | 0.9956 | 25.69 ms |
| E1 | ResNet18 / 256 / 完整增强 | 0.9500 | 0.9508 | 0.9789 | 37.65 ms |
| E1 | Xception（自实现、随机初始化）/ 256 | 0.5000 | 0.0000 | 0.5061 | 105.25 ms |
| E2 | EfficientNet-B0 / 224 / 完整增强 | 0.9500 | 0.9492 | 0.9944 | 24.18 ms |
| E2 | EfficientNet-B0 / 320 / 完整增强 | **0.9833** | **0.9831** | **1.0000** | 38.90 ms |
| E3 | EfficientNet-B0 / 320 / 仅水平翻转 | 0.9500 | 0.9474 | 0.9967 | 38.01 ms |

> 说明：torchvision 未提供 Xception 的 ImageNet 预训练权重，该骨干在本实验中采用随机初始化，
> 在 CPU 小样本条件下未能收敛，表中如实记录。

最终系统激活的模型版本为 `v1`：EfficientNet-B0、输入 320×320、完整增强，权重文件为
`checkpoints/efficientnet_b0_best.pt`（不纳入版本库，由训练脚本生成）。配置中同时注册了 `v2`
（EfficientNet-B0 / 256）与 `v3`（ResNet18 / 256）两个对比版本，供管理员在后台切换。

## 性能基准

```bash
# 使用当前激活模型测量 CPU 端到端单图时延与批量吞吐
python3 scripts/benchmark.py --limit 60
```

本次实测（4 线程）：单图端到端时延中位数 47.88 ms、P95 82.1 ms；批量吞吐 19.01 张/秒，
结果写入 `runs/benchmark.json`。

## 评测指标与验收目标

- 指标：Accuracy、Precision、Recall、F1、AUC
- 验收目标：测试集 Accuracy ≥ 0.94、F1 ≥ 0.90；CPU 单图推理 ≤ 300 ms；批量吞吐 ≥ 5 张/s
- 对比实验：E1 骨干对比（EfficientNet-B0 / ResNet18 / Xception）、E2 输入尺寸对比（224 / 256 / 320）、E3 数据增强对比（有无随机裁剪与 JPEG 重压缩）

## 主要接口

| 编号 | 方法 | 路径 | 说明 |
| --- | --- | --- | --- |
| I1 | POST | `/api/images/import` | 批量导入图片并登记元数据 |
| I2 | POST | `/api/detect` | 提交检测任务，返回任务编号 |
| I3 | GET | `/api/detect/{task_id}` | 查询检测状态与结果 |
| I4 | GET | `/api/reports/{report_id}` | 获取报告并导出 PDF/JSON |
| I5 | PUT | `/api/admin/config` | 管理员配置阈值与模型版本 |
| I6 | GET | `/api/admin/audit` | 查询审计日志 |

## 测试

```bash
# 运行全部测试（本次实测 68 passed）
pytest -q

# 真实权重端到端联调冒烟（临时数据库，不污染 data/）
python3 scripts/e2e_smoke.py
```

测试文件说明：`test_auth.py` 与 `test_audit.py` 覆盖 F1/F9，`test_import.py` 与
`test_preprocess.py` 覆盖 F2/F3，`test_models.py`、`test_dataset.py`、`test_training.py`、
`test_experiments.py` 覆盖模型与训练评估，`test_services.py` 与 `test_reports.py` 覆盖
F4-F8，`test_predictor.py` 验证真实小模型推理链路，`test_api.py` 覆盖 I1-I6 与 T1-T5
验收用例。

## 报告与图表

```bash
# 依据真实实验数据生成报告图表（Noto Sans CJK SC）
python3 scripts/make_figures.py

# 生成《专业综合拓展报告》并自动校验目录页码与参考文献引用次数
python3 scripts/build_extended_report.py
```

报告输出在 `docs/` 目录，图表输出在 `docs/figures/`；生成脚本依赖 LibreOffice
（`soffice`）与 `pdftotext` 做 PDF 页码核对。

## 权限与角色

- 审核员（`auditor`）：批量导入与检测、查看结果、低置信度人工复核
- 取证人员（`investigator`）：提交检测、查看与导出本人任务报告
- 系统管理员（`admin`）：用户管理、模型版本与阈值配置、审计日志查询

## 许可与声明

本项目为本科毕业设计原创实现，仅参考开源项目 VerifyVision-Pro 的流程划分思路，不复用其源码与前端模板。
