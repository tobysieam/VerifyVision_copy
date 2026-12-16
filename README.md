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
python3 scripts/generate_dataset.py --output data/datasets/synthetic --per-class 600 --seed 42

# 公开数据集（CASIA / coverage / IMD2020）下载与整理说明
python3 scripts/download_dataset.py --help
```

## 模型训练与评估

```bash
# 单次训练（默认 EfficientNet-B0、输入 256、20 epochs、Adam lr=1e-4、batch=32）
python3 -m app.training.runner train --backbone efficientnet_b0 --img-size 256 --epochs 20

# 测试集评估
python3 -m app.training.runner evaluate --checkpoint checkpoints/efficientnet_b0_best.pt

# 一键运行 E1/E2/E3 对比实验
python3 scripts/run_experiments.py
```

实验结果写入 `runs/` 目录，包含指标 JSON 与曲线数据。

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
# 运行全部测试
pytest -q

# 运行指定测试文件
pytest tests/test_detect.py -q
```

## 权限与角色

- 审核员（`auditor`）：批量导入与检测、查看结果、低置信度人工复核
- 取证人员（`investigator`）：提交检测、查看与导出本人任务报告
- 系统管理员（`admin`）：用户管理、模型版本与阈值配置、审计日志查询

## 许可与声明

本项目为本科毕业设计原创实现，仅参考开源项目 VerifyVision-Pro 的流程划分思路，不复用其源码与前端模板。
