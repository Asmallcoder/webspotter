# webspotter 部署与运行说明

[核心代码逐段解读](docs/CODE_WALKTHROUGH.md) · [方法原理](docs/METHOD.md) · [逐请求数值案例](WebSpotter-work/analysis/trace-ablation/逐模块追踪与消融解读.md) · [English](README.en.md)

本项目通过命令行运行 WebSpotter 复现实验。本文说明环境安装、模型准备、实验启动、分阶段运行和结果位置。核心源码逐段解释见 [代码解读](docs/CODE_WALKTHROUGH.md)，算法原理和消融解读见 [方法文档](docs/METHOD.md)。

仓库已经包含全部9个公开数据文件，以及小规模检测器、已计算归因和分析结果。初次运行仍需安装 Python 依赖，并准备 Nomic 文本模型缓存。

## 1. 环境要求

| 项目 | 要求 |
|---|---|
| Python | **3.9**，支持 `venv` 和 `pip` |
| Git | 用于克隆和更新项目 |
| CPU 环境 | 支持 macOS CPU 和 Linux CPU 安装入口；Apple Silicon CPU 已实测 |
| GPU 环境 | Linux + NVIDIA 驱动；安装时选择 `--device cuda` |
| 存储 | 完整数据约135MB，Nomic权重约523MB，另需Python依赖和缓存空间 |
| 网络 | 首次安装需访问PyPI、Hugging Face；Linux CPU安装还访问PyTorch官方索引 |

先检查版本：

```bash
git --version
python3.9 --version
```

如果没有 `python3.9`，先安装该版本或使用提供 Python 3.9 的已有 Conda 环境。安装脚本会检查版本，并在项目内创建独立环境。原 artifact 推荐至少16GB内存和约12GB显存用于GPU实验；本项目的Linux/GPU安装入口尚未在服务器实测。

## 2. 克隆项目并核验文件

```bash
git clone https://github.com/Asmallcoder/webspotter.git
cd webspotter
python3 scripts/run.py verify
```

成功时输出以 `Verified:` 开头的消息。此命令只依赖Python标准库，检查全部数据文件、检测器权重、归因文件及已发布实验记录的完整性。

以下命令均以仓库根目录 `webspotter/` 为当前目录；不需要切换到官方源码子目录。

## 3. 安装环境并准备模型

### 3.1 CPU 安装

```bash
python3.9 scripts/setup.py --device cpu --model
```

该命令依次创建 `WebSpotter-work/.venv/`、安装固定版本依赖、执行依赖检查，并下载和测试Nomic模型。

| 安装产物 | 位置 |
|---|---|
| 独立Python环境 | `WebSpotter-work/.venv/` |
| CPU依赖清单 | `WebSpotter-work/requirements-macos.txt`，也用于Linux CPU依赖 |
| 模型缓存 | `WebSpotter-work/cache/huggingface/` |
| 模型加载检查结果 | `WebSpotter-work/embedding-check.json` |

安装完成后无需激活虚拟环境，`scripts/run.py` 会自动调用项目内的Python。

### 3.2 Linux NVIDIA GPU 安装

先确认服务器能够识别显卡：

```bash
nvidia-smi
python3.9 scripts/setup.py --device cuda --model
```

CUDA安装读取 `WebSpotter-reproduction/requirements.txt`，结束前会检查 `torch.cuda.is_available()`。如果检查失败，先确认NVIDIA驱动与安装的PyTorch CUDA运行时兼容，再启动实验。

### 3.3 分开安装依赖与模型

如果希望先安装依赖、稍后下载模型：

```bash
python3.9 scripts/setup.py --device cpu
python3 scripts/run.py prepare-model
```

若使用已有环境，先用该环境准备模型，然后在运行时指定其Python路径：

```bash
/你的环境/bin/python WebSpotter-work/prepare_embedding.py
python3 scripts/run.py analysis --python /你的环境/bin/python
```

已有环境必须满足项目固定依赖。可通过 `HF_HOME` 指定现成的Hugging Face缓存目录；设置后，模型准备和分析命令应使用同一个目录。

## 4. 首次运行：复做已有分析

建议先执行：

```bash
python3 scripts/run.py analysis
```

该命令使用仓库中已有的检测器和归因，完成三组特征消融、四条请求的数值追踪，并生成中文Markdown报告。本次发布版在Mac CPU上验证约30秒，不含安装和下载；具体耗时取决于硬件。

运行成功后检查：

| 输出文件 | 内容 |
|---|---|
| `WebSpotter-work/analysis/trace-ablation/ablation.csv` | 各设置、各森林种子的指标 |
| `WebSpotter-work/analysis/trace-ablation/ablation_summary.json` | 消融指标汇总 |
| `WebSpotter-work/analysis/trace-ablation/traces.json` | 四条请求的追踪结果 |
| `WebSpotter-work/analysis/trace-ablation/case-*/trace.json` | 单条请求的详细记录 |
| `WebSpotter-work/analysis/trace-ablation/case-*/tensors.npz` | 单条请求的完整中间张量 |
| `WebSpotter-work/analysis/trace-ablation/逐模块追踪与消融解读.md` | 本次运行生成的讲解 |

此入口离线使用已准备的Nomic缓存。重新运行会更新同名分析输出，发布时的快照可从Git历史恢复。

## 5. 从训练开始运行

### 5.1 小规模链路

```bash
python3 scripts/run.py smoke
```

执行顺序为：抽样 → 检测器训练 → 训练/测试请求归因 → 定位器训练与评价。

默认使用500条检测器训练请求、50条测试请求，检测器训练1轮。与复用现有归因相比，此命令在CPU上耗时更长。各阶段进度保存在独立日志中。

### 5.2 分阶段运行与失败后重跑

```bash
# 阶段一：训练检测器
WebSpotter-work/.venv/bin/python WebSpotter-work/reproduce.py --mode smoke --stage train

# 阶段二：计算训练集和测试集归因
WebSpotter-work/.venv/bin/python WebSpotter-work/reproduce.py --mode smoke --stage attribute

# 阶段三：训练定位器并评价
WebSpotter-work/.venv/bin/python WebSpotter-work/reproduce.py --mode smoke --stage localize
```

后一步依赖前一步输出。失败后先查看对应日志，修正原因，再重跑失败阶段；后续阶段的结果会随之更新。

### 5.3 全量 FPAD 与 OOD

```bash
# 全量FPAD：检测器训练10轮，定位标注率参数默认为0.01
python3 scripts/run.py full

# 必须先完成同组种子的全量FPAD，再运行OOD
python3 scripts/run.py ood
```

默认全量输出位于 `WebSpotter-work/runs/full-det0-loc888/`。本仓库已发布的实验结果来自小规模验证；以上全量命令作为继续复现的运行入口。

### 5.4 设置随机种子或标注率

```bash
WebSpotter-work/.venv/bin/python WebSpotter-work/reproduce.py \
  --mode full --seed 1 --localization-seed 889

# 复用同组检测器和归因，改变定位阶段标注率
WebSpotter-work/.venv/bin/python WebSpotter-work/reproduce.py \
  --mode full --seed 1 --localization-seed 889 \
  --stage localize --sample-rate 0.1
```

不同检测器/定位种子使用独立运行目录，不同标注率的定位结果使用独立子目录。同一设置重跑会更新对应输出。当前统一运行入口覆盖FPAD与FPAD-OOD；其他数据集可按[官方README](WebSpotter-reproduction/README.md)配置原始脚本参数。

## 6. 日志与结果位置

默认小规模运行目录为 `WebSpotter-work/runs/smoke-det0-loc888/`：

| 路径 | 用途 |
|---|---|
| `data/FPAD/train.jsonl`、`test.jsonl` | 本轮抽样数据 |
| `models/textcnn-700-FPAD-512-None-42.pth` | 检测器权重及词表；真实训练种子见manifest |
| `train.log` | 检测器训练与分类评价日志 |
| `attribute-train.log`、`attribute-test.log` | 归因阶段日志 |
| `scores/train/train.jsonl_withscore` | 训练请求的MSU归因分数 |
| `scores/test/test.jsonl_withscore` | 测试请求的MSU归因分数 |
| `label-budget-rate0.1.json` | 本轮定位训练请求索引与实际标注预算 |
| `localize-fpad-rate0.1.log` | 定位训练与总体评价日志 |
| `localization/rate-0.1/evaluation_data.txt` | 逐请求定位结果 |
| `manifest-rate0.1.json`、`stages.jsonl` | 版本、哈希、种子、命令、返回码和耗时 |

汇总常规全量实验：

```bash
WebSpotter-work/.venv/bin/python WebSpotter-work/collect_results.py
```

输出 `WebSpotter-work/results.csv` 和 `summary.json`。若要纳入常规小规模实验，添加 `--include-smoke`。`analysis` 的消融CSV由分析脚本直接写入 `analysis/trace-ablation/`，无需此汇总命令。

## 7. 部署流程与入口文件对照

| 环节 | 文件 | 执行职责 |
|---|---|---|
| 安装环境 | [scripts/setup.py](scripts/setup.py) | 创建虚拟环境、安装依赖、检查运行条件，按需准备模型 |
| 启动任务 | [scripts/run.py](scripts/run.py) | 定位仓库和Python环境，调用所选任务 |
| 准备模型 | [prepare_embedding.py](WebSpotter-work/prepare_embedding.py) | 加载Nomic，测试256维输出并记录结果 |
| 核验快照 | [verify_snapshot.py](scripts/verify_snapshot.py) | 核对数据、权重、归因和实验记录 |
| 恢复数据 | [fetch_datasets.py](scripts/fetch_datasets.py) | 按固定官方版本恢复缺失或不匹配的数据文件 |
| 运行训练链路 | [reproduce.py](WebSpotter-work/reproduce.py) | 顺序调用训练、归因、定位阶段，保存日志和运行信息 |
| 启动官方脚本 | [launch.py](WebSpotter-work/launch.py) | 设置CPU线程后执行对应官方脚本 |
| 复做分析 | [trace_ablation.py](WebSpotter-work/trace_ablation.py) | 使用已有模型与归因执行消融和数值追踪 |
| 更新讲解 | [make_trace_report.py](WebSpotter-work/make_trace_report.py) | 根据实际分析结果生成Markdown报告 |
| 汇总结果 | [collect_results.py](WebSpotter-work/collect_results.py) | 收集常规实验日志并生成CSV与JSON汇总 |

检测器、归因、结构对齐和定位器的函数、变量与输入输出，详见[核心代码逐段解读](docs/CODE_WALKTHROUGH.md)。

## 8. 数据检查与恢复

完整数据已经位于 `WebSpotter-reproduction/datasets/`，共9个JSONL文件、约135MB。清单和SHA256见 [datasets-manifest.json](datasets-manifest.json)。

```bash
# 核验已发布数据、模型与实验记录
python3 scripts/run.py verify

# 检查已有数据；缺失或不匹配时从官方固定提交恢复
python3 scripts/fetch_datasets.py --datasets all

# 生成数据统计及语义对齐审计，需要机器学习环境
python3 scripts/run.py audit
```

审计输出为 `WebSpotter-work/data-audit.json` 和 `semantic-audit.json`。完整数据版本记录在 [UPSTREAM.json](UPSTREAM.json)。

## 9. 可选：生成候选 WAF 规则

定位完成后，可以把逐请求日志交给官方规则生成脚本：

```bash
WebSpotter-work/.venv/bin/python WebSpotter-reproduction/rule_generation/extract_rule.py \
  WebSpotter-work/runs/smoke-det0-loc888/localization/rate-0.1/evaluation_data.txt \
  WebSpotter-work/analysis/rules-demo
```

输出 `cluster_details.txt` 和 `waf_rules.conf`。该命令生成候选规则文件；规则审核、部署和防护效果评价另行安排。

## 10. 常见问题

| 现象 | 处理方法 |
|---|---|
| `python3.9: command not found` | 安装或切换到Python3.9，再执行安装脚本 |
| `Environment not found` | 先运行`python3.9 scripts/setup.py --device cpu --model`，或用`--python`指定现成环境 |
| 分析提示找不到缓存模型 | 在同一`HF_HOME`下执行`python3 scripts/run.py prepare-model`，完成后再运行`analysis` |
| CUDA检查失败 | 检查`nvidia-smi`与驱动/PyTorch兼容性；也可改用CPU环境 |
| 定位阶段找不到带分数文件 | 先完成同一运行目录的`--stage attribute` |
| OOD阶段找不到模型或训练分数 | 先完成同一组种子的全量FPAD运行 |
| 汇总提示没有全量结果 | 先完成`full`；查看常规小规模结果时添加`--include-smoke` |
| `verify`报告数据哈希不匹配 | 使用数据恢复命令补回原始文件，再验证 |
| 安装或模型下载网络失败 | 检查PyPI、PyTorch索引及Hugging Face的访问；恢复网络后重跑对应准备步骤 |

## 11. 项目文档与许可

- [核心代码逐段解读](docs/CODE_WALKTHROUGH.md)：按文件和函数解释源码、变量、输入输出，最后串联执行流程。
- [方法原理与代码对照](docs/METHOD.md)：模型结构、归因公式、语义对齐、定位特征及结果解释。
- [逐请求数值案例](WebSpotter-work/analysis/trace-ablation/逐模块追踪与消融解读.md)：四条真实请求的完整中间输出。
- [NOTICE.md](NOTICE.md)：原论文、官方代码、数据和本项目新增内容的归属。
- [LICENSE](LICENSE)：MIT许可。
