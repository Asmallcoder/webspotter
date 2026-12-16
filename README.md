# webspotter：从运行复现到读懂每个模块

[English](README.en.md) · [逐模块数值讲解](WebSpotter-work/analysis/trace-ablation/逐模块追踪与消融解读.md) · [消融原始结果](WebSpotter-work/analysis/trace-ablation/ablation.csv) · [论文及许可](NOTICE.md)

这个仓库把 WebSpotter 的代码、全部原始数据、可运行的小规模模型和逐请求分析放在一起。你可以直接核验已有实验，也可以从训练开始运行完整链路，再沿着真实数值理解“检测器如何给出归因、归因如何回到 HTTP 字段、字段如何被定位器判为恶意”。

仓库包含 **9 个完整原始数据集文件**，以及本次小规模实验的模型、归因、中间张量和结果。当前公开结果使用 500 条请求训练检测器，完成四条请求的数值追踪，以及三种定位特征的受控消融。实验设置和结果解释见后文。

## 1. 按你的目标选择入口

| 你想完成什么 | 入口 | 是否需要下载 Nomic 模型 |
|---|---|---|
| 先阅读方法及具体案例 | [逐模块数值讲解](WebSpotter-work/analysis/trace-ablation/逐模块追踪与消融解读.md) | 否 |
| 检查克隆下来的数据和结果是否完整 | `python3 scripts/run.py verify` | 否 |
| 复做三种特征消融与四条请求追踪 | `python3 scripts/run.py analysis` | 首次准备时需要 |
| 从训练开始复做小规模链路 | `python3 scripts/run.py smoke` | 首次准备时需要 |
| 运行全量 FPAD | `python3 scripts/run.py full` | 首次准备时需要 |
| 评估 FPAD-OOD | 先完成全量 FPAD，再运行 `python3 scripts/run.py ood` | 使用已有缓存 |

## 2. 下载项目，先验证已有成果

```bash
git clone https://github.com/Asmallcoder/webspotter.git
cd webspotter
python3 scripts/run.py verify
```

验证命令只依赖 Python 标准库。它检查全部 9 个数据文件的大小和 SHA256、检测器权重与归因文件的哈希、固定训练字段身份、9 次消融记录和4条数值追踪记录。成功时终端会输出以 `Verified:` 开头的核验结果。

此时就可以阅读以下文件：

| 文件 | 内容 |
|---|---|
| [逐模块追踪与消融解读.md](WebSpotter-work/analysis/trace-ablation/逐模块追踪与消融解读.md) | 各模块原理、实际输入输出、源码链接、四条完整请求和消融解释 |
| [逐模块追踪与消融解读.html](WebSpotter-work/analysis/trace-ablation/逐模块追踪与消融解读.html) | 同一材料的网页阅读快照，下载后可在本地浏览器打开 |
| [ablation.csv](WebSpotter-work/analysis/trace-ablation/ablation.csv) | 三种特征 × 三个森林种子的原始指标 |
| [traces.json](WebSpotter-work/analysis/trace-ablation/traces.json) | 四条请求的结构化追踪结果 |
| [manifest.json](WebSpotter-work/analysis/trace-ablation/manifest.json) | 版本、种子、样本身份哈希、模型和归因文件哈希、数值核验结果 |

## 3. 安装运行环境

使用 **Python 3.9**。在项目根目录执行：

```bash
python3.9 scripts/setup.py --device cpu --model
```

这一步由 [scripts/setup.py](scripts/setup.py) 完成：

1. 在 `WebSpotter-work/.venv/` 创建独立 Python 环境。
2. 按固定版本安装依赖。CPU 环境读取 [requirements-macos.txt](WebSpotter-work/requirements-macos.txt)；Linux CPU 先从 PyTorch 官方 CPU 索引安装对应版本。
3. 运行 `pip check` 检查依赖是否一致。
4. 因为指定了 `--model`，调用 [prepare_embedding.py](WebSpotter-work/prepare_embedding.py) 下载并测试 Nomic 模型，确认输出为 256 维，记录到 `embedding-check.json`。

Nomic 权重约 523MB，默认缓存位于 `WebSpotter-work/cache/huggingface/`。它与检测器的字符 embedding 是两套不同的表示。模型权重和虚拟环境不随仓库提交；完整 HTTP 数据已在仓库中，无需再次下载。

若准备 Linux NVIDIA 环境，可将 `--device cpu` 改为 `--device cuda`。本项目已在 Apple Silicon CPU 上实测；Linux/GPU 安装入口尚未在服务器实测。原 artifact 建议至少 16GB 内存和约 12GB 显存。

已经有符合依赖的环境时，可以跳过创建环境并指定其 Python：

```bash
python3 scripts/run.py analysis --python /你的环境/bin/python
```

该环境仍需先用 `prepare_embedding.py` 准备 Nomic 缓存。分析入口默认离线使用缓存；`HF_HOME` 可用于指定已有的 Hugging Face 缓存目录。

## 4. 快速复做：消融与四条请求追踪

环境和模型准备好后执行：

```bash
python3 scripts/run.py analysis
```

这条命令复用已提交的小规模检测器和归因文件。本次 Mac CPU 的发布版验证耗时约 30 秒，不含初次安装和模型下载；其他机器的耗时取决于硬件。

### 4.1 这一条命令内部做了什么

| 顺序 | 调用文件 | 读取什么 | 完成什么 | 写出什么 |
|---|---|---|---|---|
| 1 | [scripts/run.py](scripts/run.py) | 所选命令、环境 Python 路径 | 找到项目根目录，依次启动分析与讲解生成脚本 | 终端进度及子进程返回码 |
| 2 | [trace_ablation.py](WebSpotter-work/trace_ablation.py) | 小规模模型、训练/测试归因、原抽样预算 | 调用官方抽样和平衡逻辑，固定同一批请求和字段样本 | `sample_identities.json` |
| 3 | 同上，调用官方 `binary_feature.py` | 固定字段身份及其归因分数、文本 | 构造 10 维重要性、256 维文本、266 维融合特征 | `feature_matrices.npz` |
| 4 | 同上，调用 sklearn 随机森林 | 完全相同的训练标签和字段身份 | 分别用森林种子 888、889、890 训练三种设置，在同一测试集评价 | `ablation.csv`、`ablation_summary.json`、`predictions.json` |
| 5 | 同上，调用官方检测器与 Captum | 四条选中的真实请求及检测器权重 | 重算积分归因，导出中间张量，独立核验积分与字段聚合 | 每条案例的 `trace.json`、`tensors.npz` |
| 6 | [make_trace_report.py](WebSpotter-work/make_trace_report.py) | 上一步 JSON/CSV，以及官方 Python 源码 | 把实测数字、案例解释和代码行号组织成中文讲解 | `逐模块追踪与消融解读.md` |

所有输出位于 `WebSpotter-work/analysis/trace-ablation/`。重新运行会更新这些工作输出，发布时的快照可从 Git 历史恢复。

### 4.2 如何读取一条案例

每个 `case-N-request-I/` 文件夹对应一条请求：

- `trace.json`：原始 method/url/body、真实和预测类别、logit、字符与 ID、MSU 列表、归因、10维特征、三种定位预测、逐请求指标，以及一个实际坐标上的50个积分节点。
- `tensors.npz`：完整输入 ID、检测器 embedding、加权平均梯度、积分归因、字符分数，以及这条请求各待定位单元的266维特征。

例如查看第一条案例保存了哪些张量：

```bash
WebSpotter-work/.venv/bin/python - <<'PY'
import numpy as np
path = 'WebSpotter-work/analysis/trace-ablation/case-1-request-0/tensors.npz'
with np.load(path) as arrays:
    for name in arrays.files:
        print(name, arrays[name].shape)
PY
```

四条案例分别展示正确定位、融合减少误报、融合失败和一个载荷跨多个 MSU。它们用于理解机制；总体指标使用全部40条带归因的攻击测试请求计算。

## 5. 从训练开始运行完整小规模链路

```bash
python3 scripts/run.py smoke
```

这条命令调用 [reproduce.py](WebSpotter-work/reproduce.py)。它从完整 FPAD 中按固定种子抽取每类100条训练请求和10条测试请求，合计500/50；检测器训练1轮。CPU上计算训练集归因比直接复用快照耗时更长，各阶段有独立日志。

```mermaid
flowchart TD
    A[完整 FPAD train/test.jsonl] --> B[reproduce.py 固定抽样]
    B --> C[classification/run.py 训练 TextCNN]
    C --> D[模型 .pth]
    D --> E[post_explain/run_explain.py 归因]
    B --> E
    E --> F[train/test.jsonl_withscore]
    F --> G[binary_based/run.py 构造字段特征并训练定位器]
    G --> H[逐请求定位结果与 P/R/F1/Jaccard]
```

### 5.1 各阶段用到哪些文件

| 阶段 | 文件 | 输入 | 负责的工作 | 输出 |
|---|---|---|---|---|
| 数据读取 | [core/inputter/HTTPDataset.py](WebSpotter-reproduction/core/inputter/HTTPDataset.py) | JSONL 请求 | 将每行转成 `RequestInfo`，保留类别与位置标签 | `HTTPDataset` 对象 |
| HTTP 切分 | [core/preprocess/tokenize_with_alignment.py](WebSpotter-reproduction/core/preprocess/tokenize_with_alignment.py) | method/url/body | 按结构切分 MSU，URL 解码，生成字符序列及 MSU 对齐 | 字符列表、alignment |
| 词表与 ID | [core/preprocess/tokenize.py](WebSpotter-reproduction/core/preprocess/tokenize.py) | 训练字符及词表 | 建立 PAD/UNK 和字符 ID，补齐或截断到700字符 | 整数序列 |
| 训练入口 | [classification/run.py](WebSpotter-reproduction/classification/run.py) | train/test、超参数 | 设置种子、构建数据加载器、检测器和优化器 | 训练过程与模型文件 |
| 检测器结构 | [model/cnn/textcnn.py](WebSpotter-reproduction/model/cnn/textcnn.py) | 字符 ID | 512维 embedding、四组卷积与池化、全连接输出 | 五分类 logits |
| 优化与评估 | [classification/train.py](WebSpotter-reproduction/classification/train.py)、[test.py](WebSpotter-reproduction/classification/test.py) | 检测器与数据批次 | 逐轮优化、计算分类指标、按原逻辑记录最佳结果 | 分类日志、最佳参数 |
| 模型保存/加载 | [classification/utils.py](WebSpotter-reproduction/classification/utils.py) | 参数、词表、配置 | 将词表和参数与模型权重一起保存，后续按同样设置恢复 | `.pth` 检测器快照 |
| 归因入口 | [localization/post_explain/run_explain.py](WebSpotter-reproduction/localization/post_explain/run_explain.py) | 检测器、请求数据 | 对真实标签非0的请求计算归因并写回数据 | `*.jsonl_withscore`、`results.txt` |
| 归因计算与聚合 | [localization/post_explain/explain.py](WebSpotter-reproduction/localization/post_explain/explain.py) | ID、embedding、预测类别 | 50点IG，嵌入维→字符→MSU聚合，并提供真值映射接口 | MSU重要性分数 |
| 位置真值映射 | [localization/post_explain/metrics.py](WebSpotter-reproduction/localization/post_explain/metrics.py) | 原始location标签、MSU文本 | 将攻击位置标签匹配到解析后的语义单元 | MSU的0/1真值 |
| 定位入口 | [localization/binary_based/run.py](WebSpotter-reproduction/localization/binary_based/run.py) | 带归因训练/测试文件 | 初始化文本模型、采样、训练定位器并评价 | 定位日志和逐请求结果 |
| 特征与采样 | [binary_feature.py](WebSpotter-reproduction/localization/binary_based/binary_feature.py) | MSU文本、分数、位置标签 | 选择位置标注请求、构造10/256/266维特征、平衡字段类别 | 定位器训练样本 |
| 文本编码 | [local_embedding.py](WebSpotter-reproduction/localization/binary_based/local_embedding.py) | `classification: ` + MSU文本 | Nomic编码、归一化及截取256维，并缓存相同文本 | 256维文本向量 |
| 定位器 | [binary_model.py](WebSpotter-reproduction/localization/binary_based/binary_model.py) | 字段特征 | 训练随机森林，输出逐字段0/1标签 | 预测标签与分析日志 |
| 定位指标 | [binary_utils.py](WebSpotter-reproduction/localization/binary_based/binary_utils.py) | 预测与位置真值 | 逐请求计算并平均 P/R/F1/Jaccard | 定位指标 |
| 本项目启动适配 | [launch.py](WebSpotter-work/launch.py) | 原脚本路径及参数 | 限制CPU线程后运行官方脚本；训练显式使用worker=0 | 上述脚本的原生输出 |

### 5.2 运行后到哪里找结果

默认小规模目录为 `WebSpotter-work/runs/smoke-det0-loc888/`：

| 路径 | 用途 |
|---|---|
| `data/FPAD/train.jsonl`、`test.jsonl` | 本轮固定抽样的数据 |
| `models/textcnn-700-FPAD-512-None-42.pth` | 已训练检测器；后缀42是原保存脚本中的固定字符串，真实种子见manifest |
| `train.log` | 检测器训练与分类指标 |
| `attribute-train.log`、`attribute-test.log` | 归因阶段的进度、有效攻击请求数与耗时 |
| `scores/train/train.jsonl_withscore` | 带MSU分数的训练请求 |
| `scores/test/test.jsonl_withscore` | 带MSU分数的测试请求 |
| `scores/train/results.txt`、`scores/test/results.txt` | 原版归因分析明细 |
| `label-budget-rate0.1.json` | 抽样数量、实际选中的请求索引、有效标注比例 |
| `localize-fpad-rate0.1.log` | 定位器训练与总体指标 |
| `localization/rate-0.1/evaluation_data.txt` | 每条请求的字段、预测恶意片段及指标 |
| `manifest-rate0.1.json`、`stages.jsonl` | 版本、哈希、种子、阶段命令、返回码和耗时 |

若想逐阶段运行，在仓库根目录执行：

```bash
WebSpotter-work/.venv/bin/python WebSpotter-work/reproduce.py --mode smoke --stage train
WebSpotter-work/.venv/bin/python WebSpotter-work/reproduce.py --mode smoke --stage attribute
WebSpotter-work/.venv/bin/python WebSpotter-work/reproduce.py --mode smoke --stage localize
```

后一步读取前一步输出。`scripts/run.py` 可从任意目录启动；这些底层相对路径命令则以仓库根目录为当前目录。

## 6. 三种特征消融的结果怎样解释

本轮用同一个检测器、同一批50条标注攻击请求、同一批126个训练字段（63正、63负）和40条攻击测试请求，分别比较三种特征。三个种子改变的是森林随机性，训练请求和字段平衡保持固定。

| 特征 | 实现参数 | 维数 | 定位F1均值 ± 样本标准差 | Jaccard均值 |
|---|---|---:|---:|---:|
| 仅重要性 | `score_sort` | 10 | 0.619773 ± 0.012807 | 0.555808 |
| 仅文本 | `textemb` | 256 | 0.780179 ± 0.031346 | 0.709144 |
| 融合 | `score_sort_with_textemb` | 266 | **0.852091 ± 0.002900** | **0.805188** |

融合组在森林种子888时的F1为0.851172，与此前直接运行官方定位脚本一致。四条案例展示了两类特征如何互补，也保留了一个文本分支正确而融合漏报的案例，帮助定位适用条件。

定位指标先在每条请求内部计算，再对40条攻击请求取平均。它和检测器的五分类F1是不同指标。“仅文本”组仍使用相同的归因引导标注样本，因此这里比较的是固定采样策略下的特征作用。

本轮公开结果是小规模机制验证。论文的全量FPAD、1%标注、FPAD-OOD结论以及工控迁移效果需要对应实验进一步验证。

## 7. 全量实验、审计和结果汇总

```bash
python3 scripts/run.py audit
python3 scripts/run.py full
python3 scripts/run.py ood
WebSpotter-work/.venv/bin/python WebSpotter-work/collect_results.py
```

| 环节 | 文件 | 输出/作用 |
|---|---|---|
| 完全一致请求与数据统计 | [audit_data.py](WebSpotter-work/audit_data.py) | `data-audit.json`：类别、数量、哈希、训练测试完全一致请求重叠 |
| 语义与截断检查 | [audit_semantics.py](WebSpotter-work/audit_semantics.py) | `semantic-audit.json`：对齐长度、恶意MSU映射、700字符截断 |
| 全量运行 | [reproduce.py](WebSpotter-work/reproduce.py) | `runs/full-det0-loc888/`；完整FPAD训练10轮，定位默认sample_rate=0.01 |
| OOD运行 | 同上，`--stage ood` | 使用已有FPAD检测器和训练归因，只在FPAD-OOD测试集计算分数并评价 |
| 汇总常规全量结果 | [collect_results.py](WebSpotter-work/collect_results.py) | `results.csv`、`summary.json`；需显式`--include-smoke`才会纳入小规模结果 |
| 上游版本识别 | [project_paths.py](WebSpotter-work/project_paths.py) | 从`UPSTREAM.json`读取作者提交，避免把本项目提交误认成上游版本 |

不同标注率和种子可直接通过 `reproduce.py` 的 `--sample-rate`、`--seed`、`--localization-seed` 指定；不同标注率的定位结果分目录保存。其他数据集的源码与完整数据均已提供，当前新增的统一运行入口覆盖FPAD与FPAD-OOD；CSIC、PKDD、CVE可按[官方README](WebSpotter-reproduction/README.md)配置原始脚本参数。

### 7.1 可选：把定位日志转换为候选 WAF 规则

官方应用代码 [rule_generation/extract_rule.py](WebSpotter-reproduction/rule_generation/extract_rule.py) 读取定位器产生的 `evaluation_data.txt`，提取预测恶意片段，聚类相似载荷，生成公共模式，再输出候选 SecLang 规则。可在项目根目录执行：

```bash
WebSpotter-work/.venv/bin/python WebSpotter-reproduction/rule_generation/extract_rule.py \
  WebSpotter-work/runs/smoke-det0-loc888/localization/rate-0.1/evaluation_data.txt \
  WebSpotter-work/analysis/rules-demo
```

输出 `cluster_details.txt` 供检查聚类与公共模式，`waf_rules.conf` 保存候选规则。该步骤不部署防火墙；实际规则审核、WAF部署及防护效果评价应作为独立应用实验安排。本仓库已经验证的结果是前述检测—归因—定位链路与特征消融。

## 8. 数据集与完整目录

原始数据来自官方固定提交 `5cdebaa9738b94bccef22c6d88092e2f142162a2`。下列9个JSONL文件均完整入库，合计约135MB，最大文件约69MB：

| 数据集 | 已包含文件 | 用途 |
|---|---|---|
| CSIC | `datasets/CSIC/train.jsonl`、`test.jsonl` | 官方公开数据实验 |
| PKDD | `datasets/PKDD/train.jsonl`、`test.jsonl` | 包含请求头的官方数据实验 |
| FPAD | `datasets/FPAD/train.jsonl`、`test.jsonl` | 本项目训练、归因和定位的主数据 |
| FPAD-OOD | `datasets/FPAD-OOD/test.jsonl` | 未见攻击模式评价，训练使用FPAD |
| CVE | `datasets/CVE/train.jsonl`、`test.jsonl` | 官方真实漏洞攻击数据实验 |

表中路径均以 `WebSpotter-reproduction/` 为前缀。完整哈希和大小见 [datasets-manifest.json](datasets-manifest.json)。如果有文件缺失，恢复命令为：

```bash
python3 scripts/fetch_datasets.py --datasets all
```

[fetch_datasets.py](scripts/fetch_datasets.py) 先验证现有文件；缺失或不匹配时从固定官方提交下载到临时文件，通过大小和SHA256校验后再替换目标文件。支持 `--dry-run` 查看清单，以及 `--from-local /官方项目目录` 从已有数据复制并校验。

```text
webspotter/
├── README.md / README.en.md              使用流程与英文入口
├── LICENSE / NOTICE.md                   许可、原作者归属和复现范围
├── UPSTREAM.json                        官方源码固定版本
├── datasets-manifest.json                9个原始数据文件的哈希与大小
├── scripts/
│   ├── setup.py                         安装环境，按需准备模型
│   ├── run.py                           统一运行入口
│   ├── fetch_datasets.py                数据核验与恢复
│   └── verify_snapshot.py               已发布快照完整性核验
├── WebSpotter-reproduction/              官方固定版本源码与完整数据
│   ├── classification/                  检测器训练/评价
│   ├── core/                            数据对象、分词及结构对齐
│   ├── model/cnn/                       TextCNN定义
│   ├── localization/                    归因、特征、定位器和指标
│   ├── rule_generation/                 原文规则生成代码
│   └── datasets/                        CSIC/PKDD/FPAD/FPAD-OOD/CVE
├── WebSpotter-work/                      本项目新增的复现与分析工具
│   ├── runs/smoke-det0-loc888/           已训练模型、归因、原始运行日志
│   └── analysis/trace-ablation/          消融、案例张量和讲解
└── .github/workflows/verify.yml          CI：语法和发布快照核验
```

CI不依赖Nomic下载，也不启动大型训练；它验证仓库中的代码语法与发布数据、模型、样本身份和结果记录。完整HTTP数据、小规模模型和追踪产物入库，虚拟环境、Nomic权重、缓存与凭证文件不入库。

## 9. 阅读代码时关注的实现细节

1. 检测器字符embedding为512维，Nomic字段embedding为256维，二者用途不同。
2. 归因解释预测类别的logit。Captum当前默认使用50点Gauss–Legendre积分，完整节点和真实梯度在案例JSON中。
3. 名为`abs_dot`的默认分支直接对带符号归因求和；不能因参数名而取绝对值或再次乘embedding。
4. 10维重要性特征包含自身分数及其他MSU中排序靠前的9个分数。字段定位跳过方法单元，并为它固定补0。
5. 作者代码按归因分数优先选择标注请求，抽样目标数量以全部请求数为基数。本轮`sample_rate=0.1`实际选中50/400条带归因攻击请求，即12.5%。
6. 上游自动脚本预期的模型文件名与实际保存名存在差异，本项目入口按真实保存名调用；种子以manifest为准。

这些差异及具体数值已在[逐模块解读](WebSpotter-work/analysis/trace-ablation/逐模块追踪与消融解读.md)中结合源码说明。

## 10. 论文、代码归属与许可

原论文：**Achieving Interpretable DL-based Web Attack Detection through Malicious Payload Localization**，NDSS 2026。[论文页面](https://www.ndss-symposium.org/ndss-paper/achieving-interpretable-dl-based-web-attack-detection-through-malicious-payload-localization/) · [DOI](https://doi.org/10.14722/ndss.2026.231029)。

WebSpotter方法、官方源码和原始数据来自 [Sec-AI-research/WebSpotter](https://github.com/Sec-AI-research/WebSpotter)，本项目保留其MIT许可。本仓库新增环境适配、运行入口、固定样本消融、数值追踪和中文讲解，使用相同MIT条款。引用方法时请引用原论文，复用这里的工具和讲解时请注明本仓库来源。

Nomic权重由原模型仓库下载，其模型与自定义代码遵循各自上游许可。完整归属说明见 [NOTICE.md](NOTICE.md)。
