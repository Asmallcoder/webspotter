# 备用：在 NVIDIA 服务器运行

当前按你的最新要求先在本机推进，暂不使用服务器。本文仅保留未来需要时的运行方法；没有连接或修改服务器。

## 环境与目录

推荐至少 16GB RAM、约 12GB 显存，使用作者的 Python 3.9 和 requirements.txt。实际可用性需检查驱动与 PyTorch CUDA 兼容性，不能只看服务器是否装有 CUDA toolkit。先执行 `nvidia-smi` 记录 GPU/驱动，并保留磁盘空间供 Python 依赖、Hugging Face 模型及归因结果使用。

本项目要求两个目录相邻：

```text
工作目录/
  WebSpotter-reproduction/   # 官方仓库与官方数据，包含 .git
  WebSpotter-work/           # 本项目入口和说明
```

可上传交付的服务器包并解压；不要复制 Mac 的 `.venv`。也可以在服务器克隆官方仓库，检出本次核查版本，再复制 WebSpotter-work 中的脚本和说明：

```bash
git clone https://github.com/Sec-AI-research/WebSpotter.git WebSpotter-reproduction
git -C WebSpotter-reproduction checkout 5cdebaa9738b94bccef22c6d88092e2f142162a2
bash WebSpotter-work/setup-linux.sh
```

setup-linux.sh 默认寻找 python3.9，并在工作区创建独立虚拟环境。若已有 Python 3.9 Conda 环境，可设置 `WEBSPOTTER_PYTHON=/该环境/bin/python` 再运行脚本，或者直接在该环境安装官方 requirements.txt。安装和运行需要能访问 PyPI 与 Hugging Face；不跳过 TLS 验证。

## 验证顺序

以下命令均在两个目录的上一级执行，建议在 tmux 会话运行。

```bash
# 数据校验及小样本全流程
WebSpotter-work/.venv/bin/python WebSpotter-work/audit_data.py
WebSpotter-work/.venv/bin/python WebSpotter-work/audit_semantics.py
WebSpotter-work/.venv/bin/python -u WebSpotter-work/reproduce.py --mode smoke

# 正式实验 E1：全量 FPAD，1% 命令行标注率
WebSpotter-work/.venv/bin/python -u WebSpotter-work/reproduce.py --mode full

# 正式实验 E3：FPAD-OOD；须先完成同一组 seed 的 E1
WebSpotter-work/.venv/bin/python -u WebSpotter-work/reproduce.py --mode full --stage ood
```

每阶段的完整输出保存在 runs 下，不依赖终端缓冲。full 的检测器种子默认 0、归因种子按上游默认 42、定位种子默认 888。未完成某阶段时不要直接运行依赖它的后续阶段。可用 `--stage train|attribute|localize|ood` 单独重跑。模型名中的 42 是上游固定字符串，不是检测器真实训练 seed。

重复实验可使用以下示例种子组合。它们是本项目建议的重复设置，**不宣称等于作者未公开的三组实验种子**：

```bash
WebSpotter-work/.venv/bin/python -u WebSpotter-work/reproduce.py --mode full --seed 1 --localization-seed 889
WebSpotter-work/.venv/bin/python -u WebSpotter-work/reproduce.py --mode full --seed 1 --localization-seed 889 --stage ood
WebSpotter-work/.venv/bin/python -u WebSpotter-work/reproduce.py --mode full --seed 2 --localization-seed 890
WebSpotter-work/.venv/bin/python -u WebSpotter-work/reproduce.py --mode full --seed 2 --localization-seed 890 --stage ood
```

不同标注率可以复用相同检测模型和分数，通过 `--sample-rate 0.1 --stage localize` 等设置运行。定位日志、label-budget-rate*.json 和 localization/rate-* 结果目录按标注率分别保存；相同种子与标注率重跑会覆盖该组日志。

## 需要保留的证据

- 官方 commit、数据哈希、完整 pip freeze、Python/PyTorch 版本、GPU 与驱动信息。
- 每次检测器/归因/定位种子；实际标注请求数及占有分数攻击请求的比例。
- 每次定位 Precision、Recall、F1、Jaccard；有效评估数与异常数；重复实验均值和标准差。
- 每阶段耗时、峰值内存/显存，以及截断和标签映射异常的说明。
- Nomic 模型和自定义代码所用的缓存 revision。`prepare_embedding.py` 可单独验证 256 维输出并记录模型快照；正式归档还应保存完整缓存或其哈希清单。

运行结束后执行 `WebSpotter-work/.venv/bin/python WebSpotter-work/collect_results.py`，自动生成仅包含全量实验的 results.csv 和 summary.json；只有通过有效样本数检查的结果才参与均值汇总。小样本结果需显式添加 `--include-smoke`，保存在独立文件。

官方 artifact 的初步验收目标为 FPAD 的 P/R/F1 > 0.98、FPAD-OOD > 0.96；这些是作者预期，不是本项目已取得的结果。

## 已发现的数据边界

按本次官方代码及完整数据运行 audit_semantics.py：FPAD 训练/测试分别有 38/16 条攻击请求未映射出恶意 MSU，OOD 有 185 条；OOD 另有 36 条攻击至少一个恶意 MSU 完全位于 700 字符截断之后。它们是当前解析与标签映射结果，尚不能据此认定原始数据标注错误。忠实复现时保留原样，不为提高指标删样本。若后续分析并修正，应单列改动版本及对照结果。

按 method/url/body 完全一致进行的检查没有发现训练/测试重叠，但没有据此证明载荷模板不重叠；OOD 的泛化结论仍需按论文构造方式解释。
