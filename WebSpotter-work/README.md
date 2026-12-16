# WebSpotter 复现工作区

目标：先验证 NDSS 2026 WebSpotter 原版方法，再决定工控迁移方向。当前尚无正式复现实验结论。

本机小规模全流程已通过，实际设置、结果与未完成事项见 [STATUS.md](STATUS.md)。按最新要求暂不使用服务器。

2026-12-16 已完成 [四条请求逐模块追踪与三种特征消融](analysis/trace-ablation/逐模块追踪与消融解读.md)，含实际输入输出、源码对应、成功/失败案例及固定样本的三组森林种子对比。可运行 trace_ablation.py 复做数值实验，再运行 make_trace_report.py 生成讲解。

## 来源与版本

- [论文](https://www.ndss-symposium.org/wp-content/uploads/2026-s1029-paper.pdf)
- [官方源码与复现说明](https://github.com/Sec-AI-research/WebSpotter)
- [归档 DOI](https://doi.org/10.5281/zenodo.16978408)，本次尚未核查归档下载内容。
- 核查日期：2026-12-15。初次远程审查时 main 指向 `5cdebaa9738b94bccef22c6d88092e2f142162a2`；每次实际运行的 commit 和数据 SHA256 另存于 runs 下 manifest-rate*.json。
- 官方仓库保存在同级 `WebSpotter-reproduction/`，辅助脚本、独立环境和结果保存在本目录。

## 两个运行级别

`smoke`：每类最多 100 条训练请求、10 条测试请求；训练 1 轮；位置标注抽样率 10%。只检查训练、归因、文本编码和随机森林定位能否连通，**不能作为论文结果**。

`full`：使用官方 FPAD 全量划分，训练 10 轮，位置标注率默认 1%，保留 700 字符输入、512 维检测嵌入、50 点 IG、10 维重要性特征、256 维 Nomic 语义特征及 RF 默认参数。FPAD-OOD 单独运行，沿用 FPAD 检测器及训练归因数据。运行前不要把 smoke 模型或 scores 复制到 full 目录。

从组会分享目录执行：

```bash
WebSpotter-work/.venv/bin/python WebSpotter-work/reproduce.py --mode smoke
WebSpotter-work/.venv/bin/python WebSpotter-work/reproduce.py --mode full
WebSpotter-work/.venv/bin/python WebSpotter-work/reproduce.py --mode full --stage ood
```

可用 `--stage train|attribute|localize|ood` 分阶段运行；各阶段依赖前序文件。每次运行均覆盖该阶段日志，避免并发使用相同 mode/seed 输出目录。正式多次实验应分别设置检测器与定位随机种子，记录均值、标准差及单次结果，不把文件名中的 42 当成真实种子。多标注率实验用 `--sample-rate`，不同标注率的定位日志、预算记录和结果分别保存。

`launch.py` 只限制 CPU 线程并调用原脚本。训练显式使用 `--num_workers 0`，避免上游顶层执行脚本在 macOS 的多进程 spawn 下重复启动；没有改模型、梯度或定位算法。上游训练把模型文件名后缀固定为 42，本项目按实际保存名引用。

## 环境

本机使用系统 Python 3.9.6 创建本目录 `.venv`；不使用默认 Python 3.14。`requirements-macos.txt` 保留官方版本，只去掉 Linux/NVIDIA 专用的 `nvidia-*` 和 `triton`。原仓库 requirements.txt 保持不动。在 Linux NVIDIA 服务器上优先使用官方 Python 3.9 环境及官方依赖。

```bash
/usr/bin/python3 -m venv WebSpotter-work/.venv
WebSpotter-work/.venv/bin/python -m pip install -r WebSpotter-work/requirements-macos.txt
```

原文 artifact 要求至少 16GB 内存，推荐 NVIDIA GPU（约 12GB 显存），作者使用 RTX 4090 24GB。Mac 默认回退 CPU，尚未做 MPS 适配。完整运行耗时必须实测，不能套用作者 GPU 时间。首次定位会下载 Nomic 模型并执行其模型代码（上游 `trust_remote_code=True`）；模型 revision 和文件哈希还需在正式报告前补记，以便长期复现。

## 已核查的复现细节

数据实际含五个检测类别（0 正常，1–4 攻击类别），本项目保留原标签，不擅自合并为二分类。FPAD 训练集为 37,779 条（其中攻击 24,739 条），测试集为 16,197 条（其中攻击 10,609 条）；FPAD-OOD 测试集 21,180 条，全部为攻击。OOD 单独不能衡量检测器对正常流量的误报率。完整统计见 data-audit.json。

1. 官方一键脚本 `run_webspotter.py` 预期 `...-None-0.pth`，而 `classification/run.py` 实际保存 `...-None-42.pth`。使用本项目分阶段入口绕过文件名不一致。
2. 检测器默认 seed=0，归因默认 seed=42，定位默认 seed=888。论文 README 指出结果为三次不同随机种子的平均；具体种子组合不能从文件名推断。
3. 位置标注率小于 100% 时，`get_binary_dataset_plus` 优先挑最高分至少为次高分两倍的请求，并按 `int(len(dataset)*sample_rate)` 决定目标数量。必须核算实际有分数、实际入选和有效标注请求数，不能只把命令行 0.01 解释为攻击请求均匀随机抽样。
4. 归因针对真实标签非 0 的请求，目标为检测器预测类别；不是仅对检测正确的攻击归因。正常请求没有 importance_scores，定位评估会跳过。应分别报告原版条件定位指标与包含漏检、误报的端到端效果。
5. 上游 IG 使用 LayerIntegratedGradients、multiply_by_inputs=True、n_steps=50；默认 abs_dot 分支实际是对已乘输入的归因按嵌入维度求和，没有再次取绝对值。不要因参数名称而修改公式或再次乘 embedding。
6. 上游 IG 未显式传 baseline；TextCNN 使用 padding_idx=0。本机已验证所训练的小样本模型 PAD ID 为 0 且该嵌入全为零；正式模型仍需保留对应检查记录。
7. 上游训练与评估会忽略部分异常；本项目发现定位日志出现 `Error processing item` 时判为失败。还需独立核查生成样本数及有效评估样本数，防止无声丢样本。
8. 上游逐请求计算定位指标再求平均。复现实验按原版口径报告，额外 micro 指标应单列，避免混用。
9. 上游训练过程中用官方测试集逐轮评估，并据此保存最佳模型。忠实复现时记录这一事实；后续研究应增加验证集，并让测试集只参与最终评估。

## 正式验收顺序

1. 完成小规模全链路检查，检查模型、分数文件、定位日志和有效样本数量。
2. 全量 FPAD，1% 位置标注；官方 artifact 预期 Precision、Recall、F1 均高于 0.98。偏离先排查实现与数据口径，不以调测试集的方式追数字。
3. 使用 FPAD 检测器与训练分数评估 FPAD-OOD；官方 artifact 预期以上三项均高于 0.96。不要用 OOD 测试标签训练或调参。
4. 更换随机种子重复，补齐有效标注数量、Precision、Recall、F1、Jaccard、运行时间、内存及跳过样本数。
5. 复现不同标注率，并做 score_sort、textemb、完整融合特征的对比；单点梯度/无定位模型消融必须核对论文具体定义，不能随意替代。
6. 再扩展 CSIC、PKDD、CVE 和规则生成。当前辅助入口仅覆盖 FPAD/FPAD-OOD，不宣称已覆盖全部论文实验或全部对比方法。

## 工控迁移预留

当前暂不选工控数据、不改变原版模型。之后保留“检测器归因 → 领域语义单元对齐 → 少量定位标签训练定位器”这条思路。

若选择协议流量：定位单元可能需要组合功能码、地址、寄存器值与请求/响应上下文；同一数值是否危险往往依赖设备权限和运行状态，需验证独立字段假设。

若选择过程时序：候选单位为设备/变量在时间区间内的行为，需要同时考虑时滞、拓扑、物理约束。攻击直接操纵点、受影响变量、模型归因高分变量是三种不同标签，必须明确研究目标和真值。

研究增量应通过实验验证：领域语义与上下文是否改善定位、低标注是否成立、跨攻击/设备/工况是否泛化，以及定位能否辅助操作人员分析。自然语言文本嵌入不能直接假定适合工控数值语义；定位结果也不能直接宣称为物理因果根因。
