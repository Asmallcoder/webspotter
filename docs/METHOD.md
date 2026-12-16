# WebSpotter 方法原理与代码对照

[部署与运行说明](../README.md) · [核心代码逐段解读](CODE_WALKTHROUGH.md) · [逐请求数值讲解](../WebSpotter-work/analysis/trace-ablation/逐模块追踪与消融解读.md) · [实验原始指标](../WebSpotter-work/analysis/trace-ablation/ablation.csv)

本文说明 WebSpotter 从请求检测到恶意位置定位的计算过程，并把各模块对应到仓库中的代码。环境安装、启动命令和日志排查见[部署说明](../README.md)。

## 1. 任务：把请求级告警变成字段级位置

检测器回答一条请求属于正常还是某种攻击类别；定位器进一步指出哪些 HTTP 语义单元包含恶意内容。本仓库的 FPAD 检测器保留五个类别：0为正常，1—4为攻击类别。定位输出则为每个待定位语义单元的0/1标签，一条请求可以有多个恶意位置。

WebSpotter 在已有检测器上提取归因线索，把归因重新对齐到 HTTP 结构，再与字段文本表示融合，训练轻量定位器。归因提供检测器的决策信息，文本分支提供目标字段的内容信息。

```mermaid
flowchart TD
    A[原始 HTTP 请求] --> B[HTTP 解析与字符/MSU对齐]
    B --> C[字符 ID 与512维检测器 embedding]
    C --> D[TextCNN 输出五分类 logits]
    C --> E[预测类别 logit 的积分梯度]
    D --> E
    E --> F[嵌入归因→字符分数→MSU分数]
    F --> G[目标MSU及兄弟MSU的10维重要性特征]
    B --> H[目标MSU文本→Nomic 256维表示]
    G --> I[拼接266维定位特征]
    H --> I
    I --> J[随机森林输出各MSU的0/1标签]
```

这里有两套独立的模型与表示：

| 项目 | 检测器分支 | 定位文本分支 |
|---|---|---|
| 输入单位 | 整条请求的字符序列 | 一个MSU的文本 |
| 模型 | 已训练的TextCNN | 预训练Nomic文本编码器 |
| embedding | 每个字符512维 | 每个MSU最终256维 |
| 用途 | 请求分类，并计算梯度归因 | 为定位器补充字段内容特征 |

## 2. HTTP 语义单元与字符序列

核心代码：[get_http_level_split](../WebSpotter-reproduction/core/preprocess/tokenize_with_alignment.py#L156)、[char_tokenizer_with_http_level_alignment](../WebSpotter-reproduction/core/preprocess/tokenize_with_alignment.py#L254)。

MSU是按HTTP结构划分的语义单元。FPAD当前调用路径依次处理请求方法、URL路径片段、query键值项和body键值项；非表单body整体作为一个单元。这条实际路径不包含请求头，PKDD使用另外的包含header的分词路径。

处理过程为：先划分单元，再对每个单元调用`unquote_plus`解码，最后转成字符并按单元顺序拼接。输出保留两份信息：

```text
tokens = 扁平字符序列
alignment = [(第0个MSU文本, 其字符列表), (第1个MSU文本, 其字符列表), ...]
```

因此，累计各单元字符数就能得到它在模型输入序列中的区间。这个区间属于预处理后的字符序列，和原始HTTP字节偏移不同。例如URL编码被解码后，字符数量会变化。

[tokenize.py](../WebSpotter-reproduction/core/preprocess/tokenize.py) 用训练数据建立字符词表，保留`PAD=0`和`UNK=1`。测试时复用模型保存的词表；未知字符进入UNK，不重新建立测试词表。默认长度为700字符，短序列补PAD，长序列截断。

## 3. TextCNN 检测器

核心代码：[model/cnn/textcnn.py](../WebSpotter-reproduction/model/cnn/textcnn.py)。

| 步骤 | 本仓库模型的张量形状或操作 |
|---|---|
| 字符ID | `[batch,700]` |
| embedding查表 | `[batch,700,512]` |
| 四组卷积 | 每组128个卷积核，分别覆盖3/4/5/6个字符 |
| 序列最大池化 | 每组得到128维向量 |
| 拼接 | `[batch,512]` |
| fc1 | `[batch,256]` |
| fc2 | `[batch,5]` logits |

本次权重对应`dropout=0`。实际源码在卷积后和fc1后没有额外ReLU，数值追踪按该实现重建前向过程。

`argmax`选择预测类别。softmax用于展示类别分数，后续归因的目标是预测类别对应的logit。真实类别、预测类别和归因目标需要分别记录：如果检测器误判，归因仍然解释它实际预测的类别。

## 4. 积分梯度：从 embedding 提取决策贡献

核心代码：[initialize_explanation_method](../WebSpotter-reproduction/localization/post_explain/explain.py#L14)、[perform_explanation](../WebSpotter-reproduction/localization/post_explain/explain.py#L181)。

上游的关键调用是：

```python
lig = LayerIntegratedGradients(net, net.embedding, multiply_by_inputs=True)
outputs = net(input_data)
pred_label = outputs.argmax(dim=1).item()
attributions = lig.attribute(input_data, target=pred_label, n_steps=50)
```

设请求embedding为E，基线为E₀，固定解释类别为c。沿着`E₀+α(E−E₀)`从基线走到真实输入，计算目标logit对各embedding坐标的梯度，然后积分：

```text
平均梯度 Ḡ[t,d] ≈ Σq wq · ∂fc(E₀+αq(E−E₀))/∂E[t,d]
坐标归因 A[t,d] = (E[t,d]−E₀[t,d]) · Ḡ[t,d]
```

当前调用没有显式传baseline，Captum使用全0输入ID作为基线。本次模型的PAD embedding全为零，所以对应E₀=0。当前Captum默认使用50点Gauss–Legendre求积，各节点权重不同；它不是均匀取50个点后直接做算术平均。

正归因表示该坐标提高目标类别logit，负归因表示降低它。插值发生在连续embedding空间中，中间点不对应真实HTTP请求。归因是检测器决策贡献，不是字段恶意概率。

### 一个实际坐标

在案例1的字符位置218、embedding第409维：

```text
字符：O
E = −2.340131998
Ḡ = −0.003869519
A = E × Ḡ = +0.009055185
```

完整50个节点及其梯度在[案例1 trace.json](../WebSpotter-work/analysis/trace-ablation/case-1-request-0/trace.json)中。分析脚本独立重建50点加权积分，再与Captum输出逐坐标比较；本次四条案例的最大重建误差均为0。

完整性检查比较`ΣA`与`fc(E)−fc(E₀)`。两者接近说明数值链路一致，不直接证明字段定位具有攻击因果意义。

## 5. 从归因矩阵回到 HTTP 字段

核心代码：[calculate_token_importances](../WebSpotter-reproduction/localization/post_explain/explain.py#L155)、[aggregate_token_importance](../WebSpotter-reproduction/localization/post_explain/explain.py#L130)。

归因张量形状为`[1,700,512]`。默认分支先对每个字符的512个嵌入维求和，再根据alignment对同一MSU中的字符分数求和：

```text
字符分数 s[t] = Σd A[t,d]
MSU分数 S[j] = Σt属于MSU j s[t]
```

名为`abs_dot`的分支实际执行`char_attributions.sum().item()`，没有取绝对值。由于`multiply_by_inputs=True`已经包含embedding差值，聚合时也不能再乘一次embedding。

求和保留正负贡献并允许抵消。一个真实恶意字段可以有负归因，尤其当检测器解释目标并非真实攻击类别时。截断之后的字符无法影响检测器，即使原始数据仍保留该位置的标签。

## 6. 定位特征与随机森林

核心代码：[binary_feature.py](../WebSpotter-reproduction/localization/binary_based/binary_feature.py)、[local_embedding.py](../WebSpotter-reproduction/localization/binary_based/local_embedding.py)、[binary_model.py](../WebSpotter-reproduction/localization/binary_based/binary_model.py)。

### 6.1 重要性特征：10维

对目标MSU j，第0维是自身分数S[j]；删除该单元后，将其他单元的带符号分数降序排列，取前9个，不足时补0。

```text
I[j] = [S[j], top1(兄弟单元), ..., top9(兄弟单元)]
```

兄弟单元可以包含请求方法。它提供同一请求内的相对背景，但不保留这些兄弟字段各自的完整文本。

### 6.2 文本特征：256维

输入为`classification: `加目标MSU的解码文本。原实现调用Nomic编码后做layer_norm，截取前256维，再L2归一化。文本分支编码的是目标单元，而非整条请求。

### 6.3 融合与预测

三种设置为：

| 设置 | 原代码参数 | 定位输入 |
|---|---|---|
| 仅重要性 | `score_sort` | 10维 |
| 仅文本 | `textemb` | 256维 |
| 融合 | `score_sort_with_textemb` | 直接拼接为266维 |

随机森林对每个待定位单元输出0/1。官方定位代码跳过第0个MSU（请求方法），最后为它固定补0。真实位置标签只参与训练和评价，没有拼入测试特征。

`predict_proba`是森林对类别的估计，不应等同于校准后的安全风险概率。多字段攻击或被路径分隔符切开的载荷，需要保留多个预测位置。

## 7. 训练、抽样和评价口径

位置标注训练集由MSU特征和0/1标签组成。当前官方实现中，小于100%的标注比例会优先抽取最高归因分数至少为次高分数两倍的请求，并按全部请求数计算目标样本量。因此本轮`sample_rate=0.1`得到50条带归因攻击请求，占400条可用攻击请求的12.5%。

随后保留正类字段并抽取负类字段，得到63正、63负，共126个训练MSU。三种特征设置严格复用同一批请求、同一批平衡后字段及其顺序。

评价沿用原版逻辑：先对一条请求内部的MSU预测计算Precision、Recall、F1和Jaccard，再对40条带归因的攻击请求取平均。正常请求没有进入这组条件定位指标，因此它和检测器分类F1、端到端系统效果是不同的评价对象。

随机森林默认的`max_features="sqrt"`使不同输入维数对应不同的候选分裂特征数。本轮对比描述默认定位器下的特征效果，未单独剥离这一模型配置因素。

## 8. 本次受控消融结果

本轮用同一个检测器、同一批50条标注攻击请求、同一批126个训练字段（63正、63负）和40条攻击测试请求，分别比较三种特征。三个种子改变的是森林随机性，训练请求和字段平衡保持固定。

| 特征 | 实现参数 | 维数 | 定位F1均值 ± 样本标准差 | Jaccard均值 |
|---|---|---:|---:|---:|
| 仅重要性 | `score_sort` | 10 | 0.619773 ± 0.012807 | 0.555808 |
| 仅文本 | `textemb` | 256 | 0.780179 ± 0.031346 | 0.709144 |
| 融合 | `score_sort_with_textemb` | 266 | **0.852091 ± 0.002900** | **0.805188** |

融合组在森林种子888时的F1为0.851172，与此前直接运行官方定位脚本一致。四条案例展示了两类特征如何互补，也保留了一个文本分支正确而融合漏报的案例，帮助定位适用条件。

定位指标先在每条请求内部计算，再对40条攻击请求取平均。它和检测器的五分类F1是不同指标。“仅文本”组仍使用相同的归因引导标注样本，因此这里比较的是固定采样策略下的特征作用。

本轮公开结果是小规模机制验证。论文的全量FPAD、1%标注、FPAD-OOD结论以及工控迁移效果需要对应实验进一步验证。

## 9. 四条案例说明了什么

| 案例 | 请求索引 | 观察到的现象 |
|---|---:|---|
| [案例1](../WebSpotter-work/analysis/trace-ablation/case-1-request-0/trace.json) | 0 | ciudad字段归因为正；文本分支漏报，融合正确定位 |
| [案例2](../WebSpotter-work/analysis/trace-ablation/case-2-request-4/trace.json) | 4 | 检测类别误判；融合减少仅重要性产生的误报，但仍保留部分误报 |
| [案例3](../WebSpotter-work/analysis/trace-ablation/case-3-request-19/trace.json) | 19 | 真实恶意字段对误判类别的归因为负；文本正确，融合反而漏报 |
| [案例4](../WebSpotter-work/analysis/trace-ablation/case-4-request-16/trace.json) | 16 | 一个载荷跨两个MSU；融合找全两段并减少文本分支的误报 |

这些案例用于理解中间机制。总体结果由完整的40条攻击测试请求计算，案例不是额外的独立测试集。逐字符、逐字段和积分坐标的完整数字见[逐请求数值讲解](../WebSpotter-work/analysis/trace-ablation/逐模块追踪与消融解读.md)。

## 10. 核心文件与计算职责

| 阶段 | 文件 | 输入 | 负责的工作 | 输出 |
|---|---|---|---|---|
| 数据读取 | [core/inputter/HTTPDataset.py](../WebSpotter-reproduction/core/inputter/HTTPDataset.py) | JSONL 请求 | 将每行转成 `RequestInfo`，保留类别与位置标签 | `HTTPDataset` 对象 |
| HTTP 切分 | [core/preprocess/tokenize_with_alignment.py](../WebSpotter-reproduction/core/preprocess/tokenize_with_alignment.py) | method/url/body | 按结构切分 MSU，URL 解码，生成字符序列及 MSU 对齐 | 字符列表、alignment |
| 词表与 ID | [core/preprocess/tokenize.py](../WebSpotter-reproduction/core/preprocess/tokenize.py) | 训练字符及词表 | 建立 PAD/UNK 和字符 ID，补齐或截断到700字符 | 整数序列 |
| 训练入口 | [classification/run.py](../WebSpotter-reproduction/classification/run.py) | train/test、超参数 | 设置种子、构建数据加载器、检测器和优化器 | 训练过程与模型文件 |
| 检测器结构 | [model/cnn/textcnn.py](../WebSpotter-reproduction/model/cnn/textcnn.py) | 字符 ID | 512维 embedding、四组卷积与池化、全连接输出 | 五分类 logits |
| 优化与评估 | [classification/train.py](../WebSpotter-reproduction/classification/train.py)、[test.py](../WebSpotter-reproduction/classification/test.py) | 检测器与数据批次 | 逐轮优化、计算分类指标、按原逻辑记录最佳结果 | 分类日志、最佳参数 |
| 模型保存/加载 | [classification/utils.py](../WebSpotter-reproduction/classification/utils.py) | 参数、词表、配置 | 将词表和参数与模型权重一起保存，后续按同样设置恢复 | `.pth` 检测器快照 |
| 归因入口 | [localization/post_explain/run_explain.py](../WebSpotter-reproduction/localization/post_explain/run_explain.py) | 检测器、请求数据 | 对真实标签非0的请求计算归因并写回数据 | `*.jsonl_withscore`、`results.txt` |
| 归因计算与聚合 | [localization/post_explain/explain.py](../WebSpotter-reproduction/localization/post_explain/explain.py) | ID、embedding、预测类别 | 50点IG，嵌入维→字符→MSU聚合，并提供真值映射接口 | MSU重要性分数 |
| 位置真值映射 | [localization/post_explain/metrics.py](../WebSpotter-reproduction/localization/post_explain/metrics.py) | 原始location标签、MSU文本 | 将攻击位置标签匹配到解析后的语义单元 | MSU的0/1真值 |
| 定位入口 | [localization/binary_based/run.py](../WebSpotter-reproduction/localization/binary_based/run.py) | 带归因训练/测试文件 | 初始化文本模型、采样、训练定位器并评价 | 定位日志和逐请求结果 |
| 特征与采样 | [binary_feature.py](../WebSpotter-reproduction/localization/binary_based/binary_feature.py) | MSU文本、分数、位置标签 | 选择位置标注请求、构造10/256/266维特征、平衡字段类别 | 定位器训练样本 |
| 文本编码 | [local_embedding.py](../WebSpotter-reproduction/localization/binary_based/local_embedding.py) | `classification: ` + MSU文本 | Nomic编码、归一化及截取256维，并缓存相同文本 | 256维文本向量 |
| 定位器 | [binary_model.py](../WebSpotter-reproduction/localization/binary_based/binary_model.py) | 字段特征 | 训练随机森林，输出逐字段0/1标签 | 预测标签与分析日志 |
| 定位指标 | [binary_utils.py](../WebSpotter-reproduction/localization/binary_based/binary_utils.py) | 预测与位置真值 | 逐请求计算并平均 P/R/F1/Jaccard | 定位指标 |
| 本项目启动适配 | [launch.py](../WebSpotter-work/launch.py) | 原脚本路径及参数 | 限制CPU线程后运行官方脚本；训练显式使用worker=0 | 上述脚本的原生输出 |

规则生成的应用代码位于[rule_generation/extract_rule.py](../WebSpotter-reproduction/rule_generation/extract_rule.py)：它读取定位日志，提取预测恶意片段、聚类相似载荷、生成公共模式，再输出候选WAF规则。本轮公开验证覆盖检测、归因、定位与特征消融；规则部署及防护效果评价属于后续应用实验。

## 11. 原论文与实现来源

论文：**Achieving Interpretable DL-based Web Attack Detection through Malicious Payload Localization**，NDSS 2026，[DOI](https://doi.org/10.14722/ndss.2026.231029)。官方代码固定版本为`5cdebaa9738b94bccef22c6d88092e2f142162a2`，信息见[UPSTREAM.json](../UPSTREAM.json)。

本项目新增环境适配、运行入口、固定样本消融、数值重建及中文讲解，保留原作者MIT许可。归属和复现范围见[NOTICE.md](../NOTICE.md)。
