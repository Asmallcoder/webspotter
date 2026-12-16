"""Build a code-linked Chinese explanation from measured traces and ablations."""
import ast
import csv
import html
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent / 'WebSpotter-reproduction'
OUT = HERE / 'analysis/trace-ablation'
traces = json.loads((OUT / 'traces.json').read_text())
summary = json.loads((OUT / 'ablation_summary.json').read_text())
manifest = json.loads((OUT / 'manifest.json').read_text())
identities = json.loads((OUT / 'sample_identities.json').read_text())
raw_results = list(csv.DictReader((OUT / 'ablation.csv').open()))
names = {'score_sort': '仅重要性', 'textemb': '仅文本', 'score_sort_with_textemb': '融合'}

def source(path, name):
    file = REPO / path
    nodes = ast.walk(ast.parse(file.read_text()))
    line = next(node.lineno for node in nodes if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name)
    return f'[{path} · {name}]({Path(os.path.relpath(file, OUT)).as_posix()}#L{line})'

def cell(value):
    return html.escape(str(value)).replace('|', '&#124;').replace('\n', '↵').replace('\r', '')

def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
        ['| ' + ' | '.join(cell(v) for v in row) + ' |' for row in rows])

def vector(values):
    return '[' + ', '.join(f'{v:.6f}' for v in values) + ']'

parts = ['# WebSpotter：四条请求逐模块追踪与三种特征消融\n',
'''日期：2026-12-16。全部实验在本机 CPU 运行，使用已有模型、已有归因和离线 Nomic 缓存。

这份材料围绕真实输入输出说明实现。检测器仍是 500 条训练请求、1 轮训练的小规模模型；结果用于理解机制，尚不能代替论文全量复现。四条案例根据已完成的测试结果有目的地选出，用于教学与失败分析；整体指标来自全部 40 条带归因的攻击请求，不是只在这四条上计算。

## 1. 先把两种模型、两种嵌入分清

检测器 TextCNN 接收一条请求的字符序列，输出五个类别的 logit。其 **512 维字符 embedding** 是检测器训练得到的，梯度归因也在这一空间计算。

定位器 RandomForest 接收单个 MSU 的特征，输出该 MSU 是否恶意。其 **256 维文本 embedding** 来自另外的预训练 Nomic 模型，编码对象是一个字段/路径片段，和前面的字符 embedding 不是同一套参数。

主链路如下：

```text
请求 method/url/body
    → 按 HTTP 结构切分 MSU，同时将各 MSU 解码为字符
    → 字符 ID [1,700] → 检测器 embedding [1,700,512]
    → TextCNN logits [1,5] → 选择预测类别 c
    → 对类别 c 的 logit 做 50 点 LayerIntegratedGradients
    → 嵌入维归因 [1,700,512] → 字符分数 [700] → MSU 分数 [J]
    → 每个待定位 MSU：重要性向量 [10] + Nomic 文本向量 [256]
    → 随机森林输入 [J−1,266] → 各 MSU 的 0/1 标签
```

J 是该请求的语义单元数。上游定位代码跳过第 0 个 MSU（请求方法），最终为它固定补 0。真值位置标签用于训练和评价，不作为测试阶段定位特征。

## 2. 每一步的代码、输入输出和原理

### 2.1 HTTP 结构解析与字符对齐
''',
source('core/preprocess/tokenize_with_alignment.py', 'get_http_level_split') + '\n\n' +
source('core/preprocess/tokenize_with_alignment.py', 'char_tokenizer_with_http_level_alignment'),
'''

输入是 RequestInfo 对象。FPAD 当前实际路径依次取 method、URL 路径片段、query 的键值项和 body 的键值项；非表单 body 会整体成为一个单元。这条路径不包含 HTTP header，也没有使用文件里其他未被调用的 JSON/multipart 解析函数。

先按 `/`、`&` 等结构划分，再对每个 MSU 调用 `unquote_plus`：百分号编码被解码，`+` 变成空格，无法按 UTF-8 解码的字符显示为 `�`。案例里已有的 `�` 保留原样，不擅自修正。把每个解码单元转成字符，再按 MSU 顺序拼接，保留每个单元的字符数。当前实现是直接拼接单元字符，没有另外插入分隔符。

输出同时有扁平字符列表和 `alignment=[(MSU文本, 该单元字符列表), …]`。因此可以通过累计长度，将后面的字符归因准确汇总回 MSU。这里的区间指预处理后序列中的字符区间，不是原始 HTTP 字节偏移；URL 编码会改变两者的对应关系。

### 2.2 字符 ID、补齐和截断
''', source('localization/post_explain/explain.py', 'tokens_to_padded_indices'),
'''

使用训练时保存的 word2id，而非在测试集重新建词表。PAD=0、UNK=1；已知字符转换为其 ID，未知字符映射到 UNK。长度不足 700 时在尾部补 0，超过时截断。输出是整数张量 `[1,700]`。

原始字符数、未知字符数、补齐/截断数、前 20 个字符与 ID，均在后面的四条案例中给出。截断后的内容即使仍有原始位置标签，也不能再影响检测器。

### 2.3 检测器前向计算
''', source('model/cnn/textcnn.py', 'TextCNN'),
'''

输入 ID 先查表得到 `[1,700,512]`。四组卷积核覆盖 3/4/5/6 个字符，每组 128 个卷积核；卷积后长度分别为 698/697/696/695。各组沿序列做最大池化，得到四个 128 维向量，拼接成 512 维，再经 fc1 得到 256 维，fc2 得到 5 个 logit。

本次权重对应 dropout=0。源码中卷积后和 fc1 后没有额外 ReLU；讲解和数值重建均遵照实际实现。另用同一组层从 embedding 直接前向，验证结果与原始 `net(input_ids)` 一致。

argmax 决定预测类别；softmax 只用于展示类别分数。后续 IG 解释的目标是 **预测类别对应的 logit**，不是 softmax 概率，也不是直接强制使用真实攻击类别。

### 2.4 embedding 归因：实际积分了什么
''', source('localization/post_explain/explain.py', 'initialize_explanation_method') + '\n\n' +
source('localization/post_explain/explain.py', 'perform_explanation'),
'''

上游调用的关键部分为：

```python
lig = LayerIntegratedGradients(net, net.embedding, multiply_by_inputs=True)
outputs = net(input_data)
pred_label = outputs.argmax(dim=1).item()
attributions = lig.attribute(input_data, target=pred_label, n_steps=50)
```

未显式传 baseline 时，输入基线为全 0 ID。本次模型 PAD=0 且 PAD embedding 全为零，因此其 embedding 基线 E₀ 为零。固定目标类别 c 后，沿 `E(α)=E₀+α(E−E₀)` 计算梯度。这里每个插值点不是合法的新 HTTP 请求，而是模型连续 embedding 空间中的中间状态。

```text
平均梯度 Ḡ[t,d] ≈ Σq wq · ∂fc(E₀+αq(E−E₀))/∂E[t,d]
嵌入归因 A[t,d] = (E[t,d]−E₀[t,d]) · Ḡ[t,d]
```

**实际 Captum 默认是 50 点 Gauss–Legendre 求积**，节点和权重不等于简单的均匀 k/50 平均。本次导出了全部 αq、wq 以及一个具体坐标的 50 个梯度，并独立按上述公式重建 A，再与 Captum 输出逐项核对。

正归因表示该坐标提高目标类别 logit，负归因表示降低它。它们描述检测器的决策贡献，不直接等于字段恶意概率。若检测类别有误，IG 忠实解释的是这个误判类别；案例 2、3 正好展示这一问题。

完整性检查比较 `ΣA` 与 `fc(E)−fc(E₀)`。差值反映数值积分误差；它接近零说明数值链路一致，不能单凭这一点证明解释具有攻击因果意义。

### 2.5 从 512 维归因回到字符、再回到 MSU
''', source('localization/post_explain/explain.py', 'calculate_token_importances') + '\n\n' +
source('localization/post_explain/explain.py', 'aggregate_token_importance'),
'''

默认 `abs_dot` 分支实际代码为 `char_attributions.sum().item()`。A 已包含 embedding 乘平均梯度，因此先对 512 个嵌入维求和，得到每个字符的分数，再按 alignment 对该单元的字符分数求和：

```text
字符分数 s[t] = Σd A[t,d]
MSU 分数 S[j] = Σt属于该MSU s[t]
```

这条分支没有取绝对值，也不能再乘一次 embedding。MSU 求和允许正负贡献抵消。四条案例都重新计算了这些分数，与上一次保存的归因文件逐项比较。

### 2.6 两类定位特征如何构造
''', source('localization/binary_based/binary_feature.py', 'get_binary_sample') + '\n\n' +
source('localization/binary_based/local_embedding.py', 'predict_batch'),
'''

对目标 MSU j，10 维重要性特征的第 0 维是 S[j]，其余是删除目标后、按带符号分数从大到小排序的前 9 个兄弟单元分数；不足 9 个时补 0。兄弟单元中可以包含请求方法，即使方法自身不参与定位预测。排序依据是原始分数，不是绝对值，也不是字段在请求中的位置。

文本分支输入是 `classification: ` 加目标 MSU 解码文本。Nomic 产生文本表示，随后按原代码做 layer_norm、截取前 256 维并 L2 归一化。因此只有目标单元进入文本编码器；请求内其他单元的线索主要通过重要性向量传入。

三种设置分别是 `score_sort`（10 维）、`textemb`（256 维）、`score_sort_with_textemb`（前两者直接拼接，266 维）。本次对训练和测试矩阵都验证了融合的前 10 列、后 256 列分别与两个单独设置完全相等。

### 2.7 随机森林定位与评价
''', source('localization/binary_based/binary_model.py', 'predict_request_with_tokeninfo') + '\n\n' +
source('localization/binary_based/binary_utils.py', 'analyze_location_accuracy'),
'''

每个待定位 MSU 作为一条样本。随机森林输出 0/1；表中的 RF 分数来自 `predict_proba`，是森林叶节点类别估计的汇总，不应当作校准后的安全风险概率。方法单元固定补 0。

位置真值通过数据集 location 标签与解析后的 MSU 匹配。例如 `<ModifiedURLkey>ciudad` 对应 ciudad 参数，`<Path>…` 会进一步按路径片段匹配。位置标签没有被拼入定位器输入。

评价遵循原版：先对每条请求的 MSU 标签计算 Precision/Recall/F1/Jaccard，再对 40 条攻击请求取平均。正常请求没有原版归因文件，未进入这里的定位指标。不能将该 F1 当作检测器分类 F1，或当作整套系统的端到端指标。

## 3. 四条请求的真实输入输出

下面的请求索引从 0 开始，指固定的 50 条小样本测试集。案例选择发生在整体评价之后，目的在于展示不同机制。完整字符 ID、embedding、平均梯度、归因及 266 维特征存入每条案例的 tensors.npz；trace.json 保存所有 MSU、50 点积分坐标和预测结果。
''']

case_notes = {
    0: 'ciudad 是唯一真值恶意字段，归因显著为正。仅文本在本例漏掉 ciudad，还误报 password、email、B1；融合正确定位 ciudad。说明本轮检测器给出的归因线索可以补充小样本文本定位器。',
    4: '真实攻击类别为 2，检测器预测为 4，所以这里解释的是类别 4 的 logit。仅重要性把 15 个非方法单元判为恶意；融合减少了大量误报，并找到了真实路径单元，但仍误报 email 与 B1，F1 只有 0.5。不能把“融合改善”写成“完全修正”。',
    19: '真实类别 3 被预测成 4；真实恶意 direccion 字段的归因为负。仅文本正确定位了该字段，融合却漏报 direccion 并误报 email，F1=0。这是融合在单例上反而变差的直接证据；40 条上的平均提升不保证逐条提升。是否主要由类别误判导致，需要额外更换归因目标的对照才能判定，本轮不作因果断言。',
    16: '一个原始攻击路径被 `/` 分成两个真值恶意 MSU。第二段分数为负，仅重要性漏掉它；仅文本找全两段但误报 pagar.jsp；融合找全两段且消除了该误报。这展示了“一个载荷跨多个语义单元”的情况，不应把分数最高的单一字段当作全部攻击位置。'
}
for trace in traces:
    n, index = trace['case_number'], trace['test_index']
    case_dir = OUT / f'case-{n}-request-{index}'
    reason = trace['reason'].replace('融合修正仅重要性特征的定位错误', '融合改善仅重要性特征的定位结果，仍保留误报')
    parts += [f'\n### 案例 {n}：请求 {index} — {reason}\n',
        f'[完整 trace.json]({case_dir.relative_to(OUT) / "trace.json"}) · [完整张量 tensors.npz]({case_dir.relative_to(OUT) / "tensors.npz"})\n',
        '原始数据字段（来自数据集，并未执行请求）：\n\n````json\n' + json.dumps(trace['raw_request'], ensure_ascii=False, indent=2) + '\n````\n',
        table(['阶段', '本条请求的实际输出'], [
            ['字符处理', f"{trace['token_count']} 个字符；补齐 {trace['padding_count']}，截断 {trace['truncated_count']}，UNK {trace['unknown_count']}"],
            ['前20字符', json.dumps(trace['first20_tokens'], ensure_ascii=False)],
            ['对应ID', trace['first20_ids']],
            ['张量形状', trace['shapes']],
            ['检测器logits', vector(trace['detector']['logits'])],
            ['softmax展示值', vector(trace['detector']['probabilities'])],
            ['类别', f"真值 {trace['detector']['true']}，预测 {trace['detector']['predicted']}，IG目标 {trace['detector']['target']}"],
            ['归因总和', f"ΣA={trace['ig']['sum']:.9f}；目标logit变化={trace['ig']['target_logit_difference']:.9f}"],
            ['完整性残差', f"{trace['ig']['convergence_delta']:.3g}"],
            ['独立重建误差', f"最大坐标误差 {trace['ig']['reconstruction_max_error']:.3g}；与已有MSU分数最大误差 {trace['ig']['cached_msu_max_error']:.3g}"],
        ]) + '\n']
    c = trace['coordinate_example']
    selected_unit = next(row for row in trace['msus'] if row['start'] <= c['token_index'] < row['end'])
    parts.append(f"\n**一个坐标的实际归因计算**：字符位置 {c['token_index']} 为 {json.dumps(c['character'], ensure_ascii=False)}，位于 MSU {selected_unit['index']}；取 embedding 第 {c['embedding_dimension']} 维：\n\n```text\nE = {c['embedding_value']:.9f}\nḠ = {c['weighted_average_gradient']:.9f}\nA = E × Ḡ = {c['attribution']:.9f}\n```\n\n")
    parts.append(table(['积分节点序号', 'α', '权重w', '该坐标梯度', '目标logit'], [
        [q, f"{c['alphas'][q]:.6f}", f"{c['weights'][q]:.6f}", f"{c['gradients'][q]:.9f}", f"{c['target_logits'][q]:.6f}"] for q in [0, 24, 49]]) + '\n')
    parts.append('\n上述只展示第 0、24、49 个节点；Ḡ 使用了全部 50 个节点及其权重。字符分数还需要将该字符所有 512 个坐标相加，MSU 分数再将其全部字符分数相加。\n\n')
    parts.append(table(['MSU', '文本', '字符区间[start,end)', '真值', '归因分数', '仅重要性', '仅文本', '融合'], [
        [r['index'], r['text'], f"[{r['start']},{r['end']})", r['truth'], f"{r['importance']:.6f}",
         r['predictions']['score_sort'], r['predictions']['textemb'], r['predictions']['score_sort_with_textemb']]
        for r in trace['msus']]) + '\n')
    unit = next(r for r in trace['msus'] if r['truth'])
    parts.append(f"\n以真值恶意 MSU {unit['index']} 为例，它的 10 维特征为：\n\n```text\n{vector(unit['feature_score'])}\n```\n\n第 0 维对应自身，其后非补零部分对应兄弟 MSU 索引 {unit['sibling_indices']}。同一字段的文本向量前 8 维为 `{vector(unit['text_embedding_first8'])}`，完整 256 维向量范数为 {unit['text_embedding_norm']:.6f}。两者拼接构成该字段的 266 维输入。\n\n")
    parts.append(table(['设置', 'Precision', 'Recall', 'F1', 'Jaccard'], [
        [names[m]] + [f"{trace['metrics'][m][k]:.6f}" for k in ['precision','recall','f1','jaccard']] for m in names]) + '\n')
    parts.append('\n**怎样理解这条结果**：' + case_notes[index] + '\n')

parts += ['''
## 4. 三种特征设置的受控消融

### 4.1 控制条件

所有设置使用同一份已有 TextCNN、同一份 50 点归因、同一套 Nomic 参数。原版采样及类别平衡只执行一次，并给每条字段样本附上 `(训练请求索引, MSU索引)`；三种特征严格复用这些身份及其顺序。

''', table(['条件', '实际值'], [
    ['检测器训练', '500 条请求，1 轮，检测器seed=0'],
    ['位置标注', '同一批50条攻击请求；占400条有归因训练请求的12.5%'],
    ['字段平衡前', identities['all_generated_before_balance']],
    ['字段平衡后', f"{manifest['balanced_training_msus']} 条，标签计数 {identities['train_label_counts']}"],
    ['测试', f"同一批{manifest['test_requests']}条攻击请求，{manifest['test_msus']}个非方法MSU"],
    ['抽样与平衡种子', 888],
    ['随机森林种子', '888、889、890；只改变森林随机性，不重抽训练数据'],
    ['随机森林参数', '均为上游 RandomForestClassifier 默认配置'],
    ['有效覆盖', '三设置、三种子均评价全部40条，无跳过或补选'],
    ['特征检查', '融合矩阵前10列/后256列分别与两个单独特征矩阵完全相同'],
]) + '\n',
'''

这里“仅文本”只移除了定位输入中的重要性特征；其训练请求仍沿用原版按归因分数优先选取的同一批请求。所以它是**固定采样策略下的特征消融**，不能据此声称构建了完全不依赖梯度的独立系统。

随机森林默认 `max_features="sqrt"`。输入维数变化也会改变每次分裂考虑的特征数；本轮结论描述默认定位器下的实际表现，不把差异解释为已剥离模型容量影响的纯因果效应。

### 4.2 同原运行种子 888 的直接对比
''', table(['设置', '维数', 'Precision', 'Recall', 'F1', 'Jaccard'], [
    [names[r['method']],r['dimensions']] + [f"{float(r[k]):.6f}" for k in ['precision','recall','f1','jaccard']]
    for r in raw_results if r['seed']=='888']) + '\n',
'''

融合设置 seed=888 的 Precision、F1、Jaccard 与此前官方定位脚本输出一致，Recall 仅有浮点求平均次序引起的约 2.2×10⁻¹⁶ 差异。这验证了固定样本的消融入口没有悄悄更换原版融合基线。

### 4.3 三个森林种子的均值与样本标准差
''', table(['设置', 'Precision 均值', 'Recall 均值', 'F1 均值 ± SD', 'Jaccard 均值'], [
    [names[r['method']],f"{r['precision_mean']:.6f}",f"{r['recall_mean']:.6f}",
     f"{r['f1_mean']:.6f} ± {r['f1_std']:.6f}",f"{r['jaccard_mean']:.6f}"] for r in summary]) + '\n',
'''

三次运行固定了检测器、标注请求和类别平衡，只检查森林随机性的敏感程度。这里的 SD 不包含检测器训练与位置标注抽样的变化，也不是泛化置信区间。

本轮仅重要性召回较高但精确率低，案例 2、3 显示它会产生大量字段误报；仅文本减少了误报，但在案例 1 漏掉真正的 ciudad；融合的整体 F1、Jaccard 最好，案例 4 也体现了两类线索互补。案例 3 同时明确展示：融合可能损害一个原本由文本分支正确定位的样本。当前证据支持在这组小样本上继续研究融合，尚不能直接推广到全量 FPAD、OOD 或工控场景。

## 5. 运行与核查

在组会分享目录运行：

```bash
PYTHONPYCACHEPREFIX=.cache/pycache WebSpotter-work/.venv/bin/python -u WebSpotter-work/trace_ablation.py
WebSpotter-work/.venv/bin/python WebSpotter-work/make_trace_report.py
```

trace_ablation.py 强制离线使用已缓存模型；生成同目录下的 ablation.csv、ablation_summary.json、sample_identities.json、feature_matrices.npz、predictions.json、四条 trace.json/tensors.npz 和三个种子888定位模型。重新运行会覆盖这一分析目录的同名产物；原 smoke 训练与归因文件保持原样。

数值验证覆盖：每种方法的样本身份、融合特征精确拼接、完整测试覆盖、原融合基线复核、直接 embedding 前向与原模型一致、手工50点加权积分与Captum一致、字符→MSU聚合与已有分数一致。官方源码仓库没有修改。

## 6. 学完这轮应能回答的问题

1. 同样叫 embedding，检测器字符嵌入与 Nomic 字段嵌入各自服务什么任务？
2. 为什么案例 3 的真实攻击字段可以有负归因？解释的类别到底是谁？
3. 为什么完整性残差接近零，仍不能保证定位正确？
4. 10 维重要性向量如何体现同一请求内的相对背景？哪些上下文没有进入文本分支？
5. 为什么案例 4 需要输出多个恶意位置？语义切分是否会切开一个载荷？
6. 工控迁移时，应如何重新定义语义单元、上下文和真值，使位置标签与检测器关注点不被混为一谈？

下一步可以先按案例 3 做小规模归因目标对照，再决定扩大样本；本轮没有自动启动全量训练或服务器实验。
''']

parts.append('\n## 附：可直接对照的源码主体\n\n下列函数由本次官方源码解析生成，省去注释和 docstring，保留可执行逻辑。参数与上下文请结合上方原文件链接阅读。\n')
for path, name in [('core/preprocess/tokenize_with_alignment.py','char_tokenizer_with_http_level_alignment'),
                   ('localization/post_explain/explain.py','tokens_to_padded_indices'),
                   ('model/cnn/textcnn.py','forward'),
                   ('localization/post_explain/explain.py','aggregate_token_importance'),
                   ('localization/binary_based/local_embedding.py','predict_batch')]:
    tree = ast.parse((REPO / path).read_text())
    node = next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name==name)
    node.body = [n for n in node.body if not (isinstance(n,ast.Expr) and isinstance(n.value,ast.Constant) and isinstance(n.value.value,str))]
    parts.append('\n' + source(path,name) + '\n\n```python\n' + ast.unparse(node) + '\n```\n')
report = OUT / '逐模块追踪与消融解读.md'
report.write_text('\n'.join(parts))
print(report)
