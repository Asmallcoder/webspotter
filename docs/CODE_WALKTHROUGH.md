# WebSpotter 核心代码逐段解读

[部署运行](../README.md) · [原理概览](METHOD.md) · [四条请求数值记录](../WebSpotter-work/analysis/trace-ablation/逐模块追踪与消融解读.md)

这份文件以代码为中心：先读文件和关键函数，解释每段代码处理的变量、输入、输出及作用，最后再把文件前后串起来。重点是作者的 `WebSpotter-reproduction/`；本项目的安装、复现和追踪脚本在后面单独说明。

代码依据 `UPSTREAM.json` 中固定的官方提交，以下默认场景是本仓库的 FPAD、字符级分词、TextCNN、IG、Nomic-v1.5 和随机森林。源码片段由实际文件解析生成，只省去注释/docstring并规范排版；标为“函数体摘录”的片段需结合函数参数阅读，不能直接当独立脚本运行。

## 阅读顺序

1. 第1—4节：先认清模型、请求对象、分词和训练数据。
2. 第5—8节：重点阅读梯度归因、字段聚合和定位特征代码。
3. 第9—12节：理解文本编码、随机森林、预测与评价。
4. 第13—15节：补充可选分支、规则生成和复现辅助文件。
5. 第16节：最后串联入口、函数和落盘数据。

## 1. `model/cnn/textcnn.py`：先看检测器实际计算什么

这是请求级检测器。输入整数ID，输出类别logit；这里没有字段级0/1定位。

[WebSpotter-reproduction/model/cnn/textcnn.py · TextCNN](../WebSpotter-reproduction/model/cnn/textcnn.py#L10)

```python
class TextCNN(nn.Module):

    def __init__(self, vocab_size, emb_dim, dropout, n_class):
        super(TextCNN, self).__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.embedding.weight.requires_grad = True
        self.convs = nn.ModuleList([nn.Conv2d(in_channels=1, out_channels=Num_filter, kernel_size=(size, emb_dim)) for size in Filter_sizes])
        self.fc1 = nn.Linear(Num_filter * len(Filter_sizes), m)
        self.dropout = nn.Dropout(p=dropout)
        self.fc2 = nn.Linear(m, n_class)
        self.n_class = n_class

    def forward(self, x):
        x = self.embedding(x)
        x = x.unsqueeze(1)
        x = [conv(x).squeeze(3) for conv in self.convs]
        x = [F.max_pool1d(item, item.size(2)).squeeze(2) for item in x]
        x = torch.cat(x, 1)
        x = self.dropout(x)
        x = self.fc1(x)
        x = self.fc2(x)
        return x
```

### 按代码逐段理解

| 代码 | 输入 → 输出 | 作用 |
|---|---|---|
| `nn.Embedding(vocab_size, emb_dim, padding_idx=0)` | `[B,L]`整数ID → `[B,L,D]`浮点数 | 为每个字符查出可训练向量；0是PAD |
| `self.embedding.weight.requires_grad = True` | embedding权重 | 允许检测器训练更新词嵌入；归因阶段不因此自动执行训练 |
| `ModuleList([...Conv2d...])` | 四个卷积层 | 全局配置是128个核/组，窗口3、4、5、6，每个核覆盖完整embedding维 |
| `unsqueeze(1)` | `[B,L,D]` → `[B,1,L,D]` | 补出Conv2d要求的输入通道维 |
| `conv(x).squeeze(3)` | `[B,1,L,D]` → `[B,128,L-k+1]` | 去掉卷积后宽度为1的维度 |
| `max_pool1d(..., item.size(2))` | `[B,128,L-k+1]` → `[B,128]` | 每个核沿整段请求保留一个最大响应 |
| `torch.cat(x,1)` | 四个`[B,128]` → `[B,512]` | 合并四种窗口的结果 |
| `fc1`、`fc2` | `[B,512]` → `[B,256]` → `[B,C]` | 得到C个类别logit |

本仓库实际设置为 `L=700、D=512、C=5、dropout=0`。源码中关于embedding为50维的行内注释已经过时，实际维数由`emb_dim`及权重形状决定。

注意代码没有在卷积后或`fc1`后调用ReLU，也没有在`forward`中调用softmax。训练时`CrossEntropyLoss`直接接收logit；归因时解释某一类logit；需要展示类别概率时才另行softmax。

## 2. `core/inputter/HTTPDataset.py`：请求怎样变成对象

[WebSpotter-reproduction/core/inputter/HTTPDataset.py · RequestInfo.__init__](../WebSpotter-reproduction/core/inputter/HTTPDataset.py#L8)

```python
def __init__(self, method, url, body, headers=None, **kwargs):
    self.method = method
    self.url = url
    self.body = body
    self.headers = headers
    assert len(kwargs) < 15, 'Too many arguments'
    self.__dict__.update(kwargs)
```

[WebSpotter-reproduction/core/inputter/HTTPDataset.py · HTTPDataset.load_from](../WebSpotter-reproduction/core/inputter/HTTPDataset.py#L48)

```python
@staticmethod
def load_from(file_path):
    dataset_list = []
    with open(file_path) as f:
        for line in tqdm(f):
            dataset_list.append(RequestInfo(**json.loads(line)))
    return HTTPDataset(file_path.split('/')[-1].split('.')[0], dataset_list)
```

`RequestInfo`明确保存method、url、body、headers，随后把`kwargs`写入对象字典。于是原JSON中的`label`、`location`以及后加的`importance_scores`都能成为对象属性，而不必逐个修改类定义。

`load_from`按行`json.loads`，用`RequestInfo(**row)`构造请求，再把所有请求装进`HTTPDataset`。这个对象是Python容器，不是已经分词的PyTorch张量。

| 名称 | 内容 |
|---|---|
| `req.label` | 请求级类别，FPAD中0为正常，其余为攻击类别 |
| `req.location` / 原JSON的`attacks` | 数据集提供的位置真值；格式因数据集不同 |
| `req.importance_scores` | 归因结束后添加的MSU分数 |
| `req.alignment` | 后续处理时临时挂到请求上的MSU与token对齐信息 |

`HTTPDataset.__getitem__`和`__len__`让它可以索引、遍历。`dump_datset`保留了原源码中的这个拼写，写出的是每个请求的`__dict__`；所以新增的归因属性会随请求一起落盘。不要把保存/恢复请求对象和保存/恢复神经网络权重混为一件事。

`load_from_csic`属于另外的入口，它引用了当前`RequestInfo`类中没有定义的`from_CSIC2010`。本仓库已有的JSONL主链使用`load_from`，没有经过这个入口。

## 3. `tokenize_with_alignment.py` 与 `tokenize.py`：结构、字符与ID

### 3.1 `get_http_level_split`：实际启用的FPAD切分代码

[WebSpotter-reproduction/core/preprocess/tokenize_with_alignment.py · get_http_level_split](../WebSpotter-reproduction/core/preprocess/tokenize_with_alignment.py#L156)

```python
def get_http_level_split(req: RequestInfo):
    parsed = urlparse(req.url)
    path_parts = parsed.path.split('/')
    url_list = ['/' + part for part in path_parts if part]
    query_list = parsed.query.split('&')
    if is_form_urlencoded(req.body):
        body_list = req.body.split('&')
    else:
        body_list = [req.body] if req.body else []
    if len(query_list) == 1 and query_list[0] == '':
        query_list = []
    group = [req.method] + url_list + (query_list if query_list else []) + body_list
    group = [item for item in group if item.strip()]
    return group
```

按执行顺序看：

1. `urlparse(req.url)`把URL分成path、query等部分。
2. `path.split('/')`划分路径片段，并给非空片段重新加`/`前缀。因此模型输入是规范化后的单元文本，不是原始HTTP原封不动的字节串。
3. `parsed.query.split('&')`划分query项；空query随后被移除。
4. `is_form_urlencoded`匹配类似键值表单的body；匹配时按`&`拆分，否则把非空body作为一个单元。
5. `group`按“method、路径片段、query项、body项”的顺序拼接，移除纯空白项。

这个函数输出`list[str]`，还没有查词表，也没有梯度。当前FPAD路径不处理header。文件里虽然定义了JSON、multipart和header解析辅助函数，但它们没有被这个函数调用。

### 3.2 `char_tokenizer_with_http_level_alignment`：保存映射关系

[WebSpotter-reproduction/core/preprocess/tokenize_with_alignment.py · char_tokenizer_with_http_level_alignment](../WebSpotter-reproduction/core/preprocess/tokenize_with_alignment.py#L254)

```python
def char_tokenizer_with_http_level_alignment(req: RequestInfo):
    tokenized_request = []
    alignment = []
    group = get_http_level_split(req)
    for p in group:
        decoded_p = unquote_plus(p, encoding='utf-8', errors='replace')
        p_list = list(decoded_p)
        tokenized_request.extend(p_list)
        alignment.append([decoded_p, p_list])
    return (tokenized_request, alignment)
```

`decoded_p`是一个解码后的MSU字符串；`p_list`是它的字符列表；`extend`把字符放进一维序列，`alignment.append`保留这个单元与这些字符的对应关系。注意`extend`和`append`的对象不同：前者加入每个字符，后者加入一个“单元+字符列表”记录。

`unquote_plus`会解码百分号编码并把`+`变成空格。`errors='replace'`意味着不能按UTF-8还原的字符保留为替代字符。代码没有在相邻MSU之间另插分隔符，字段偏移由字符数累计得到，不能直接当作原HTTP的字节偏移。

### 3.3 `build_vocb` 与 `convert_sent_to_id`

[WebSpotter-reproduction/core/preprocess/tokenize.py · build_vocb](../WebSpotter-reproduction/core/preprocess/tokenize.py#L5)

```python
def build_vocb(data, max_size=None):
    word2id = {'<PAD>': 0, '<UNK>': 1}
    id2word = {0: '<PAD>', 1: '<UNK>'}
    word_count = {}
    for line in data:
        for word in line:
            if word not in word_count:
                word_count[word] = 1
            else:
                word_count[word] += 1
    word_count = sorted(word_count.items(), key=lambda x: x[1], reverse=True)
    if max_size is not None:
        word_count = word_count[:max_size]
    for (word, _) in word_count:
        word2id[word] = len(word2id)
        id2word[len(id2word)] = word
    return (word2id, id2word)
```

[WebSpotter-reproduction/core/preprocess/tokenize.py · convert_sent_to_id](../WebSpotter-reproduction/core/preprocess/tokenize.py#L26)

```python
def convert_sent_to_id(data, word2id, max_len):
    data_id = []
    for line in data:
        line_id = []
        for word in line:
            if word in word2id:
                line_id.append(word2id[word])
            else:
                line_id.append(word2id['<UNK>'])
        if len(line_id) < max_len:
            line_id += [word2id['<PAD>']] * (max_len - len(line_id))
        else:
            line_id = line_id[:max_len]
        data_id.append(line_id)
    return data_id
```

`build_vocb`先放入PAD和UNK，再统计训练token频次，按降序分配ID。返回的`word2id`负责token→ID，`id2word`负责ID→token。变量叫word，但默认token实际上是字符。

`convert_sent_to_id`逐条转换：词表内token取对应ID，未知token取UNK；不足`max_len`在右侧补PAD，否则截取前`max_len`项。词表只由训练数据构建，测试集复用它。

### 3.4 这个目录的其他路径

| 函数/分支 | 与默认FPAD路径的区别 |
|---|---|
| `get_http_level_split_furl`、`*_furl` | 将整个URL path作为一个单元 |
| `get_http_level_split_furl_header`、`*_furl_header` | 包含header，PKDD入口会选择此路径 |
| `word_tokenizer_with_http_level_alignment*` | 使用`_textcnn_paper_simple_tokenizer`得到词级token，而不是逐字符 |
| `repeatedly_decode`、`*_deep` | 反复解码到字符串不再变化；默认入口未启用 |
| `parse_custom_body`、`parse_multipart_body`、`parse_headers`、`process_body` | 文件里保留的解析工具；不能仅凭它们的存在就认定默认路径使用了它们 |
| `char_tokenizer`、`warpped_tokenizer` | 不返回HTTP对齐的输入路径，由`explain_flag=False`等配置选择 |

`initialize_tokenizer`虽然有`deep_char`参数，当前函数体没有据它选择deep分词器。理解实际行为时应跟着返回的函数走。

## 4. `classification/`：检测器怎样训练和保存

### 4.1 `get_dataset_dataloader`：对象转为训练张量

[WebSpotter-reproduction/classification/utils.py · get_dataset_dataloader](../WebSpotter-reproduction/classification/utils.py#L90)

```python
def get_dataset_dataloader(train_path, test_path, token_type, dataset_name, explain_flag, args):
    train_dataset = HTTPDataset.load_from(train_path)
    test_dataset = HTTPDataset.load_from(test_path)
    tokenizer = get_tokenizer(token_type, dataset_name, explain_flag)
    if explain_flag:
        train_data = [tokenizer(req)[0] for req in train_dataset]
        test_data = [tokenizer(req)[0] for req in test_dataset]
    else:
        train_data = [tokenizer(req) for req in train_dataset]
        test_data = [tokenizer(req) for req in test_dataset]
    train_Y = [req.label for req in train_dataset]
    test_Y = [req.label for req in test_dataset]
    if args.poison_ratio > 0:
        num_classes = len(set(train_Y))
        train_Y = poison_labels(train_Y, args.poison_ratio, num_classes)
    (word2id, id2word) = build_vocb(train_data)
    train_data = convert_sent_to_id(train_data, word2id, args.max_len)
    train_data = torch.tensor(train_data)
    test_data = convert_sent_to_id(test_data, word2id, args.max_len)
    test_data = torch.tensor(test_data)
    train_labels = torch.tensor(train_Y)
    test_labels = torch.tensor(test_Y)
    trainset = TextDataset(train_data, train_labels)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    testset = TextDataset(test_data, test_labels)
    testloader = torch.utils.data.DataLoader(testset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    return (trainset, trainloader, testset, testloader, word2id, id2word)
```

这段代码完成六件事：加载两份请求数据；选择分词器；从分词结果取扁平序列；提取请求级标签；由训练序列建词表并转换训练/测试ID；封装`TextDataset`和DataLoader。

`explain_flag=True`时，分词器返回`(tokens, alignment)`，此处`[0]`只取tokens训练检测器。对齐信息没有作为神经网络输入拼进去，归因阶段会按同一解析规则重建它。

`TextDataset.__getitem__`返回`(sen, label, lengths)`；`_train_single`实际使用前两项，当前TextCNN不利用第三项做可变长度掩码。训练DataLoader打乱顺序，测试不打乱。`poison_labels`是可选实验分支，默认`poison_ratio=0`不改标签。

### 4.2 `_train_single`：权重真正更新的位置

[WebSpotter-reproduction/classification/train.py · _train_single](../WebSpotter-reproduction/classification/train.py#L5)

```python
def _train_single(model, epoch, trainloader, optimizer, criterion, device, writer=None):
    model.train()
    running_loss = 0.0
    for (i, data) in enumerate(trainloader, 0):
        (text, labels) = (data[0].to(device), data[1].to(device))
        optimizer.zero_grad()
        outputs = model(text)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        if i % 50 == 49:
            print('[%d, %5d] loss: %.3f' % (epoch + 1, i + 1, running_loss / 50))
            if writer:
                writer.add_scalar('Loss/Train', running_loss / 50, epoch * len(trainloader) + i)
            running_loss = 0.0
```

`zero_grad → forward → CrossEntropyLoss → backward → optimizer.step`组成一个训练批次。`loss.backward()`计算训练梯度，`optimizer.step()`才会改变检测器权重。后面的归因虽然也用梯度，但没有这一优化器更新步骤。

`classification/run.py`在脚本顶层解析参数并构建模型，默认Adam、学习率0.001、batch=64、embedding=512。`dropout=None`在构造模型前转换为0。入口脚本会直接运行训练，因此阅读时不应把导入`run.py`当作导入一个无副作用的工具库。

### 4.3 `_test`、`Metric_Recoder` 与保存内容

`train()`每轮先训练，再分别评价训练/测试集，最后执行scheduler。`_test()`切换到`model.eval()`并用`torch.no_grad()`做推理。多分类时记录macro/micro/weighted F1；只有`name=='Test'`才更新最佳模型。

`Metric_Recoder.update()`在指标严格变好时深复制`state_dict`，所以保存的权重来自测试指标最好的轮次，不必是最后一轮。当前上游流程用测试集选择最佳检测器；设计后续新实验时，应明确验证集和测试集各自的用途。

[WebSpotter-reproduction/classification/utils.py · save_model](../WebSpotter-reproduction/classification/utils.py#L160)

```python
def save_model(model_state_dict, word2id, id2word, args, model_args, model_save_path, NUM_CLS):
    save_obj = {'model': model_state_dict, 'word2id': word2id, 'id2word': id2word, 'args': vars(args), 'model_args': model_args, 'model_type': args.model, 'n_class': NUM_CLS}
    torch.save(save_obj, model_save_path)
```

[WebSpotter-reproduction/classification/utils.py · load_model](../WebSpotter-reproduction/classification/utils.py#L145)

```python
def load_model(model_save_path):
    save_obj = torch.load(model_save_path, map_location=torch.device('cpu'))
    Model_class = model_selection(save_obj['model_type'])
    model = Model_class(**save_obj['model_args'])
    model.load_state_dict(save_obj['model'])
    return (model, save_obj['word2id'], save_obj['id2word'], save_obj['args'], save_obj['n_class'])
```

`.pth`包含权重、两张词表、训练参数、模型结构参数、模型类型和类别数。`load_model`先在CPU读文件，再按`model_args`重建TextCNN并载入权重，调用方再决定移动到哪里运行。这样归因用的是训练时的同一词表与模型结构。

文件名末尾的42是原保存代码写死的字符串；检测器真实种子应从保存的`args`或运行manifest读取，不能从文件名推断。

## 5. `post_explain/explain.py`：WebSpotter归因的主要实现

### 5.1 `initialize_explanation_method`：绑定哪一层

[WebSpotter-reproduction/localization/post_explain/explain.py · initialize_explanation_method](../WebSpotter-reproduction/localization/post_explain/explain.py#L14)

```python
def initialize_explanation_method(net, explain_method):
    interpretable_emb = None
    lig = None
    if explain_method == 'ig':
        lig = LayerIntegratedGradients(net, net.embedding, multiply_by_inputs=True)
    elif explain_method == 'kernelshap':
        interpretable_emb = configure_interpretable_embedding_layer(net, 'embedding')
        lig = KernelShap(net)
    elif explain_method == 'lime':
        interpretable_emb = configure_interpretable_embedding_layer(net, 'embedding')
        lig = Lime(net)
    elif explain_method == 'ng':
        interpretable_emb = configure_interpretable_embedding_layer(net, 'embedding')
        lig = Saliency(net)
    elif explain_method == 'lemna':
        interpretable_emb = configure_interpretable_embedding_layer(net, 'embedding')
        lig = Lime(net, interpretable_model=LemnaModel())
    elif explain_method == 'feature':
        interpretable_emb = configure_interpretable_embedding_layer(net, 'embedding')
        lig = FeatureAblation(net)
    return (lig, interpretable_emb)
```

重点看`ig`分支：`LayerIntegratedGradients`拿到整个`net`用于前向，同时指定归因层`net.embedding`。整数字符ID不适合直接当连续变量求梯度，实际被解释的是该层的浮点表示。

`multiply_by_inputs=True`使返回值已经含有输入与基线的差值乘梯度积分。`interpretable_emb`在IG分支保持None；KernelSHAP、LIME、LEMNA、Saliency和FeatureAblation则通过`configure_interpretable_embedding_layer`包装嵌入层，允许传入浮点embedding。两种路径不要混用。

### 5.2 `perform_explanation`：选择目标、计算、聚合并返回

[WebSpotter-reproduction/localization/post_explain/explain.py · perform_explanation](../WebSpotter-reproduction/localization/post_explain/explain.py#L181)

```python
def perform_explanation(net, input_data, explain_method, lig, interpretable_emb, device, max_len, word2id, token_lengths, alignment, tokens_original, token_aggretion_method):
    final_importance_scores = []
    if explain_method == 'ig':
        outputs = net(input_data)
        pred_label = outputs.argmax(dim=1).item()
        pred_prob = F.softmax(outputs, dim=1)[0, pred_label].item()
        attributions = lig.attribute(input_data, target=pred_label, n_steps=50)
        attributions = attributions.squeeze(0)
        embedded_input = net.embedding(input_data)
    elif explain_method == 'kernelshap' or explain_method == 'lime' or explain_method == 'lemna':
        embedded_input = interpretable_emb.indices_to_embeddings(input_data)
        reference_emb = torch.zeros_like(embedded_input)
        outputs = net(embedded_input)
        pred_label = outputs.argmax(dim=1).item()
        pred_prob = F.softmax(outputs, dim=1)[0, pred_label].item()
        feature_mask = create_feature_mask_token(embedded_input, token_lengths, device)
        attributions = lig.attribute(embedded_input, baselines=reference_emb, n_samples=50, target=pred_label, feature_mask=feature_mask, return_input_shape=False)
        attributions = attributions.squeeze(0)
    elif explain_method == 'ng':
        embedded_input = interpretable_emb.indices_to_embeddings(input_data)
        outputs = net(embedded_input)
        pred_label = outputs.argmax(dim=1).item()
        pred_prob = F.softmax(outputs, dim=1)[0, pred_label].item()
        attributions = lig.attribute(embedded_input, target=pred_label)
        attributions = attributions.squeeze(0)
    elif explain_method == 'feature':
        embedded_input = interpretable_emb.indices_to_embeddings(input_data)
        reference_emb = torch.zeros_like(embedded_input)
        outputs = net(embedded_input)
        pred_label = outputs.argmax(dim=1).item()
        pred_prob = F.softmax(outputs, dim=1)[0, pred_label].item()
        feature_mask = create_feature_mask_token(embedded_input, token_lengths, device)
        attributions = lig.attribute(embedded_input, baselines=reference_emb, target=pred_label, feature_mask=feature_mask)
        attributions = attributions.squeeze(0)
        attributions = attributions[:, 0]
    if explain_method == 'kernelshap' or explain_method == 'lime' or explain_method == 'lemna' or (explain_method == 'feature'):
        attributions_list = attributions.tolist()
        final_importance_scores = aggregate_token_importance(attributions_list, tokens_original, token_lengths)
    else:
        tokens_importances = calculate_token_importances(embedded_input, attributions, max_len, token_aggretion_method)
        final_importance_scores = aggregate_token_importance(tokens_importances, tokens_original, token_lengths)
    return (final_importance_scores, pred_label, pred_prob)
```

#### IG分支逐句解释

| 代码 | 含义 |
|---|---|
| `outputs = net(input_data)` | `[1,700]` ID输入得到`[1,5]` logits |
| `outputs.argmax(dim=1).item()` | 固定本次解释目标`pred_label`，它来自模型预测 |
| `F.softmax(...)[0,pred_label]` | 取展示用类别概率，不改变IG的解释目标 |
| `lig.attribute(..., target=pred_label, n_steps=50)` | 对这个类别logit在embedding层计算积分梯度 |
| `squeeze(0)` | 把归因从`[1,700,512]`变成`[700,512]`，便于逐字符处理 |
| `net.embedding(input_data)` | 同时保留原输入的嵌入值，供其他聚合策略使用 |
| `calculate_token_importances` | 将每个字符的512维归因压成一个分数 |
| `aggregate_token_importance` | 再按MSU字符长度聚合 |
| `return ...` | 返回MSU分数、预测类别及展示概率 |

这里没有传baseline，当前Captum默认把输入ID基线设为0；本次检测器的PAD embedding确认为全零。50点的默认求积方法为Gauss–Legendre。正负归因均相对固定预测类别的logit解释。

若模型把真实类别3预测成4，这段代码解释的就是类别4，而不会利用真实标签自动改成类别3。案例3中真实恶意字段的负归因应在这一目标下理解。

其他分支是对解释器的替换：KernelSHAP/LIME/LEMNA使用分组掩码并在当前代码中设置`n_samples=50`；`ng`使用Saliency；`feature`使用FeatureAblation。这些是代码路径说明，不表示本次都已实测。

### 5.3 `calculate_token_importances`：别被`abs_dot`名称误导

[WebSpotter-reproduction/localization/post_explain/explain.py · calculate_token_importances](../WebSpotter-reproduction/localization/post_explain/explain.py#L155)

```python
def calculate_token_importances(embedded_input, attributions, max_len, token_aggretion_method):
    tokens_importances = []
    sequence_length = embedded_input.size(1)
    for idx in range(sequence_length):
        if idx < max_len:
            char_embedding = embedded_input[0, idx]
            char_attributions = attributions[idx]
            if token_aggretion_method == 'abs_dot':
                token_importance = char_attributions.sum().item()
            elif token_aggretion_method == 'sum':
                safe_embedding = char_embedding.clone()
                safe_embedding[safe_embedding == 0] = 1
                token_importance = (char_attributions / safe_embedding).sum().item()
            elif token_aggretion_method == 'abs_sum':
                safe_embedding = char_embedding.clone()
                safe_embedding[safe_embedding == 0] = 1
                token_importance = abs(char_attributions / safe_embedding).sum().item()
        else:
            token_importance = 0
            print('Embedding length short for index:', idx)
        tokens_importances.append(token_importance)
    return tokens_importances
```

默认`abs_dot`只对归因向量求和，既没有取绝对值，也没有再次乘embedding。因为IG返回的归因已经含有输入差值，重复相乘会改变含义。

`sum`和`abs_sum`分支把归因除以安全处理后的embedding，再分别带符号/取绝对值求和。`safe_embedding==0`的位置被替换为1，是为避免除零；这不是对零坐标积分梯度的严格反演。默认完整方法走的是`abs_dot`，阅读另外两条分支时应保持区分。

### 5.4 `aggregate_token_importance`：只按长度聚合

[WebSpotter-reproduction/localization/post_explain/explain.py · aggregate_token_importance](../WebSpotter-reproduction/localization/post_explain/explain.py#L130)

```python
def aggregate_token_importance(scores_list, tokens_list, token_lengths_list):
    aggregated_scores = []
    score_index = 0
    for (token, length) in zip(tokens_list, token_lengths_list):
        token_score = sum(scores_list[score_index:score_index + length])
        aggregated_scores.append((token, token_score))
        score_index += length
    return aggregated_scores
```

`score_index`是当前MSU的起点，`length`来自这个MSU分词后的token数。对区间内分数求和、记录`(文本,分数)`、再推进起点。这里没有重新搜索原HTTP，也没有“删除字段再做一次前向”；实际归属关系来自前面保存的alignment。

若原序列超过700，归因列表只有700项。Python切片让完全在截断之后的MSU得到空切片求和结果0；这不等于证明该字段安全，而是模型没有看到它。

`aggregate_token_importance_waf`另外保留每个单元的字符分数列表，返回三元组；普通归因入口调用的是上面的二元组版本。

## 6. `post_explain/run_explain.py`：分数如何落到文件

这个脚本的`main()`把模型、数据、解释器和写文件组织起来。重点看下面这些实际语句的位置：

```python
label = test_labels[i].to(device)
if label.item() != 0:
    token_list, alignment = http_tokenizer_with_httpinfo(test_dataset[i])
    token_lengths = [len(chars) for _, chars in alignment]
    tokens_original = [orig for orig, _ in alignment]
    # 原函数在这里构造ID张量，并调用 perform_explanation(...)
    test_dataset[i].importance_scores = final_importance_scores
```

这段摘录中注释标出的ID与归因步骤在完整源码中有对应调用。循环按**真实请求标签非0**筛选，而不是“仅对预测正确的攻击”或“仅对线上告警”筛选。这是离线评价流程，决定了后续定位指标的覆盖范围。

`identify_attack_payload`在此按分数均值和标准差计算一个阈值，得到`suspected_attacks`并记录归因阶段的分析结果。它不是随机森林定位器的最终输出；最终定位还要经过`binary_based/run.py`。

末尾`dump_datset`将整个数据集写到`原文件名_withscore`：攻击请求新增分数，正常请求保留但没有这个属性。这解释了为什么定位脚本会跳过不带分数的请求。

归因入口`net.to(device)`没有显式调用`net.eval()`；默认模型dropout为0，本次追踪数值与原分数一致。若以后改变dropout等训练/推理行为，不能照搬这一一致性结论。

## 7. `post_explain/metrics.py`：位置标签怎样变成0/1

### 7.1 `get_location_ground_truth`负责分派

`explain.py`中的这个函数按dataset选择映射器。FPAD/CVE还检查原JSON是否存在`attacks`键；存在则用PoC映射，否则读取`location`走FPAD映射。映射依据是数据集标注格式，不是检测器输出。

### 7.2 `get_ground_truth_fpad`的关键代码

[WebSpotter-reproduction/localization/post_explain/metrics.py · get_ground_truth_fpad](../WebSpotter-reproduction/localization/post_explain/metrics.py#L198)

```python
def get_ground_truth_fpad(location_tags, http_msu):
    ground_truth = []
    relevant_tags = ['<AddedURLkey>', '<ModifiedURLkey>', '<AddedBodykey>', '<ModifiedBodykey>', '<Path>']
    location_params = []
    for tag in location_tags:
        if any((tag.startswith(prefix) for prefix in relevant_tags)):
            if tag.startswith('<Path>'):
                path_content = tag[len('<Path>'):]
                if path_content == '/':
                    location_params.append('/')
                else:
                    path_parts = tag[len('<Path>'):].split('/')
                    for part in path_parts:
                        if part:
                            decoded_part = unquote_plus(part).rstrip()
                            location_params.append('/' + decoded_part)
            else:
                prefix = next((prefix for prefix in relevant_tags if tag.startswith(prefix)))
                param_name = tag[len(prefix):]
                location_params.append(param_name)
    params_list = []
    for part in http_msu:
        part_identified_set = set()
        part_identified_set.add(part.rstrip('?').rstrip().rstrip('/'))
        tokens = extract_params(part)
        part_identified_set.update(tokens)
        params_list.append(part_identified_set)
    for identified_params in params_list:
        if any((param in identified_params for param in location_params)):
            ground_truth.append(1)
        else:
            ground_truth.append(0)
    return ground_truth
```

第一部分把`<ModifiedURLkey>ciudad`等标签还原为参数名，或将`<Path>...`拆解为解码后的路径片段。第二部分为每个MSU建立可匹配集合：既包含整个单元，也包含`extract_params`拆出的键和值等文本。最后逐MSU检查是否命中任意真实位置，命中记1，否则0。

所以“JSON中有位置标签”和“当前解析器能把它匹配到某个MSU”不是同一件事。已有语义审计记录了未映射及截断情况，便于追查指标来源。

PKDD、CSIC、PoC有各自的`get_ground_truth_*`。`check_payload_accuracy_*`和`calculate_metrics`则服务归因阈值候选集的评价；不要把它们与最终按MSU预测向量评价的`binary_utils.py`混成同一个指标入口。

## 8. `binary_feature.py`：WebSpotter定位特征与标注样本

### 8.1 `get_binary_sample`：一个字段对应一条训练样本

[WebSpotter-reproduction/localization/binary_based/binary_feature.py · get_binary_sample](../WebSpotter-reproduction/localization/binary_based/binary_feature.py#L6)

```python
def get_binary_sample(req, location_ground_truth, index, feature_method='text', k=10, emb_model=None):
    http_token = [part for (part, _) in req.alignment]
    assert len(http_token) == len(location_ground_truth)
    label = location_ground_truth[index]
    if feature_method == 'text':
        target_text = http_token[index]
        return (target_text, label)
    elif feature_method == 'textemb':
        assert emb_model is not None
        target_text = http_token[index]
        emb = emb_model(target_text)
        return (emb, label)
    elif feature_method == 'score':
        assert len(http_token) == len(req.importance_scores)
        scores = copy.deepcopy(req.importance_scores)
        feature = [0 for _ in range(k)]
        feature[0] = scores[index]
        scores.pop(index)
        for i in range(1, k):
            if i - 1 >= len(scores):
                break
            feature[i] = scores[i - 1]
        return (feature, label)
    elif feature_method == 'score_sort':
        assert len(http_token) == len(req.importance_scores)
        scores = copy.deepcopy(req.importance_scores)
        feature = [0 for _ in range(k)]
        feature[0] = scores[index]
        scores.pop(index)
        scores.sort(reverse=True)
        for i in range(1, k):
            if i - 1 >= len(scores):
                break
            feature[i] = scores[i - 1]
        return (feature, label)
    elif feature_method == 'score_sort_with_textemb':
        (feature_score, _) = get_binary_sample(req, location_ground_truth, index, feature_method='score_sort', k=k)
        (feature_textemb, _) = get_binary_sample(req, location_ground_truth, index, feature_method='textemb', emb_model=emb_model)
        feature = feature_score + feature_textemb
        return (feature, label)
    else:
        raise ValueError(f'feature_method: {feature_method} is not supported')
```

这个函数输入请求对象、位置真值向量和目标MSU索引，输出`(feature,label)`。`label = location_ground_truth[index]`只用于返回监督标签，不会被拼入feature。推理时可以传全0占位真值而得到相同特征。

| 分支 | 实际执行 | 输出 |
|---|---|---|
| `text` | 返回目标单元字符串 | 原始文本，供字段级TextCNN分支使用 |
| `textemb` | `emb_model(target_text)` | Nomic字段向量 |
| `score` | 自身分数放第0维，其余保留原顺序 | k维分数向量 |
| `score_sort` | 自身放第0维；其他分数降序后取前k−1个 | 默认10维 |
| `score_sort_with_textemb` | 递归调用前两个相关分支后用`+`拼接列表 | 默认266维 |

`deepcopy`避免`pop(index)`修改请求自身分数；排序是带符号分数降序，不是按绝对值排序。字段少于k时剩余维度保留0。自身位置固定在第0维，所以定位器始终能区分“目标字段分数”和“背景字段分数”。

融合分支中的`+`是Python列表拼接，不是逐坐标相加。10维和256维在此合成266维，而不是被混成256维。

### 8.2 `get_binary_dataset_plus`：抽请求、展开字段、再平衡

[WebSpotter-reproduction/localization/binary_based/binary_feature.py · get_binary_dataset_plus](../WebSpotter-reproduction/localization/binary_based/binary_feature.py#L127)

```python
def get_binary_dataset_plus(dataset, data_json, dataset_name, tokenizer, feature_method='text', k=10, balance=None, sample_rate=1.0, emb_model=None, poison_ratio=0):
    binary_dataset = []
    total_sample_size = int(len(dataset) * sample_rate)
    indices_threshold = []
    for (index, data) in enumerate(data_json):
        importance_scores = data.get('importance_scores', [])
        if len(importance_scores) > 1:
            scores = sorted([score[1] for score in importance_scores if isinstance(score, list) and len(score) == 2], reverse=True)
            if len(scores) > 1 and scores[0] >= scores[1] * 2:
                indices_threshold.append(index)
    if len(indices_threshold) >= total_sample_size:
        sampled_indices = random.sample(indices_threshold, total_sample_size)
    else:
        sampled_indices = indices_threshold.copy()
        remaining_needed = total_sample_size - len(sampled_indices)
        all_indices = set(range(len(dataset)))
        remaining_indices = list(all_indices - set(indices_threshold))
        if remaining_needed > 0 and remaining_indices:
            supplement_indices = random.sample(remaining_indices, min(remaining_needed, len(remaining_indices)))
            sampled_indices.extend(supplement_indices)
    for index in tqdm(sampled_indices):
        if not hasattr(dataset[index], 'importance_scores'):
            continue
        (_, alignment) = tokenizer(dataset[index])
        http_token = [part for (part, _) in alignment]
        if emb_model is not None:
            prepare_embedding(http_token, emb_model)
        location_ground_truth = get_location_ground_truth(dataset_name, data_json[index], http_token)
        location_ground_truth = poison_ground_truth(location_ground_truth, poison_ratio)
        req = dataset[index]
        req.alignment = alignment
        for i in range(1, len(http_token)):
            try:
                (feature, label) = get_binary_sample(req, location_ground_truth, i, feature_method, k, emb_model)
                binary_dataset.append((feature, label))
            except Exception as e:
                continue
    if balance is not None:
        assert isinstance(balance, float)
        label_counter = {}
        all_positive_dataset = []
        all_negative_dataset = []
        for data in binary_dataset:
            label = data[1]
            if label not in label_counter:
                label_counter[label] = 0
            label_counter[label] += 1
            if label == 0:
                all_negative_dataset.append(data)
            else:
                assert label == 1
                all_positive_dataset.append(data)
        num_negative = int(label_counter[1] * balance)
        sampled_negative_dataset = random.sample(all_negative_dataset, min(num_negative, len(all_negative_dataset)))
        binary_dataset = all_positive_dataset + sampled_negative_dataset
    random.shuffle(binary_dataset)
    return binary_dataset
```

按这段函数的顺序拆开读：

1. `int(len(dataset)*sample_rate)`算目标请求数，分母是整个输入数据集。
2. 从原JSON中的`[文本,分数]`列表取分数。最高分至少是次高分两倍的请求进入优先池；这个条件没有对分数取绝对值，也不是概率条件。
3. 优先池足够大时随机抽取；不够时保留优先池并从其余请求补齐。
4. 遍历选中请求，没有`importance_scores`的会被跳过，因而“选中数量”和“最终有效数量”可能不同。
5. 重新分词并挂上alignment，按位置标签得到真值，准备文本缓存。
6. `range(1,len(http_token))`跳过方法单元，为每个其余MSU调用`get_binary_sample`。一条请求由此展开成多条字段样本。
7. 按正负标签拆开，只随机抽取指定数量的负样本，再与全部正样本合并、打乱。

`sample_rate`控制请求采样，`balance`控制展开后的字段类别比例，二者不在同一层次。平衡代码依赖存在正类；只有请求数没有字段正负统计，不足以判断训练集是否按预期构成。

函数在逐字段构造时捕获`Exception`并继续，这可能隐藏丢弃字段。复现分析脚本通过固定字段身份与记录错误来核对这一点。

### 8.3 其余函数

`get_binary_dataset`遍历请求时按`random.random()`决定是否保留，入口在`sample_rate==1.0`时使用它。`prepare_embedding`对同一请求的单元文本去重，过滤已缓存文本后批量编码。`poison_ground_truth`是可选位置标签扰动，默认比例0时保留真值；它仍会调用随机数判断，复现抽样序列时不能随意删除这次调用。

## 9. `local_embedding.py`：Nomic究竟怎么参与

[WebSpotter-reproduction/localization/binary_based/local_embedding.py · Sentence_embedding.predict_batch](../WebSpotter-reproduction/localization/binary_based/local_embedding.py#L22)

```python
def predict_batch(self, sentences: list) -> list:
    if len(sentences) == 0:
        return []
    prefix_sentences = []
    for sentence in sentences:
        prefix_sentences.append(self.prefix + sentence)
    if self.model_name == 'nomic-v1':
        embeddings = self.model.encode(prefix_sentences)
        embeddings = embeddings.tolist()
    elif self.model_name == 'nomic-v1.5':
        embeddings = self.model.encode(prefix_sentences, convert_to_tensor=True)
        embeddings = F.layer_norm(embeddings, normalized_shape=(embeddings.shape[1],))
        embeddings = embeddings[:, :self.dim]
        embeddings = F.normalize(embeddings, p=2, dim=1)
        embeddings = embeddings.tolist()
    else:
        raise ValueError(f'Unsupported model name: {self.model_name}')
    for (i, sentence) in enumerate(sentences):
        self.cache[sentence] = embeddings[i]
    return embeddings
```

[WebSpotter-reproduction/localization/binary_based/local_embedding.py · Sentence_embedding.__call__](../WebSpotter-reproduction/localization/binary_based/local_embedding.py#L51)

```python
def __call__(self, sentence: str) -> list:
    if sentence in self.cache:
        return self.cache[sentence]
    else:
        emb = self.predict_batch([sentence])[0]
        return emb
```

构造函数会按model_name加载Nomic-v1或v1.5，并建立`cache`字典。类自身默认dim=768、prefix为空；定位入口实际传入的是dim=256和`classification: `，应以调用方为准。

`predict_batch`先给每个字段加前缀。v1.5分支返回PyTorch张量，依次做layer_norm、保留前`self.dim`维、沿向量维L2归一化，再转为Python列表。随后缓存的是“原始字段字符串→最终向量”，便于`__call__`直接复用。

`__call__`不是训练函数：缓存命中直接返回，否则以单元素列表调用批量方法。默认定位中没有优化器更新Nomic；定位模型是后面的随机森林。

## 10. `binary_model.py`：随机森林怎样接收特征

### 10.1 `B_Model`的状态和训练

[WebSpotter-reproduction/localization/binary_based/binary_model.py · B_Model.__init__](../WebSpotter-reproduction/localization/binary_based/binary_model.py#L14)

```python
def __init__(self, binary_dataset, model_name='gbdt', device='cpu', **model_params):
    self.binary_dataset = binary_dataset
    self.model_name = model_name
    self.model_params = model_params
    self.model = None
    self.device = device
    self.features = [data[0] for data in binary_dataset]
    self.labels = [data[1] for data in binary_dataset]
    self._initialize_model()
    self.trained = False
```

[WebSpotter-reproduction/localization/binary_based/binary_model.py · B_Model._initialize_model](../WebSpotter-reproduction/localization/binary_based/binary_model.py#L40)

```python
def _initialize_model(self):
    if self.model_name == 'svm':
        self.model = SVC(**self.model_params)
    elif self.model_name == 'rf':
        self.model = RandomForestClassifier(**self.model_params)
    elif self.model_name == 'mlp':
        self.model = MLPClassifier(**self.model_params)
    elif self.model_name == 'gbdt':
        self.model = GradientBoostingClassifier(**self.model_params)
    elif self.model_name == 'textcnn':
        (trainset, trainloader, word2id, id2word) = _get_text_traindataloader(self.features, self.labels)
        self.trainloader = trainloader
        vocab_size = len(word2id)
        self.model = Textcnn_wrapper(vocab_size, word2id, id2word, device=self.device)
    else:
        raise ValueError(f'Model {self.model_name} is not supported.')
```

[WebSpotter-reproduction/localization/binary_based/binary_model.py · B_Model.train](../WebSpotter-reproduction/localization/binary_based/binary_model.py#L58)

```python
def train(self):
    if not self.trained:
        if self.model_name == 'textcnn':
            self.model.fit(self.trainloader)
        else:
            self.model.fit(self.features, self.labels)
        print(f'Model {self.model_name} trained successfully.')
        self.trained = True
    else:
        raise ValueError('Model has been trained.')
```

构造时把`[(feature,label),...]`拆成`self.features`和`self.labels`，创建具体分类器，并把`trained`置False。`train()`调用一次`fit`后才改为True，再次训练会报错。`__call__`包装单条特征，`predict_batch`处理二维特征列表，二者都会检查训练状态。

类本身默认`model_name='gbdt'`，但定位入口默认`--cls_model rf`，所以本仓库完整方法实际创建`RandomForestClassifier`。源码中StandardScaler相关代码被注释，默认没有进行该标准化。

SVM、MLP、GBDT和字段TextCNN是同一包装器支持的替换选项。`binary_textcls.py`里的`Textcnn_wrapper`专门处理`feature_method='text'`的原始字段字符串：新建字段字符词表，长度100、默认embedding256、二分类训练5轮。它和请求级TextCNN、Nomic字段编码器是三种不同用途。

### 10.2 `predict_request_with_tokeninfo`：一条请求的定位输出

[WebSpotter-reproduction/localization/binary_based/binary_model.py · predict_request_with_tokeninfo](../WebSpotter-reproduction/localization/binary_based/binary_model.py#L92)

```python
def predict_request_with_tokeninfo(req, model, tokenizer, feature_method='text', k=10, emb_model=None):
    (token_list, alignment) = tokenizer(req)
    http_token = [part for (part, _) in alignment]
    req.alignment = alignment
    if emb_model is not None:
        prepare_embedding(http_token, emb_model)
    features = []
    for i in range(1, len(http_token)):
        (feature, _) = get_binary_sample(req, [0] * len(http_token), i, feature_method, k, emb_model)
        features.append(feature)
    predictions = model.predict_batch(features).tolist()
    abnormal_tokens = []
    abnormal_http_parts = []
    current_part = []
    last_abnormal_index = None
    for (idx, prediction) in enumerate(predictions, start=1):
        token = http_token[idx]
        if prediction == 1:
            abnormal_tokens.append(token)
            if last_abnormal_index is None:
                current_part.append(token)
            elif idx == last_abnormal_index + 1:
                current_part.append(token)
            else:
                if current_part:
                    merged = ''.join(current_part)
                    abnormal_http_parts.append(merged)
                current_part = [token]
            last_abnormal_index = idx
        elif current_part:
            merged = ''.join(current_part)
            abnormal_http_parts.append(merged)
            current_part = []
    if current_part:
        merged = ''.join(current_part)
        abnormal_http_parts.append(merged)
    return {'tokens': http_token, 'predictions': [0] + predictions, 'abnormal_tokens': abnormal_tokens, 'abnormal_parts': abnormal_http_parts}
```

先重建MSU和alignment，再按需准备文本向量。`get_binary_sample(req,[0]*len(http_token),...)`中的全0列表只是占位标签；推理没有读真实位置答案。生成的特征矩阵为`[J−1,F]`，J是单元数，F为10/256/266。

`model.predict_batch(features)`一次预测所有非方法单元，再用`[0]+predictions`把方法位置补回，保持与真值长度一致。

`abnormal_tokens`列出预测恶意MSU；`abnormal_parts`把预测序列中相邻的恶意单元直接用空字符串连接。这个连接按预处理单元的相邻位置进行，不会恢复原HTTP中的`&`或原始编码形式；阅读载荷日志时要区分“重组片段”和“原始字节载荷”。

文件中的`*_waf`扩展还会处理位置类型和字符分数；它们需要`token_importance_scores`等额外信息。普通定位入口实际调用的是无`_waf`后缀的评价函数。

## 11. `binary_based/run.py`：默认定位入口的执行顺序

这个文件主体在顶层执行。按顺序阅读比逐个看参数名更重要：

| 执行点 | 代码行为 | 为什么要注意 |
|---|---|---|
| 参数解析 | 默认k=10、文本维数256、RF、seed=888 | 类内部默认值与入口传值不同 |
| `fpad-ood → fpad` | 复用FPAD解析和标签规则 | OOD不是另建一套字段编码 |
| 初始化embedding | 在`set_seed`之前加载文本模型 | 复现实验应记录实际随机数设定位置 |
| 加载训练/测试数据 | 同时保留请求对象与原JSON | 对象用于特征，JSON用于原标注和抽样 |
| 提取分数 | `[score for _,score in req.importance_scores]` | 去掉文本项后变成与MSU对齐的一维列表 |
| 选择采样函数 | 100%用`get_binary_dataset`，其他比例用plus | 不应把不同入口误看成同一种均匀抽样 |
| 构造并训练`B_Model` | 接收字段级样本 | 这里训练的是定位器，而非前面的检测器 |
| `evaluate_model_withlog` | 输出逐请求结果与平均指标 | 随机森林预测和阈值归因候选是两条不同输出 |

这个默认脚本并未把RF模型单独持久化。本仓库的受控分析脚本另外保存了三个seed=888定位模型供检查。

## 12. `binary_utils.py`：评价数字怎样计算

[WebSpotter-reproduction/localization/binary_based/binary_utils.py · analyze_location_accuracy](../WebSpotter-reproduction/localization/binary_based/binary_utils.py#L4)

```python
def analyze_location_accuracy(location_predict, location_ground_truth):
    assert len(location_ground_truth) == len(location_predict)
    y_true = np.array(location_ground_truth)
    y_pred = np.array(location_predict)
    (precision, recall, f1_score, _) = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0.0)
    if sum(np.logical_or(y_true, y_pred)) == 0:
        jaccard_index = 0
    else:
        jaccard_index = sum(np.logical_and(y_true, y_pred)) / sum(np.logical_or(y_true, y_pred))
    hamming_temp = len(y_true) - np.count_nonzero(y_true == y_pred)
    hamming = hamming_temp / len(y_true)
    acc = accuracy_score(y_true, y_pred)
    return (precision, recall, f1_score, acc, hamming, jaccard_index)
```

输入是同一请求上等长的预测与真值向量。`average='binary'`按恶意MSU为正类计算P/R/F1；没有可计算的分母时按0处理。Jaccard是两组恶意位置的交集/并集，Hamming是错误位置占全部位置的比例，Accuracy是逐位置正确率。

`Location_Metric_Recorder`分别保存各请求的指标，`get_avg()`对列表做算术平均。因此最终F1是“每条请求内部计算F1，再平均”，并不等于把所有字段拼起来后算一次micro F1。方法位置固定为0也包含在返回向量中。

`evaluate_model_withlog`只评价带`importance_scores`的请求，逐请求异常会打印后继续。看最终平均值时还需要核对实际评价数量；复现入口和分析脚本都记录了有效样本覆盖。

## 13. 可选解释器与规则生成代码

### 13.1 `lemna.py`

`LemnaModel`实现Captum解释模型接口。`fit`收集扰动输入、输出和权重，转成NumPy后通过`rpy2`调用R包`genlasso`的`fusedlasso1d`，保存得到的系数；`representation()`返回系数张量，`__call__`直接抛出NotImplementedError。R和相关包在该分支运行时才导入，默认IG流程不使用它。

### 13.2 `extract_rule.py`按函数读

| 函数 | 代码职责 |
|---|---|
| `extract_abnormal_http_parts` | 解析`evaluation_data.txt`，结合原URL/body判断预测片段来自Path、Query还是Body；对键值项提取值 |
| `initialize_distance_matrix` | 初始化距离矩阵，只给满足长度比和编辑距离阈值的两条文本填入有限距离 |
| `cluster_tokens_chunk`、`update_representative` | 在一个块内按距离合并簇并更新活动代表 |
| `cluster_large_dataset` | 每1000条组成一个块，用ProcessPoolExecutor并行处理，汇总各块簇；之后没有再做全局跨块聚类 |
| `longest_common_subsequence` | 动态规划计算公共子序列，并在不连续位置插空格 |
| `find_common_subsequence` | 逐次合并多条文本的公共子序列 |
| `generate_signatures` | 清理公共模式，要求长度至少4，将间隔等转换成正则模式 |
| `decode_and_update_regex` | 将剩余百分号编码片段替换成通配模式 |
| `generate_waf_rules` | 根据位置类型选择检查字段并输出SecLang规则 |
| `main`、`save_cluster_details` | 连接上述步骤，写出规则文件和聚类明细 |

距离初始化的实际条件为长度比0.667—1.5、编辑距离小于两条长度之和的0.25倍。候选规则对Query使用`ARGS_GET`，Body使用`ARGS_POST`，Path使用`REQUEST_FILENAME`，其他类型使用相应回退字段。这一步输出规则文件，不会自动部署到网络或验证防护效果。

## 14. 本仓库新增的复现与解释代码

这些文件负责让原算法可重复运行、可检查。阅读WebSpotter计算本身时，优先读前面的官方实现。

| 文件 | 关键实现 | 对理解结果的作用 |
|---|---|---|
| `WebSpotter-work/reproduce.py` | `data_path`抽小样本；`run`启动阶段并记日志；`audit_label_budget`重建请求选择 | 将检测器、归因、定位阶段和产物目录固定下来 |
| `WebSpotter-work/launch.py` | 设置CPU线程并用`runpy.run_path`执行原脚本 | 保留原脚本参数行为；训练用worker=0适配本机 |
| `WebSpotter-work/project_paths.py` | `upstream_revision`读取`UPSTREAM.json` | 识别官方版本，避免把本项目版本当作原作者版本 |
| `WebSpotter-work/prepare_embedding.py` | 调用原Nomic包装器并测试256维输出 | 提前确认模型缓存可用 |
| `WebSpotter-work/trace_ablation.py` | 给官方采样得到的字段附身份，固定样本、拼接矩阵、训练三种RF、重建积分并导出张量 | 验证比较对象和中间数值一致，而不是只重跑一个最终F1 |
| `WebSpotter-work/make_trace_report.py` | 读CSV/JSON和AST行号，生成报告 | 把真实数值与源码位置对应起来 |
| `WebSpotter-work/collect_results.py` | 从常规定位日志提取指标并按设置汇总 | 与独立消融CSV区分，默认只收集全量常规结果 |
| `WebSpotter-work/audit_data.py` | 统计数据、计算哈希及完全相同请求的重叠 | 检查读入的是哪份数据 |
| `WebSpotter-work/audit_semantics.py` | 检查分词长度、位置映射和截断 | 解释有效位置标签与可见输入的边界 |
| `scripts/setup.py` | 创建venv、安装固定依赖、按需准备模型 | 环境入口，不计算归因或训练定位器 |
| `scripts/run.py` | 命令名→具体脚本及参数，设置cwd与环境 | 用户启动入口，不是WebSpotter算法实现 |
| `scripts/fetch_datasets.py` | 校验大小与SHA256，按固定提交恢复数据 | 数据完整性与恢复入口 |
| `scripts/verify_snapshot.py` | 检查已发布模型、数据、身份和记录 | 检查快照完整，不是重新验证全量论文指标 |

`trace_ablation.py`中的`from_embedding`复用已训练TextCNN的卷积、池化和全连接层，从浮点embedding直接做前向。它用于重建50点梯度积分，并没有创建另一个经过新训练的检测器。`TaggedFeature`继承Python列表，只附加请求/字段身份；送进定位器的数值仍是原始特征。

## 15. 一条真实请求在代码中的变量值

下面都来自已保存的案例1，没有手工编造梯度或特征：

| 变量/位置 | 实际值 | 产生它的代码 |
|---|---|---|
| 预处理字符长度 | 351 | 对各MSU解码后拼接字符 |
| 补齐数 | 349 | `tokens_to_padded_indices`补到700 |
| 前20个ID | `[51, 34, 33, 17, 12, 3, 5, 7, 9, 2, 15, 17, 18, 3, 5, 18, 22, 4, 6, 11]` | 训练词表查表 |
| 预测类别 | 1，真实类别1 | `net(x).argmax`与数据标签 |
| 恶意单元索引 | 12 | `get_ground_truth_fpad` |
| 模型输入区间 | [202,296)，共94字符 | alignment累计长度 |
| 该MSU分数 | 3.430310789 | `aggregate_token_importance` |
| 三种定位预测 | 重要性1、文本0、融合1 | 同一字段的三组RF预测 |

这个字段的10维重要性输入为：

```text
[3.430310789, -0.043090645, -0.043261829, -0.106989088, -0.110152618, -0.113990666, -0.11509308, -0.148450398, -0.166666803, -0.184198201]
```

第0维属于自身，后9维对应兄弟单元索引`[4, 11, 8, 10, 3, 0, 5, 6, 16]`。Nomic提供同一字段的256维向量，列表拼接后才得到266维RF输入。完整512维字符embedding、平均梯度和字段特征保存在[案例张量](../WebSpotter-work/analysis/trace-ablation/case-1-request-0/tensors.npz)中。

## 16. 最后把前后文件串起来

### 16.1 检测器训练链

```text
classification/run.py
  → classification/utils.py:get_dataset_dataloader
      → HTTPDataset.load_from
      → get_tokenizer → tokenize_with_alignment.py
      → build_vocb / convert_sent_to_id
      → TextDataset / DataLoader
  → model/cnn/textcnn.py:TextCNN
  → classification/train.py:train / _train_single
      → classification/test.py:_test
      → Metric_Recoder.update
  → classification/utils.py:save_model → .pth
```

### 16.2 归因链

```text
post_explain/run_explain.py:main
  → classification/utils.py:load_model → 模型+原词表+配置
  → explain.py:load_datasets / initialize_tokenizer
  → explain.py:initialize_explanation_method
  → 对真实标签非0的请求：
      tokens_to_padded_indices
      → perform_explanation
          → TextCNN前向 / LayerIntegratedGradients
          → calculate_token_importances
          → aggregate_token_importance
      → req.importance_scores = [(MSU文本,分数), ...]
  → HTTPDataset.dump_datset → 原文件名_withscore
```

### 16.3 定位链

```text
binary_based/run.py
  → load_datasets(带归因文件)
  → 去掉importance_scores的文本项，只保留数值列表
  → get_binary_dataset / get_binary_dataset_plus
      → tokenizer / get_location_ground_truth
      → get_binary_sample
          → score_sort的10维分数
          → Sentence_embedding的256维文本
          → 拼接266维
  → B_Model.train → RandomForestClassifier.fit
  → evaluate_model_withlog
      → predict_request_with_tokeninfo → RF.predict
      → get_location_ground_truth
      → analyze_location_accuracy / Location_Metric_Recorder
  → evaluation_data.txt和平均定位指标
```

### 16.4 关键文件之间交接的到底是什么

| 交接点 | 内容 | 不能省掉的信息 |
|---|---|---|
| JSONL→RequestInfo | 原请求及类别/位置标签 | 原始文本和数据集标注格式 |
| 分词→检测器 | 固定词表下的ID张量 | 同一词表、最大长度 |
| 训练→归因 | `.pth`检查点 | 权重、结构参数、词表、原配置 |
| 归因→定位 | `*.jsonl_withscore` | 原请求和按MSU顺序排列的分数 |
| 请求→字段训练样本 | `(feature,label)`列表 | 请求抽样与MSU类别平衡后的身份 |
| 定位→评价 | 与MSU同长度的0/1向量 | 同一分词规则映射出的真值 |
| 定位→规则 | `evaluation_data.txt` | 预测片段及其URL/body位置线索 |

原版`run_webspotter.py`按上述三个阶段串行启动子进程。它预期的模型名末尾为0，而训练保存脚本固定写42；本仓库的`reproduce.py`按实际文件名调用。串联脚本解决文件交接，核心算法仍在前面逐段解释的函数里。

## 17. 全项目Python文件索引

以下列出本仓库全部已跟踪Python文件，便于从目录定位实现。前面的核心章节负责深入解释，索引负责补齐外围文件和入口。

### 官方WebSpotter源码

| 文件 | 职责 | 本文件的顶层类/函数 |
|---|---|---|

| [classification/run.py](../WebSpotter-reproduction/classification/run.py) | 检测器训练入口：参数、种子、模型、优化器和检查点保存。 | [`set_seed`](../WebSpotter-reproduction/classification/run.py#L60) |

| [classification/test.py](../WebSpotter-reproduction/classification/test.py) | 检测器评价、分类报告及批量类别预测。 | [`_test`](../WebSpotter-reproduction/classification/test.py#L4), [`report`](../WebSpotter-reproduction/classification/test.py#L40), [`test`](../WebSpotter-reproduction/classification/test.py#L51), [`predict`](../WebSpotter-reproduction/classification/test.py#L65) |

| [classification/train.py](../WebSpotter-reproduction/classification/train.py) | 检测器逐批优化与逐轮训练/评价调度。 | [`_train_single`](../WebSpotter-reproduction/classification/train.py#L5), [`train`](../WebSpotter-reproduction/classification/train.py#L23) |

| [classification/utils.py](../WebSpotter-reproduction/classification/utils.py) | 张量数据集、分词选择、数据加载、可选标签扰动、检查点读写。 | [`TextDataset`](../WebSpotter-reproduction/classification/utils.py#L11), [`init_tensorboard`](../WebSpotter-reproduction/classification/utils.py#L35), [`get_tokenizer`](../WebSpotter-reproduction/classification/utils.py#L50), [`poison_labels`](../WebSpotter-reproduction/classification/utils.py#L74), [`get_dataset_dataloader`](../WebSpotter-reproduction/classification/utils.py#L90), [`get_test_dataset_dataloader`](../WebSpotter-reproduction/classification/utils.py#L124), [`model_selection`](../WebSpotter-reproduction/classification/utils.py#L139), [`load_model`](../WebSpotter-reproduction/classification/utils.py#L145), [`save_model`](../WebSpotter-reproduction/classification/utils.py#L160) |

| [core/inputter/HTTPDataset.py](../WebSpotter-reproduction/core/inputter/HTTPDataset.py) | 请求对象、JSONL加载、对象属性序列化及数据统计。 | [`RequestInfo`](../WebSpotter-reproduction/core/inputter/HTTPDataset.py#L7), [`HTTPDataset`](../WebSpotter-reproduction/core/inputter/HTTPDataset.py#L25) |

| [core/inputter/__init__.py](../WebSpotter-reproduction/core/inputter/__init__.py) | 导出RequestInfo和HTTPDataset，统一导入路径。 | 顶层脚本执行或导出 |

| [core/preprocess/__init__.py](../WebSpotter-reproduction/core/preprocess/__init__.py) | 导出分词、词表与HTTP对齐函数。 | 顶层脚本执行或导出 |

| [core/preprocess/tokenize.py](../WebSpotter-reproduction/core/preprocess/tokenize.py) | 字符/词级基础分词、词表构造和ID转换。 | [`build_vocb`](../WebSpotter-reproduction/core/preprocess/tokenize.py#L5), [`convert_sent_to_id`](../WebSpotter-reproduction/core/preprocess/tokenize.py#L26), [`get_prompt`](../WebSpotter-reproduction/core/preprocess/tokenize.py#L47), [`_textcnn_paper_simple_tokenizer`](../WebSpotter-reproduction/core/preprocess/tokenize.py#L51), [`char_tokenizer`](../WebSpotter-reproduction/core/preprocess/tokenize.py#L63), [`warpped_tokenizer`](../WebSpotter-reproduction/core/preprocess/tokenize.py#L68) |

| [core/preprocess/tokenize_with_alignment.py](../WebSpotter-reproduction/core/preprocess/tokenize_with_alignment.py) | HTTP语义切分及不同粒度/数据集的token对齐实现。 | [`is_form_urlencoded`](../WebSpotter-reproduction/core/preprocess/tokenize_with_alignment.py#L8), [`parse_custom_body`](../WebSpotter-reproduction/core/preprocess/tokenize_with_alignment.py#L21), [`process_body`](../WebSpotter-reproduction/core/preprocess/tokenize_with_alignment.py#L35), [`parse_multipart_body`](../WebSpotter-reproduction/core/preprocess/tokenize_with_alignment.py#L52), [`parse_headers`](../WebSpotter-reproduction/core/preprocess/tokenize_with_alignment.py#L90), [`get_http_level_split`](../WebSpotter-reproduction/core/preprocess/tokenize_with_alignment.py#L156), [`get_http_level_split_furl`](../WebSpotter-reproduction/core/preprocess/tokenize_with_alignment.py#L191), [`get_http_level_split_furl_header`](../WebSpotter-reproduction/core/preprocess/tokenize_with_alignment.py#L227), [`char_tokenizer_with_http_level_alignment`](../WebSpotter-reproduction/core/preprocess/tokenize_with_alignment.py#L254), [`char_tokenizer_with_http_level_alignment_furl`](../WebSpotter-reproduction/core/preprocess/tokenize_with_alignment.py#L281), [`char_tokenizer_with_http_level_alignment_furl_header`](../WebSpotter-reproduction/core/preprocess/tokenize_with_alignment.py#L307), [`repeatedly_decode`](../WebSpotter-reproduction/core/preprocess/tokenize_with_alignment.py#L335), [`char_tokenizer_with_http_level_alignment_deep`](../WebSpotter-reproduction/core/preprocess/tokenize_with_alignment.py#L345), [`word_tokenizer_with_http_level_alignment`](../WebSpotter-reproduction/core/preprocess/tokenize_with_alignment.py#L371), [`word_tokenizer_with_http_level_alignment_furl`](../WebSpotter-reproduction/core/preprocess/tokenize_with_alignment.py#L399), [`word_tokenizer_with_http_level_alignment_furl_header`](../WebSpotter-reproduction/core/preprocess/tokenize_with_alignment.py#L426) |

| [core/utils/train_utils.py](../WebSpotter-reproduction/core/utils/train_utils.py) | 记录并深复制最佳检测模型状态。 | [`Metric_Recoder`](../WebSpotter-reproduction/core/utils/train_utils.py#L3) |

| [localization/binary_based/binary_feature.py](../WebSpotter-reproduction/localization/binary_based/binary_feature.py) | 字段特征、请求采样、字段平衡及可选位置标签扰动。 | [`get_binary_sample`](../WebSpotter-reproduction/localization/binary_based/binary_feature.py#L6), [`get_binary_dataset`](../WebSpotter-reproduction/localization/binary_based/binary_feature.py#L50), [`get_binary_dataset_plus`](../WebSpotter-reproduction/localization/binary_based/binary_feature.py#L127), [`prepare_embedding`](../WebSpotter-reproduction/localization/binary_based/binary_feature.py#L232), [`poison_ground_truth`](../WebSpotter-reproduction/localization/binary_based/binary_feature.py#L238) |

| [localization/binary_based/binary_model.py](../WebSpotter-reproduction/localization/binary_based/binary_model.py) | 定位模型包装、逐请求定位、日志及WAF扩展接口。 | [`B_Model`](../WebSpotter-reproduction/localization/binary_based/binary_model.py#L13), [`predict_request_with_tokeninfo`](../WebSpotter-reproduction/localization/binary_based/binary_model.py#L92), [`evaluate_model_withlog`](../WebSpotter-reproduction/localization/binary_based/binary_model.py#L160), [`predict_request_with_tokeninfo_waf`](../WebSpotter-reproduction/localization/binary_based/binary_model.py#L209), [`evaluate_model_withlog_waf`](../WebSpotter-reproduction/localization/binary_based/binary_model.py#L285) |

| [localization/binary_based/binary_textcls.py](../WebSpotter-reproduction/localization/binary_based/binary_textcls.py) | 原始文本字段的TextCNN替代定位分支。 | [`_get_text_traindataloader`](../WebSpotter-reproduction/localization/binary_based/binary_textcls.py#L10), [`_get_text_testdataloader`](../WebSpotter-reproduction/localization/binary_based/binary_textcls.py#L22), [`Textcnn_wrapper`](../WebSpotter-reproduction/localization/binary_based/binary_textcls.py#L31) |

| [localization/binary_based/binary_utils.py](../WebSpotter-reproduction/localization/binary_based/binary_utils.py) | 字段级预测向量指标与逐请求平均。 | [`analyze_location_accuracy`](../WebSpotter-reproduction/localization/binary_based/binary_utils.py#L4), [`Location_Metric_Recorder`](../WebSpotter-reproduction/localization/binary_based/binary_utils.py#L24) |

| [localization/binary_based/local_embedding.py](../WebSpotter-reproduction/localization/binary_based/local_embedding.py) | Nomic字段向量及文本缓存。 | [`Sentence_embedding`](../WebSpotter-reproduction/localization/binary_based/local_embedding.py#L8) |

| [localization/binary_based/run.py](../WebSpotter-reproduction/localization/binary_based/run.py) | 字段定位器训练与评价入口。 | [`set_seed`](../WebSpotter-reproduction/localization/binary_based/run.py#L54) |

| [localization/post_explain/explain.py](../WebSpotter-reproduction/localization/post_explain/explain.py) | 解释器选择、输入准备、embedding归因、字符/MSU聚合及标签分派。 | [`initialize_explanation_method`](../WebSpotter-reproduction/localization/post_explain/explain.py#L14), [`initialize_tokenizer`](../WebSpotter-reproduction/localization/post_explain/explain.py#L57), [`load_datasets`](../WebSpotter-reproduction/localization/post_explain/explain.py#L76), [`write_data`](../WebSpotter-reproduction/localization/post_explain/explain.py#L89), [`tokens_to_padded_indices`](../WebSpotter-reproduction/localization/post_explain/explain.py#L104), [`create_feature_mask_token`](../WebSpotter-reproduction/localization/post_explain/explain.py#L114), [`aggregate_token_importance`](../WebSpotter-reproduction/localization/post_explain/explain.py#L130), [`aggregate_token_importance_waf`](../WebSpotter-reproduction/localization/post_explain/explain.py#L142), [`calculate_token_importances`](../WebSpotter-reproduction/localization/post_explain/explain.py#L155), [`perform_explanation`](../WebSpotter-reproduction/localization/post_explain/explain.py#L181), [`analyze_attacks_accuracy`](../WebSpotter-reproduction/localization/post_explain/explain.py#L228), [`get_location_ground_truth`](../WebSpotter-reproduction/localization/post_explain/explain.py#L249) |

| [localization/post_explain/lemna.py](../WebSpotter-reproduction/localization/post_explain/lemna.py) | Captum局部解释模型接口与R fused-lasso系数拟合。 | [`LemnaModel`](../WebSpotter-reproduction/localization/post_explain/lemna.py#L6) |

| [localization/post_explain/metrics.py](../WebSpotter-reproduction/localization/post_explain/metrics.py) | 阈值候选选择、不同数据集位置真值及阈值结果评价。 | [`identify_attack_payload`](../WebSpotter-reproduction/localization/post_explain/metrics.py#L4), [`extract_params`](../WebSpotter-reproduction/localization/post_explain/metrics.py#L15), [`check_payload_accuracy_fpad`](../WebSpotter-reproduction/localization/post_explain/metrics.py#L26), [`check_payload_accuracy_pkdd`](../WebSpotter-reproduction/localization/post_explain/metrics.py#L60), [`check_payload_accuracy_poc`](../WebSpotter-reproduction/localization/post_explain/metrics.py#L79), [`check_payload_accuracy_csic`](../WebSpotter-reproduction/localization/post_explain/metrics.py#L109), [`calculate_metrics`](../WebSpotter-reproduction/localization/post_explain/metrics.py#L129), [`evaluate_dataset_performance`](../WebSpotter-reproduction/localization/post_explain/metrics.py#L188), [`get_ground_truth_fpad`](../WebSpotter-reproduction/localization/post_explain/metrics.py#L198), [`get_ground_truth_pkdd`](../WebSpotter-reproduction/localization/post_explain/metrics.py#L244), [`get_ground_truth_csic`](../WebSpotter-reproduction/localization/post_explain/metrics.py#L279), [`get_ground_truth_poc`](../WebSpotter-reproduction/localization/post_explain/metrics.py#L310) |

| [localization/post_explain/run_explain.py](../WebSpotter-reproduction/localization/post_explain/run_explain.py) | 离线请求遍历、分数记录与带归因数据导出。 | [`set_seed`](../WebSpotter-reproduction/localization/post_explain/run_explain.py#L44), [`main`](../WebSpotter-reproduction/localization/post_explain/run_explain.py#L51) |

| [model/cnn/textcnn.py](../WebSpotter-reproduction/model/cnn/textcnn.py) | 请求级TextCNN前向结构，也被文本字段替代分支复用。 | [`TextCNN`](../WebSpotter-reproduction/model/cnn/textcnn.py#L10) |

| [rule_generation/extract_rule.py](../WebSpotter-reproduction/rule_generation/extract_rule.py) | 从定位日志聚类载荷、提取公共模式并生成候选规则。 | [`initialize_distance_matrix`](../WebSpotter-reproduction/rule_generation/extract_rule.py#L14), [`update_representative`](../WebSpotter-reproduction/rule_generation/extract_rule.py#L29), [`cluster_tokens_chunk`](../WebSpotter-reproduction/rule_generation/extract_rule.py#L48), [`cluster_large_dataset`](../WebSpotter-reproduction/rule_generation/extract_rule.py#L91), [`longest_common_subsequence`](../WebSpotter-reproduction/rule_generation/extract_rule.py#L119), [`find_common_subsequence`](../WebSpotter-reproduction/rule_generation/extract_rule.py#L158), [`clean_up_line`](../WebSpotter-reproduction/rule_generation/extract_rule.py#L175), [`decode_and_update_regex`](../WebSpotter-reproduction/rule_generation/extract_rule.py#L180), [`generate_signatures`](../WebSpotter-reproduction/rule_generation/extract_rule.py#L189), [`extract_abnormal_http_parts`](../WebSpotter-reproduction/rule_generation/extract_rule.py#L217), [`clean_string`](../WebSpotter-reproduction/rule_generation/extract_rule.py#L300), [`is_valid_param_name`](../WebSpotter-reproduction/rule_generation/extract_rule.py#L306), [`generate_waf_rules`](../WebSpotter-reproduction/rule_generation/extract_rule.py#L310), [`save_cluster_details`](../WebSpotter-reproduction/rule_generation/extract_rule.py#L350), [`main`](../WebSpotter-reproduction/rule_generation/extract_rule.py#L359) |

| [run_webspotter.py](../WebSpotter-reproduction/run_webspotter.py) | 官方串行运行脚本；包含与实际保存名不一致的模型名预期。 | [`run_command`](../WebSpotter-reproduction/run_webspotter.py#L33), [`main`](../WebSpotter-reproduction/run_webspotter.py#L56) |

### 新增复现与解释工具

| 文件 | 职责 | 本文件的顶层类/函数 |
|---|---|---|

| [audit_data.py](../WebSpotter-work/audit_data.py) | 检查数据计数、哈希和完全一致请求重叠。 | 顶层脚本执行或导出 |

| [audit_semantics.py](../WebSpotter-work/audit_semantics.py) | 检查token/MSU对齐、标签映射及截断。 | 顶层脚本执行或导出 |

| [collect_results.py](../WebSpotter-work/collect_results.py) | 从常规定位日志收集与汇总结果。 | 顶层脚本执行或导出 |

| [launch.py](../WebSpotter-work/launch.py) | 限制CPU线程并执行官方入口。 | 顶层脚本执行或导出 |

| [make_trace_report.py](../WebSpotter-work/make_trace_report.py) | 将数值实验结果与源码位置写成讲解。 | [`source`](../WebSpotter-work/make_trace_report.py#L19), [`cell`](../WebSpotter-work/make_trace_report.py#L25), [`table`](../WebSpotter-work/make_trace_report.py#L28), [`vector`](../WebSpotter-work/make_trace_report.py#L32) |

| [prepare_embedding.py](../WebSpotter-work/prepare_embedding.py) | 准备Nomic缓存并检查输出维数。 | 顶层脚本执行或导出 |

| [project_paths.py](../WebSpotter-work/project_paths.py) | 读取所固定的官方源码提交。 | [`upstream_revision`](../WebSpotter-work/project_paths.py#L5) |

| [reproduce.py](../WebSpotter-work/reproduce.py) | 抽样、训练/归因/定位分阶段调度与记录。 | [`data_path`](../WebSpotter-work/reproduce.py#L33), [`run`](../WebSpotter-work/reproduce.py#L51), [`audit_label_budget`](../WebSpotter-work/reproduce.py#L78) |

| [trace_ablation.py](../WebSpotter-work/trace_ablation.py) | 固定样本特征消融、数值积分重建与请求追踪。 | [`save`](../WebSpotter-work/trace_ablation.py#L38), [`TaggedFeature`](../WebSpotter-work/trace_ablation.py#L54), [`tagged_sample`](../WebSpotter-work/trace_ablation.py#L56), [`feature`](../WebSpotter-work/trace_ablation.py#L101), [`res`](../WebSpotter-work/trace_ablation.py#L184), [`choose`](../WebSpotter-work/trace_ablation.py#L187), [`from_embedding`](../WebSpotter-work/trace_ablation.py#L202) |

### 部署与启动工具

| 文件 | 职责 | 本文件的顶层类/函数 |
|---|---|---|

| [fetch_datasets.py](../scripts/fetch_datasets.py) | 校验并恢复固定版本数据。 | [`digest`](../scripts/fetch_datasets.py#L13), [`fetch`](../scripts/fetch_datasets.py#L20) |

| [run.py](../scripts/run.py) | 统一命令分派及环境Python选择。 | 顶层脚本执行或导出 |

| [setup.py](../scripts/setup.py) | 隔离环境与依赖/模型准备。 | [`run`](../scripts/setup.py#L24) |

| [verify_snapshot.py](../scripts/verify_snapshot.py) | 验证公开快照的文件哈希、身份和记录。 | 顶层脚本执行或导出 |

## 18. 学会这些代码后应能直接判断的事情

- 检测器在分类，还是定位器在预测字段？当前梯度针对哪个模型、哪个类别？
- 一个变量保存的是字符ID、embedding、归因、MSU分数，还是随机森林概率？
- 参数默认值最终由入口还是类构造器决定？哪个分支实际执行？
- 位置标签在构造监督目标，还是已经被错误放进测试特征？
- 最终平均值实际覆盖哪些请求？归因阈值候选和RF定位输出是否被混在一起？
- 某个字段分数为0，是模型不关注、正负抵消，还是已在700字符截断之外？

这些判断直接来自代码中的张量、容器和调用位置。部署命令留在README；进一步的公式和案例数字分别见METHOD和逐请求讲解。
