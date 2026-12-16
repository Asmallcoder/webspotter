"""Local controlled feature ablation and numerical request traces; no downloads."""
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parent / 'WebSpotter-reproduction'
RUN = HERE / 'runs/smoke-det0-loc888'
OUT = HERE / 'analysis/trace-ablation'
OUT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault('HF_HOME', str(HERE / 'cache/huggingface'))
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
os.environ.setdefault('MPLCONFIGDIR', str(HERE / 'cache/matplotlib'))
sys.path[:0] = [str(REPO), str(REPO / 'localization/post_explain'), str(REPO / 'localization/binary_based')]
import collections
import csv
import hashlib
import json
import random
import subprocess
from project_paths import upstream_revision
import time
import joblib
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from classification.utils import load_model
from explain import (load_datasets, initialize_tokenizer, get_location_ground_truth,
                     initialize_explanation_method, tokens_to_padded_indices,
                     calculate_token_importances, aggregate_token_importance)
import binary_feature as bf
from binary_utils import analyze_location_accuracy
from local_embedding import Sentence_embedding

torch.set_num_threads(4)
started = time.time()
def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2))

print('Loading cached Nomic model and existing datasets', flush=True)
emb_model = Sentence_embedding('nomic-v1.5', dim=256, device='cpu', prefix='classification: ')
tokenizer = initialize_tokenizer('fpad', 'char')
train, train_json, _, _ = load_datasets(str(RUN / 'scores/train/train.jsonl_withscore'), 'cpu')
test, test_json, _, _ = load_datasets(str(RUN / 'scores/test/test.jsonl_withscore'), 'cpu')
for dataset in [train, test]:
    for req in dataset:
        if hasattr(req, 'importance_scores'):
            req.importance_scores = [score for text, score in req.importance_scores]
id_to_index = {id(req): i for i, req in enumerate(train)}
original_sample = bf.get_binary_sample
generated = []
failures = []
class TaggedFeature(list):
    pass
def tagged_sample(req, truth, index, *args, **kwargs):
    try:
        feature, label = original_sample(req, truth, index, *args, **kwargs)
        feature = TaggedFeature(feature)
        feature.key = (id_to_index[id(req)], index)
        generated.append(feature.key)
        return feature, label
    except Exception as exc:
        failures.append(repr(exc))
        raise

# Use the author's sampler and balancing; attach identity without changing values.
random.seed(888)
np.random.seed(888)
torch.manual_seed(888)
bf.get_binary_sample = tagged_sample
try:
    balanced = bf.get_binary_dataset_plus(train, train_json, 'fpad', tokenizer,
        feature_method='score_sort', k=10, balance=1.0, sample_rate=0.1, poison_ratio=0)
finally:
    bf.get_binary_sample = original_sample
assert not failures, failures
keys = [feature.key for feature, label in balanced]
y_train = np.array([label for feature, label in balanced])
budget = json.loads((RUN / 'label-budget-rate0.1.json').read_text())
selected_requests = budget['selected_indices']
assert set(i for i, j in generated) == set(selected_requests)
assert len(generated) == sum(len(train[i].alignment) - 1 for i in selected_requests)
print(f'Fixed training identities: {len(keys)} MSUs, labels {dict(collections.Counter(y_train.tolist()))}', flush=True)

# Preserve original per-request encoding/caching behavior, including selected order.
for i in selected_requests:
    bf.prepare_embedding([part for part, chars in train[i].alignment], emb_model)
eligible = []
for i, req in enumerate(test):
    if not hasattr(req, 'importance_scores'):
        continue
    tokens, alignment = tokenizer(req)
    req.alignment = alignment
    parts = [part for part, chars in alignment]
    truth = get_location_ground_truth('fpad', test_json[i], parts)
    assert len(parts) == len(req.importance_scores) == len(truth)
    bf.prepare_embedding(parts, emb_model)
    eligible.append((i, truth))

def feature(req, truth, index, method):
    return original_sample(req, truth, index, feature_method=method, k=10, emb_model=emb_model)[0]

methods = ['score_sort', 'textemb', 'score_sort_with_textemb']
train_matrices = {}
test_matrices = {}
test_keys = [(i, j) for i, truth in eligible for j in range(1, len(truth))]
truth_by_request = dict(eligible)
for method in methods:
    train_matrices[method] = np.asarray([feature(train[i], get_location_ground_truth('fpad', train_json[i],
        [part for part, chars in train[i].alignment]), j, method) for i, j in keys])
    test_matrices[method] = np.asarray([feature(test[i], truth_by_request[i], j, method) for i, j in test_keys])
assert np.array_equal(train_matrices[methods[2]][:, :10], train_matrices[methods[0]])
assert np.array_equal(train_matrices[methods[2]][:, 10:], train_matrices[methods[1]])
assert np.array_equal(test_matrices[methods[2]][:, :10], test_matrices[methods[0]])
assert np.array_equal(test_matrices[methods[2]][:, 10:], test_matrices[methods[1]])
np.savez_compressed(OUT / 'feature_matrices.npz', y_train=y_train,
    **{'train_' + k: v for k, v in train_matrices.items()},
    **{'test_' + k: v for k, v in test_matrices.items()})
save(OUT / 'sample_identities.json', dict(selected_requests=selected_requests, balanced_train_keys=keys,
    test_keys=test_keys, train_label_counts=dict(collections.Counter(map(str, y_train))),
    all_generated_before_balance=len(generated)))

all_results = []
predictions = {}
models = {}
metric_names = ['precision', 'recall', 'f1', 'accuracy', 'hamming', 'jaccard']
for seed in [888, 889, 890]:
    for method in methods:
        np.random.seed(seed)
        # Same default estimator as upstream; global NumPy seed controls RNG.
        model = RandomForestClassifier()
        model.fit(train_matrices[method], y_train)
        flat_pred = model.predict(test_matrices[method])
        probability = model.predict_proba(test_matrices[method])[:, list(model.classes_).index(1)]
        offset = 0
        per_request = {}
        for i, truth in eligible:
            count = len(truth) - 1
            pred = [0] + flat_pred[offset:offset + count].tolist()
            proba = [None] + probability[offset:offset + count].tolist()
            metrics = dict(zip(metric_names, map(float, analyze_location_accuracy(pred, truth))))
            per_request[str(i)] = dict(truth=truth, predictions=pred, rf_probability=proba, metrics=metrics)
            offset += count
        assert offset == len(flat_pred)
        avg = {name: float(np.mean([r['metrics'][name] for r in per_request.values()])) for name in metric_names}
        result = dict(method=method, seed=seed, dimensions=train_matrices[method].shape[1],
            train_msus=len(keys), evaluated_requests=len(eligible), **avg)
        all_results.append(result)
        predictions[f'{method}-{seed}'] = per_request
        if seed == 888:
            models[method] = model
            joblib.dump(model, OUT / f'rf-{method}-888.joblib')
        print(json.dumps(result), flush=True)
save(OUT / 'predictions.json', predictions)
with (OUT / 'ablation.csv').open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(all_results[0]))
    writer.writeheader()
    writer.writerows(all_results)
summary = []
for method in methods:
    values = [row for row in all_results if row['method'] == method]
    summary.append(dict(method=method, dimensions=values[0]['dimensions'],
        **{name + '_mean': float(np.mean([v[name] for v in values])) for name in metric_names},
        **{name + '_std': float(np.std([v[name] for v in values], ddof=1)) for name in metric_names}))
save(OUT / 'ablation_summary.json', summary)

# Check the exact fused baseline against the previous official run, without tuning.
baseline = json.loads((HERE / 'summary-including-smoke.json').read_text())[0]
fused_888 = next(r for r in all_results if r['method'] == methods[2] and r['seed'] == 888)
baseline_difference = {name: fused_888[name] - baseline[name + '_mean'] for name in ['precision', 'recall', 'f1', 'jaccard']}
print('Difference from prior official fused baseline:', baseline_difference, flush=True)

net, word2id, id2word, detector_args, n_class = load_model(str(RUN / 'models/textcnn-700-FPAD-512-None-42.pth'))
net.eval()
detector = {}
for i, truth in eligible:
    tokens, alignment = tokenizer(test[i])
    x = torch.tensor([tokens_to_padded_indices(tokens, word2id, 700)])
    with torch.no_grad():
        logits = net(x)[0]
    detector[i] = dict(predicted=int(logits.argmax()), true=int(test[i].label))

def res(method, i):
    return predictions[f'{method}-888'][str(i)]
chosen = []
def choose(reason, candidates):
    for i in candidates:
        if i not in [c['test_index'] for c in chosen]:
            chosen.append(dict(test_index=i, reason=reason))
            return
indices = [i for i, truth in eligible]
choose('检测类别正确且融合定位完全正确', [i for i in indices if detector[i]['predicted'] == detector[i]['true'] and res(methods[2], i)['metrics']['f1'] == 1])
choose('融合改善仅重要性特征的定位结果，仍可能保留误报', [i for i in indices if res(methods[2], i)['metrics']['f1'] > res(methods[0], i)['metrics']['f1']])
choose('融合仍然失败或不完整的案例', sorted([i for i in indices if res(methods[2], i)['metrics']['f1'] < 1], key=lambda i: res(methods[2], i)['metrics']['f1']))
choose('真实攻击被检测器预测为正常，原版条件定位评估仍包含它', [i for i in indices if detector[i]['predicted'] == 0])
if len(chosen) < 4:
    choose('多个恶意语义单元的案例', [i for i, truth in eligible if sum(truth) > 1])
if len(chosen) < 4:
    choose('攻击类别误判但仍可定位的案例', [i for i in indices if detector[i]['predicted'] != detector[i]['true']])

def from_embedding(e):
    z = e.unsqueeze(1)
    convolved = [conv(z).squeeze(3) for conv in net.convs]
    pooled = [F.max_pool1d(v, v.size(2)).squeeze(2) for v in convolved]
    return net.fc2(net.fc1(net.dropout(torch.cat(pooled, 1))))

lig, _ = initialize_explanation_method(net, 'ig')
nodes, weights = np.polynomial.legendre.leggauss(50)
alphas = (nodes + 1) / 2
weights = weights / 2
traces = []
for case_number, case in enumerate(chosen, 1):
    i = case['test_index']
    print(f'Tracing request {i}: {case["reason"]}', flush=True)
    req = test[i]
    tokens, alignment = tokenizer(req)
    parts = [part for part, chars in alignment]
    lengths = [len(chars) for part, chars in alignment]
    truth = truth_by_request[i]
    x = torch.tensor([tokens_to_padded_indices(tokens, word2id, 700)])
    with torch.no_grad():
        embedding = net.embedding(x).detach()
        logits = net(x).detach()
        baseline_logits = net(torch.zeros_like(x)).detach()
    assert torch.allclose(from_embedding(embedding), logits)
    target = int(logits.argmax())
    attribution, convergence = lig.attribute(x, target=target, n_steps=50, return_convergence_delta=True)
    path = (torch.tensor(alphas, dtype=embedding.dtype)[:, None, None] * embedding).requires_grad_(True)
    path_logits = from_embedding(path)
    path_grads = torch.autograd.grad(path_logits[:, target].sum(), path)[0]
    mean_grad = (path_grads * torch.tensor(weights, dtype=embedding.dtype)[:, None, None]).sum(0, keepdim=True)
    reconstruction = embedding * mean_grad
    attr_error = float((reconstruction - attribution).abs().max())
    assert torch.allclose(reconstruction, attribution, atol=2e-6, rtol=2e-4), attr_error
    token_scores = calculate_token_importances(embedding, attribution[0], 700, 'abs_dot')
    unit_scores = aggregate_token_importance(token_scores, parts, lengths)
    cache_error = float(np.max(np.abs(np.array([s for p, s in unit_scores]) - np.array(req.importance_scores))))
    assert cache_error < 2e-5, cache_error
    rows = []
    offset = 0
    for j, (part, length) in enumerate(zip(parts, lengths)):
        siblings = sorted([k for k in range(len(parts)) if k != j], key=lambda k: req.importance_scores[k], reverse=True)[:9]
        rows.append(dict(index=j, text=part, start=offset, end=offset + length,
            visible_characters=max(0, min(offset + length, 700) - min(offset, 700)),
            truth=int(truth[j]), importance=float(unit_scores[j][1]),
            feature_score=feature(req, truth, j, methods[0]), sibling_indices=siblings,
            text_embedding_first8=emb_model(part)[:8], text_embedding_norm=float(np.linalg.norm(emb_model(part))),
            predictions={method: res(method, i)['predictions'][j] for method in methods},
            rf_probability={method: res(method, i)['rf_probability'][j] for method in methods}))
        offset += length
    malicious_positions = [p for row in rows if row['truth'] for p in range(row['start'], min(row['end'], 700))]
    positions = malicious_positions or list(range(min(len(tokens), 700)))
    token_index = max(positions, key=lambda p: abs(token_scores[p]))
    dimension = int(attribution[0, token_index].abs().argmax())
    coordinate = dict(token_index=token_index, character=tokens[token_index], embedding_dimension=dimension,
        embedding_value=float(embedding[0, token_index, dimension]),
        weighted_average_gradient=float(mean_grad[0, token_index, dimension]),
        attribution=float(attribution[0, token_index, dimension]),
        alphas=alphas.tolist(), weights=weights.tolist(),
        gradients=path_grads[:, token_index, dimension].tolist(),
        target_logits=path_logits[:, target].detach().tolist())
    trace = dict(case_number=case_number, **case, raw_request={k: test_json[i].get(k) for k in ['method', 'url', 'body', 'label', 'location']},
        detector=dict(**detector[i], logits=logits[0].tolist(), probabilities=F.softmax(logits, 1)[0].tolist(),
            baseline_logits=baseline_logits[0].tolist(), target=target),
        token_count=len(tokens), padding_count=max(0, 700-len(tokens)), truncated_count=max(0, len(tokens)-700),
        unknown_count=sum(c not in word2id for c in tokens[:700]),
        first20_tokens=tokens[:20], first20_ids=x[0, :20].tolist(), shapes=dict(ids=list(x.shape), embedding=list(embedding.shape),
            convs=[[1, 128, 700-size+1] for size in [3,4,5,6]], pooled=[1,512], fc1=[1,256], logits=[1,5],
            interpolation_path=list(path.shape), attribution=list(attribution.shape)),
        ig=dict(method='gausslegendre', steps=50, sum=float(attribution.sum()),
            target_logit_difference=float(logits[0,target]-baseline_logits[0,target]),
            convergence_delta=float(convergence.item()), reconstruction_max_error=attr_error, cached_msu_max_error=cache_error),
        coordinate_example=coordinate, msus=rows,
        metrics={method: res(method,i)['metrics'] for method in methods},
        top_characters=[dict(index=p, character=tokens[p], contribution=token_scores[p]) for p in sorted(range(min(len(tokens),700)), key=lambda p:abs(token_scores[p]), reverse=True)[:12]])
    case_dir = OUT / f'case-{case_number}-request-{i}'
    case_dir.mkdir(exist_ok=True)
    save(case_dir / 'trace.json', trace)
    np.savez_compressed(case_dir / 'tensors.npz', input_ids=x.numpy(), embedding=embedding.numpy(),
        weighted_average_gradient=mean_grad.numpy(), attribution=attribution.detach().numpy(),
        token_scores=np.array(token_scores), feature_266=test_matrices[methods[2]][[k for k,(r,j) in enumerate(test_keys) if r==i]])
    traces.append(trace)
    del path, path_logits, path_grads, mean_grad, attribution

save(OUT / 'traces.json', traces)
manifest = dict(scope='local small-sample mechanism analysis, not full paper reproduction',
    detector_seed=0, sampling_and_balance_seed=888, rf_seeds=[888,889,890],
    detector_training_requests=500, detector_training_epochs=1, annotated_requests=len(selected_requests),
    balanced_training_msus=len(keys), test_requests=len(eligible), test_msus=len(test_keys),
    balanced_sample_identity_sha256=hashlib.sha256(json.dumps(keys).encode()).hexdigest(),
    test_identity_sha256=hashlib.sha256(json.dumps(test_keys).encode()).hexdigest(),
    baseline_differences=baseline_difference, original_sampler_failures=failures,
    exact_fused_feature_concatenation_verified=True, seconds=time.time()-started,
    source_commit=upstream_revision(REPO))
checkpoint = RUN / 'models/textcnn-700-FPAD-512-None-42.pth'
manifest['detector_checkpoint_sha256'] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
manifest['source_scored_data_sha256'] = {
    path.relative_to(HERE.parent).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
    for path in [RUN / 'scores/train/train.jsonl_withscore', RUN / 'scores/test/test.jsonl_withscore']}
save(OUT / 'manifest.json', manifest)
print('Completed:', json.dumps(manifest, ensure_ascii=False), flush=True)
