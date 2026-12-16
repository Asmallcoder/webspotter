# WebSpotter Reproduction & Numerical Walkthrough

[中文说明](README.md) · [Step-by-step walkthrough / 逐模块解读](WebSpotter-work/analysis/trace-ablation/逐模块追踪与消融解读.md) · [Raw ablations](WebSpotter-work/analysis/trace-ablation/ablation.csv)

An independent, runnable reproduction workspace for **Achieving Interpretable DL-based Web Attack Detection through Malicious Payload Localization**, NDSS 2026. It includes the pinned upstream source, **all nine original dataset files**, a small trained detector, numerical traces for four real requests, and controlled feature ablations.

**Scope:** this repository verifies the full pipeline on a small CPU experiment. It does **not** claim to reproduce the full paper benchmark, the 1% labeling result, or FPAD-OOD performance. See [NOTICE.md](NOTICE.md) for attribution and licensing.

## Start without installing ML dependencies

```bash
git clone https://github.com/Asmallcoder/webspotter.git
cd webspotter
python3 scripts/run.py verify
```

Read the [walkthrough](WebSpotter-work/analysis/trace-ablation/逐模块追踪与消融解读.md) on GitHub, or open the adjacent HTML file locally. Verification checks dataset/checkpoint hashes, fixed sample identities and the published experiment records using only the Python standard library.

## Re-run the feature ablations and request traces

Use **Python 3.9**. The installer creates `WebSpotter-work/.venv` without changing the global Python environment. The Nomic text model is downloaded separately on first setup (approximately 523MB of model weights); the datasets are already included.

```bash
python3.9 scripts/setup.py --device cpu --model
python3 scripts/run.py analysis
```

The analysis reuses the included small TextCNN checkpoint and cached attribution files. It fixes the same 50 labeled attack requests and the same 126 balanced training MSUs for all feature variants, then varies the random forest seed (888, 889, 890). The trace script uses the prepared Nomic cache offline. No detector retraining is needed for this command.

## Re-train the small pipeline, or run full experiments

```bash
# 500 detector-training requests; 50 test requests; one epoch
python3 scripts/run.py smoke

# Optional, substantially larger experiments; not validated as paper results here
python3 scripts/run.py full
python3 scripts/run.py ood       # requires a completed full FPAD run first
```

For a Linux NVIDIA environment, use `python3.9 scripts/setup.py --device cuda --model`. The original artifact recommends at least 16GB RAM and approximately 12GB GPU memory. This project was tested on macOS Apple Silicon CPU; the Linux installer is provided but has not been validated on an actual GPU server in this reproduction.

Individual commands and controls are documented in [WebSpotter-work/README.md](WebSpotter-work/README.md). The root-level `scripts/run.py` entry point can be launched from any working directory. Detailed low-level commands assume the repository root as the working directory. Re-running an analysis replaces its working outputs; the published snapshot remains recoverable from Git history.

## Published small-sample result

The detector was trained on 500 requests for one epoch. Localization used 50 location-labeled attack requests, balanced to 63 positive and 63 negative MSUs, and evaluated all 40 attack requests in the 50-request test sample. Metrics are averaged per request, matching the original implementation. Normal requests are excluded from these localization metrics.

| Localization features | Dimensions | F1 mean ± sample SD | Jaccard mean |
|---|---:|---:|---:|
| Importance only | 10 | 0.619773 ± 0.012807 | 0.555808 |
| Text only | 256 | 0.780179 ± 0.031346 | 0.709144 |
| Fused | 266 | **0.852091 ± 0.002900** | **0.805188** |

The three seeds vary only forest randomness: the detector, annotation sample and balanced MSUs are fixed. The fused seed-888 F1 exactly matches the previously run upstream localization pipeline (0.851172). A traced failure case shows that text-only localization can succeed while fusion fails, so the aggregate advantage is not a guarantee for individual requests.

## What is included

```text
WebSpotter-reproduction/           Pinned original source and all original datasets
WebSpotter-work/
  reproduce.py                    Small/full FPAD and OOD pipeline entry points
  trace_ablation.py               Controlled feature ablations and numerical traces
  make_trace_report.py            Chinese explanation generated from actual outputs
  runs/smoke-det0-loc888/          Small detector, scored requests and original logs
  analysis/trace-ablation/         CSV results, models, arrays and four trace cases
scripts/                          Setup, data verification and convenience commands
UPSTREAM.json                     Original repository and pinned commit
datasets-manifest.json            Original dataset byte counts and SHA256 values
.github/workflows/verify.yml       Dependency-free snapshot verification in CI
```

Virtual environments, Python caches, Nomic model weights and authentication files are excluded. Full datasets are stored as ordinary Git files; the largest is approximately 69MB. To restore or independently validate original data:

```bash
python3 scripts/fetch_datasets.py --datasets all
```

The downloader uses the pinned original commit and atomic SHA256-verified replacement, and skips existing verified files. It also accepts `--dry-run` and `--from-local /path/to/original-checkout`.

## Implementation details worth checking

- IG explains the **predicted class logit**, not its softmax probability or necessarily the true attack class. Captum's default integration uses 50 Gauss–Legendre nodes.
- The upstream `abs_dot` branch sums signed embedding attributions; it does not take their absolute values. The report reconstructs the weighted gradient integral numerically.
- The 512-dimensional detector character embedding and 256-dimensional Nomic MSU embedding are different representations.
- Upstream sub-100% request selection is importance-guided and computes its requested count from all requests. In this sample `sample_rate=0.1` selects 50/400 scored attack requests (12.5%), rather than a uniform 10% attack sample.
- The original automation/checkpoint filename mismatch is handled by the added entry point. Training and localization seeds are recorded separately from the fixed filename suffix.
- Dataset audits and the distinction between conditional localization and end-to-end detection are documented in [STATUS.md](WebSpotter-work/STATUS.md).

## Attribution

Original paper: [NDSS page](https://www.ndss-symposium.org/ndss-paper/achieving-interpretable-dl-based-web-attack-detection-through-malicious-payload-localization/) · [DOI](https://doi.org/10.14722/ndss.2026.231029).

Original code/data: [Sec-AI-research/WebSpotter](https://github.com/Sec-AI-research/WebSpotter), commit `5cdebaa9738b94bccef22c6d88092e2f142162a2`, MIT license. The original license is preserved both at the repository root and inside the vendored source. Added reproduction scripts and explanations use the same MIT terms. Please cite the original paper for the method and credit this repository when reusing its reproduction tooling or explanations.
