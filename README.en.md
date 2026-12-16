# webspotter — Installation and execution

[中文部署说明](README.md) · [Method overview](docs/METHOD.md) · [Detailed code walkthrough (Chinese)](docs/CODE_WALKTHROUGH.md) · [Numerical request cases](WebSpotter-work/analysis/trace-ablation/逐模块追踪与消融解读.md)

This project runs reproduction experiments from the command line. This page covers installation, commands and output locations. Algorithm explanations and ablation interpretation are in [docs/METHOD.md](docs/METHOD.md).

## Requirements

- Python **3.9** with `venv` and `pip`, plus Git.
- CPU setup supports macOS and Linux; Apple Silicon CPU has been tested.
- CUDA setup requires Linux and a compatible NVIDIA driver. GPU installation has not been validated on a server in this reproduction.
- The repository includes all nine original datasets (approximately 135MB). Initial setup separately downloads Python dependencies and Nomic model weights (approximately 523MB), with additional space needed for caches.

## Clone and check the published files

```bash
git clone https://github.com/Asmallcoder/webspotter.git
cd webspotter
python3 scripts/run.py verify
```

The verification command uses only the standard library and checks the datasets, checkpoint, scored requests and published experiment records. Run the following commands from the repository root.

## Install and prepare the model

```bash
# CPU environment and Nomic cache
python3.9 scripts/setup.py --device cpu --model

# Alternatively, on a Linux NVIDIA system
python3.9 scripts/setup.py --device cuda --model
```

The installer creates `WebSpotter-work/.venv`, installs the fixed dependencies and checks them. CUDA setup also checks PyTorch GPU availability. The default model cache is `WebSpotter-work/cache/huggingface/`.

For separate dependency and model preparation:

```bash
python3.9 scripts/setup.py --device cpu
python3 scripts/run.py prepare-model
```

To use an existing compatible environment, run `WebSpotter-work/prepare_embedding.py` with that environment first, then pass `--python /path/to/environment/bin/python` to `scripts/run.py`. `HF_HOME` may point to an existing model cache and should remain the same for preparation and execution.

## Run experiments

```bash
# Reuse the included detector and attribution files for ablations and four traces
python3 scripts/run.py analysis

# Re-train the 500-request, one-epoch small pipeline
python3 scripts/run.py smoke

# Optional full FPAD run
python3 scripts/run.py full

# Requires the matching completed full FPAD model and training scores
python3 scripts/run.py ood
```

The analysis uses the prepared model cache offline. In the published CPU check it took approximately 30 seconds, excluding installation and downloads. Running the training/attribution pipeline takes longer. Re-running replaces the corresponding working outputs; the published snapshot is recoverable from Git history.

For stage-by-stage execution, custom seeds, labeling rates and optional rule generation, see the [Chinese deployment guide](README.md).

## Output locations

| Task | Output |
|---|---|
| Ablations and numerical traces | `WebSpotter-work/analysis/trace-ablation/` |
| Generated explanation | `WebSpotter-work/analysis/trace-ablation/逐模块追踪与消融解读.md` |
| Small pipeline checkpoint, scores and logs | `WebSpotter-work/runs/smoke-det0-loc888/` |
| Default full pipeline | `WebSpotter-work/runs/full-det0-loc888/` |

Within a run, `train.log`, `attribute-train.log`, `attribute-test.log` and `localize-*.log` describe the stages. `manifest-rate*.json` and `stages.jsonl` record versions, seeds and commands. The localization folder contains per-request `evaluation_data.txt` files.

To collect regular full-run metrics:

```bash
WebSpotter-work/.venv/bin/python WebSpotter-work/collect_results.py
```

The standalone analysis writes its own ablation CSV directly. Add `--include-smoke` to the collector for regular small-pipeline runs.

## Data recovery and common issues

```bash
python3 scripts/fetch_datasets.py --datasets all
python3 scripts/run.py audit
```

The downloader verifies existing files and restores missing/mismatched data from the pinned upstream commit. For a missing environment, run the setup command; for an offline model-loading failure, prepare the model under the same `HF_HOME`. If a stage cannot find model or scored-data files, complete its matching preceding stage first.

For file roles and installation details, use [README.md](README.md). For the method, experimental scope and results, use [docs/METHOD.md](docs/METHOD.md). Original authorship and license terms are in [NOTICE.md](NOTICE.md) and [LICENSE](LICENSE).
