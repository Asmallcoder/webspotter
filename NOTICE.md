# Attribution and scope

This is an independent reproduction and explanation project for **Achieving Interpretable DL-based Web Attack Detection through Malicious Payload Localization**, NDSS 2026, DOI [10.14722/ndss.2026.231029](https://doi.org/10.14722/ndss.2026.231029).

The original method, TextCNN implementation, HTTP preprocessing, attribution and localization code belong to the paper authors. Source: [Sec-AI-research/WebSpotter](https://github.com/Sec-AI-research/WebSpotter), pinned commit `5cdebaa9738b94bccef22c6d88092e2f142162a2`. The tracked source files vendored under `WebSpotter-reproduction/` retain the upstream MIT license. `UPSTREAM.json` records the version. No authorship of WebSpotter itself is claimed here.

This repository adds portable setup and data verification scripts, local reproduction entry points, controlled feature ablations, numerical request traces, Chinese explanations, and reproducibility evidence. Added tooling and explanations are distributed under the same MIT terms in LICENSE. The included small detector checkpoint, derived features and traces were generated from the public upstream data, with their provenance recorded in the experiment manifests.

All nine original full dataset files are included under `WebSpotter-reproduction/datasets/`, copied byte-for-byte from the pinned public upstream commit. `datasets-manifest.json` pins every file and checksum. Nomic model weights are obtained from their original source and are not duplicated in Git. Nomic remains subject to its upstream model/code licenses and is downloaded separately. The prepared reproduction uses the author's custom model code through `trust_remote_code=True`, as documented in the original implementation.

Published results cover a small CPU experiment (500 detector-training requests, one training epoch, 50 location-labeled attack requests, 40 attack test requests). The full paper benchmark, 1% experiment and OOD result have not been reproduced here. Reported three-seed ablations vary only the random forest seed with the detector, selected requests and balanced MSUs fixed. This is not an official artifact release by the paper authors.
