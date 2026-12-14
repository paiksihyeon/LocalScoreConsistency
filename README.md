# Relative Defect Score (RDS)

**Paper:** *Unsupervised Anomaly Detection in Printed Circuit Boards Using Relative Defect Score for Normality Variation*

**Authors:** Gyu-Il Kim, Si-Hyeon Paik, Mohd Asyraf Zulkifley, and Jaesung Lee

## Overview

Relative Defect Score (RDS) is a training-free anomaly score recalibration method for unsupervised anomaly detection in printed circuit boards (PCBs).

RDS suppresses spatially consistent anomaly responses associated with normal structural variations while preserving locally prominent defect responses. It can be integrated into existing patch-based anomaly detection models without modifying their architectures, feature extraction, memory banks, or training procedures.

This repository provides the RDS implementation and an evaluation example using PatchCore.

## Method

Given a baseline patch-level anomaly score \(S_{\mathrm{base}}(p)\) and a centered neighborhood \(W(p)\), RDS is computed as follows:

**1. Neighborhood Mean**

$$
\mu_W(p)=\frac{1}{|W(p)|}\sum_{q\in W(p)}S_{\mathrm{base}}(q)
$$

**2. Local Score Consistency Ratio**

$$
E(p)=\frac{\mu_W(p)}{S_{\mathrm{base}}(p)+\epsilon}
$$

**3. Score Reduction Coefficient**

$$
\gamma(p)=\max(0,1-\alpha E(p))
$$

**4. Relative Defect Score**

$$
S_{\mathrm{final}}(p)=S_{\mathrm{base}}(p)\gamma(p)
$$

The neighborhood includes the center patch and considers only valid patches at image boundaries.

## Installation

Python 3.10 or newer is required.

```bash
git clone https://github.com/paiksihyeon/LocalScoreConsistency.git
cd LocalScoreConsistency

conda env create -f environment.yml
conda activate relative-defect-score
```

Alternatively, install the package using pip:

```bash
python -m pip install -e '.[test]'
```

For PatchCore evaluation, install the official [PatchCore implementation](https://github.com/amazon-research/patchcore-inspection):

```bash
git clone https://github.com/amazon-research/patchcore-inspection.git ../patchcore-inspection
git -C ../patchcore-inspection checkout fcaa92f124fb1ad74a7acf56726decd4b27cbcad
python -m pip install --no-deps -e ../patchcore-inspection
```

## Usage

```python
import torch
from relative_defect_score import relative_defect_score

scores = torch.rand(32, 32, dtype=torch.float32)

final_scores = relative_defect_score(
    scores,
    neighborhood_size=9,
    alpha=0.25,
    epsilon=1e-8,
)
```

| Parameter | Default | Description |
|---|---:|---|
| `neighborhood_size` | 9 | Local neighborhood size |
| `alpha` | 0.25 | Score suppression coefficient |
| `epsilon` | 1e-8 | Numerical stability constant |

The function supports score maps of shape `[H, W]`, `[B, H, W]`, and `[B, 1, H, W]`. Input scores must be finite and non-negative. Float32 is recommended.

RDS is applied once to native patch-level anomaly scores before interpolation and smoothing.

## Datasets

The PatchCore evaluation supports six PCB datasets:

- MeiweiPCB_AD
- PCBBank_AD
- VisAPCB_AD
- PCB_Soldering_Defect_AD
- RobustAD_PCB_AD
- VIADUCT_PCB_AD

Prepare each processed dataset using the following directory structure:

```text
dataset/
├── train/good/
├── val/good/
├── test/
│   ├── good/
│   └── defect/
└── ground_truth/
    └── defect/
```

Defect masks must match the corresponding image filename stem, optionally followed by `_mask`.

Create a local configuration file and update the dataset paths:

```bash
cp configs/datasets.example.json configs/datasets.local.json
```

## Evaluation

Baseline and Proposed share the same PatchCore model, memory bank, test features, and raw patch scores.

### Single Dataset

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/evaluate_patchcore.py \
    --dataset MeiweiPCB_AD \
    --config configs/datasets.local.json \
    --gpu 0 \
    --repetition 1 \
    --fold 1 \
    --seed 0
```

### All Datasets

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/evaluate_patchcore.py \
    --dataset all \
    --config configs/datasets.local.json \
    --gpu 0 \
    --repetition 1 \
    --fold 1 \
    --seed 0
```

### Full Evaluation

For three repetitions of five-fold evaluation:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/evaluate_patchcore.py \
    --dataset all \
    --config configs/datasets.local.json \
    --gpu 0 \
    --full
```

## Results

Evaluation results are automatically saved in `results/`.

```text
results/
├── MeiweiPCB_AD/
│   └── repeat_1/
│       └── fold_1/
│           └── metrics.csv
└── summary.csv
```

The reported pixel-level evaluation metrics are Pixel AP, F1-score, Precision, Recall, FDR, and FPR.

## Citation

If you use this implementation in your research, please cite:

> Gyu-Il Kim, Si-Hyeon Paik, Mohd Asyraf Zulkifley, and Jaesung Lee. *Unsupervised Anomaly Detection in Printed Circuit Boards Using Relative Defect Score for Normality Variation.*

## License

This repository is released under the [MIT License](LICENSE). External implementations retain their respective licenses.
