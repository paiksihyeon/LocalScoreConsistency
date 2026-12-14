"""Minimal RDS placement; the full dataset runner is scripts/evaluate_patchcore.py."""

import sys
from pathlib import Path

# In this checkout, a local compatibility module has the package's import name.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from relative_defect_score import relative_defect_score

# This float32 [batch, native-height, native-width] tensor stands for PatchCore's
# raw one-nearest-neighbor patch score, before its native segmentor is called.
raw_patch_score = torch.rand(2, 32, 32, dtype=torch.float32)
baseline_native = raw_patch_score
proposed_native = relative_defect_score(raw_patch_score)

# Feed each native grid to the SAME PatchCore segmentor:
# model.anomaly_segmentor.convert_to_segmentation(native.cpu().numpy())
# That segmentor performs bilinear interpolation to 256×256 and Gaussian sigma 4.
print("Baseline native shape:", tuple(baseline_native.shape))
print("Proposed native shape:", tuple(proposed_native.shape))
