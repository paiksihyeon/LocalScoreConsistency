import csv
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from relative_defect_score.adapters import patchcore
from relative_defect_score import scoring

spec = importlib.util.spec_from_file_location("evaluate_patchcore", ROOT / "scripts" / "evaluate_patchcore.py")
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)


def test_shared_raw_and_native_postprocessing(monkeypatch):
    raw = np.full((1, 32, 32), 2, dtype=np.float32)
    raw[0, 16, 16] = 8
    calls = []

    class Segmentor:
        def convert_to_segmentation(self, values):
            calls.append(values.copy())
            return [values[0] + 1]

    model = SimpleNamespace(
        forward_modules=SimpleNamespace(eval=lambda: None),
        _embed=lambda images, provide_patch_shapes: (np.zeros((1024, 2), dtype=np.float32), [(32, 32)]),
        anomaly_scorer=SimpleNamespace(predict=lambda features: (raw.reshape(-1), None, None)),
        anomaly_segmentor=Segmentor(),
    )
    monkeypatch.setattr(patchcore, "_Images", lambda paths: paths)
    monkeypatch.setattr(patchcore, "DataLoader", lambda dataset, **kwargs: [{"image": torch.zeros((1, 3, 256, 256))}])
    baseline, proposed = next(patchcore.paired_maps(model, ["image"], torch.device("cpu"), 1))
    assert len(calls) == 2
    assert np.array_equal(calls[0], raw)
    assert np.allclose(calls[1], scoring.relative_defect_score(torch.from_numpy(raw)).numpy())
    assert np.array_equal(baseline[0], calls[0][0] + 1)
    assert np.array_equal(proposed[0], calls[1][0] + 1)
    assert scoring.__file__.startswith(str(ROOT / "src"))


def test_summary_rebuild_does_not_duplicate(tmp_path):
    unit = tmp_path / "MeiweiPCB_AD" / "repeat_1" / "fold_1" / "metrics.csv"
    rows = [{"Method": name, **{field: 0.5 for field in evaluation.METRICS}}
            for name in ("Baseline", "Proposed")]
    evaluation.write_csv(unit, evaluation.UNIT_FIELDS, rows)
    first = evaluation.rebuild_summary(tmp_path)
    second = evaluation.rebuild_summary(tmp_path)
    assert first == second and len(second) == 2
    with (tmp_path / "summary.csv").open(newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 2
    (unit.parent / "failure.txt").write_text("failed")
    assert evaluation.rebuild_summary(tmp_path) == []
