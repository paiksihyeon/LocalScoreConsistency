import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from relative_defect_score import relative_defect_score
from relative_defect_score import scoring


def manual_rds(scores, size=9, alpha=0.25, epsilon=1e-8):
    result = torch.empty_like(scores)
    radius = size // 2
    for row in range(scores.shape[0]):
        for col in range(scores.shape[1]):
            window = scores[max(0, row-radius):row+radius+1,
                            max(0, col-radius):col+radius+1]
            mean = window.mean()
            result[row, col] = scores[row, col] * max(0, 1-alpha*mean/(scores[row, col]+epsilon))
    return result


def test_equations_center_and_valid_boundary():
    scores = torch.arange(1, 26, dtype=torch.float32).reshape(5, 5)
    actual = relative_defect_score(scores, neighborhood_size=3)
    assert torch.allclose(actual, manual_rds(scores, size=3))
    assert scores[0:2, 0:2].mean() == 4.0  # corner uses four valid positions
    assert scores[1:4, 1:4].numel() == 9  # center participates


@pytest.mark.parametrize("shape", [(4, 5), (2, 4, 5), (2, 1, 4, 5)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_shape_dtype_device_and_single_application(shape, dtype):
    scores = torch.rand(shape, dtype=dtype)
    original = scores.clone()
    result = relative_defect_score(scores)
    assert result.shape == scores.shape
    assert result.dtype == dtype and result.device == scores.device
    assert torch.equal(scores, original)
    assert torch.all(result <= scores)
    assert torch.all(result >= 0)
    assert not torch.allclose(relative_defect_score(result), result)


def test_defaults_and_float32_stability():
    assert scoring.relative_defect_score.__defaults__ == (9, 0.25, 1e-8)
    result = relative_defect_score(torch.tensor([[0., 1e-7], [1., 10.]], dtype=torch.float32))
    assert torch.isfinite(result).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device is unavailable")
def test_cpu_gpu_equivalence():
    scores = torch.rand(8, 8, dtype=torch.float32)
    cpu = relative_defect_score(scores)
    gpu = relative_defect_score(scores.cuda()).cpu()
    assert torch.allclose(cpu, gpu, rtol=1e-5, atol=1e-6)
