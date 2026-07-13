from __future__ import annotations

import numpy as np
from PIL import Image

from layerforge.benchmarking import benchmark_cases


def test_benchmark_passes_identical_mask_pair(tmp_path) -> None:
    predicted = tmp_path / "case" / "predicted"
    corrected = tmp_path / "case" / "corrected"
    predicted.mkdir(parents=True)
    corrected.mkdir(parents=True)
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[5:27, 7:25] = 255
    Image.fromarray(mask).save(predicted / "torso.png")
    Image.fromarray(mask).save(corrected / "torso.png")
    report = benchmark_cases(tmp_path)
    assert report["summary"]["passed"]
    assert report["summary"]["parts"] == 1


def test_benchmark_requires_thirty_percent_improvement_when_baseline_exists(tmp_path) -> None:
    case = tmp_path / "case"
    for name in ("predicted", "corrected", "baseline"):
        (case / name).mkdir(parents=True)
    truth = np.zeros((32, 32), dtype=np.uint8)
    truth[8:24, 8:24] = 255
    baseline = truth.copy()
    baseline[4:8, 8:24] = 255
    Image.fromarray(truth).save(case / "predicted" / "part.png")
    Image.fromarray(truth).save(case / "corrected" / "part.png")
    Image.fromarray(baseline).save(case / "baseline" / "part.png")
    report = benchmark_cases(tmp_path)
    assert report["summary"]["mean_edit_reduction"] == 1.0
    assert report["summary"]["passed"]
