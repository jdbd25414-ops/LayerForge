from __future__ import annotations

from layerforge.learning import merge_learning_profile


def test_learning_profile_uses_sample_weighted_averages() -> None:
    old = {
        "jobs": 2,
        "classes": {"hair": {"samples": 2, "metrics": {"edit_ratio": 0.2}}},
    }
    update = {
        "jobs": 1,
        "classes": {"hair": {"samples": 1, "metrics": {"edit_ratio": 0.5}}},
    }
    merged = merge_learning_profile(old, update)
    assert merged["jobs"] == 3
    assert merged["classes"]["hair"]["samples"] == 3
    assert abs(merged["classes"]["hair"]["metrics"]["edit_ratio"] - 0.3) < 1e-9
