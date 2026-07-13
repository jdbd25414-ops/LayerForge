from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .quality import boundary_metrics


def _mask(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.uint8) >= 128


def benchmark_cases(root: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    case_dirs = [root] if (root / "predicted").is_dir() else sorted(root.iterdir())
    for case in case_dirs:
        predicted = case / "predicted"
        corrected = case / "corrected"
        baseline = case / "baseline"
        if not predicted.is_dir() or not corrected.is_dir():
            continue
        for path in sorted(predicted.glob("*.png")):
            reference = corrected / path.name
            if not reference.exists():
                continue
            metrics = boundary_metrics(_mask(path), _mask(reference))
            baseline_path = baseline / path.name
            edit_reduction = None
            if baseline_path.exists():
                truth = _mask(reference)
                predicted_edit = int(np.count_nonzero(_mask(path) ^ truth))
                baseline_edit = int(np.count_nonzero(_mask(baseline_path) ^ truth))
                edit_reduction = 1.0 - predicted_edit / max(baseline_edit, 1)
            rows.append({"case": case.name, "part": path.stem, **metrics})
            if edit_reduction is not None:
                rows[-1]["edit_reduction"] = float(edit_reduction)
    reductions = [row["edit_reduction"] for row in rows if "edit_reduction" in row]
    summary = {
        "cases": len({row["case"] for row in rows}),
        "parts": len(rows),
        "mean_iou": float(np.mean([row["iou"] for row in rows])) if rows else 0.0,
        "mean_boundary_f1": float(np.mean([row["boundary_f1"] for row in rows])) if rows else 0.0,
        "edge_p95": float(np.percentile([row["edge_p95"] for row in rows], 95)) if rows else 0.0,
        "mean_edit_reduction": float(np.mean(reductions)) if reductions else None,
    }
    summary["passed"] = bool(
        rows
        and summary["mean_iou"] >= 0.92
        and summary["mean_boundary_f1"] >= 0.90
        and summary["edge_p95"] <= 1.5
        and (summary["mean_edit_reduction"] is None or summary["mean_edit_reduction"] >= 0.30)
    )
    return {"schema_version": 1, "summary": summary, "parts": rows}


def save_benchmark(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
