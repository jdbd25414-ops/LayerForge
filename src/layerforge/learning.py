from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .image_ops import read_mask_channel
from .models import JobManifest
from .quality import boundary_metrics


def collect_correction_statistics(
    manifest: JobManifest, job_root: Path, snapshot: Path
) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, float]]] = defaultdict(list)
    for part in manifest.parts:
        before_path = snapshot / f"{part.id}-review.png"
        after_path = job_root / part.review_mask if part.review_mask else None
        if not before_path.exists() or after_path is None or not after_path.exists():
            continue
        before = read_mask_channel(before_path, (manifest.width, manifest.height)) >= 128
        after = read_mask_channel(after_path, (manifest.width, manifest.height)) >= 128
        added = int(np.count_nonzero(after & ~before))
        removed = int(np.count_nonzero(before & ~after))
        before_area = max(int(np.count_nonzero(before)), 1)
        metrics = boundary_metrics(before, after)
        grouped[part.quality_profile].append(
            {
                **metrics,
                "added_ratio": added / before_area,
                "removed_ratio": removed / before_area,
                "edit_ratio": (added + removed) / before_area,
                "detailer_used": float(part.detailer_bbox is not None),
                "prompt_count": float(len(part.positive_points) + len(part.negative_points)),
            }
        )
    return {
        "schema_version": 1,
        "jobs": 1,
        "classes": {
            profile: {
                "samples": len(rows),
                "metrics": {
                    key: float(np.mean([row[key] for row in rows]))
                    for key in rows[0]
                },
            }
            for profile, rows in grouped.items()
            if rows
        },
    }


def merge_learning_profile(existing: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    merged = {"schema_version": 1, "jobs": int(existing.get("jobs", 0)) + 1, "classes": {}}
    names = set(existing.get("classes", {})) | set(update.get("classes", {}))
    for name in names:
        old = existing.get("classes", {}).get(name, {"samples": 0, "metrics": {}})
        new = update.get("classes", {}).get(name, {"samples": 0, "metrics": {}})
        old_count, new_count = int(old["samples"]), int(new["samples"])
        total = old_count + new_count
        keys = set(old["metrics"]) | set(new["metrics"])
        merged["classes"][name] = {
            "samples": total,
            "metrics": {
                key: (
                    float(old["metrics"].get(key, 0.0)) * old_count
                    + float(new["metrics"].get(key, 0.0)) * new_count
                )
                / max(total, 1)
                for key in keys
            },
        }
    return merged


def save_learning_profile(profile: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profile, indent=2), encoding="utf-8")


def load_learning_profile(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
