from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Any

import cv2
import numpy as np
from PIL import Image


def _percentile(values: list[float], quantile: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), quantile)) if values else 0.0


def _alpha_metrics(path: Path) -> dict[str, float | int] | None:
    try:
        alpha = np.asarray(Image.open(path).convert("RGBA"), dtype=np.uint8)[..., 3]
    except (OSError, ValueError):
        return None
    mask = alpha >= 16
    if not np.any(mask):
        return None
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    areas = sorted((int(value) for value in stats[1:, cv2.CC_STAT_AREA]), reverse=True)
    significant = sum(area >= max(8, round(np.count_nonzero(mask) * 0.001)) for area in areas)
    inverse = (~mask).astype(np.uint8)
    hole_count, _, hole_stats, _ = cv2.connectedComponentsWithStats(inverse, 8)
    holes: list[int] = []
    height, width = mask.shape
    for index in range(1, hole_count):
        x, y, w, h, area = map(int, hole_stats[index])
        if x > 0 and y > 0 and x + w < width and y + h < height:
            holes.append(area)
    nonzero = max(int(np.count_nonzero(alpha)), 1)
    soft = int(np.count_nonzero((alpha > 0) & (alpha < 255)))
    ys, xs = np.where(mask)
    margins = [int(xs.min()), int(ys.min()), width - int(xs.max()) - 1, height - int(ys.max()) - 1]
    return {
        "significant_components": significant,
        "hole_count": len(holes),
        "small_holes": sum(area <= 32 for area in holes),
        "soft_alpha_ratio": soft / nonzero,
        "unique_alpha_values": int(np.unique(alpha).size),
        "trim_margin": min(margins),
    }


def _attachment_names(root: Path) -> Counter[str]:
    names: Counter[str] = Counter()
    for path in root.rglob("*.atlas"):
        try:
            lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue
        for line in lines:
            stripped = line.strip()
            if (
                stripped
                and not line.startswith((" ", "\t"))
                and ":" not in stripped
                and not stripped.lower().endswith((".png", ".jpg", ".jpeg"))
            ):
                names[stripped.lower()] += 1
    return names


def build_reference_profile(root: Path, name: str, *, max_images: int = 0) -> dict[str, Any]:
    discovered_paths = sorted(root.rglob("*.png"))
    independent_paths = [path for path in discovered_paths if path.parent.name.lower() == "images"]
    image_paths = independent_paths or discovered_paths
    if max_images > 0 and len(image_paths) > max_images:
        indexes = np.linspace(0, len(image_paths) - 1, max_images, dtype=int)
        image_paths = [image_paths[index] for index in indexes]
    metrics = [item for path in image_paths if (item := _alpha_metrics(path)) is not None]
    stem_tokens: Counter[str] = Counter()
    for path in image_paths:
        stem_tokens.update(
            token for token in re.split(r"[^a-zA-Z]+", path.stem.lower()) if len(token) >= 3
        )
    attachments = _attachment_names(root)
    component_values = [int(item["significant_components"]) for item in metrics]
    soft_values = [float(item["soft_alpha_ratio"]) for item in metrics]
    unique_values = [float(item["unique_alpha_values"]) for item in metrics]
    margin_values = [float(item["trim_margin"]) for item in metrics]
    return {
        "schema_version": 1,
        "name": name,
        # Do not persist the source path: profiles may be shared and local paths can reveal
        # usernames, project codenames, or proprietary directory structures.
        "source": "local-directory",
        "source_path_stored": False,
        "source_art_copied": False,
        "counts": {
            "png_discovered": len(discovered_paths),
            "independent_png_discovered": len(independent_paths),
            "png_analyzed": len(metrics),
            "atlas_files": len(list(root.rglob("*.atlas"))),
            "spine_files": len(list(root.rglob("*.spine"))),
        },
        "topology": {
            "single_significant_component_ratio": (
                sum(value == 1 for value in component_values) / len(component_values)
                if component_values
                else 0.0
            ),
            "images_with_small_holes_ratio": (
                sum(int(item["small_holes"]) > 0 for item in metrics) / len(metrics)
                if metrics
                else 0.0
            ),
            "micro_hole_reference_area": 32,
        },
        "edges": {
            "soft_alpha_ratio_median": median(soft_values) if soft_values else 0.0,
            "soft_alpha_ratio_p90": _percentile(soft_values, 90),
            "unique_alpha_values_median": median(unique_values) if unique_values else 0.0,
            "trim_margin_median": median(margin_values) if margin_values else 0.0,
        },
        "taxonomy": {
            "common_filename_tokens": stem_tokens.most_common(80),
            "common_attachments": attachments.most_common(120),
            "target_layer_count": [20, 35],
            "preferred_parts": [
                "head",
                "body",
                "uparm",
                "downarm",
                "hand",
                "upleg",
                "downleg",
                "foot",
                "hair",
                "coat",
                "weapon",
            ],
        },
        "class_padding_at_1536": {
            "anatomy": 4,
            "rigid_prop": 4,
            "hair": 8,
            "clothing": 8,
            "thin_prop": 12,
        },
    }


def save_reference_profile(profile: dict[str, Any], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")


def resolve_reference_profile(project_root: Path, value: str | None) -> Path | None:
    if not value:
        return None
    candidate = Path(value)
    if candidate.exists():
        return candidate.resolve()
    named = project_root / "profiles" / f"{value}.json"
    if not named.exists():
        raise FileNotFoundError(f"reference profile not found: {value}")
    return named.resolve()
