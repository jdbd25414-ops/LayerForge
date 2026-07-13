from __future__ import annotations

from collections import defaultdict
from typing import Literal

import cv2
import numpy as np

from .models import PartSpec

QualityPreset = Literal["fast", "balanced", "quality"]

QUALITY_PRESETS: dict[QualityPreset, dict[str, float | int]] = {
    "fast": {"refinement_rounds": 1, "detailer_edge_threshold": 0.82},
    "balanced": {"refinement_rounds": 2, "detailer_edge_threshold": 0.90},
    "quality": {"refinement_rounds": 2, "detailer_edge_threshold": 0.94},
}


def validate_part_graph(parts: list[PartSpec]) -> list[str]:
    """Return decision-ready validation errors for a semantic part plan."""
    errors: list[str] = []
    by_id = {part.id: part for part in parts}
    if len(by_id) != len(parts):
        errors.append("part ids must be unique")
        return errors
    for part in parts:
        if part.parent and part.parent not in by_id:
            errors.append(f"{part.id}: unknown parent {part.parent}")
        for occluder in part.occluded_by:
            if occluder not in by_id:
                errors.append(f"{part.id}: unknown occluder {occluder}")
            elif occluder == part.id:
                errors.append(f"{part.id}: cannot occlude itself")
        if part.visibility == "visible" and not part.positive_points:
            errors.append(f"{part.id}: visible parts require at least one positive point")

    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(part_id: str) -> None:
        if part_id in visiting:
            errors.append(f"parent cycle includes {part_id}")
            return
        if part_id in visited:
            return
        visiting.add(part_id)
        parent = by_id[part_id].parent
        if parent in by_id:
            visit(parent)
        visiting.remove(part_id)
        visited.add(part_id)

    for part_id in by_id:
        visit(part_id)
    return sorted(set(errors))


def segmentation_order(parts: list[PartSpec]) -> list[PartSpec]:
    """Prefer stable, visible roots before children and thin/ambiguous parts."""
    children: dict[str | None, list[PartSpec]] = defaultdict(list)
    for part in parts:
        children[part.parent].append(part)
    profile_rank = {
        "rigid_prop": 0,
        "anatomy": 1,
        "clothing": 2,
        "hair": 3,
        "thin_prop": 4,
    }
    ordered: list[PartSpec] = []
    seen: set[str] = set()

    def emit(part: PartSpec) -> None:
        if part.id in seen:
            return
        seen.add(part.id)
        ordered.append(part)
        for child in sorted(
            children.get(part.id, []),
            key=lambda item: (profile_rank[item.quality_profile], item.z_index),
        ):
            emit(child)

    roots = [part for part in parts if not part.parent or part.parent not in {p.id for p in parts}]
    for part in sorted(roots, key=lambda item: (profile_rank[item.quality_profile], item.z_index)):
        emit(part)
    for part in parts:
        emit(part)
    return ordered


def part_allowed_region(
    part: PartSpec, parts: list[PartSpec], shape: tuple[int, int]
) -> np.ndarray:
    """Build a conservative semantic region from the part and its declared group."""
    height, width = shape
    group_parts = [item for item in parts if item.group == part.group and item.visibility == "visible"]
    gx0 = min((item.prompt_box[0] for item in group_parts), default=part.prompt_box[0])
    gy0 = min((item.prompt_box[1] for item in group_parts), default=part.prompt_box[1])
    gx1 = max((item.prompt_box[2] for item in group_parts), default=part.prompt_box[2])
    gy1 = max((item.prompt_box[3] for item in group_parts), default=part.prompt_box[3])
    px0, py0, px1, py1 = part.prompt_box
    pad = max(4, part.extension_px)
    px0, py0, px1, py1 = px0 - pad, py0 - pad, px1 + pad, py1 + pad
    x0, y0 = max(0, max(px0, gx0 - pad)), max(0, max(py0, gy0 - pad))
    x1, y1 = min(width, min(px1, gx1 + pad)), min(height, min(py1, gy1 + pad))
    allowed = np.zeros(shape, dtype=bool)
    if x1 > x0 and y1 > y0:
        allowed[y0:y1, x0:x1] = True
    return allowed


def boundary_metrics(predicted: np.ndarray, corrected: np.ndarray) -> dict[str, float]:
    predicted = predicted.astype(bool)
    corrected = corrected.astype(bool)
    intersection = int(np.count_nonzero(predicted & corrected))
    union = int(np.count_nonzero(predicted | corrected))
    iou = intersection / max(union, 1)
    kernel = np.ones((3, 3), np.uint8)
    pred_edge = predicted & ~(cv2.erode(predicted.astype(np.uint8), kernel) > 0)
    true_edge = corrected & ~(cv2.erode(corrected.astype(np.uint8), kernel) > 0)
    tolerance = cv2.dilate(true_edge.astype(np.uint8), kernel) > 0
    pred_tolerance = cv2.dilate(pred_edge.astype(np.uint8), kernel) > 0
    precision = np.count_nonzero(pred_edge & tolerance) / max(np.count_nonzero(pred_edge), 1)
    recall = np.count_nonzero(true_edge & pred_tolerance) / max(np.count_nonzero(true_edge), 1)
    boundary_f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    distance = cv2.distanceTransform((~true_edge).astype(np.uint8), cv2.DIST_L2, 3)
    distances = distance[pred_edge]
    edge_p95 = float(np.percentile(distances, 95)) if distances.size else 0.0
    return {"iou": float(iou), "boundary_f1": float(boundary_f1), "edge_p95": edge_p95}


def risk_priority(part: PartSpec) -> tuple[int, float]:
    quality = part.segmentation_quality or {}
    reasons = set(str(item) for item in quality.get("failure_reasons", []))
    severity = 0
    if part.segmentation_failure:
        severity += 100
    severity += 40 * bool({"outside_prompt_box", "negative_point_included"} & reasons)
    severity += 30 * bool({"fragmented", "unexpected_holes"} & reasons)
    severity += 20 * bool({"positive_point_missed", "implausibly_small"} & reasons)
    severity += round((1.0 - float(quality.get("edge_alignment", 1.0))) * 20)
    return severity, 1.0 - float(quality.get("composite_score", 0.0))
