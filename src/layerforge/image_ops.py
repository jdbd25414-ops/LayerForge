from __future__ import annotations

import colorsys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .models import BBox, PartSpec, PointPrompt


def read_rgba(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGBA"), dtype=np.uint8, copy=True)


def read_mask(path: Path, size: tuple[int, int] | None = None) -> np.ndarray:
    return read_mask_channel(path, size) >= 128


def read_mask_channel(path: Path, size: tuple[int, int] | None = None) -> np.ndarray:
    image = Image.open(path).convert("L")
    if size and image.size != size:
        image = image.resize(size, Image.Resampling.BILINEAR)
    return np.array(image, dtype=np.uint8, copy=True)


def save_mask(mask: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((mask.astype(np.uint8) * 255), mode="L").save(path)


def save_mask_channel(mask: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(mask, 0, 255).astype(np.uint8), mode="L").save(path)


def micro_hole_threshold(width: int, height: int) -> int:
    scaled = round(32 * (width * height) / (1024 * 1536))
    return max(16, min(128, scaled))


def bbox_from_mask(
    mask: np.ndarray,
    part: PartSpec,
    *,
    canvas_height: int | None = None,
    extra_scale: float = 1.0,
) -> BBox:
    """Return a class-aware tight box that still contains prompts and the pivot."""
    height, width = mask.shape
    ys, xs = np.where(mask)
    if not len(xs):
        return part.prompt_box
    base_padding = {
        "anatomy": 4,
        "rigid_prop": 4,
        "hair": 8,
        "clothing": 8,
        "thin_prop": 12,
    }[part.quality_profile]
    scale = (canvas_height or height) / 1536
    padding = max(2, round(base_padding * scale * extra_scale))
    include_x = [int(xs.min()), int(xs.max()) + 1, round(part.pivot[0])]
    include_y = [int(ys.min()), int(ys.max()) + 1, round(part.pivot[1])]
    include_x.extend(round(point.x) for point in part.positive_points)
    include_y.extend(round(point.y) for point in part.positive_points)
    joint_padding = max(padding, round(part.extension_px * 0.35))
    return (
        max(0, min(include_x) - padding),
        max(0, min(include_y) - padding),
        min(width, max(include_x) + 1 + max(padding, joint_padding)),
        min(height, max(include_y) + 1 + max(padding, joint_padding)),
    )


def save_rgba(rgba: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba.astype(np.uint8), mode="RGBA").save(path)


def estimate_subject_bbox(rgba: np.ndarray) -> BBox:
    height, width = rgba.shape[:2]
    alpha = rgba[..., 3]
    if alpha.min() < 250 and np.count_nonzero(alpha > 16) < width * height * 0.98:
        ys, xs = np.where(alpha > 16)
        if len(xs):
            return _padded_bbox(xs, ys, width, height, 0.02)

    rgb = rgba[..., :3].astype(np.float32)
    border = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]), axis=0)
    background = np.median(border, axis=0)
    distance = np.linalg.norm(rgb - background, axis=2)
    gray = cv2.cvtColor(rgba[..., :3], cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 35, 110)
    edge_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    edges = cv2.dilate(edges, edge_kernel)
    threshold = max(18.0, float(np.percentile(np.linalg.norm(border - background, axis=1), 95)) + 8)
    salient = ((distance > threshold) | (edges > 0)).astype(np.uint8) * 255
    salient = cv2.morphologyEx(salient, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(salient, 8)
    candidates: list[tuple[int, int, int, int, int]] = []
    for idx in range(1, count):
        x, y, w, h, area = stats[idx]
        cx, cy = x + w / 2, y + h / 2
        if (
            area > width * height * 0.001
            and 0.1 * width < cx < 0.9 * width
            and 0.02 * height < cy < 0.98 * height
        ):
            candidates.append((x, y, x + w, y + h, area))
    if candidates:
        candidates.sort(key=lambda item: item[4], reverse=True)
        selected = candidates[: min(8, len(candidates))]
        x0 = min(item[0] for item in selected)
        y0 = min(item[1] for item in selected)
        x1 = max(item[2] for item in selected)
        y1 = max(item[3] for item in selected)
        if (x1 - x0) * (y1 - y0) > width * height * 0.06:
            pad_x, pad_y = int(width * 0.025), int(height * 0.015)
            return (
                max(0, x0 - pad_x),
                max(0, y0 - pad_y),
                min(width, x1 + pad_x),
                min(height, y1 + pad_y),
            )
    return int(width * 0.2), int(height * 0.02), int(width * 0.8), int(height * 0.95)


def _padded_bbox(xs: np.ndarray, ys: np.ndarray, width: int, height: int, pad: float) -> BBox:
    px, py = round(width * pad), round(height * pad)
    return (
        max(0, int(xs.min()) - px),
        max(0, int(ys.min()) - py),
        min(width, int(xs.max()) + 1 + px),
        min(height, int(ys.max()) + 1 + py),
    )


def clean_mask(mask: np.ndarray, min_area: int = 48) -> np.ndarray:
    """Remove detached specks without eroding thin line-art features."""
    binary = mask.astype(np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    cleaned = np.zeros_like(binary)
    for idx in range(1, count):
        if stats[idx, cv2.CC_STAT_AREA] >= min_area:
            cleaned[labels == idx] = 1
    return cleaned > 0


def source_edge_support(source: np.ndarray) -> np.ndarray:
    """Return a compact band covering ink, antialiasing, and strong source edges."""
    rgb = source[..., :3].astype(np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    local_mean = cv2.GaussianBlur(gray, (0, 0), sigmaX=2.0, sigmaY=2.0)
    dark_ink = gray <= local_mean - 9.0
    gx = cv2.Sobel(gray.astype(np.uint8), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray.astype(np.uint8), cv2.CV_32F, 0, 1, ksize=3)
    strong = cv2.magnitude(gx, gy) >= 52.0
    return dark_ink | (strong & (gray <= local_mean + 4.0))


def mask_topology(mask: np.ndarray) -> dict[str, int | float]:
    binary = mask.astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    areas = sorted((int(area) for area in stats[1:, cv2.CC_STAT_AREA]), reverse=True)
    total = max(int(np.count_nonzero(mask)), 1)
    inverse = (~mask).astype(np.uint8)
    hole_count, _, hole_stats, _ = cv2.connectedComponentsWithStats(inverse, 8)
    holes: list[int] = []
    height, width = mask.shape
    for index in range(1, hole_count):
        x, y, w, h, area = map(int, hole_stats[index])
        if x > 0 and y > 0 and x + w < width and y + h < height:
            holes.append(area)
    ys, xs = np.where(mask)
    return {
        "components": len(areas),
        "largest_component_ratio": (areas[0] / total) if areas else 0.0,
        "small_components": sum(area < 32 for area in areas),
        "holes": len(holes),
        "hole_pixels": sum(holes),
        "bbox_width": int(xs.max() - xs.min() + 1) if xs.size else 0,
        "bbox_height": int(ys.max() - ys.min() + 1) if ys.size else 0,
    }


def _point_hits(mask: np.ndarray, point: PointPrompt) -> bool:
    x = min(mask.shape[1] - 1, max(0, round(point.x)))
    y = min(mask.shape[0] - 1, max(0, round(point.y)))
    return bool(mask[y, x])


def filter_mask_components(
    mask: np.ndarray,
    part: PartSpec,
    min_area: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep prompt-anchored components and remove detached segmentation debris."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if count <= 1:
        return mask.copy(), np.zeros_like(mask, dtype=bool)
    areas = {index: int(stats[index, cv2.CC_STAT_AREA]) for index in range(1, count)}
    anchored: set[int] = set()
    for point in part.positive_points:
        x = min(mask.shape[1] - 1, max(0, round(point.x)))
        y = min(mask.shape[0] - 1, max(0, round(point.y)))
        label = int(labels[y, x])
        if label:
            anchored.add(label)
    ranked = sorted(areas, key=areas.get, reverse=True)
    target_count = part.expected_components if part.allow_disconnected else 1
    keep = set(sorted(anchored, key=areas.get, reverse=True)[:target_count])
    for label in ranked:
        if areas[label] < min_area and label not in anchored:
            continue
        if len(keep) >= target_count:
            break
        keep.add(label)
    if not keep and ranked:
        keep.add(ranked[0])
    cleaned = np.isin(labels, list(keep))
    removed = mask & ~cleaned
    return cleaned, removed


def fill_small_mask_holes(
    mask: np.ndarray,
    protected_edges: np.ndarray,
    max_area: int,
) -> tuple[np.ndarray, np.ndarray]:
    inverse = (~mask).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(inverse, 8)
    filled = mask.copy()
    changed = np.zeros_like(mask, dtype=bool)
    height, width = mask.shape
    for index in range(1, count):
        x, y, w, h, area = map(int, stats[index])
        if x == 0 or y == 0 or x + w == width or y + h == height or area > max_area:
            continue
        region = labels == index
        if np.any(region & protected_edges):
            continue
        filled[region] = True
        changed[region] = True
    return filled, changed


def smooth_mask_preserving_edges(
    mask: np.ndarray,
    protected_edges: np.ndarray,
    sigma: float = 0.8,
) -> np.ndarray:
    if not np.any(mask):
        return mask.copy()
    inside = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    outside = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3)
    signed = inside - outside
    smoothed = cv2.GaussianBlur(signed, (0, 0), sigmaX=sigma, sigmaY=sigma) >= 0
    locked = cv2.dilate(protected_edges.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    smoothed[locked] = mask[locked]
    return smoothed


def refine_mask_with_grabcut(
    source: np.ndarray,
    mask: np.ndarray,
    bbox: BBox,
    *,
    radius: int = 3,
) -> np.ndarray:
    """Refine only a narrow contour band while keeping the trusted interior fixed."""
    if not np.any(mask):
        return mask.copy()
    x0, y0, x1, y1 = bbox
    roi_mask = mask[y0:y1, x0:x1]
    if roi_mask.size == 0 or np.all(roi_mask) or not np.any(roi_mask):
        return mask.copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
    definite_fg = cv2.erode(roi_mask.astype(np.uint8), kernel) > 0
    possible_fg = cv2.dilate(roi_mask.astype(np.uint8), kernel) > 0
    labels = np.full(roi_mask.shape, cv2.GC_BGD, dtype=np.uint8)
    labels[possible_fg] = cv2.GC_PR_BGD
    labels[roi_mask] = cv2.GC_PR_FGD
    labels[definite_fg] = cv2.GC_FGD
    try:
        cv2.grabCut(
            source[y0:y1, x0:x1, :3],
            labels,
            None,
            np.zeros((1, 65), np.float64),
            np.zeros((1, 65), np.float64),
            2,
            cv2.GC_INIT_WITH_MASK,
        )
    except cv2.error:
        return mask.copy()
    refined = mask.copy()
    refined[y0:y1, x0:x1] = (labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)
    return refined


def make_soft_review_mask(
    source: np.ndarray,
    core: np.ndarray,
    *,
    logits: np.ndarray | None = None,
    allowed_mask: np.ndarray | None = None,
    radius: int = 3,
) -> np.ndarray:
    """Create an 8-bit edge alpha while leaving topology decisions in the binary core."""
    if not np.any(core):
        return np.zeros(core.shape, dtype=np.uint8)
    inside = cv2.distanceTransform(core.astype(np.uint8), cv2.DIST_L2, 5)
    outside = cv2.distanceTransform((~core).astype(np.uint8), cv2.DIST_L2, 5)
    signed = inside - outside
    distance_alpha = 1.0 / (1.0 + np.exp(-np.clip(signed * 1.8, -12, 12)))
    alpha = distance_alpha
    if logits is not None:
        full_logits = cv2.resize(
            logits.astype(np.float32),
            (core.shape[1], core.shape[0]),
            interpolation=cv2.INTER_CUBIC,
        )
        sam_alpha = 1.0 / (1.0 + np.exp(-np.clip(full_logits, -12, 12)))
        alpha = distance_alpha * 0.7 + sam_alpha * 0.3

    band = np.abs(signed) <= radius
    channel = np.where(core, 255.0, 0.0)
    channel[band] = alpha[band] * 255.0
    channel[inside > radius] = 255.0
    channel[outside > radius] = 0.0
    if allowed_mask is not None:
        channel[~allowed_mask] = 0.0

    # A small RGB-guided bilateral pass smooths SAM stair-steps without crossing
    # farther than the explicitly bounded contour band.
    channel_u8 = np.clip(channel, 0, 255).astype(np.uint8)
    filtered = cv2.bilateralFilter(channel_u8, 5, 28, 2.0)
    channel_u8[band] = filtered[band]
    channel_u8[inside > radius] = 255
    channel_u8[outside > radius] = 0
    return channel_u8


def absorb_micro_unassigned(
    subject_mask: np.ndarray,
    masks: dict[str, np.ndarray],
    parts: list[PartSpec],
    *,
    max_area: int,
    logits: dict[str, np.ndarray] | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, int]]:
    """Resolve tiny residue by boundary support and logits; retain only meaningful unknowns."""
    repaired = {part_id: mask.copy() for part_id, mask in masks.items()}
    unassigned = compute_unassigned(subject_mask, repaired.values())
    count, labels, stats, _ = cv2.connectedComponentsWithStats(unassigned.astype(np.uint8), 8)
    absorbed = {part.id: 0 for part in parts}
    kernel = np.ones((3, 3), np.uint8)
    z_order = {part.id: part.z_index for part in parts}
    full_logits: dict[str, np.ndarray] = {}
    if logits:
        for part_id, lowres in logits.items():
            full_logits[part_id] = cv2.resize(
                lowres.astype(np.float32),
                (subject_mask.shape[1], subject_mask.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
    for index in range(1, count):
        area = int(stats[index, cv2.CC_STAT_AREA])
        if area > max_area:
            continue
        region = labels == index
        ring = (cv2.dilate(region.astype(np.uint8), kernel) > 0) & ~region
        candidates: list[tuple[float, int, str]] = []
        for part_id, mask in repaired.items():
            shared = int(np.count_nonzero(ring & mask))
            if shared == 0:
                continue
            logit_score = (
                float(np.mean(full_logits[part_id][region]))
                if part_id in full_logits
                else 0.0
            )
            candidates.append((shared * 1000.0 + logit_score, z_order.get(part_id, 0), part_id))
        if not candidates:
            # Nearest assignment is intentionally allowed only for micro residue.
            # Larger ambiguous regions remain QA material.
            for part_id, mask in repaired.items():
                if not np.any(mask):
                    continue
                distance = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3)
                proximity = -float(np.mean(distance[region]))
                candidates.append((proximity, z_order.get(part_id, 0), part_id))
        if not candidates:
            continue
        selected = max(candidates)[2]
        repaired[selected][region] = True
        absorbed[selected] += area
    return repaired, compute_unassigned(subject_mask, repaired.values()), absorbed


def resolve_confident_unassigned_regions(
    subject_mask: np.ndarray,
    masks: dict[str, np.ndarray],
    parts: list[PartSpec],
    logits: dict[str, np.ndarray],
    *,
    boundary_dominance: float = 0.72,
    logit_margin: float = 1.0,
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, int]]:
    """Assign non-micro gaps only when boundary or mean-logit evidence is decisive."""
    repaired = {part_id: mask.copy() for part_id, mask in masks.items()}
    unassigned = compute_unassigned(subject_mask, repaired.values())
    count, labels, _, _ = cv2.connectedComponentsWithStats(unassigned.astype(np.uint8), 8)
    resolved = {part.id: 0 for part in parts}
    full_logits = {
        part_id: cv2.resize(
            lowres.astype(np.float32),
            (subject_mask.shape[1], subject_mask.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )
        for part_id, lowres in logits.items()
    }
    z_order = {part.id: part.z_index for part in parts}
    for index in range(1, count):
        region = labels == index
        ring = (cv2.dilate(region.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~region
        evidence: list[tuple[str, int, float]] = []
        for part_id, mask in repaired.items():
            shared = int(np.count_nonzero(ring & mask))
            if shared == 0:
                continue
            mean_logit = (
                float(np.mean(full_logits[part_id][region]))
                if part_id in full_logits
                else -np.inf
            )
            evidence.append((part_id, shared, mean_logit))
        if not evidence:
            continue
        evidence.sort(key=lambda item: (item[1], item[2], z_order.get(item[0], 0)), reverse=True)
        shared_total = sum(item[1] for item in evidence)
        boundary_clear = evidence[0][1] / max(shared_total, 1) >= boundary_dominance
        by_logit = sorted(evidence, key=lambda item: item[2], reverse=True)
        logits_clear = len(by_logit) == 1 or by_logit[0][2] - by_logit[1][2] >= logit_margin
        selected = evidence[0][0] if boundary_clear else by_logit[0][0] if logits_clear else None
        if selected is None:
            continue
        repaired[selected][region] = True
        resolved[selected] += int(np.count_nonzero(region))
    return repaired, compute_unassigned(subject_mask, repaired.values()), resolved


def evaluate_mask_candidate(
    source: np.ndarray,
    mask: np.ndarray,
    sam_score: float,
    part: PartSpec,
) -> dict[str, int | float | bool | list[str]]:
    area = max(int(np.count_nonzero(mask)), 1)
    topology = mask_topology(mask)
    x0, y0, x1, y1 = part.prompt_box
    prompt_area = max((x1 - x0) * (y1 - y0), 1)
    box_fill_ratio = area / prompt_area
    outside = mask.copy()
    outside[max(0, y0) : min(mask.shape[0], y1), max(0, x0) : min(mask.shape[1], x1)] = False
    outside_ratio = float(np.count_nonzero(outside) / area)
    boundary = mask & ~(cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    edge_band = cv2.dilate(source_edge_support(source).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    edge_alignment = float(np.count_nonzero(boundary & edge_band) / max(np.count_nonzero(boundary), 1))
    positive_ok = all(_point_hits(mask, point) for point in part.positive_points)
    negative_ok = all(not _point_hits(mask, point) for point in part.negative_points)
    largest_ratio = float(topology["largest_component_ratio"])
    if part.allow_disconnected:
        component_score = min(1.0, part.expected_components / max(int(topology["components"]), 1))
        component_ok = int(topology["components"]) <= part.expected_components
    else:
        component_score = min(1.0, largest_ratio / 0.85)
        component_ok = largest_ratio >= 0.85
    hole_ratio = float(topology["hole_pixels"]) / area
    hole_score = 1.0 - min(1.0, hole_ratio / 0.005)
    containment = 1.0 - min(1.0, outside_ratio / 0.10)
    rectangularity = area / max(
        int(topology["bbox_width"]) * int(topology["bbox_height"]), 1
    )
    profile_score = 1.0
    if part.quality_profile in {"anatomy", "clothing", "rigid_prop"}:
        profile_score = 0.6 * component_score + 0.4 * hole_score
    elif part.quality_profile == "hair":
        profile_score = 0.7 * component_score + 0.3 * hole_score
    elif part.quality_profile == "thin_prop":
        profile_score = min(1.0, largest_ratio / 0.70)
    if part.quality_profile == "rigid_prop":
        profile_score = 0.6 * profile_score + 0.4 * min(1.0, rectangularity / 0.35)
    score = (
        0.30 * float(sam_score)
        + 0.23 * edge_alignment
        + 0.14 * containment
        + 0.13 * component_score
        + 0.08 * hole_score
        + 0.12 * profile_score
    )
    failures: list[str] = []
    if not positive_ok:
        failures.append("positive_point_missed")
    if not negative_ok:
        failures.append("negative_point_included")
    if outside_ratio > 0.10:
        failures.append("outside_prompt_box")
    if not component_ok:
        failures.append("fragmented")
    if part.hole_policy == "fill_micro" and int(topology["hole_pixels"]) > max(32, area // 500):
        failures.append("unexpected_holes")
    minimum_fill = {
        "anatomy": 0.12,
        "hair": 0.08,
        "clothing": 0.08,
        "rigid_prop": 0.05,
        "thin_prop": 0.005,
    }[part.quality_profile]
    if box_fill_ratio < minimum_fill:
        failures.append("implausibly_small")
    return {
        "sam_score": float(sam_score),
        "edge_alignment": edge_alignment,
        "box_containment": containment,
        "component_score": component_score,
        "hole_score": hole_score,
        "profile_score": profile_score,
        "rectangularity": rectangularity,
        "composite_score": score,
        "outside_box_ratio": outside_ratio,
        "box_fill_ratio": box_fill_ratio,
        **topology,
        "valid": not failures,
        "failure_reasons": failures,
    }


def automatic_refinement_points(
    mask: np.ndarray,
    part: PartSpec,
    min_area: int,
) -> tuple[list[PointPrompt], list[PointPrompt]]:
    """Sample one strong interior positive and centroids of detached islands as negatives."""
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    anchored: set[int] = set()
    for point in part.positive_points:
        x = min(mask.shape[1] - 1, max(0, round(point.x)))
        y = min(mask.shape[0] - 1, max(0, round(point.y)))
        if labels[y, x]:
            anchored.add(int(labels[y, x]))
    if not anchored and count > 1:
        anchored.add(1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))
    positives: list[PointPrompt] = []
    if anchored:
        core = np.isin(labels, list(anchored))
        distance = cv2.distanceTransform(core.astype(np.uint8), cv2.DIST_L2, 3)
        y, x = np.unravel_index(int(np.argmax(distance)), distance.shape)
        if distance[y, x] >= 2:
            positives.append(PointPrompt(x=float(x), y=float(y), label=1))
    negatives: list[PointPrompt] = []
    for index in range(1, count):
        if index in anchored or int(stats[index, cv2.CC_STAT_AREA]) < min_area:
            continue
        cx, cy = centroids[index]
        negatives.append(PointPrompt(x=float(cx), y=float(cy), label=0))
        if len(negatives) == 4:
            break
    return positives, negatives


def assign_confident_ownership(
    subject_mask: np.ndarray,
    masks: dict[str, np.ndarray],
    logits: dict[str, np.ndarray],
    parts: list[PartSpec],
    source_edges: np.ndarray,
    margin: float = 1.0,
    source_rgb: np.ndarray | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Create clean source-pixel ownership and leave low-confidence pixels unassigned."""
    height, width = subject_mask.shape
    scores: list[np.ndarray] = []
    eligible: list[np.ndarray] = []
    valid_parts: list[PartSpec] = []
    lab = (
        cv2.cvtColor(source_rgb[..., :3].astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        if source_rgb is not None
        else None
    )
    for part in parts:
        mask = masks.get(part.id)
        lowres = logits.get(part.id)
        quality = part.segmentation_quality or {}
        if mask is None or lowres is None or not np.any(mask):
            continue
        full = cv2.resize(lowres.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)
        adjusted = full + (float(quality.get("composite_score", 0.5)) - 0.5) * 2.0
        if part.segmentation_failure:
            adjusted -= 0.75
        if lab is not None:
            core = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            samples = lab[core if np.any(core) else mask]
            if samples.size:
                mean = np.median(samples, axis=0)
                distance = np.linalg.norm(lab - mean, axis=2)
                adjusted += np.clip(1.0 - distance / 35.0, -1.0, 1.0) * 0.35
        adjusted[~mask] = -np.inf
        scores.append(adjusted)
        eligible.append(mask)
        valid_parts.append(part)
    owned = {part.id: np.zeros_like(subject_mask, dtype=bool) for part in parts}
    owner_map = np.full((height, width), -1, dtype=np.int16)
    if not scores:
        return owned, subject_mask.copy(), owner_map

    stack = np.stack(scores)
    eligible_stack = np.stack(eligible)
    # Declared front layers get a decisive bonus only where they overlap their occluded back layer.
    index_by_id = {part.id: index for index, part in enumerate(valid_parts)}
    for back_index, back in enumerate(valid_parts):
        for front_id in back.occluded_by:
            front_index = index_by_id.get(front_id)
            if front_index is None:
                continue
            overlap = eligible_stack[back_index] & eligible_stack[front_index]
            stack[front_index, overlap] += 100.0

    finite = np.isfinite(stack)
    contenders = finite.sum(axis=0)
    best_index = np.argmax(stack, axis=0)
    best_score = np.take_along_axis(stack, best_index[None, ...], axis=0)[0]
    second_stack = stack.copy()
    np.put_along_axis(second_stack, best_index[None, ...], -np.inf, axis=0)
    second_score = np.max(second_stack, axis=0)
    score_margin = np.full((height, width), -np.inf, dtype=np.float32)
    multi = contenders > 1
    score_margin[multi] = best_score[multi] - second_score[multi]
    confident = subject_mask & (best_score > 0) & (
        (contenders == 1) | (multi & (score_margin >= margin))
    )
    owner_map[confident] = best_index[confident].astype(np.int16)
    for index, part in enumerate(valid_parts):
        owned[part.id] = owner_map == index

    # Share only a one-pixel source-edge shoulder to preserve antialiasing at seams.
    for part in valid_parts:
        base = owned[part.id]
        if not np.any(base):
            continue
        shoulder = cv2.dilate(base.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        owned[part.id] |= shoulder & source_edges & masks[part.id] & subject_mask

    unassigned = compute_unassigned(subject_mask, owned.values())
    return owned, unassigned, owner_map


def compute_unassigned(
    subject_mask: np.ndarray,
    part_masks,
) -> np.ndarray:
    union = np.zeros_like(subject_mask, dtype=bool)
    for mask in part_masks:
        union |= mask
    return subject_mask & ~union


def preserve_line_art_edges(
    source: np.ndarray,
    mask: np.ndarray,
    *,
    radius: int = 3,
    allowed_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Recover source line art clipped just outside a segmentation boundary.

    Recovery is limited to a narrow ring around the current mask. Pixels must
    either be a strong source-image edge or be distinctly darker than their
    local neighborhood. This preserves ink and antialiasing without adding the
    uniform background halo produced by unconditional dilation.
    """
    if radius <= 0 or not np.any(mask):
        empty = np.zeros_like(mask, dtype=bool)
        return mask.copy(), empty

    rgb = source[..., :3].astype(np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    local_mean = cv2.GaussianBlur(gray, (0, 0), sigmaX=2.0, sigmaY=2.0)
    dark_ink = gray <= local_mean - 9.0

    gray_u8 = gray.astype(np.uint8)
    gradient_x = cv2.Sobel(gray_u8, cv2.CV_32F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(gray_u8, cv2.CV_32F, 0, 1, ksize=3)
    strong_edge = cv2.magnitude(gradient_x, gradient_y) >= 52.0

    # Keep the darker side of a strong edge. Accepting both sides would turn
    # this into near-unconditional dilation along the whole silhouette.
    line_support = dark_ink | (strong_edge & (gray <= local_mean + 4.0))

    size = radius * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    ring = (cv2.dilate(mask.astype(np.uint8), kernel) > 0) & ~mask
    recovered = ring & line_support
    if allowed_mask is not None:
        recovered &= allowed_mask

    refined = mask | recovered
    return refined, recovered


def assign_missing_coverage(
    subject_mask: np.ndarray,
    masks: dict[str, np.ndarray],
    parts: list[PartSpec],
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Assign source-visible subject pixels missed by all part masks to nearby anatomy layers."""
    repaired = {part_id: mask.copy() for part_id, mask in masks.items()}
    union = np.zeros_like(subject_mask, dtype=bool)
    for mask in repaired.values():
        union |= mask
    missing = subject_mask & ~union
    if not np.any(missing):
        return repaired, missing, missing.copy()

    height, width = subject_mask.shape
    yy, xx = np.indices((height, width), dtype=np.float32)
    best_cost = np.full((height, width), np.inf, dtype=np.float32)
    best_part = np.full((height, width), -1, dtype=np.int16)
    candidates = [
        part
        for part in parts
        if part.group != "accessories" and np.any(repaired.get(part.id, False))
    ]
    for index, part in enumerate(candidates):
        mask = repaired[part.id]
        distance = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3)
        x0, y0, x1, y1 = part.prompt_box
        dx = np.maximum(np.maximum(x0 - xx, 0), xx - (x1 - 1))
        dy = np.maximum(np.maximum(y0 - yy, 0), yy - (y1 - 1))
        outside_box = np.hypot(dx, dy)
        cost = distance + outside_box * 4.0
        update = missing & (cost < best_cost)
        best_cost[update] = cost[update]
        best_part[update] = index

    for index, part in enumerate(candidates):
        repaired[part.id] |= missing & (best_part == index)
    unassigned = missing & (best_part < 0)
    return repaired, missing, unassigned


def next_revision_path(path: Path) -> Path:
    """Return an unused sibling path without overwriting an open review artifact."""
    if not path.exists():
        return path
    revision = 2
    while True:
        candidate = path.with_name(f"{path.stem}-v{revision}{path.suffix}")
        if not candidate.exists():
            return candidate
        revision += 1


def color_for_index(index: int) -> tuple[int, int, int]:
    r, g, b = colorsys.hsv_to_rgb((index * 0.61803398875) % 1.0, 0.72, 1.0)
    return round(r * 255), round(g * 255), round(b * 255)


def make_contact_sheet(
    source: np.ndarray, entries: list[tuple[str, np.ndarray]], path: Path, columns: int = 4
) -> None:
    thumb_w = 300
    thumb_h = round(thumb_w * source.shape[0] / source.shape[1])
    cell_h = thumb_h + 34
    rows = max(1, (len(entries) + columns - 1) // columns)
    sheet = Image.new("RGB", (columns * thumb_w, rows * cell_h), (32, 32, 32))
    font = ImageFont.load_default()
    for idx, (name, mask) in enumerate(entries):
        preview = source[..., :3].copy()
        risk = name.startswith("[RISK]")
        color = np.array((255, 32, 32) if risk else color_for_index(idx), dtype=np.uint8)
        preview[mask] = (preview[mask].astype(np.float32) * 0.35 + color * 0.65).astype(np.uint8)
        image = Image.fromarray(preview).resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        x, y = (idx % columns) * thumb_w, (idx // columns) * cell_h
        sheet.paste(image, (x, y))
        draw = ImageDraw.Draw(sheet)
        if risk:
            draw.rectangle((x + 1, y + 1, x + thumb_w - 2, y + thumb_h - 2), outline=(255, 32, 32), width=5)
        draw.text(
            (x + 8, y + thumb_h + 8),
            name,
            fill=(255, 80, 80) if risk else (255, 255, 255),
            font=font,
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
