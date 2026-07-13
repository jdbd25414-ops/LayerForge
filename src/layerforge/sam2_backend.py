from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from .image_ops import (
    automatic_refinement_points,
    bbox_from_mask,
    clean_mask,
    evaluate_mask_candidate,
    fill_small_mask_holes,
    filter_mask_components,
    smooth_mask_preserving_edges,
    source_edge_support,
)
from .models import PartSpec, PointPrompt
from .quality import QUALITY_PRESETS, QualityPreset, segmentation_order


@dataclass
class SegmentationResult:
    masks: dict[str, np.ndarray]
    scores: dict[str, float]
    logits: dict[str, np.ndarray]
    candidates: dict[str, list[np.ndarray]]
    candidate_logits: dict[str, np.ndarray]
    selected_candidates: dict[str, int]
    qualities: dict[str, dict[str, object]]
    failures: dict[str, str | None]
    subject_mask: np.ndarray
    device: str
    elapsed_seconds: float


def choose_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def model_paths(project_root: Path) -> tuple[str, Path]:
    config = "configs/sam2.1/sam2.1_hiera_b+.yaml"
    checkpoint = project_root / "models" / "sam2" / "sam2.1_hiera_base_plus.pt"
    return config, checkpoint


def verify_install(project_root: Path) -> dict[str, object]:
    config, checkpoint = model_paths(project_root)
    vendor = project_root / "vendor" / "sam2"
    return {
        "torch_version": torch.__version__,
        "mps_available": torch.backends.mps.is_available(),
        "preferred_device": choose_device(),
        "sam2_vendor": vendor.exists(),
        "sam2_checkpoint": checkpoint.exists(),
        "sam2_checkpoint_bytes": checkpoint.stat().st_size if checkpoint.exists() else 0,
        "sam2_config": config,
    }


def _load_predictor(project_root: Path, device: str):
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    config, checkpoint = model_paths(project_root)
    if not checkpoint.exists():
        raise FileNotFoundError(f"SAM2 checkpoint missing: {checkpoint}")
    model = build_sam2(config, str(checkpoint), device=device)
    return SAM2ImagePredictor(model)


def _predict_candidates(
    predictor,
    part: PartSpec,
    *,
    mask_input: np.ndarray | None = None,
    multimask_output: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    points = part.positive_points + part.negative_points
    coords = (
        np.array([[point.x, point.y] for point in points], dtype=np.float32) if points else None
    )
    labels = np.array([point.label for point in points], dtype=np.int32) if points else None
    masks, scores, logits = predictor.predict(
        point_coords=coords,
        point_labels=labels,
        box=np.array(part.prompt_box, dtype=np.float32),
        mask_input=mask_input,
        multimask_output=multimask_output,
    )
    return masks, scores, logits


def _prepare_candidate(
    source_rgb: np.ndarray,
    raw_mask: np.ndarray,
    score: float,
    part: PartSpec,
) -> tuple[np.ndarray, dict[str, object]]:
    canvas_area = raw_mask.shape[0] * raw_mask.shape[1]
    min_area = max(24, round(canvas_area * 0.00002))
    max_hole = max(16, min(128, round(32 * canvas_area / (1024 * 1536))))
    edge_support = source_edge_support(source_rgb)
    filtered, removed = filter_mask_components(raw_mask > 0, part, min_area)
    smoothed = smooth_mask_preserving_edges(filtered, edge_support, sigma=0.8)
    if part.hole_policy == "fill_micro":
        prepared, filled_pixels = fill_small_mask_holes(
            smoothed, np.zeros_like(smoothed), max_hole
        )
    else:
        prepared = smoothed
        filled_pixels = np.zeros_like(smoothed)
    quality = evaluate_mask_candidate(source_rgb, prepared, score, part)
    quality["removed_island_pixels"] = int(np.count_nonzero(removed))
    quality["filled_hole_pixels"] = int(np.count_nonzero(filled_pixels))
    return prepared, quality


def _sibling_negative_points(
    part: PartSpec,
    accepted: dict[str, np.ndarray],
    by_id: dict[str, PartSpec],
) -> list[PointPrompt]:
    x0, y0, x1, y1 = part.prompt_box
    points: list[PointPrompt] = []
    for other_id, mask in accepted.items():
        other = by_id[other_id]
        if other.group != part.group and other_id not in part.occluded_by:
            continue
        if part.parent == other_id or other.parent == part.id:
            continue
        overlap = np.zeros_like(mask)
        overlap[y0:y1, x0:x1] = mask[y0:y1, x0:x1]
        if not np.any(overlap):
            continue
        distance = cv2.distanceTransform(overlap.astype(np.uint8), cv2.DIST_L2, 3)
        y, x = np.unravel_index(int(np.argmax(distance)), distance.shape)
        if distance[y, x] >= 2:
            points.append(PointPrompt(x=float(x), y=float(y), label=0))
        if len(points) >= 3:
            break
    return points


def _mask_touches_bbox(mask: np.ndarray, bbox: tuple[int, int, int, int]) -> bool:
    x0, y0, x1, y1 = bbox
    if x1 <= x0 or y1 <= y0:
        return False
    roi = mask[y0:y1, x0:x1]
    return bool(
        np.any(roi[0]) or np.any(roi[-1]) or np.any(roi[:, 0]) or np.any(roi[:, -1])
    )


def _local_detailer(
    predictor,
    source_rgb: np.ndarray,
    part: PartSpec,
    bbox: tuple[int, int, int, int],
    logit_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, float, dict[str, object], tuple[int, int, int, int]]:
    """Run SAM2 on a crop to increase the effective resolution of a difficult contour."""
    active_bbox = bbox
    best: tuple[np.ndarray, np.ndarray, float, dict[str, object]] | None = None
    for _attempt in range(2):
        x0, y0, x1, y1 = active_bbox
        crop = source_rgb[y0:y1, x0:x1]
        predictor.set_image(crop)
        positives = [
            point.model_copy(update={"x": point.x - x0, "y": point.y - y0})
            for point in part.positive_points
            if x0 <= point.x < x1 and y0 <= point.y < y1
        ]
        negatives = [
            point.model_copy(update={"x": point.x - x0, "y": point.y - y0})
            for point in part.negative_points
            if x0 <= point.x < x1 and y0 <= point.y < y1
        ]
        local = part.model_copy(
            update={
                "bbox": (0, 0, x1 - x0, y1 - y0),
                "prompt_box": (0, 0, x1 - x0, y1 - y0),
                "pivot": (part.pivot[0] - x0, part.pivot[1] - y0),
                "positive_points": positives,
                "negative_points": negatives,
            }
        )
        raw_masks, scores, local_logits = _predict_candidates(predictor, local)
        for raw, score, _local_logit in zip(raw_masks, scores, local_logits, strict=True):
            full = np.zeros(source_rgb.shape[:2], dtype=bool)
            full[y0:y1, x0:x1] = raw > 0
            prepared, quality = _prepare_candidate(source_rgb, full, float(score), part)
            proxy = cv2.resize(
                np.where(prepared, 6.0, -6.0).astype(np.float32),
                (logit_shape[1], logit_shape[0]),
                interpolation=cv2.INTER_AREA,
            )
            candidate = (prepared, proxy, float(score), quality)
            if best is None or float(quality["composite_score"]) > float(
                best[3]["composite_score"]
            ):
                best = candidate
        if best is not None and not _mask_touches_bbox(best[0], active_bbox):
            break
        active_bbox = bbox_from_mask(
            best[0] if best is not None else np.zeros(source_rgb.shape[:2], dtype=bool),
            part,
            canvas_height=source_rgb.shape[0],
            extra_scale=2.0,
        )
    predictor.set_image(source_rgb)
    if best is None:
        raise RuntimeError(f"detailer produced no candidate for {part.id}")
    return *best, active_bbox


def _predict_part(
    predictor,
    source_rgb: np.ndarray,
    part: PartSpec,
    quality_preset: QualityPreset = "balanced",
    learned_class: dict[str, object] | None = None,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, float, int, dict[str, object], str | None]:
    settings = QUALITY_PRESETS[quality_preset]
    learned_metrics = (learned_class or {}).get("metrics", {})
    learned_samples = int((learned_class or {}).get("samples", 0))
    learned_edit_ratio = float(learned_metrics.get("edit_ratio", 0.0))
    raw_masks, scores, lowres = _predict_candidates(predictor, part)
    candidates: list[np.ndarray] = []
    qualities: list[dict[str, object]] = []
    for raw, score in zip(raw_masks, scores, strict=True):
        prepared, quality = _prepare_candidate(source_rgb, raw, float(score), part)
        candidates.append(prepared)
        qualities.append(quality)
    valid_indices = [index for index, item in enumerate(qualities) if item["valid"]]
    pool = valid_indices or list(range(len(qualities)))
    selected = max(pool, key=lambda index: float(qualities[index]["composite_score"]))
    selected_mask = candidates[selected]
    selected_logit = lowres[selected]
    selected_score = float(scores[selected])
    selected_quality = qualities[selected]
    refinement_round = 0

    tight_bbox = bbox_from_mask(
        selected_mask,
        part,
        canvas_height=source_rgb.shape[0],
    )
    tight_part = part.model_copy(update={"prompt_box": tight_bbox, "bbox": tight_bbox})
    tight_masks, tight_scores, tight_logits = _predict_candidates(
        predictor,
        tight_part,
        mask_input=selected_logit[None, ...],
        multimask_output=False,
    )
    tight_mask, tight_quality = _prepare_candidate(
        source_rgb, tight_masks[0], float(tight_scores[0]), tight_part
    )
    tight_quality["pass"] = "tight_global"
    candidates.append(tight_mask)
    lowres = np.concatenate((lowres, tight_logits), axis=0)
    tight_better = (
        bool(tight_quality["valid"])
        and (
            not bool(selected_quality["valid"])
            or float(tight_quality["composite_score"])
            >= float(selected_quality["composite_score"])
        )
    ) or (
        not bool(tight_quality["valid"])
        and not bool(selected_quality["valid"])
        and float(tight_quality["composite_score"])
        >= float(selected_quality["composite_score"])
    )
    if tight_better:
        selected = len(candidates) - 1
        selected_mask = tight_mask
        selected_logit = tight_logits[0]
        selected_score = float(tight_scores[0])
        selected_quality = tight_quality

    while not bool(selected_quality["valid"]) and refinement_round < int(
        settings["refinement_rounds"]
    ):
        refinement_round += 1
        positives, negatives = automatic_refinement_points(
            selected_mask,
            part,
            max(24, round(selected_mask.size * 0.00002)),
        )
        refined_part = part.model_copy(
            update={
                "positive_points": [*part.positive_points, *positives],
                "negative_points": [*part.negative_points, *negatives],
            }
        )
        refined_masks, refined_scores, refined_logits = _predict_candidates(
            predictor,
            refined_part,
            mask_input=selected_logit[None, ...],
            multimask_output=False,
        )
        refined, refined_quality = _prepare_candidate(
            source_rgb,
            refined_masks[0],
            float(refined_scores[0]),
            refined_part,
        )
        refined_quality["refinement_round"] = refinement_round
        candidates.append(refined)
        lowres = np.concatenate((lowres, refined_logits), axis=0)
        if float(refined_quality["composite_score"]) >= float(
            selected_quality["composite_score"]
        ) or bool(refined_quality["valid"]):
            selected = len(candidates) - 1
            selected_mask = refined
            selected_logit = refined_logits[0]
            selected_score = float(refined_scores[0])
            selected_quality = refined_quality

    detailer_bbox: tuple[int, int, int, int] | None = None
    needs_detailer = (
        float(selected_quality.get("edge_alignment", 0.0))
        < min(
            0.97,
            float(settings["detailer_edge_threshold"])
            + (min(0.03, learned_edit_ratio * 0.2) if learned_samples >= 3 else 0.0),
        )
        or float(selected_quality.get("outside_box_ratio", 1.0)) > 0.02
        or int(selected_quality.get("small_components", 0)) > 0
    )
    if needs_detailer and np.any(selected_mask):
        try:
            detail_mask, detail_logit, detail_score, detail_quality, detailer_bbox = (
                _local_detailer(
                    predictor,
                    source_rgb,
                    part,
                    bbox_from_mask(
                        selected_mask,
                        part,
                        canvas_height=source_rgb.shape[0],
                        extra_scale=2.5,
                    ),
                    selected_logit.shape,
                )
            )
            detail_quality["pass"] = "local_detailer"
            candidates.append(detail_mask)
            lowres = np.concatenate((lowres, detail_logit[None, ...]), axis=0)
            detail_better = (
                bool(detail_quality["valid"])
                and (
                    not bool(selected_quality["valid"])
                    or float(detail_quality["composite_score"])
                    >= float(selected_quality["composite_score"]) - 0.02
                )
            ) or (
                not bool(detail_quality["valid"])
                and not bool(selected_quality["valid"])
                and float(detail_quality["composite_score"])
                >= float(selected_quality["composite_score"])
            )
            if detail_better:
                selected = len(candidates) - 1
                selected_mask = detail_mask
                selected_logit = detail_logit
                selected_score = detail_score
                selected_quality = detail_quality
        except (RuntimeError, ValueError):
            predictor.set_image(source_rgb)

    selected_quality["refinement_round"] = refinement_round
    selected_quality["segmentation_bbox"] = list(
        bbox_from_mask(selected_mask, part, canvas_height=source_rgb.shape[0])
    )
    selected_quality["detailer_bbox"] = list(detailer_bbox) if detailer_bbox else None
    selected_quality["edge_quality"] = {
        "edge_alignment": float(selected_quality.get("edge_alignment", 0.0)),
        "detailer_used": detailer_bbox is not None,
    }
    failure = None
    if not bool(selected_quality["valid"]):
        reasons = selected_quality.get("failure_reasons", ["quality_gate_failed"])
        failure = ",".join(str(reason) for reason in reasons)
    return (
        candidates,
        lowres,
        selected_logit,
        selected_score,
        selected,
        selected_quality,
        failure,
    )


def segment_image(
    project_root: Path,
    image_rgb: np.ndarray,
    subject_box: tuple[int, int, int, int],
    parts: list[PartSpec],
    requested_device: str = "auto",
    quality_preset: QualityPreset = "balanced",
    learned_profile: dict[str, object] | None = None,
) -> SegmentationResult:
    preferred = choose_device() if requested_device == "auto" else requested_device
    devices = [preferred]
    if preferred == "mps":
        devices.append("cpu")
    last_error: Exception | None = None
    for device in devices:
        started = time.perf_counter()
        try:
            predictor = _load_predictor(project_root, device)
            predictor.set_image(image_rgb)
            subject_stub = PartSpec(
                id="subject",
                name="subject",
                group="root",
                z_index=0,
                pivot=(
                    (subject_box[0] + subject_box[2]) / 2,
                    (subject_box[1] + subject_box[3]) / 2,
                ),
                bbox=subject_box,
                prompt_box=subject_box,
            )
            subject_masks, subject_scores, _ = _predict_candidates(predictor, subject_stub)
            subject_mask = clean_mask(subject_masks[int(np.argmax(subject_scores))])
            masks: dict[str, np.ndarray] = {}
            scores: dict[str, float] = {}
            logits: dict[str, np.ndarray] = {}
            candidates: dict[str, list[np.ndarray]] = {}
            candidate_logits: dict[str, np.ndarray] = {}
            selected_candidates: dict[str, int] = {}
            qualities: dict[str, dict[str, object]] = {}
            failures: dict[str, str | None] = {}
            accepted: dict[str, np.ndarray] = {}
            by_id = {part.id: part for part in parts}
            for part in segmentation_order(parts):
                if part.visibility == "not_visible":
                    empty = np.zeros(image_rgb.shape[:2], dtype=bool)
                    lowres = np.full((1, 256, 256), -16.0, dtype=np.float32)
                    masks[part.id] = empty
                    scores[part.id] = 1.0
                    logits[part.id] = lowres[0]
                    candidates[part.id] = [empty]
                    candidate_logits[part.id] = lowres
                    selected_candidates[part.id] = 0
                    qualities[part.id] = {
                        "valid": True,
                        "not_visible": True,
                        "composite_score": 1.0,
                        "failure_reasons": [],
                    }
                    failures[part.id] = None
                    continue
                sibling_negatives = _sibling_negative_points(part, accepted, by_id)
                runtime_part = part.model_copy(
                    update={
                        "negative_points": [*part.negative_points, *sibling_negatives],
                    }
                )
                (
                    part_candidates,
                    part_candidate_logits,
                    selected_logit,
                    score,
                    selected,
                    quality,
                    failure,
                ) = _predict_part(
                    predictor,
                    image_rgb,
                    runtime_part,
                    quality_preset,
                    (learned_profile or {}).get("classes", {}).get(part.quality_profile),
                )
                masks[part.id] = part_candidates[selected]
                scores[part.id] = score
                logits[part.id] = selected_logit
                candidates[part.id] = part_candidates
                candidate_logits[part.id] = part_candidate_logits
                selected_candidates[part.id] = selected
                qualities[part.id] = quality
                failures[part.id] = failure
                if bool(quality.get("valid")):
                    accepted[part.id] = part_candidates[selected]
            return SegmentationResult(
                masks=masks,
                scores=scores,
                logits=logits,
                candidates=candidates,
                candidate_logits=candidate_logits,
                selected_candidates=selected_candidates,
                qualities=qualities,
                failures=failures,
                subject_mask=subject_mask,
                device=device,
                elapsed_seconds=time.perf_counter() - started,
            )
        except Exception as exc:  # backend fallback must catch MPS operator failures
            last_error = exc
            if device == "mps":
                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()
                continue
            raise
    raise RuntimeError(f"SAM2 segmentation failed: {last_error}")
