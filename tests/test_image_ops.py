from __future__ import annotations

import numpy as np

from layerforge.image_ops import (
    absorb_micro_unassigned,
    assign_confident_ownership,
    assign_missing_coverage,
    automatic_refinement_points,
    bbox_from_mask,
    clean_mask,
    compute_unassigned,
    evaluate_mask_candidate,
    fill_small_mask_holes,
    filter_mask_components,
    make_soft_review_mask,
    micro_hole_threshold,
    preserve_line_art_edges,
    resolve_confident_unassigned_regions,
)
from layerforge.models import PartSpec, PointPrompt


def test_clean_mask_preserves_thin_attached_line_art() -> None:
    mask = np.zeros((24, 24), dtype=bool)
    mask[8:18, 8:18] = True
    mask[3:9, 12] = True
    cleaned = clean_mask(mask, min_area=8)
    assert np.all(cleaned[3:9, 12])


def test_preserve_line_art_recovers_outline_without_background_halo() -> None:
    source = np.full((20, 20, 4), 180, dtype=np.uint8)
    source[..., 3] = 255
    source[5:15, 5:15, :3] = 20
    source[6:14, 6:14, :3] = 235
    mask = np.zeros((20, 20), dtype=bool)
    mask[6:14, 6:14] = True

    refined, recovered = preserve_line_art_edges(source, mask, radius=3)

    assert np.all(refined[5:15, 5:15])
    assert not refined[3, 3]
    assert np.any(recovered)


def test_assign_missing_coverage_closes_subject_gaps() -> None:
    subject = np.zeros((20, 20), dtype=bool)
    subject[2:18, 2:18] = True
    left = np.zeros_like(subject)
    right = np.zeros_like(subject)
    left[2:18, 2:8] = True
    right[2:18, 12:18] = True
    parts = [
        PartSpec(
            id="left",
            name="left",
            group="legs",
            z_index=1,
            pivot=(5, 10),
            bbox=(2, 2, 10, 18),
            prompt_box=(2, 2, 10, 18),
        ),
        PartSpec(
            id="right",
            name="right",
            group="legs",
            z_index=2,
            pivot=(15, 10),
            bbox=(10, 2, 18, 18),
            prompt_box=(10, 2, 18, 18),
        ),
    ]
    repaired, missing, unassigned = assign_missing_coverage(
        subject, {"left": left, "right": right}, parts
    )
    assert missing.sum() == 64
    assert not unassigned.any()
    assert np.array_equal(repaired["left"] | repaired["right"], subject)


def test_component_filter_keeps_prompt_anchor_and_samples_island_negative() -> None:
    mask = np.zeros((40, 40), dtype=bool)
    mask[5:25, 5:20] = True
    mask[28:36, 30:38] = True
    part = PartSpec(
        id="arm",
        name="arm",
        group="arms",
        z_index=1,
        pivot=(10, 10),
        bbox=(0, 0, 40, 40),
        prompt_box=(0, 0, 40, 40),
        positive_points=[PointPrompt(x=10, y=10)],
    )
    cleaned, removed = filter_mask_components(mask, part, min_area=24)
    positives, negatives = automatic_refinement_points(mask, part, min_area=24)
    assert cleaned[10, 10]
    assert not cleaned[32, 34]
    assert removed[32, 34]
    assert positives
    assert negatives and negatives[0].label == 0


def test_small_holes_fill_only_when_not_protected_by_line_art() -> None:
    mask = np.ones((20, 20), dtype=bool)
    mask[5:7, 5:7] = False
    mask[12:14, 12:14] = False
    protected = np.zeros_like(mask)
    protected[12:14, 12:14] = True
    filled, changed = fill_small_mask_holes(mask, protected, max_area=8)
    assert np.all(filled[5:7, 5:7])
    assert not np.any(filled[12:14, 12:14])
    assert changed[5, 5]


def test_candidate_quality_rejects_negative_point_and_fragmentation() -> None:
    source = np.full((40, 40, 4), 180, dtype=np.uint8)
    mask = np.zeros((40, 40), dtype=bool)
    mask[5:20, 5:20] = True
    mask[25:38, 25:38] = True
    part = PartSpec(
        id="book",
        name="book",
        group="accessories",
        z_index=1,
        pivot=(10, 10),
        bbox=(0, 0, 40, 40),
        prompt_box=(0, 0, 40, 40),
        positive_points=[PointPrompt(x=10, y=10)],
        negative_points=[PointPrompt(x=30, y=30, label=0)],
    )
    quality = evaluate_mask_candidate(source, mask, 0.9, part)
    assert not quality["valid"]
    assert "negative_point_included" in quality["failure_reasons"]
    assert "fragmented" in quality["failure_reasons"]


def test_anatomy_candidate_rejects_small_texture_fragment() -> None:
    source = np.full((100, 100, 4), 180, dtype=np.uint8)
    mask = np.zeros((100, 100), dtype=bool)
    mask[45:55, 45:55] = True
    part = PartSpec(
        id="shin",
        name="shin",
        group="legs",
        z_index=1,
        pivot=(50, 50),
        bbox=(20, 20, 80, 80),
        prompt_box=(20, 20, 80, 80),
        positive_points=[PointPrompt(x=50, y=50)],
        quality_profile="anatomy",
    )
    quality = evaluate_mask_candidate(source, mask, 0.95, part)
    assert not quality["valid"]
    assert "implausibly_small" in quality["failure_reasons"]


def test_confident_ownership_leaves_close_overlap_unassigned() -> None:
    subject = np.ones((16, 16), dtype=bool)
    left = np.zeros_like(subject)
    right = np.zeros_like(subject)
    left[:, :10] = True
    right[:, 6:] = True
    parts = [
        PartSpec(
            id="left",
            name="left",
            group="body",
            z_index=1,
            pivot=(4, 8),
            bbox=(0, 0, 10, 16),
            prompt_box=(0, 0, 10, 16),
            segmentation_quality={"composite_score": 0.8},
        ),
        PartSpec(
            id="right",
            name="right",
            group="body",
            z_index=2,
            pivot=(12, 8),
            bbox=(6, 0, 16, 16),
            prompt_box=(6, 0, 16, 16),
            segmentation_quality={"composite_score": 0.8},
        ),
    ]
    logits = {
        "left": np.full((4, 4), 2.0, dtype=np.float32),
        "right": np.full((4, 4), 2.0, dtype=np.float32),
    }
    owned, unassigned, _ = assign_confident_ownership(
        subject,
        {"left": left, "right": right},
        logits,
        parts,
        np.zeros_like(subject),
    )
    assert np.all(owned["left"][:, :6])
    assert np.all(owned["right"][:, 10:])
    assert np.all(unassigned[:, 6:10])


def test_low_confidence_candidate_remains_available_for_manual_review() -> None:
    subject = np.ones((12, 12), dtype=bool)
    mask = np.zeros_like(subject)
    mask[2:10, 2:10] = True
    part = PartSpec(
        id="torso",
        name="torso",
        group="body",
        z_index=1,
        pivot=(6, 6),
        bbox=(1, 1, 11, 11),
        prompt_box=(1, 1, 11, 11),
        segmentation_failure="edge_quality",
        segmentation_quality={"composite_score": 0.7},
    )
    logits = np.full((4, 4), 5.0, dtype=np.float32)
    owned, _, _ = assign_confident_ownership(
        subject,
        {"torso": mask},
        {"torso": logits},
        [part],
        np.zeros_like(subject),
    )
    assert np.any(owned["torso"])


def test_unassigned_recomputes_from_imported_part_masks() -> None:
    subject = np.ones((8, 8), dtype=bool)
    left = np.zeros_like(subject)
    right = np.zeros_like(subject)
    left[:, :3] = True
    right[:, 5:] = True
    unassigned = compute_unassigned(subject, [left, right])
    assert np.all(unassigned[:, 3:5])
    assert not np.any(unassigned[:, :3])
    assert not np.any(unassigned[:, 5:])


def test_tight_bbox_uses_profile_padding_and_keeps_prompts() -> None:
    mask = np.zeros((1536, 1024), dtype=bool)
    mask[100:200, 300:400] = True
    part = PartSpec(
        id="face",
        name="face",
        group="head",
        z_index=1,
        pivot=(350, 150),
        bbox=(250, 50, 450, 250),
        prompt_box=(250, 50, 450, 250),
        positive_points=[PointPrompt(x=305, y=105)],
        extension_px=12,
    )
    assert bbox_from_mask(mask, part) == (296, 96, 405, 205)


def test_soft_review_mask_has_grayscale_edges_without_distant_halo() -> None:
    source = np.full((32, 32, 4), 200, dtype=np.uint8)
    source[..., 3] = 255
    core = np.zeros((32, 32), dtype=bool)
    core[8:24, 8:24] = True
    channel = make_soft_review_mask(source, core, allowed_mask=np.ones_like(core))
    assert np.any((channel > 0) & (channel < 255))
    assert channel[16, 16] == 255
    assert channel[0, 0] == 0


def test_micro_unassigned_is_absorbed_but_large_unknown_remains() -> None:
    subject = np.ones((24, 24), dtype=bool)
    left = np.zeros_like(subject)
    right = np.zeros_like(subject)
    left[:, :10] = True
    right[:, 14:] = True
    parts = [
        PartSpec(
            id="left",
            name="left",
            group="body",
            z_index=1,
            pivot=(5, 12),
            bbox=(0, 0, 10, 24),
            prompt_box=(0, 0, 10, 24),
        ),
        PartSpec(
            id="right",
            name="right",
            group="body",
            z_index=2,
            pivot=(19, 12),
            bbox=(14, 0, 24, 24),
            prompt_box=(14, 0, 24, 24),
        ),
    ]
    repaired, unknown, absorbed = absorb_micro_unassigned(
        subject, {"left": left, "right": right}, parts, max_area=16
    )
    assert np.count_nonzero(unknown) == 96
    assert sum(absorbed.values()) == 0
    subject[5:7, 10:12] = False
    tiny_subject = left | right
    tiny_subject[5:7, 10:12] = True
    repaired, unknown, absorbed = absorb_micro_unassigned(
        tiny_subject, {"left": left, "right": right}, parts, max_area=16
    )
    assert not np.any(unknown)
    assert sum(absorbed.values()) == 4
    assert np.any(repaired["left"] | repaired["right"])


def test_micro_hole_threshold_scales_with_canvas() -> None:
    assert micro_hole_threshold(1024, 1536) == 32
    assert micro_hole_threshold(256, 256) == 16


def test_large_unknown_requires_clear_boundary_or_logit_evidence() -> None:
    subject = np.ones((20, 20), dtype=bool)
    left = np.zeros_like(subject)
    right = np.zeros_like(subject)
    left[:, :8] = True
    right[:, 12:] = True
    parts = [
        PartSpec(
            id="left",
            name="left",
            group="body",
            z_index=1,
            pivot=(4, 10),
            bbox=(0, 0, 12, 20),
            prompt_box=(0, 0, 12, 20),
        ),
        PartSpec(
            id="right",
            name="right",
            group="body",
            z_index=2,
            pivot=(16, 10),
            bbox=(8, 0, 20, 20),
            prompt_box=(8, 0, 20, 20),
        ),
    ]
    equal = {
        "left": np.zeros((4, 4), dtype=np.float32),
        "right": np.zeros((4, 4), dtype=np.float32),
    }
    _, unresolved, resolved = resolve_confident_unassigned_regions(
        subject, {"left": left, "right": right}, parts, equal
    )
    assert np.count_nonzero(unresolved) == 80
    assert sum(resolved.values()) == 0
    clear = {"left": np.full((4, 4), 2.0), "right": np.zeros((4, 4), dtype=np.float32)}
    repaired, unresolved, resolved = resolve_confident_unassigned_regions(
        subject, {"left": left, "right": right}, parts, clear
    )
    assert not np.any(unresolved)
    assert resolved["left"] == 80
    assert np.all(repaired["left"][:, 8:12])
