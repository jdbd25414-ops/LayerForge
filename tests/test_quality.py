from __future__ import annotations

import numpy as np

from layerforge.models import PartSpec, PointPrompt
from layerforge.quality import (
    boundary_metrics,
    part_allowed_region,
    segmentation_order,
    validate_part_graph,
)


def part(part_id: str, *, parent: str | None = None, profile: str = "anatomy") -> PartSpec:
    return PartSpec(
        id=part_id,
        name=part_id,
        group="arms",
        z_index=0 if parent is None else 1,
        parent=parent,
        pivot=(10, 10),
        bbox=(2, 2, 18, 18),
        prompt_box=(2, 2, 18, 18),
        positive_points=[PointPrompt(x=10, y=10)],
        extension_px=1,
        quality_profile=profile,  # type: ignore[arg-type]
    )


def test_plan_graph_rejects_unknown_parent_and_cycle() -> None:
    assert "child: unknown parent missing" in validate_part_graph([part("child", parent="missing")])
    first = part("first", parent="second")
    second = part("second", parent="first")
    assert any("parent cycle" in error for error in validate_part_graph([first, second]))


def test_not_visible_part_does_not_require_positive_point() -> None:
    item = part("hidden")
    item.visibility = "not_visible"
    item.positive_points = []
    assert validate_part_graph([item]) == []


def test_segmentation_order_places_parent_before_thin_child() -> None:
    parent = part("upper")
    child = part("strap", parent="upper", profile="thin_prop")
    assert [item.id for item in segmentation_order([child, parent])] == ["upper", "strap"]


def test_semantic_region_is_tight_and_canvas_safe() -> None:
    item = part("arm").model_copy(update={"prompt_box": (6, 6, 14, 14)})
    region = part_allowed_region(item, [item], (20, 20))
    assert region[10, 10]
    assert not region[0, 0]


def test_boundary_metrics_identical_masks_pass() -> None:
    mask = np.zeros((20, 20), dtype=bool)
    mask[4:16, 5:15] = True
    metrics = boundary_metrics(mask, mask)
    assert metrics["iou"] == 1.0
    assert metrics["boundary_f1"] == 1.0
    assert metrics["edge_p95"] == 0.0
