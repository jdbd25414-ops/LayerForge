from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

BBox = tuple[int, int, int, int]
QualityProfile = Literal["anatomy", "hair", "clothing", "rigid_prop", "thin_prop"]
HolePolicy = Literal["fill_micro", "preserve"]
Visibility = Literal["visible", "not_visible"]
JobState = Literal[
    "analyzed",
    "segmented",
    "awaiting_mask_approval",
    "masks_approved",
]


class PointPrompt(BaseModel):
    x: float
    y: float
    label: Literal[0, 1] = 1


class PartSpec(BaseModel):
    id: str
    name: str
    group: str
    z_index: int
    parent: str | None = None
    pivot: tuple[float, float]
    bbox: BBox
    prompt_box: BBox
    positive_points: list[PointPrompt] = Field(default_factory=list)
    negative_points: list[PointPrompt] = Field(default_factory=list)
    occluded_by: list[str] = Field(default_factory=list)
    extension_px: int = 12
    allow_disconnected: bool = False
    expected_components: int = Field(default=1, ge=1, le=16)
    quality_profile: QualityProfile = "anatomy"
    hole_policy: HolePolicy = "fill_micro"
    visibility: Visibility = "visible"
    confidence: float | None = None
    selected_candidate: int | None = None
    segmentation_quality: dict[str, Any] | None = None
    segmentation_failure: str | None = None
    segmentation_bbox: BBox | None = None
    detailer_bbox: BBox | None = None
    edge_quality: dict[str, Any] | None = None
    visible_mask: str | None = None
    corrected_mask: str | None = None
    visible_core_mask: str | None = None
    review_mask: str | None = None
    auto_overlap_mask: str | None = None
    status: Literal["pending", "segmented", "manual_required", "not_visible"] = "pending"

    @field_validator("bbox", "prompt_box")
    @classmethod
    def validate_bbox(cls, value: BBox) -> BBox:
        x0, y0, x1, y1 = value
        if x1 <= x0 or y1 <= y0:
            raise ValueError(f"invalid bbox: {value}")
        return value


class JobManifest(BaseModel):
    schema_version: int = 4
    job_id: str
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    source_image: str
    source_copy: str
    width: int
    height: int
    color_space: str = "sRGB/RGBA8"
    target: Literal["spine"] = "spine"
    device: Literal["mps", "cpu", "unknown"] = "unknown"
    state: JobState = "analyzed"
    subject_bbox: BBox
    subject_mask: str | None = None
    plan_source: str | None = None
    reference_profile: str | None = None
    unassigned_mask: str | None = None
    mask_qa_report: str | None = None
    mask_review_source: str | None = None
    mask_review_sha256: str | None = None
    last_import_snapshot: str | None = None
    quality_preset: Literal["fast", "balanced", "quality"] = "balanced"
    learned_profile: str | None = None
    parts: list[PartSpec]
    notes: list[str] = Field(default_factory=list)

    def save(self, path: Path) -> None:
        self.updated_at = datetime.now(UTC).isoformat()
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> JobManifest:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))


class PartsPlan(BaseModel):
    schema_version: int = 2
    reference_profile: str | None = None
    parts: list[PartSpec]
