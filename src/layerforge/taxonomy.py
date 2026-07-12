from __future__ import annotations

from dataclasses import dataclass

from .models import BBox, PartSpec, PointPrompt


@dataclass(frozen=True)
class TemplatePart:
    id: str
    name: str
    group: str
    z: int
    parent: str | None
    box: tuple[float, float, float, float]
    pivot: tuple[float, float]
    extension: int
    occluded_by: tuple[str, ...] = ()


PARTS: tuple[TemplatePart, ...] = (
    TemplatePart(
        "back_hair",
        "back-hair",
        "head",
        10,
        "head",
        (0.22, 0.00, 0.78, 0.20),
        (0.50, 0.16),
        18,
        ("face", "front_hair"),
    ),
    TemplatePart(
        "neck",
        "neck",
        "head",
        20,
        "torso",
        (0.40, 0.13, 0.60, 0.25),
        (0.50, 0.22),
        18,
        ("face", "torso"),
    ),
    TemplatePart(
        "torso_back",
        "torso-back",
        "body",
        30,
        "root",
        (0.27, 0.18, 0.73, 0.48),
        (0.50, 0.43),
        20,
        ("torso_front",),
    ),
    TemplatePart(
        "arm_r_upper",
        "arm-r-upper",
        "arms",
        40,
        "torso",
        (0.12, 0.20, 0.46, 0.39),
        (0.38, 0.25),
        22,
        ("arm_r_lower", "prop_front"),
    ),
    TemplatePart(
        "arm_l_upper",
        "arm-l-upper",
        "arms",
        41,
        "torso",
        (0.54, 0.20, 0.88, 0.39),
        (0.62, 0.25),
        22,
        ("arm_l_lower", "prop_front"),
    ),
    TemplatePart(
        "pelvis",
        "pelvis",
        "body",
        50,
        "root",
        (0.31, 0.40, 0.69, 0.58),
        (0.50, 0.52),
        22,
        ("torso_front",),
    ),
    TemplatePart(
        "thigh_r", "thigh-r", "legs", 60, "pelvis", (0.28, 0.50, 0.52, 0.72), (0.43, 0.54), 26
    ),
    TemplatePart(
        "thigh_l", "thigh-l", "legs", 61, "pelvis", (0.48, 0.50, 0.72, 0.72), (0.57, 0.54), 26
    ),
    TemplatePart(
        "shin_r", "shin-r", "legs", 70, "thigh_r", (0.27, 0.66, 0.51, 0.88), (0.42, 0.70), 24
    ),
    TemplatePart(
        "shin_l", "shin-l", "legs", 71, "thigh_l", (0.49, 0.66, 0.73, 0.88), (0.58, 0.70), 24
    ),
    TemplatePart(
        "foot_r", "foot-r", "legs", 80, "shin_r", (0.22, 0.83, 0.52, 1.00), (0.41, 0.87), 16
    ),
    TemplatePart(
        "foot_l", "foot-l", "legs", 81, "shin_l", (0.48, 0.83, 0.78, 1.00), (0.59, 0.87), 16
    ),
    TemplatePart(
        "face",
        "face",
        "head",
        90,
        "head",
        (0.30, 0.02, 0.70, 0.19),
        (0.50, 0.15),
        12,
        ("front_hair",),
    ),
    TemplatePart(
        "ear_r",
        "ear-r",
        "head",
        91,
        "head",
        (0.24, 0.07, 0.39, 0.17),
        (0.35, 0.13),
        10,
        ("front_hair",),
    ),
    TemplatePart(
        "ear_l",
        "ear-l",
        "head",
        92,
        "head",
        (0.61, 0.07, 0.76, 0.17),
        (0.65, 0.13),
        10,
        ("front_hair",),
    ),
    TemplatePart(
        "torso_front",
        "torso-front",
        "body",
        100,
        "torso",
        (0.26, 0.17, 0.74, 0.48),
        (0.50, 0.42),
        18,
        ("prop_front", "arms_front"),
    ),
    TemplatePart(
        "arm_r_lower",
        "arm-r-lower",
        "arms",
        110,
        "arm_r_upper",
        (0.20, 0.27, 0.55, 0.43),
        (0.34, 0.31),
        22,
        ("hand_r", "prop_front"),
    ),
    TemplatePart(
        "arm_l_lower",
        "arm-l-lower",
        "arms",
        111,
        "arm_l_upper",
        (0.45, 0.27, 0.80, 0.43),
        (0.66, 0.31),
        22,
        ("hand_l", "prop_front"),
    ),
    TemplatePart(
        "hand_r",
        "hand-r",
        "arms",
        120,
        "arm_r_lower",
        (0.31, 0.26, 0.55, 0.40),
        (0.47, 0.34),
        14,
        ("prop_front",),
    ),
    TemplatePart(
        "hand_l",
        "hand-l",
        "arms",
        121,
        "arm_l_lower",
        (0.45, 0.26, 0.69, 0.40),
        (0.53, 0.34),
        14,
        ("prop_front",),
    ),
    TemplatePart(
        "prop_back",
        "prop-back",
        "accessories",
        125,
        "root",
        (0.14, 0.18, 0.86, 0.70),
        (0.50, 0.36),
        10,
        ("body", "prop_front"),
    ),
    TemplatePart(
        "front_hair", "front-hair", "head", 130, "head", (0.23, 0.00, 0.77, 0.18), (0.50, 0.15), 16
    ),
    TemplatePart(
        "prop_front",
        "prop-front",
        "accessories",
        140,
        "root",
        (0.20, 0.19, 0.80, 0.62),
        (0.50, 0.36),
        10,
    ),
)


def scale_box(
    box: tuple[float, float, float, float], subject: BBox, width: int, height: int
) -> BBox:
    sx0, sy0, sx1, sy1 = subject
    sw, sh = sx1 - sx0, sy1 - sy0
    x0 = max(0, min(width - 1, round(sx0 + box[0] * sw)))
    y0 = max(0, min(height - 1, round(sy0 + box[1] * sh)))
    x1 = max(x0 + 1, min(width, round(sx0 + box[2] * sw)))
    y1 = max(y0 + 1, min(height, round(sy0 + box[3] * sh)))
    return x0, y0, x1, y1


def default_parts(subject: BBox, width: int, height: int) -> list[PartSpec]:
    sx0, sy0, sx1, sy1 = subject
    sw, sh = sx1 - sx0, sy1 - sy0
    parts: list[PartSpec] = []
    for item in PARTS:
        box = scale_box(item.box, subject, width, height)
        cx = sx0 + item.pivot[0] * sw
        cy = sy0 + item.pivot[1] * sh
        parts.append(
            PartSpec(
                id=item.id,
                name=item.name,
                group=item.group,
                z_index=item.z,
                parent=item.parent,
                pivot=(cx, cy),
                bbox=box,
                prompt_box=box,
                positive_points=[PointPrompt(x=(box[0] + box[2]) / 2, y=(box[1] + box[3]) / 2)],
                occluded_by=list(item.occluded_by),
                extension_px=item.extension,
            )
        )
    return parts
