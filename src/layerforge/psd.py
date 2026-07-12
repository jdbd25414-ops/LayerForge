from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np


def export_psd(
    project_root: Path,
    width: int,
    height: int,
    layers: list[dict[str, object]],
    output: Path,
    *,
    reference_path: Path | None = None,
    composite_path: Path | None = None,
    reference_visible: bool = True,
    reference_opacity: float = 0.25,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    spec = {
        "width": width,
        "height": height,
        "layers": layers,
        "output": str(output.resolve()),
        "reference_path": str(reference_path.resolve()) if reference_path else None,
        "reference_visible": reference_visible,
        "reference_opacity": reference_opacity,
        "composite_path": str(composite_path.resolve()) if composite_path else None,
    }
    spec_path = output.with_suffix(".psd-spec.json")
    spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    try:
        subprocess.run(
            ["node", str(project_root / "tools" / "export_psd.mjs"), str(spec_path)],
            cwd=project_root,
            check=True,
        )
    finally:
        spec_path.unlink(missing_ok=True)


def extract_mask_channel_from_layer(layer, width: int, height: int) -> np.ndarray | None:
    """Read a native 8-bit Photoshop mask, with baked alpha as a legacy fallback."""
    if layer.has_mask():
        rendered = layer.mask.topil()
        if rendered is None:
            return None
        channel = np.asarray(rendered.convert("L"), dtype=np.uint8)
        bbox = layer.mask.bbox
        background = int(layer.mask.background_color)
    else:
        rendered = layer.composite()
        if rendered is None:
            return None
        channel = np.asarray(rendered.convert("RGBA"), dtype=np.uint8)[..., 3]
        bbox = layer.bbox
        background = 0

    canvas = np.full((height, width), background, dtype=np.uint8)
    x0, y0, x1, y1 = map(int, bbox)
    expected_width = max(0, x1 - x0)
    expected_height = max(0, y1 - y0)
    if channel.shape != (expected_height, expected_width):
        from PIL import Image

        channel = np.asarray(
            Image.fromarray(channel, mode="L").resize(
                (expected_width, expected_height), Image.Resampling.NEAREST
            ),
            dtype=np.uint8,
        )

    dst_x0, dst_y0 = max(0, x0), max(0, y0)
    dst_x1, dst_y1 = min(width, x1), min(height, y1)
    if dst_x1 <= dst_x0 or dst_y1 <= dst_y0:
        return canvas
    src_x0, src_y0 = dst_x0 - x0, dst_y0 - y0
    src_x1 = src_x0 + (dst_x1 - dst_x0)
    src_y1 = src_y0 + (dst_y1 - dst_y0)
    canvas[dst_y0:dst_y1, dst_x0:dst_x1] = channel[src_y0:src_y1, src_x0:src_x1]
    return canvas


def extract_mask_from_layer(layer, width: int, height: int) -> np.ndarray | None:
    """Return a binary view for callers that still use the v1-v7 mask contract."""
    channel = extract_mask_channel_from_layer(layer, width, height)
    return channel >= 128 if channel is not None else None
