from pathlib import Path

import numpy as np
from PIL import Image

from layerforge.reference_profiles import build_reference_profile


def test_reference_profile_records_topology_and_soft_edges(tmp_path: Path) -> None:
    alpha = np.zeros((16, 16), dtype=np.uint8)
    alpha[3:13, 3:13] = 255
    alpha[3, 3:13] = np.arange(10, dtype=np.uint8) * 20 + 40
    rgba = np.zeros((16, 16, 4), dtype=np.uint8)
    rgba[..., :3] = 80
    rgba[..., 3] = alpha
    images = tmp_path / "images"
    images.mkdir()
    Image.fromarray(rgba, mode="RGBA").save(images / "c_body_1.png")
    (tmp_path / "sample.atlas").write_text(
        "page.png\nsize: 16,16\n\nc_body_1\n  bounds: 0,0,16,16\n",
        encoding="utf-8",
    )
    profile = build_reference_profile(tmp_path, "test")
    assert profile["counts"]["png_analyzed"] == 1
    assert profile["topology"]["single_significant_component_ratio"] == 1.0
    assert profile["edges"]["unique_alpha_values_median"] > 2
    assert profile["source_art_copied"] is False
    assert profile["source"] == "local-directory"
    assert profile["source_path_stored"] is False
    assert str(tmp_path) not in str(profile)
