from layerforge.taxonomy import default_parts


def test_default_parts_are_within_canvas() -> None:
    parts = default_parts((100, 20, 900, 1400), 1024, 1536)
    assert len(parts) >= 20
    assert len({part.id for part in parts}) == len(parts)
    for part in parts:
        x0, y0, x1, y1 = part.prompt_box
        assert 0 <= x0 < x1 <= 1024
        assert 0 <= y0 < y1 <= 1536
