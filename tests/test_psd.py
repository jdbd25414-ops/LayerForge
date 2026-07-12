from pathlib import Path

import numpy as np
from PIL import Image
from psd_tools import PSDImage

from layerforge.psd import (
    export_psd,
    extract_mask_channel_from_layer,
    extract_mask_from_layer,
)


def test_native_mask_psd_round_trip(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    source_path = tmp_path / "source.png"
    mask_path = tmp_path / "face-mask.png"
    source = np.zeros((32, 24, 4), dtype=np.uint8)
    source[...] = (210, 160, 130, 255)
    mask = np.zeros((32, 24), dtype=np.uint8)
    mask[4:28, 3:21] = 255
    Image.fromarray(source, mode="RGBA").save(source_path)
    Image.fromarray(mask, mode="L").save(mask_path)
    output = tmp_path / "native-mask.psd"

    export_psd(
        root,
        24,
        32,
        [
            {
                "name": "face",
                "group": "head",
                "z_index": 10,
                "source_path": str(source_path),
                "mask_path": str(mask_path),
            }
        ],
        output,
        reference_path=source_path,
        composite_path=source_path,
    )

    psd = PSDImage.open(output)
    assert (psd.width, psd.height) == (24, 32)
    assert [(layer.name, layer.visible) for layer in psd] == [
        ("head", True),
        ("REFERENCE", True),
    ]
    reference = next(item for item in psd.descendants() if item.name == "original")
    assert reference.opacity == 64
    layer = next(item for item in psd.descendants() if item.name == "face")
    assert layer.has_mask()
    assert np.array_equal(np.asarray(layer.mask.topil().convert("L")), mask)

    raw_pixels = np.asarray(layer.topil().convert("RGBA"))
    assert np.array_equal(raw_pixels, source)
    masked_pixels = np.asarray(layer.composite().convert("RGBA"))
    assert np.count_nonzero(masked_pixels[..., 3]) == 24 * 18

    composite = np.asarray(psd.composite().convert("RGBA"))
    assert composite[..., :3].max() == 210
    assert np.count_nonzero(composite[..., 3]) == 24 * 32


def test_qa_layers_keep_native_masks_and_hidden_highlight(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    source_path = tmp_path / "source.png"
    mask_path = tmp_path / "unassigned.png"
    source = np.full((16, 16, 4), (120, 90, 70, 255), dtype=np.uint8)
    mask = np.zeros((16, 16), dtype=np.uint8)
    mask[4:12, 4:12] = 255
    Image.fromarray(source, mode="RGBA").save(source_path)
    Image.fromarray(mask, mode="L").save(mask_path)
    output = tmp_path / "qa.psd"
    export_psd(
        root,
        16,
        16,
        [
            {
                "name": "UNASSIGNED",
                "group": "QA",
                "z_index": 100,
                "source_path": str(source_path),
                "mask_path": str(mask_path),
                "group_hidden": True,
            },
            {
                "name": "UNASSIGNED-HIGHLIGHT",
                "group": "QA",
                "z_index": 101,
                "source_path": str(source_path),
                "mask_path": str(mask_path),
                "hidden": True,
                "group_hidden": True,
            },
        ],
        output,
        composite_path=source_path,
    )
    psd = PSDImage.open(output)
    qa_group = next(item for item in psd if item.name == "QA")
    assert not qa_group.visible
    layers = {item.name: item for item in psd.descendants() if not item.is_group()}
    assert layers["UNASSIGNED"].has_mask()
    assert layers["UNASSIGNED"].visible
    assert layers["UNASSIGNED-HIGHLIGHT"].has_mask()
    assert not layers["UNASSIGNED-HIGHLIGHT"].visible


def test_flat_alpha_psd_remains_supported(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    layer_path = tmp_path / "face.png"
    rgba = np.zeros((32, 24, 4), dtype=np.uint8)
    rgba[4:28, 3:21] = (210, 160, 130, 255)
    Image.fromarray(rgba, mode="RGBA").save(layer_path)
    output = tmp_path / "legacy.psd"

    export_psd(
        root,
        24,
        32,
        [{"name": "face", "group": "head", "z_index": 10, "path": str(layer_path)}],
        output,
    )

    psd = PSDImage.open(output)
    layer = next(item for item in psd.descendants() if item.name == "face")
    assert not layer.has_mask()
    extracted = extract_mask_from_layer(layer, 24, 32)
    assert extracted is not None
    assert extracted.sum() == 24 * 18


class FakeMask:
    bbox = (-1, 1, 3, 3)
    background_color = 0

    @staticmethod
    def topil() -> Image.Image:
        return Image.fromarray(np.full((2, 4), 255, dtype=np.uint8), mode="L")


class FakeNativeLayer:
    mask = FakeMask()

    @staticmethod
    def has_mask() -> bool:
        return True


def test_offset_native_mask_is_clipped_to_canvas() -> None:
    extracted = extract_mask_from_layer(FakeNativeLayer(), 4, 4)
    assert extracted is not None
    expected = np.zeros((4, 4), dtype=bool)
    expected[1:3, 0:3] = True
    assert np.array_equal(extracted, expected)


def test_grayscale_native_mask_round_trip_is_exact(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    source_path = tmp_path / "source.png"
    mask_path = tmp_path / "soft-mask.png"
    source = np.full((16, 16, 4), (120, 90, 70, 255), dtype=np.uint8)
    mask = np.tile(np.arange(16, dtype=np.uint8) * 17, (16, 1))
    Image.fromarray(source, mode="RGBA").save(source_path)
    Image.fromarray(mask, mode="L").save(mask_path)
    output = tmp_path / "soft.psd"
    export_psd(
        root,
        16,
        16,
        [
            {
                "name": "soft",
                "group": "body",
                "z_index": 1,
                "source_path": str(source_path),
                "mask_path": str(mask_path),
            }
        ],
        output,
    )
    psd = PSDImage.open(output)
    layer = next(item for item in psd.descendants() if item.name == "soft")
    channel = extract_mask_channel_from_layer(layer, 16, 16)
    assert channel is not None
    assert np.array_equal(channel, mask)
