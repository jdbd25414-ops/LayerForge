from __future__ import annotations

from layerforge.models import JobManifest, PartSpec, PartsPlan


def test_manifest_round_trip(tmp_path) -> None:
    part = PartSpec(
        id="face",
        name="face",
        group="head",
        z_index=1,
        pivot=(10, 10),
        bbox=(0, 0, 20, 20),
        prompt_box=(0, 0, 20, 20),
    )
    manifest = JobManifest(
        job_id="test",
        source_image="/tmp/source.png",
        source_copy="source/source.png",
        width=20,
        height=20,
        subject_bbox=(0, 0, 20, 20),
        parts=[part],
    )
    path = tmp_path / "manifest.json"
    manifest.save(path)
    loaded = JobManifest.load(path)
    assert loaded.job_id == "test"
    assert loaded.parts[0].id == "face"
    assert loaded.schema_version == 4


def test_parts_plan_quality_defaults_are_backward_compatible() -> None:
    plan = PartsPlan(
        parts=[
            PartSpec(
                id="book",
                name="book",
                group="accessories",
                z_index=10,
                pivot=(10, 10),
                bbox=(0, 0, 20, 20),
                prompt_box=(0, 0, 20, 20),
            )
        ]
    )
    assert not plan.parts[0].allow_disconnected
    assert plan.parts[0].expected_components == 1
    assert plan.parts[0].quality_profile == "anatomy"
    assert plan.parts[0].hole_policy == "fill_micro"
