from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import layerforge.cli as cli


def test_build_review_runs_single_local_pipeline(monkeypatch, tmp_path: Path) -> None:
    calls: list[tuple[object, ...]] = []
    plan = tmp_path / "parts-plan.json"
    plan.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        cli.PartsPlan,
        "model_validate_json",
        classmethod(lambda cls, value: SimpleNamespace(parts=[None] * 20)),
    )
    monkeypatch.setattr(cli, "apply_plan", lambda *args: calls.append(("plan", *args)))
    monkeypatch.setattr(cli, "segment", lambda *args: calls.append(("segment", *args)))
    monkeypatch.setattr(cli, "checkpoint", lambda *args: calls.append(("checkpoint", *args)))
    cli.build_review("job", plan, "balanced", "auto", None)
    assert calls == [
        ("plan", "job", plan, None),
        ("segment", "job", "auto", "balanced"),
        ("checkpoint", "job", "masks"),
    ]
