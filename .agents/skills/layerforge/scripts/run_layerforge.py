#!/usr/bin/env python3
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def find_root() -> Path:
    current = Path.cwd().resolve()
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").exists() and (
            candidate / "models" / "manifest.json"
        ).exists():
            return candidate
    raise SystemExit("LayerForge repository root not found")


if __name__ == "__main__":
    root = find_root()
    raise SystemExit(subprocess.call(["uv", "run", "layerforge", *sys.argv[1:]], cwd=root))
