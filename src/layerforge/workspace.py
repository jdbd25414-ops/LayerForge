from __future__ import annotations

import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from .models import JobManifest


def find_project_root(start: Path | None = None) -> Path:
    current = (start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").exists() and (candidate / ".agents").exists():
            return candidate
    raise RuntimeError("LayerForge project root not found")


def slugify(value: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9_-]+", "-", value).strip("-").lower()
    return value or "layerforge-job"


@dataclass(frozen=True)
class JobPaths:
    root: Path

    @property
    def manifest(self) -> Path:
        return self.root / "manifest.json"

    @property
    def source_dir(self) -> Path:
        return self.root / "source"

    @property
    def masks_dir(self) -> Path:
        return self.root / "masks"

    @property
    def previews_dir(self) -> Path:
        return self.root / "previews"

    @property
    def reports_dir(self) -> Path:
        return self.root / "reports"

    def ensure(self) -> None:
        for path in (
            self.root,
            self.source_dir,
            self.masks_dir,
            self.previews_dir,
            self.reports_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


def resolve_job(job: str | Path, project_root: Path | None = None) -> JobPaths:
    root = project_root or find_project_root()
    candidate = Path(job)
    if candidate.exists():
        if candidate.is_file() and candidate.name == "manifest.json":
            return JobPaths(candidate.parent.resolve())
        if candidate.is_dir():
            return JobPaths(candidate.resolve())
    return JobPaths((root / "work" / "jobs" / str(job)).resolve())


def create_job(source: Path, job_id: str, project_root: Path) -> tuple[JobPaths, Path, Image.Image]:
    paths = JobPaths(project_root / "work" / "jobs" / slugify(job_id))
    if paths.manifest.exists():
        raise FileExistsError(f"job already exists: {paths.root}")
    paths.ensure()
    image = Image.open(source).convert("RGBA")
    source_copy = paths.source_dir / "source.png"
    image.save(source_copy)
    return paths, source_copy, image


def load_job(job: str | Path, project_root: Path | None = None) -> tuple[JobPaths, JobManifest]:
    paths = resolve_job(job, project_root)
    if not paths.manifest.exists():
        raise FileNotFoundError(f"manifest not found: {paths.manifest}")
    return paths, JobManifest.load(paths.manifest)


def copy_corrected_mask(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
