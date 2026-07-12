#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


def run(args: list[str], root: Path, env: dict[str, str] | None = None) -> None:
    print("+", " ".join(args), flush=True)
    subprocess.run(args, cwd=root, env=env, check=True)


def download(url: str, output: Path) -> None:
    if output.exists() and output.stat().st_size > 100_000_000:
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".part")
    print(f"Downloading {url} -> {output}", flush=True)
    subprocess.run(
        [
            "curl",
            "--fail",
            "--location",
            "--retry",
            "5",
            "--retry-all-errors",
            "--continue-at",
            "-",
            "--output",
            str(temporary),
            url,
        ],
        check=True,
    )
    temporary.replace(output)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    root = Path(__file__).resolve().parents[4]
    manifest_path = root / "models" / "manifest.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    network_env = os.environ.copy()
    network_env.setdefault("UV_HTTP_TIMEOUT", "300")
    network_env.setdefault("UV_HTTP_RETRIES", "10")
    network_env.setdefault("UV_CONCURRENT_DOWNLOADS", "4")
    network_env.setdefault("UV_DEFAULT_INDEX", "https://pypi.tuna.tsinghua.edu.cn/simple")
    network_env["SAM2_BUILD_CUDA"] = "0"

    run(["uv", "python", "install", "3.12"], root, network_env)
    vendor = root / "vendor" / "sam2"
    if not (vendor / ".git").exists():
        vendor.parent.mkdir(parents=True, exist_ok=True)
        run(
            ["git", "clone", "--depth", "1", data["vendor"]["sam2"]["repository"], str(vendor)],
            root,
        )
    pinned_commit = data["vendor"]["sam2"].get("commit")
    if pinned_commit:
        run(["git", "-C", str(vendor), "checkout", pinned_commit], root)
    commit = subprocess.check_output(
        ["git", "-C", str(vendor), "rev-parse", "HEAD"], text=True
    ).strip()
    data["vendor"]["sam2"]["commit"] = commit

    python = root / ".venv" / "bin" / "python"
    if not python.exists():
        run(["uv", "venv", "--python", "3.12"], root, network_env)

    # The official PyTorch CDN is substantially more reliable for the macOS wheels.
    run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(python),
            "torch==2.7.1",
            "torchvision==0.22.1",
            "--no-deps",
            "--index-url",
            "https://download.pytorch.org/whl/cpu",
        ],
        root,
        network_env,
    )
    run(["uv", "sync", "--dev", "--python", str(python)], root, network_env)
    run(["npm", "install"], root, network_env)

    for model in data["models"].values():
        output = root / "models" / model["filename"]
        download(model["url"], output)
        model["size_bytes"] = output.stat().st_size
        model["sha256"] = sha256(output)
    manifest_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("LayerForge bootstrap complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
