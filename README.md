# LayerForge

LayerForge is a repository-level Codex skill and local CLI for turning one anime-style character
illustration into a Spine-oriented Photoshop mask-review PSD.

It focuses on visible-layer decomposition only: character-specific planning, SAM2 segmentation,
soft antialiased masks, topology cleanup, QA, and Photoshop mask round-tripping. It intentionally
does not perform hidden-region reconstruction or AI inpainting.

## Setup

Requirements: macOS or Linux, Python 3.12, Node.js, `uv`, and about 10 GB of free space.

```bash
python .agents/skills/layerforge/scripts/bootstrap.py
uv run layerforge doctor --load-model
```

The bootstrap script installs dependencies, checks out the pinned SAM2 source, and downloads the
model declared in `models/manifest.json`. Model weights, vendor sources, virtual environments, and
job files remain local and are ignored by Git.

## Workflow

```bash
uv run layerforge analyze character.png --job-id character
uv run layerforge apply-plan character work/jobs/character/parts-plan.json
uv run layerforge segment character
uv run layerforge checkpoint character masks
```

Review the PSD in Photoshop by editing native layer masks. Formal layers retain full source pixels;
`REFERENCE/original` is visible at 25% opacity and `QA` is hidden unless needed.

After manual correction:

```bash
uv run layerforge import-masks character work/jobs/character/previews/edited-review.psd
uv run layerforge approve character masks
```

The approved review PSD is the final artifact. See `.agents/skills/layerforge/SKILL.md` for the
Codex workflow and review invariants.
