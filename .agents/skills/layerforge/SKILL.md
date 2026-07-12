---
name: layerforge
description: Semi-automatically decompose a single anime or illustrated character image into editable, Spine-ready visible layers and a Photoshop mask-review PSD. Use when Codex needs to analyze a full-body or half-body character PNG/JPEG, create a character-specific layer plan, segment body parts with SAM2, preserve antialiased line art, prepare native Photoshop masks, import corrected masks, or report mask QA. Do not use for occlusion reconstruction, AI inpainting, Live2D parameter modeling, multi-character scenes, or ordinary image generation.
---

# LayerForge

Turn one character illustration into an editable Spine-oriented mask-review PSD. Stop after the
visible source pixels are split and reviewed; do not reconstruct pixels hidden in the source.

## Locate the project

Run from the repository containing `pyproject.toml`, `models/manifest.json`, and
`.agents/skills/layerforge`:

```bash
uv run layerforge doctor
```

If dependencies or SAM2 are absent, run
`python .agents/skills/layerforge/scripts/bootstrap.py` and rerun `doctor --load-model`.

## Follow the review workflow

1. Analyze the source:

   ```bash
   uv run layerforge analyze "/absolute/source.png" --job-id <id> [--profile <name>]
   ```

2. Inspect `analysis-grid.png`, then create a character-specific `parts-plan.json`. Use semantic
   part and accessory names, tight boxes, multiple reliable positive points, sibling/background
   negative points, and explicit component/quality settings. Never use generic prop placeholders.

   ```bash
   uv run layerforge apply-plan <id> "/absolute/parts-plan.json" [--profile <name>]
   ```

3. Segment and create the review package:

   ```bash
   uv run layerforge segment <id>
   uv run layerforge checkpoint <id> masks
   ```

   Keep multi-candidate SAM scoring, tight-box refinement, the local Detailer, topology cleanup,
   grayscale soft edges, line-art preservation, and conditional hidden QA enabled.

4. Stop and show the user the latest contact sheet, review PSD, `mask-quality.json`, and problem
   heatmap. Explain:
   - Each formal layer contains the complete source image and a native Photoshop bitmap mask.
   - Select the mask thumbnail; paint white to reveal and black to hide. Never erase image pixels.
   - `REFERENCE/original` is below formal layers, visible by default at 25% opacity.
   - Preserve intermediate grayscale values on antialiased edges.
   - `QA` appears only for meaningful unresolved regions and is hidden by default.
   - Edit formal masks only; `import-masks` recomputes QA.

5. Import a user-edited PSD only after explicit confirmation. The command snapshots the previous
   manifest and masks before changing the job:

   ```bash
   uv run layerforge import-masks <id> "/absolute/edited-review.psd"
   uv run layerforge approve <id> masks
   ```

6. Report the approved review PSD as the final LayerForge artifact. Do not call ImageGen or
   continue into hidden-region reconstruction.

## Preserve invariants

- Preserve full canvas size and registration.
- Keep source RGB pixels unchanged; edit only native masks.
- Interpret left/right as the character's anatomical side.
- Prefer one clean useful component over uncertain fragments.
- Keep user artwork and edited review PSDs outside cleanup or overwrite operations.

## Load references selectively

- Read `references/layer-taxonomy.md` when changing part names, grouping, z-order, or pivots.
