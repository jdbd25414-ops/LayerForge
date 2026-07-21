---
name: layerforge
description: Decompose one anime or illustrated character into editable, Spine-ready visible layers and a high-quality Photoshop mask-review PSD using one semantic planning pass followed by local SAM2 segmentation, risk-driven refinement, topology repair, QA, and optional local correction learning. Use for full-body or half-body character PNG/JPEG splitting, native Photoshop masks, corrected-mask import, or mask benchmarks. Do not use for occlusion reconstruction, AI inpainting, Live2D parameter modeling, multi-character scenes, or ordinary image generation.
---

# LayerForge

Turn one character illustration into an editable Spine-oriented mask-review PSD. Stop after the
visible source pixels are split and reviewed; never reconstruct pixels hidden in the source.

## Locate the project

Run from the repository containing `pyproject.toml`, `models/manifest.json`, and `.agents`:

```bash
uv run layerforge doctor
```

If dependencies or SAM2 are absent, run
`python .agents/skills/layerforge/scripts/bootstrap.py` and rerun `doctor --load-model`.

## Follow the review workflow

1. Analyze the source once:

   ```bash
   uv run layerforge analyze "/absolute/source.png" --job-id <id> [--profile <name>]
   ```

2. Inspect `analysis-grid.png` and `analysis-brief.json`, then create one character-specific
   `parts-plan.json`. This is the only LLM image-review pass. Use 20–35 semantic body and accessory
   layers, tight boxes, reliable positive points, sibling/background negatives, parent and
   occlusion references, and explicit component, hole, quality, and visibility settings. Use
   `visibility=not_visible` when no trustworthy source pixels exist. Never use generic props.

3. Run the remaining pipeline locally without per-layer LLM inspection:

   ```bash
   uv run layerforge build-review <id> "/absolute/parts-plan.json" \
     --quality balanced [--profile <name>]
   ```

   Keep `segment` and `checkpoint` only for diagnosis or resuming an old task. Preserve local
   candidate scoring, semantic constraints, risk-driven retries, Detailer, topology cleanup,
   grayscale soft edges, line-art preservation, and conditional QA.

4. Stop and show the latest contact sheet, review PSD, `mask-quality.json`, and problem heatmap:
   - Each formal layer contains the complete source image and a native Photoshop bitmap mask.
   - Select the mask thumbnail; paint white to reveal and black to hide. Never erase image pixels.
   - `REFERENCE/original` is below formal layers, visible by default at 25% opacity.
   - Preserve intermediate grayscale values on antialiased edges.
   - `QA/RISK-HIGHLIGHT` marks low-confidence parts and is hidden by default.
   - `UNASSIGNED` appears only for meaningful unresolved regions, never ordinary micro-specks.
   - Edit formal masks only; `import-masks` recomputes QA.

5. Import a user-edited PSD only after explicit confirmation. This snapshots the prior prediction:

   ```bash
   uv run layerforge import-masks <id> "/absolute/edited-review.psd"
   uv run layerforge approve <id> masks
   ```

6. Optionally learn aggregate correction behavior locally without retaining artwork:

   ```bash
   uv run layerforge learn <id> --profile local
   ```

   No profile data is uploaded. Local profiles live under ignored `profiles/local/`. For regression
   data containing matching `predicted/` and `corrected/` PNG names, run
   `layerforge benchmark <cases-dir>` and reject parameter changes when its quality gates fail.

7. Report the approved review PSD as the final artifact. Do not call ImageGen or continue into
   hidden-region reconstruction.

## Preserve invariants

- Preserve full canvas size and registration.
- Keep source RGB pixels unchanged; edit only native masks.
- Interpret left/right as the character's anatomical side.
- Prefer one clean useful component over uncertain fragments.
- Keep the default `balanced` preset unless the user requests another tradeoff.
- Keep user artwork and edited review PSDs outside cleanup or overwrite operations.

## Load references selectively

- Read `references/layer-taxonomy.md` when changing names, grouping, z-order, pivots, or granularity.
