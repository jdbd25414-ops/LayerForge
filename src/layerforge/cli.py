from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
import typer
from PIL import Image, ImageDraw, ImageFont
from psd_tools import PSDImage
from rich.console import Console
from rich.table import Table

from .benchmarking import benchmark_cases, save_benchmark
from .image_ops import (
    absorb_micro_unassigned,
    assign_confident_ownership,
    bbox_from_mask,
    compute_unassigned,
    estimate_subject_bbox,
    fill_small_mask_holes,
    filter_mask_components,
    make_contact_sheet,
    make_soft_review_mask,
    mask_topology,
    micro_hole_threshold,
    next_revision_path,
    preserve_line_art_edges,
    read_mask,
    read_mask_channel,
    read_rgba,
    refine_mask_with_grabcut,
    resolve_confident_unassigned_regions,
    save_mask,
    save_mask_channel,
    save_rgba,
    smooth_mask_preserving_edges,
    source_edge_support,
)
from .learning import (
    collect_correction_statistics,
    load_learning_profile,
    merge_learning_profile,
    save_learning_profile,
)
from .models import JobManifest, PartsPlan
from .psd import export_psd, extract_mask_channel_from_layer
from .quality import part_allowed_region, risk_priority, validate_part_graph
from .reference_profiles import (
    build_reference_profile,
    resolve_reference_profile,
    save_reference_profile,
)
from .sam2_backend import segment_image, verify_install
from .taxonomy import default_parts
from .workspace import create_job, find_project_root, load_job, slugify

app = typer.Typer(
    no_args_is_help=True,
    help="Local character decomposition into Spine-oriented Photoshop mask-review PSDs",
)
console = Console()


def rel(path: Path, root: Path) -> str:
    return str(path.resolve().relative_to(root.resolve()))


def abs_job(path: str, job_root: Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else job_root / candidate


def _render_plan_preview(
    image: Image.Image,
    subject_bbox: tuple[int, int, int, int],
    parts,
    output: Path,
    *,
    grid: bool,
) -> None:
    preview = image.copy()
    draw = ImageDraw.Draw(preview, "RGBA")
    font = ImageFont.load_default()
    if grid:
        for x in range(0, image.width, 128):
            draw.line((x, 0, x, image.height), fill=(255, 255, 255, 70), width=1)
            draw.text((x + 3, 3), str(x), fill=(255, 255, 255, 210), font=font)
        for y in range(0, image.height, 128):
            draw.line((0, y, image.width, y), fill=(255, 255, 255, 70), width=1)
            draw.text((3, y + 3), str(y), fill=(255, 255, 255, 210), font=font)
    draw.rectangle(subject_bbox, outline=(255, 0, 255, 255), width=3)
    for index, part in enumerate(parts):
        color = (*__import__("layerforge.image_ops", fromlist=["color_for_index"]).color_for_index(index), 220)
        draw.rectangle(part.prompt_box, outline=color, width=2)
        draw.text((part.prompt_box[0] + 2, part.prompt_box[1] + 2), part.name, fill=color, font=font)
        for point in [*part.positive_points, *part.negative_points]:
            radius = 5
            point_color = (0, 255, 0, 255) if point.label == 1 else (255, 0, 0, 255)
            draw.ellipse(
                (point.x - radius, point.y - radius, point.x + radius, point.y + radius),
                fill=point_color,
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    preview.save(output)


def _save_unassigned_highlight(source: np.ndarray, unassigned: np.ndarray, output: Path) -> None:
    highlight = source.copy()
    magenta = np.array([255, 0, 200], dtype=np.float32)
    highlight[..., :3][unassigned] = np.clip(
        highlight[..., :3][unassigned].astype(np.float32) * 0.25 + magenta * 0.75,
        0,
        255,
    ).astype(np.uint8)
    save_rgba(highlight, output)


def _recompute_unassigned(paths, manifest: JobManifest) -> np.ndarray:
    if not manifest.subject_mask:
        return np.zeros((manifest.height, manifest.width), dtype=bool)
    subject = read_mask(
        abs_job(manifest.subject_mask, paths.root), (manifest.width, manifest.height)
    )
    masks: dict[str, np.ndarray] = {}
    for part in manifest.parts:
        if part.corrected_mask:
            masks[part.id] = read_mask(
                abs_job(part.corrected_mask, paths.root),
                (manifest.width, manifest.height),
            )
    repaired, unassigned, _ = absorb_micro_unassigned(
        subject,
        masks,
        manifest.parts,
        max_area=micro_hole_threshold(manifest.width, manifest.height),
    )
    for part in manifest.parts:
        if part.id not in repaired or not part.corrected_mask:
            continue
        save_mask(repaired[part.id], abs_job(part.corrected_mask, paths.root))
        if part.review_mask:
            review_path = abs_job(part.review_mask, paths.root)
            channel = read_mask_channel(review_path, (manifest.width, manifest.height))
            added = repaired[part.id] & ~masks[part.id]
            channel[added] = 255
            save_mask_channel(channel, review_path)
    path = paths.masks_dir / "unassigned.png"
    save_mask(unassigned, path)
    manifest.unassigned_mask = rel(path, paths.root) if np.any(unassigned) else None
    return unassigned


def _snapshot_masks(paths, psd_path: Path) -> tuple[Path, str]:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    snapshot = paths.masks_dir / "snapshots" / stamp
    snapshot.mkdir(parents=True, exist_ok=False)
    shutil.copy2(paths.manifest, snapshot / "manifest.json")
    for mask_path in paths.masks_dir.glob("*.png"):
        shutil.copy2(mask_path, snapshot / mask_path.name)
    digest = hashlib.sha256(psd_path.read_bytes()).hexdigest()
    (snapshot / "source.txt").write_text(
        f"{psd_path.resolve()}\nsha256={digest}\n", encoding="utf-8"
    )
    return snapshot, digest


@app.command()
def doctor(
    load_model: Annotated[
        bool, typer.Option("--load-model", help="Load SAM2 and run a tiny smoke inference")
    ] = False,
) -> None:
    """Check the local runtime, model files, Node dependencies, and acceleration."""
    root = find_project_root()
    status = verify_install(root)
    status["node_modules"] = (root / "node_modules" / "ag-psd").exists()
    status["psd_writer"] = (root / "tools" / "export_psd.mjs").exists()
    if load_model and status["sam2_checkpoint"]:
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        from .models import PartSpec

        part = PartSpec(
            id="smoke",
            name="smoke",
            group="test",
            z_index=0,
            pivot=(32, 32),
            bbox=(8, 8, 56, 56),
            prompt_box=(8, 8, 56, 56),
        )
        result = segment_image(root, image, (4, 4, 60, 60), [part])
        status["model_loaded_on"] = result.device
        status["model_smoke_seconds"] = round(result.elapsed_seconds, 3)
    table = Table(title="LayerForge doctor")
    table.add_column("check")
    table.add_column("value")
    for key, value in status.items():
        table.add_row(key, str(value))
    console.print(table)
    if not status["sam2_checkpoint"] or not status["sam2_vendor"] or not status["node_modules"]:
        raise typer.Exit(1)


@app.command()
def analyze(
    image: Annotated[Path, typer.Argument(exists=True, dir_okay=False, resolve_path=True)],
    job_id: Annotated[str | None, typer.Option("--job-id")] = None,
    profile: Annotated[str | None, typer.Option("--profile")] = None,
) -> None:
    """Create a job and estimate a Spine-oriented part layout."""
    root = find_project_root()
    selected_id = slugify(job_id or image.stem)
    paths, source_copy, pil_image = create_job(image, selected_id, root)
    rgba = np.asarray(pil_image, dtype=np.uint8)
    bbox = estimate_subject_bbox(rgba)
    profile_path = resolve_reference_profile(root, profile)
    manifest = JobManifest(
        job_id=selected_id,
        source_image=str(image),
        source_copy=rel(source_copy, paths.root),
        width=pil_image.width,
        height=pil_image.height,
        subject_bbox=bbox,
        reference_profile=str(profile_path) if profile_path else None,
        parts=default_parts(bbox, pil_image.width, pil_image.height),
        notes=[
            "Part boxes are anatomy priors. Edit prompt boxes/points in manifest.json when needed."
        ],
    )
    manifest.save(paths.manifest)
    draft = PartsPlan(parts=manifest.parts, reference_profile=manifest.reference_profile)
    (paths.root / "parts-plan-template.json").write_text(
        draft.model_dump_json(indent=2), encoding="utf-8"
    )
    analysis_brief = {
        "schema_version": 1,
        "goal": "Create one character-specific 20-35 layer visible-pixel Spine plan",
        "subject_bbox": bbox,
        "required_fields": [
            "parent",
            "z_index",
            "quality_profile",
            "expected_components",
            "hole_policy",
            "positive_points",
            "negative_points",
            "visibility",
        ],
        "groups": ["head", "body", "arms", "legs", "accessories"],
        "rules": [
            "Use not_visible for planned parts with no reliable source pixels",
            "Use tight prompt boxes and at least one positive point for every visible part",
            "Declare occluded_by only when a visible foreground layer overlaps the part",
            "Split accessories by independent motion or z-depth, never with generic prop names",
        ],
    }
    (paths.root / "analysis-brief.json").write_text(
        json.dumps(analysis_brief, indent=2), encoding="utf-8"
    )
    _render_plan_preview(
        pil_image,
        bbox,
        manifest.parts,
        paths.previews_dir / "analysis.png",
        grid=False,
    )
    _render_plan_preview(
        pil_image,
        bbox,
        manifest.parts,
        paths.previews_dir / "analysis-grid.png",
        grid=True,
    )
    console.print(f"[green]Analyzed[/green] {paths.root}")
    console.print(f"Subject bbox: {bbox}; parts: {len(manifest.parts)}")


@app.command("apply-plan")
def apply_plan(
    job: str,
    plan_path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, resolve_path=True)],
    profile: Annotated[str | None, typer.Option("--profile")] = None,
) -> None:
    """Validate and apply a character-specific semantic part plan."""
    root = find_project_root()
    paths, manifest = load_job(job, root)
    plan = PartsPlan.model_validate_json(plan_path.read_text(encoding="utf-8"))
    ids = [part.id for part in plan.parts]
    names = [part.name for part in plan.parts]
    z_values = [part.z_index for part in plan.parts]
    if len(set(ids)) != len(ids) or len(set(names)) != len(names):
        raise typer.BadParameter("part ids and names must be unique")
    if len(set(z_values)) != len(z_values):
        raise typer.BadParameter("part z_index values must be unique")
    graph_errors = validate_part_graph(plan.parts)
    if graph_errors:
        raise typer.BadParameter("; ".join(graph_errors))
    forbidden = {"prop_back", "prop_front"} & set(ids)
    if forbidden:
        raise typer.BadParameter(
            "character-specific plans must replace generic prop_back/prop_front layers"
        )
    for part in plan.parts:
        x0, y0, x1, y1 = part.prompt_box
        if not (0 <= x0 < x1 <= manifest.width and 0 <= y0 < y1 <= manifest.height):
            raise typer.BadParameter(f"{part.id}: prompt_box is outside the canvas")
        for point in [*part.positive_points, *part.negative_points]:
            if not (0 <= point.x < manifest.width and 0 <= point.y < manifest.height):
                raise typer.BadParameter(f"{part.id}: prompt point is outside the canvas")

    clean_parts = []
    for part in plan.parts:
        clean_parts.append(
            part.model_copy(
                update={
                    "confidence": None,
                    "selected_candidate": None,
                    "segmentation_quality": None,
                    "segmentation_failure": None,
                    "segmentation_bbox": None,
                    "detailer_bbox": None,
                    "edge_quality": None,
                    "visible_mask": None,
                    "corrected_mask": None,
                    "visible_core_mask": None,
                    "review_mask": None,
                    "auto_overlap_mask": None,
                    "status": "not_visible" if part.visibility == "not_visible" else "pending",
                }
            )
        )
    saved_plan = paths.root / "parts-plan.json"
    profile_value = profile or plan.reference_profile or manifest.reference_profile
    profile_path = resolve_reference_profile(root, profile_value)
    validated = PartsPlan(
        parts=clean_parts,
        reference_profile=str(profile_path) if profile_path else None,
    )
    saved_plan.write_text(validated.model_dump_json(indent=2), encoding="utf-8")
    manifest.schema_version = 4
    manifest.plan_source = rel(saved_plan, paths.root)
    manifest.reference_profile = str(profile_path) if profile_path else None
    manifest.parts = clean_parts
    manifest.unassigned_mask = None
    manifest.mask_qa_report = None
    manifest.state = "analyzed"
    manifest.notes.append(f"Applied character-specific plan: {saved_plan.name}")
    manifest.save(paths.manifest)
    source = Image.open(abs_job(manifest.source_copy, paths.root)).convert("RGBA")
    _render_plan_preview(
        source,
        manifest.subject_bbox,
        manifest.parts,
        paths.previews_dir / "parts-plan-overlay.png",
        grid=True,
    )
    console.print(f"[green]Applied plan[/green]: {len(clean_parts)} parts")


@app.command("build-reference-profile")
def build_reference_profile_command(
    folder: Annotated[Path, typer.Argument(exists=True, file_okay=False, resolve_path=True)],
    name: Annotated[str, typer.Option("--name")],
    max_images: Annotated[
        int, typer.Option("--max-images", min=0, help="0 analyzes all PNG assets")
    ] = 0,
) -> None:
    """Build a local statistical profile without copying artwork or storing its path."""
    root = find_project_root()
    profile = build_reference_profile(folder, slugify(name), max_images=max_images)
    output = root / "profiles" / f"{slugify(name)}.json"
    save_reference_profile(profile, output)
    console.print(
        f"[green]Built reference profile[/green] {output} "
        f"from {profile['counts']['png_analyzed']} PNG assets"
    )


@app.command()
def segment(
    job: str,
    device: Annotated[str, typer.Option(help="auto, mps, or cpu")] = "auto",
    quality: Annotated[
        str, typer.Option("--quality", help="fast, balanced, or quality")
    ] = "balanced",
) -> None:
    """Run SAM2 using the manifest prompt boxes and points."""
    root = find_project_root()
    paths, manifest = load_job(job, root)
    source_path = abs_job(manifest.source_copy, paths.root)
    source = read_rgba(source_path)
    if quality not in {"fast", "balanced", "quality"}:
        raise typer.BadParameter("quality must be fast, balanced, or quality")
    manifest.quality_preset = quality  # type: ignore[assignment]
    learned_path = (
        Path(manifest.learned_profile)
        if manifest.learned_profile
        else root / "profiles" / "local" / "local.json"
    )
    learned_profile = load_learning_profile(learned_path) if learned_path.exists() else None
    result = segment_image(
        root,
        source[..., :3],
        manifest.subject_bbox,
        manifest.parts,
        device,
        quality,  # type: ignore[arg-type]
        learned_profile,
    )
    subject_seed = result.subject_mask.copy()
    for part in manifest.parts:
        if not result.failures[part.id]:
            subject_seed |= result.masks[part.id]
    subject_mask, subject_outline = preserve_line_art_edges(
        source,
        subject_seed,
        radius=3,
    )
    outline_repair = subject_outline.copy()
    line_preserved_masks: dict[str, np.ndarray] = {}
    candidate_dir = paths.masks_dir / "candidates"
    candidate_dir.mkdir(parents=True, exist_ok=True)
    for part in manifest.parts:
        part.confidence = result.scores[part.id]
        part.selected_candidate = result.selected_candidates[part.id]
        part.segmentation_quality = result.qualities[part.id]
        part.segmentation_failure = result.failures[part.id]
        segmentation_bbox = result.qualities[part.id].get("segmentation_bbox")
        detailer_bbox = result.qualities[part.id].get("detailer_bbox")
        part.segmentation_bbox = tuple(segmentation_bbox) if segmentation_bbox else None
        part.detailer_bbox = tuple(detailer_bbox) if detailer_bbox else None
        part.edge_quality = result.qualities[part.id].get("edge_quality")
        for index, candidate in enumerate(result.candidates[part.id]):
            save_mask(candidate, candidate_dir / f"{part.id}-c{index}.png")
        save_mask(
            result.candidates[part.id][result.selected_candidates[part.id]],
            candidate_dir / f"{part.id}-selected.png",
        )
        np.savez_compressed(
            candidate_dir / f"{part.id}-logits.npz",
            logits=result.candidate_logits[part.id],
        )
        if part.visibility == "not_visible":
            part.status = "not_visible"
            line_preserved_masks[part.id] = np.zeros_like(subject_mask)
            continue
        if not np.any(result.masks[part.id]):
            line_preserved_masks[part.id] = np.zeros_like(subject_mask)
            continue
        contour_refined = refine_mask_with_grabcut(
            source,
            result.masks[part.id],
            part.segmentation_bbox or bbox_from_mask(result.masks[part.id], part),
        )
        semantic_region = part_allowed_region(part, manifest.parts, subject_mask.shape)
        contour_refined &= semantic_region
        refined, recovered = preserve_line_art_edges(
            source,
            contour_refined,
            radius=3,
            allowed_mask=subject_mask & semantic_region,
        )
        line_preserved_masks[part.id] = refined & subject_mask
        outline_repair |= recovered
    edges = source_edge_support(source)
    owned_masks, unassigned, owner_map = assign_confident_ownership(
        subject_mask,
        line_preserved_masks,
        result.logits,
        manifest.parts,
        edges,
        source_rgb=source,
    )
    del owner_map
    canvas_area = manifest.width * manifest.height
    min_component_area = max(24, round(canvas_area * 0.00002))
    max_hole_area = micro_hole_threshold(manifest.width, manifest.height)
    postprocessed: dict[str, np.ndarray] = {}
    for part in manifest.parts:
        current = owned_masks[part.id]
        if not np.any(current):
            postprocessed[part.id] = np.zeros_like(subject_mask)
            continue
        other_union = np.zeros_like(subject_mask)
        for other_id, other_mask in owned_masks.items():
            if other_id != part.id:
                other_union |= other_mask
        cleaned, _ = filter_mask_components(current, part, min_component_area)
        smoothed = smooth_mask_preserving_edges(cleaned, edges | other_union, sigma=0.8)
        smoothed &= subject_mask
        if np.count_nonzero(smoothed) < min_component_area:
            smoothed[:] = False
        postprocessed[part.id] = smoothed
    owned_masks = postprocessed

    # Recover a part that lost every pixel to overlap by subtracting only its
    # declared foreground occluders. This uses semantic z-order evidence rather
    # than assigning an arbitrary nearby region.
    for part in sorted(manifest.parts, key=lambda item: item.z_index, reverse=True):
        if (
            np.any(owned_masks[part.id])
            or part.segmentation_failure
            or part.visibility == "not_visible"
        ):
            continue
        declared_front = np.zeros_like(subject_mask)
        for front_id in part.occluded_by:
            declared_front |= line_preserved_masks.get(front_id, np.zeros_like(subject_mask))
        proposed = line_preserved_masks[part.id] & ~declared_front & subject_mask
        proposed, _ = filter_mask_components(proposed, part, min_component_area)
        if np.count_nonzero(proposed) < min_component_area:
            selected_pixels = int(np.count_nonzero(line_preserved_masks[part.id]))
            covered_pixels = int(
                np.count_nonzero(line_preserved_masks[part.id] & declared_front)
            )
            fully_occluded = bool(
                part.occluded_by
                and selected_pixels > 0
                and covered_pixels / selected_pixels >= 0.95
            )
            if fully_occluded:
                if part.segmentation_quality is None:
                    part.segmentation_quality = {}
                part.segmentation_quality["fully_occluded"] = True
                part.segmentation_failure = None
            else:
                part.segmentation_failure = "insufficient_visible_ownership"
            continue
        for other_id in owned_masks:
            if other_id != part.id:
                owned_masks[other_id] &= ~proposed
        owned_masks[part.id] = proposed

    owned_masks, unassigned, resolved_pixels = resolve_confident_unassigned_regions(
        subject_mask,
        owned_masks,
        manifest.parts,
        result.logits,
    )
    owned_masks, unassigned, absorbed_pixels = absorb_micro_unassigned(
        subject_mask,
        owned_masks,
        manifest.parts,
        max_area=max_hole_area,
        logits=result.logits,
    )

    review_binary: dict[str, np.ndarray] = {}
    overlap_masks: dict[str, np.ndarray] = {}
    review_channels: dict[str, np.ndarray] = {}
    for part in manifest.parts:
        core = owned_masks[part.id]
        other_union = np.zeros_like(subject_mask)
        for other_id, other_mask in owned_masks.items():
            if other_id != part.id:
                other_union |= other_mask
        if part.hole_policy == "fill_micro" and np.any(core):
            _, changed = fill_small_mask_holes(
                core,
                np.zeros_like(core),
                max_hole_area,
            )
        else:
            changed = np.zeros_like(core)
        overlap = changed & other_union
        core |= changed & ~other_union
        owned_masks[part.id] = core
        overlap_masks[part.id] = overlap
        review_binary[part.id] = core | overlap
        review_channels[part.id] = make_soft_review_mask(
            source,
            review_binary[part.id],
            logits=result.logits.get(part.id),
            allowed_mask=subject_mask,
        )

    owned_union = np.zeros_like(subject_mask)
    for mask in owned_masks.values():
        owned_union |= mask
    unassigned = compute_unassigned(subject_mask, owned_masks.values())
    selected_union = np.zeros_like(subject_mask)
    for mask in line_preserved_masks.values():
        selected_union |= mask
    ownership_changes = (selected_union ^ owned_union) & subject_mask
    subject_path = paths.masks_dir / "subject.png"
    save_mask(subject_mask, subject_path)
    coverage_path = paths.masks_dir / "coverage-repair.png"
    save_mask(ownership_changes, coverage_path)
    outline_path = paths.masks_dir / "line-art-repair.png"
    save_mask(outline_repair, outline_path)
    unassigned_path = paths.masks_dir / "unassigned.png"
    save_mask(unassigned, unassigned_path)
    save_mask(unassigned, paths.masks_dir / "coverage-unassigned.png")
    highlight_path = paths.previews_dir / "unassigned-highlight.png"
    _save_unassigned_highlight(source, unassigned, highlight_path)
    manifest.subject_mask = rel(subject_path, paths.root)
    subject_pixels_early = max(int(np.count_nonzero(subject_mask)), 1)
    component_count, _, component_stats, _ = cv2.connectedComponentsWithStats(
        unassigned.astype(np.uint8), 8
    )
    largest_unassigned = (
        int(component_stats[1:, cv2.CC_STAT_AREA].max()) if component_count > 1 else 0
    )
    meaningful_unassigned = bool(
        largest_unassigned > max_hole_area
        and np.count_nonzero(unassigned) / subject_pixels_early >= 0.001
    )
    manifest.unassigned_mask = rel(unassigned_path, paths.root) if meaningful_unassigned else None
    manifest.device = result.device  # type: ignore[assignment]
    part_reports: list[dict[str, object]] = []
    for part in manifest.parts:
        mask_path = paths.masks_dir / f"{part.id}.png"
        review_path = paths.masks_dir / f"{part.id}-review.png"
        overlap_path = paths.masks_dir / f"{part.id}-auto-overlap.png"
        final_mask = owned_masks[part.id]
        save_mask(final_mask, mask_path)
        save_mask_channel(review_channels[part.id], review_path)
        save_mask(overlap_masks[part.id], overlap_path)
        part.visible_mask = rel(mask_path, paths.root)
        part.corrected_mask = rel(mask_path, paths.root)
        part.visible_core_mask = rel(mask_path, paths.root)
        part.review_mask = rel(review_path, paths.root)
        part.auto_overlap_mask = rel(overlap_path, paths.root)
        if part.visibility == "not_visible":
            part.status = "not_visible"
        elif part.segmentation_failure:
            part.status = "manual_required"
        else:
            part.status = "segmented"
        selected_pixels = max(int(np.count_nonzero(line_preserved_masks[part.id])), 1)
        ownership_ratio = int(np.count_nonzero(final_mask)) / selected_pixels
        if part.segmentation_quality is None:
            part.segmentation_quality = {}
        part.segmentation_quality["ownership_ratio"] = ownership_ratio
        part.segmentation_quality["final_topology"] = mask_topology(final_mask)
        part.segmentation_quality["absorbed_micro_pixels"] = absorbed_pixels[part.id]
        part.segmentation_quality["resolved_confident_pixels"] = resolved_pixels[part.id]
        part.segmentation_quality["auto_overlap_pixels"] = int(
            np.count_nonzero(overlap_masks[part.id])
        )
        edge_values = review_channels[part.id]
        part.segmentation_quality["soft_edge_pixels"] = int(
            np.count_nonzero((edge_values > 0) & (edge_values < 255))
        )
        part_reports.append(
            {
                "id": part.id,
                "name": part.name,
                "selected_candidate": part.selected_candidate,
                "failure": part.segmentation_failure,
                "metrics": part.segmentation_quality,
                "final_pixels": int(np.count_nonzero(final_mask)),
            }
        )
    manifest.state = "segmented"
    manifest.notes.append(f"SAM2 completed on {result.device} in {result.elapsed_seconds:.2f}s")
    subject_pixels = max(int(np.count_nonzero(subject_mask)), 1)
    unassigned_pixels = int(np.count_nonzero(unassigned))
    unassigned_ratio = unassigned_pixels / subject_pixels
    outer_band = edges & subject_mask & (
        (cv2.dilate(subject_mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        ^ (cv2.erode(subject_mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    )
    covered = owned_union
    line_retention = float(
        np.count_nonzero(outer_band & covered) / max(np.count_nonzero(outer_band), 1)
    )
    risk_parts = sorted(
        [part for part in manifest.parts if part.status == "manual_required"],
        key=risk_priority,
        reverse=True,
    )
    qa_report = {
        "schema_version": 2,
        "job_id": manifest.job_id,
        "summary": {
            "subject_pixels": subject_pixels,
            "assigned_pixels": int(np.count_nonzero(owned_union)),
            "unassigned_pixels": unassigned_pixels,
            "unassigned_ratio": unassigned_ratio,
            "micro_hole_threshold": max_hole_area,
            "absorbed_micro_pixels": int(sum(absorbed_pixels.values())),
            "resolved_confident_pixels": int(sum(resolved_pixels.values())),
            "qa_group_required": meaningful_unassigned,
            "ownership_change_pixels": int(np.count_nonzero(ownership_changes)),
            "line_art_repair_pixels": int(np.count_nonzero(outline_repair)),
            "outer_line_retention": line_retention,
            "failed_parts": [part.id for part in manifest.parts if part.segmentation_failure],
            "quality_preset": quality,
            "review_required": [part.id for part in risk_parts],
            "elapsed_seconds": result.elapsed_seconds,
            "mps_runtime_under_10_minutes": result.device != "mps"
            or result.elapsed_seconds <= 600,
        },
        "parts": part_reports,
        "recommended_review_order": [
            {
                "id": part.id,
                "name": part.name,
                "reason": part.segmentation_failure,
            }
            for part in risk_parts
        ],
    }
    qa_path = paths.reports_dir / "mask-quality.json"
    qa_path.write_text(json.dumps(qa_report, indent=2), encoding="utf-8")
    manifest.mask_qa_report = rel(qa_path, paths.root)
    heatmap = source.copy()
    heatmap[..., :3] = (heatmap[..., :3].astype(np.float32) * 0.35).astype(np.uint8)
    heatmap[..., :3][unassigned] = (255, 0, 200)
    save_rgba(heatmap, paths.reports_dir / "mask-problems.png")
    risk_mask = unassigned.copy()
    for part in risk_parts:
        risk_mask |= review_binary.get(part.id, np.zeros_like(subject_mask))
    risk_highlight = source.copy()
    risk_highlight[..., :3] = (risk_highlight[..., :3].astype(np.float32) * 0.35).astype(
        np.uint8
    )
    risk_highlight[..., :3][risk_mask] = (255, 32, 32)
    save_rgba(risk_highlight, paths.previews_dir / "risk-highlight.png")
    save_mask(risk_mask, paths.masks_dir / "risk.png")
    manifest.notes.append(
        f"Topology repair absorbed {sum(absorbed_pixels.values())} micro pixels; "
        f"meaningful UNASSIGNED={unassigned_pixels} ({unassigned_ratio:.2%})"
    )
    manifest.notes.append(
        f"Line-art preservation recovered {int(np.count_nonzero(outline_repair))} edge pixels"
    )
    manifest.save(paths.manifest)
    console.print(
        f"[green]Segmented[/green] {len(manifest.parts)} parts on {result.device} in {result.elapsed_seconds:.2f}s"
    )
    if meaningful_unassigned:
        console.print(
            f"[yellow]Meaningful UNASSIGNED is {unassigned_ratio:.2%}; "
            "the checkpoint will add a hidden QA group[/yellow]"
        )


@app.command()
def checkpoint(
    job: str,
    stage: Annotated[str, typer.Argument(help="masks")],
) -> None:
    """Render a review contact sheet and PSD, then stop for user approval."""
    root = find_project_root()
    paths, manifest = load_job(job, root)
    source_path = abs_job(manifest.source_copy, paths.root)
    source = read_rgba(source_path)
    if stage == "masks":
        entries: list[tuple[str, np.ndarray]] = []
        layers: list[dict[str, object]] = []
        for part in manifest.parts:
            mask_reference = part.review_mask or part.corrected_mask
            if not mask_reference or part.visibility == "not_visible":
                continue
            channel = read_mask_channel(
                abs_job(mask_reference, paths.root), (manifest.width, manifest.height)
            )
            entries.append(
                (
                    f"{'[RISK] ' if part.status == 'manual_required' else ''}"
                    f"{part.name}  score={part.confidence or 0:.3f}",
                    channel > 0,
                )
            )
            layers.append(
                {
                    "name": part.name,
                    "group": part.group,
                    "z_index": part.z_index,
                    "source_path": str(source_path),
                    "mask_path": str(abs_job(mask_reference, paths.root)),
                }
            )
        risk_path = paths.masks_dir / "risk.png"
        risk_highlight_path = paths.previews_dir / "risk-highlight.png"
        if risk_path.exists() and np.any(
            read_mask(risk_path, (manifest.width, manifest.height))
        ):
            layers.append(
                {
                    "name": "RISK-HIGHLIGHT",
                    "group": "QA",
                    "z_index": 10002,
                    "source_path": str(risk_highlight_path),
                    "mask_path": str(risk_path),
                    "hidden": True,
                    "group_hidden": True,
                }
            )
        if manifest.unassigned_mask:
            unassigned_path = abs_job(manifest.unassigned_mask, paths.root)
            unassigned = read_mask(unassigned_path, (manifest.width, manifest.height))
            entries.append(
                (
                    f"QA / UNASSIGNED  {np.count_nonzero(unassigned) / max(np.count_nonzero(read_mask(abs_job(manifest.subject_mask, paths.root))), 1):.2%}",
                    unassigned,
                )
            )
            layers.append(
                {
                    "name": "UNASSIGNED",
                    "group": "QA",
                    "z_index": 10000,
                    "source_path": str(source_path),
                    "mask_path": str(unassigned_path),
                    "group_hidden": True,
                }
            )
            highlight_path = paths.previews_dir / "unassigned-highlight.png"
            if highlight_path.exists():
                layers.append(
                    {
                        "name": "UNASSIGNED-HIGHLIGHT",
                        "group": "QA",
                        "z_index": 10001,
                        "source_path": str(highlight_path),
                        "mask_path": str(unassigned_path),
                        "hidden": True,
                        "group_hidden": True,
                    }
                )
        coverage_path = paths.masks_dir / "coverage-repair.png"
        if coverage_path.exists():
            entries.append(
                (
                    "OWNERSHIP CHANGES - candidate to final",
                    read_mask(coverage_path, (manifest.width, manifest.height)),
                )
            )
        outline_path = paths.masks_dir / "line-art-repair.png"
        if outline_path.exists():
            entries.append(
                (
                    "LINE-ART REPAIR - recovered source edges",
                    read_mask(outline_path, (manifest.width, manifest.height)),
                )
            )
        contact_path = next_revision_path(paths.previews_dir / "masks-contact-sheet.png")
        psd_path = next_revision_path(paths.previews_dir / "masks-review.psd")
        make_contact_sheet(source, entries, contact_path)
        export_psd(
            root,
            manifest.width,
            manifest.height,
            layers,
            psd_path,
            reference_path=source_path,
            composite_path=source_path,
        )
        manifest.state = "awaiting_mask_approval"
        manifest.notes.append(f"Mask checkpoint: {psd_path.name}, {contact_path.name}")
        manifest.save(paths.manifest)
        console.print(f"[yellow]Awaiting mask approval[/yellow]: {psd_path}")
        console.print(f"Contact sheet: {contact_path}")
        return
    raise typer.BadParameter("stage must be masks")


@app.command("import-masks")
def import_masks(
    job: str,
    psd_path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, resolve_path=True)],
) -> None:
    """Import native Photoshop masks, with baked alpha as a legacy fallback."""
    root = find_project_root()
    paths, manifest = load_job(job, root)
    psd = PSDImage.open(psd_path)
    if (psd.width, psd.height) != (manifest.width, manifest.height):
        raise typer.BadParameter(
            f"PSD canvas must be {manifest.width}x{manifest.height}, got {psd.width}x{psd.height}"
        )
    layers = {layer.name: layer for layer in psd.descendants() if not layer.is_group()}
    snapshot, digest = _snapshot_masks(paths, psd_path)
    imported = 0
    for part in manifest.parts:
        layer = layers.get(part.name)
        if layer is None:
            continue
        channel = extract_mask_channel_from_layer(layer, manifest.width, manifest.height)
        if channel is None:
            continue
        mask_path = paths.masks_dir / f"{part.id}.png"
        review_path = paths.masks_dir / f"{part.id}-review.png"
        overlap = (
            read_mask(
                abs_job(part.auto_overlap_mask, paths.root),
                (manifest.width, manifest.height),
            )
            if part.auto_overlap_mask
            else np.zeros(channel.shape, dtype=bool)
        )
        core = (channel >= 128) & ~overlap
        save_mask(core, mask_path)
        save_mask_channel(channel, review_path)
        part.corrected_mask = rel(mask_path, paths.root)
        part.visible_core_mask = rel(mask_path, paths.root)
        part.review_mask = rel(review_path, paths.root)
        imported += 1
    if imported == 0:
        raise typer.BadParameter("no PSD layer names matched the job part names")
    unassigned = _recompute_unassigned(paths, manifest)
    _save_unassigned_highlight(
        read_rgba(abs_job(manifest.source_copy, paths.root)),
        unassigned,
        paths.previews_dir / "unassigned-highlight.png",
    )
    manifest.notes.append(f"Imported {imported} corrected masks from {psd_path}")
    manifest.notes.append(f"Pre-import snapshot: {snapshot}")
    manifest.notes.append(
        f"Recomputed UNASSIGNED after import: {int(np.count_nonzero(unassigned))} pixels"
    )
    manifest.mask_review_source = str(psd_path)
    manifest.mask_review_sha256 = digest
    manifest.last_import_snapshot = str(snapshot)
    manifest.schema_version = 4
    manifest.save(paths.manifest)
    console.print(f"[green]Imported[/green] {imported} corrected masks from {psd_path}")


@app.command()
def approve(
    job: str, stage: Annotated[str, typer.Argument(help="masks")]
) -> None:
    """Record an explicit user approval and unlock the next stage."""
    root = find_project_root()
    paths, manifest = load_job(job, root)
    if stage == "masks":
        if manifest.state != "awaiting_mask_approval":
            raise typer.BadParameter(
                f"mask checkpoint is not awaiting approval (state={manifest.state})"
            )
        manifest.state = "masks_approved"
    else:
        raise typer.BadParameter("stage must be masks")
    manifest.save(paths.manifest)
    console.print(f"[green]Approved[/green] {stage}")


@app.command("build-review")
def build_review(
    job: str,
    plan_path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, resolve_path=True)],
    quality: Annotated[
        str, typer.Option("--quality", help="fast, balanced, or quality")
    ] = "balanced",
    device: Annotated[str, typer.Option(help="auto, mps, or cpu")] = "auto",
    profile: Annotated[str | None, typer.Option("--profile")] = None,
) -> None:
    """Apply one semantic plan and build the final local mask-review package."""
    plan = PartsPlan.model_validate_json(plan_path.read_text(encoding="utf-8"))
    if not 20 <= len(plan.parts) <= 35:
        raise typer.BadParameter("build-review requires a standard 20-35 part semantic plan")
    apply_plan(job, plan_path, profile)
    segment(job, device, quality)
    checkpoint(job, "masks")


@app.command()
def learn(
    job: str,
    profile: Annotated[str, typer.Option("--profile")] = "local",
) -> None:
    """Learn aggregate correction statistics locally from an imported review PSD."""
    root = find_project_root()
    paths, manifest = load_job(job, root)
    if not manifest.last_import_snapshot:
        raise typer.BadParameter("import a corrected review PSD before learning")
    snapshot = Path(manifest.last_import_snapshot)
    if not snapshot.exists():
        raise typer.BadParameter(f"pre-import snapshot is missing: {snapshot}")
    update = collect_correction_statistics(manifest, paths.root, snapshot)
    if not update["classes"]:
        raise typer.BadParameter("snapshot contains no comparable review masks")
    output = root / "profiles" / "local" / f"{slugify(profile)}.json"
    merged = merge_learning_profile(load_learning_profile(output), update)
    save_learning_profile(merged, output)
    manifest.learned_profile = str(output)
    manifest.notes.append(
        f"Learned local correction statistics for {sum(v['samples'] for v in update['classes'].values())} parts"
    )
    manifest.save(paths.manifest)
    console.print(f"[green]Updated local learning profile[/green]: {output}")


@app.command()
def benchmark(
    cases_dir: Annotated[Path, typer.Argument(exists=True, file_okay=False, resolve_path=True)],
    output: Annotated[Path | None, typer.Option("--output", dir_okay=False)] = None,
) -> None:
    """Compare predicted and corrected PNG masks in a regression case directory."""
    report = benchmark_cases(cases_dir)
    destination = output or cases_dir / "benchmark-report.json"
    save_benchmark(report, destination)
    summary = report["summary"]
    console.print(
        f"[{'green' if summary['passed'] else 'yellow'}]Benchmark[/]: "
        f"parts={summary['parts']} IoU={summary['mean_iou']:.3f} "
        f"boundary-F1={summary['mean_boundary_f1']:.3f} edge-p95={summary['edge_p95']:.2f}px"
    )
    if not summary["parts"]:
        raise typer.Exit(2)
    if not summary["passed"]:
        raise typer.Exit(1)


@app.command("model-info")
def model_info() -> None:
    """Print pinned model metadata and calculated checksums."""
    root = find_project_root()
    manifest_path = root / "models" / "manifest.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    for item in data["models"].values():
        path = root / "models" / item["filename"]
        if path.exists():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            console.print(f"{path}: {path.stat().st_size} bytes sha256={digest}")
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(root / "vendor" / "sam2"), "rev-parse", "HEAD"], text=True
        ).strip()
        console.print(f"SAM2 commit: {commit}")
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass


if __name__ == "__main__":
    app()
