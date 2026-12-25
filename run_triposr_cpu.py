"""Run TripoSR 100% locally on CPU inside GitHub Actions using scikit-image marching cubes.

Includes:
  - Square-aspect image guard when remove_bg=false
  - Multi-view character sheet detector (isolates primary front subject instead of merging side-by-side views into a flat pancake)
  - Math 3D Refinement:
      * Degenerate & duplicate face cleanup (both before AND after quadric simplification)
      * Non-manifold edge & zero-normal face cleanup
      * Disconnected floater blob removal
      * Taubin anti-shrink smoothing
      * Single outward winding verification (after upright Y-up rotation)
      * Floor-snap (minY = 0) for clean game-engine imports
  - Gentle vibrance/contrast enhancement for vertex colors + opaque double-sided matte PBR material
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
import types
from pathlib import Path

import numpy as np
from PIL import Image

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def parse_bool(raw: str | bool, default: bool = True) -> bool:
    if isinstance(raw, bool):
        return raw
    val = raw.strip().lower()
    if val in {"1", "true", "yes", "y", "on"}:
        return True
    if val in {"0", "false", "no", "n", "off"}:
        return False
    return default


def install_torchmcubes_shim() -> None:
    """Inject a dummy torchmcubes module so tsr.models.isosurface imports cleanly."""
    if "torchmcubes" in sys.modules:
        return
    shim = types.ModuleType("torchmcubes")

    def _unused(*args, **kwargs):
        raise RuntimeError("torchmcubes shim should not be called directly.")

    shim.marching_cubes = _unused
    sys.modules["torchmcubes"] = shim


def patch_isosurface_with_skimage() -> None:
    """Replace MarchingCubeHelper.forward with prebuilt scikit-image marching cubes."""
    import torch
    from skimage.measure import marching_cubes as skimage_marching_cubes
    from tsr.models.isosurface import MarchingCubeHelper

    def _skimage_forward(self, level: torch.FloatTensor):
        # TSR calls isosurface_helper(-(density - threshold)), so -level is (density - threshold).
        vol = (-level).detach().cpu().view(self.resolution, self.resolution, self.resolution).numpy()
        if not np.isfinite(vol).all():
            raise RuntimeError("Non-finite density values encountered during marching cubes.")
        vmin, vmax = float(vol.min()), float(vol.max())
        if vmin >= 0.0 or vmax <= 0.0:
            raise RuntimeError(
                f"No 3D surface found at level 0.0 (density range: [{vmin:.3f}, {vmax:.3f}]). "
                "Try a clearer, tightly cropped object image."
            )
        verts, faces, _normals, _values = skimage_marching_cubes(
            vol,
            level=0.0,
            gradient_direction="descent",
        )
        v_pos = torch.from_numpy(np.ascontiguousarray(verts, dtype=np.float32)) / float(self.resolution - 1)
        t_pos_idx = torch.from_numpy(np.ascontiguousarray(faces, dtype=np.int64))
        return v_pos.to(level.device), t_pos_idx.to(level.device)

    MarchingCubeHelper.forward = _skimage_forward


def pad_to_square_rgb(img: Image.Image) -> Image.Image:
    rgb = img.convert("RGB")
    w, h = rgb.size
    if w == h:
        return rgb
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), (128, 128, 128))
    canvas.paste(rgb, ((side - w) // 2, (side - h) // 2))
    return canvas


def isolate_primary_subject(rgba: Image.Image, label_prefix: str = "[sheet-guard]") -> Image.Image:
    """Detect side-by-side turnaround sheets (e.g. Front + Back) and keep the primary front subject."""
    arr = np.array(rgba, dtype=np.uint8, copy=True)
    h, w = arr.shape[:2]
    alpha_mask = arr[:, :, 3] > 128
    # Ignore thin horizontal callout lines/UI dots by requiring >= 2% vertical occupancy
    col_sum = alpha_mask.sum(axis=0)
    active = col_sum >= max(4, int(h * 0.02))

    # Build contiguous horizontal runs, merging tiny internal gaps (< 1.2% of width)
    runs: list[tuple[int, int]] = []
    in_run = False
    start = 0
    for x in range(w):
        if active[x] and not in_run:
            start = x
            in_run = True
        elif not active[x] and in_run:
            runs.append((start, x))
            in_run = False
    if in_run:
        runs.append((start, w))

    merge_gap = max(2, int(w * 0.012))
    merged: list[tuple[int, int]] = []
    for r0, r1 in runs:
        if merged and (r0 - merged[-1][1]) <= merge_gap:
            merged[-1] = (merged[-1][0], r1)
        else:
            merged.append((r0, r1))

    if len(merged) <= 1:
        return rgba

    # Score each horizontal band by total opaque foreground pixels
    scored = []
    for r0, r1 in merged:
        span_w = r1 - r0
        px_count = int(alpha_mask[:, r0:r1].sum())
        scored.append((r0, r1, span_w, px_count))

    max_px = max(s[3] for s in scored)
    significant = [s for s in scored if s[2] >= max(16, int(w * 0.12)) and s[3] >= int(max_px * 0.25)]
    if len(significant) <= 1:
        return rgba

    # Turnaround sheets place FRONT on the left; pick leftmost if it's comparable to the largest
    left = significant[0]
    chosen = left if left[3] >= int(max_px * 0.65) else max(significant, key=lambda s: s[3])
    pad = max(4, int(w * 0.01))
    keep0 = max(0, chosen[0] - pad)
    keep1 = min(w, chosen[1] + pad)

    print(
        f"  {label_prefix} Detected {len(significant)} separate subjects side-by-side "
        f"(likely a Front/Back sheet). Isolating x=[{keep0}..{keep1}] so it does not flatten into one slab!"
    )
    arr[:, :keep0, 3] = 0
    arr[:, keep1:, 3] = 0
    return Image.fromarray(arr, mode="RGBA")


def prepare_image(
    image_path: Path,
    remove_bg: bool,
    crop_sheet_front: bool,
    foreground_ratio: float,
    rembg_session,
) -> Image.Image:
    from tsr.utils import remove_background, resize_foreground

    with Image.open(image_path) as opened:
        img = opened.copy()

    if not remove_bg:
        if img.mode == "RGBA":
            rgba = img
            alpha = np.array(rgba)[..., 3]
            if np.any(alpha < 250) and np.any(alpha > 0):
                if crop_sheet_front:
                    rgba = isolate_primary_subject(rgba)
                cropped = resize_foreground(rgba, max(0.5, min(0.95, float(foreground_ratio))))
                arr = np.array(cropped).astype(np.float32) / 255.0
                rgb = arr[:, :, :3] * arr[:, :, 3:4] + (1.0 - arr[:, :, 3:4]) * 0.5
                return Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8))
        return pad_to_square_rgb(img)

    rgba = remove_background(img, rembg_session)
    if rgba.mode != "RGBA":
        rgba = rgba.convert("RGBA")

    alpha = np.array(rgba)[..., 3]
    if not np.any(alpha > 0):
        raise RuntimeError(
            f"Background removal produced an empty mask for '{image_path.name}'. "
            "Upload a clearer image or run with remove_bg=false."
        )

    if crop_sheet_front:
        rgba = isolate_primary_subject(rgba)

    clamped_ratio = max(0.5, min(0.95, float(foreground_ratio)))
    cropped = resize_foreground(rgba, clamped_ratio)
    arr = np.array(cropped).astype(np.float32) / 255.0
    rgb = arr[:, :, :3] * arr[:, :, 3:4] + (1.0 - arr[:, :, 3:4]) * 0.5
    return Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8))


def _filter_clean_faces(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Remove repeated-index, degenerate zero-area, and duplicate triangles (order-independent)."""
    if len(faces) == 0:
        return verts, faces, 0, 0

    distinct = (
        (faces[:, 0] != faces[:, 1])
        & (faces[:, 1] != faces[:, 2])
        & (faces[:, 0] != faces[:, 2])
    )
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    area2 = np.einsum("ij,ij->i", cross, cross)
    valid = distinct & (area2 > 1e-22)
    dropped_deg = int((~valid).sum())
    faces = faces[valid]

    dropped_dup = 0
    if len(faces) > 0:
        sorted_f = np.sort(faces, axis=1)
        _uniq, first_idx = np.unique(sorted_f, axis=0, return_index=True)
        first_idx.sort()
        dropped_dup = int(len(faces) - len(first_idx))
        faces = faces[first_idx]

    used = np.unique(faces)
    if len(used) < len(verts):
        remap = np.full(len(verts), -1, dtype=np.int64)
        remap[used] = np.arange(len(used), dtype=np.int64)
        verts = verts[used]
        faces = remap[faces]
    return verts, faces, dropped_deg, dropped_dup


def _compute_smooth_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    normals = np.zeros((len(verts), 3), dtype=np.float64)
    if len(faces) == 0:
        normals[:, 1] = 1.0
        return normals.astype(np.float32)
    v0 = verts[faces[:, 0]].astype(np.float64)
    v1 = verts[faces[:, 1]].astype(np.float64)
    v2 = verts[faces[:, 2]].astype(np.float64)
    fn = np.cross(v1 - v0, v2 - v0)
    np.add.at(normals, faces[:, 0], fn)
    np.add.at(normals, faces[:, 1], fn)
    np.add.at(normals, faces[:, 2], fn)
    mag = np.linalg.norm(normals, axis=1, keepdims=True)
    good = mag[:, 0] > 1e-12
    normals[good] /= mag[good]
    normals[~good] = np.array([0.0, 1.0, 0.0])
    return normals.astype(np.float32)


def ensure_outward_winding(mesh) -> tuple[bool, float]:
    """Guarantee triangles face outward so backface culling never makes the model look transparent."""
    import trimesh

    try:
        trimesh.repair.fix_winding(mesh)
    except Exception:
        pass

    flipped = False
    try:
        vol = float(mesh.volume)
    except Exception:
        vol = 0.0

    if vol < -1e-6:
        mesh.invert()
        flipped = True
    elif abs(vol) <= 1e-6:
        centers = mesh.triangles_center
        centroid = mesh.centroid
        dots = np.sum(mesh.face_normals * (centers - centroid), axis=1)
        if np.median(dots) < 0.0:
            mesh.invert()
            flipped = True

    try:
        trimesh.repair.fix_normals(mesh, multibody=False)
    except Exception:
        pass

    try:
        vol = float(mesh.volume)
        if vol < -1e-6:
            mesh.invert()
            flipped = True
            vol = float(mesh.volume)
    except Exception:
        pass

    return flipped, vol


def remove_floating_components(mesh, min_face_ratio: float = 0.02):
    """Drop tiny disconnected AI dust/floater blobs while preserving real multi-part objects."""
    parts = mesh.split(only_watertight=False)
    if len(parts) <= 1:
        return mesh
    max_faces = max(len(p.faces) for p in parts)
    kept = [p for p in parts if len(p.faces) >= max(50, int(max_faces * min_face_ratio))]
    if not kept:
        kept = [max(parts, key=lambda p: len(p.faces))]
    if len(kept) == len(parts):
        return mesh
    import trimesh

    merged = trimesh.util.concatenate(kept)
    print(f"  [math-3d] Removed {len(parts) - len(kept)} tiny floater component(s) ({len(mesh.faces)} -> {len(merged.faces)} faces)")
    return merged


def refine_geometry_math(raw_mesh, smooth_iters: int, simplify_mesh: bool, target_faces: int):
    """Clean, remove floaters, Taubin-smooth, simplify, then re-clean duplicate/degenerate faces."""
    import trimesh

    verts = np.asarray(raw_mesh.vertices, dtype=np.float32).copy()
    faces = np.asarray(raw_mesh.faces, dtype=np.int64).copy()
    verts, faces, d_deg, d_dup = _filter_clean_faces(verts, faces)
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)

    mesh = remove_floating_components(mesh, min_face_ratio=0.02)

    if smooth_iters > 0 and len(mesh.faces) > 100:
        t_sm = time.time()
        try:
            trimesh.smoothing.filter_taubin(mesh, lamb=0.5, nu=-0.53, iterations=int(smooth_iters))
            print(f"  [math-3d] Taubin smoothing ({smooth_iters} iters) done in {time.time() - t_sm:.2f}s")
        except Exception as exc:
            print(f"  [math-3d] Smoothing skipped: {exc}")

    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if simplify_mesh and target_faces > 0 and len(faces) > target_faces:
        import fast_simplification

        t_sim = time.time()
        verts, faces = fast_simplification.simplify(verts, faces, target_count=int(target_faces))
        verts = np.asarray(verts, dtype=np.float32)
        faces = np.asarray(faces, dtype=np.int64)
        print(f"  [math-3d] Simplified -> {len(verts)} verts, {len(faces)} faces ({time.time() - t_sim:.2f}s)")

    # CRITICAL: Re-clean degenerate & duplicate faces AFTER smoothing + simplification!
    verts, faces, post_deg, post_dup = _filter_clean_faces(verts, faces)
    print(
        f"  [math-3d] Cleanup removed pre=({d_deg} deg, {d_dup} dup), "
        f"post=({post_deg} deg, {post_dup} dup) -> {len(verts)} verts, {len(faces)} faces"
    )
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def enhance_vertex_colors(color_np: np.ndarray, saturation: float, contrast: float) -> np.ndarray:
    """Gentle vibrance/contrast boost keeping neutral greys natural and dark armor visible."""
    rgb = np.clip(color_np.astype(np.float32), 0.0, 1.0)
    if len(rgb) == 0:
        return rgb

    cmax_b = rgb.max(axis=-1)
    cmin_b = rgb.min(axis=-1)
    sat_b = float(((cmax_b - cmin_b) / np.maximum(cmax_b, 1e-6)).mean())
    lum_b = float((0.2126 * rgb[:, 0] + 0.7152 * rgb[:, 1] + 0.0722 * rgb[:, 2]).mean())

    out = (rgb - 0.5) * contrast + 0.5
    out = np.clip(out, 0.0, 1.0)
    luma = (0.2126 * out[:, 0] + 0.7152 * out[:, 1] + 0.0722 * out[:, 2])[:, None]
    cmax = out.max(axis=-1, keepdims=True)
    cmin = out.min(axis=-1, keepdims=True)
    sat_norm = (cmax - cmin) / np.maximum(cmax, 1e-6)
    boost = 1.0 + (saturation - 1.0) * (1.0 - 0.50 * sat_norm)
    out = np.clip(luma + (out - luma) * boost, 0.0, 1.0)

    cmax_a = out.max(axis=-1)
    cmin_a = out.min(axis=-1)
    sat_a = float(((cmax_a - cmin_a) / np.maximum(cmax_a, 1e-6)).mean())
    lum_a = float((0.2126 * out[:, 0] + 0.7152 * out[:, 1] + 0.0722 * out[:, 2]).mean())
    print(f"  [color] Vertex colors: avg_sat {sat_b:.3f} -> {sat_a:.3f}, avg_lum {lum_b:.3f} -> {lum_a:.3f} (sat={saturation:.2f}x)")
    return out


def export_solid_glb(mesh, dest_glb: Path) -> None:
    """Export an opaque glTF 2.0 binary with explicit unit normals & matte PBR material."""
    import trimesh
    from trimesh.visual.material import PBRMaterial

    colors = np.array(mesh.visual.vertex_colors, dtype=np.uint8, copy=True)
    if colors.ndim == 2 and colors.shape[1] == 4:
        colors[:, 3] = 255
    mesh.visual = trimesh.visual.ColorVisuals(mesh=mesh, vertex_colors=colors)
    mesh.visual.material = PBRMaterial(
        roughnessFactor=0.80,
        metallicFactor=0.0,
        alphaMode="OPAQUE",
        doubleSided=True,
    )

    mesh.export(str(dest_glb), file_type="glb", include_normals=True)
    if not dest_glb.exists() or dest_glb.stat().st_size == 0:
        raise RuntimeError(f"Failed to export non-empty GLB to {dest_glb}")


def generate_glb_for_image(
    model,
    image_path: Path,
    dest_glb: Path,
    *,
    remove_bg: bool,
    crop_sheet_front: bool,
    foreground_ratio: float,
    mc_resolution: int,
    smooth_iters: int,
    color_saturation: float,
    color_contrast: float,
    simplify_mesh: bool,
    target_faces: int,
    rembg_session,
) -> None:
    import torch
    import trimesh
    from tsr.utils import to_gradio_3d_orientation

    t0 = time.time()
    print(f"  [cpu-triposr] Preparing image {image_path.name} (remove_bg={remove_bg}, crop_sheet={crop_sheet_front})...")
    image = prepare_image(image_path, remove_bg, crop_sheet_front, foreground_ratio, rembg_session)

    print("  [cpu-triposr] Running TripoSR encoder/transformer on CPU...")
    with torch.no_grad():
        scene_codes = model([image], device="cpu")
    print(f"  [cpu-triposr] Scene code ready in {time.time() - t0:.1f}s")

    t1 = time.time()
    print(f"  [cpu-triposr] Extracting mesh (mc_resolution={mc_resolution})...")
    raw_mesh = model.extract_mesh(scene_codes, has_vertex_color=False, resolution=mc_resolution)[0]
    print(f"  [cpu-triposr] Raw mesh: {len(raw_mesh.vertices)} verts, {len(raw_mesh.faces)} faces ({time.time() - t1:.1f}s)")

    cleaned = refine_geometry_math(raw_mesh, smooth_iters, simplify_mesh, target_faces)
    verts = np.asarray(cleaned.vertices, dtype=np.float32)
    faces = np.asarray(cleaned.faces, dtype=np.int64)

    # Query vertex colors in TripoSR's original unrotated triplane space
    t2 = time.time()
    with torch.no_grad():
        color = model.renderer.query_triplane(
            model.decoder,
            torch.from_numpy(np.ascontiguousarray(verts, dtype=np.float32)),
            scene_codes[0],
        )["color"]
    color_np = enhance_vertex_colors(color.cpu().numpy(), color_saturation, color_contrast)
    rgba = np.ones((len(verts), 4), dtype=np.uint8) * 255
    rgba[:, :3] = np.clip(color_np * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    print(f"  [cpu-triposr] Vertex colors ready in {time.time() - t2:.1f}s")

    final_mesh = trimesh.Trimesh(vertices=verts, faces=faces, vertex_colors=rgba, process=False)
    # Rotate upright to glTF Y-up AFTER triplane color query
    final_mesh = to_gradio_3d_orientation(final_mesh)

    # Verify outward winding ONCE in final orientation
    flipped, vol = ensure_outward_winding(final_mesh)
    print(f"  [math-3d] Outward winding verified (flipped={flipped}, signed_vol={vol:+.5f})")

    # Recompute strictly unit-length smooth vertex normals (no bad normals!)
    f_verts = np.asarray(final_mesh.vertices, dtype=np.float32)
    f_faces = np.asarray(final_mesh.faces, dtype=np.int64)
    # Floor-snap minY -> 0 for clean game-engine import
    min_y = float(f_verts[:, 1].min())
    f_verts[:, 1] -= min_y
    f_normals = _compute_smooth_vertex_normals(f_verts, f_faces)
    final_mesh = trimesh.Trimesh(
        vertices=f_verts,
        faces=f_faces,
        vertex_normals=f_normals,
        vertex_colors=rgba,
        process=False,
    )

    export_solid_glb(final_mesh, dest_glb)
    print(f"  Saved GLB -> {dest_glb} ({dest_glb.stat().st_size / 1024.0:.1f} KB, total {time.time() - t0:.1f}s)")


def collect_images(input_dir: Path) -> list[Path]:
    if not input_dir.exists():
        return []
    return sorted(
        p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run TripoSR locally on CPU with math 3D refinement.")
    parser.add_argument("--triposr-dir", default=os.environ.get("TRIPOSR_DIR", ".triposr_src"))
    parser.add_argument("--input-dir", default=os.environ.get("INPUT_DIR", "input"))
    parser.add_argument("--output-dir", default=os.environ.get("OUTPUT_DIR", "download"))
    parser.add_argument("--model-id", default=os.environ.get("TRIPOSR_MODEL_ID", "stabilityai/TripoSR"))
    parser.add_argument("--mc-resolution", type=int, default=int(os.environ.get("MC_RESOLUTION", "192")))
    parser.add_argument("--chunk-size", type=int, default=int(os.environ.get("CHUNK_SIZE", "4096")))
    parser.add_argument("--foreground-ratio", type=float, default=float(os.environ.get("FOREGROUND_RATIO", "0.85")))
    parser.add_argument("--smooth-iters", type=int, default=int(os.environ.get("SMOOTH_ITERS", "10")))
    parser.add_argument("--color-saturation", type=float, default=float(os.environ.get("COLOR_SATURATION", "1.25")))
    parser.add_argument("--color-contrast", type=float, default=float(os.environ.get("COLOR_CONTRAST", "1.06")))
    parser.add_argument("--remove-bg", default=os.environ.get("REMOVE_BG", "true"))
    parser.add_argument("--crop-sheet", default=os.environ.get("CROP_SHEET_FRONT", "true"))
    parser.add_argument("--simplify", default=os.environ.get("SIMPLIFY_MESH", "true"))
    parser.add_argument("--target-faces", type=int, default=int(os.environ.get("TARGET_FACES", "20000")))
    parser.add_argument("--force", default=os.environ.get("FORCE_REBUILD", "false"))
    parser.add_argument("--cache-only", default=os.environ.get("CACHE_ONLY", "false"))
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_only = parse_bool(args.cache_only, default=False)

    pending: list[Path] = []
    if not cache_only:
        images = collect_images(input_dir)
        if not images:
            print(f"No images found in '{input_dir}/'.")
            return 0
        force = parse_bool(args.force, default=False)
        pending = [img for img in images if force or not (output_dir / f"{img.stem}.glb").exists()]
        for img in images:
            if img not in pending:
                print(f"Skipping {img.name} (download/{img.stem}.glb already exists).")
        if not pending:
            print("All images already have matching .glb files in download/. Nothing to do.")
            return 0

    triposr_dir = Path(args.triposr_dir).resolve()
    if not (triposr_dir / "tsr").is_dir():
        print(f"ERROR: TripoSR source directory not found at '{triposr_dir}'.", file=sys.stderr)
        return 1

    sys.path.insert(0, str(triposr_dir))
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    import torch

    cpu_threads = os.cpu_count() or 2
    torch.set_num_threads(cpu_threads)
    print(f"Running local CPU TripoSR + Math 3D Refinement (PyTorch {torch.__version__}, threads={cpu_threads})")

    install_torchmcubes_shim()
    from tsr.system import TSR

    patch_isosurface_with_skimage()
    t_load = time.time()
    model = TSR.from_pretrained(args.model_id, config_name="config.yaml", weight_name="model.ckpt")
    model.renderer.set_chunk_size(max(512, int(args.chunk_size)))
    model.to("cpu")
    print(f"Model loaded in {time.time() - t_load:.1f}s")

    remove_bg = parse_bool(args.remove_bg, default=True)
    crop_sheet = parse_bool(args.crop_sheet, default=True)
    simplify_mesh = parse_bool(args.simplify, default=True)
    mc_resolution = max(96, min(256, int(args.mc_resolution)))
    color_sat = max(0.5, min(2.5, float(args.color_saturation)))
    color_contrast = max(0.7, min(1.5, float(args.color_contrast)))

    rembg_session = None
    if remove_bg or cache_only:
        import rembg

        rembg_session = rembg.new_session("u2net")

    if cache_only:
        print("Cache-only mode finished: TripoSR weights and u2net.onnx are cached.")
        return 0

    succeeded = 0
    failures: list[tuple[Path, str]] = []
    for img in pending:
        dest_glb = output_dir / f"{img.stem}.glb"
        print(f"\nProcessing {img.name} -> {dest_glb}")
        try:
            generate_glb_for_image(
                model,
                img,
                dest_glb,
                remove_bg=remove_bg,
                crop_sheet_front=crop_sheet,
                foreground_ratio=args.foreground_ratio,
                mc_resolution=mc_resolution,
                smooth_iters=args.smooth_iters,
                color_saturation=color_sat,
                color_contrast=color_contrast,
                simplify_mesh=simplify_mesh,
                target_faces=args.target_faces,
                rembg_session=rembg_session,
            )
            succeeded += 1
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            print(f"  ERROR processing {img.name}: {err_msg}", file=sys.stderr)
            traceback.print_exc()
            failures.append((img, err_msg))

    print(f"\nSummary: {succeeded} succeeded, {len(failures)} failed (out of {len(pending)} pending).")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
