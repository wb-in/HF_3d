"""Run TripoSR 100% locally on CPU inside GitHub Actions (no GPU, no torchmcubes C++ build).

Replaces torchmcubes with scikit-image's marching_cubes (prebuilt wheel, exact axis order)
and optionally simplifies output meshes with fast-simplification before querying vertex colors.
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
    """Inject a dummy torchmcubes module so tsr.models.isosurface can be imported without compiling C++."""
    if "torchmcubes" in sys.modules:
        return
    shim = types.ModuleType("torchmcubes")

    def _unused_marching_cubes(*args, **kwargs):
        raise RuntimeError("torchmcubes shim should not be called directly; MarchingCubeHelper.forward is patched.")

    shim.marching_cubes = _unused_marching_cubes
    sys.modules["torchmcubes"] = shim


def patch_isosurface_with_skimage() -> None:
    """Replace MarchingCubeHelper.forward with prebuilt scikit-image marching cubes."""
    import torch
    from skimage.measure import marching_cubes as skimage_marching_cubes
    from tsr.models.isosurface import MarchingCubeHelper

    def _skimage_forward(self, level: torch.FloatTensor):
        # TSR calls isosurface_helper(-(density - threshold)), so -level is (density - threshold).
        # Inside object: density > threshold => volume > 0.
        vol = (-level).detach().cpu().view(self.resolution, self.resolution, self.resolution).numpy()
        if not np.isfinite(vol).all():
            raise RuntimeError("Non-finite density values encountered during marching cubes.")
        vmin, vmax = float(vol.min()), float(vol.max())
        if vmin >= 0.0 or vmax <= 0.0:
            raise RuntimeError(
                f"No 3D surface found at level 0.0 (density range relative to threshold: [{vmin:.3f}, {vmax:.3f}]). "
                "Try a clearer, tightly cropped object image."
            )
        verts, faces, _normals, _values = skimage_marching_cubes(
            vol,
            level=0.0,
            gradient_direction="descent",
        )
        # skimage returns (axis0, axis1, axis2) = (x, y, z) matching meshgrid(..., indexing="ij").
        # Convert to contiguous arrays because skimage views may have negative strides.
        v_pos = torch.from_numpy(np.ascontiguousarray(verts, dtype=np.float32)) / float(self.resolution - 1)
        t_pos_idx = torch.from_numpy(np.ascontiguousarray(faces, dtype=np.int64))
        return v_pos.to(level.device), t_pos_idx.to(level.device)

    MarchingCubeHelper.forward = _skimage_forward


def prepare_image(image_path: Path, remove_bg: bool, foreground_ratio: float, rembg_session) -> Image.Image:
    from tsr.utils import remove_background, resize_foreground

    with Image.open(image_path) as opened:
        img = opened.copy()

    if not remove_bg:
        if img.mode == "RGBA":
            arr = np.array(img).astype(np.float32) / 255.0
            rgb = arr[:, :, :3] * arr[:, :, 3:4] + (1.0 - arr[:, :, 3:4]) * 0.5
            return Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8))
        return img.convert("RGB")

    rgba = remove_background(img, rembg_session)
    if rgba.mode != "RGBA":
        rgba = rgba.convert("RGBA")

    alpha = np.array(rgba)[..., 3]
    if not np.any(alpha > 0):
        raise RuntimeError(
            f"Background removal produced a completely empty mask for '{image_path.name}'. "
            "Upload a clearer image or run with remove_bg=false."
        )

    clamped_ratio = max(0.5, min(0.95, float(foreground_ratio)))
    cropped = resize_foreground(rgba, clamped_ratio)
    arr = np.array(cropped).astype(np.float32) / 255.0
    rgb = arr[:, :, :3] * arr[:, :, 3:4] + (1.0 - arr[:, :, 3:4]) * 0.5
    return Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8))


def generate_glb_for_image(
    model,
    image_path: Path,
    dest_glb: Path,
    *,
    remove_bg: bool,
    foreground_ratio: float,
    mc_resolution: int,
    simplify_mesh: bool,
    target_faces: int,
    rembg_session,
) -> None:
    import torch
    import trimesh

    t0 = time.time()
    print(f"  [cpu-triposr] Preparing image {image_path.name} (remove_bg={remove_bg})...")
    image = prepare_image(image_path, remove_bg, foreground_ratio, rembg_session)

    print(f"  [cpu-triposr] Running TripoSR encoder/transformer on CPU...")
    with torch.no_grad():
        scene_codes = model([image], device="cpu")
    print(f"  [cpu-triposr] Scene code ready in {time.time() - t0:.1f}s")

    t1 = time.time()
    print(f"  [cpu-triposr] Extracting mesh (mc_resolution={mc_resolution})...")
    meshes = model.extract_mesh(scene_codes, has_vertex_color=False, resolution=mc_resolution)
    raw_mesh = meshes[0]
    verts = np.asarray(raw_mesh.vertices, dtype=np.float32)
    faces = np.asarray(raw_mesh.faces, dtype=np.int64)
    print(f"  [cpu-triposr] Raw mesh: {len(verts)} verts, {len(faces)} faces ({time.time() - t1:.1f}s)")

    if simplify_mesh and target_faces > 0 and len(faces) > target_faces:
        import fast_simplification

        t_sim = time.time()
        print(f"  [cpu-triposr] Simplifying mesh from {len(faces)} -> ~{target_faces} faces...")
        verts, faces = fast_simplification.simplify(verts, faces, target_count=int(target_faces))
        verts = np.asarray(verts, dtype=np.float32)
        faces = np.asarray(faces, dtype=np.int64)
        print(f"  [cpu-triposr] Simplified mesh: {len(verts)} verts, {len(faces)} faces ({time.time() - t_sim:.1f}s)")

    t2 = time.time()
    print(f"  [cpu-triposr] Querying vertex colors for {len(verts)} vertices...")
    with torch.no_grad():
        color = model.renderer.query_triplane(
            model.decoder,
            torch.from_numpy(np.ascontiguousarray(verts, dtype=np.float32)),
            scene_codes[0],
        )["color"]
    color_np = np.clip(color.cpu().numpy(), 0.0, 1.0)
    color_u8 = (color_np * 255.0).astype(np.uint8)
    print(f"  [cpu-triposr] Vertex colors ready in {time.time() - t2:.1f}s")

    from tsr.utils import to_gradio_3d_orientation

    mesh = trimesh.Trimesh(vertices=verts, faces=faces, vertex_colors=color_u8, process=False)
    # Match official TripoSR / glTF Y-up upright orientation (must happen AFTER triplane color query)
    mesh = to_gradio_3d_orientation(mesh)
    mesh.fix_normals()
    mesh.export(str(dest_glb), file_type="glb", include_normals=True)
    if not dest_glb.exists() or dest_glb.stat().st_size == 0:
        raise RuntimeError(f"Failed to export non-empty GLB to {dest_glb}")
    print(
        f"  Saved GLB -> {dest_glb} ({dest_glb.stat().st_size / 1024.0:.1f} KB, "
        f"total {time.time() - t0:.1f}s)"
    )


def collect_images(input_dir: Path) -> list[Path]:
    if not input_dir.exists():
        return []
    return sorted(
        p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run TripoSR locally on CPU (no GPU, no torchmcubes).")
    parser.add_argument("--triposr-dir", default=os.environ.get("TRIPOSR_DIR", ".triposr_src"))
    parser.add_argument("--input-dir", default=os.environ.get("INPUT_DIR", "input"))
    parser.add_argument("--output-dir", default=os.environ.get("OUTPUT_DIR", "download"))
    parser.add_argument("--model-id", default=os.environ.get("TRIPOSR_MODEL_ID", "stabilityai/TripoSR"))
    parser.add_argument("--mc-resolution", type=int, default=int(os.environ.get("MC_RESOLUTION", "256")))
    parser.add_argument("--chunk-size", type=int, default=int(os.environ.get("CHUNK_SIZE", "4096")))
    parser.add_argument("--foreground-ratio", type=float, default=float(os.environ.get("FOREGROUND_RATIO", "0.85")))
    parser.add_argument("--remove-bg", default=os.environ.get("REMOVE_BG", "true"))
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
            print(f"No images found in '{input_dir}/'. Supported types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}.")
            return 0

        force = parse_bool(args.force, default=False)
        pending = [img for img in images if force or not (output_dir / f"{img.stem}.glb").exists()]
        for img in images:
            if img not in pending:
                print(f"Skipping {img.name} (download/{img.stem}.glb already exists; set force_rebuild=true to overwrite).")
        if not pending:
            print("All images already have matching .glb files in download/. Nothing to do.")
            return 0

    triposr_dir = Path(args.triposr_dir).resolve()
    if not (triposr_dir / "tsr").is_dir():
        print(f"ERROR: TripoSR source directory not found at '{triposr_dir}'.", file=sys.stderr)
        return 1
    sys.path.insert(0, str(triposr_dir))

    # Avoid PyTorch 2.6+ weights_only=True blocking the legacy TripoSR checkpoint pickle dict.
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    # Force CPU threading cleanly.
    import torch

    cpu_threads = os.cpu_count() or 2
    torch.set_num_threads(cpu_threads)
    print(f"Running local CPU TripoSR (PyTorch {torch.__version__}, threads={cpu_threads})")

    install_torchmcubes_shim()
    from tsr.system import TSR

    patch_isosurface_with_skimage()

    t_load = time.time()
    print(f"Loading model weights from {args.model_id} (cached in HF_HOME if available)...")
    model = TSR.from_pretrained(
        args.model_id,
        config_name="config.yaml",
        weight_name="model.ckpt",
    )
    model.renderer.set_chunk_size(max(512, int(args.chunk_size)))
    model.to("cpu")
    print(f"Model loaded in {time.time() - t_load:.1f}s")

    remove_bg = parse_bool(args.remove_bg, default=True)
    simplify_mesh = parse_bool(args.simplify, default=True)
    mc_resolution = max(96, min(256, int(args.mc_resolution)))

    rembg_session = None
    if remove_bg or cache_only:
        import rembg

        print("Initializing rembg CPU session (caching u2net.onnx)...")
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
                foreground_ratio=args.foreground_ratio,
                mc_resolution=mc_resolution,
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
    if failures:
        for path, msg in failures:
            print(f"  - {path.name}: {msg}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
