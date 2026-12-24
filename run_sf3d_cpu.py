"""Run Stable Fast 3D (SF3D) 100% locally on CPU inside GitHub Actions.

Requires:
  1. Accepting the gated license at https://huggingface.co/stabilityai/stable-fast-3d
  2. Setting HF_TOKEN in GitHub Actions Secrets (Read token)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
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


def prepare_image(image_path: Path, remove_bg: bool, foreground_ratio: float, rembg_session) -> Image.Image:
    from sf3d.utils import remove_background, resize_foreground

    with Image.open(image_path) as opened:
        img = opened.copy().convert("RGBA")

    if not remove_bg:
        return img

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
    return resize_foreground(rgba, clamped_ratio)


def collect_images(input_dir: Path) -> list[Path]:
    if not input_dir.exists():
        return []
    return sorted(
        p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stable Fast 3D (SF3D) locally on CPU.")
    parser.add_argument("--sf3d-dir", default=os.environ.get("SF3D_DIR", ".sf3d_src"))
    parser.add_argument("--input-dir", default=os.environ.get("INPUT_DIR", "input"))
    parser.add_argument("--output-dir", default=os.environ.get("OUTPUT_DIR", "download"))
    parser.add_argument("--model-id", default=os.environ.get("SF3D_MODEL_ID", "stabilityai/stable-fast-3d"))
    parser.add_argument("--texture-resolution", type=int, default=int(os.environ.get("TEXTURE_RESOLUTION", "512")))
    parser.add_argument("--remesh-option", choices=["none", "triangle", "quad"], default=os.environ.get("REMESH_OPTION", "none"))
    parser.add_argument("--target-vertex-count", type=int, default=int(os.environ.get("TARGET_VERTEX_COUNT", "-1")))
    parser.add_argument("--foreground-ratio", type=float, default=float(os.environ.get("FOREGROUND_RATIO", "0.85")))
    parser.add_argument("--remove-bg", default=os.environ.get("REMOVE_BG", "true"))
    parser.add_argument("--force", default=os.environ.get("FORCE_REBUILD", "false"))
    parser.add_argument("--cache-only", default=os.environ.get("CACHE_ONLY", "false"))
    args = parser.parse_args()

    os.environ["SF3D_USE_CPU"] = "1"
    cache_only = parse_bool(args.cache_only, default=False)
    hf_token = os.environ.get("HF_TOKEN", "").strip()

    if not hf_token:
        hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
        has_cached = any(hf_home.rglob("model.safetensors")) if hf_home.exists() else False
        if not has_cached:
            print(
                "ERROR: stabilityai/stable-fast-3d is a GATED Hugging Face model.\n"
                "To enable SF3D:\n"
                "  1. Log in to Hugging Face and click 'Agree and access repository' at:\n"
                "     https://huggingface.co/stabilityai/stable-fast-3d\n"
                "  2. Add your Read token under GitHub repo Settings -> Secrets and variables -> Actions -> HF_TOKEN\n"
                "  3. Re-run this workflow to download and cache the model weights.",
                file=sys.stderr,
            )
            return 1

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pending: list[Path] = []
    if not cache_only:
        images = collect_images(input_dir)
        if not images:
            print(f"No images found in '{input_dir}/'. Supported types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}.")
            return 0
        force = parse_bool(args.force, default=False)
        pending = [img for img in images if force or not (output_dir / f"{img.stem}_sf3d.glb").exists()]
        for img in images:
            if img not in pending:
                print(
                    f"Skipping {img.name} (download/{img.stem}_sf3d.glb already exists; "
                    "set force_rebuild=true to overwrite)."
                )
        if not pending:
            print("All images already have matching SF3D .glb files in download/. Nothing to do.")
            return 0

    sf3d_dir = Path(args.sf3d_dir).resolve()
    if not (sf3d_dir / "sf3d").is_dir():
        print(f"ERROR: SF3D source directory not found at '{sf3d_dir}'.", file=sys.stderr)
        return 1
    sys.path.insert(0, str(sf3d_dir))

    import torch

    cpu_threads = os.cpu_count() or 2
    torch.set_num_threads(cpu_threads)
    print(f"Running local CPU SF3D (PyTorch {torch.__version__}, threads={cpu_threads})")

    from sf3d.system import SF3D

    t_load = time.time()
    print(f"Loading SF3D weights from {args.model_id} (plus DINOv2-large into HF_HOME)...")
    try:
        model = SF3D.from_pretrained(
            args.model_id,
            config_name="config.yaml",
            weight_name="model.safetensors",
        )
    except Exception as exc:
        msg = str(exc)
        if "401" in msg or "403" in msg or "Gated" in msg or "gated" in msg:
            print(
                f"ERROR: Access denied downloading {args.model_id}.\n"
                "Please visit https://huggingface.co/stabilityai/stable-fast-3d, click 'Agree and access repository', "
                "and verify your GitHub Secret HF_TOKEN belongs to that same Hugging Face account.",
                file=sys.stderr,
            )
            return 1
        raise

    model.to("cpu")
    model.eval()
    print(f"SF3D model loaded in {time.time() - t_load:.1f}s")

    remove_bg = parse_bool(args.remove_bg, default=True)
    rembg_session = None
    if remove_bg or cache_only:
        import rembg

        print("Initializing rembg CPU session (caching u2net.onnx)...")
        rembg_session = rembg.new_session("u2net")

    if cache_only:
        print("Cache-only mode finished: SF3D weights, DINOv2-large, and u2net.onnx are cached.")
        return 0

    tex_res = max(256, min(2048, int(args.texture_resolution)))
    succeeded = 0
    failures: list[tuple[Path, str]] = []

    for img in pending:
        dest_glb = output_dir / f"{img.stem}_sf3d.glb"
        t0 = time.time()
        print(f"\nProcessing {img.name} -> {dest_glb} (tex={tex_res}, remesh={args.remesh_option})")
        try:
            image = prepare_image(img, remove_bg, args.foreground_ratio, rembg_session)
            with torch.no_grad():
                mesh, _glob_dict = model.run_image(
                    [image],
                    bake_resolution=tex_res,
                    remesh=args.remesh_option,
                    vertex_count=int(args.target_vertex_count),
                )
            mesh.export(str(dest_glb), include_normals=True)
            if not dest_glb.exists() or dest_glb.stat().st_size == 0:
                raise RuntimeError(f"Failed to export non-empty GLB to {dest_glb}")
            print(
                f"  Saved GLB -> {dest_glb} ({dest_glb.stat().st_size / 1024.0:.1f} KB, "
                f"total {time.time() - t0:.1f}s)"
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
