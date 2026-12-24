"""Convert 2D images in input/ into 3D .glb assets saved in download/.

Uses live public Hugging Face ZeroGPU Gradio Spaces via gradio_client.
Supported backends:
  - triposr   : Pheerakarn/TripoSR (live ZeroGPU mirror; stabilityai/TripoSR is currently in RUNTIME_ERROR)
  - hunyuan21 : tencent/Hunyuan3D-2.1 (higher quality, textured PBR + optional mesh simplification)
  - triposg   : VAST-AI/TripoSG (fast geometry + optional texture pass)
"""

from __future__ import annotations

import argparse
import inspect
import os
import shutil
import sys
import traceback
from pathlib import Path
from typing import Any

from gradio_client import Client, handle_file
from PIL import Image

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}

DEFAULT_SPACES = {
    "triposr": "Pheerakarn/TripoSR",
    "hunyuan21": "tencent/Hunyuan3D-2.1",
    "triposg": "VAST-AI/TripoSG",
}


def make_client(space_id: str, token: str | None) -> Client:
    """Create a Gradio Client compatible with both gradio_client token= and hf_token= signatures."""
    params = inspect.signature(Client.__init__).parameters
    kwargs: dict[str, Any] = {}
    if token:
        if "token" in params:
            kwargs["token"] = token
        elif "hf_token" in params:
            kwargs["hf_token"] = token
    print(f"Connecting to Hugging Face Space: {space_id} (auth={'yes' if token else 'anonymous'})")
    return Client(space_id, **kwargs)


def extract_filepath(value: Any, label: str) -> Path:
    """Extract a local file path returned by gradio_client."""
    candidate: str | None = None
    if isinstance(value, str):
        candidate = value
    elif isinstance(value, dict):
        for key in ("value", "path", "name"):
            if isinstance(value.get(key), str):
                candidate = value[key]
                break
    if not candidate:
        raise RuntimeError(f"Expected a file path for {label}, got {type(value).__name__}: {value!r}")
    path = Path(candidate)
    if not path.is_file():
        raise RuntimeError(f"Returned file for {label} does not exist on disk: {path}")
    if path.stat().st_size == 0:
        raise RuntimeError(f"Returned file for {label} is empty: {path}")
    return path


def validate_image(image_path: Path) -> None:
    """Fail fast with a clear message if an input file is unreadable or corrupt."""
    try:
        with Image.open(image_path) as img:
            img.verify()
    except Exception as exc:
        raise RuntimeError(f"Invalid or corrupted image '{image_path}': {exc}") from exc


def run_triposr(
    client: Client,
    image_path: Path,
    remove_bg: bool,
    foreground_ratio: float,
    resolution: int,
) -> tuple[Path, Path | None]:
    """Run TripoSR /preprocess -> /generate. Returns (glb_path, obj_path)."""
    clamped_res = max(128, min(320, int(resolution)))
    clamped_ratio = max(0.5, min(0.95, float(foreground_ratio)))

    print(f"  [triposr] Preprocessing (remove_bg={remove_bg}, foreground_ratio={clamped_ratio})...")
    processed = client.predict(
        handle_file(str(image_path)),
        remove_bg,
        clamped_ratio,
        api_name="/preprocess",
    )
    processed_path = extract_filepath(processed, "TripoSR /preprocess output")

    print(f"  [triposr] Generating 3D mesh (marching_cubes_resolution={clamped_res})...")
    result = client.predict(
        handle_file(str(processed_path)),
        clamped_res,
        api_name="/generate",
    )
    if not isinstance(result, (list, tuple)) or len(result) < 2:
        raise RuntimeError(f"Unexpected TripoSR /generate return value: {result!r}")

    obj_path = extract_filepath(result[0], "TripoSR OBJ output") if result[0] else None
    glb_path = extract_filepath(result[1], "TripoSR GLB output")
    return glb_path, obj_path


def run_hunyuan21(
    client: Client,
    image_path: Path,
    remove_bg: bool,
    resolution: int,
    steps: int,
    target_faces: int,
    simplify: bool,
    seed: int,
) -> tuple[Path, Path | None]:
    """Run Hunyuan3D-2.1 /generation_all -> /on_export_click. Returns (glb_path, None)."""
    clamped_res = max(16, min(512, int(resolution)))
    clamped_steps = max(1, min(100, int(steps)))
    clamped_faces = max(100, min(1_000_000, int(target_faces)))

    print(
        f"  [hunyuan21] Generating shape + texture (steps={clamped_steps}, "
        f"octree_resolution={clamped_res}, remove_bg={remove_bg})..."
    )
    gen_res = client.predict(
        image=handle_file(str(image_path)),
        mv_image_front=None,
        mv_image_back=None,
        mv_image_left=None,
        mv_image_right=None,
        steps=clamped_steps,
        guidance_scale=5.0,
        seed=int(seed),
        octree_resolution=clamped_res,
        check_box_rembg=remove_bg,
        num_chunks=8000,
        randomize_seed=False,
        api_name="/generation_all",
    )
    if not isinstance(gen_res, (list, tuple)) or len(gen_res) < 2:
        raise RuntimeError(f"Unexpected Hunyuan3D-2.1 /generation_all return value: {gen_res!r}")

    raw_file_1 = extract_filepath(gen_res[0], "Hunyuan3D-2.1 file_out")
    raw_file_2 = extract_filepath(gen_res[1], "Hunyuan3D-2.1 file_out2")

    print(
        f"  [hunyuan21] Exporting GLB (simplify={simplify}, export_texture=True, "
        f"target_face_num={clamped_faces})..."
    )
    export_res = client.predict(
        file_out=handle_file(str(raw_file_1)),
        file_out2=handle_file(str(raw_file_2)),
        file_type="glb",
        reduce_face=simplify,
        export_texture=True,
        target_face_num=clamped_faces,
        api_name="/on_export_click",
    )
    if isinstance(export_res, (list, tuple)) and len(export_res) >= 2:
        glb_path = extract_filepath(export_res[1], "Hunyuan3D-2.1 exported GLB")
        return glb_path, None
    return raw_file_2, None


def run_triposg(
    client: Client,
    image_path: Path,
    remove_bg: bool,
    steps: int,
    target_faces: int,
    simplify: bool,
    seed: int,
) -> tuple[Path, Path | None]:
    """Run TripoSG /run_segmentation (optional) -> /image_to_3d. Returns (glb_path, None)."""
    input_for_3d = image_path
    if remove_bg:
        print("  [triposg] Removing background...")
        seg_res = client.predict(
            image=handle_file(str(image_path)),
            api_name="/run_segmentation",
        )
        input_for_3d = extract_filepath(seg_res, "TripoSG segmentation output")

    clamped_steps = max(8, min(100, int(steps)))
    clamped_faces = max(500, min(500_000, int(target_faces)))

    print(
        f"  [triposg] Generating GLB (steps={clamped_steps}, simplify={simplify}, "
        f"target_face_num={clamped_faces})..."
    )
    mesh_res = client.predict(
        image=handle_file(str(input_for_3d)),
        seed=int(seed),
        num_inference_steps=clamped_steps,
        guidance_scale=7.0,
        simplify=simplify,
        target_face_num=clamped_faces,
        api_name="/image_to_3d",
    )
    glb_path = extract_filepath(mesh_res, "TripoSG GLB output")
    return glb_path, None


def collect_images(input_dir: Path) -> list[Path]:
    """Return sorted list of supported image files directly inside input_dir."""
    if not input_dir.exists():
        return []
    return sorted(
        p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def process_image(
    client: Client,
    backend: str,
    image_path: Path,
    output_dir: Path,
    *,
    remove_bg: bool,
    foreground_ratio: float,
    resolution: int,
    steps: int,
    target_faces: int,
    simplify: bool,
    seed: int,
    export_obj: bool,
) -> Path:
    validate_image(image_path)
    if backend == "triposr":
        glb_src, obj_src = run_triposr(
            client,
            image_path,
            remove_bg=remove_bg,
            foreground_ratio=foreground_ratio,
            resolution=resolution,
        )
    elif backend == "hunyuan21":
        glb_src, obj_src = run_hunyuan21(
            client,
            image_path,
            remove_bg=remove_bg,
            resolution=resolution,
            steps=steps,
            target_faces=target_faces,
            simplify=simplify,
            seed=seed,
        )
    elif backend == "triposg":
        glb_src, obj_src = run_triposg(
            client,
            image_path,
            remove_bg=remove_bg,
            steps=steps,
            target_faces=target_faces,
            simplify=simplify,
            seed=seed,
        )
    else:
        raise ValueError(f"Unsupported backend: {backend}")

    dest_glb = output_dir / f"{image_path.stem}.glb"
    shutil.copy2(glb_src, dest_glb)
    size_kb = dest_glb.stat().st_size / 1024.0
    print(f"  Saved GLB -> {dest_glb} ({size_kb:.1f} KB)")

    if export_obj and obj_src is not None:
        dest_obj = output_dir / f"{image_path.stem}.obj"
        shutil.copy2(obj_src, dest_obj)
        print(f"  Saved OBJ -> {dest_obj} ({dest_obj.stat().st_size / 1024.0:.1f} KB)")

    return dest_glb


def parse_bool(raw: str | bool, default: bool = True) -> bool:
    if isinstance(raw, bool):
        return raw
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "no", "n", "off"}:
        return False
    return default


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert 2D images in input/ to .glb 3D assets in download/.")
    parser.add_argument("--input-dir", default=os.environ.get("INPUT_DIR", "input"))
    parser.add_argument("--output-dir", default=os.environ.get("OUTPUT_DIR", "download"))
    parser.add_argument(
        "--backend",
        choices=sorted(DEFAULT_SPACES.keys()),
        default=os.environ.get("MODEL_BACKEND", "triposr").strip().lower() or "triposr",
    )
    parser.add_argument("--space-id", default=os.environ.get("SPACE_ID", "").strip())
    parser.add_argument("--remove-bg", default=os.environ.get("REMOVE_BG", "true"))
    parser.add_argument("--foreground-ratio", type=float, default=float(os.environ.get("FOREGROUND_RATIO", "0.85")))
    parser.add_argument("--resolution", type=int, default=int(os.environ.get("RESOLUTION", "256")))
    parser.add_argument("--steps", type=int, default=int(os.environ.get("STEPS", "30")))
    parser.add_argument("--target-faces", type=int, default=int(os.environ.get("TARGET_FACES", "10000")))
    parser.add_argument("--simplify", default=os.environ.get("SIMPLIFY_MESH", "false"))
    parser.add_argument("--seed", type=int, default=int(os.environ.get("SEED", "1234")))
    parser.add_argument("--export-obj", default=os.environ.get("EXPORT_OBJ", "false"))
    parser.add_argument("--force", default=os.environ.get("FORCE_REBUILD", "false"))
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    images = collect_images(input_dir)
    if not images:
        print(f"No images found in '{input_dir}/'. Supported types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}.")
        return 0

    force = parse_bool(args.force, default=False)
    pending: list[Path] = []
    for img in images:
        expected_glb = output_dir / f"{img.stem}.glb"
        if expected_glb.exists() and not force:
            print(f"Skipping {img.name} (already exists at {expected_glb}; set FORCE_REBUILD=true to regenerate).")
        else:
            pending.append(img)

    if not pending:
        print("All images already have matching .glb files in download/. Nothing to do.")
        return 0

    space_id = args.space_id or DEFAULT_SPACES[args.backend]
    hf_token = os.environ.get("HF_TOKEN", "").strip() or None
    if not hf_token:
        print(
            "Warning: HF_TOKEN is not set. Calling ZeroGPU anonymously (~2 min/day shared quota). "
            "Add HF_TOKEN in GitHub repo Secrets for higher daily quota and queue priority."
        )

    client = make_client(space_id, hf_token)

    remove_bg = parse_bool(args.remove_bg, default=True)
    simplify = parse_bool(args.simplify, default=False)
    export_obj = parse_bool(args.export_obj, default=False)

    succeeded = 0
    failures: list[tuple[Path, str]] = []
    for img in pending:
        print(f"\nProcessing {img.name} using backend '{args.backend}' ({space_id})...")
        try:
            process_image(
                client,
                args.backend,
                img,
                output_dir,
                remove_bg=remove_bg,
                foreground_ratio=args.foreground_ratio,
                resolution=args.resolution,
                steps=args.steps,
                target_faces=args.target_faces,
                simplify=simplify,
                seed=args.seed,
                export_obj=export_obj,
            )
            succeeded += 1
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            print(f"  ERROR processing {img.name}: {err_msg}", file=sys.stderr)
            traceback.print_exc()
            failures.append((img, err_msg))

    print(f"\nSummary: {succeeded} succeeded, {len(failures)} failed (out of {len(pending)} pending).")
    if failures:
        print("Failed images:", file=sys.stderr)
        for path, msg in failures:
            print(f"  - {path.name}: {msg}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
