"""Build static GitHub Pages gallery into _site/ from download/ and input/."""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".PNG", ".JPG", ".JPEG", ".WEBP"}


def git_last_modified(path: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "log", "-1", "--format=%cI", "--", str(path)],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if out:
            return out
    except Exception:
        pass
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat()


def detect_engine(stem: str) -> str:
    lower = stem.lower()
    if lower.endswith("_sf3d") or "-sf3d" in lower:
        return "SF3D"
    if lower.endswith("_hunyuan") or "hunyuan" in lower:
        return "Hunyuan3D"
    if lower.endswith("_triposg") or "triposg" in lower:
        return "TripoSG"
    return "TripoSR"


def display_name_for(stem: str) -> str:
    clean = stem
    for suffix in ("_sf3d", "_hunyuan", "_triposg"):
        if clean.lower().endswith(suffix):
            clean = clean[: -len(suffix)]
            break
    return clean.replace("_", " ").replace("-", " ").strip() or stem


def find_source_image(input_dir: Path, stem: str) -> Path | None:
    if not input_dir.exists():
        return None
    candidates = [stem]
    for suffix in ("_sf3d", "_hunyuan", "_triposg"):
        if stem.lower().endswith(suffix):
            candidates.append(stem[: -len(suffix)])
    for cand in candidates:
        for ext in IMAGE_EXTENSIONS:
            p = input_dir / f"{cand}{ext}"
            if p.is_file():
                return p
    return None


def main() -> int:
    root = Path(".")
    site_src = root / "site"
    download_dir = root / "download"
    input_dir = root / "input"
    out_dir = root / "_site"

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy static frontend files
    for name in ("index.html", "styles.css", "app.js"):
        src = site_src / name
        if not src.is_file():
            raise FileNotFoundError(f"Missing frontend asset: {src}")
        shutil.copy2(src, out_dir / name)

    # Disable Jekyll processing on GitHub Pages
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")

    models_out = out_dir / "models"
    thumbs_out = out_dir / "thumbs"
    models_out.mkdir(parents=True, exist_ok=True)
    thumbs_out.mkdir(parents=True, exist_ok=True)

    copied_thumbs: dict[str, str] = {}
    items: list[dict] = []

    glb_files = sorted(
        (p for p in download_dir.iterdir() if p.is_file() and p.suffix.lower() == ".glb"),
        key=lambda p: git_last_modified(p),
        reverse=True,
    ) if download_dir.exists() else []

    for glb in glb_files:
        shutil.copy2(glb, models_out / glb.name)
        stem = glb.stem
        thumb_url: str | None = None
        src_img = find_source_image(input_dir, stem)
        if src_img is not None:
            if src_img.name not in copied_thumbs:
                shutil.copy2(src_img, thumbs_out / src_img.name)
                copied_thumbs[src_img.name] = f"thumbs/{quote(src_img.name)}"
            thumb_url = copied_thumbs[src_img.name]

        items.append(
            {
                "id": glb.name,
                "filename": glb.name,
                "name": display_name_for(stem),
                "engine": detect_engine(stem),
                "sizeBytes": glb.stat().st_size,
                "updatedAt": git_last_modified(glb),
                "modelUrl": f"models/{quote(glb.name)}",
                "downloadUrl": f"models/{quote(glb.name)}",
                "thumbUrl": thumb_url,
                "githubUrl": f"https://github.com/wb-in/HF_3d/blob/main/download/{quote(glb.name)}",
            }
        )

    manifest = {
        "repoUrl": "https://github.com/wb-in/HF_3d",
        "uploadUrl": "https://github.com/wb-in/HF_3d/upload/main/input",
        "actionsUrl": "https://github.com/wb-in/HF_3d/actions",
        "generatedAt": datetime.now(tz=timezone.utc).isoformat(),
        "models": items,
    }
    (out_dir / "models.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Built _site/ with {len(items)} GLB model(s) and {len(copied_thumbs)} thumbnail(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
