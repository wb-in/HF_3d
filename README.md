# HF_3d — Local CPU 3D Pipeline + HF Heavy GPU Fallback

This repo gives you **two separate lanes**:

1. **Default Automatic Lane — Local CPU on GitHub Actions (`Local CPU 3D (TripoSR)`)**
   - Runs **100% inside GitHub Actions CPU** (fits inside ~14–16 GB RAM, uses GitHub's 10 GB Actions cache for weights & packages).
   - No Hugging Face GPU Space quota needed!
   - Triggers **automatically** whenever you upload a `.png` / `.jpg` / `.webp` into **`input/`**.
   - Saves `<image-name>.glb` into **`download/`** (and attaches it as a workflow artifact).
   - Uses **TripoSR** (`stabilityai/TripoSR`, MIT license, ungated) with `torchmcubes` cleanly replaced by prebuilt `scikit-image` marching cubes so there are no C++/CUDA compile errors, plus optional mobile-friendly triangle reduction (`fast-simplification`).

2. **Manual Heavy Lane — Hugging Face ZeroGPU (`HF Heavy 3D (ZeroGPU)`)**
   - For heavier, sharper, textured PBR assets that would be too slow on CPU.
   - Trigger manually under **Actions → HF Heavy 3D (ZeroGPU) → Run workflow** and pick:
     - `hunyuan21` (`tencent/Hunyuan3D-2.1`) — best geometry + textures
     - `triposg` (`VAST-AI/TripoSG`) — fast geometry + optional face reduction
     - `triposr` (`Pheerakarn/TripoSR`) — live ZeroGPU mirror

## Quick Start
1. Open **`input/`** → **Add file → Upload files** → drop a tightly cropped `.png` of your object → commit to `main`.
2. Open **Actions → Local CPU 3D (TripoSR)** and wait for the green checkmark.
   - First run downloads & caches CPU PyTorch + TripoSR weights (~3.5 GB total), so it takes longer.
   - Later runs restore the cache in ~30 seconds and run inference directly.
3. Open **`download/`** to grab your `<name>.glb` file (or download from **Artifacts**).

## Optional Secret (`HF_TOKEN`)
- Local CPU TripoSR is **ungated** and works without a token, though adding a Hugging Face **Read** token under **Settings → Secrets and variables → Actions → `HF_TOKEN`** avoids Hub rate limits and unlocks 5 min/day ZeroGPU quota for the **HF Heavy 3D** workflow.

## Honest Limits
- Because this repo is **private**, GitHub Actions minutes count against your monthly free quota (2,000 min/month on Free accounts; public repos have unlimited standard minutes).
- TripoSR on CPU produces **vertex-colored** `.glb` meshes (good for props and prototypes), not baked PBR texture maps. Use **HF Heavy 3D (`hunyuan21`)** when you want crisp textured PBR assets.
- GitHub evicts unused Actions caches after 7 days, so if you go more than a week between runs, the next run will re-download the cached weights.
