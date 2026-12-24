# HF_3d — Upload PNG, Download 3D Model (.glb)

Upload a 2D image into **`input/`** on GitHub. A GitHub Action automatically sends it to a live Hugging Face ZeroGPU 3D Space and saves the finished **`.glb`** 3D model into **`download/`** (and also attaches it as a downloadable Actions Artifact).

## 1. One-Time Setup: Add Your Hugging Face Token
1. Go to **Settings → Secrets and variables → Actions → New repository secret**.
2. Name: `HF_TOKEN`
3. Value: your Hugging Face **Read** token (`hf_...`).

Without `HF_TOKEN`, calls still run anonymously on a smaller shared daily ZeroGPU quota (~2 min/day). Adding `HF_TOKEN` gives your account's full daily free quota (~5 min/day) and better queue priority.

## 2. Generate a 3D Model
1. Open the **`input/`** folder on GitHub.
2. Click **Add file → Upload files**, drop a tightly cropped `.png` (or `.jpg` / `.webp`), and commit to `main`.
3. Wait ~1–2 minutes for **Actions → Image to 3D Asset** to turn green.
4. Open the **`download/`** folder and download your `<image-name>.glb` file (or grab it from the workflow run's **Artifacts** section).

## 3. Switch 3D Model Backends (Manual Run)
Go to **Actions → Image to 3D Asset → Run workflow** to pick a backend:
- **`triposr`** (default) — `Pheerakarn/TripoSR` (fast ZeroGPU mirror). Note: the official `stabilityai/TripoSR` Space is currently in `RUNTIME_ERROR` on Hugging Face, so this setup points to a live working ZeroGPU copy.
- **`hunyuan21`** — `tencent/Hunyuan3D-2.1` (slower, noticeably higher quality with textures and optional triangle reduction via `simplify_mesh` + `target_faces`).
- **`triposg`** — `VAST-AI/TripoSG` (fast geometry generation with optional face simplification).

You can also override the Space ID anytime by setting the `SPACE_ID` environment variable when running `generate_3d.py` locally:

```bash
pip install -r requirements.txt
export HF_TOKEN="hf_your_token_here"
python generate_3d.py --backend hunyuan21 --simplify true --target-faces 5000
```

## Notes
- Because this repository is **private**, GitHub Actions uses your monthly free minutes quota (2,000 min/month on Free accounts). Public repos get unlimited standard minutes.
- Existing `.glb` files in `download/` are skipped automatically unless you run manually with `force_rebuild` checked.
