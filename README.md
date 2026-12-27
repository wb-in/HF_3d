# HF_3d — SF3D 3D Asset Factory (with Auto Optimization)

Upload an image to **`input/`** and run **`Local CPU 3D (SF3D)`**.
When SF3D finishes, **`Vault Sync & 24h Cleanup`** runs automatically and saves every finished tier into `wb-in/Open_Asset/assets/<name>/`:

1. **`<name>_sf3d.glb`** — Raw Stable Fast 3D output
2. **`<name>_sf3d_hd.glb`** — Crisp HD texture projection (single-view OR **full 6-view** for turnaround sheets!)
3. **`<name>_sf3d_game.glb`** — Headless **Blender 5.0.1** polish (hole-free cleanup, grounded floor pivot, max 15,000 tris, soft Ambient Occlusion crevice shadows)
4. **`<name>_sf3d_mobile.glb`** — **Meshoptimizer `gltfpack`** compressed mobile copy (~5–6× smaller, for Unity/Godot/Unreal/web)
5. **`preview.jpg`** — Smooth 4-angle preview image (`FRONT`, `HERO 3/4`, `RIGHT`, `BACK`)

> Old **TripoSR** has been removed; this pipeline is now **SF3D-only**.

---

## Best Results: Feed a Clean 6-View Turnaround Sheet (Option A)

You can upload **either**:
- **Single image** (e.g. `goblin_king.png`) — fast, sharp front view; SF3D guesses the back.
- **6-view turnaround sheet** (e.g. `dragon_mv_sheet.png`) — **best quality from every angle!** Our pipeline automatically:
  1. Crops the **top-left `FRONT`** panel for SF3D to build the 3D shape.
  2. Splits **`FRONT`**, **`LEFT`**, **`RIGHT`**, **`BACK`**, **`TOP`**, and **`BOTTOM`** cleanly (stripping text captions & thin divider lines).
  3. Paints **all 6 real views** onto the 3D model's `1024×1024` texture (automatically checking left/right & top/bottom orientation so swapped labels never paint backwards!).
  4. Runs Blender polish + soft AO + `gltfpack` compression + smooth preview render.

### Example: Good 6-View Turnaround Sheet (Demo)

![Good 6-View Turnaround Sheet Demo](docs/turnaround_demo.png)

### Required Layout (4 Columns × 2 Rows, Landscape ~16:9)

```text
+---------------+---------------+---------------+---------------+
|  FRONT VIEW   | LEFT PROFILE  | RIGHT PROFILE |   BACK VIEW   |
+---------------+---------------+---------------+---------------+
|   TOP VIEW    |  BOTTOM VIEW  | 3/4 (ignored) | Callouts (ign)|
+---------------+---------------+---------------+---------------+
```

| ✅ DO (Max Results) | ❌ DON'T (Hurts 3D Quality) |
|---|---|
| Pure white or clean light flat studio background | Dark scenes, room backgrounds, or **angled mirror-room photos** |
| Straight **orthographic** views (no camera tilt/perspective) | Tilted dramatic camera angles or cropped wings/horns |
| Same exact pose & proportions in every panel | Different wing positions or head angles per panel |
| Keep text labels cleanly **below** each panel | Text labels overlapping claws, wings, or tails |
| Matte-satin painted look (clear colors, soft lighting) | Blinding white glare spots, smoke, fire particles, or ground clutter |
| Use `_sheet` in filename (e.g. `my_boss_sheet.png`) | Uploading tiny blurry thumbnails (`< 700px` wide) |

### Copy-Paste Prompt for Generating Turnaround Sheets

```text
Orthographic 4x2 character turnaround model sheet of [YOUR SUBJECT], clean flat light-gray/white studio background (#F2F4F7), subtle thin grid dividers. Top row left-to-right: FRONT VIEW, LEFT PROFILE, RIGHT PROFILE, BACK VIEW. Bottom row left-to-right: TOP VIEW (DORSAL), BOTTOM VIEW (VENTRAL), 3/4 PERSPECTIVE, DETAIL CALLOUTS. Identical neutral standing pose, exact matching proportions, horns, wings, and tail across every orthographic view. Short small text labels strictly below each subject (never touching the body). Stylized hand-painted game-ready PBR matte-satin texture, zero harsh white glare, zero smoke, zero fire particles, zero floor shadows. 16:9 landscape high resolution.
```

> **Honest note:** SF3D itself only reads the single **FRONT** panel to build the 3D shape; the other 5 views sharpen and correct **every side's texture** (`FRONT`, `LEFT`, `RIGHT`, `BACK`, `TOP`, `BOTTOM`). For true AI multi-view *shape* fusion from all angles, a GPU-based generator (e.g. Hunyuan3D-2 Multi-View / InstantMesh / Unique3D) is required.

---

## Quick Setup (One-Time)

1. Accept the gated model license at `https://huggingface.co/stabilityai/stable-fast-3d`.
2. Add GitHub Secrets under **Settings → Secrets and variables → Actions**:
   - **`HF_TOKEN`**: Hugging Face Read token (for SF3D weights).
   - **`VAULT_TOKEN`**: Fine-grained GitHub token scoped to `wb-in/Open_Asset` (`Contents: Read and write`).
3. To pre-warm the CPU cache: open **Actions → Local CPU 3D (SF3D) → Run workflow**, enable **`cache_only`**, and run once.

> **Copyright:** Pipeline engineering & assets archived in `wb-in/Open_Asset` are **© 2026 Tamal Mitra — All Rights Reserved**.

## Generation limit
Each run can build up to **6 new models**. A larger run stops with a `BLOCKED` message.
For better depth, use a 3/4 view of your subject and turn `crop_sheet_front` off.

## Best input images
See [docs/INPUT_GUIDE.md](docs/INPUT_GUIDE.md) before adding an image.
