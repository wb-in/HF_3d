# Agent Guidelines — HF_3d

**Copyright (c) 2026 Tamal Mitra (`tamalmitra1@gmail.com`) — All Rights Reserved.**  
**Proprietary — NOT open source.** Do not re-license, strip attribution, or redistribute.

## Safe Rules for AI Agents Working in This Repo
1. **SF3D ONLY:** TripoSR has been permanently removed. Always generate via `local-cpu-sf3d.yml`.
2. **Never commit secrets or API tokens** to any file in this repo.
3. **Respect push cooldown:** Wait **20–30 seconds** between consecutive pushes to `main`.
4. **Never delete `download/` or `input/` files manually** unless verified archived in `wb-in/Open_Asset` and older than 24 hours.
5. **Source image standard (`input/<name>.png`):** Single isolated subject centered on pure flat `#FFFFFF` background, generous margins, 3/4 view for creatures and other deep subjects (front elevation only for flat ones), see `docs/INPUT_GUIDE.md`, zero drop shadow, zero glass glare, zero text.
6. **Recommended SF3D workflow (`local-cpu-sf3d.yml`):**
   - Use `texture_resolution="512"`, `remesh_option="none"`, `smooth_iters="6"`, `color_saturation="1.45"`, `color_contrast="1.08"`, `max_metallic="0.22"`, `min_roughness="0.48"`.
   - Do not modify or remove the UV gutter bleed / black-triangle healer inside `run_sf3d_cpu.py`.
7. **Automatic Post-Processing:**
   - After SF3D succeeds, `vault-sync.yml` automatically runs proprietary HD texture projection, headless **Blender auto-polish** (`*_sf3d_game.glb`), 4-angle `preview.jpg`, and safe 24h cleanup using `wb-in/Open_Asset/scripts/`.
   - Full internal instructions live privately in `wb-in/Open_Asset/.internal/AGENTS.md`.

## Generation Limit (mandatory)
- At most **6 new models per run**. `guard.py` blocks larger runs before SF3D is set up.
- Do not raise, bypass or remove the limit unless the repo owner asks.
- If blocked, tell the owner the message. Do not delete files to get past it.
- Start runs by hand. No loops, parallel runs or extra accounts.

## Making a better model
- Use a clear 3/4 view (single subject, plain background) with `crop_sheet_front` off.
- SF3D has no seed: vary the input image (angle, margin, sharpness), not the run count.
