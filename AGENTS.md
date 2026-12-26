# Agent Guidelines — HF_3d

**Copyright (c) 2026 Tamal Mitra (`tamalmitra1@gmail.com`) — All Rights Reserved.**  
**Proprietary — NOT open source.** Do not re-license, strip attribution, or redistribute.

## Safe Rules for AI Agents Working in This Repo
1. **Never commit secrets or API tokens** to any file in this repo.
2. **Respect push cooldown:** Wait **20–30 seconds** between consecutive pushes to `main`.
3. **Never delete `download/` or `input/` files manually** unless verified archived in the private vault (`wb-in/Open_Asset`) and older than 24 hours.
4. **Source image standard (`input/<name>.png`):**
   - Single isolated subject centered on a **pure flat `#FFFFFF` background** with generous margins.
   - Straight-on orthographic front elevation, zero drop shadow, zero glossy glass glare, zero text.
   - Avoid multi-item sheets and transparent/glass containers.
5. **Recommended SF3D workflow (`local-cpu-sf3d.yml`):**
   - Include `[skip-triposr]` in commit messages when uploading images strictly for SF3D.
   - Use `texture_resolution="512"`, `remesh_option="none"`, `smooth_iters="6"`, `color_saturation="1.45"`, `color_contrast="1.08"`, `max_metallic="0.22"`, `min_roughness="0.48"`.
   - Do not modify or remove the UV gutter bleed / black-triangle healer inside `run_sf3d_cpu.py`.
6. **Private Continuity & Post-Processing:**
   - Full internal engineering memory, proprietary HD texture projection scripts, and private agent instructions live exclusively in `wb-in/Open_Asset/.internal/AGENTS.md` — never copy those files into this public repo.
   - `vault-sync.yml` runs automatically after successful `Local CPU 3D` runs when `VAULT_TOKEN` is configured, executing backup, HD projection, preview rendering, and safe 24h cleanup from `wb-in/Open_Asset/scripts/`.
