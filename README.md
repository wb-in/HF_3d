# HF_3d — Cached Local CPU 3D (TripoSR + SF3D) + HF Heavy Fallback

This repository has **three workflows**:

1. **`Local CPU 3D (TripoSR)`** *(automatic on upload to `input/`)*
   - Runs **TripoSR** (`stabilityai/TripoSR`, MIT, **ungated**) 100% locally inside GitHub Actions CPU.
   - Replaces `torchmcubes` with prebuilt `scikit-image` marching cubes (no C++/CUDA compile errors).
   - Outputs vertex-colored `<name>.glb` into **`download/`** (with optional mobile triangle reduction via `fast-simplification`).
   - Caches source, pip wheels, `model.ckpt` (~1.6 GB), and `u2net.onnx` (~0.17 GB) in GitHub's 10 GB Actions cache.

2. **`Local CPU 3D (SF3D)`** *(manual Run workflow)*
   - Runs **Stable Fast 3D** (`stabilityai/stable-fast-3d`) 100% locally inside GitHub Actions CPU (`SF3D_USE_CPU=1`).
   - Compiles pure-CPU OpenMP `texture_baker` & `uv_unwrapper` once with `USE_NATIVE_ARCH=0` and caches the entire `.sf3d_venv` + weights (`model.safetensors` ~3.8 GB + `facebook/dinov2-large` ~1.2 GB + `u2net.onnx`) in GitHub's 10 GB Actions cache for fast repeat runs.
   - Outputs textured, UV-unwrapped `<name>_sf3d.glb` into **`download/`**.
   - **One-time setup required for SF3D (gated model):**
     1. Log in to Hugging Face and click **Agree and access repository** at `https://huggingface.co/stabilityai/stable-fast-3d`.
     2. Add your Hugging Face **Read** token under **Settings → Secrets and variables → Actions → `HF_TOKEN`**.

3. **`HF Heavy 3D (ZeroGPU)`** *(manual Run workflow)*
   - Calls live public Hugging Face ZeroGPU Spaces (`hunyuan21`, `triposg`, or `triposr` mirror) for heavier textured PBR assets.

## How to Pre-Warm Both Caches
1. **TripoSR:** Open **Actions → Local CPU 3D (TripoSR) → Run workflow**, check **`cache_only`**, and run.
2. **SF3D:** (After accepting the HF license and adding `HF_TOKEN`) Open **Actions → Local CPU 3D (SF3D) → Run workflow**, check **`cache_only`**, and run.

> Why Actions Cache instead of committing weights directly to git? GitHub rejects regular files over 100 MB (`TripoSR` is ~1.6 GB and `SF3D` is ~3.8 GB). Note that GitHub's Actions cache holds up to 10 GB compressed and evicts entries unused for 7 days.
