"""Run Stable Fast 3D (SF3D) 100% locally on CPU inside GitHub Actions.

Includes:
  - Square-aspect image guard (prevents squashing when remove_bg=false)
  - UV-preserving Math 3D Refinement:
      * Degenerate/zero-area triangle cleanup
      * Position-welded 3D connected-component floater removal (keeps UV islands intact)
      * Position-welded Taubin anti-shrink smoothing with displacement safety clamp
      * Verified outward winding (fixes blind invert() risk)
      * Seam-continuous area-weighted smooth vertex normals
  - Color & PBR Material Enhancement:
      * 3D-neighbor UV healer for pure-black unbaked gutter triangles (prevents black speckles)
      * 8-pass UV gutter color bleed (prevents dark seam edges in mipmaps/filtering)
      * Vibrance-weighted saturation boost + gentle contrast/brightness & shadow lift
      * Lossless PNG baseColorTexture (eliminates JPEG chroma subsampling blur)
      * Metallic/roughness safety caps (prevents non-metals turning dull shiny grey)
      * Explicit alphaMode="OPAQUE" and doubleSided=True
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from collections import deque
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


def pad_to_square_rgba(img: Image.Image) -> Image.Image:
    w, h = img.size
    if w == h:
        return img
    side = max(w, h)
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    canvas.paste(img, ((side - w) // 2, (side - h) // 2))
    return canvas


def isolate_primary_subject(rgba: Image.Image, label_prefix: str = "[sheet-guard]") -> Image.Image:
    """Detect side-by-side turnaround sheets (e.g. Front + Back) and keep the primary front subject."""
    arr = np.array(rgba, dtype=np.uint8, copy=True)
    h, w = arr.shape[:2]
    alpha_mask = arr[:, :, 3] > 128
    col_sum = alpha_mask.sum(axis=0)
    active = col_sum >= max(4, int(h * 0.02))

    runs: list[tuple[int, int]] = []
    in_run = False
    start = 0
    for x in range(w):
        if active[x] and not in_run:
            start = x
            in_run = True
        elif not active[x] and in_run:
            runs.append((start, x))
            in_run = False
    if in_run:
        runs.append((start, w))

    merge_gap = max(2, int(w * 0.012))
    merged: list[tuple[int, int]] = []
    for r0, r1 in runs:
        if merged and (r0 - merged[-1][1]) <= merge_gap:
            merged[-1] = (merged[-1][0], r1)
        else:
            merged.append((r0, r1))

    if len(merged) <= 1:
        return rgba

    scored = [(r0, r1, r1 - r0, int(alpha_mask[:, r0:r1].sum())) for r0, r1 in merged]
    max_px = max(s[3] for s in scored)
    significant = [s for s in scored if s[2] >= max(16, int(w * 0.12)) and s[3] >= int(max_px * 0.25)]
    if len(significant) <= 1:
        return rgba

    left = significant[0]
    chosen = left if left[3] >= int(max_px * 0.65) else max(significant, key=lambda s: s[3])
    pad = max(4, int(w * 0.01))
    keep0 = max(0, chosen[0] - pad)
    keep1 = min(w, chosen[1] + pad)

    print(
        f"  {label_prefix} Detected {len(significant)} separate subjects side-by-side "
        f"(likely a Front/Back sheet). Isolating x=[{keep0}..{keep1}] so it does not flatten into one slab!"
    )
    arr[:, :keep0, 3] = 0
    arr[:, keep1:, 3] = 0
    return Image.fromarray(arr, mode="RGBA")



def crop_turnaround_front(img: Image.Image, image_name: str = "") -> Image.Image:
    """If input is a wide 4x2 orthographic turnaround sheet, isolate its top-left FRONT panel."""
    w, h = img.size
    if w < int(h * 1.45) or w < 700 or h < 400:
        return img
    arr = np.array(img.convert("RGB"))
    border = np.concatenate(
        [arr[:8, :].reshape(-1, 3), arr[-8:, :].reshape(-1, 3), arr[:, :8].reshape(-1, 3), arr[:, -8:].reshape(-1, 3)],
        axis=0,
    )
    bg = np.median(border, axis=0)
    is_light_studio = float(bg.mean()) >= 185 and float(np.ptp(bg)) <= 35
    name_hint = any(k in image_name.lower() for k in ("sheet", "turnaround", "multiview", "ortho"))
    if not is_light_studio:
        return img

    # Detect horizontal gap near middle (between top row and bottom row).
    diff = np.abs(arr.astype(np.int16) - bg.astype(np.int16)).max(axis=2)
    sat = np.ptp(arr.astype(np.int16), axis=2)
    fg = ~((diff < 20) | ((sat < 14) & (arr.mean(axis=2) > 195)))
    row_mean = fg.mean(axis=1)
    y_lo, y_hi = int(h * 0.44), int(h * 0.56)
    y_split = y_lo + int(np.argmin(row_mean[y_lo:y_hi]))
    top_col = fg[:y_split, :].mean(axis=0)
    x_lo, x_hi = int(w * 0.21), int(w * 0.29)
    x_split = x_lo + int(np.argmin(top_col[x_lo:x_hi]))

    # Require a quiet gap separating top/bottom & col1/col2 before auto-cropping non-hinted images.
    if not name_hint and (row_mean[y_split] > 0.08 or top_col[x_split] > 0.08):
        return img

    px = max(4, int(x_split * 0.03))
    py = max(4, int(y_split * 0.03))
    py_bot = max(py, int(y_split * 0.14))
    crop = img.crop((px, py, x_split - px, y_split - py_bot))
    print(
        f"  [Turnaround Sheet] Detected 4x2 grid in '{image_name}' ({w}x{h}) -> "
        f"isolated FRONT panel ({crop.size[0]}x{crop.size[1]}) for SF3D."
    )
    return crop


def prepare_image(
    image_path: Path,
    remove_bg: bool,
    crop_sheet_front: bool,
    foreground_ratio: float,
    rembg_session,
) -> Image.Image:
    from sf3d.utils import remove_background, resize_foreground

    with Image.open(image_path) as opened:
        img = opened.copy().convert("RGBA")

    if crop_sheet_front:
        img = crop_turnaround_front(img, image_path.name)

    if not remove_bg:
        alpha = np.array(img)[..., 3]
        if crop_sheet_front and np.any(alpha < 250) and np.any(alpha > 0):
            img = isolate_primary_subject(img)
        return pad_to_square_rgba(img)

    rgba = remove_background(img, rembg_session)
    if rgba.mode != "RGBA":
        rgba = rgba.convert("RGBA")

    alpha = np.array(rgba)[..., 3]
    if not np.any(alpha > 0):
        raise RuntimeError(
            f"Background removal produced a completely empty mask for '{image_path.name}'. "
            "Upload a clearer image or run with remove_bg=false."
        )

    if crop_sheet_front:
        rgba = isolate_primary_subject(rgba)

    clamped_ratio = max(0.5, min(0.95, float(foreground_ratio)))
    return resize_foreground(rgba, clamped_ratio)


def _compute_signed_volume_and_outward(verts: np.ndarray, faces: np.ndarray) -> tuple[float, float]:
    """Compute signed volume (divergence theorem) & fraction of centroid-outward faces."""
    if len(faces) == 0:
        return 0.0, 1.0
    centroid = verts.mean(axis=0)
    a = verts[faces[:, 0]] - centroid
    b = verts[faces[:, 1]] - centroid
    c = verts[faces[:, 2]] - centroid
    cross_bc = np.cross(b, c)
    signed_vol = float(np.einsum("ij,ij->i", a, cross_bc).sum() / 6.0)

    e1 = b - a
    e2 = c - a
    fn = np.cross(e1, e2)
    fc = (a + b + c) / 3.0
    outward_ratio = float((np.einsum("ij,ij->i", fn, fc) > 0.0).mean())
    return signed_vol, outward_ratio


def _weld_vertices(verts: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """Weld spatially coinciding UV-split vertices without modifying float precision."""
    keys = np.round(verts / tol).astype(np.int64)
    _unique_keys, first_idx, inv = np.unique(
        keys, axis=0, return_index=True, return_inverse=True
    )
    return verts[first_idx].copy(), inv.astype(np.int64)


def _remove_3d_floaters(
    w_faces: np.ndarray,
    num_w_verts: int,
    min_ratio: float = 0.015,
) -> tuple[np.ndarray, int, int]:
    """Union-find connected components on WELDED 3D graph so UV seams never break."""
    if len(w_faces) == 0:
        return np.ones(0, dtype=bool), 0, 0

    parent = list(range(num_w_verts))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra = find(a)
        rb = find(b)
        if ra != rb:
            parent[ra] = rb

    for fa, fb, fc in w_faces.tolist():
        union(fa, fb)
        union(fb, fc)

    roots = np.fromiter((find(fa) for fa in w_faces[:, 0].tolist()), dtype=np.int64, count=len(w_faces))
    uniq_roots, counts = np.unique(roots, return_counts=True)
    max_count = int(counts.max())
    threshold = max(25, int(max_count * min_ratio))
    keep_roots = set(uniq_roots[counts >= threshold].tolist())
    keep_mask = np.fromiter((r in keep_roots for r in roots.tolist()), dtype=bool, count=len(roots))
    return keep_mask, int(len(uniq_roots)), int(len(keep_roots))


def _taubin_smooth_welded(
    w_verts: np.ndarray,
    w_faces: np.ndarray,
    iterations: int,
    bbox_diag: float,
    lamb: float = 0.50,
    nu: float = -0.53,
) -> np.ndarray:
    """Anti-shrink Taubin smoothing on welded 3D vertices with displacement safety clamp."""
    if iterations <= 0 or len(w_faces) == 0:
        return w_verts

    # Build unique undirected welded edge list (u, v) and mirrored (v, u)
    e01 = np.sort(w_faces[:, [0, 1]], axis=1)
    e12 = np.sort(w_faces[:, [1, 2]], axis=1)
    e20 = np.sort(w_faces[:, [2, 0]], axis=1)
    edges = np.vstack((e01, e12, e20))
    edges = edges[edges[:, 0] != edges[:, 1]]
    if len(edges) == 0:
        return w_verts
    edges = np.unique(edges, axis=0)

    src = np.concatenate((edges[:, 0], edges[:, 1]))
    dst = np.concatenate((edges[:, 1], edges[:, 0]))
    n_verts = len(w_verts)
    deg = np.bincount(src, minlength=n_verts).astype(np.float64)
    has_nbr = deg > 0
    inv_deg = np.zeros(n_verts, dtype=np.float64)
    inv_deg[has_nbr] = 1.0 / deg[has_nbr]

    orig = w_verts.copy()
    cur = w_verts.astype(np.float64, copy=True)
    nbr_sum = np.empty_like(cur)

    for _ in range(iterations):
        for factor in (lamb, nu):
            nbr_sum.fill(0.0)
            np.add.at(nbr_sum, src, cur[dst])
            avg = nbr_sum * inv_deg[:, None]
            cur[has_nbr] += factor * (avg[has_nbr] - cur[has_nbr])

    # Clamp maximum displacement per vertex so thin parts never pinch/collapse
    max_disp = max(bbox_diag * 0.012, 1e-5)
    delta = cur - orig
    dist = np.linalg.norm(delta, axis=1, keepdims=True)
    scale = np.where(dist > max_disp, max_disp / np.maximum(dist, 1e-12), 1.0)
    return (orig + delta * scale).astype(np.float32)


def _compute_welded_smooth_normals(
    w_verts: np.ndarray,
    w_faces: np.ndarray,
) -> np.ndarray:
    """Area-weighted smooth vertex normals on the welded 3D graph (no UV seam creases)."""
    w_normals = np.zeros((len(w_verts), 3), dtype=np.float64)
    if len(w_faces) == 0:
        w_normals[:, 1] = 1.0
        return w_normals.astype(np.float32)

    v0 = w_verts[w_faces[:, 0]].astype(np.float64)
    v1 = w_verts[w_faces[:, 1]].astype(np.float64)
    v2 = w_verts[w_faces[:, 2]].astype(np.float64)
    fn = np.cross(v1 - v0, v2 - v0)

    np.add.at(w_normals, w_faces[:, 0], fn)
    np.add.at(w_normals, w_faces[:, 1], fn)
    np.add.at(w_normals, w_faces[:, 2], fn)

    norms = np.linalg.norm(w_normals, axis=1, keepdims=True)
    good = norms[:, 0] > 1e-12
    w_normals[good] /= norms[good]
    w_normals[~good] = np.array([0.0, 1.0, 0.0])
    return w_normals.astype(np.float32)


def _compact_mesh(
    verts: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    used = np.unique(faces)
    remap = np.full(len(verts), -1, dtype=np.int64)
    remap[used] = np.arange(len(used), dtype=np.int64)
    out_verts = verts[used]
    out_uvs = uvs[used] if uvs is not None else None
    out_faces = remap[faces]
    return out_verts, out_faces, out_uvs


def _dilate_uv_gutters_u8(
    rgb_u8: np.ndarray,
    passes: int = 8,
    black_thresh: int = 4,
) -> tuple[np.ndarray, int]:
    """Bleed painted UV island border colors into pure-black unmapped gutters (no wrap-around)."""
    out = np.asarray(rgb_u8, dtype=np.uint8).copy()
    if out.ndim != 3 or out.shape[2] < 3 or passes <= 0:
        return out, 0

    valid = out[:, :, :3].max(axis=-1) > black_thresh
    if not np.any(valid) or np.all(valid):
        return out, 0

    total_filled = 0
    h, w = valid.shape
    zero_i32 = np.int32(0)
    work = out[:, :, :3].astype(np.int32)
    for _ in range(int(passes)):
        empty = ~valid
        if not np.any(empty):
            break

        acc = np.zeros((h, w, 3), dtype=np.int32)
        cnt = np.zeros((h, w), dtype=np.int32)

        # 4-neighbor slices (avoids wrap-around bleeding across opposite UV atlas borders)
        v_up = valid[:-1, :]
        acc[1:, :] += np.where(v_up[:, :, None], work[:-1, :, :], zero_i32)
        cnt[1:, :] += v_up.astype(np.int32)

        v_dn = valid[1:, :]
        acc[:-1, :] += np.where(v_dn[:, :, None], work[1:, :, :], zero_i32)
        cnt[:-1, :] += v_dn.astype(np.int32)

        v_lt = valid[:, :-1]
        acc[:, 1:] += np.where(v_lt[:, :, None], work[:, :-1, :], zero_i32)
        cnt[:, 1:] += v_lt.astype(np.int32)

        v_rt = valid[:, 1:]
        acc[:, :-1] += np.where(v_rt[:, :, None], work[:, 1:, :], zero_i32)
        cnt[:, :-1] += v_rt.astype(np.int32)

        fill_mask = empty & (cnt > 0)
        if not np.any(fill_mask):
            break

        c_fill = cnt[fill_mask][:, None]
        work[fill_mask] = (acc[fill_mask] + (c_fill // 2)) // c_fill
        valid[fill_mask] = True
        total_filled += int(fill_mask.sum())

    out[:, :, :3] = np.clip(work, 0, 255).astype(np.uint8)
    return out, total_filled


def _heal_unbaked_uv_triangles(
    verts: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray | None,
    w_faces: np.ndarray,
    inv: np.ndarray,
    base_rgb_u8: np.ndarray | None,
    black_thresh: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray, int, int, int]:
    """Repair pure-black unbaked UV gutter triangles using nearest painted 3D neighbor UVs.

    Only affected triangle corners are duplicated so all painted triangles remain untouched.
    """
    if uvs is None or base_rgb_u8 is None or len(faces) == 0:
        return verts, faces, uvs, inv, 0, 0, 0

    h, w = base_rgb_u8.shape[:2]
    if h == 0 or w == 0:
        return verts, faces, uvs, inv, 0, 0, 0

    rgb = base_rgb_u8[:, :, :3]

    def _sample_black(pts_uv: np.ndarray, flip_v: bool) -> np.ndarray:
        u = np.clip(pts_uv[:, 0], 0.0, 1.0 - 1e-6)
        v = np.clip(pts_uv[:, 1], 0.0, 1.0 - 1e-6)
        if flip_v:
            v = 1.0 - v
        x = np.clip((u * w).astype(np.int64), 0, w - 1)
        y = np.clip((v * h).astype(np.int64), 0, h - 1)
        return rgb[y, x].max(axis=-1) <= black_thresh

    def _bad_face_mask(cur_faces: np.ndarray, cur_uvs: np.ndarray, flip_v: bool) -> np.ndarray:
        uv0 = cur_uvs[cur_faces[:, 0]]
        uv1 = cur_uvs[cur_faces[:, 1]]
        uv2 = cur_uvs[cur_faces[:, 2]]
        uvc = (uv0 + uv1 + uv2) / 3.0
        m01 = (uv0 + uv1) * 0.5
        m12 = (uv1 + uv2) * 0.5
        m20 = (uv2 + uv0) * 0.5
        return (
            _sample_black(uvc, flip_v)
            | _sample_black(uv0, flip_v)
            | _sample_black(uv1, flip_v)
            | _sample_black(uv2, flip_v)
            | _sample_black(m01, flip_v)
            | _sample_black(m12, flip_v)
            | _sample_black(m20, flip_v)
        )

    # Auto-detect V-axis convention between in-memory trimesh UVs and image rows
    uv_cent = (uvs[faces[:, 0]] + uvs[faces[:, 1]] + uvs[faces[:, 2]]) / 3.0
    cnt_flip = int(_sample_black(uv_cent, flip_v=True).sum())
    cnt_raw = int(_sample_black(uv_cent, flip_v=False).sum())
    flip_v = cnt_flip <= cnt_raw
    best_cent_bad = min(cnt_flip, cnt_raw)

    # Safety guard: skip if >25% of faces look black (e.g., genuinely black object)
    if best_cent_bad > int(len(faces) * 0.25):
        print(
            f"  [color] Skipping black-UV heal (flip_bad={cnt_flip}, raw_bad={cnt_raw} "
            f"exceeds 25% of {len(faces)} tris)"
        )
        return verts, faces, uvs, inv, best_cent_bad, 0, best_cent_bad

    bad_mask = _bad_face_mask(faces, uvs, flip_v)
    bad_before = int(bad_mask.sum())
    if bad_before == 0:
        return verts, faces, uvs, inv, 0, 0, 0

    if bad_before >= len(faces):
        return verts, faces, uvs, inv, bad_before, 0, bad_before

    # Build welded 3D edge adjacency (keeps UV seams connected across the 3D surface)
    edge_to_faces: dict[tuple[int, int], list[int]] = {}
    wf_list = w_faces.tolist()
    for fi, (a, b, c) in enumerate(wf_list):
        e0 = (a, b) if a < b else (b, a)
        e1 = (b, c) if b < c else (c, b)
        e2 = (c, a) if c < a else (a, c)
        edge_to_faces.setdefault(e0, []).append(fi)
        edge_to_faces.setdefault(e1, []).append(fi)
        edge_to_faces.setdefault(e2, []).append(fi)

    adj: list[list[int]] = [[] for _ in range(len(faces))]
    for inc in edge_to_faces.values():
        if 1 < len(inc) <= 16:
            for i in inc:
                for j in inc:
                    if i != j:
                        adj[i].append(j)

    # Multi-source BFS from painted boundary faces to every bad triangle
    donor = np.full(len(faces), -1, dtype=np.int64)
    good_indices = np.flatnonzero(~bad_mask)
    donor[good_indices] = good_indices

    queue: deque[int] = deque()
    bad_list = bad_mask.tolist()
    for gi in good_indices.tolist():
        if any(bad_list[nb] for nb in adj[gi]):
            queue.append(gi)

    while queue:
        cur = queue.popleft()
        src = int(donor[cur])
        for nb in adj[cur]:
            if donor[nb] == -1:
                donor[nb] = src
                queue.append(nb)

    # Fallback: vertex-welded BFS for any remaining bad triangle (e.g. pinch corner)
    remaining = np.flatnonzero(donor == -1)
    if len(remaining) > 0:
        vert_to_faces: dict[int, list[int]] = {}
        for fi, (a, b, c) in enumerate(wf_list):
            vert_to_faces.setdefault(a, []).append(fi)
            vert_to_faces.setdefault(b, []).append(fi)
            vert_to_faces.setdefault(c, []).append(fi)
        vqueue: deque[int] = deque()
        seen_seed: set[int] = set()
        for bi in remaining.tolist():
            a, b, c = wf_list[bi]
            for wv in (a, b, c):
                for nb in vert_to_faces.get(wv, ()):
                    if donor[nb] != -1 and nb not in seen_seed:
                        seen_seed.add(nb)
                        vqueue.append(nb)
        while vqueue:
            cur = vqueue.popleft()
            src = int(donor[cur])
            a, b, c = wf_list[cur]
            for wv in (a, b, c):
                for nb in vert_to_faces.get(wv, ()):
                    if donor[nb] == -1:
                        donor[nb] = src
                        vqueue.append(nb)

    # Duplicate ONLY corners of remapped bad triangles so painted triangles are untouched
    bad_indices = np.flatnonzero(bad_mask)
    new_verts_list: list[np.ndarray] = []
    new_uvs_list: list[np.ndarray] = []
    new_inv_list: list[np.ndarray] = []
    out_faces = faces.copy()
    next_vid = len(verts)
    remapped = 0

    for bi in bad_indices.tolist():
        d = int(donor[bi])
        if d < 0:
            continue
        f_bad = out_faces[bi]
        donor_uv = uvs[faces[d]].mean(axis=0).astype(np.float32)

        new_verts_list.append(verts[f_bad])
        new_uvs_list.append(np.repeat(donor_uv[None, :], 3, axis=0))
        new_inv_list.append(inv[f_bad])
        out_faces[bi] = np.array([next_vid, next_vid + 1, next_vid + 2], dtype=np.int64)
        next_vid += 3
        remapped += 1

    if remapped > 0:
        out_verts = np.vstack((verts, *new_verts_list))
        out_uvs = np.vstack((uvs, *new_uvs_list))
        out_inv = np.concatenate((inv, *new_inv_list))
    else:
        out_verts, out_uvs, out_inv = verts, uvs, inv

    black_after = int(_bad_face_mask(out_faces, out_uvs, flip_v).sum())
    print(
        f"  [color] Healed {remapped} unbaked black UV tris "
        f"(black_tris {bad_before} -> {black_after}, flip_v={flip_v})"
    )
    return out_verts, out_faces, out_uvs, out_inv, bad_before, remapped, black_after


def enhance_albedo_and_material(
    material,
    *,
    saturation: float,
    contrast: float,
    brightness: float,
    max_metallic: float,
    min_roughness: float,
    tex_res: int,
):
    """Enhance SF3D baked albedo saturation/vibrance/contrast & fix PBR washout."""
    from trimesh.visual.material import PBRMaterial

    orig_base = getattr(material, "baseColorTexture", None)
    orig_normal = getattr(material, "normalTexture", None)
    raw_metallic = float(getattr(material, "metallicFactor", 0.0) or 0.0)
    raw_roughness = float(getattr(material, "roughnessFactor", 0.65) or 0.65)

    enhanced_base = None
    if orig_base is not None:
        rgb_u8 = np.asarray(orig_base.convert("RGB"), dtype=np.uint8)
        rgb = rgb_u8.astype(np.float32) / 255.0

        # Protect pure-black unmapped UV gutters
        valid = rgb.max(axis=-1) > 0.018
        if np.any(valid):
            vp = rgb[valid]
            cmax_b = vp.max(axis=-1)
            cmin_b = vp.min(axis=-1)
            sat_b = float(((cmax_b - cmin_b) / np.maximum(cmax_b, 1e-6)).mean())
            luma_b = 0.2126 * vp[:, 0] + 0.7152 * vp[:, 1] + 0.0722 * vp[:, 2]
            avg_lum_b = float(luma_b.mean())
            med_lum_b = float(np.median(luma_b))

            out = vp.copy()
            # Gentle bounded shadow lift only if texture baked slightly dark
            gamma = 1.0
            if 0.08 < med_lum_b < 0.44:
                gamma = float(np.clip(np.log(0.44) / np.log(med_lum_b), 0.86, 1.0))
                out = np.power(np.clip(out, 0.0, 1.0), gamma)

            # Contrast pivot + subtle brightness lift
            out = (out - 0.5) * contrast + 0.5
            out = out * brightness
            out = np.clip(out, 0.0, 1.0)

            # Vibrance-weighted saturation boost (keeps neutrals grey & avoids neon clipping)
            luma = (0.2126 * out[:, 0] + 0.7152 * out[:, 1] + 0.0722 * out[:, 2])[:, None]
            cmax = out.max(axis=-1, keepdims=True)
            cmin = out.min(axis=-1, keepdims=True)
            sat_norm = (cmax - cmin) / np.maximum(cmax, 1e-6)
            boost = 1.0 + (saturation - 1.0) * (1.0 - 0.50 * sat_norm)
            out = np.clip(luma + (out - luma) * boost, 0.0, 1.0)

            cmax_a = out.max(axis=-1)
            cmin_a = out.min(axis=-1)
            sat_a = float(((cmax_a - cmin_a) / np.maximum(cmax_a, 1e-6)).mean())
            avg_lum_a = float((0.2126 * out[:, 0] + 0.7152 * out[:, 1] + 0.0722 * out[:, 2]).mean())

            rgb[valid] = out
            print(
                f"  [color] Albedo enhanced: avg_sat {sat_b:.3f} -> {sat_a:.3f}, "
                f"avg_lum {avg_lum_b:.3f} -> {avg_lum_a:.3f} "
                f"(sat={saturation:.2f}x, contrast={contrast:.2f}, gamma={gamma:.2f}, PNG)"
            )

        out_u8 = np.clip(rgb * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
        out_u8, filled_px = _dilate_uv_gutters_u8(out_u8, passes=8, black_thresh=4)
        if filled_px > 0:
            print(f"  [color] UV gutter bleed: filled {filled_px} black border pixels (8 passes)")
        enhanced_base = Image.fromarray(out_u8, mode="RGB")
        # Lossless PNG eliminates JPEG 4:2:0 chroma blur & color dulling
        enhanced_base.format = "PNG"

    normal_tex = None
    if orig_normal is not None:
        nrm_arr = np.array(orig_normal.convert("RGB"), dtype=np.uint8, copy=True)
        # Replace pure-black UV gutters with flat neutral tangent normal (128,128,255)
        # so GPU mipmaps along UV seams never shade dark or inside-out
        gutter = (nrm_arr[:, :, 0] < 4) & (nrm_arr[:, :, 1] < 4) & (nrm_arr[:, :, 2] < 4)
        if np.any(gutter):
            nrm_arr[gutter] = np.array([128, 128, 255], dtype=np.uint8)
        normal_tex = Image.fromarray(nrm_arr, mode="RGB")
        normal_tex.format = "PNG" if tex_res <= 512 else "JPEG"

    metallic = float(np.clip(min(raw_metallic, max_metallic), 0.0, 1.0))
    roughness = float(np.clip(max(raw_roughness, min_roughness), 0.0, 1.0))
    print(
        f"  [color] PBR factors: metallic {raw_metallic:.3f} -> {metallic:.3f} (cap={max_metallic:.2f}), "
        f"roughness {raw_roughness:.3f} -> {roughness:.3f} (min={min_roughness:.2f}), "
        f"OPAQUE + doubleSided"
    )

    return PBRMaterial(
        baseColorTexture=enhanced_base,
        normalTexture=normal_tex,
        metallicFactor=metallic,
        roughnessFactor=roughness,
        alphaMode="OPAQUE",
        doubleSided=True,
    )


def refine_sf3d_mesh_uv_safe(
    mesh,
    *,
    smooth_iters: int,
    saturation: float,
    contrast: float,
    brightness: float,
    max_metallic: float,
    min_roughness: float,
    tex_res: int,
):
    """Apply UV-preserving Math 3D cleanup, smoothing, winding check & color enhancement."""
    import trimesh

    verts = np.asarray(mesh.vertices, dtype=np.float32).copy()
    faces = np.asarray(mesh.faces, dtype=np.int64).copy()
    uvs = getattr(mesh.visual, "uv", None)
    if uvs is not None:
        uvs = np.asarray(uvs, dtype=np.float32).copy()
    orig_mat = getattr(mesh.visual, "material", None)

    raw_v, raw_f = len(verts), len(faces)
    if raw_v == 0 or raw_f == 0:
        raise RuntimeError("SF3D produced an empty mesh.")

    # 1. Remove repeated-index & degenerate zero-area triangles (UV-safe)
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    area2 = np.einsum("ij,ij->i", cross, cross)
    distinct = (
        (faces[:, 0] != faces[:, 1])
        & (faces[:, 1] != faces[:, 2])
        & (faces[:, 0] != faces[:, 2])
    )
    keep_valid = distinct & (area2 > 1e-22)
    dropped_deg = int((~keep_valid).sum())
    faces = faces[keep_valid]
    verts, faces, uvs = _compact_mesh(verts, faces, uvs)

    # Compute spatial tolerance from bounding box diagonal
    bbox_min = verts.min(axis=0)
    bbox_max = verts.max(axis=0)
    bbox_diag = float(np.linalg.norm(bbox_max - bbox_min))
    weld_tol = max(bbox_diag * 1e-5, 1e-6)

    # 2. Weld spatially coinciding UV-split vertices & remove true 3D floater blobs
    w_verts, inv = _weld_vertices(verts, weld_tol)
    w_faces = inv[faces]
    keep_comp, total_comps, kept_comps = _remove_3d_floaters(w_faces, len(w_verts), min_ratio=0.002)
    dropped_floaters = int((~keep_comp).sum())
    if dropped_floaters > 0 and keep_comp.any():
        faces = faces[keep_comp]
        verts, faces, uvs = _compact_mesh(verts, faces, uvs)
        w_verts, inv = _weld_vertices(verts, weld_tol)
        w_faces = inv[faces]
    print(
        f"  [math-3d] Raw: {raw_v} verts / {raw_f} tris | dropped {dropped_deg} degenerate tris | "
        f"3D components: {total_comps} -> kept {kept_comps} (dropped {dropped_floaters} floater tris, "
        f"UV-split verts={len(verts)}, unique 3D verts={len(w_verts)})"
    )

    # 3. UV-preserving position-welded Taubin anti-shrink smoothing
    clamped_iters = max(0, min(30, int(smooth_iters)))
    if clamped_iters > 0:
        w_verts = _taubin_smooth_welded(w_verts, w_faces, clamped_iters, bbox_diag)
        verts = w_verts[inv]
        # Re-drop any tiny sliver triangles introduced by smoothing
        v0p = verts[faces[:, 0]]
        v1p = verts[faces[:, 1]]
        v2p = verts[faces[:, 2]]
        cp = np.cross(v1p - v0p, v2p - v0p)
        a2p = np.einsum("ij,ij->i", cp, cp)
        keep_post = a2p > 1e-22
        dropped_post = int((~keep_post).sum())
        if dropped_post > 0 and keep_post.any():
            faces = faces[keep_post]
            verts, faces, uvs = _compact_mesh(verts, faces, uvs)
            w_verts, inv = _weld_vertices(verts, weld_tol)
            w_faces = inv[faces]
        print(f"  [math-3d] UV-safe Taubin smoothing ({clamped_iters} iters, dropped {dropped_post} post-smooth slivers)")

    # Floor-snap minY -> 0 for clean game-engine import
    min_y = float(verts[:, 1].min())
    verts[:, 1] -= min_y
    w_verts[:, 1] -= min_y

    # 4. Verified outward winding (protects against blind invert() inside SF3D)
    signed_vol, out_ratio = _compute_signed_volume_and_outward(w_verts, w_faces)
    flipped = False
    if signed_vol < -1e-6 or (abs(signed_vol) <= 1e-6 and out_ratio < 0.45):
        faces = faces[:, [0, 2, 1]]
        w_faces = w_faces[:, [0, 2, 1]]
        flipped = True
        signed_vol, out_ratio = _compute_signed_volume_and_outward(w_verts, w_faces)
    # Check true welded open boundary edges (0 = fully watertight, no holes!)
    _e01 = np.sort(w_faces[:, [0, 1]], axis=1)
    _e12 = np.sort(w_faces[:, [1, 2]], axis=1)
    _e20 = np.sort(w_faces[:, [2, 0]], axis=1)
    _all_e = np.vstack((_e01, _e12, _e20))
    _uniq_e, _ec = np.unique(_all_e, axis=0, return_counts=True)
    _open_edges = int((_ec == 1).sum())
    print(
        f"  [math-3d] Outward winding verified (flipped={flipped}, "
        f"signed_vol={signed_vol:+.5f}, outward={out_ratio * 100.0:.1f}%, open_edges={_open_edges})"
    )

    # 5. Heal pure-black unbaked UV gutter triangles via welded 3D-neighbor BFS
    orig_base = getattr(orig_mat, "baseColorTexture", None) if orig_mat is not None else None
    if uvs is not None and orig_base is not None:
        base_rgb_u8 = np.asarray(orig_base.convert("RGB"), dtype=np.uint8)
        verts, faces, uvs, inv, _b_before, _b_fixed, _b_after = _heal_unbaked_uv_triangles(
            verts, faces, uvs, w_faces, inv, base_rgb_u8, black_thresh=4
        )

    # 6. Seamless welded smooth vertex normals (covers any duplicated seam corners too)
    w_normals = _compute_welded_smooth_normals(w_verts, w_faces)
    normals = w_normals[inv]

    # 7. Color saturation / vibrance enhancement + UV gutter bleed + opaque double-sided PBR
    material = enhance_albedo_and_material(
        orig_mat,
        saturation=saturation,
        contrast=contrast,
        brightness=brightness,
        max_metallic=max_metallic,
        min_roughness=min_roughness,
        tex_res=tex_res,
    )

    visual = trimesh.visual.texture.TextureVisuals(uv=uvs, material=material)
    refined = trimesh.Trimesh(
        vertices=verts,
        faces=faces,
        vertex_normals=normals,
        visual=visual,
        process=False,
    )
    return refined


def collect_images(input_dir: Path) -> list[Path]:
    if not input_dir.exists():
        return []
    return sorted(
        p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stable Fast 3D (SF3D) locally on CPU with math & color refinement.")
    parser.add_argument("--sf3d-dir", default=os.environ.get("SF3D_DIR", ".sf3d_src"))
    parser.add_argument("--input-dir", default=os.environ.get("INPUT_DIR", "input"))
    parser.add_argument("--output-dir", default=os.environ.get("OUTPUT_DIR", "download"))
    parser.add_argument("--model-id", default=os.environ.get("SF3D_MODEL_ID", "stabilityai/stable-fast-3d"))
    parser.add_argument("--texture-resolution", type=int, default=int(os.environ.get("TEXTURE_RESOLUTION", "512")))
    parser.add_argument("--remesh-option", choices=["none", "triangle", "quad"], default=os.environ.get("REMESH_OPTION", "none"))
    parser.add_argument("--target-vertex-count", type=int, default=int(os.environ.get("TARGET_VERTEX_COUNT", "-1")))
    parser.add_argument("--foreground-ratio", type=float, default=float(os.environ.get("FOREGROUND_RATIO", "0.85")))
    parser.add_argument("--smooth-iters", type=int, default=int(os.environ.get("SMOOTH_ITERS", "6")))
    parser.add_argument("--color-saturation", type=float, default=float(os.environ.get("COLOR_SATURATION", "1.45")))
    parser.add_argument("--color-contrast", type=float, default=float(os.environ.get("COLOR_CONTRAST", "1.08")))
    parser.add_argument("--color-brightness", type=float, default=float(os.environ.get("COLOR_BRIGHTNESS", "1.04")))
    parser.add_argument("--max-metallic", type=float, default=float(os.environ.get("MAX_METALLIC", "0.22")))
    parser.add_argument("--crop-sheet", default=os.environ.get("CROP_SHEET_FRONT", "true"))
    parser.add_argument("--min-roughness", type=float, default=float(os.environ.get("MIN_ROUGHNESS", "0.48")))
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
    print(f"Running local CPU SF3D + Math 3D & Color Refinement (PyTorch {torch.__version__}, threads={cpu_threads})")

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
    crop_sheet = parse_bool(args.crop_sheet, default=True)
    rembg_session = None
    if remove_bg or cache_only:
        import rembg

        print("Initializing rembg CPU session (caching u2net.onnx)...")
        rembg_session = rembg.new_session("u2net")

    if cache_only:
        print("Cache-only mode finished: SF3D weights, DINOv2-large, and u2net.onnx are cached.")
        return 0

    tex_res = max(256, min(2048, int(args.texture_resolution)))
    color_sat = max(0.5, min(2.5, float(args.color_saturation)))
    color_contrast = max(0.7, min(1.5, float(args.color_contrast)))
    color_bright = max(0.7, min(1.4, float(args.color_brightness)))
    max_metallic = max(0.0, min(1.0, float(args.max_metallic)))
    min_roughness = max(0.0, min(1.0, float(args.min_roughness)))

    succeeded = 0
    failures: list[tuple[Path, str]] = []
    for img in pending:
        dest_glb = output_dir / f"{img.stem}_sf3d.glb"
        t0 = time.time()
        print(
            f"\nProcessing {img.name} -> {dest_glb} "
            f"(tex={tex_res}, remesh={args.remesh_option}, smooth={args.smooth_iters}, sat={color_sat:.2f}x)"
        )
        try:
            image = prepare_image(img, remove_bg, crop_sheet, args.foreground_ratio, rembg_session)
            with torch.no_grad():
                raw_mesh, _glob_dict = model.run_image(
                    [image],
                    bake_resolution=tex_res,
                    remesh=args.remesh_option,
                    vertex_count=int(args.target_vertex_count),
                )
            refined = refine_sf3d_mesh_uv_safe(
                raw_mesh,
                smooth_iters=args.smooth_iters,
                saturation=color_sat,
                contrast=color_contrast,
                brightness=color_bright,
                max_metallic=max_metallic,
                min_roughness=min_roughness,
                tex_res=tex_res,
            )
            refined.export(str(dest_glb), file_type="glb", include_normals=True)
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
