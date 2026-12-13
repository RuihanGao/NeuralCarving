"""roundtrip_lib.py — pure-numpy core for the single-renderer GT-normal
back-projection round-trip (Phase 1+ of
`_plans/eval/backproject_normal_roundtrip_redesign.md`).

No torch / CUDA / Blender imports, so it is unit-testable in any env. The three
rungs (per-texel / mesh-vertex / o-voxel) all share ONE fusion core,
`gather_normals_to_points`: gather per-view screen world-normals onto a set of
target 3D surface points by 3D nearest-neighbour + cosine weighting. Only the
target point set changes between rungs (texel centres / mesh vertices / voxel
centres).

Frame conventions
-----------------
* **Blender frame** — Z-up, right-handed; camera looks down local -Z, +Y up
  (OpenGL-style). `cam.matrix_world` is cam->world.
* **glTF / trimesh frame** — Y-up, right-handed (native GLB). Blender's importer
  maps glTF (x,y,z) -> Blender (x,-z,y). We do the whole numpy pipeline in the
  **glTF/trimesh frame** (so the mesh vertices are untouched) and transform the
  Blender G-buffer into it with `blender_to_gltf`.

A camera-space normal is converted to world with `cam_to_world_blender`
(the code under test); the same G-buffer pass emits a world-space normal that
serves as the independent oracle for that conversion.
"""
from __future__ import annotations

import numpy as np


# ── frame rotations (proper, so they apply to normals unchanged) ──────────────
def blender_to_gltf(v: np.ndarray) -> np.ndarray:
    """Blender Z-up (x,y,z) -> glTF Y-up (x, z, -y)."""
    v = np.asarray(v, dtype=np.float64)
    out = np.empty_like(v)
    out[..., 0] = v[..., 0]
    out[..., 1] = v[..., 2]
    out[..., 2] = -v[..., 1]
    return out


def gltf_to_blender(v: np.ndarray) -> np.ndarray:
    """glTF Y-up (x,y,z) -> Blender Z-up (x, -z, y)."""
    v = np.asarray(v, dtype=np.float64)
    out = np.empty_like(v)
    out[..., 0] = v[..., 0]
    out[..., 1] = -v[..., 2]
    out[..., 2] = v[..., 1]
    return out


def _normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.clip(n, eps, None)


def cam_to_world_blender(n_cam: np.ndarray, cam_matrix_world: np.ndarray) -> np.ndarray:
    """Convert a Blender camera-space normal to world space.

    `n_cam` is the output of a Blender `Vector Transform` World->Camera node
    (vector_type NORMAL). EMPIRICALLY (validated to 0.00 deg against the
    world-space oracle on the plane fixture, all views), that node's camera
    space has **-Z toward the viewer** (a front-facing normal has n_cam.z < 0) —
    i.e. +Z points into the scene. So the conversion negates Z, then rotates by
    the camera->world rotation `R_cw = cam_matrix_world[:3,:3]`:
        n_world = R_cw @ (diag(1,1,-1) @ n_cam).
    (Candidates R@n_cam and R.T@n_cam both give ~90-150 deg; R@flipZ gives 0.)
    """
    n_cam = np.asarray(n_cam, dtype=np.float64).copy()
    n_cam[..., 2] *= -1.0             # Blender camera Z: +Z into scene -> flip
    R_cw = np.asarray(cam_matrix_world, dtype=np.float64)[:3, :3]
    n_world = n_cam @ R_cw.T          # (R_cw @ n_cam) for row vectors
    return _normalize(n_world)


# ── tangent-space <-> world-space (matches bake_voxel_to_glb texel math) ──────
def world_to_tangent(n_ws: np.ndarray, N: np.ndarray, T: np.ndarray, w) -> np.ndarray:
    """World normal -> glTF tangent-space normal. `w` = handedness in {-1,+1}.

    B = w * cross(N, T) after Gram-Schmidt of T against N — exactly the texel
    convention in `eval/lib/bake_voxel_to_glb.py`."""
    N = _normalize(N)
    T = _normalize(T - np.sum(T * N, axis=-1, keepdims=True) * N)
    w = np.asarray(w, dtype=np.float64)
    if w.ndim == n_ws.ndim - 1:
        w = w[..., None]
    B = w * np.cross(N, T)
    n_ws = np.asarray(n_ws, dtype=np.float64)
    n_ts = np.stack([np.sum(T * n_ws, axis=-1),
                     np.sum(B * n_ws, axis=-1),
                     np.sum(N * n_ws, axis=-1)], axis=-1)
    return _normalize(n_ts)


def tangent_to_world(n_ts: np.ndarray, N: np.ndarray, T: np.ndarray, w) -> np.ndarray:
    """glTF tangent-space normal -> world (inverse of `world_to_tangent`)."""
    N = _normalize(N)
    T = _normalize(T - np.sum(T * N, axis=-1, keepdims=True) * N)
    w = np.asarray(w, dtype=np.float64)
    if w.ndim == n_ts.ndim - 1:
        w = w[..., None]
    B = w * np.cross(N, T)
    n_ts = np.asarray(n_ts, dtype=np.float64)
    n_ws = (n_ts[..., 0:1] * T + n_ts[..., 1:2] * B + n_ts[..., 2:3] * N)
    return _normalize(n_ws)


def angular_error_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-element angle (degrees) between two arrays of unit-ish vectors."""
    a = _normalize(a)
    b = _normalize(b)
    dot = np.clip(np.sum(a * b, axis=-1), -1.0, 1.0)
    return np.degrees(np.arccos(dot))


def read_exr(path: str) -> np.ndarray:
    """Read an RGBA (or RGB) float EXR -> (H, W, 4) float32 (missing A -> 1.0).

    Uses the `OpenEXR`/`Imath` modules (cv2's EXR codec is absent in this env).
    """
    import OpenEXR
    import Imath

    f = OpenEXR.InputFile(str(path))
    hdr = f.header()
    dw = hdr['dataWindow']
    W = dw.max.x - dw.min.x + 1
    H = dw.max.y - dw.min.y + 1
    pt = Imath.PixelType(Imath.PixelType.FLOAT)
    chans = set(hdr['channels'].keys())

    def ch(c):
        return np.frombuffer(f.channel(c, pt), dtype=np.float32).reshape(H, W)

    a = ch('A') if 'A' in chans else np.ones((H, W), np.float32)
    return np.stack([ch('R'), ch('G'), ch('B'), a], axis=-1).astype(np.float32)


def resolve_convention_world(per_view, frontal_thresh: float = 0.8):
    """Resolve a 2D estimator's per-axis sign convention, in WORLD space.

    The round-trip `cam_to_world_blender` assumes its input already lives in
    render_gbuffer's Blender-camera-normal frame (-Z toward viewer). A 2D
    estimator (StableNormal / DSINE) emits camera-space normals in ITS OWN
    (OpenGL-ish, undocumented) sign convention. Mirroring the production
    `backproject.resolve_convention`, we brute-force the per-axis sign flip
    s in {+-1}^3 (axis ORDER trusted — camera x-right/y-up/z-depth matches
    Blender's) that, after `cam_to_world_blender` + `blender_to_gltf`, best
    matches the GEOMETRY world normal on near-frontal pixels (where the true
    surface normal ~ the geometry normal, so sign errors are unambiguous).

    Args:
        per_view: list of dicts, each with (frontal-only or full; masked here):
            'n_est_cam' (M,3) estimator camera-space normal (decoded [-1,1])
            'geo_world' (M,3) geometry world normal in the glTF frame (unit)
            'mw'        (4,4) Blender cam->world matrix
            'cos'       (M,)  front-facing weight (>= 0)
        frontal_thresh: keep pixels with cos > this for the resolve.

    Returns:
        (best_flip (3,) of +-1, median_deg) on the pooled frontal subset.
    """
    from itertools import product

    subs = []
    for v in per_view:
        cos = np.asarray(v["cos"], dtype=np.float64)
        fr = cos > frontal_thresh
        if fr.any():
            subs.append((np.asarray(v["n_est_cam"], np.float64)[fr],
                         np.asarray(v["geo_world"], np.float64)[fr],
                         np.asarray(v["mw"], np.float64)))
    if not subs:
        raise ValueError("resolve_convention_world: no frontal pixels "
                         f"(cos > {frontal_thresh}) to resolve the convention")

    best_flip, best_med = None, np.inf
    for sx, sy, sz in product((1.0, -1.0), repeat=3):
        s = np.array([sx, sy, sz])
        errs = []
        for n_est, geo_w, mw in subs:
            nw = blender_to_gltf(cam_to_world_blender(n_est * s, mw))
            errs.append(angular_error_deg(nw, geo_w))
        med = float(np.median(np.concatenate(errs)))
        if med < best_med:
            best_med, best_flip = med, s
    return best_flip, best_med


def gather_normals_to_points(points: np.ndarray, views, *, max_dist: float,
                             power: float = 1.0):
    """Fuse per-view screen world-normals onto target surface points.

    Args:
        points: (P, 3) target surface points in the glTF/trimesh frame
            (texel centres / mesh vertices / voxel centres).
        views: iterable of dicts, each with keys:
            'pos'  (M, 3) screen world positions of foreground pixels (glTF frame)
            'nrm'  (M, 3) screen world normals of those pixels (glTF frame)
            'cos'  (M,)   front-facing weight >= 0 (0 = grazing/back-facing)
        max_dist: reject a screen sample farther than this (world units) from the
            target point — guards against gathering the opposite surface / bg.
        power: cosine-weight exponent (default 1).

    Returns:
        fused: (P, 3) unit world normals (zeros where uncovered)
        covered: (P,) bool — whether any view contributed
    """
    from scipy.spatial import cKDTree

    points = np.asarray(points, dtype=np.float64)
    P = points.shape[0]
    acc = np.zeros((P, 3), dtype=np.float64)
    wsum = np.zeros(P, dtype=np.float64)

    for v in views:
        pos = np.asarray(v['pos'], dtype=np.float64)
        if pos.shape[0] == 0:
            continue
        nrm = np.asarray(v['nrm'], dtype=np.float64)
        cos = np.asarray(v['cos'], dtype=np.float64)
        tree = cKDTree(pos)
        dist, idx = tree.query(points, k=1, workers=-1)
        hit = dist < max_dist
        if not np.any(hit):
            continue
        w = np.clip(cos[idx[hit]], 0.0, None) ** power
        acc[hit] += w[:, None] * nrm[idx[hit]]
        wsum[hit] += w

    covered = wsum > 0
    fused = np.zeros((P, 3), dtype=np.float64)
    fused[covered] = _normalize(acc[covered])
    return fused, covered


def scatter_normals_to_points(points: np.ndarray, views, *, max_dist: float,
                              power: float = 1.0):
    """Neighborhood-MEAN fusion: scatter every screen pixel onto its NEAREST
    target point, then each point is the cosine-weighted mean of ALL pixels that
    landed on it (its Voronoi cell), across all views.

    Contrast with `gather_normals_to_points`, which pulls each point's single
    nearest pixel PER VIEW (~n_views noisy samples/point). Here a point averages
    every pixel in its cell (hundreds), so its normal is the true local mean:
    denoised, but sub-cell relief is averaged away (→ bare geometry where a cell
    spans many relief periods). Same args/returns as `gather_normals_to_points`.

    `max_dist` rejects a pixel whose nearest target point is farther than this
    (drops background / opposite-surface pixels).
    """
    from scipy.spatial import cKDTree

    points = np.asarray(points, dtype=np.float64)
    P = points.shape[0]
    acc = np.zeros((P, 3), dtype=np.float64)
    wsum = np.zeros(P, dtype=np.float64)

    tree = cKDTree(points)                       # target points (mesh vertices)
    for v in views:
        pos = np.asarray(v['pos'], dtype=np.float64)
        if pos.shape[0] == 0:
            continue
        nrm = np.asarray(v['nrm'], dtype=np.float64)
        cos = np.asarray(v['cos'], dtype=np.float64)
        dist, idx = tree.query(pos, k=1, workers=-1)   # each pixel -> nearest point
        keep = dist < max_dist
        if not np.any(keep):
            continue
        w = np.clip(cos[keep], 0.0, None) ** power
        ik = idx[keep]
        np.add.at(acc, ik, w[:, None] * nrm[keep])
        np.add.at(wsum, ik, w)

    covered = wsum > 0
    fused = np.zeros((P, 3), dtype=np.float64)
    fused[covered] = _normalize(acc[covered])
    return fused, covered
