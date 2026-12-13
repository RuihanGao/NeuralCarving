"""normal_frames — the ONE tangent-space <-> world-space normal rotation for this repo.

Written by the Tier-1 cluster consolidation `tangent-world-normal`
(`_docs/code-review/tier1_cluster_tangent-world-normal.md`). Pure numpy; importable from
the uv venv, from the container and from Blender's python. Nothing in the repo calls it
yet — the copies listed in the report's migration set are meant to be rewired to it by a
fix session, one finding at a time.

CONVENTION (glTF 2.0 `normalTexture` == OpenGL "+Y up" normal maps)
    N       unit shading normal (interpolated vertex normal, NOT the face normal)
    T       unit tangent = dP/du, Gram-Schmidt-orthogonalised against N
    w       handedness in {-1, +1}
    B       = w * cross(N, T)             (glTF 2.0 spec, §3.7.2.1 "TANGENT")
    n_ws    = x*T + y*B + z*N             for a tangent-space normal (x, y, z)
    n_ts    = (T.n, B.n, N.n)             inverse (TBN is orthonormal, so transpose)
    RGB     encode  rgb = round((n*0.5 + 0.5) * 255)  (8-bit, linear/'Raw' — NO sRGB OETF)
            decode  n   = rgb/255*2 - 1, then renormalise

    "+Y up" means: green channel > 128 <=> the normal tilts toward +B, and for a mesh
    +B is orthogonalized bitangent direction associated with decreasing v (glTF stores v top-down). `uv_tangent_frame(..., flip_v=True)` (the default) derives T, w from
    `(u, 1 - v)` of the UV *as stored in the GLB* for exactly that reason — see
    `eval/lib/tangent_spec.py`'s module docstring for the three conventions that have
    shipped and the two referents that pin down this one.

    For a screen-space image with no UV (the 2D frontend), the tangent frame is
    synthesised per pixel from a world "up" hint: `screen_aligned_tangent` makes
    T = normalise(cross(up, N)) with w = +1, so for a camera-facing pixel in a
    Y-up world viewed horizontally (T, B, N) = (screen-right, screen-up, toward-viewer)
    — the same red/green/blue reading a human gives a normal map. That frame is a
    CHOICE, not a property of the image; it is only as valid as the `up` hint and the
    world frame of the geometry-normal image it is applied to.

Every function broadcasts over leading dims: (..., 3) arrays, `w` as (...,) or (..., 1).
"""
from __future__ import annotations

import ctypes
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

__all__ = [
    "normalize",
    "orthonormal_frame",
    "tangent_to_world",
    "world_to_tangent",
    "screen_aligned_tangent",
    "sanitize_mesh_orientation",
    "uv_tangent_frame",
    "accumulated_vertex_tangents",
    "encode_normal_rgb",
    "decode_normal_rgb",
]

_EPS = 1e-12


from data_toolkit.profile_spans import profiled as _profiled

def normalize(v: np.ndarray, eps: float = _EPS) -> np.ndarray:
    """Normalize along the last axis; vectors below eps are safely bounded."""
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, eps)


def _as_w(w, like: np.ndarray) -> np.ndarray:
    w = np.asarray(w, dtype=np.float64)
    if w.ndim == like.ndim - 1:
        w = w[..., None]
    return w


def _fallback_axis(N: np.ndarray) -> np.ndarray:
    """Canonical axis least aligned with N — the seed for a degenerate tangent."""
    N = np.asarray(N, dtype=np.float64)
    idx = np.argmin(np.abs(N), axis=-1)
    seed = np.zeros_like(N)
    np.put_along_axis(seed, idx[..., None], 1.0, axis=-1)
    return seed


def orthonormal_frame(N: np.ndarray, T: np.ndarray, w=1.0, *, degenerate_tol: float = 1e-8):
    """(N_hat, T_hat, B) with T_hat Gram-Schmidt'd against N_hat and B = w * cross(N_hat, T_hat).

    If T is (numerically) parallel to N, T_hat falls back to the canonical axis least
    aligned with N (projected and normalised) instead of producing NaN or a zero
    vector; `w` is left as given. Returns float64 arrays broadcast to a common shape.
    """
    N = normalize(N)
    T = np.asarray(T, dtype=np.float64)
    N, T = np.broadcast_arrays(N, T)
    T_perp = T - np.sum(T * N, axis=-1, keepdims=True) * N
    bad = np.linalg.norm(T_perp, axis=-1, keepdims=True) < degenerate_tol
    if np.any(bad):
        seed = _fallback_axis(N)
        seed_perp = seed - np.sum(seed * N, axis=-1, keepdims=True) * N
        T_perp = np.where(bad, seed_perp, T_perp)
    T_hat = normalize(T_perp)
    B = _as_w(w, N) * np.cross(N, T_hat)
    return N, T_hat, B


def tangent_to_world(n_ts: np.ndarray, N: np.ndarray, T: np.ndarray, w=1.0) -> np.ndarray:
    """Tangent-space normal (x, y, z) in [-1, 1] -> unit world-space normal."""
    n_ts = np.asarray(n_ts, dtype=np.float64)
    N, T, B = orthonormal_frame(N, T, w)
    n_ws = n_ts[..., 0:1] * T + n_ts[..., 1:2] * B + n_ts[..., 2:3] * N
    return normalize(n_ws)


def world_to_tangent(n_ws: np.ndarray, N: np.ndarray, T: np.ndarray, w=1.0) -> np.ndarray:
    """Unit world-space normal -> unit tangent-space normal (T.n, B.n, N.n)."""
    n_ws = np.asarray(n_ws, dtype=np.float64)
    N, T, B = orthonormal_frame(N, T, w)
    n_ts = np.stack([np.sum(T * n_ws, axis=-1),
                     np.sum(B * n_ws, axis=-1),
                     np.sum(N * n_ws, axis=-1)], axis=-1)
    return normalize(n_ts)


def screen_aligned_tangent(N: np.ndarray, up=(0.0, 1.0, 0.0), fallback=(1.0, 0.0, 0.0),
                           *, degenerate_tol: float = 1e-4) -> np.ndarray:
    """Per-pixel tangent for a UV-less image: T = normalise(cross(up, N)), w = +1 implied.

    Where N is within `degenerate_tol` of +-up (|cross| < tol), T = normalise(cross(fallback, N))
    instead. Returned T is already perpendicular to N, so `orthonormal_frame` is a no-op on it.
    This is the frame `texture_proposal/api/gemini_zero_shot.tangent_to_world_space` uses;
    it is meaningful only when `up` is the vertical axis of the world frame the
    geometry-normal image is encoded in (Y-up for `render_geometry_normals.py`).
    """
    N = normalize(N)
    up = np.asarray(up, dtype=np.float64)
    fb = np.asarray(fallback, dtype=np.float64)
    T = np.cross(up, N)
    bad = np.linalg.norm(T, axis=-1, keepdims=True) < degenerate_tol
    if np.any(bad):
        T = np.where(bad, np.cross(fb, N), T)
    return normalize(T)


# ---------------------------------------------------------------------------
# Mesh orientation / winding sanitization
# ---------------------------------------------------------------------------

def sanitize_mesh_orientation(P, F, N, *, dot_tol: float = 1e-3,
                              degenerate_tol: float = 1e-12):
    """Make triangle winding self-consistent and align it with the supplied normals.

    Two stages. (1) Topological: adjacent manifold triangles must traverse their shared
    edge in opposite directions; a BFS decides which faces to flip. (2) Global: each
    connected component is then internally consistent but may still be inside-out, so
    it is area-weighted-voted against the supplied vertex normals and flipped whole.
    Flipping a whole component preserves its internal consistency.

    Non-manifold edges (>2 incident faces) are reported but not used as orientation
    constraints -- there is no unique two-sided winding relationship there.

    Returns `(F_fixed, report)`. Callers doing dataset generation should reject on
    `num_orientation_conflicts`, `num_mixed_faces` and `num_opposite_faces` rather
    than proceeding silently; see the module docstring.
    """
    P = np.asarray(P, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    N = normalize(N)

    if P.ndim != 2 or P.shape[1] != 3:
        raise ValueError(f"P must have shape (V, 3), got {P.shape}")
    if F.ndim != 2 or F.shape[1] != 3:
        raise ValueError(f"F must have shape (F, 3), got {F.shape}")
    if N.shape != P.shape:
        raise ValueError(f"N must have shape {P.shape}, got {N.shape}")

    n_faces = len(F)
    F_fixed = F.copy()

    # Stage 1: relative flips from shared-edge traversal direction.
    edge_uses = defaultdict(list)
    for fi, (a, b, c) in enumerate(F_fixed):
        for u, v in ((a, b), (b, c), (c, a)):
            if u == v:
                continue
            lo, hi = (u, v) if u < v else (v, u)
            direction = +1 if (u == lo and v == hi) else -1
            edge_uses[(lo, hi)].append((fi, direction))

    adjacency = [[] for _ in range(n_faces)]
    nonmanifold_edges = []
    for edge, uses in edge_uses.items():
        if len(uses) == 2:
            (f0, d0), (f1, d1) = uses
            need_xor_flip = (d0 == d1)   # same direction => exactly one must flip
            adjacency[f0].append((f1, need_xor_flip, edge))
            adjacency[f1].append((f0, need_xor_flip, edge))
        elif len(uses) > 2:
            nonmanifold_edges.append((edge, len(uses)))

    face_flip = np.full(n_faces, -1, dtype=np.int8)
    component = np.full(n_faces, -1, dtype=np.int64)
    component_faces = []
    conflict_edges = set()
    component_id = 0

    for seed in range(n_faces):
        if face_flip[seed] != -1:
            continue
        face_flip[seed] = 0
        component[seed] = component_id
        q = deque([seed])
        faces_here = []
        while q:
            f = q.popleft()
            faces_here.append(f)
            for g, need_xor, edge in adjacency[f]:
                expected = int(face_flip[f]) ^ int(need_xor)
                if face_flip[g] == -1:
                    face_flip[g] = expected
                    component[g] = component_id
                    q.append(g)
                elif face_flip[g] != expected:
                    conflict_edges.add(edge)   # not consistently orientable
        component_faces.append(np.asarray(faces_here, dtype=np.int64))
        component_id += 1

    topology_flip_mask = face_flip.astype(bool)
    if np.any(topology_flip_mask):
        tmp = F_fixed[topology_flip_mask, 1].copy()
        F_fixed[topology_flip_mask, 1] = F_fixed[topology_flip_mask, 2]
        F_fixed[topology_flip_mask, 2] = tmp

    def orientation_stats(F_now):
        p0, p1, p2 = P[F_now[:, 0]], P[F_now[:, 1]], P[F_now[:, 2]]
        G = np.cross(p1 - p0, p2 - p0)
        area2 = np.linalg.norm(G, axis=-1)          # == 2 * triangle area
        degenerate = area2 < degenerate_tol
        G_hat = np.zeros_like(G)
        good = ~degenerate
        G_hat[good] = G[good] / area2[good, None]
        dots = np.sum(N[F_now] * G_hat[:, None, :], axis=-1)
        aligned = good & np.all(dots > dot_tol, axis=1)
        opposite = good & np.all(dots < -dot_tol, axis=1)
        mixed = good & ~(aligned | opposite)
        return {"dots": dots, "area2": area2, "degenerate": degenerate,
                "aligned": aligned, "opposite": opposite, "mixed": mixed}

    before = orientation_stats(F_fixed)

    # Stage 2: flip whole components that point against the supplied normals.
    component_flip_mask = np.zeros(n_faces, dtype=bool)
    ambiguous_components = []
    for cid, faces in enumerate(component_faces):
        if len(faces) == 0:
            continue
        valid = ~before["degenerate"][faces]
        if not np.any(valid):
            ambiguous_components.append(cid)
            continue
        f_valid = faces[valid]
        face_score = np.mean(before["dots"][f_valid], axis=1)
        score = np.sum(before["area2"][f_valid] * face_score)   # area-weighted vote
        if score < 0.0:
            component_flip_mask[faces] = True
        elif abs(score) < 1e-12:
            ambiguous_components.append(cid)

    if np.any(component_flip_mask):
        tmp = F_fixed[component_flip_mask, 1].copy()
        F_fixed[component_flip_mask, 1] = F_fixed[component_flip_mask, 2]
        F_fixed[component_flip_mask, 2] = tmp

    final = orientation_stats(F_fixed)
    report = {
        "num_faces": int(n_faces),
        "num_components": int(component_id),
        "num_topology_flipped_faces": int(np.count_nonzero(topology_flip_mask)),
        "num_component_flipped_faces": int(np.count_nonzero(component_flip_mask)),
        "num_nonmanifold_edges": int(len(nonmanifold_edges)),
        "nonmanifold_edges": nonmanifold_edges,
        "num_orientation_conflicts": int(len(conflict_edges)),
        "orientation_conflict_edges": sorted(conflict_edges),
        "ambiguous_components": ambiguous_components,
        "num_aligned_faces": int(np.count_nonzero(final["aligned"])),
        "num_opposite_faces": int(np.count_nonzero(final["opposite"])),
        "num_mixed_faces": int(np.count_nonzero(final["mixed"])),
        "num_degenerate_faces": int(np.count_nonzero(final["degenerate"])),
        "normal_winding_dots": final["dots"],
    }
    return F_fixed, report


# ---------------------------------------------------------------------------
# Official MikkTSpace wrapper
# ---------------------------------------------------------------------------

_MIKK_LIB = None
_MIKK_FUNC = None

_MIKK_NAMES = ("libmikktspace_wrapper.so", "libmikktspace_wrapper.dylib",
               "mikktspace_wrapper.dll")


def _mikk_candidates():
    """Beside this file first, then the vendored third_party build directory."""
    here = Path(__file__).resolve().parent
    third = here.parents[1] / "third_party" / "mikktspace"
    return [d / n for d in (here, third) for n in _MIKK_NAMES]


def _load_mikktspace():
    """Load the C wrapper around the official mikktspace.c (build.sh builds it)."""
    global _MIKK_LIB, _MIKK_FUNC
    if _MIKK_FUNC is not None:
        return _MIKK_FUNC

    candidates = _mikk_candidates()
    lib_path = next((p for p in candidates if p.exists()), None)
    if lib_path is None:
        raise RuntimeError(
            "MikkTSpace wrapper library not found. Build it with\n"
            "    third_party/mikktspace/build.sh\n"
            "Looked for:\n" + "\n".join(f"  {p}" for p in candidates))

    _MIKK_LIB = ctypes.CDLL(str(lib_path))
    fn = _MIKK_LIB.mikk_generate_triangles
    float_ptr = ctypes.POINTER(ctypes.c_float)
    fn.argtypes = [ctypes.c_int, float_ptr, float_ptr, float_ptr, float_ptr]
    fn.restype = ctypes.c_int
    _MIKK_FUNC = fn
    return fn


@_profiled("mikk.uv_tangent_frame")
def uv_tangent_frame(P, F, UV, N, *, flip_v: bool = True):
    """TRUE reference-MikkTSpace tangent basis, PER FACE CORNER.

    `F` should already have been through `sanitize_mesh_orientation`. `UV` is the UV
    exactly as stored in the mesh/glTF; `flip_v=True` (the default, and this repo's
    convention) makes MikkTSpace see (u, 1-v), so tangent-space +Y/green corresponds
    to decreasing stored glTF v -- visually upward in the texture.

    Returns `(T_corner, w_corner)` with shapes (F, 3, 3) and (F, 3), w in {-1, +1}.
    Reconstruct the bitangent as `B = w * cross(N, T)`, unchanged from before.

    IMPORTANT -- these are face-corner results, not one per indexed vertex. Do NOT
    average them back onto the old vertex indexing: at UV seams, mirrored islands and
    tangent discontinuities one mesh vertex legitimately needs several frames. To
    export indexed glTF, split vertices on the full corner tuple (position, normal,
    UV, tangent, handedness). `accumulated_vertex_tangents` is the old per-vertex
    behaviour, kept only as the referent for the existing copies.
    """
    P = np.asarray(P, dtype=np.float32)
    F = np.asarray(F, dtype=np.int64)
    UV = np.asarray(UV, dtype=np.float32)
    N = normalize(N).astype(np.float32)

    if P.ndim != 2 or P.shape[1] != 3:
        raise ValueError(f"P must have shape (V, 3), got {P.shape}")
    if F.ndim != 2 or F.shape[1] != 3:
        raise ValueError(f"F must have shape (F, 3), got {F.shape}")
    if UV.ndim != 2 or UV.shape != (len(P), 2):
        raise ValueError(f"UV must have shape ({len(P)}, 2), got {UV.shape}")
    if N.shape != P.shape:
        raise ValueError(f"N must have shape {P.shape}, got {N.shape}")

    uv = UV.copy()
    if flip_v:
        uv[:, 1] = 1.0 - uv[:, 1]

    P_corner = np.ascontiguousarray(P[F], dtype=np.float32)
    N_corner = np.ascontiguousarray(N[F], dtype=np.float32)
    UV_corner = np.ascontiguousarray(uv[F], dtype=np.float32)
    out = np.empty((len(F), 3, 4), dtype=np.float32)   # xyz = tangent, w = handedness

    fn = _load_mikktspace()
    float_ptr = ctypes.POINTER(ctypes.c_float)
    ok = fn(int(len(F)),
            P_corner.ctypes.data_as(float_ptr),
            N_corner.ctypes.data_as(float_ptr),
            UV_corner.ctypes.data_as(float_ptr),
            out.ctypes.data_as(float_ptr))
    if not ok:
        raise RuntimeError("MikkTSpace tangent generation failed")

    return out[..., :3].astype(np.float64), out[..., 3].astype(np.float64)


def accumulated_vertex_tangents(P: np.ndarray, F: np.ndarray, UV: np.ndarray, N: np.ndarray,
                                *, flip_v: bool = True, area_weighted: bool = True):
    """LEGACY per-vertex glTF tangents by UV-Jacobian accumulation.

    This is NOT the canonical tangent basis any more — `uv_tangent_frame` is, and it
    calls the official MikkTSpace. This function is retained because it is exactly the
    algorithm the eleven shipping copies implement, so the Tier-1 comparison tests in
    `test_review_tangent_world_normal.py` need it as the referent they diff against.
    Use it to reason about existing copies; use `uv_tangent_frame` for new code.

    Returns `(T_v, w_v, w_f)`: unit per-vertex tangents (V, 3), per-vertex handedness
    (V,) and per-face handedness (F,), all in {-1, +1} for w.

    Algorithm (the one `eval/lib/bake_voxel_to_glb._per_vertex_tangents` ships, in numpy):
    per-face dP/du, dP/dv from the UV Jacobian; accumulate onto vertices (area-weighted by
    default — pass `area_weighted=False` for `eval/lib/tangent_spec.recompute_handedness`'s
    unweighted sum); Gram-Schmidt T against N; w_v = sign(dot(cross(N, T), B_acc));
    w_f = sign(det UV). Degenerate UV triangles (|det| < 1e-20) contribute nothing and
    get w_f = +1; a vertex with no usable tangent gets the fallback axis and w_v = +1.

    `flip_v=True` takes the Jacobian on (u, 1 - v) — the bitangent the green channel
    addresses under glTF's top-down `v` (see module docstring). Pass the UV exactly as it
    is stored in the GLB. `flip_v=False` is the raw dP/dv frame, for code that reasons
    about an atlas in its own rasterisation order.
    """
    P = np.asarray(P, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    UV = np.asarray(UV, dtype=np.float64)
    N = normalize(N)
    if flip_v:
        UV = UV.copy()
        UV[:, 1] = 1.0 - UV[:, 1]

    e1 = P[F[:, 1]] - P[F[:, 0]]
    e2 = P[F[:, 2]] - P[F[:, 0]]
    d1 = UV[F[:, 1]] - UV[F[:, 0]]
    d2 = UV[F[:, 2]] - UV[F[:, 0]]
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    ok = np.abs(det) >= 1e-20
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    t_face = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * inv[:, None]
    b_face = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) * inv[:, None]
    if area_weighted:
        area = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=-1, keepdims=True)
        t_face = t_face * area
        b_face = b_face * area

    T_acc = np.zeros_like(P)
    B_acc = np.zeros_like(P)
    for k in range(3):
        np.add.at(T_acc, F[:, k], t_face)
        np.add.at(B_acc, F[:, k], b_face)

    _, T_v, _ = orthonormal_frame(N, T_acc, 1.0)
    s = np.sum(np.cross(N, T_v) * B_acc, axis=-1)
    w_v = np.where(s < 0.0, -1.0, 1.0)
    w_f = np.where(det < 0.0, -1.0, 1.0)
    return T_v, w_v, w_f


def encode_normal_rgb(n: np.ndarray) -> np.ndarray:
    """Unit normal in [-1, 1] -> uint8 RGB, round-to-nearest (not truncation)."""
    n = np.asarray(n, dtype=np.float64)
    return np.clip(np.round((n * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)


def decode_normal_rgb(rgb: np.ndarray, *, renormalize: bool = True) -> np.ndarray:
    """uint8 (or [0, 1] float) RGB -> normal in [-1, 1]; assumes a LINEAR ('Raw') PNG.

    A PNG written under an sRGB view transform must go through `srgb_to_linear`
    first (`eval/metrics/render_meta.py` decides which); see `eval/README.md`.
    """
    src = np.asarray(rgb)
    if np.issubdtype(src.dtype, np.integer):
        c = src.astype(np.float64) / 255.0
    else:
        c = src.astype(np.float64)
        if c.size and c.max() > 1.0:
            c = c / 255.0
    n = c * 2.0 - 1.0
    return normalize(n) if renormalize else n
