"""Crease-preserving (Blender auto-smooth-angle style) normals and subdivision.

MOVED here from `tools/experiments/audit/auto_smooth_subdivide.py` on
2026-09-11 (WS1 Phase 3 of `_plans/week_20260910_defect_remediation.md`): the
assembler now depends on it as the FALLBACK for a part that ships no authored
`NORMAL` accessor, and a module the data pipeline imports does not live under
`tools/experiments/`. The old path re-exports these objects.

**It is the fallback and not the fix.** D1 is fixed by PRESERVING the artist's
normals, not by synthesising them: 300 of 300 PartVerse parts ship an accessor,
and the authored shading is bimodal -- 176 flat on purpose, 122 smooth -- so any
single crease angle gets one of the two groups wrong. This runs only when there
is nothing to preserve, and its rate is logged per assembly run precisely so a
non-zero rate is noticed.

Where `tools/experiments/audit/subdivide_and_revoxelize.smooth_subdivide_object` blindly
averages incident-face normals at every vertex, this variant first partitions
each vertex's incident faces into *smoothing components* by union-find: two
faces are in the same component iff the edge they share at this vertex has
dihedral ≤ `crease_angle_deg`. Each face corner then uses its component's
area-weighted normal — at a genuine-CAD perpendicular junction, the two
adjacent faces end up in different components and each keeps its own flat
normal across the whole face.

Public API:
    auto_smooth_subdivide_object(obj, max_edge, crease_angle_deg=30.0) -> dict
        Same input/output schema as `smooth_subdivide_object`.

See `_plans/auto_smooth_subdivide.md` for the design discussion.
"""
from __future__ import annotations

import copy
from collections import defaultdict
from typing import Dict, Tuple

import numpy as np
import trimesh


# -------------------------------------------------------------------------- #
# Crease-preserving per-corner smooth normals
# -------------------------------------------------------------------------- #


def auto_smooth_normals(mesh, crease_angle_deg: float = 30.0):
    """A Trimesh with synthesised per-vertex normals, split at creases.

    The entry point the assembler uses. `auto_smooth_subdivide_object` below
    takes a Blender-dump dict and also subdivides; this takes a `Trimesh` and
    only does the normals, on the same `_per_corner_smooth_normals` kernel --
    the assembler has its own subdivision and does not want a second one.

    A glTF `NORMAL` accessor holds ONE normal per vertex, and a crease needs
    two, so the vertices are split by `(original vertex, smoothing group)`.
    That is the same split `auto_smooth_subdivide_object` does with
    `(orig_v, uv, smoothing_group)`, minus the UV term, which the caller's
    `.visual` already carries per vertex -- so UVs are carried across by the
    same index map rather than being part of the key.

    Returns a NEW mesh; the input is untouched.
    """
    import trimesh as _tm

    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    group, corner = _per_corner_smooth_normals(v, f, crease_angle_deg=crease_angle_deg)

    key_to_new: Dict[Tuple[int, int], int] = {}
    src_index: list = []            # new vertex -> original vertex
    new_normals: list = []
    new_faces = np.empty_like(f)
    for fi in range(f.shape[0]):
        for k in range(3):
            key = (int(f[fi, k]), int(group[fi, k]))
            idx = key_to_new.get(key)
            if idx is None:
                idx = len(src_index)
                key_to_new[key] = idx
                src_index.append(int(f[fi, k]))
                new_normals.append(corner[fi, k])
            new_faces[fi, k] = idx

    src_index = np.asarray(src_index, dtype=np.int64)
    out = _tm.Trimesh(vertices=v[src_index], faces=new_faces, process=False)

    uv = getattr(getattr(mesh, 'visual', None), 'uv', None)
    if uv is not None and len(uv) == len(v):
        out.visual = _tm.visual.TextureVisuals(
            uv=np.asarray(uv)[src_index],
            material=getattr(mesh.visual, 'material', None))

    n = np.asarray(new_normals, dtype=np.float64)
    out.vertex_normals = n / np.clip(
        np.linalg.norm(n, axis=1, keepdims=True), 1e-12, None)
    return out

def _flat_face_normals(verts: np.ndarray, faces: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (fn_unit, fn_unnorm). fn_unnorm has magnitude = 2 * face_area."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn_unnorm = np.cross(v1 - v0, v2 - v0)                 # (F, 3)
    norm = np.linalg.norm(fn_unnorm, axis=1, keepdims=True)
    fn_unit = fn_unnorm / np.clip(norm, 1e-12, None)
    return fn_unit, fn_unnorm


def _build_edge_adjacency(faces: np.ndarray) -> Dict[Tuple[int, int], list]:
    """Map sorted-edge → list of incident face indices."""
    edge_to_faces: Dict[Tuple[int, int], list] = defaultdict(list)
    for fi, tri in enumerate(faces):
        for k in range(3):
            v0, v1 = int(tri[k]), int(tri[(k + 1) % 3])
            edge = (min(v0, v1), max(v0, v1))
            edge_to_faces[edge].append(fi)
    return edge_to_faces


class _UnionFind:
    """Tiny path-compression union-find keyed by face index."""
    __slots__ = ("parent",)

    def __init__(self, items):
        self.parent = {i: i for i in items}

    def find(self, x: int) -> int:
        p = self.parent
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def _per_corner_smooth_normals(
    verts: np.ndarray,
    faces: np.ndarray,
    crease_angle_deg: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute crease-aware smooth normals.

    Returns:
        face_corner_group: (F, 3) int — globally-unique group ID for each
                          (face, corner). Two corners share an ID iff they
                          are at the same parent vertex AND in the same
                          smoothing component at that vertex.
        corner_normals  : (F, 3, 3) float — area-weighted smooth normal for
                          the corner's smoothing group.
    """
    n_face = faces.shape[0]
    fn_unit, fn_unnorm = _flat_face_normals(verts, faces)
    crease_cos = float(np.cos(np.deg2rad(crease_angle_deg)))

    edge_to_faces = _build_edge_adjacency(faces)

    # Edge → is_crease. Manifold + dihedral ≤ threshold ⇒ smooth; else crease.
    is_crease: Dict[Tuple[int, int], bool] = {}
    for edge, fids in edge_to_faces.items():
        if len(fids) != 2:
            is_crease[edge] = True
            continue
        cosd = float(np.dot(fn_unit[fids[0]], fn_unit[fids[1]]))
        # Note: face winding can flip sign of dot for opposing-face pairs; we
        # care about the angle between *outward* normals, so a negative dot
        # always means a sharp fold (≥90°) and is correctly classified as crease.
        is_crease[edge] = cosd < crease_cos

    # vertex → list of (face_idx, corner_idx_within_face)
    vertex_to_corners: Dict[int, list] = defaultdict(list)
    for fi in range(n_face):
        for k in range(3):
            vertex_to_corners[int(faces[fi, k])].append((fi, k))

    face_corner_group = np.full((n_face, 3), -1, dtype=np.int64)
    next_gid = 0
    # group_id → accumulator (sum of fn_unnorm contributing) for area-weighted avg
    group_accum: Dict[int, np.ndarray] = {}

    for vi, corners_at_v in vertex_to_corners.items():
        # Local union-find over the faces incident to this vertex.
        face_ids = [fi for fi, _k in corners_at_v]
        uf = _UnionFind(face_ids)
        # Iterate the two edges of each face that include this vertex; if the
        # edge is non-crease and shared with another face also at this vertex,
        # union them.
        for fi, k in corners_at_v:
            tri = faces[fi]
            for offset in (-1, 0):                            # the two edges of fi touching corner k
                k0 = (k + offset) % 3
                k1 = (k0 + 1) % 3
                v0, v1 = int(tri[k0]), int(tri[k1])
                edge = (min(v0, v1), max(v0, v1))
                if is_crease.get(edge, True):
                    continue
                fids = edge_to_faces[edge]
                if len(fids) != 2:
                    continue
                other = fids[0] if fids[1] == fi else fids[1]
                # Other must also have a corner at vi (otherwise it's not
                # actually adjacent at this vertex — but for a manifold edge
                # both endpoints belong to both faces, so this always holds).
                uf.union(fi, other)

        # Each unique root → one new global group ID.
        root_to_gid: Dict[int, int] = {}
        for fi, k in corners_at_v:
            r = uf.find(fi)
            if r not in root_to_gid:
                root_to_gid[r] = next_gid
                group_accum[next_gid] = np.zeros(3, dtype=np.float64)
                next_gid += 1
            gid = root_to_gid[r]
            face_corner_group[fi, k] = gid
            group_accum[gid] += fn_unnorm[fi]

    # Normalize accumulators → unit normals per group.
    group_normal = np.zeros((next_gid, 3), dtype=np.float64)
    for gid, acc in group_accum.items():
        n = np.linalg.norm(acc)
        group_normal[gid] = acc / n if n > 1e-12 else acc

    corner_normals = group_normal[face_corner_group]          # (F, 3, 3)
    return face_corner_group, corner_normals


# -------------------------------------------------------------------------- #
# Crease-preserving subdivide (drop-in replacement for smooth_subdivide_object)
# -------------------------------------------------------------------------- #

def auto_smooth_subdivide_object(
    obj: dict,
    max_edge: float,
    crease_angle_deg: float = 30.0,
) -> dict:
    """Crease-preserving variant of `smooth_subdivide_object`.

    The seam-split now uses `(orig_v, uv, smoothing_group)` as the key (vs.
    `(orig_v, uv)` in the smooth-only version). At a creased edge, the two
    adjacent faces have different `smoothing_group` IDs at the shared corner
    and therefore get separate new vertices, each carrying its own corner
    normal — so flat-shaded faces stay flat after subdivision.

    Args:
        obj: Blender-dump object dict with vertices/faces/uvs/mat_ids/...
        max_edge: passed to trimesh.remesh.subdivide_to_size; in mesh units.
        crease_angle_deg: edges with dihedral above this are creases.

    Returns:
        New dict with subdivided geometry, schema-compatible with
        `smooth_subdivide_object`.
    """
    verts_p = np.asarray(obj["vertices"], dtype=np.float64)   # (V, 3)
    faces_p = np.asarray(obj["faces"], dtype=np.int64)        # (F, 3)
    n_face_p = faces_p.shape[0]
    uvs_pf_in = obj.get("uvs", None)                          # (F, 3, 2) or None
    mat_ids_p = obj.get("mat_ids")

    # 1. Crease-aware per-corner smooth normals on the GEOMETRIC parent.
    face_corner_group, corner_smooth = _per_corner_smooth_normals(
        verts_p, faces_p, crease_angle_deg=crease_angle_deg,
    )                                                         # (F, 3), (F, 3, 3)

    # 2. Seam-split parent: each unique (orig_v, uv, smoothing_group) → new vertex.
    #    Critical: by including the smoothing group in the key, faces on opposite
    #    sides of a crease get distinct new vertices at the shared geometric
    #    corner — each side keeps its own normal under barycentric interpolation.
    has_uv = uvs_pf_in is not None and np.asarray(uvs_pf_in).size > 0
    if has_uv:
        uvs_pf_arr = np.asarray(uvs_pf_in)
    new_verts_l: list = []
    new_uvs_l: list = []
    new_smooth_l: list = []
    new_faces_split = np.zeros((n_face_p, 3), dtype=np.int64)
    key_to_new: Dict[tuple, int] = {}
    for fi in range(n_face_p):
        for k in range(3):
            vi = int(faces_p[fi, k])
            gid = int(face_corner_group[fi, k])
            if has_uv:
                uv = uvs_pf_arr[fi, k]
                key = (vi, float(round(uv[0], 7)), float(round(uv[1], 7)), gid)
            else:
                uv = None
                key = (vi, gid)
            idx = key_to_new.get(key)
            if idx is None:
                idx = len(new_verts_l)
                key_to_new[key] = idx
                new_verts_l.append(verts_p[vi])
                if has_uv:
                    new_uvs_l.append(uv.astype(np.float32))
                new_smooth_l.append(corner_smooth[fi, k])
            new_faces_split[fi, k] = idx
    sp_verts = np.asarray(new_verts_l, dtype=np.float64)
    sp_smooth = np.asarray(new_smooth_l, dtype=np.float64)
    sp_uv = np.asarray(new_uvs_l, dtype=np.float32) if has_uv else None
    sp_faces = new_faces_split

    # 3. Subdivide-to-size on the seam+group-split parent.
    out_v, out_f, out_face_index = trimesh.remesh.subdivide_to_size(
        sp_verts, sp_faces, max_edge=max_edge,
        max_iter=12, return_index=True,
    )
    out_v = np.asarray(out_v, dtype=np.float64)
    out_f = np.asarray(out_f, dtype=np.int64)
    out_face_index = np.asarray(out_face_index, dtype=np.int64)

    # 4. Barycentric coords of each child vertex inside its parent face.
    n_sub_v = out_v.shape[0]
    vert_to_subface = np.full(n_sub_v, -1, dtype=np.int64)
    for sf_idx, tri in enumerate(out_f):
        for k in range(3):
            if vert_to_subface[tri[k]] == -1:
                vert_to_subface[tri[k]] = sf_idx
    parent_face_of_subv = out_face_index[vert_to_subface]     # (n_sub_v,)

    A = sp_verts[sp_faces[parent_face_of_subv, 0]]
    B = sp_verts[sp_faces[parent_face_of_subv, 1]]
    C = sp_verts[sp_faces[parent_face_of_subv, 2]]
    P = out_v
    e0 = B - A; e1 = C - A; e2 = P - A
    d00 = (e0 * e0).sum(-1); d01 = (e0 * e1).sum(-1)
    d11 = (e1 * e1).sum(-1); d20 = (e2 * e0).sum(-1)
    d21 = (e2 * e1).sum(-1)
    denom = d00 * d11 - d01 * d01
    denom = np.where(np.abs(denom) < 1e-20, 1.0, denom)
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    u = 1.0 - v - w

    # 5. Smooth normals at child vertices = barycentric interp of (already
    #    crease-correct) sp_smooth at the parent face's 3 corners.
    Na = sp_smooth[sp_faces[parent_face_of_subv, 0]]
    Nb = sp_smooth[sp_faces[parent_face_of_subv, 1]]
    Nc = sp_smooth[sp_faces[parent_face_of_subv, 2]]
    sub_smooth = u[:, None] * Na + v[:, None] * Nb + w[:, None] * Nc
    sub_smooth = sub_smooth / np.clip(
        np.linalg.norm(sub_smooth, axis=-1, keepdims=True), 1e-12, None,
    )
    normals_face_vert = sub_smooth[out_f]                     # (F_sub, 3, 3)

    # 6. Per-vertex UVs → per-face per-corner UVs (matching dump schema).
    new_uvs_per_face = None
    if sp_uv is not None:
        Ua = sp_uv[sp_faces[parent_face_of_subv, 0]]
        Ub = sp_uv[sp_faces[parent_face_of_subv, 1]]
        Uc = sp_uv[sp_faces[parent_face_of_subv, 2]]
        sub_uvs = u[:, None] * Ua + v[:, None] * Ub + w[:, None] * Uc
        new_uvs_per_face = sub_uvs[out_f].astype(np.float32)  # (F_sub, 3, 2)

    # 7. Propagate parent mat_ids to children.
    new_mat_ids = mat_ids_p[out_face_index] if mat_ids_p is not None else None

    new_obj = copy.copy(obj)
    new_obj["vertices"] = out_v.astype(np.float32)
    new_obj["faces"]    = out_f.astype(np.int32)
    new_obj["normals"]  = normals_face_vert.astype(np.float32)
    if new_uvs_per_face is not None:
        new_obj["uvs"] = new_uvs_per_face
    if new_mat_ids is not None:
        new_obj["mat_ids"] = np.asarray(new_mat_ids).astype(mat_ids_p.dtype)
    return new_obj
