"""Audited face-local repair of invalid reconstructed Mikk frames.

This operates on derived reconstruction geometry, never authored source normals.
"""
from __future__ import annotations

import numpy as np
from eval.lib.normal_frames import uv_tangent_frame


def positive_faces(vertices, faces):
    tri = np.asarray(vertices, np.float32)[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(cross, axis=-1) * .5
    if not np.isfinite(area).all():
        raise ValueError("nonfinite reconstructed face area")
    return area > 0


def mikk_with_face_fallback(vertices, faces, uvs, normals, max_removed_area_ratio=1e-4):
    """Split only invalid-frame faces and use their geometric corner normals.

    Mikk can return zero tangents when a smoothed normal lies in a face plane.
    Flat normals on just those faces define a valid surface frame; valid faces
    retain their input normals. A face still invalid in isolation with geometric
    normals is numerically degenerate; remove it within the fixed area budget.
    Report every changed/removed face and corner normal.
    """
    p = np.asarray(vertices, np.float32)[faces].reshape(-1, 3)
    n = np.asarray(normals, np.float32)[faces].reshape(-1, 3).copy()
    uv = np.asarray(uvs, np.float32)[faces].reshape(-1, 2)
    f = np.arange(len(p), dtype=np.int32).reshape(-1, 3)
    original_faces = f.copy()
    face_ids = np.arange(len(f))
    if not positive_faces(p, f).all():
        raise ValueError("zero-area reconstruction reached tangent generation")
    original_n = n.copy()
    tri = p[f]
    flat = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    flat /= np.linalg.norm(flat, axis=-1, keepdims=True)
    tri64 = tri.astype(np.float64)
    areas = np.linalg.norm(np.cross(tri64[:, 1] - tri64[:, 0], tri64[:, 2] - tri64[:, 0]), axis=-1) * .5
    invalid_n = ~np.isfinite(n).all(-1) | (abs(np.linalg.norm(n, axis=-1) - 1) > .002)
    repaired = invalid_n.reshape(-1, 3).any(axis=1)
    n[f[repaired]] = flat[repaired, None, :]
    # Generate in the final serialized glTF frame. Near a degenerate smoothing
    # configuration, float32 Mikk results can change under an axis permutation.
    # Rotate the canonical result back for baking, then export it unchanged.
    p_gltf = p[:, [0, 2, 1]] * np.array([1, 1, -1], np.float32)
    iterations = []
    removed = []
    for _ in range(8):
        n_gltf = n[:, [0, 2, 1]] * np.array([1, 1, -1], np.float32)
        t_gltf, w = uv_tangent_frame(p_gltf, f, uv, n_gltf, flip_v=True)
        invalid_t = ~np.isfinite(t_gltf).all(-1) | (abs(np.linalg.norm(t_gltf, axis=-1) - 1) > .002)
        bad = invalid_t.any(axis=1)
        if not bad.any():
            break
        persistent = bad & repaired[face_ids]
        if persistent.any():
            # Tiny positive-area slivers can have acos(edge_dot)==0 in float32,
            # giving a zero corner weight even with flat normals. Remove only
            # faces that also fail in isolation; do not hide an averaging bug.
            for i in np.flatnonzero(persistent):
                isolated, _ = uv_tangent_frame(p_gltf, f[i:i+1], uv, n_gltf, flip_v=True)
                if np.all(abs(np.linalg.norm(isolated, axis=-1) - 1) <= .002):
                    raise ValueError("invalid Mikk averaging with a valid isolated face")
            removed.extend(face_ids[persistent].tolist())
            if len(removed) == len(original_faces) or areas[removed].sum() / areas.sum() > max_removed_area_ratio:
                raise ValueError("numerical Mikk cleanup exceeds reconstruction area budget")
            f, face_ids = f[~persistent], face_ids[~persistent]
            continue
        ids = face_ids[bad]
        iterations.append(ids.tolist())
        repaired[ids] = True
        n[f[bad]] = flat[ids, None, :]
    else:
        raise ValueError("reconstructed frame fallback did not converge")
    t = t_gltf[..., [0, 2, 1]] * [1, -1, 1]
    ids = np.flatnonzero(repaired)
    return p, f, uv, n, t, w, dict(
        rule="geometric normals on invalid-Mikk-frame faces only",
        canonical_frame="serialized glTF Y-up; exact inverse rotation for baking",
        face_ids=ids.tolist(), before_normals=original_n[original_faces[repaired]].tolist(),
        after_normals=n[original_faces[repaired]].tolist(), input_faces=len(original_faces),
        output_faces=len(f), changed_faces=len(ids), repair_iterations=iterations,
        removed_numerically_degenerate_face_ids=removed, removed_area=float(areas[removed].sum()),
        removed_area_ratio=float(areas[removed].sum()/areas.sum()), max_removed_area_ratio=max_removed_area_ratio)


def uv_before_trimesh_export(uv):
    """Invert V in float64 so trimesh's second inversion retains float32 bits."""
    result = np.asarray(uv, dtype=np.float64).copy()
    result[:, 1] = 1 - result[:, 1]
    return result
