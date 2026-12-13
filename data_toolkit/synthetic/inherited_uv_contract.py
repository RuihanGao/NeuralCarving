"""Strict inherited UV checks. No geometry, chart, normal or winding repair."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

POLICY_PATH = Path(__file__).with_name("inherited_uv_policy.json")


def load_policy(path=None):
    p = json.loads(Path(path or POLICY_PATH).read_text())
    required = json.loads(POLICY_PATH.read_text())
    if set(p) != set(required):
        raise ValueError("policy fields differ from supported schema")
    for key in required.keys() - {"version", "calibration_status"}:
        if not np.isfinite(p[key]) or p[key] < 0:
            raise ValueError("invalid policy value: " + key)
    if not p["version"] or p["calibration_status"] not in ("pilot", "calibrated"):
        raise ValueError("invalid policy identity")
    return p


def policy_hash(policy):
    return hashlib.sha256(
        json.dumps(policy, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


class Union:
    def __init__(self, n):
        self.parent = np.arange(n)

    def root(self, a):
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return int(a)

    def join(self, a, b):
        self.parent[self.root(a)] = self.root(b)

    def labels(self):
        return np.unique(
            [self.root(a) for a in range(len(self.parent))], return_inverse=True
        )[1]


def derivatives(p, f, uv):
    e1, e2 = p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]
    d1, d2 = uv[f[:, 1]] - uv[f[:, 0]], uv[f[:, 2]] - uv[f[:, 0]]
    det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    safe = np.where(det != 0, det, 1)
    t = (e1 * d2[:, 1, None] - e2 * d1[:, 1, None]) / safe[:, None]
    b = (e2 * d1[:, 0, None] - e1 * d2[:, 0, None]) / safe[:, None]
    return det, t, b


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-30)


def weighted_quantile(values, weights, q):
    order = np.argsort(values)
    i = np.searchsorted(np.cumsum(weights[order]), q * np.sum(weights), side="left")
    return float(values[order[min(i, len(order) - 1)]])


def audit_mesh(mesh, policy=None):
    """One semantic part; UV is trimesh's internal V-up mapping, not glTF bytes.

    Position welding is used only for adjacency, never to rewrite corner data.
    Ambiguous duplicate faces/nonmanifold edges and inconsistent winding fail.
    """
    cfg = policy or load_policy()
    r = dict(
        filter_rule_version=cfg["version"],
        uv_policy="inherited",
        failures=[],
        orientation_status="unverified",
        final_status="fail",
        uv_missing_count=0,
    )

    def fail(reason):
        if reason not in r["failures"]:
            r["failures"].append(reason)

    p, f = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    n = (
        mesh._cache.cache.get("vertex_normals")
        if "vertex_normals" in mesh._cache
        else None
    )
    uv = getattr(mesh.visual, "uv", None)
    r["num_faces"] = len(f)
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or not len(p)
        or not np.isfinite(p).all()
        or f.ndim != 2
        or f.shape[1] != 3
        or not len(f)
        or f.dtype.kind not in "iu"
        or np.any(f < 0)
        or np.any(f >= len(p))
    ):
        fail("GEO-1:invalid_geometry")
        return r
    if (
        n is None
        or np.shape(n) != p.shape
        or not np.isfinite(n).all()
        or np.any(np.abs(np.linalg.norm(n, axis=1) - 1) > cfg["normal_unit_tolerance"])
    ):
        fail("GEO-1:invalid_authored_normals")
    if uv is None or np.shape(uv) != (len(p), 2) or not np.isfinite(uv).all():
        r["uv_missing_count"] = len(f) * 3
        fail("UV-0:missing_or_nonfinite")
        return r
    uv = np.asarray(uv, dtype=float)
    size = float(np.ptp(p, axis=0).max())
    cross = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    areas = np.linalg.norm(cross, axis=1) / 2
    r["surface_area"] = float(areas.sum())
    sliver = areas <= cfg["geometry_area_relative_tolerance"] * size**2
    r["geometry_sliver_face_count"] = int(sliver.sum())
    # Keep strict topology unambiguous: even excluded numerical slivers are not
    # silently deleted. Such inputs cannot supply reliable tangent frames.
    if sliver.any() or size <= 0:
        fail("GEO-1:degenerate_triangle")
        return r
    det, tangent, _ = derivatives(p, f, uv)
    du1, du2 = uv[f[:, 1]] - uv[f[:, 0]], uv[f[:, 2]] - uv[f[:, 0]]
    uvscale = np.maximum(np.sum(du1**2, axis=1), np.sum(du2**2, axis=1))
    bad = np.abs(det) <= cfg["uv_determinant_relative_tolerance"] * uvscale
    r.update(
        uv_degenerate_face_count=int(bad.sum()),
        uv_degenerate_surface_area_ratio=float(areas[bad].sum() / areas.sum()),
    )
    if bad.any():
        fail("UV-1:degenerate_parameterization")
        return r
    vertices = Union(len(p))
    for a, b in cKDTree(p).query_pairs(size * cfg["position_relative_tolerance"]):
        vertices.join(a, b)
    vf = vertices.labels()[f]
    if len(np.unique(np.sort(vf, axis=1), axis=0)) != len(f):
        fail("GEO-1:ambiguous_coincident_faces")
        return r
    edges = {}
    for fi, tri in enumerate(vf):
        for k in range(3):
            a, b = int(tri[k]), int(tri[(k + 1) % 3])
            edges.setdefault(tuple(sorted((a, b))), []).append((fi, k, a, b))
    geom, island = Union(len(f)), Union(len(f))
    seams = []
    uv_tol = cfg["uv_relative_tolerance"] * max(float(np.sqrt(uvscale).max()), 1e-30)
    for entries in edges.values():
        if len(entries) > 2:
            fail("GEO-1:nonmanifold_edge")
            continue
        if len(entries) != 2:
            continue
        (a, ka, va, vb), (b, kb, vc, vd) = entries
        if va != vd or vb != vc:
            fail("GEO-1:inconsistent_winding")
            continue
        geom.join(a, b)
        qa = uv[f[a, [ka, (ka + 1) % 3]]]
        qb = uv[f[b, [(kb + 1) % 3, kb]]]
        if np.allclose(qa, qb, atol=uv_tol, rtol=0):
            island.join(a, b)
        else:
            seams.append((a, b, p[f[a, (ka + 1) % 3]] - p[f[a, ka]]))
    il, gl = island.labels(), geom.labels()
    signs, fold_area = [], 0.0
    for i in np.unique(il):
        mask = il == i
        positive, negative = (
            areas[mask & (det > 0)].sum(),
            areas[mask & (det < 0)].sum(),
        )
        fold_area += min(positive, negative)
        if positive > 0 and negative > 0:
            fail("UV-2:foldover")
        if areas[mask].sum() / areas.sum() >= cfg["significant_island_area_ratio"]:
            signs.append(1 if positive >= negative else -1)
    r.update(
        num_uv_islands=int(il.max() + 1),
        num_geom_components=int(gl.max() + 1),
        uv_foldover_surface_area_ratio=float(fold_area / areas.sum()),
        island_handedness_set=sorted(set(signs)),
    )
    if len(set(signs)) != 1:
        fail("ORI-1:mixed_parity")
        r["orientation_status"] = "fail_mixed_parity"
    if r["num_geom_components"] != 1:
        fail("ORI-3:disconnected_components")
        r["orientation_status"] = "unverified_disconnected_components"
    normals, tangents = unit(cross), unit(tangent)
    angles, lengths = [], []
    for a, b, edge in seams:
        if il[a] == il[b]:
            continue
        axis = unit(edge)
        phi = np.arctan2(
            np.dot(axis, np.cross(normals[a], normals[b])),
            np.dot(normals[a], normals[b]),
        )
        # Edge-constrained unfolding avoids the unstable minimal-rotation axis
        # near antiparallel normals. The common oriented edge is authoritative.
        t = tangents[a]
        transported = (
            t * np.cos(phi)
            + np.cross(axis, t) * np.sin(phi)
            + axis * np.dot(axis, t) * (1 - np.cos(phi))
        )
        theta = np.arctan2(
            np.dot(transported, np.cross(normals[b], tangents[b])),
            np.dot(transported, tangents[b]),
        )
        angles.append(abs(np.degrees(theta)))
        lengths.append(np.linalg.norm(edge))
    angles, lengths = np.asarray(angles), np.asarray(lengths)
    r["seam_length"] = float(lengths.sum())
    for name, q in [("median", 0.5), ("p95", 0.95)]:
        r[f"seam_rotation_{name}_deg"] = (
            weighted_quantile(angles, lengths, q) if len(angles) else 0.0
        )
    for deg in (30, 45, 80):
        r[f"seam_length_gt_{deg}deg_ratio"] = (
            float(lengths[angles > deg].sum() / lengths.sum()) if len(angles) else 0.0
        )
    if (
        r["seam_rotation_p95_deg"] > cfg["seam_rotation_p95_max_deg"]
        or r["seam_length_gt_45deg_ratio"] > cfg["seam_length_gt_45deg_max_ratio"]
    ):
        fail("ORI-2:seam_rotation")
        r["orientation_status"] = "fail_seam_rotation"
    if not r["failures"]:
        r.update(final_status="pass", orientation_status="pass_strict")
    return r


def require_pass(report):
    if report["final_status"] != "pass":
        raise ValueError("; ".join(report["failures"]))


def check_tangents(p, f, uv, n, tangent, cfg=None):
    """Validate glTF bytes: handedness is derived from (u,1-v), as measured here."""
    cfg = cfg or load_policy()
    n, tangent = np.asarray(n), np.asarray(tangent)
    if tangent.shape != (len(p), 4) or not np.isfinite(tangent).all():
        raise ValueError("TBN-1:invalid_tangent")
    t, w = tangent[:, :3], tangent[:, 3]
    dots = np.abs(np.sum(n * t, axis=1))
    if np.any(
        np.abs(np.linalg.norm(t, axis=1) - 1) > cfg["tangent_tolerance"]
    ) or np.any(dots > cfg["tangent_tolerance"]):
        raise ValueError("TBN-1:nonorthonormal_tangent")
    if not np.isin(w, [-1, 1]).all() or np.any(np.ptp(w[f], axis=1) != 0):
        raise ValueError("TBN-2:invalid_w")
    flipped = np.array(uv, copy=True)
    flipped[:, 1] = 1 - flipped[:, 1]
    _, _, b = derivatives(p, f, flipped)
    expected = np.sign(np.sum(np.cross(n[f], t[f]) * b[:, None, :], axis=2))
    if np.any(expected != w[f]):
        raise ValueError("TBN-2:w_mismatch")
    return dict(
        tangent_invalid_ratio=0.0,
        tangent_orthogonality_max_abs_dot=float(dots.max()),
        tangent_w_mismatch_ratio=0.0,
    )
