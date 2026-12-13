"""Read-only, non-short-circuit source diagnostics; production rules unchanged.

Derived from inherited_uv_contract.audit_mesh, with explicit measurement masks.
On clean inputs matches production; on invalid inputs reports additional valid
measurements and coverage. A partial orientation metric is not full-part proof.
"""
from __future__ import annotations
import numpy as np
from scipy.spatial import cKDTree
from data_toolkit.synthetic.inherited_uv_contract import (
    Union, derivatives, unit, weighted_quantile, load_policy,
)

def audit_all_mesh(mesh, policy=None):
    """One semantic part; UV is trimesh's internal V-up mapping, not glTF bytes.

    Position welding is used only for adjacency, never to rewrite corner data.
    Diagnostic census: independent checks continue after any failure.
    Undefined face derivatives are excluded and their coverage is recorded.
    """
    cfg = policy or load_policy()
    r = dict(
        filter_rule_version=cfg["version"],
        uv_policy="inherited",
        failures=[],
        orientation_status="unverified",
        final_status="fail",
        uv_missing_count=0,
        checks={},
    )

    def fail(reason):
        if reason not in r["failures"]:
            r["failures"].append(reason)

    def check(name, failed, coverage="complete", **details):
        r["checks"][name] = dict(status="fail" if failed else
            ("pass" if coverage == "complete" else "unknown"), coverage=coverage, **details)
        if failed:
            fail(name)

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
        check("GEO-1:invalid_geometry", True)
        r["unavailable_reason"] = "invalid position/index arrays prevent face measurements"
        return r
    check("GEO-1:invalid_geometry", False)
    if (
        n is None
        or np.shape(n) != p.shape
        or not np.isfinite(n).all()
        or np.any(np.abs(np.linalg.norm(n, axis=1) - 1) > cfg["normal_unit_tolerance"])
    ):
        check("GEO-1:invalid_authored_normals", True)
    else:
        check("GEO-1:invalid_authored_normals", False)
    if uv is None or np.shape(uv) != (len(p), 2):
        uv = np.full((len(p), 2), np.nan)
    uv = np.asarray(uv, dtype=float)
    finite_uv = np.isfinite(uv).all(axis=1)
    face_uv = finite_uv[f].all(axis=1)
    r["uv_missing_count"] = int((~finite_uv[f]).sum())
    check("UV-0:missing_or_nonfinite", not finite_uv.all())
    size = float(np.ptp(p, axis=0).max())
    cross = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    areas = np.linalg.norm(cross, axis=1) / 2
    r["surface_area"] = float(areas.sum())
    sliver = areas <= cfg["geometry_area_relative_tolerance"] * size**2
    r["geometry_sliver_face_count"] = int(sliver.sum())
    # Keep strict topology unambiguous: even excluded numerical slivers are not
    # silently deleted. Such inputs cannot supply reliable tangent frames.
    check("GEO-1:degenerate_triangle", bool(sliver.any() or size <= 0))
    total_area = float(areas.sum())
    denominator = total_area if total_area > 0 else 1.0
    r["geometry_sliver_surface_area_ratio"] = float(areas[sliver].sum() / denominator)
    det, tangent, _ = derivatives(p, f, uv)
    du1, du2 = uv[f[:, 1]] - uv[f[:, 0]], uv[f[:, 2]] - uv[f[:, 0]]
    uvscale = np.maximum(np.sum(du1**2, axis=1), np.sum(du2**2, axis=1))
    bad = face_uv & (np.abs(det) <= cfg["uv_determinant_relative_tolerance"] * uvscale)
    valid_frame = face_uv & ~bad & ~sliver
    r.update(
        uv_degenerate_face_count=int(bad.sum()),
        uv_degenerate_surface_area_ratio=float(areas[bad].sum() / denominator),
    )
    check("UV-1:degenerate_parameterization", bool(bad.any()),
          "complete" if face_uv.all() else "partial" if face_uv.any() else "unavailable",
          evaluated_faces=int(face_uv.sum()), total_faces=len(f))
    r["valid_frame_face_count"] = int(valid_frame.sum())
    r["valid_frame_surface_area_ratio"] = float(areas[valid_frame].sum() / denominator)
    vertices = Union(len(p))
    for a, b in cKDTree(p).query_pairs(size * cfg["position_relative_tolerance"]):
        vertices.join(a, b)
    vf = vertices.labels()[f]
    _, duplicate_inverse, duplicate_counts = np.unique(np.sort(vf, axis=1), axis=0,
        return_inverse=True, return_counts=True)
    duplicate = duplicate_counts[duplicate_inverse] > 1
    check("GEO-1:ambiguous_coincident_faces", bool(duplicate.any()),
          affected_faces=int(duplicate.sum()))
    edges = {}
    for fi, tri in enumerate(vf):
        for k in range(3):
            a, b = int(tri[k]), int(tri[(k + 1) % 3])
            edges.setdefault(tuple(sorted((a, b))), []).append((fi, k, a, b))
    geom, island = Union(len(f)), Union(len(f))
    seams = []
    topology_bad_faces = duplicate.copy()
    nonmanifold_count, winding_count, collapsed_edge_count = 0, 0, 0
    geometric_all = Union(len(f))
    uv_tol = cfg["uv_relative_tolerance"] * max(float(np.sqrt(uvscale[face_uv]).max()) if face_uv.any() else 0.0, 1e-30)
    for edge_key, entries in edges.items():
        for entry in entries[1:]:
            geometric_all.join(entries[0][0], entry[0])
        if edge_key[0] == edge_key[1]:
            collapsed_edge_count += 1
            topology_bad_faces[[entry[0] for entry in entries]] = True
        if len(entries) > 2:
            nonmanifold_count += 1
            topology_bad_faces[[entry[0] for entry in entries]] = True
            continue
        if len(entries) != 2:
            continue
        (a, ka, va, vb), (b, kb, vc, vd) = entries
        if va != vd or vb != vc:
            winding_count += 1
            topology_bad_faces[[a, b]] = True
            continue
        geom.join(a, b)
        if not (face_uv[a] and face_uv[b]):
            continue
        qa = uv[f[a, [ka, (ka + 1) % 3]]]
        qb = uv[f[b, [(kb + 1) % 3, kb]]]
        if np.allclose(qa, qb, atol=uv_tol, rtol=0):
            island.join(a, b)
        else:
            seams.append((a, b, p[f[a, (ka + 1) % 3]] - p[f[a, ka]]))
    check("GEO-1:nonmanifold_edge", nonmanifold_count > 0, edge_count=nonmanifold_count)
    check("GEO-1:inconsistent_winding", winding_count > 0, edge_count=winding_count)
    il, gl = island.labels(), geom.labels()
    r["num_geom_components_all_edges"] = int(geometric_all.labels().max() + 1)
    r["collapsed_welded_edge_count"] = collapsed_edge_count
    r["topology_ambiguous_face_count"] = int(topology_bad_faces.sum())
    signs, fold_area = [], 0.0
    foldover = False
    # Preserve island connectivity, but do not infer parity from undefined frames.
    orientation_valid = valid_frame & ~topology_bad_faces
    orientation_coverage = ("complete" if orientation_valid.all() else
                            "partial" if orientation_valid.any() else "unavailable")
    significant_unknown = 0
    island_area = np.bincount(il, weights=areas)
    positives = np.bincount(il, weights=np.where(orientation_valid & (det > 0), areas, 0))
    negatives = np.bincount(il, weights=np.where(orientation_valid & (det < 0), areas, 0))
    unknown_areas = np.bincount(il, weights=np.where(~orientation_valid, areas, 0))
    for area, positive, negative, unknown_area in zip(island_area, positives, negatives, unknown_areas):
        fold_area += min(positive, negative)
        if positive > 0 and negative > 0:
            foldover = True
        if area / denominator >= cfg["significant_island_area_ratio"]:
            # An island majority must be robust to its unmeasurable surface area.
            if positive + negative > 0 and (unknown_area == 0 or abs(positive - negative) > unknown_area):
                signs.append(1 if positive >= negative else -1)
            else:
                significant_unknown += 1
    check("UV-2:foldover", foldover, orientation_coverage)
    r["significant_islands_unknown_parity"] = significant_unknown
    r.update(
        num_uv_islands=int(il.max() + 1),
        num_geom_components=int(gl.max() + 1),
        uv_foldover_surface_area_ratio=float(fold_area / denominator),
        island_handedness_set=sorted(set(signs)),
    )
    check("ORI-1:mixed_parity", len(set(signs)) > 1,
          "complete" if orientation_coverage == "complete" and not significant_unknown else orientation_coverage)
    if len(set(signs)) > 1:
        r["orientation_status"] = "fail_mixed_parity"
    check("ORI-3:disconnected_components", r["num_geom_components"] != 1)
    if r["num_geom_components"] != 1:
        r["orientation_status"] = "unverified_disconnected_components"
    normals, tangents = unit(cross), unit(tangent)
    angles, lengths = [], []
    excluded_seam_length = 0.0
    excluded_seam_count = 0
    for a, b, edge in seams:
        if il[a] == il[b]:
            continue
        if not (orientation_valid[a] and orientation_valid[b]) or np.linalg.norm(edge) == 0:
            excluded_seam_length += float(np.linalg.norm(edge))
            excluded_seam_count += 1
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
    r["excluded_seam_length"] = excluded_seam_length
    r["excluded_seam_count"] = excluded_seam_count
    r["measured_seam_count"] = len(angles)
    r["seam_length_coverage_ratio"] = float(lengths.sum() / (lengths.sum() + excluded_seam_length)) if lengths.sum() + excluded_seam_length else None
    for name, q in [("median", 0.5), ("p95", 0.95)]:
        r[f"seam_rotation_{name}_deg"] = (
            weighted_quantile(angles, lengths, q) if len(angles) else 0.0
        )
    for deg in (30, 45, 80):
        r[f"seam_length_gt_{deg}deg_ratio"] = (
            float(lengths[angles > deg].sum() / lengths.sum()) if len(angles) else 0.0
        )
    seam_failure = (r["seam_rotation_p95_deg"] > cfg["seam_rotation_p95_max_deg"]
        or r["seam_length_gt_45deg_ratio"] > cfg["seam_length_gt_45deg_max_ratio"])
    seam_coverage = ("complete" if orientation_coverage == "complete" else
                     "partial" if len(angles) else "unavailable")
    check("ORI-2:seam_rotation", seam_failure, seam_coverage)
    if seam_failure:
        r["orientation_status"] = "fail_seam_rotation"
    if not r["failures"]:
        if all(c["status"] == "pass" for c in r["checks"].values()):
            r.update(final_status="pass", orientation_status="pass_strict")
        else:
            r.update(final_status="unknown")
    return r

