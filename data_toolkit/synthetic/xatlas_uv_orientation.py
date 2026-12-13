"""Signed geometric seam transport, global chart solve, and verified part anchors."""

from __future__ import annotations
from collections import deque
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial import cKDTree
from data_toolkit.synthetic.inherited_uv_contract import (
    Union,
    derivatives,
    unit,
    load_policy as thresholds,
)
from data_toolkit.synthetic.xatlas_uv_unwrap import load_policy


def wrap(x):
    return (np.asarray(x) + np.pi) % (2 * np.pi) - np.pi


def topology(mesh):
    p, f = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    u = Union(len(p))
    size = np.ptp(p, axis=0).max()
    for a, b in sorted(
        cKDTree(p).query_pairs(size * thresholds()["position_relative_tolerance"])
    ):
        u.join(a, b)
    vf = u.labels()[f]
    edges = {}
    physical, valid = Union(len(f)), Union(len(f))
    seams = []
    for i, tri in enumerate(vf):
        for k in range(3):
            a, b = int(tri[k]), int(tri[(k + 1) % 3])
            edges.setdefault(tuple(sorted((a, b))), []).append((i, k, a, b))
    for entries in edges.values():
        for b in entries[1:]:
            physical.join(entries[0][0], b[0])
        if len(entries) != 2:
            continue
        (a, ka, va, vb), (b, kb, vc, vd) = entries
        if va != vd or vb != vc:
            continue
        valid.join(a, b)
        seams.append((a, b, p[f[a, (ka + 1) % 3]] - p[f[a, ka]]))
    return dict(physical=physical.labels(), valid=valid.labels(), edges=seams)


def graph(mesh, charts):
    topo = topology(mesh)
    ids = np.unique(charts)
    if not np.array_equal(ids, np.arange(len(ids))):
        raise ValueError("chart IDs must be dense")
    edges = [(a, b, e) for a, b, e in topo["edges"] if charts[a] != charts[b]]
    a = np.array([v[0] for v in edges], int)
    b = np.array([v[1] for v in edges], int)
    vectors = np.array([v[2] for v in edges]).reshape(-1, 3)
    length = np.linalg.norm(vectors, axis=1)
    p, f = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    cross = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    normals = unit(cross)
    areas = np.linalg.norm(cross, axis=1) / 2
    axis = unit(vectors)
    phi = np.arctan2(
        np.einsum("ij,ij->i", axis, np.cross(normals[a], normals[b])),
        np.einsum("ij,ij->i", normals[a], normals[b]),
    )
    cc = Union(len(ids))
    for i, j in zip(charts[a], charts[b]):
        cc.join(i, j)
    labels = cc.labels()

    # Geometry-based order is invariant to vertex/face enumeration.
    def face_key(i):
        tri = p[f[i]]
        tri = tri[np.lexsort(tri.T[::-1])]
        return tuple(tri.ravel())

    face_roots = [
        min(np.flatnonzero(charts == c), key=lambda i: (-areas[i], face_key(i)))
        for c in ids
    ]
    chart_area = np.bincount(charts, weights=areas)
    roots = [
        min(
            np.flatnonzero(labels == g),
            key=lambda c: (-chart_area[c], face_key(face_roots[c])),
        )
        for g in np.unique(labels)
    ]
    return dict(
        a=a,
        b=b,
        i=charts[a],
        j=charts[b],
        length=length,
        axis=axis,
        phi=phi,
        normals=normals,
        areas=areas,
        roots=roots,
        labels=labels,
        face_roots=face_roots,
        topology=topo,
    )


def seam_residual(tangent, g):
    ta = unit(tangent[g["a"]])
    tb = unit(tangent[g["b"]])
    axis = g["axis"]
    phi = g["phi"][:, None]
    transported = (
        ta * np.cos(phi)
        + np.cross(axis, ta) * np.sin(phi)
        + axis * np.sum(axis * ta, axis=1)[:, None] * (1 - np.cos(phi))
    )
    return np.arctan2(
        np.sum(transported * np.cross(g["normals"][g["b"]], tb), axis=1),
        np.sum(transported * tb, axis=1),
    )


def rotate_uv(mesh, charts, theta):
    uv = np.asarray(mesh.visual.uv)
    result = uv.copy()
    for c in np.unique(charts):
        indices = np.unique(mesh.faces[charts == c])
        center = uv[indices].mean(axis=0)
        co, si = np.cos(theta[c]), np.sin(theta[c])
        rot = np.array([[co, -si], [si, co]])
        result[indices] = (uv[indices] - center) @ rot.T + center
    return result


def part_frame(mesh, cfg):
    """Exact uniform surface second moment, independent of seam vertex duplication."""
    tri = np.asarray(mesh.vertices)[mesh.faces]
    area = mesh.area_faces
    weight = area / area.sum()
    centroid = np.sum(weight[:, None] * tri.mean(axis=1), axis=0)
    q = tri - centroid
    total = q.sum(axis=1)
    second = (
        np.einsum("fki,fkj->fij", q, q) + np.einsum("fi,fj->fij", total, total)
    ) / 12
    cov = np.einsum("f,fij->ij", weight, second)
    values, axes = np.linalg.eigh(cov)
    values = values[::-1]
    axes = axes[:, ::-1]
    gaps = (values[:-1] - values[1:]) / max(values[0], 1e-30)
    mode = "surface_pca"
    confidence = "verified"
    signs = []
    # Canonical coordinates are a declared fallback, never a guessed semantic up.
    if np.min(gaps) < cfg["eigen_gap_min"]:
        axes = np.eye(3)
        mode = "canonical_xyz_degenerate_eigenspace"
    if np.any(np.abs(gaps - cfg["eigen_gap_min"]) <= cfg["eigen_gap_margin"]):
        confidence = "unverified_transition"
    if mode == "surface_pca":
        for i in range(3):
            order = np.argsort(-np.abs(axes[:, i]))
            margin = abs(axes[order[0], i]) - abs(axes[order[1], i])
            if margin < cfg["sign_margin"]:
                confidence = "unverified_sign"
            sign = 1 if axes[order[0], i] >= 0 else -1
            axes[:, i] *= sign
            signs.append(sign)
        if np.linalg.det(axes) < 0:
            axes[:, 2] *= -1
            signs[2] *= -1
    return dict(
        method=mode,
        axes=axes.T.tolist(),
        centroid=centroid.tolist(),
        eigenvalues=values.tolist(),
        relative_gaps=gaps.tolist(),
        signs=signs,
        confidence=confidence,
    )


def anchors(mesh, charts, g, cfg):
    frame = part_frame(mesh, cfg)
    _, t, b = derivatives(mesh.vertices, mesh.faces, mesh.visual.uv)
    result = []
    angles = {}
    for root in g["roots"]:
        face = g["face_roots"][root]
        normal = g["normals"][face]
        for axis_index, axis in enumerate(frame["axes"]):
            projected = np.asarray(axis) - np.dot(axis, normal) * normal
            if np.linalg.norm(projected) >= cfg["projection_min"]:
                break
        direction = unit(projected)
        basis = np.column_stack((t[face], b[face]))
        cond = float(np.linalg.cond(basis))
        coeff = np.linalg.lstsq(basis, direction, rcond=None)[0]
        angle = float(np.arctan2(coeff[0], coeff[1]))
        angles[int(root)] = angle
        result.append(
            dict(
                root_chart=int(root),
                root_face=int(face),
                axis_index=axis_index,
                direction=direction.tolist(),
                condition=cond,
                angle=angle,
                confidence="verified"
                if frame["confidence"] == "verified" and cond <= cfg["condition_max"]
                else "unverified",
            )
        )
    return angles, dict(frame=frame, components=result, version=cfg["version"])


def check_anchors(mesh, charts, record, cfg=None):
    """Reconstruct the frame/roots from geometry; do not trust saved pass flags."""
    cfg = (cfg or load_policy())["anchors"]
    g = graph(mesh, charts)
    _, expected = anchors(mesh, charts, g, cfg)
    if record.get("version") != cfg["version"] or len(
        record.get("components", [])
    ) != len(expected["components"]):
        return dict(status="unknown", reason="missing_anchor_evidence")
    # Recomputed frame is authoritative; supplied lineage must agree.
    if not np.allclose(
        record["frame"]["axes"], expected["frame"]["axes"], atol=1e-6, rtol=0
    ):
        return dict(status="fail", reason="anchor_frame_mismatch")
    _, _, b = derivatives(mesh.vertices, mesh.faces, mesh.visual.uv)
    angles = []
    confident = True
    for old, new in zip(record["components"], expected["components"]):
        if old["root_chart"] != new["root_chart"] or not np.allclose(
            old["direction"], new["direction"], atol=1e-6, rtol=0
        ):
            return dict(status="fail", reason="anchor_root_mismatch")
        confident &= new["confidence"] == "verified"
        direction = unit(b[new["root_face"]])
        angle = float(
            np.degrees(
                np.arctan2(
                    np.linalg.norm(np.cross(direction, new["direction"])),
                    np.dot(direction, new["direction"]),
                )
            )
        )
        angles.append(angle)
    # Each physical component must have exactly one connected chart-graph root.
    mapping = [
        set(charts[g["topology"]["valid"] == c])
        for c in np.unique(g["topology"]["valid"])
    ]
    connected = all(len(set(g["labels"][list(s)])) == 1 for s in mapping) and len(
        mapping
    ) == len(g["roots"])
    status = (
        "pass"
        if confident
        and connected
        and max(angles, default=180) <= cfg["alignment_max_deg"]
        else "unknown"
        if not confident
        else "fail"
    )
    return dict(
        status=status,
        alignment_deg=angles,
        frame_confidence=expected["frame"]["confidence"],
        complete_component_coverage=connected,
    )


def solve(mesh, charts, *, anchored=False, cfg=None):
    cfg = cfg or load_policy()
    g = graph(mesh, charts)
    det, t, b = derivatives(mesh.vertices, mesh.faces, mesh.visual.uv)
    residual = seam_residual(t, g)
    n = int(np.max(charts) + 1)
    theta = np.zeros(n)
    fixed = {int(r): 0.0 for r in g["roots"]}
    anchor_record = None
    if anchored:
        fixed, anchor_record = anchors(mesh, charts, g, cfg["anchors"])
    # Per-edge signed constraints remain distinct even for the same chart pair.
    parity = np.sign(det[g["a"]])
    delta = -residual * parity
    adjacency = [[] for _ in range(n)]
    for k, (i, j) in enumerate(zip(g["i"], g["j"])):
        adjacency[i].append((int(j), float(delta[k]), float(g["length"][k])))
        adjacency[j].append((int(i), float(-delta[k]), float(g["length"][k])))
    visited = set(fixed)
    queue = deque(sorted(fixed))
    for r, value in fixed.items():
        theta[r] = value
    while queue:
        i = queue.popleft()
        for j, d, _ in sorted(adjacency[i], key=lambda x: (-x[2], x[0], x[1])):
            if j not in visited:
                theta[j] = theta[i] + d
                visited.add(j)
                queue.append(j)
    free = np.array([i for i in range(n) if i not in fixed], int)
    weights = np.sqrt(g["length"] / max(g["length"].sum(), 1e-30))
    tol = cfg["solver"]["tolerance"]
    pattern = lil_matrix((len(residual), len(free)), dtype=int)
    lookup = {int(c): k for k, c in enumerate(free)}
    for k, (i, j) in enumerate(zip(g["i"], g["j"])):
        for c in (i, j):
            if int(c) in lookup:
                pattern[k, lookup[int(c)]] = 1
    pattern = pattern.tocsr()

    def expand(x):
        result = theta.copy()
        result[free] = x
        return result

    def linear(x):
        angles = expand(x)
        return weights * wrap(angles[g["j"]] - angles[g["i"]] - delta)

    def actual(x):
        angles = expand(x)[charts]
        rotated = t * np.cos(angles)[:, None] - b * np.sin(angles)[:, None]
        return weights * seam_residual(rotated, g)

    status = True
    message = "no free seam variables"
    nfev = 0
    linear_objective = 0.0
    if len(free) and len(residual):
        opts = dict(
            ftol=tol,
            xtol=tol,
            gtol=tol,
            max_nfev=cfg["solver"]["max_nfev"],
            jac_sparsity=pattern if len(free) > 1 else None,
        )
        fit = least_squares(linear, theta[free], **opts)
        theta = expand(fit.x)
        linear_objective = float(np.sum(fit.fun**2))
        # Always independently refine actual derivatives, including skew charts.
        refined = least_squares(actual, theta[free], **opts)
        theta = expand(refined.x)
        status = bool(refined.success)
        message = refined.message
        nfev = fit.nfev + refined.nfev
    uv = rotate_uv(mesh, charts, theta)
    _, final_t, _ = derivatives(mesh.vertices, mesh.faces, uv)
    final = seam_residual(final_t, g)
    record = dict(
        version=cfg["solver"]["version"],
        converged=status,
        message=message,
        nfev=nfev,
        angles=theta.tolist(),
        roots=[int(r) for r in g["roots"]],
        graph_components=int(len(g["roots"])),
        constraint_count=len(residual),
        cycle_rank=int(len(residual) - n + len(g["roots"])),
        objective_before=float(np.sum(weights**2 * residual**2)),
        linear_objective=linear_objective,
        objective_after=float(np.sum(weights**2 * final**2)),
        residual_degrees=np.degrees(final).tolist(),
        seam_lengths=g["length"].tolist(),
        anchors=anchor_record,
    )
    return uv, record
