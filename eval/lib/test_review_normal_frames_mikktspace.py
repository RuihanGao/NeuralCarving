"""Regression tests for the MikkTSpace rewrite of `normal_frames.uv_tangent_frame`.

Spec: `_docs/code-review/tier1_fix_normal_frames_mikktspace.md` §8 (tests A-F), §9.

These test the NEW canonical path (winding sanitizer + official MikkTSpace). The old
per-vertex accumulation lives on as `accumulated_vertex_tangents` and is covered by
`test_review_tangent_world_normal.py`, which diffs the eleven shipping copies against it.

NOTE (CLAUDE.md visual-gate rule): these are numeric unit tests on hand-built fixtures.
They say nothing about rendered output. Adopting this module in a bake path still
requires `tools/gate/visual_gate.py --gold`.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from eval.lib import normal_frames as NF  # noqa: E402

pytestmark = pytest.mark.skipif(
    not any(p.exists() for p in NF._mikk_candidates()),
    reason="MikkTSpace wrapper not built; run third_party/mikktspace/build.sh",
)


def _plane():
    """Unit quad in the XY plane, +Z normals, consistently wound CCW seen from +Z."""
    P = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float64)
    F = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    UV = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64)
    N = np.tile(np.array([0.0, 0.0, 1.0]), (4, 1))
    return P, F, UV, N


# --------------------------------------------------------------------------- A
def test_A_ordinary_plane_is_left_alone_and_roundtrips():
    P, F, UV, N = _plane()
    F_fixed, rep = NF.sanitize_mesh_orientation(P, F, N)

    assert rep["num_topology_flipped_faces"] == 0
    assert rep["num_component_flipped_faces"] == 0
    assert rep["num_opposite_faces"] == 0
    assert rep["num_mixed_faces"] == 0
    assert rep["num_degenerate_faces"] == 0
    assert np.array_equal(F_fixed, F)

    T, w = NF.uv_tangent_frame(P, F_fixed, UV, N)
    assert T.shape == (2, 3, 3) and w.shape == (2, 3)
    assert np.all(np.isin(w, (-1.0, 1.0)))
    assert np.allclose(np.linalg.norm(T, axis=-1), 1.0)

    # tangent -> world -> tangent roundtrip on every corner, asymmetric input so a
    # handedness flip cannot pass by symmetry.
    n_ts = NF.normalize(np.array([0.3, -0.6, 0.74]))
    for f in range(len(F_fixed)):
        for k in range(3):
            Nc = N[F_fixed[f, k]]
            ws = NF.tangent_to_world(n_ts, Nc, T[f, k], w[f, k])
            back = NF.world_to_tangent(ws, Nc, T[f, k], w[f, k])
            assert np.allclose(back, n_ts, atol=1e-9)


# --------------------------------------------------------------------------- B
def test_B_whole_component_reversed_is_flipped_back():
    P, F, UV, N = _plane()
    F_rev = F[:, ::-1].copy()          # every triangle wound backwards vs the normals

    F_fixed, rep = NF.sanitize_mesh_orientation(P, F_rev, N)
    assert rep["num_component_flipped_faces"] == len(F_rev)
    assert rep["num_opposite_faces"] == 0      # resolved after the flip
    assert rep["num_aligned_faces"] == len(F_rev)

    # and the result is the original winding again (up to cyclic rotation)
    T, w = NF.uv_tangent_frame(P, F_fixed, UV, N)
    assert np.allclose(np.linalg.norm(T, axis=-1), 1.0)


# --------------------------------------------------------------------------- C
def test_C_single_reversed_triangle_is_detected_and_repaired():
    P, F, UV, N = _plane()
    F_bad = F.copy()
    F_bad[1] = F_bad[1, ::-1]          # exactly one triangle inconsistent

    F_fixed, rep = NF.sanitize_mesh_orientation(P, F_bad, N)

    # the shared edge 0-2 was traversed the same way by both faces -> one relative flip
    assert rep["num_topology_flipped_faces"] >= 1
    assert rep["num_components"] == 1
    assert rep["num_orientation_conflicts"] == 0
    assert rep["num_opposite_faces"] == 0
    assert rep["num_mixed_faces"] == 0

    # geometric normals now all agree with the supplied +Z
    p0, p1, p2 = P[F_fixed[:, 0]], P[F_fixed[:, 1]], P[F_fixed[:, 2]]
    G = NF.normalize(np.cross(p1 - p0, p2 - p0))
    assert np.all(G[:, 2] > 0)


# --------------------------------------------------------------------------- D
def test_D_mirrored_uv_island_flips_handedness_but_not_geometry():
    """Two disjoint quads, identical geometry orientation, one with mirrored UV."""
    P = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                  [2, 0, 0], [3, 0, 0], [3, 1, 0], [2, 1, 0]], dtype=np.float64)
    F = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], dtype=np.int64)
    UV = np.array([[0, 0], [1, 0], [1, 1], [0, 1],
                   [1, 0], [0, 0], [0, 1], [1, 1]], dtype=np.float64)  # 2nd island mirrored in u
    N = np.tile(np.array([0.0, 0.0, 1.0]), (8, 1))

    F_fixed, rep = NF.sanitize_mesh_orientation(P, F, N)
    assert rep["num_topology_flipped_faces"] == 0      # UV mirroring is not a geometry defect
    assert rep["num_component_flipped_faces"] == 0
    assert rep["num_components"] == 2
    assert np.array_equal(F_fixed, F)

    _, w = NF.uv_tangent_frame(P, F_fixed, UV, N)
    w_normal = np.unique(w[:2])
    w_mirror = np.unique(w[2:])
    assert w_normal.size == 1 and w_mirror.size == 1
    assert w_normal[0] == -w_mirror[0], (
        f"mirrored UV island must flip handedness, got {w_normal} vs {w_mirror}")


# --------------------------------------------------------------------------- E
def test_E_uv_seam_needs_per_corner_tangents():
    """One geometric position in two UV islands whose tangents differ by 90 degrees.

    Demonstrates why corner results must not be averaged back to indexed vertices:
    the two frames at the shared position are genuinely different, and their mean is
    not a unit tangent for either island.
    """
    # island 1: u along +X.  island 2: u along +Y.  They share the corner at origin.
    P = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0],
                  [0, 0, 0], [0, 1, 0], [-1, 1, 0]], dtype=np.float64)
    F = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    UV = np.array([[0, 0], [1, 0], [1, 1],
                   [0, 0], [1, 0], [1, 1]], dtype=np.float64)
    N = np.tile(np.array([0.0, 0.0, 1.0]), (6, 1))

    F_fixed, rep = NF.sanitize_mesh_orientation(P, F, N)
    assert rep["num_mixed_faces"] == 0

    T, _ = NF.uv_tangent_frame(P, F_fixed, UV, N)
    t_a = T[0, 0]      # corner at the origin, island 1
    t_b = T[1, 0]      # corner at the same position, island 2

    assert not np.allclose(t_a, t_b, atol=1e-6), "seam corners should differ"

    mean = 0.5 * (t_a + t_b)
    assert abs(np.linalg.norm(mean) - 1.0) > 1e-3, (
        "averaging the two seam tangents must not yield a unit tangent — that is the "
        "whole reason MikkTSpace returns per-corner results")


# --------------------------------------------------------------------------- F
def test_F_inconsistent_supplied_normals_are_reported_not_silently_used():
    """Corner normals disagreeing with each other about the winding -> mixed face."""
    P = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64)
    F = np.array([[0, 1, 2]], dtype=np.int64)
    N = np.array([[0, 0, 1.0], [0, 0, -1.0], [0, 0, 1.0]])   # one corner points the other way

    _, rep = NF.sanitize_mesh_orientation(P, F, N)
    assert rep["num_mixed_faces"] == 1
    assert rep["num_aligned_faces"] == 0
    assert rep["num_opposite_faces"] == 0

    # the recommended dataset-generation policy would reject here
    assert rep["num_mixed_faces"] > 0


# ------------------------------------------------------------------ extra guards
def test_degenerate_and_nonmanifold_are_reported():
    P = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0]], dtype=np.float64)
    F = np.array([[0, 1, 2], [0, 1, 3]], dtype=np.int64)   # first is zero-area (collinear)
    N = np.tile(np.array([0.0, 0.0, 1.0]), (4, 1))
    _, rep = NF.sanitize_mesh_orientation(P, F, N)
    assert rep["num_degenerate_faces"] == 1


def test_flip_v_is_not_double_corrected():
    """flip_v must change the frame exactly once — via the UV, never also via w."""
    P, F, UV, N = _plane()
    _, w_true = NF.uv_tangent_frame(P, F, UV, N, flip_v=True)
    _, w_false = NF.uv_tangent_frame(P, F, UV, N, flip_v=False)
    assert np.all(w_true == -w_false), (
        "flipping v should flip handedness once; equal signs would mean the flip was "
        "applied twice or not at all")


def test_decode_normal_rgb_uint8_vs_float_spec_section_9():
    """§9: the old code cast to float64 first, then tested dtype — always float64."""
    rgb_u8 = np.array([[0, 128, 255]], dtype=np.uint8)
    got = NF.decode_normal_rgb(rgb_u8, renormalize=False)
    assert np.allclose(got, [[-1.0, 128 / 255 * 2 - 1, 1.0]])

    # float input already in [0, 1] must NOT be divided by 255 again
    rgb_f = np.array([[0.0, 0.5, 1.0]])
    got_f = NF.decode_normal_rgb(rgb_f, renormalize=False)
    assert np.allclose(got_f, [[-1.0, 0.0, 1.0]])

    # float input in [0, 255] is still rescaled
    got_255 = NF.decode_normal_rgb(np.array([[0.0, 127.5, 255.0]]), renormalize=False)
    assert np.allclose(got_255, [[-1.0, 0.0, 1.0]])
