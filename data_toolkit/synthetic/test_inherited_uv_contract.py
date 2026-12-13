import numpy as np
import pytest
import trimesh

from data_toolkit.synthetic.inherited_uv_contract import audit_mesh


def charts(angle=0, mirror=False, disconnected=False):
    p = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [1, 0, 0],
            [2, 0, 0],
            [2, 1, 0],
            [1, 1, 0],
        ],
        float,
    )
    if disconnected:
        p[4:, 0] += 2
    f = [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]]
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]] * 2, float)
    a = np.radians(angle)
    uv[4:] = uv[4:] @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    if mirror:
        uv[4:, 0] *= -1
    uv[4:] += [3, 4]
    m = trimesh.Trimesh(p, f, process=False)
    m.vertex_normals = np.tile([0.0, 0.0, 1.0], (8, 1))
    m.visual = trimesh.visual.TextureVisuals(uv=uv)
    return m


@pytest.mark.parametrize("angle", [0, 90, 180])
def test_seam_rotation(angle):
    r = audit_mesh(charts(angle))
    assert r["seam_rotation_p95_deg"] == pytest.approx(angle)
    assert (r["final_status"] == "pass") == (angle == 0)


def test_negative_allowed_mixed_rejected():
    m = charts()
    m.visual.uv[:, 0] *= -1
    assert audit_mesh(m)["final_status"] == "pass"
    assert "ORI-1:mixed_parity" in audit_mesh(charts(mirror=True))["failures"]


def test_disconnected_is_not_verified():
    r = audit_mesh(charts(disconnected=True))
    assert r["orientation_status"] == "unverified_disconnected_components"


def test_curved_seam_unfolding():
    m = charts()
    p = m.vertices.copy()
    p[4:, 2] = p[4:, 0] - 1
    p[4:, 0] = 1
    m.vertices = p
    m.vertex_normals = np.array([[0.0, 0.0, 1.0]] * 4 + [[-1.0, 0.0, 0.0]] * 4)
    assert audit_mesh(m)["seam_rotation_p95_deg"] == pytest.approx(0, abs=1e-10)


def test_small_fold_rejected():
    m = trimesh.Trimesh(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [-0.03, 0, 0]],
        [[0, 1, 2], [0, 2, 3]],
        process=False,
    )
    m.vertex_normals = np.tile([0.0, 0.0, 1.0], (4, 1))
    m.visual = trimesh.visual.TextureVisuals(uv=[[0, 0], [1, 0], [0, 1], [0.03, 0]])
    assert "UV-2:foldover" in audit_mesh(m)["failures"]


def test_tiled_and_overlapping_uv_allowed():
    m = charts()
    m.visual.uv[4:] = m.visual.uv[:4] + [100, 100]
    assert audit_mesh(m)["final_status"] == "pass"
    m.visual.uv[4:] = m.visual.uv[:4]
    assert audit_mesh(m)["final_status"] == "pass"
