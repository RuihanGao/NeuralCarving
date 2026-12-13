import random

import numpy as np
import pytest

from tools.train.normal_vae_v2_camera import CameraStream, window_intrinsics, blender_shifts


def test_blender_shift_matches_saved_raster_rows():
    k = np.array([[6., 0, .46], [0, 6., 1.], [0, 0, 1.]])
    sx, sy = blender_shifts(k)
    # Blender's top-first principal point is (.5-shift_x, .5+shift_y).
    np.testing.assert_allclose([.5-sx, .5+sy], [k[0, 2], 1-k[1, 2]])
    assert sy == -.5


def test_offaxis_projection_is_new_window_and_preserves_parent():
    k = np.array([[3., 0, .5], [0, 3., .5], [0, 0, 1.]])
    before = k.copy()
    origin = [.1, .3]
    patch = window_intrinsics(k, origin)
    # OpenCV point coordinate convention; verify off-axis point projection.
    points = np.array([[.03, -.02, 2], [-.02, .01, 3]])
    parent_uv = points[:, :2]/points[:, 2:] * [k[0, 0], k[1, 1]] + k[:2, 2]
    patch_uv = points[:, :2]/points[:, 2:] * [patch[0, 0], patch[1, 1]] + patch[:2, 2]
    np.testing.assert_allclose(patch_uv, (parent_uv-origin)/.5)
    np.testing.assert_array_equal(k, before)
    np.testing.assert_allclose(np.diff(patch_uv, axis=0), 2*np.diff(parent_uv, axis=0))


def test_rng_replay_does_not_change_posterior_or_asset_rng():
    np.random.seed(17)
    random.seed(17)
    expected = (np.random.random(3), random.random())
    np.random.seed(17)
    random.seed(17)
    stream = CameraStream(3)
    for _ in range(17):
        stream.request_patch()
        stream.sample_surface([3, 7], [1, 4])
    state = stream.state_dict()
    sequence = [stream.request_patch() for _ in range(100)]
    replay = CameraStream(3)
    replay.load_state_dict(state)
    assert sequence == [replay.request_patch() for _ in range(100)]
    np.testing.assert_array_equal(np.random.random(3), expected[0])
    assert random.random() == expected[1]


def test_branch_and_area_sampling_population():
    stream = CameraStream(0)
    assert .48 < np.mean([stream.request_patch() for _ in range(10000)]) < .52
    samples = [stream.sample_surface([1, 2], [1, 3]) for _ in range(10000)]
    assert .73 < np.mean([f == 2 for f, _ in samples]) < .77
    bary = np.stack([b for _, b in samples])
    np.testing.assert_allclose(bary.sum(axis=1), 1)
    np.testing.assert_allclose(bary.mean(axis=0), [1/3]*3, atol=.01)


def test_edges_reject_and_no_invalid_windows():
    stream = CameraStream(0)
    assert stream.window([.01, .5]) is None
    assert stream.window([.99, .5]) is None
    assert stream.window([.5, .5]) == [.25, .25]
    with pytest.raises(ValueError, match='outside'):
        window_intrinsics(np.eye(3), [-.1, .2])
    with pytest.raises(ValueError, match='configuration'):
        CameraStream(0, {'probability': .4})
