"""Isolated RNG and projection math for the V2 off-axis camera intervention.

Image coordinates are top-first normalized OpenCV coordinates. Raster row
indices are bottom-first; convert them explicitly at the visibility boundary.
"""
import copy

import numpy as np


DEFAULT_CAMERA = dict(probability=0.5, window_size=0.5, candidates=8,
                      min_foreground=0.10, min_support=0.99, resolution=512,
                      seed=20261017, central_min=0.25, central_max=0.75)


def blender_shifts(intrinsics):
    """Match the existing renderer's stored image rows, including off-axis Y.

    intrinsics_to_projection uses -2*cy+1 in the Y row, and render_pair
    preserves raster row order. Consequently the saved image principal point
    is (cx, 1-cy), not (cx, cy). Centered V1 cameras hide this distinction.
    This adapter changes only the Blender verification camera.
    """
    return .5-float(intrinsics[0][2]), .5-float(intrinsics[1][2])


def validate_settings(settings):
    if set(settings) != set(DEFAULT_CAMERA) or settings != DEFAULT_CAMERA:
        raise ValueError('V2 camera configuration differs from the frozen initial protocol')


def window_intrinsics(intrinsics, origin, size=0.5):
    """Works with NumPy or Torch; never mutates the parent's intrinsics."""
    if not 0 < size <= 1 or len(origin) != 2:
        raise ValueError('invalid window')
    if any(not np.isfinite(v) or v < 0 or v > 1-size for v in origin):
        raise ValueError('window outside parent frustum')
    result = intrinsics.clone() if hasattr(intrinsics, 'clone') else intrinsics.copy()
    result[0, 0] = intrinsics[0, 0] / size
    result[1, 1] = intrinsics[1, 1] / size
    result[0, 2] = (intrinsics[0, 2] - origin[0]) / size
    result[1, 2] = (intrinsics[1, 2] - origin[1]) / size
    return result


class CameraStream:
    def __init__(self, rank, settings=None):
        self.settings = dict(DEFAULT_CAMERA if settings is None else settings)
        validate_settings(self.settings)
        self.rng = np.random.default_rng(np.random.SeedSequence([self.settings['seed'], rank, 2]))

    def state_dict(self):
        return copy.deepcopy(self.rng.bit_generator.state)

    def load_state_dict(self, state):
        self.rng.bit_generator.state = copy.deepcopy(state)

    def request_patch(self):
        return bool(self.rng.random() < self.settings['probability'])

    def sample_surface(self, face_ids, areas):
        areas = np.asarray(areas, dtype=np.float64)
        if len(face_ids) != len(areas) or not len(areas) or not np.isfinite(areas).all():
            raise ValueError('invalid visible triangle areas')
        if np.any(areas <= 0):
            raise ValueError('visible triangles must have positive area')
        face = int(self.rng.choice(face_ids, p=areas/areas.sum()))
        a, b = self.rng.random(2)
        a = np.sqrt(a)
        return face, np.array([1-a, a*(1-b), a*b])

    def window(self, point_uv):
        size = self.settings['window_size']
        origin = np.clip(np.asarray(point_uv)-size/2, 0, 1-size)
        local = (np.asarray(point_uv)-origin)/size
        if np.any(local < self.settings['central_min']) or np.any(local > self.settings['central_max']):
            return None
        return origin.tolist()
