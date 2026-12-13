"""Condition charting units without changing source geometry or packed UVs."""
from __future__ import annotations

import math
import numpy as np


def chart_scale(triangles):
    """A common power-of-two scale keeps all positive float32 areas above cutoff.

    xatlas ignores areas <= FLT_EPSILON. Four times that cutoff gives margin for
    native float arithmetic. Power-of-two scaling preserves float32 significands;
    callers must recover output positions from the unscaled source vertex map.
    """
    minimum = math.inf
    for tri in triangles:
        tri = np.asarray(tri, dtype=np.float32)
        area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) * .5
        if not len(area) or not np.isfinite(area).all() or np.any(area <= 0):
            raise ValueError("chart conditioning requires finite positive-area faces")
        minimum = min(minimum, float(area.min()))
    if not math.isfinite(minimum):
        raise ValueError("empty chart conditioning input")
    target = 4 * np.finfo(np.float32).eps
    exponent = max(0, math.ceil(math.log2(target / minimum) / 2))
    if exponent > 30:
        raise ValueError("unrepresentable chart conditioning range")
    scale = float(2 ** exponent)
    return dict(scale=scale, minimum_input_area=minimum,
                minimum_chart_area=minimum * scale ** 2, target_area=float(target),
                rule="power-of-two units; minimum area >= 4*FLT_EPSILON; original-position xref")
