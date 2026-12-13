"""Deterministic translation-only shelf packing; repeating maps permit UV > 1."""

import numpy as np
from data_toolkit.synthetic.inherited_uv_contract import derivatives


def pack(mesh, charts, padding):
    if not np.isfinite(padding) or padding < 0:
        raise ValueError("invalid packing padding")
    uv = np.asarray(mesh.visual.uv)
    out = uv.copy()
    boxes = []
    for c in np.unique(charts):
        indices = np.unique(mesh.faces[charts == c])
        low = uv[indices].min(0)
        size = np.ptp(uv[indices], axis=0)
        boxes.append((int(c), indices, low, size))
    boxes.sort(key=lambda b: (-b[3][1], -b[3][0], b[0]))
    width = max(
        max(b[3][0] + padding for b in boxes),
        np.sqrt(sum(np.prod(b[3] + padding) for b in boxes)),
    )
    x = y = height = 0.0
    transforms = []
    for c, indices, low, size in boxes:
        if x and x + size[0] + padding > width:
            x = 0.0
            y += height + padding
            height = 0.0
        shift = np.array([x, y]) - low
        out[indices] += shift
        transforms.append(dict(chart=c, translation=shift.tolist()))
        x += size[0] + padding
        height = max(height, size[1])
    before = derivatives(mesh.vertices, mesh.faces, uv)
    after = derivatives(mesh.vertices, mesh.faces, out)
    for a, b in zip(before, after):
        if not np.allclose(a, b, rtol=1e-7, atol=1e-9):
            raise ValueError("PACK:derivatives_changed")
    return out, dict(
        version="translation-shelf-v1",
        padding=padding,
        transforms=transforms,
        uniform_scale=1.0,
    )
