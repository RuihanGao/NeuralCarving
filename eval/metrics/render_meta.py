"""
render_meta.py — which colour space a render on disk is actually in.

A PNG does not record its own transfer function, and this tree now holds two
conventions:

* renders made **before** 2026-08-06 went out through ``view_transform =
  'Standard'`` for every modality, i.e. ``sRGB(value)``;
* renders made **after** send data passes (normals, roughness, metallic, alpha,
  AO) through ``'Raw'`` — the identity — so ``byte/255`` *is* the value.

F19 was the one-convention version of this mistake: the decode was ~34° wrong,
GT-vs-GT read 0.000° regardless, and nothing on disk contradicted it. Assuming
a convention here would reproduce it on the other side of the fix. So:

1. **``render_meta.json``** next to the pixels, written by the renderer. The
   only tier that is a statement rather than an inference.
2. **A unit-norm probe.** ``n = 2·decode(p) − 1`` has ``‖n‖ ≈ 1`` only in the
   right colour space — 0.015 vs 0.19 median on the campaign's own GT renders,
   a 13× separation. Needs no reference image, so it works on production output.
   Declines (returns ``None``) when both readings are high, which is what a
   near-flat or degenerate normal atlas looks like.
3. **The legacy default**, sRGB, for trees that predate the sidecar.

:func:`resolve` runs 1 then 2 then 3 and *reports* when 1 and 2 disagree rather
than silently preferring one. A sidecar contradicted by its own pixels means the
files were rewritten by something that did not update the declaration, and the
number computed from them is not trustworthy either way.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np

from . import fg_mask, srgb_to_linear

#: Blender's ``scene.view_settings.view_transform`` → our decode keyword.
#: ``'Standard'`` is the plain sRGB display transform (the OETF, no film curve);
#: ``'Raw'`` is pass-through. Both spellings come from
#: ``eval/blender/modalities.view_transform_for()``.
TRANSFORM_TO_COLORSPACE: dict[str, str] = {"Standard": "srgb", "Raw": "linear"}

#: What a render with no ``render_meta.json`` is assumed to be. Every render in
#: the tree before 2026-08-06 was written under ``'Standard'``, including the
#: 176-asset campaign tree at ``logs/eval_campaign/renders/``.
LEGACY_COLORSPACE = "srgb"

#: Sidecar filename, written by ``eval/blender/render_compare.py``.
META_FILENAME = "render_meta.json"

#: A decode is only *accepted* by the probe if its residual is under this.
#: **Measured, not chosen.** Over all 514 ``tex_normal_world`` renders in the
#: campaign tree (gt/D/TS, view0), the true space reads median 0.0073 / p90
#: 0.0309 and the wrong space median 0.1984 / min 0.0582. This guard alone gives
#: **zero misreads** at every setting swept; it is what stops a degenerate atlas
#: (both residuals 0.10–0.23, content not transfer function) from being called.
PROBE_ACCEPT = 0.10

#: …and the alternative must be at least this many times worse. Measured ratio
#: linear/srgb over the same 514: median 26.5, p5 2.62. At 2.0 the probe answers
#: 497/514 correctly and abstains on 17; at 3.0 it abstains on 29 for no gain in
#: safety. Abstention falls through to the legacy default, so the cost of being
#: strict is only paid in a tree where that default is wrong.
PROBE_RATIO = 2.0


def _median_residual(rgba: np.ndarray, colorspace: str,
                     alpha_thresh: float = 0.05) -> float:
    """Median ``|‖2·decode(p)−1‖ − 1|`` over the foreground, pre-renormalise."""
    rgba = np.asarray(rgba, dtype=np.float64)
    m = fg_mask(rgba, alpha_thresh)
    if not m.any():
        return float("nan")
    c = rgba[..., :3][m]
    if colorspace == "srgb":
        c = srgb_to_linear(c)
    n = 2.0 * c - 1.0
    return float(np.median(np.abs(np.linalg.norm(n, axis=-1) - 1.0)))


def residuals(rgba: np.ndarray, alpha_thresh: float = 0.05) -> dict[str, float]:
    """``{'srgb': …, 'linear': …}`` — the probe's raw evidence, for logging."""
    return {cs: _median_residual(rgba, cs, alpha_thresh)
            for cs in ("srgb", "linear")}


def probe_colorspace(rgba: np.ndarray,
                     alpha_thresh: float = 0.05) -> Optional[str]:
    """Infer the colour space from unit length alone, or ``None`` if unclear.

    Only meaningful for modalities whose pixels encode a **unit vector** — the
    normal passes. A roughness map has no such invariant and must be resolved
    from the sidecar.
    """
    r = residuals(rgba, alpha_thresh)
    if any(not np.isfinite(v) for v in r.values()):
        return None
    best = min(r, key=r.get)
    other = "linear" if best == "srgb" else "srgb"
    if r[best] > PROBE_ACCEPT:
        return None                      # both bad: degenerate atlas, not a space
    if r[other] < PROBE_RATIO * max(r[best], 1e-9):
        return None                      # too close to call
    return best


def read_sidecar(render_dir) -> dict[str, str]:
    """``{modality: view_transform}`` from ``render_meta.json``, or ``{}``.

    A corrupt or unreadable sidecar returns ``{}`` — the caller then falls
    through to the probe and the legacy default, which is strictly better than
    aborting a rescore over a truncated JSON file.
    """
    p = Path(render_dir) / META_FILENAME
    try:
        with open(p) as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    vt = data.get("view_transform")
    return dict(vt) if isinstance(vt, dict) else {}


def colorspace_for(render_dir, modality: str) -> str:
    """Sidecar-or-legacy colour space for one (render dir, modality).

    The cheap path — no pixels needed. Use :func:`resolve` when an image is at
    hand and you want the probe as a cross-check.
    """
    vt = read_sidecar(render_dir).get(modality)
    if vt is None:
        return LEGACY_COLORSPACE
    if vt not in TRANSFORM_TO_COLORSPACE:
        raise ValueError(
            f"{Path(render_dir) / META_FILENAME} declares view_transform "
            f"{vt!r} for {modality!r}, which this reader has no decode for. "
            f"Known: {sorted(TRANSFORM_TO_COLORSPACE)}. AgX and Filmic are film "
            f"tone curves and are not invertible here — those renders must be "
            f"redone, not decoded.")
    return TRANSFORM_TO_COLORSPACE[vt]


def resolve(render_dir, modality: str, rgba: Optional[np.ndarray] = None,
            alpha_thresh: float = 0.05) -> tuple[str, str, bool]:
    """``(colorspace, source, disagreed)`` for one render.

    ``source`` is ``'sidecar'`` | ``'probe'`` | ``'legacy-default'`` — carry it
    into the log line so a number can be traced back to how its decode was
    chosen. ``disagreed`` is True only when a sidecar exists AND the probe
    reached a confident, opposite conclusion; that is a real inconsistency on
    disk and the caller should say so loudly.
    """
    declared = read_sidecar(render_dir).get(modality)
    probed = probe_colorspace(rgba, alpha_thresh) if rgba is not None else None

    if declared is not None:
        cs = colorspace_for(render_dir, modality)
        return cs, "sidecar", bool(probed is not None and probed != cs)
    if probed is not None:
        return probed, "probe", False
    return LEGACY_COLORSPACE, "legacy-default", False
