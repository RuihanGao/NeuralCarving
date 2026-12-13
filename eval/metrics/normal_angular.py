"""
normal_angular.py — world-space angular error between a predicted normal map
render and the GT normal map render, at the same view.

Reported statistics follow StableNormal (Ye et al., arXiv:2406.16864 §5) and the
surface-normal-estimation convention it inherits: **mean** and **median** angular
error in degrees, plus the **fraction of pixels below 11.25° / 22.5° / 30.0°**.
Five names, one computation — see :data:`NORMAL_ANGULAR_METRICS`.

Why world space
---------------
`render_compare` writes `view{i}_tex_normal_world.png`: the surface normal in
*world* coordinates, which is camera-independent. GT and prediction are rendered
from identical cameras, so the two maps are directly comparable pixel-for-pixel
with no frame conversion — a view- or tangent-space comparison would need the
per-pixel TBN and would fold the bake's own convention into the metric.

The decode, which is the part that is easy to get wrong
-------------------------------------------------------
**Two colour spaces are in the tree, and a PNG does not record which one it
was written in.** The *input* socket has always been ``Non-Color`` — that is a
different knob from the scene's ``view_settings.view_transform``, which decides
the transfer function applied on write:

* ``'Raw'`` — identity. The PNG holds ``0.5·n + 0.5`` and decodes as
  ``n = 2·png − 1``. This is what every normal pass writes **since F24
  (2026-08-06)**, and what `data_toolkit`'s `render_cond.py` always wrote.
* ``'Standard'`` — the **sRGB OETF**. The PNG holds ``sRGB(0.5·n + 0.5)`` and
  decodes as ``n = 2·srgb_to_linear(png) − 1``. This is what
  `eval/blender/render_compare.py` wrote **before F24**, so the 2026-08 campaign
  render tree is in this space. It is invertible, so those renders stay usable.

Do not pick by hand. :mod:`eval.metrics.render_meta` resolves the space per
render directory — ``render_meta.json`` sidecar first, then a pixel probe, then
the pre-F24 legacy default — and `tools/eval/stage_score.py` passes the answer
in as ``colorspace=`` / ``gt_colorspace=``, per side, so a mixed tree scores
correctly.

Skipping the transfer function is not a rounding error. Measured on the
campaign's own GT renders (5 assets, 2026-08-06) the naive ``n = 2·png − 1``
decode sits **~34° mean** from the correct one on ``'Standard'`` renders — wider
than the widest threshold this metric reports. And it is **invisible to
GT-vs-GT**, because comparing a file with itself gives 0.000° under any decode.
Two things catch it instead:

* the analytic fixture in ``test_normal_angular.py`` (a known 20° rotation must
  read 20.0°);
* :func:`unit_norm_residual` — a correct decode leaves ``‖n‖ ≈ 1`` *before*
  renormalisation and a wrong colour space does not. It needs no reference at
  all, so the driver logs it on real renders as a standing check. It is also
  what flags a render written under a **film tone curve** (AgX / Filmic): both
  candidate decodes read high, because no invertible space explains the pixels.
  Those renders cannot be decoded at all and must be re-rendered.

Renormalisation, masking, and the 8-bit floor
---------------------------------------------
* **Renormalise after decoding.** 8-bit quantisation and texel interpolation both
  leave ``‖n‖ ≠ 1``. Length is not a direction error and must not be scored as one.
* **In-mask only, intersected pred ∧ gt.** The background decodes to a garbage
  direction (it is (0,0,0) → (−1,−1,−1)), so a metric that leaks background
  measures empty space. An empty intersection yields **nan**, never 0.0 — "no
  overlap" and "perfect agreement" must not share a cell.
* **1/255 per channel ≈ 0.6–1.1° quantisation floor** at 8 bits. Measured on the
  F24 A/B renders, a 1-LSB step moves the decoded direction by 0.64° median /
  0.78° max under ``'Raw'`` and 0.98° / 1.13° under ``'Standard'`` (sRGB's
  encoding slope stretches the step near mid-grey). The often-quoted 0.45° is
  the best case — an axis-aligned normal — and is ~2× optimistic. Tolerable
  against an 11.25° threshold, but a sub-degree gap between two methods is not
  real. Say so in the caption; do not re-render at 16 bits for it.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np

from . import fg_mask, srgb_to_linear

# The tree already had two copies of this arithmetic (roundtrip_lib and its
# callers). Import the existing one rather than adding a third: it is pure numpy
# with no torch/Blender/EXR import at module scope, so it costs nothing here.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:                              # pragma: no cover
    sys.path.insert(0, str(_REPO_ROOT))
from eval.baselines.normal_estimation.roundtrip_lib import (      # noqa: E402
    angular_error_deg)

#: The five registered names, in table order. All five come out of ONE call to
#: :func:`normal_angular_stats` so they cannot disagree about the pixel set.
NORMAL_ANGULAR_METRICS = ("nang_mean", "nang_median",
                          "nang_pct_11_25", "nang_pct_22_5", "nang_pct_30")

#: name -> threshold in degrees (StableNormal §5).
THRESHOLDS_DEG = {"nang_pct_11_25": 11.25,
                  "nang_pct_22_5": 22.5,
                  "nang_pct_30": 30.0}

#: The alpha level a pixel must clear to count as foreground, on BOTH sides.
DEFAULT_ALPHA_THRESH = 0.05

#: Pre-F24 `render_compare` output (view_transform='Standard'). Kept as the
#: default so old call sites and the 2026-08 campaign tree keep decoding
#: correctly; new renders are 'linear' and callers should pass the space that
#: `eval.metrics.render_meta.resolve` returns. See the module docstring.
DEFAULT_COLORSPACE = "srgb"

#: 8-bit quantisation floor, degrees — 1/255 per channel on a unit vector. Not
#: used in the arithmetic; carried here so the caption and the tests quote one
#: number rather than two. Measured median 1-LSB step: 0.64° under 'Raw',
#: 0.98° under 'Standard'; this is the conservative ('Standard') figure.
QUANTIZATION_FLOOR_DEG = 1.0


def decode_normals(rgb: np.ndarray, colorspace: str = DEFAULT_COLORSPACE,
                   normalize: bool = True) -> np.ndarray:
    """``(…, 3)`` RGB in [0,1] → unit world-space normals.

    ``colorspace='srgb'`` undoes the renderer's OETF first; ``'linear'`` assumes
    the PNG already holds ``0.5·n + 0.5``.
    """
    if colorspace not in ("srgb", "linear"):
        raise ValueError(f"colorspace must be 'srgb' or 'linear', got {colorspace!r}")
    c = np.asarray(rgb, dtype=np.float64)
    if colorspace == "srgb":
        c = srgb_to_linear(c)
    n = 2.0 * c - 1.0
    if not normalize:
        return n
    return n / np.clip(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12, None)


def unit_norm_residual(rgba: np.ndarray, colorspace: str = DEFAULT_COLORSPACE,
                       alpha_thresh: float = DEFAULT_ALPHA_THRESH,
                       robust: bool = True) -> float:
    """Median ``|‖n‖ − 1|`` over the foreground, *before* renormalisation.

    The one check on the decode that needs no reference image. A correct decode
    reads ~0.02 on the campaign's renders (seams and interpolated texels account
    for that); decoding the same PNG in the wrong colour space reads ~0.18.

    ``robust=True`` uses the median because a normal atlas legitimately contains
    a few percent of short vectors at UV seams, and a mean would be led by them.
    """
    rgba = np.asarray(rgba)
    m = fg_mask(rgba, alpha_thresh)
    if not m.any():
        return float("nan")
    n = decode_normals(rgba[..., :3][m], colorspace=colorspace, normalize=False)
    d = np.abs(np.linalg.norm(n, axis=-1) - 1.0)
    return float(np.median(d) if robust else np.mean(d))


def normal_angular_stats(pred_rgba: np.ndarray, gt_rgba: np.ndarray, *,
                         alpha_thresh: float = DEFAULT_ALPHA_THRESH,
                         colorspace: str = DEFAULT_COLORSPACE,
                         gt_colorspace: Optional[str] = None,
                         quantized: bool = True) -> dict[str, float]:
    """The five statistics plus the pixel count they were measured over.

    ``pred_rgba`` / ``gt_rgba`` are ``(H, W, 4)`` float arrays in [0, 1] — exactly
    what :func:`eval.metrics.load_rgba` returns. **RGBA, not composited RGB**: the
    alpha channel is the foreground mask, and compositing destroys it.

    ``gt_colorspace`` defaults to ``colorspace``. Give it explicitly when the
    two sides were rendered under **different** view transforms — a re-rendered
    prediction (``'Raw'`` ⇒ ``linear``) against a legacy GT (``'Standard'`` ⇒
    ``srgb``). Decoding such a pair with one keyword is wrong by ~34° on the side
    that does not match, which is F19 arriving through the fix instead of
    through the bug. ``eval.metrics.render_meta.resolve`` answers per render dir.

    ``quantized`` is informational only (it does not change the arithmetic); it
    records whether the 8-bit floor applies to these numbers.

    Returns ``nan`` for every statistic when the pred∧gt foreground intersection
    is empty, and ``nang_n_px = 0`` alongside so a reader can tell "undefined"
    from "zero error".
    """
    pred_rgba = np.asarray(pred_rgba)
    gt_rgba = np.asarray(gt_rgba)
    if pred_rgba.shape != gt_rgba.shape:
        raise ValueError(
            f"pred and gt renders must have the same shape; got "
            f"{pred_rgba.shape} and {gt_rgba.shape} — these are two different "
            f"cameras or two different resolutions, not two views of one thing")
    if pred_rgba.ndim != 3 or pred_rgba.shape[-1] != 4:
        raise ValueError(
            f"expected (H, W, 4) RGBA; got shape {pred_rgba.shape}. The alpha "
            f"channel IS the mask — pass load_rgba() output, not composite_over().")

    mask = fg_mask(pred_rgba, alpha_thresh) & fg_mask(gt_rgba, alpha_thresh)
    out: dict[str, float] = {"nang_n_px": int(mask.sum()),
                             "nang_quantized": bool(quantized)}
    if not mask.any():
        out.update({k: float("nan") for k in NORMAL_ANGULAR_METRICS})
        return out

    p = decode_normals(pred_rgba[..., :3][mask], colorspace=colorspace)
    g = decode_normals(gt_rgba[..., :3][mask],
                       colorspace=colorspace if gt_colorspace is None
                       else gt_colorspace)
    err = angular_error_deg(p, g)

    out["nang_mean"] = float(np.mean(err))
    out["nang_median"] = float(np.median(err))
    for name, thr in THRESHOLDS_DEG.items():
        out[name] = float(100.0 * np.mean(err < thr))
    return out


class NormalAngular:
    """Per-image scorer wrapper, for the ``eval.metrics`` registry interface."""

    def __init__(self, alpha_thresh: float = DEFAULT_ALPHA_THRESH,
                 colorspace: str = DEFAULT_COLORSPACE,
                 gt_colorspace: Optional[str] = None,
                 device: Optional[str] = None, **_ignored):
        # `device` is accepted and ignored: build_metric passes it uniformly and
        # this metric is numpy. Refusing it would make the driver special-case one
        # metric, which is how a driver grows a second registry.
        self.alpha_thresh = alpha_thresh
        self.colorspace = colorspace
        # None ⇒ same as the prediction side. Set both when scoring a mixed tree.
        self.gt_colorspace = gt_colorspace

    def score_pair(self, pred_rgba: np.ndarray, gt_rgba: np.ndarray, *,
                   colorspace: Optional[str] = None,
                   gt_colorspace: Optional[str] = None) -> dict[str, float]:
        """All five statistics for one (asset, method, view). One kernel call.

        The two keywords override this instance's, so a driver that resolves the
        colour space per (target, modality) — as ``stage_score`` does — can reuse
        one scorer across a mixed render tree.
        """
        return normal_angular_stats(
            pred_rgba, gt_rgba, alpha_thresh=self.alpha_thresh,
            colorspace=self.colorspace if colorspace is None else colorspace,
            gt_colorspace=(self.gt_colorspace if gt_colorspace is None
                           else gt_colorspace))

    def residual(self, rgba: np.ndarray) -> float:
        """:func:`unit_norm_residual` under this scorer's colour space."""
        return unit_norm_residual(rgba, colorspace=self.colorspace,
                                  alpha_thresh=self.alpha_thresh)


def build(**kwargs) -> NormalAngular:
    return NormalAngular(**kwargs)
