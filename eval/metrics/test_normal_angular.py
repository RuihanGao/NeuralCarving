"""Tier-1 tests for the world-space normal angular-error metric.

    .venv/bin/python -m pytest eval/metrics/test_normal_angular.py -q

No torch, no CLIP weights, no GPU — this metric is numpy over two RGBA arrays.

Why an analytic fixture is not optional here
--------------------------------------------
The campaign's standing self-consistency referent is GT-vs-GT, and for an angular
error that check is **vacuous**: GT against GT is the same bytes, so *any* decode
— even a badly wrong one — reads exactly 0.000°. A metric can therefore pass the
campaign gate while measuring an angle in the wrong space on every other row.

So the referent that actually constrains the decode is a normal field rotated by
a **known** angle: rotate by 20° and the metric must read 20.0°, mean and median,
with 0 / 100 / 100 % under the 11.25 / 22.5 / 30° thresholds. That is the one
check in this file that is not self-referential, and it is what pinned the sRGB
finding below.

The encoding these PNGs actually use
------------------------------------
`eval/blender/render_compare.py:195` sets ``view_transform = 'Standard'``, so the
linear emission value ``0.5·n + 0.5`` is written to PNG through the **sRGB OETF**.
Decoding must therefore undo it: ``n = 2·srgb_to_linear(png) − 1``. Skipping that
step is not a small error — measured on the campaign's own GT renders it rotates
every normal by **~34° on average**, which is larger than the widest threshold
this metric reports, and it is invisible to GT-vs-GT.

Two independent ways to catch it, both asserted here:
  * the analytic fixture (round-trips through the same sRGB encode the renderer
    applies, and reads back the angle it was built with);
  * **unit length** — a correctly decoded normal map has ‖n‖ ≈ 1 *before*
    renormalisation, and the wrong colour space does not. That is a property of
    the real renders, needs no reference, and is exposed as
    :func:`unit_norm_residual` so the driver can log it.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.metrics import normal_angular as na                     # noqa: E402
from eval.metrics import REGISTRY, srgb_to_linear, linear_to_srgb  # noqa: E402


# ─── fixtures: a normal field, encoded the way render_compare writes one ─────
def hemisphere_normals(n: int = 64) -> np.ndarray:
    """(n, n, 3) unit normals over a hemisphere — a curved surface, not a plane.

    A plane would make every rotation about its own axis a no-op, which is
    exactly the degenerate case a rotation test must avoid.
    """
    ys, xs = np.mgrid[0:n, 0:n]
    u = (xs + 0.5) / n * 2 - 1
    v = (ys + 0.5) / n * 2 - 1
    r2 = np.clip(u * u + v * v, 0.0, 1.0)
    z = np.sqrt(1.0 - r2 * 0.81)          # never fully grazing, so ‖n‖ stays stable
    nrm = np.stack([u * 0.9, v * 0.9, z], axis=-1)
    return nrm / np.linalg.norm(nrm, axis=-1, keepdims=True)


def tilt_by(nrm: np.ndarray, deg: float, seed: int = 0) -> np.ndarray:
    """Rotate every normal by **exactly** ``deg``, each about its own tangent.

    A single global rotation matrix is the obvious fixture and the wrong one: a
    vector at angle φ from the rotation axis moves by ``2·asin(sin(θ/2)·sin φ)``,
    which is *less* than θ everywhere except the equator. Feeding that to a test
    that expects θ makes the metric look biased low when it is exact.

    Rotating each normal about an axis perpendicular to itself moves it by θ for
    every pixel, so mean and median are both θ by construction.
    """
    n = np.asarray(nrm, dtype=np.float64)
    # A stable perpendicular: cross with whichever basis vector n is least
    # aligned to, so the cross product is never degenerate.
    e = np.where(np.abs(n[..., 2:3]) < 0.9,
                 np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]))
    axis = np.cross(n, e)
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
    # Vary the tangent direction per pixel so the fixture is not a single
    # coherent shear that a direction-blind bug could still fit.
    rng = np.random.default_rng(seed)
    phi = rng.uniform(0, 2 * np.pi, size=n.shape[:-1])[..., None]
    perp = np.cross(n, axis)
    axis = np.cos(phi) * axis + np.sin(phi) * perp        # still ⟂ n, still unit
    t = np.radians(deg)
    out = n * np.cos(t) + np.cross(axis, n) * np.sin(t)   # Rodrigues, axis ⟂ n
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


def encode_rgba(nrm: np.ndarray, alpha: np.ndarray | None = None,
                colorspace: str = "srgb", quantize: bool = True) -> np.ndarray:
    """Unit normals → the RGBA float array ``load_rgba`` would return for a render.

    Mirrors the renderer: pack to ``0.5·n + 0.5`` (linear), apply the sRGB OETF
    (``view_transform='Standard'``), then quantise to 8 bits.
    """
    lin = 0.5 * nrm + 0.5
    rgb = linear_to_srgb(lin) if colorspace == "srgb" else lin
    if quantize:
        rgb = np.round(np.clip(rgb, 0, 1) * 255.0) / 255.0
    a = np.ones(nrm.shape[:2], dtype=np.float64) if alpha is None else alpha
    return np.concatenate([rgb, a[..., None]], axis=-1).astype(np.float32)


# ─── 1. the analytic fixture — the one non-self-referential check ────────────
@pytest.mark.parametrize("deg", [20.0, 5.0, 45.0])
def test_a_known_rotation_reads_back_as_that_angle(deg):
    gt = hemisphere_normals()
    pred = tilt_by(gt, deg)
    stats = na.normal_angular_stats(encode_rgba(pred), encode_rgba(gt))
    # 8-bit quantisation is a ~1° per-pixel floor (F4, remeasured in F24), but it is
    # zero-mean, so averaging over 4096 pixels leaves far less: 0.2° of slack covers
    # it while still failing hard on systematic bias.
    assert stats["nang_mean"] == pytest.approx(deg, abs=0.2)
    assert stats["nang_median"] == pytest.approx(deg, abs=0.2)


def test_the_20_degree_fixture_lands_on_the_right_side_of_every_threshold():
    """The plan's stated referent: 20° → 0 / 100 / 100 % under 11.25 / 22.5 / 30."""
    gt = hemisphere_normals()
    pred = tilt_by(gt, 20.0)
    stats = na.normal_angular_stats(encode_rgba(pred), encode_rgba(gt))
    assert stats["nang_pct_11_25"] == pytest.approx(0.0, abs=1e-9)
    assert stats["nang_pct_22_5"] == pytest.approx(100.0, abs=1e-9)
    assert stats["nang_pct_30"] == pytest.approx(100.0, abs=1e-9)


def test_the_thresholds_are_a_monotone_cdf():
    gt = hemisphere_normals()
    rng = np.random.default_rng(0)
    pred = gt + rng.normal(scale=0.35, size=gt.shape)
    pred /= np.linalg.norm(pred, axis=-1, keepdims=True)
    s = na.normal_angular_stats(encode_rgba(pred), encode_rgba(gt))
    assert 0.0 <= s["nang_pct_11_25"] <= s["nang_pct_22_5"] <= s["nang_pct_30"] <= 100.0
    assert 0.0 < s["nang_median"] < 3 * s["nang_mean"]


# ─── 2. the colour space — invisible to GT-vs-GT, ~34° wrong on everything else ──
def test_decoding_in_the_wrong_colour_space_is_caught_by_unit_length():
    """The residual is the referent a self-comparison cannot provide.

    A correct decode leaves ‖n‖ ≈ 1 before renormalisation. Decoding an
    sRGB-encoded map as if it were linear does not — and that is measurable on a
    single image, with no ground truth at all.
    """
    gt = hemisphere_normals()
    rgba = encode_rgba(gt, colorspace="srgb")
    good = na.unit_norm_residual(rgba, colorspace="srgb")
    bad = na.unit_norm_residual(rgba, colorspace="linear")
    assert good < 0.01, f"the correct decode should be unit-length; got {good}"
    assert bad > 0.05, f"the wrong decode must not look unit-length; got {bad}"
    assert bad > 10 * good


def test_the_wrong_colour_space_moves_the_angle_by_tens_of_degrees():
    """Quantified so the number in the write-up has a test behind it."""
    gt = hemisphere_normals()
    pred = tilt_by(gt, 20.0)
    p_rgba, g_rgba = encode_rgba(pred), encode_rgba(gt)
    right = na.normal_angular_stats(p_rgba, g_rgba)["nang_mean"]
    wrong = na.normal_angular_stats(p_rgba, g_rgba, colorspace="linear")["nang_mean"]
    assert right == pytest.approx(20.0, abs=0.2)
    assert abs(wrong - 20.0) > 3.0, (
        "if the linear decode were harmless there would be nothing to guard")


def test_gt_against_gt_is_exactly_zero_and_100_percent():
    """The campaign gate. It passes under *any* decode — which is why the fixture
    above exists — but it must still be exact, because a non-zero here is a bug in
    the mask or the renormalisation rather than in a method."""
    rgba = encode_rgba(hemisphere_normals())
    s = na.normal_angular_stats(rgba, rgba)
    # Not literally 0.0: arccos of a float64 self-dot lands ~1e-8 deg off unity.
    # Eight orders of magnitude under the 8-bit ~1 deg floor, and it formats as
    # "0.0000" in every table — but asserting == 0.0 would assert a property of
    # the FPU rather than of the metric.
    assert s["nang_mean"] < 1e-6 and s["nang_median"] < 1e-6
    assert f"{s['nang_mean']:.4f}" == "0.0000"
    for k in ("nang_pct_11_25", "nang_pct_22_5", "nang_pct_30"):
        assert s[k] == 100.0


# ─── 3. the mask ─────────────────────────────────────────────────────────────
def test_only_the_intersection_of_the_two_foregrounds_is_measured():
    """Background is (0,0,0) — decoding it gives a garbage direction, so a metric
    that leaks background pixels reports a number dominated by empty space."""
    n = 64
    gt = hemisphere_normals(n)
    pred = tilt_by(gt, 20.0)
    a_gt = np.zeros((n, n)); a_gt[:, : n // 2] = 1.0        # left half
    a_pr = np.zeros((n, n)); a_pr[: n // 2, :] = 1.0        # top half
    s = na.normal_angular_stats(encode_rgba(pred, a_pr), encode_rgba(gt, a_gt))
    assert s["nang_n_px"] == (n // 2) * (n // 2)
    assert s["nang_mean"] == pytest.approx(20.0, abs=0.2)


def test_a_transparent_background_never_enters_the_number():
    n = 64
    gt = hemisphere_normals(n)
    alpha = np.zeros((n, n)); alpha[16:48, 16:48] = 1.0
    junk = np.zeros_like(gt)                                # decodes to (-1,-1,-1)
    pred = np.where(alpha[..., None] > 0, tilt_by(gt, 20.0), junk)
    s = na.normal_angular_stats(encode_rgba(pred, alpha), encode_rgba(gt, alpha))
    assert s["nang_n_px"] == 32 * 32
    assert s["nang_mean"] == pytest.approx(20.0, abs=0.2)


def test_an_empty_mask_is_nan_not_zero():
    """No overlap is 'undefined', not 'perfect'. A 0.0 here would read as the best
    possible score for a method that rendered nothing."""
    n = 32
    gt = hemisphere_normals(n)
    zero = np.zeros((n, n))
    s = na.normal_angular_stats(encode_rgba(gt, zero), encode_rgba(gt, zero))
    assert s["nang_n_px"] == 0
    for k in na.NORMAL_ANGULAR_METRICS:
        assert np.isnan(s[k]), f"{k} should be nan on an empty mask, got {s[k]}"


def test_shape_mismatch_is_an_error_not_a_broadcast():
    a = encode_rgba(hemisphere_normals(32))
    b = encode_rgba(hemisphere_normals(64))
    with pytest.raises(ValueError, match="shape"):
        na.normal_angular_stats(a, b)


# ─── 4. renormalisation ──────────────────────────────────────────────────────
def test_non_unit_input_is_renormalised_rather_than_penalised():
    """8-bit quantisation and texel interpolation both leave ‖n‖ ≠ 1. Length is
    not an error in direction, so it must not be scored as one."""
    gt = hemisphere_normals()
    lin = 0.5 * gt + 0.5
    shrunk = 0.5 * (gt * 0.6) + 0.5                        # same direction, ‖n‖=0.6
    a = np.ones(gt.shape[:2])
    pred = np.concatenate([linear_to_srgb(shrunk), a[..., None]], -1).astype(np.float32)
    gtr = np.concatenate([linear_to_srgb(lin), a[..., None]], -1).astype(np.float32)
    s = na.normal_angular_stats(pred, gtr, quantized=False)
    assert s["nang_mean"] < 0.05


# ─── 5. the shared implementation, and the registry ──────────────────────────
def test_it_uses_the_existing_angular_error_helper_not_a_third_copy():
    """There were already two copies in the tree; this must not be a third."""
    from eval.baselines.normal_estimation.roundtrip_lib import angular_error_deg
    assert na.angular_error_deg is angular_error_deg


def test_srgb_transfer_round_trips():
    x = np.linspace(0, 1, 257)
    assert np.allclose(srgb_to_linear(linear_to_srgb(x)), x, atol=1e-12)


def test_the_five_names_are_registered_on_the_normal_modality_only():
    for name in na.NORMAL_ANGULAR_METRICS:
        info = REGISTRY[name]
        assert info.kind == "per_image"
        assert info.needs_gt is True
        assert info.modalities == ("tex_normal_world",), (
            f"{name} on {info.modalities}: a normal metric offered on `shaded` "
            f"makes every shaded pair permanently unsatisfied (F4)")
    assert REGISTRY["nang_mean"].higher_is_better is False
    assert REGISTRY["nang_pct_30"].higher_is_better is True


def test_registry_modalities_match_the_campaign_registry_spelling():
    """`eval.metrics` cannot import `campaign_methods` (it execs render_views at
    import), so the modality name is a literal here. Pin the two together."""
    from eval import campaign_methods as cm
    assert REGISTRY["nang_mean"].modalities == (cm.TEX_NORMAL_WORLD,)
    assert REGISTRY["clip_i"].modalities is None, "None = applies to every modality"


def test_one_kernel_call_serves_all_five_names():
    """Five registry entries, one computation (1.3) — the five must come out of a
    single dict so they cannot disagree about the pixel set they were measured on."""
    gt = hemisphere_normals()
    pred = tilt_by(gt, 12.0)
    s = na.normal_angular_stats(encode_rgba(pred), encode_rgba(gt))
    assert set(na.NORMAL_ANGULAR_METRICS) <= set(s)
    assert "nang_n_px" in s


def test_build_returns_a_scorer_with_the_same_numbers():
    gt = hemisphere_normals()
    pred = tilt_by(gt, 8.0)
    m = na.build()
    direct = na.normal_angular_stats(encode_rgba(pred), encode_rgba(gt))
    via = m.score_pair(encode_rgba(pred), encode_rgba(gt))
    assert via == direct


# ─── 8. a MIXED tree: the two sides need not share a colour space (F24) ──────
# The renderers now write normals under 'Raw' (linear); the 176-asset campaign
# tree was written under 'Standard' (sRGB). Re-rendering one target and not
# another leaves a pair with one side in each. Decoding both with one keyword
# would then be wrong for one of them by ~34° — F19 again, arriving through the
# fix rather than through the bug.

def test_a_mixed_pair_reads_the_true_angle_when_each_side_declares_its_space():
    gt = hemisphere_normals()
    pred = tilt_by(gt, 20.0)
    stats = na.normal_angular_stats(
        encode_rgba(pred, colorspace="linear"),      # re-rendered, 'Raw'
        encode_rgba(gt, colorspace="srgb"),          # legacy, 'Standard'
        colorspace="linear", gt_colorspace="srgb")
    assert stats["nang_mean"] == pytest.approx(20.0, abs=0.3)


def test_a_mixed_pair_decoded_with_one_keyword_is_badly_wrong():
    """The teeth: without the per-side split the same pair reads ~34° off, and
    every threshold column moves with it."""
    gt = hemisphere_normals()
    pred = tilt_by(gt, 20.0)
    naive = na.normal_angular_stats(
        encode_rgba(pred, colorspace="linear"),
        encode_rgba(gt, colorspace="srgb"),
        colorspace="srgb")                            # one keyword for both
    assert naive["nang_mean"] > 25.0, (
        "a mixed pair read in one colour space must NOT look fine — if this "
        "passes, the per-side split is untested rather than working")


def test_gt_colorspace_defaults_to_the_pred_side():
    """Backwards compatible: every existing call site passes one keyword."""
    gt = hemisphere_normals()
    pred = tilt_by(gt, 15.0)
    a = na.normal_angular_stats(encode_rgba(pred), encode_rgba(gt))
    b = na.normal_angular_stats(encode_rgba(pred), encode_rgba(gt),
                                colorspace="srgb", gt_colorspace="srgb")
    assert a == b


def test_the_scorer_wrapper_carries_both_colorspaces():
    gt = hemisphere_normals()
    pred = tilt_by(gt, 20.0)
    m = na.NormalAngular(colorspace="linear", gt_colorspace="srgb")
    s = m.score_pair(encode_rgba(pred, colorspace="linear"),
                     encode_rgba(gt, colorspace="srgb"))
    assert s["nang_mean"] == pytest.approx(20.0, abs=0.3)
