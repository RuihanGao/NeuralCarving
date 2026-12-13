"""
test_clip_kid.py — contract tests for CLIP-KID, the metric that replaces CLIP-FID
in the campaign table (WS2 Phase 2).

    .venv/bin/python -m pytest eval/metrics/test_clip_kid.py -q

Tier 1 all the way down: KID is an unbiased MMD² with a polynomial kernel, so it
is **pure numpy**. That is not incidental — `cmmd` reaches for torch and
`clip_fid` for clean-fid, which is why neither of their arithmetic can be tested
outside the container. KID's can, so it is.

Why the swap is a correctness fix and not a preference
------------------------------------------------------
CLIP-FID needs a sample covariance in ``D = 768`` dimensions. Any pooled set with
``N ≤ 768`` images gives a **singular** one, which ``sqrtm`` survives only through
clean-fid's eps-ridge — and the campaign's pooled set is 175 assets × 4 views =
700 images, i.e. inside that regime. FID is also biased at small N, so two FIDs at
different `n` are not comparable, which is exactly what a coverage-varying table
produces. KID's unbiased MMD² estimator has no covariance and no such floor.

The three properties the tests hold it to, in order of what they buy:
1. ``KID(X, X) ≈ 0`` — the campaign's GT self-consistency gate.
2. **Discrimination** — two halves of one distribution must score far below a
   genuinely shifted distribution. A metric that passes (1) and fails this is a
   constant.
3. **Unbiasedness in the sample size** — the estimate must not drift as the
   subset size grows. This is the whole reason for the swap, so the test also
   pins that the *biased* variant it could have been written as **does** drift;
   otherwise the property is untested rather than satisfied.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.metrics import CANONICAL_ORDER, REGISTRY, build_metric    # noqa: E402
from eval.metrics.clip_kid import CLIPKID                           # noqa: E402

D = 768


def sphere(n: int, seed: int, shift: float = 0.0, dim: int = D) -> np.ndarray:
    """``n`` L2-normalised vectors — the shape of a real CLIP embedding cache.

    ``shift`` nudges the mean before normalising, which is what "a different
    distribution" looks like on the unit sphere.
    """
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, dim))
    if shift:
        x[:, 0] += shift * np.sqrt(dim)
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


# ─── 1. the GT gate ──────────────────────────────────────────────────────────
def test_kid_of_a_set_against_itself_is_about_zero():
    x = sphere(400, seed=0)
    v = CLIPKID().score_set_from_embeddings(x, x)
    assert abs(v) < 1e-3, f"GT-vs-GT must clear the campaign's tolerance; got {v}"


def test_kid_of_two_independent_draws_from_one_distribution_is_about_zero():
    """Stronger than the identity case: different *samples*, same law.

    The tolerance is the estimator's own sampling floor at these sizes, not an
    aspiration: with 400 vectors and 100-sample subsets the residual is ~1e-3,
    which is why `GT_TOL['clip_kid']` is set from a measurement rather than
    copied from `cmmd`'s analytic zero."""
    v = CLIPKID().score_set_from_embeddings(sphere(400, 1), sphere(400, 2))
    assert abs(v) < 5e-3, v


def test_the_estimator_is_not_clamped_at_zero():
    """An unbiased MMD² is negative about half the time when the two sets come
    from the same law. Clamping would reintroduce exactly the positive bias the
    swap exists to remove, so a negative value must survive."""
    vals = [CLIPKID().score_set_from_embeddings(sphere(60, s), sphere(60, s + 500))
            for s in range(20)]
    assert min(vals) < 0.0, f"never negative over 20 draws: {min(vals)}"


# ─── 2. discrimination ───────────────────────────────────────────────────────
def test_disjoint_halves_score_far_below_a_shifted_distribution():
    pool = sphere(800, seed=3)
    same = CLIPKID().score_set_from_embeddings(pool[:400], pool[400:])
    shifted = CLIPKID().score_set_from_embeddings(pool[:400], sphere(400, 4, shift=0.5))
    assert shifted > 20 * abs(same), f"same={same} shifted={shifted}"
    # And it must be legible at the four decimal places the table prints.
    assert f"{shifted:.4f}" != "0.0000"


def test_it_is_monotone_in_the_size_of_the_shift():
    ref = sphere(400, seed=5)
    vals = [CLIPKID().score_set_from_embeddings(ref, sphere(400, 6, shift=s))
            for s in (0.0, 0.25, 0.5, 1.0)]
    assert vals == sorted(vals), vals


def test_the_estimator_is_exactly_symmetric():
    a, b = sphere(120, 7), sphere(120, 8, shift=0.4)
    assert CLIPKID._mmd2(a, b) == pytest.approx(CLIPKID._mmd2(b, a), rel=1e-12)


def test_the_subset_average_is_symmetric_up_to_its_own_monte_carlo_noise():
    """Swapping the arguments swaps which side gets which RNG draw, so the
    averaged value moves by the estimator's own sampling noise and no further.
    Asserting exact equality here would be asserting a property of the seed."""
    a, b = sphere(300, 7), sphere(300, 8, shift=0.4)
    fwd = CLIPKID().score_set_from_embeddings(a, b)
    rev = CLIPKID().score_set_from_embeddings(b, a)
    assert fwd == pytest.approx(rev, rel=0.01)


# ─── 3. unbiasedness in n — the reason for the swap ──────────────────────────
def test_the_estimate_does_not_drift_with_subset_size():
    """FID's problem, stated as a test. The same two distributions measured with
    subsets of 25 / 50 / 100 / 200 must give the same answer."""
    a, b = sphere(600, 9), sphere(600, 10, shift=0.5)
    vals = [CLIPKID(subset_size=m, n_subsets=200).score_set(a, b)
            for m in (25, 50, 100, 200)]
    spread = max(vals) - min(vals)
    assert spread < 0.05 * max(vals), f"drifted across subset sizes: {vals}"


def test_the_biased_variant_does_drift_so_the_test_above_has_teeth():
    """A guard that cannot fail is worse than none. The biased estimator (the
    one that keeps the k(x_i, x_i) diagonal) is what an unbiased test must
    distinguish itself from — and it drifts by construction, as 1/m."""
    a, b = sphere(600, 9), sphere(600, 10, shift=0.5)
    vals = [CLIPKID(subset_size=m, n_subsets=200, unbiased=False).score_set(a, b)
            for m in (25, 50, 100, 200)]
    assert max(vals) - min(vals) > 0.05 * max(vals), (
        f"the biased variant did not drift, so the unbiasedness test proves "
        f"nothing: {vals}")


def test_more_subsets_only_reduces_variance_not_the_expectation():
    a, b = sphere(600, 11), sphere(600, 12, shift=0.5)
    few = CLIPKID(subset_size=100, n_subsets=20).score_set(a, b)
    many = CLIPKID(subset_size=100, n_subsets=400).score_set(a, b)
    assert few == pytest.approx(many, rel=0.1)


# ─── 4. determinism, clamping, degenerate input ──────────────────────────────
def test_the_subset_draw_is_seeded_so_a_re_aggregation_reproduces_the_number():
    """`agg/` is rebuilt from scratch every run. An unseeded subset draw would
    make the published column change on every rebuild with no input changing."""
    a, b = sphere(300, 13), sphere(300, 14, shift=0.3)
    assert (CLIPKID().score_set_from_embeddings(a, b)
            == CLIPKID().score_set_from_embeddings(a, b))


def test_subset_size_is_clamped_to_the_smaller_pool():
    """700 images against a `subset_size` of 1000 must measure 700, not crash and
    not silently sample with replacement."""
    a, b = sphere(40, 15), sphere(90, 16, shift=0.4)
    m = CLIPKID(subset_size=1000, n_subsets=8)
    assert m.effective_subset_size(a, b) == 40
    assert np.isfinite(m.score_set_from_embeddings(a, b))


def test_fewer_than_two_samples_is_an_error_not_a_number():
    """The unbiased estimator divides by m(m−1)."""
    with pytest.raises(ValueError, match="at least 2"):
        CLIPKID().score_set_from_embeddings(sphere(1, 17), sphere(50, 18))


def test_an_empty_side_is_nan():
    assert np.isnan(CLIPKID().score_set_from_embeddings(
        np.zeros((0, D), np.float32), sphere(10, 19)))


def test_dimension_mismatch_is_refused():
    with pytest.raises(ValueError, match="dimension"):
        CLIPKID().score_set_from_embeddings(sphere(20, 20, dim=512), sphere(20, 21))


# ─── 5. the kernel, spelled out ──────────────────────────────────────────────
def test_the_kernel_is_the_cubic_polynomial_at_gamma_one():
    """``k(x, y) = (γ·xᵀy + 1)³`` (Bińkowski et al., ICLR 2018) with ``γ = 1``.
    Named in a test because it is the one free choice in the metric, and a table
    cannot be compared against a published KID without it."""
    x = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    y = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    k = CLIPKID._kernel(x, y)
    assert k.shape == (1, 2)
    assert k[0, 0] == pytest.approx((0.0 + 1) ** 3)
    assert k[0, 1] == pytest.approx((1.0 + 1) ** 3)


def test_gamma_none_still_reads_the_dimension_off_the_array():
    """When the paper's ``1/d`` is asked for, `d` is the embedding dim rather
    than a frozen constant — otherwise the scale changes silently with the
    backbone."""
    x = np.ones((2, 4), dtype=np.float32)
    assert CLIPKID._kernel(x, x, gamma=None)[0, 0] == pytest.approx((4.0 / 4 + 1) ** 3)


# ─── 6. registry wiring ──────────────────────────────────────────────────────
def test_registered_as_a_set_level_metric_where_lower_is_better():
    info = REGISTRY["clip_kid"]
    assert info.kind == "set_level" and info.needs_gt is True
    assert info.higher_is_better is False
    assert info.modalities is None, "a distribution distance applies to any modality"
    assert "clip_kid" in CANONICAL_ORDER


def test_build_metric_returns_a_scorer_with_the_cached_embedding_entry_point():
    m = build_metric("clip_kid")
    assert isinstance(m, CLIPKID)
    assert hasattr(m, "score_set_from_embeddings")


def test_build_metric_and_a_bare_instance_agree_at_default_settings():
    a, b = sphere(300, 22), sphere(300, 23, shift=0.3)
    assert build_metric("clip_kid").score_set_from_embeddings(a, b) == \
        pytest.approx(CLIPKID().score_set_from_embeddings(a, b), rel=1e-12)


def test_a_configured_instance_is_actually_honoured_by_the_cached_entry_point():
    """Regression. This was a classmethod, so `cls()` threw the instance's
    configuration away and every setting silently read as the default — which
    presents as a seed/subset sweep that comes back bit-identical, i.e. as
    'the estimator is deterministic' rather than as a bug."""
    a, b = sphere(300, 29), sphere(300, 30, shift=0.3)
    v0 = CLIPKID(seed=0).score_set_from_embeddings(a, b)
    v1 = CLIPKID(seed=1).score_set_from_embeddings(a, b)
    assert v0 != v1, "the seed is being ignored"
    assert v0 == pytest.approx(v1, rel=0.05), "…but only by sampling noise"
    assert (CLIPKID(subset_size=50, n_subsets=8).score_set_from_embeddings(a, b)
            != CLIPKID(subset_size=200, n_subsets=8).score_set_from_embeddings(a, b))


def test_clip_fid_is_still_registered_for_the_documented_comparison():
    """2.3: FID is retired from the reported table only *after* one aggregation
    that shows both. Deleting it now would make the swap undocumented."""
    from eval.metrics import PENDING_RETIREMENT
    assert "clip_fid" in REGISTRY and "clip_fid" in CANONICAL_ORDER
    assert PENDING_RETIREMENT == ("clip_fid",)


# ─── 7. the two deviations from the published recipe (measured, not assumed) ──
def test_gamma_defaults_to_one_because_the_embeddings_are_unit_norm():
    """The paper's ``1/d`` assumes raw Inception features. On L2-normalised CLIP
    vectors it drives ``γ·xᵀy`` into ``±1/768``, where ``(u+1)³ ≈ 1+3u`` is
    affine — so the cubic kernel collapses to a scaled mean difference and the
    values shrink by ~``d``. Measured on the campaign's real 700-vector pools
    (2026-08-06) that is the difference between every row printing ``0.0000``
    and rows spread over ``0.002 – 0.108``."""
    from eval.metrics.clip_kid import DEFAULT_GAMMA
    assert DEFAULT_GAMMA == 1.0
    a, b = sphere(400, 24), sphere(400, 25, shift=0.5)
    paper = CLIPKID(gamma=None).score_set(a, b)
    ours = CLIPKID().score_set(a, b)
    # Same signal, different scale: the deviation must not change the answer,
    # only make it legible. The suppression is of order the embedding dim.
    assert ours > 0 and paper > 0
    assert ours / paper > 100, (
        f"if 1/d cost no resolution there would be no reason to deviate; "
        f"ours={ours} paper={paper}")


def test_the_kernel_choice_is_recorded_on_the_instance():
    """A distribution distance is meaningless without its kernel, and this one
    deviates on purpose — so it travels with the number, like clip_fid's
    backbone_id."""
    kid = CLIPKID().kernel_id
    assert "poly(deg=3,gamma=1,coef0=1)" in kid and "unbiased" in kid
    assert "gamma=1/d" in CLIPKID(gamma=None).kernel_id


def test_a_pool_compared_with_itself_uses_disjoint_subsets():
    """Deviation 2. Overlapping draws put k(x_i, y_j) on the diagonal, giving a
    structurally negative floor that has nothing to do with the data."""
    x = sphere(400, 26)
    assert CLIPKID.same_pool(x, x) and not CLIPKID.same_pool(x, sphere(400, 27))
    # 2m samples must come out of the one pool, so the subset size halves.
    assert CLIPKID(subset_size=250).effective_subset_size(x, x) == 200
    assert CLIPKID(subset_size=250).effective_subset_size(x, sphere(400, 27)) == 250


def test_the_self_comparison_floor_is_near_zero_not_structurally_negative():
    x = sphere(400, 28)
    ours = CLIPKID().score_set_from_embeddings(x, x)
    assert abs(ours) < 5e-3, f"GT-vs-GT floor should be ~0; got {ours}"

    # The overlapping draw this avoids: same data, same estimator, but the two
    # subsets may share elements. It is reliably and misleadingly negative.
    rng = np.random.default_rng(42)
    vals = []
    for _ in range(20):
        xi = rng.choice(400, 100, replace=False)
        yi = rng.choice(400, 100, replace=False)
        vals.append(CLIPKID._mmd2(x[xi], x[yi]))
    overlapping = float(np.mean(vals))
    assert overlapping < -1e-3, (
        f"if overlapping draws were harmless there would be nothing to fix; "
        f"got {overlapping}")
    assert abs(ours) < abs(overlapping)
