"""
clip_kid.py — CLIP-KID: kernel Inception distance, computed in the campaign's
shared CLIP embedding space. Lower is better; GT-vs-GT ≈ 0.

Reference: Bińkowski, Sutherland, Arbel & Gretton, "Demystifying MMD GANs"
(ICLR 2018). KID is the **unbiased** MMD² between two embedding sets under the
polynomial kernel ``k(x, y) = (xᵀy/d + 1)³``, averaged over random subsets.

Why this replaces CLIP-FID in the campaign table (WS2 Phase 2)
--------------------------------------------------------------
This is a correctness fix, not a preference. CLIP-FID estimates a Fréchet
distance, which needs a sample covariance in ``D = 768`` dimensions:

* any pooled set with ``N ≤ 768`` images gives a **singular** covariance, which
  ``sqrtm`` only survives through clean-fid's eps-ridge. The campaign's pooled
  set is 175 assets × 4 views = **700** images, i.e. squarely inside that regime;
* FID is **biased at small N**, so two FIDs computed at different `n` are not
  comparable — and `n` varies across this table by design (DSINE refuses assets
  at its convention gate).

KID has neither problem: no covariance, and the estimator is unbiased in the
sample size, which ``test_clip_kid.py`` asserts directly (and contrasts against
the biased variant, so the assertion has teeth).

⚠ **CMMD and KID are both MMD estimators** on the same embeddings — Gaussian RBF
versus cubic polynomial kernel. Reporting both is conventional and fine, but they
are *correlated* evidence, not independent confirmation. Say so in the caption.

Two deviations from the published recipe, both measured and both named
----------------------------------------------------------------------
Like `clip_fid`, this metric is not number-for-number comparable with a published
KID, and the reasons are recorded in :attr:`CLIPKID.kernel_id` rather than left
implicit.

1. **``gamma = 1``, not ``1/d``.** The published ``1/d`` exists to bring raw
   Inception pool3 features (2048-d, unnormalised) into the kernel's useful
   range. Our features are **L2-normalised**, so ``xᵀy ∈ [−1, 1]`` already and
   dividing by 768 drives ``xᵀy·γ`` to ``±0.0013`` — where ``(u + 1)³ ≈ 1 + 3u``
   is affine, so the cubic kernel collapses to a scaled mean difference and
   throws away the higher moments MMD exists to see. Measured on the campaign's
   own 700-vector pools (2026-08-06): with ``γ = 1/d`` every method lands in
   ``1e-5`` and prints as ``0.0000``; with ``γ = 1`` the same rows spread over
   ``0.002 – 0.108`` in the same order. Same ordering, three usable digits.

2. **Disjoint subsets when the two pools are the same set** (the GT row). An
   unbiased MMD² estimator needs *independent* samples; comparing a pool with
   itself violates that, and the overlapping draws pull ``k(x_i, y_j)`` onto the
   diagonal. The result is a structurally **negative** floor of
   ``2(k̄ − k_diag)/(m − 1)`` — measured at **−0.011** on GT/shaded, which would
   fail the campaign's GT gate for a reason that has nothing to do with the
   renders. Drawing the two subsets disjointly from the one pool restores the
   estimator's premise and the same row reads **+0.002**. The rule is uniform
   ("the two subsets are disjoint samples"); it only ever bites when the pools
   coincide, because otherwise they cannot overlap.

Same space, same cache, no torch
--------------------------------
Consumes the ledger's ``(uid, method, modality).npy`` ViT-L/14 vectors — the same
ones ``clip_i``, ``clip_fid`` and ``cmmd`` use (D6) — so the column is
incremental: seconds of CPU per wave, no re-render, no re-encode. Unlike CMMD
(torch) and CLIP-FID (clean-fid), the arithmetic here is **pure numpy**, so it
runs and is unit-tested in the tier-1 uv venv as well as inside ``$SIF``.

The subset average, and why it is seeded
----------------------------------------
The published recipe averages the unbiased estimate over ``n_subsets`` random
subsets of size ``subset_size``, drawn independently from each side.
``subset_size`` is clamped to the smaller pool — 700 images against the
conventional 1000 measures 700, rather than sampling with replacement and
quietly changing the estimator. The draw is **seeded** because ``agg/`` is
rebuilt from scratch on every aggregation: an unseeded draw would make the
published number move on every rebuild with no input having changed.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from . import CLIP_EMBED_MODEL, CLIP_EMBED_PRETRAINED, embed_images

#: Bińkowski et al. use a degree-3 polynomial with ``coef0 = 1``.
_DEGREE = 3

#: ``gamma``. ``None`` reproduces the paper's ``1/d``; the default is 1.0 because
#: our embeddings are L2-normalised — see deviation 1 in the module docstring.
DEFAULT_GAMMA = 1.0

#: Defaults chosen from the measured GT floor, not from the paper's numbers —
#: the paper's `subset_size=1000` would exceed the campaign's 700-vector pools
#: entirely, and a "subset average" over the whole pool is not an average.
#:
#: The GT-vs-GT cell is this metric's resolution limit: its expectation is 0, so
#: whatever it actually reads is the noise any method-to-method difference has to
#: clear. Measured on the campaign's own pools, spread over 5 seeds
#: (2026-08-06; the sweep is in logs/20260805/fid_vs_kid.md):
#:
#:     subset_size  n_subsets   max |GT-vs-GT|
#:            100        100         2.0e-3     ← same order as D's own value
#:            200        200         ~5e-4
#:            200        500         3.3e-4
#:            300       1000         1.0e-4
#:
#: 200×200 is the knee: it puts the floor an order of magnitude below the
#: smallest reported value (D/tex_normal_world ≈ 2.1e-3) at ~2 s per cell, and
#: the cell cost is what the bootstrap CI pays `n_boot` times over.
DEFAULT_SUBSET_SIZE = 200
DEFAULT_N_SUBSETS = 200
DEFAULT_SEED = 42

#: Above this pool size the precomputed Gram matrices stop being cheap
#: (float64, 8·N² bytes each, three of them) and the subsets are kernelled
#: individually instead. 8000 → ~1.5 GB, so the switch happens well before that.
GRAM_MAX_N = 4000


class CLIPKID:
    def __init__(self, model_name: str = CLIP_EMBED_MODEL,
                 pretrained: str = CLIP_EMBED_PRETRAINED,
                 device: Optional[str] = None, batch_size: int = 32,
                 subset_size: int = DEFAULT_SUBSET_SIZE,
                 n_subsets: int = DEFAULT_N_SUBSETS,
                 seed: int = DEFAULT_SEED,
                 gamma: Optional[float] = DEFAULT_GAMMA,
                 unbiased: bool = True):
        self.model_name = model_name
        self.pretrained = pretrained
        self.device = device
        self.batch_size = batch_size
        self.subset_size = subset_size
        self.n_subsets = n_subsets
        self.seed = seed
        self.gamma = gamma
        # `unbiased=False` exists so the unbiasedness test can show the property
        # is real rather than assumed. It is never the reported metric.
        self.unbiased = unbiased

    @property
    def kernel_id(self) -> str:
        """The metric's definition, spelled out for the ledger shard.

        A distribution distance is meaningless without the space *and* the
        kernel it was measured under, and this one deviates from the published
        gamma on purpose (see the module docstring). Same reasoning as
        :attr:`eval.metrics.clip_fid.CLIPFID.backbone_id`.
        """
        g = "1/d" if self.gamma is None else f"{self.gamma:g}"
        return (f"poly(deg={_DEGREE},gamma={g},coef0=1)/"
                f"{'unbiased' if self.unbiased else 'biased'}/"
                f"subsets={self.n_subsets}x{self.subset_size}")

    # ── embedding ────────────────────────────────────────────────────────────
    def embed(self, imgs: list[np.ndarray]) -> np.ndarray:
        """Delegates to :func:`eval.metrics.embed_images` — the *one* encode path,
        so these are bit-identical to what the ledger caches."""
        return embed_images(imgs, model_name=self.model_name,
                            pretrained=self.pretrained, device=self.device,
                            batch_size=self.batch_size)

    # ── the kernel and the estimator ─────────────────────────────────────────
    @staticmethod
    def _kernel(x: np.ndarray, y: np.ndarray,
                gamma: Optional[float] = DEFAULT_GAMMA) -> np.ndarray:
        """``(γ·xᵀy + 1)³`` — the cubic polynomial kernel.

        ``gamma=None`` is the paper's ``1/d`` (``d`` read off the array, so the
        scale follows the backbone rather than a frozen constant). The default
        is ``1.0``: our embeddings are already unit-norm, and ``1/d`` would put
        the kernel in its affine regime — deviation 1 in the module docstring.
        """
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        g = (1.0 / x.shape[1]) if gamma is None else float(gamma)
        return (x @ y.T * g + 1.0) ** _DEGREE

    @staticmethod
    def _mmd2_from_grams(kxx: np.ndarray, kyy: np.ndarray, kxy: np.ndarray,
                         unbiased: bool = True) -> float:
        """MMD² from three already-computed kernel blocks.

        Unbiased: drop the ``k(x_i, x_i)`` diagonal and divide by ``m(m−1)``.
        That is the whole difference from FID's failure mode — the diagonal is
        what makes the biased estimate scale as ``1/m`` and stop being comparable
        across sample sizes.
        """
        m, n = kxx.shape[0], kyy.shape[0]
        if unbiased:
            sxx = (kxx.sum() - np.trace(kxx)) / (m * (m - 1))
            syy = (kyy.sum() - np.trace(kyy)) / (n * (n - 1))
        else:
            sxx = kxx.mean()
            syy = kyy.mean()
        return float(sxx + syy - 2.0 * kxy.mean())

    @classmethod
    def _mmd2(cls, x: np.ndarray, y: np.ndarray, unbiased: bool = True,
              gamma: Optional[float] = DEFAULT_GAMMA) -> float:
        """MMD² between two sample sets, kernels computed on the spot."""
        return cls._mmd2_from_grams(cls._kernel(x, x, gamma),
                                    cls._kernel(y, y, gamma),
                                    cls._kernel(x, y, gamma), unbiased=unbiased)

    @staticmethod
    def same_pool(pred_emb, gt_emb) -> bool:
        """Are the two sides literally the same sample? (the GT row)

        `stage_set_level` passes GT's own pool as both sides for the
        self-consistency cell, so this is an equality test, not an identity one.
        """
        pred_emb = np.asarray(pred_emb)
        gt_emb = np.asarray(gt_emb)
        return (pred_emb.shape == gt_emb.shape
                and bool(np.array_equal(pred_emb, gt_emb)))

    def effective_subset_size(self, pred_emb, gt_emb) -> int:
        """``subset_size`` clamped to what the pools can actually supply.

        Halved when the two sides are the same pool: the two subsets must be
        **disjoint** there (deviation 2), so together they need ``2m`` distinct
        samples out of one pool rather than ``m`` out of each of two.
        """
        n_pred = np.asarray(pred_emb).shape[0]
        n_gt = np.asarray(gt_emb).shape[0]
        if self.same_pool(pred_emb, gt_emb):
            return int(min(self.subset_size, n_pred // 2))
        return int(min(self.subset_size, n_pred, n_gt))

    # ── set-level scoring ────────────────────────────────────────────────────
    @staticmethod
    def _check(pred_emb, gt_emb) -> tuple[np.ndarray, np.ndarray]:
        pred_emb = np.asarray(pred_emb)
        gt_emb = np.asarray(gt_emb)
        if not np.isfinite(pred_emb).all() or not np.isfinite(gt_emb).all():
            raise ValueError("nonfinite embeddings are not admitted")
        if pred_emb.size == 0 or gt_emb.size == 0:
            return pred_emb, gt_emb
        if pred_emb.ndim != 2 or gt_emb.ndim != 2:
            raise ValueError(
                f"expected (N, D) embedding arrays; got {pred_emb.shape} and "
                f"{gt_emb.shape}")
        if pred_emb.shape[1] != gt_emb.shape[1]:
            raise ValueError(
                f"embedding dimension mismatch: pred D={pred_emb.shape[1]} vs gt "
                f"D={gt_emb.shape[1]} — the two sides were encoded by different "
                f"backbones")
        if pred_emb.shape[0] < 2 or gt_emb.shape[0] < 2:
            raise ValueError(
                f"KID's unbiased estimator divides by m(m−1) and so needs at "
                f"least 2 samples per side; got pred N={pred_emb.shape[0]}, "
                f"gt N={gt_emb.shape[0]}")
        return pred_emb, gt_emb

    def _score(self, pred_emb, gt_emb) -> float:
        pred_emb, gt_emb = self._check(pred_emb, gt_emb)
        if pred_emb.size == 0 or gt_emb.size == 0:
            return float("nan")
        m = self.effective_subset_size(pred_emb, gt_emb)
        if m < 2:
            raise ValueError(
                f"effective subset size {m} < 2 after clamping to the pools "
                f"({pred_emb.shape[0]}, {gt_emb.shape[0]})")
        rng = np.random.default_rng(self.seed)
        # Every subset re-uses entries of the same three Gram matrices, so build
        # them ONCE and index submatrices. Identical arithmetic, ~n_subsets times
        # less of it — at the campaign's 700×700 the three blocks are 12 MB total,
        # and without this a 100-subset average is minutes of float64 GEMM per
        # cell instead of milliseconds. Falls back to per-subset kernels above
        # GRAM_MAX_N, where the full matrix would stop being cheap.
        big = max(pred_emb.shape[0], gt_emb.shape[0]) > GRAM_MAX_N
        if not big:
            g_xx = self._kernel(pred_emb, pred_emb, self.gamma)
            g_yy = self._kernel(gt_emb, gt_emb, self.gamma)
            g_xy = self._kernel(pred_emb, gt_emb, self.gamma)
        # Deviation 2: when both sides are the same pool, the two subsets are cut
        # from ONE draw so they cannot overlap. Overlapping draws put k(x_i, y_j)
        # on the diagonal and give a structurally negative floor (measured −0.011
        # on GT/shaded) that has nothing to do with the renders.
        one_pool = self.same_pool(pred_emb, gt_emb)
        vals = []
        for _ in range(max(1, self.n_subsets)):
            if one_pool:
                both = rng.choice(pred_emb.shape[0], size=2 * m, replace=False)
                xi, yi = both[:m], both[m:]
            else:
                xi = rng.choice(pred_emb.shape[0], size=m, replace=False)
                yi = rng.choice(gt_emb.shape[0], size=m, replace=False)
            if big:
                vals.append(self._mmd2(pred_emb[xi], gt_emb[yi],
                                       unbiased=self.unbiased, gamma=self.gamma))
            else:
                vals.append(self._mmd2_from_grams(
                    g_xx[np.ix_(xi, xi)], g_yy[np.ix_(yi, yi)],
                    g_xy[np.ix_(xi, yi)], unbiased=self.unbiased))
        # The mean of unbiased estimates is unbiased. No clamp at zero: a
        # negative value is the correct answer roughly half the time when the two
        # sets share a law, and clamping would put back exactly the positive bias
        # this metric exists to remove.
        return float(np.mean(vals))

    def score_set(self, pred, gt, workdir: Optional[Path] = None) -> float:
        """KID between two sets — embeddings, or images to be embedded.

        ``workdir`` is unused (KID is in-memory); accepted for a uniform
        set-level interface with clip_fid and cmmd.
        """
        pred = np.asarray(pred) if not isinstance(pred, list) else pred
        gt = np.asarray(gt) if not isinstance(gt, list) else gt
        if isinstance(pred, list) or (isinstance(pred, np.ndarray) and pred.ndim == 4):
            if len(pred) == 0 or len(gt) == 0:
                return float("nan")
            return self._score(self.embed(list(pred)), self.embed(list(gt)))
        return self._score(pred, gt)

    def score_set_from_embeddings(self, pred_emb, gt_emb) -> float:
        """KID straight from cached embeddings — no images, no GPU, no re-encode.

        Mirrors :meth:`eval.metrics.cmmd.CMMD.score_set_from_embeddings` and
        :meth:`eval.metrics.clip_fid.CLIPFID.score_set_from_embeddings` in
        *signature*, so `stage_set_level` treats all three set-level metrics
        identically — but it is an **instance** method where those two are
        classmethods.

        That difference is deliberate and was forced by a bug: as a classmethod
        it read ``cls()``, so ``CLIPKID(seed=7, subset_size=300)
        .score_set_from_embeddings(...)`` silently returned the *default*
        configuration's number. Every setting looked like it had no effect —
        which is exactly how a subset-size sweep comes back suspiciously
        constant. `stage_set_level.default_kernels()` therefore hands over
        ``CLIPKID().score_set_from_embeddings``, a bound instance.
        """
        return self._score(pred_emb, gt_emb)


def build(**kwargs) -> CLIPKID:
    return CLIPKID(**kwargs)
