"""
clip_fid.py — CLIP-FID: Fréchet distance between a method's render set and the
GT render set, in CLIP feature space. Lower is better.

Backbone (decision D6, resolved 2026-08-03)
-------------------------------------------
Two backbones are selectable; the default is the **shared** one.

``SHARED_BACKBONE`` (default) — clean-fid's Fréchet *implementation*
    (``cleanfid.fid.frechet_distance``) fed with **our** ViT-L/14 embeddings,
    the same ones ``clip_i`` and ``cmmd`` use. ``frechet_distance`` is a pure
    function of ``(mu, sigma)`` pairs, so reusing it costs nothing and keeps the
    numerically fiddly part (``sqrtm`` of a near-singular product, the complex-
    component handling, the eps-ridge fallback) in the library that is known to
    get it right — we only supply the statistics, exactly as clean-fid's own
    ``compare_folders`` does (``np.mean`` / ``np.cov`` with ``rowvar=False``).

    Consequences, all wanted:
      * **one encode pass serves all three CLIP metrics** — clip_i, clip_fid,
        cmmd — instead of two;
      * CLIP-FID becomes computable straight off the campaign ledger's
        ``(uid, method, modality).npy`` cache, so the set-level column is
        incremental (seconds of CPU per chunk) rather than a re-stage-and-
        re-encode of the whole pooled set;
      * no PNG staging, so aggregation does not need the renders on disk at all.

``LEGACY_BACKBONE`` — the original path: ``cleanfid.compute_fid`` with
    ``model_name="clip_vit_b_32"``, which reads images from **directories**.
    Kept as an explicit opt-in because it is the only way to stay
    number-for-number comparable with the pod's published ``tables/overall.md``
    (the cross-machine check). It cannot be served from the cache — different
    space — and :meth:`CLIPFID.score_set_cached` refuses rather than quietly
    mixing spaces.

**Two honest deviations of the shared path from clean-fid's CLIP-FID**, both
recorded in ``backbone_id`` so the ledger and the workbook's ``set_level`` sheet
say which space a number lives in:
  1. **ViT-L/14, not ViT-B/32** — 768-d instead of 512-d features. (ViT-B/32 was
     never a considered choice: it is the *only* CLIP backbone clean-fid ships.)
  2. **L2-normalized features.** clean-fid's ``CLIP_fx`` returns raw CLIP
     features; our shared ``embed_images`` returns unit-norm ones, because
     normalization is part of the CMMD recipe and of a cosine. Normalization
     changes the covariance, hence the number — so it is named in
     ``backbone_id`` rather than left implicit.
Both mean shared-path values are **not** comparable to a published ViT-B/32
CLIP-FID. Compare within a table, and state the backbone in the caption.

⚠ FID is **biased at small N** — and worse here than with ViT-B/32, not better:
the estimate needs a sample covariance, and with ``D = 768`` any pooled set of
``N <= 768`` images yields a *singular* one, which ``sqrtm`` survives only via
clean-fid's eps-ridge fallback. At the campaign's full scale (200 assets × 4
views × 2 modalities ≈ 1600 renders) that is satisfied; on the Phase-1 example
set (3–5 assets ≈ 12–20 images) CLIP-FID is **plumbing-only**. The driver logs
the sample count per method (the plan requires this) — read the ``n`` before
reading the value. CMMD is the small-N-safe companion, which is why both columns
exist.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import numpy as np

from . import CLIP_EMBED_MODEL, CLIP_EMBED_PRETRAINED, embed_images, to_uint8

#: Fréchet over the shared ViT-L/14 embedding space (default).
SHARED_BACKBONE = "vit_l_14_shared"
#: clean-fid's own ViT-B/32, directory-based — for the pod cross-check only.
LEGACY_BACKBONE = "cleanfid_vit_b_32"

_BACKBONES = (SHARED_BACKBONE, LEGACY_BACKBONE)


def _frechet_distance(mu1, sigma1, mu2, sigma2) -> float:
    """clean-fid's Fréchet distance. Imported lazily, never reimplemented."""
    try:
        from cleanfid.fid import frechet_distance
    except ImportError as e:  # pragma: no cover - environment guard
        raise ImportError(
            "clean-fid is required for CLIP-FID (its frechet_distance is the "
            "implementation we delegate to). Install with `pip install "
            "--no-deps clean-fid` into $NC_PY_OVERLAY for the trellis2 env."
        ) from e
    return float(frechet_distance(mu1, sigma1, mu2, sigma2))


class CLIPFID:
    def __init__(self, backbone: str = SHARED_BACKBONE,
                 model_name: str = CLIP_EMBED_MODEL,
                 pretrained: str = CLIP_EMBED_PRETRAINED,
                 mode: str = "clean", device: Optional[str] = None,
                 num_workers: int = 0, batch_size: int = 32,
                 encoder: Optional[Callable] = None):
        if backbone not in _BACKBONES:
            raise ValueError(
                f"unknown clip_fid backbone {backbone!r}; "
                f"expected one of {', '.join(_BACKBONES)}"
            )
        self.backbone = backbone
        self.model_name = model_name
        self.pretrained = pretrained
        self.mode = mode
        self.device = device
        self.num_workers = num_workers
        self.batch_size = batch_size
        # Injectable encoder: lets the contract tests exercise every path
        # without 1.7 GB of weights. Production leaves it None.
        self._encoder = encoder

    # ── identity ────────────────────────────────────────────────────────────
    @property
    def backbone_id(self) -> str:
        """The embedding space, spelled out for the ledger's ``backbone`` column.

        A distribution distance is meaningless without the space it was measured
        in, and L2-normalization is part of that space — so it is in the string.
        """
        if self.backbone == LEGACY_BACKBONE:
            return "cleanfid:ViT-B/32(raw)"
        return f"{self.model_name}/{self.pretrained}(l2norm)"

    # ── embedding ───────────────────────────────────────────────────────────
    def embed(self, imgs: list[np.ndarray]) -> np.ndarray:
        """CLIP image embeddings for RGB float [0,1] arrays → (N, D) float32.

        Delegates to :func:`eval.metrics.embed_images` — the *one* encode path —
        so these are bit-identical to what the ledger caches per
        (asset, method, modality), and to what clip_i and cmmd consume.
        """
        if self.backbone == LEGACY_BACKBONE:
            raise ValueError(
                f"backbone {self.backbone!r} has no embedding path: clean-fid's "
                f"ViT-B/32 features are computed inside compute_fid from image "
                f"directories. Use score_set(..., workdir=...) instead."
            )
        if self._encoder is not None:
            return np.asarray(self._encoder(imgs), dtype=np.float32)
        return embed_images(imgs, model_name=self.model_name,
                            pretrained=self.pretrained, device=self.device,
                            batch_size=self.batch_size)

    # ── the shared-space computation ────────────────────────────────────────
    @classmethod
    def score_set_from_embeddings(cls, pred_emb, gt_emb) -> float:
        """CLIP-FID straight from cached ViT-L/14 embeddings.

        Statistics are built exactly as ``cleanfid.compare_folders`` builds them
        (``np.mean`` and ``np.cov(..., rowvar=False)``), then handed to
        clean-fid's ``frechet_distance``. Mirrors
        :meth:`eval.metrics.cmmd.CMMD.score_set_from_embeddings` so the
        aggregation stage can treat both set-level metrics identically.

        Assumes the *shared* space. Callers holding a configured instance should
        prefer :meth:`score_set_cached`, which checks the backbone first.
        """
        pred_emb = np.asarray(pred_emb)
        gt_emb = np.asarray(gt_emb)
        if not np.isfinite(pred_emb).all() or not np.isfinite(gt_emb).all():
            raise ValueError("nonfinite embeddings are not admitted")
        if pred_emb.size == 0 or gt_emb.size == 0:
            return float("nan")
        if pred_emb.ndim != 2 or gt_emb.ndim != 2:
            raise ValueError(
                f"expected (N, D) embedding arrays; got {pred_emb.shape} and {gt_emb.shape}"
            )
        if pred_emb.shape[1] != gt_emb.shape[1]:
            raise ValueError(
                f"embedding dimension mismatch: pred D={pred_emb.shape[1]} vs "
                f"gt D={gt_emb.shape[1]} — the two sides were encoded by "
                f"different backbones"
            )
        # np.cov of a single sample is a 0/0 nan matrix; a number out of that
        # would be meaningless rather than merely imprecise.
        if pred_emb.shape[0] < 2 or gt_emb.shape[0] < 2:
            raise ValueError(
                f"CLIP-FID needs at least 2 samples per side to estimate a "
                f"covariance; got pred N={pred_emb.shape[0]}, gt N={gt_emb.shape[0]}"
            )
        return _frechet_distance(
            np.mean(pred_emb, axis=0), np.cov(pred_emb, rowvar=False),
            np.mean(gt_emb, axis=0), np.cov(gt_emb, rowvar=False),
        )

    def score_set_cached(self, pred_emb, gt_emb) -> float:
        """Backbone-checked :meth:`score_set_from_embeddings`.

        The guard is the point: a ``LEGACY_BACKBONE`` instance handed a ViT-L/14
        cache would otherwise return a plausible number measured in a space it
        does not name.
        """
        if self.backbone == LEGACY_BACKBONE:
            raise ValueError(
                f"backbone {self.backbone!r} cannot be served from the shared "
                f"ViT-L/14 embedding cache — its features are ViT-B/32, computed "
                f"from image directories. Either switch to {SHARED_BACKBONE!r} "
                f"or call score_set(..., workdir=...)."
            )
        return self.score_set_from_embeddings(pred_emb, gt_emb)

    # ── the legacy directory-based path ─────────────────────────────────────
    @staticmethod
    def _stage(imgs: list[np.ndarray], out_dir: Path) -> int:
        """Write composited RGB renders as PNGs into ``out_dir``; return count."""
        import cv2

        out_dir.mkdir(parents=True, exist_ok=True)
        # clear stale PNGs so a re-run doesn't mix sample sets
        for old in out_dir.glob("*.png"):
            old.unlink()
        n = 0
        for i, a in enumerate(imgs):
            rgb = to_uint8(a)
            cv2.imwrite(str(out_dir / f"{i:05d}.png"), rgb[..., ::-1])  # RGB→BGR
            n += 1
        return n

    def _score_set_legacy(self, pred_imgs, gt_imgs, workdir: Optional[Path]) -> float:
        """Staged-PNG ViT-B/32 CLIP-FID — kept only for the pod cross-check.

        Staging (rather than pointing clean-fid at the original render PNGs)
        guarantees the same white-background composite every other metric sees,
        instead of clean-fid's implicit alpha-drop.
        """
        if workdir is None:
            raise ValueError(
                f"backbone {self.backbone!r} requires a workdir to stage images "
                f"(clean-fid reads directories). The default {SHARED_BACKBONE!r} "
                f"backbone needs no workdir."
            )
        try:
            import torch
            from cleanfid import fid
        except ImportError as e:  # pragma: no cover - environment guard
            raise ImportError(
                "clean-fid is required for CLIP-FID. "
                "Install with `pip install clean-fid` in the trellis2 env."
            ) from e

        workdir = Path(workdir)
        pred_dir = workdir / "pred"
        gt_dir = workdir / "gt"
        n_pred = self._stage(pred_imgs, pred_dir)
        n_gt = self._stage(gt_imgs, gt_dir)
        device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        return float(fid.compute_fid(
            str(pred_dir), str(gt_dir),
            mode=self.mode, model_name="clip_vit_b_32",
            num_workers=self.num_workers,
            batch_size=min(self.batch_size, max(n_pred, n_gt)),
            device=device, verbose=False,
        ))

    # ── uniform entry point ─────────────────────────────────────────────────
    def score_set(self, pred_imgs: list[np.ndarray], gt_imgs: list[np.ndarray],
                  workdir: Optional[Path] = None) -> float:
        """CLIP-FID between a method's render set and the GT render set.

        ``workdir`` is required only by :data:`LEGACY_BACKBONE`; the shared
        backbone is in-memory, matching CMMD's signature.
        """
        if not len(pred_imgs) or not len(gt_imgs):
            return float("nan")
        if self.backbone == LEGACY_BACKBONE:
            return self._score_set_legacy(pred_imgs, gt_imgs, workdir)
        return self.score_set_from_embeddings(self.embed(pred_imgs),
                                              self.embed(gt_imgs))


def build(**kwargs) -> CLIPFID:
    return CLIPFID(**kwargs)
