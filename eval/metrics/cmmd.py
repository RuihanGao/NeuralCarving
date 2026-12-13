"""
cmmd.py — CLIP-MMD (CMMD): distribution distance between a method's render set
and the GT render set, computed in CLIP embedding space.

Reference: Jayasumana et al., "Rethinking FID: Towards a Better Evaluation
Metric for Image Generation" (CVPR 2024). CMMD is the maximum-mean-discrepancy
(MMD) between two image-embedding sets under a Gaussian RBF kernel. Unlike FID
it is **unbiased and sample-efficient**, so it is usable even on the small
Phase-1 example set (3–5 assets) where FID is meaningless.

Implementation matches the official google-research/cmmd recipe:
  - embeddings: CLIP image features, L2-normalized to the unit sphere;
  - kernel:     Gaussian RBF, ``gamma = 1 / (2 * sigma^2)``, ``sigma = 10``;
  - statistic:  ``scale * (E[k_xx] + E[k_yy] - 2 E[k_xy])``, ``scale = 1000``.

The reference uses CLIP ViT-L/14@336px. We default to the shared ``ViT-L-14``
backbone (same one CLIPScore loads) for efficiency; pass ``model_name=
"ViT-L-14-336"`` to reproduce the paper's exact embedding. Lower is better;
GT-vs-GT ≈ 0 (a sanity check the driver verifies).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from . import (CLIP_EMBED_MODEL, CLIP_EMBED_PRETRAINED, embed_images,
               get_open_clip, to_uint8)

_SIGMA = 10.0
_SCALE = 1000.0


class CMMD:
    def __init__(self, model_name: str = CLIP_EMBED_MODEL,
                 pretrained: str = CLIP_EMBED_PRETRAINED,
                 device: Optional[str] = None, batch_size: int = 32):
        self.model_name = model_name
        self.pretrained = pretrained
        self.device = device
        self.batch_size = batch_size
        self._loaded = None

    def _model(self):
        if self._loaded is None:
            self._loaded = get_open_clip(self.model_name, self.pretrained, self.device)
        return self._loaded

    # ── embedding ────────────────────────────────────────────────────────────
    def embed(self, imgs: list[np.ndarray]) -> np.ndarray:
        """CLIP image embeddings for a list of RGB float [0,1] arrays.

        Delegates to :func:`eval.metrics.embed_images` — the *one* encode path —
        so the embeddings the campaign ledger caches per (asset, method,
        modality) are bit-identical to the ones this metric would have computed.
        Returns ``(N, D)`` float32 numpy, L2-normalized.
        """
        return embed_images(imgs, model_name=self.model_name,
                            pretrained=self.pretrained, device=self.device,
                            batch_size=self.batch_size)

    # ── MMD ──────────────────────────────────────────────────────────────────
    @staticmethod
    def _mmd(x, y) -> float:
        """Unbiased-ish MMD^2 estimate with a Gaussian RBF kernel (CMMD recipe).

        ``x``, ``y`` are (N, D) / (M, D) arrays of L2-normalized embeds — numpy
        (e.g. straight off the ledger's ``.npy`` cache) or torch.
        """
        import torch

        x = torch.as_tensor(np.asarray(x)).double()
        y = torch.as_tensor(np.asarray(y)).double()
        x_sq = (x * x).sum(dim=1)  # (N,)
        y_sq = (y * y).sum(dim=1)  # (M,)
        gamma = 1.0 / (2.0 * _SIGMA ** 2)

        # k_xx
        d_xx = -2.0 * (x @ x.t()) + x_sq[:, None] + x_sq[None, :]
        k_xx = torch.exp(-gamma * d_xx).mean()
        # k_yy
        d_yy = -2.0 * (y @ y.t()) + y_sq[:, None] + y_sq[None, :]
        k_yy = torch.exp(-gamma * d_yy).mean()
        # k_xy
        d_xy = -2.0 * (x @ y.t()) + x_sq[:, None] + y_sq[None, :]
        k_xy = torch.exp(-gamma * d_xy).mean()

        return float(_SCALE * (k_xx + k_yy - 2.0 * k_xy).item())

    # ── set-level scoring ──────────────────────────────────────────────────────
    def score_set(self, pred_imgs: list[np.ndarray], gt_imgs: list[np.ndarray],
                  workdir: Optional[Path] = None) -> float:
        """CMMD between the method render set and the GT render set.

        ``workdir`` is unused (CMMD is in-memory); accepted for a uniform
        set-level interface with clip_fid.
        """
        if not pred_imgs or not gt_imgs:
            return float("nan")
        return self.score_set_from_embeddings(self.embed(pred_imgs),
                                              self.embed(gt_imgs))

    @classmethod
    def score_set_from_embeddings(cls, pred_emb, gt_emb) -> float:
        """CMMD straight from cached embeddings — no images, no GPU, no re-encode.

        This is what makes the campaign's set-level metrics *incremental*: after
        each chunk lands, aggregation reads the ledger's ``.npy`` files and
        recomputes CMMD over everything so far in seconds of CPU, instead of
        re-rendering and re-encoding the whole pooled set.
        """
        pred_emb = np.asarray(pred_emb)
        gt_emb = np.asarray(gt_emb)
        if not np.isfinite(pred_emb).all() or not np.isfinite(gt_emb).all():
            raise ValueError("nonfinite embeddings are not admitted")
        if pred_emb.size == 0 or gt_emb.size == 0:
            return float("nan")
        return cls._mmd(pred_emb, gt_emb)


def build(**kwargs) -> CMMD:
    return CMMD(**kwargs)
