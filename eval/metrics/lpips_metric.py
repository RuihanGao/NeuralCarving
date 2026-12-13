"""
lpips_metric.py — per-image LPIPS (VGG) of a method render vs the GT render.

Lifted from ``eval/scripts/compute_metrics.py`` (``lpips_full``) so the
prompt-cond suite reports LPIPS-vs-GT on the *same* renders as the other
metrics. Valid here because every method textures the same input mesh ⇒ shared
geometry ⇒ renders align pixel-wise with GT (see the plan's locked decisions).
Lower is better.
"""
from __future__ import annotations

from typing import Optional

import numpy as np


class LPIPSMetric:
    def __init__(self, net: str = "vgg", device: Optional[str] = None):
        self.net = net
        self.device = device
        self._fn = None
        self._dev = None

    def _model(self):
        if self._fn is None:
            import torch
            from lpips import LPIPS

            self._dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            self._fn = LPIPS(net=self.net).eval().to(self._dev)
        return self._fn, self._dev

    def score(self, pred_rgb: np.ndarray, gt_rgb: Optional[np.ndarray] = None,
              prompt: Optional[str] = None) -> float:
        """LPIPS between ``pred_rgb`` and ``gt_rgb`` (both RGB float32 [0,1]).

        ``prompt`` is ignored. Inputs are mapped to [-1, 1] as LPIPS expects.
        """
        if gt_rgb is None:
            raise ValueError("LPIPS requires a paired GT render")
        import torch

        fn, dev = self._model()
        if pred_rgb.shape != gt_rgb.shape:
            import cv2
            pred_rgb = cv2.resize(pred_rgb, (gt_rgb.shape[1], gt_rgb.shape[0]),
                                  interpolation=cv2.INTER_LANCZOS4)
        p = torch.from_numpy(pred_rgb).permute(2, 0, 1).unsqueeze(0).float() * 2 - 1
        g = torch.from_numpy(gt_rgb).permute(2, 0, 1).unsqueeze(0).float() * 2 - 1
        p, g = p.to(dev), g.to(dev)
        with torch.no_grad():
            return float(fn(p, g).item())


def build(**kwargs) -> LPIPSMetric:
    return LPIPSMetric(**kwargs)
