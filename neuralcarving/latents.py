"""Sparse latent normalization without changing coordinates or arithmetic order."""


def normalize(latent, stats, inverse=False, *, dtype=None):
    """Normalize channel features; inverse restores decoder-space latents.

    Preserve the runtime default tensor dtype unless the caller explicitly requests
    one. The historical ``pbr_slat_normalization`` key describes normal latents.
    """
    import torch

    options = {} if dtype is None else {"dtype": dtype}
    mean = torch.tensor(stats["mean"], device=latent.device, **options)[None]
    std = torch.tensor(stats["std"], device=latent.device, **options)[None]
    return latent.replace(
        latent.feats * std + mean if inverse else (latent.feats - mean) / std
    )
