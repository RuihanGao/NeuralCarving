#!/usr/bin/env python3
"""
init_normal_diffusion.py — Create an initialization checkpoint for the separate
texture-normal diffusion denoiser by zero-padding the pretrained Trellis-2 texture
denoiser's input_layer from 64 → 96 input channels.

Channel layout expected by `SLatFlowModel.forward`:
  sp.sparse_cat([x, concat_cond], dim=-1)

Pretrained texture diffusion (in_channels=64):
  channels 0–31  : noise (texture latent, 32ch)
  channels 32–63 : shape latent (32ch)

New normal diffusion (in_channels=96):
  channels 0–31  : noise (normal latent, 32ch)          ← copy from 0–31
  channels 32–63 : shape latent (32ch)                   ← copy from 32–63
  channels 64–95 : tex latent (32ch)                     ← NEW, zero-init

Usage:
    python init_normal_diffusion.py \
        --src pretrained/ckpts/slat_flow_imgshape2tex_dit_1_3B_512_bf16.safetensors \
        --out checkpoints/normal_diffusion_init/denoiser.safetensors
"""
import argparse
import os
import torch
from safetensors.torch import load_file, save_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        '--src',
        default='pretrained/microsoft/TRELLIS.2-4B/ckpts/slat_flow_imgshape2tex_dit_1_3B_512_bf16.safetensors',
        help='Pretrained Trellis-2 texture denoiser safetensors (in_channels=64)',
    )
    ap.add_argument(
        '--out',
        default='checkpoints/normal_diffusion_init/denoiser.safetensors',
    )
    ap.add_argument('--src_in_channels', type=int, default=64)
    ap.add_argument('--dst_in_channels', type=int, default=96)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    print(f"Loading source denoiser: {args.src}")
    sd = load_file(args.src)
    print(f"  Total parameters: {len(sd)}")

    key = 'input_layer.weight'
    if key not in sd:
        raise KeyError(f"'{key}' not found in source state dict")

    src_w = sd[key]  # (model_channels, src_in_channels)
    out_ch, in_ch = src_w.shape
    print(f"  input_layer.weight: {tuple(src_w.shape)} dtype={src_w.dtype}")

    if in_ch != args.src_in_channels:
        raise ValueError(
            f"Expected in_channels={args.src_in_channels}, got {in_ch}. "
            f"Pass --src_in_channels to override."
        )
    if args.dst_in_channels < args.src_in_channels:
        raise ValueError(
            f"dst_in_channels ({args.dst_in_channels}) must be >= src ({args.src_in_channels})"
        )

    # Pad the input-side dimension with zeros on the right (higher indices).
    pad_ch = args.dst_in_channels - args.src_in_channels
    zeros = torch.zeros(out_ch, pad_ch, dtype=src_w.dtype, device=src_w.device)
    new_w = torch.cat([src_w, zeros], dim=1)
    sd[key] = new_w
    print(f"  → new input_layer.weight: {tuple(new_w.shape)} "
          f"(copied {args.src_in_channels} ch, zero-padded {pad_ch} new ch)")

    # Also strip `image_type_embeddings` if present (none expected here since the
    # source is the RGB-only model, but keep this robust for future reuse).
    if 'image_type_embeddings' in sd:
        print("  dropping image_type_embeddings (normal diffusion uses num_cond_images=1)")
        del sd['image_type_embeddings']

    save_file(sd, args.out)
    print(f"\nSaved initialization checkpoint to {args.out}")

    # Quick sanity stats
    first64_norm = new_w[:, :args.src_in_channels].norm().item()
    new_norm = new_w[:, args.src_in_channels:].norm().item()
    print(f"  sanity: ||w[:, 0:{args.src_in_channels}]|| = {first64_norm:.4f}, "
          f"||w[:, {args.src_in_channels}:{args.dst_in_channels}]|| = {new_norm:.4f} (should be 0)")


if __name__ == '__main__':
    main()
