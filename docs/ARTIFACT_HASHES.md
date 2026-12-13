# Tested artifact checksums

Checksums authenticate bytes, not publication availability or redistribution rights.
See [artifact acquisition](ARTIFACTS.md).

```json
{
  "note": "Checksums identify tested bytes, not availability or permission to redistribute. See ARTIFACTS.md. No checkpoint payloads included.",
  "neuralcarving": [
    {
      "file": "denoiser_step0016000.pt",
      "sha256": "f55dae05d06f2a046d44b9a55ba211f06f06d35d12d9082e3ed4db898d047368",
      "availability": "https://huggingface.co/Ruihan28/NeuralCarving; see MODEL_ACQUISITION.md"
    },
    {
      "file": "decoder.safetensors",
      "sha256": "c6af1f6cdbccb9432e0a10b25198a969f211566c44862e6f19dd1af4859cc856",
      "availability": "https://huggingface.co/Ruihan28/NeuralCarving; see MODEL_ACQUISITION.md"
    },
    {
      "file": "encoder.safetensors",
      "sha256": "1727e15b04588c8358e003d54fcf103dffc9a086233ec53a1118e303d1067675",
      "availability": "https://huggingface.co/Ruihan28/NeuralCarving; editing/data encoding"
    }
  ],
  "bundled_configs_and_normalizers": {
    "normal_vae.json": "f01558b89c11b0813c360fee325eeb3e193e24a7aa722ff24b0a246d30a68a18",
    "normal_dit.json": "c8d10aa18c0015d3a6f3f31aab6fdf504c03fa2455cfd397b39b37942b466d2d",
    "selected_normal_vae.json": "5032147e59593f6ad8e9895cdd930bb3807881645c84f34220206061c22d9eec",
    "training_config.json": "106d247f6cff5b0228a885d712c7b57cb4951c4712b3b4ca88dc0a3c7fcca604"
  },
  "upstream_tested_files": [
    {
      "repository": "microsoft/TRELLIS.2-4B",
      "revision": "af44b45f2e35a493886929c6d786e563ec68364d",
      "file": "ckpts/shape_dec_next_dc_f16c32_fp16.json",
      "sha256": "5f1b856dffce79466fb18f5f0eefc08f08c673b24b3c05b20359c0b6d318a209"
    },
    {
      "repository": "microsoft/TRELLIS.2-4B",
      "revision": "af44b45f2e35a493886929c6d786e563ec68364d",
      "file": "ckpts/shape_dec_next_dc_f16c32_fp16.safetensors",
      "sha256": "e3b718d3e43e4f8780e9a24ac6fff231811a67e3b058e336e10fe654c911d581"
    },
    {
      "repository": "microsoft/TRELLIS.2-4B",
      "revision": "af44b45f2e35a493886929c6d786e563ec68364d",
      "file": "ckpts/shape_enc_next_dc_f16c32_fp16.json",
      "sha256": "5a960a5c419d70f8d4a7a6b6e52ae689cd948c88bd7ed92346adfbf82cd12007"
    },
    {
      "repository": "microsoft/TRELLIS.2-4B",
      "revision": "af44b45f2e35a493886929c6d786e563ec68364d",
      "file": "ckpts/shape_enc_next_dc_f16c32_fp16.safetensors",
      "sha256": "f37c5ff5b983b68e9946060000f09bc131f3e84318a2c8b7430a81e4b4636c41"
    },
    {
      "repository": "microsoft/TRELLIS.2-4B",
      "revision": "af44b45f2e35a493886929c6d786e563ec68364d",
      "file": "ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16.json",
      "sha256": "31f4fdad9974930e5e9324ac9dfb6ef7de6b30cea51854ba515ef827a8d353b2"
    },
    {
      "repository": "microsoft/TRELLIS.2-4B",
      "revision": "af44b45f2e35a493886929c6d786e563ec68364d",
      "file": "ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16.safetensors",
      "sha256": "580401269059a339b8318ab9ced459a13ba63391721c83a6c383198c29e77686"
    },
    {
      "repository": "microsoft/TRELLIS.2-4B",
      "revision": "af44b45f2e35a493886929c6d786e563ec68364d",
      "file": "ckpts/slat_flow_imgshape2tex_dit_1_3B_512_bf16.json",
      "sha256": "3093796257a62f838d2e5578ac4580ca3b7d88d10b87d348065d3fdfcc4c2077"
    },
    {
      "repository": "microsoft/TRELLIS.2-4B",
      "revision": "af44b45f2e35a493886929c6d786e563ec68364d",
      "file": "ckpts/slat_flow_imgshape2tex_dit_1_3B_512_bf16.safetensors",
      "sha256": "8371aa1c5d13be79dcd5ddfd2cf3835e902e204dc34427169a1c702828e1a94d"
    },
    {
      "repository": "microsoft/TRELLIS.2-4B",
      "revision": "af44b45f2e35a493886929c6d786e563ec68364d",
      "file": "ckpts/tex_dec_next_dc_f16c32_fp16.json",
      "sha256": "22074e4ab5b28e2b72d33a3fe61bf416134b89e12d0fc5c729f37da75da0c4d1"
    },
    {
      "repository": "microsoft/TRELLIS.2-4B",
      "revision": "af44b45f2e35a493886929c6d786e563ec68364d",
      "file": "ckpts/tex_dec_next_dc_f16c32_fp16.safetensors",
      "sha256": "97ea69addea2ecd9312910f5f548234665eef51c088386180b7cd5b258645e3c"
    },
    {
      "repository": "microsoft/TRELLIS.2-4B",
      "revision": "af44b45f2e35a493886929c6d786e563ec68364d",
      "file": "ckpts/tex_enc_next_dc_f16c32_fp16.json",
      "sha256": "22d78e219c9df19b00f7f97db5889bafdf18ee57fedf853cd888e5afbfa0ad6c"
    },
    {
      "repository": "microsoft/TRELLIS.2-4B",
      "revision": "af44b45f2e35a493886929c6d786e563ec68364d",
      "file": "ckpts/tex_enc_next_dc_f16c32_fp16.safetensors",
      "sha256": "dd109f75f84b90fa411554ed6b0e4a87f430841163156fc0ebda2ebdc4752493"
    },
    {
      "repository": "microsoft/TRELLIS.2-4B",
      "revision": "af44b45f2e35a493886929c6d786e563ec68364d",
      "file": "texturing_pipeline.json",
      "sha256": "64009974a391fe9c948b2943fd2846dc4526bc569c1d56dafb8f9e5c181fcac3"
    },
    {
      "repository": "facebook/dinov3-vitl16-pretrain-lvd1689m",
      "revision": "ea8dc2863c51be0a264bab82070e3e8836b02d51",
      "file": "config.json",
      "sha256": "135ecd23e34a70b6fbed8b083fdecb319b7e3a54e3d849258bbe4ddcf1783bb5"
    },
    {
      "repository": "facebook/dinov3-vitl16-pretrain-lvd1689m",
      "revision": "ea8dc2863c51be0a264bab82070e3e8836b02d51",
      "file": "model.safetensors",
      "sha256": "dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179"
    },
    {
      "repository": "briaai/RMBG-2.0",
      "revision": "6a88d6a65119856a743be87ec1e6bee6f08e1f93",
      "file": "model.safetensors",
      "sha256": "566ed80c3d95f87ada6864d4cbe2290a1c5eb1c7bb0b123e984f60f76b02c3a7"
    },
    {
      "repository": "briaai/RMBG-2.0",
      "revision": "6a88d6a65119856a743be87ec1e6bee6f08e1f93",
      "file": "birefnet.py",
      "sha256": "e499d75224b8819e985e68fb78b7a8e8c99316840474e74e16b5529f03ca2860"
    },
    {
      "repository": "briaai/RMBG-2.0",
      "revision": "6a88d6a65119856a743be87ec1e6bee6f08e1f93",
      "file": "config.json",
      "sha256": "c97ea21569daf66b205491a4635147dd3bc42c7c168b89d7d75b53f67ef548ae"
    },
    {
      "repository": "briaai/RMBG-2.0",
      "revision": "6a88d6a65119856a743be87ec1e6bee6f08e1f93",
      "file": "BiRefNet_config.py",
      "sha256": "e7b8c2a74f6cea6a59553d517f71d47f2c1d90e670a13416af17c25fe2f3dc52"
    },
    {
      "repository": "timm/vit_large_patch14_clip_224.openai",
      "revision": "18d0535469bb561bf468d76c1d73aa35156c922b",
      "file": "open_clip_model.safetensors",
      "sha256": "9ce2e8a8ebfff3793d7d375ad6d3c35cb9aebf3de7ace0fc7308accab7cd207e"
    }
  ],
  "auxiliary_pretrained": [
    {
      "file": "vgg16-397923af.pth",
      "sha256": "397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0",
      "availability": "external torchvision/timm pretrained cache; do not rehost without applicable rights"
    },
    {
      "file": "tf_efficientnet_b5_ap-9e82fae8.pth",
      "sha256": "9e82fae840d76e8d3d64d363b3dca7678a597e1d086b9affdb78eb3f38a3da16",
      "availability": "external torchvision/timm pretrained cache; do not rehost without applicable rights"
    }
  ],
  "local_pipeline_config": {
    "sha256": "20be2b60770572f10fa1ad6de62107d545615c13f8e45ff64c5124c75a5ec2af",
    "difference_from_upstream": "args.models.tex_slat_encoder = ckpts/tex_enc_next_dc_f16c32_fp16; all other parsed values equal"
  }
}
```

## External native artifact receipts

Official FlashAttention and xatlas artifacts are direct public downloads. Other hashes identify local builds from the pinned sources in NATIVE_ACQUISITION.md, not hosted wheels or a byte-reproducibility promise.

| Artifact | SHA256 |
| --- | --- |
| `cumesh-0.0.1-cp310-cp310-linux_x86_64.whl` | `10fb92aad3ed6bff7f6f058b2f02091b06e5bf9ffbd0be0da08ad074bd2030e3` |
| `flash_attn-2.7.3+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl` | `64ba4ed4a8c4c9b79d8a0959ebe3ffd6f7ea707ae222dbebe6a864237ac0e475` |
| `flex_gemm-1.0.0-cp310-cp310-linux_x86_64.whl` | `7c939ddccb6f82de37b0439b97607132852cffeb98cf2eea5ce26dd6c9bb8b2c` |
| `nvdiffrast-0.4.0-cp310-cp310-linux_x86_64.whl` | `0a024d1a0d9572e6da1499a823308e25f98a537314a724737d09ed54ac6830ae` |
| `utils3d-0.0.2-py3-none-any.whl` | `487435f68d4a924efc51637bd0821f5d482bc92836a2ffd0fc926f8b9ae0e593` |
| `xatlas-0.0.11-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl` | `dc1eefc14b69bf9ae4a529809cf9ceca50c45b87f2fff5220a80291b3ff2e3f0` |
