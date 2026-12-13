# Artifact acquisition and verification

The verified direct-upstream native acquisition route is documented in [NATIVE_ACQUISITION.md](NATIVE_ACQUISITION.md), with separate [license requirements](NATIVE_LICENSES.md). No private native wheel bundle is required.

The code is available in this release tree. NeuralCarving weights are released separately at
[Ruihan28/NeuralCarving](https://huggingface.co/Ruihan28/NeuralCarving).
Native wheel bundles are not distributed by this release.
Do not interpret a hash as a download URL or a redistribution license. The
[checksum inventory](ARTIFACT_HASHES.md) lists tested model files and bundled
configuration/normalization statistics without private paths.

See [MODEL_ACQUISITION.md](MODEL_ACQUISITION.md) for the owner-selected destination, current availability and loader-compatible local setup.

## Models and data

| Artifact | Tested identity / source | Availability and rights |
| --- | --- | --- |
| Normal DiT | Ordinary combined step 16000; `denoiser_step0016000.pt`; hash in `configs/weights.example.json` | MIT, Copyright (c) 2026 NeuralCarving Authors. Download from `Ruihan28/NeuralCarving`; see MODEL_ACQUISITION.md for the immutable revision and loader setup. |
| Normal VAE decoder | Ordinary V2 combined step 3000; `decoder.safetensors`; hash in weights template | Same delivery status; required for inference. |
| Matching normal VAE encoder | `encoder.safetensors`; SHA256 `1727e15b04588c8358e003d54fcf103dffc9a086233ec53a1118e303d1067675` | Same delivery status; required by editing and normal latent preparation. |
| Architectures and normalizers | `configs/training_config.json`, `selected_normal_vae.json`, `normal_vae.json`, `normal_dit.json` | Included under repository source license. Keep exact mean/std arrays paired with the selected checkpoints. No statistics regeneration needed. |
| TRELLIS.2-4B | [Microsoft model repository](https://huggingface.co/microsoft/TRELLIS.2-4B), revision `af44b45f2e35a493886929c6d786e563ec68364d` | Public upstream, MIT model card. Obtain the inventoried shape/texture encoders, decoders, flows and JSON configurations directly; not bundled here. |
| DINOv3 ViT-L/16 | [Meta model repository](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m), revision `ea8dc2863c51be0a264bab82070e3e8836b02d51` | Gated upstream; accept Meta's DINOv3 license/access terms. No permission to mirror is implied. |
| RMBG-2.0 | [BRIA model repository](https://huggingface.co/briaai/RMBG-2.0), revision `6a88d6a65119856a743be87ec1e6bee6f08e1f93` | Gated/source-available upstream. Model card specifies noncommercial terms and a separate commercial agreement. Acquire directly; do not include in an unrestricted MIT model bundle. The pipeline constructs RMBG even for cached-input inference. |
| Evaluation CLIP | [OpenAI ViT-L/14 weights via timm](https://huggingface.co/timm/vit_large_patch14_clip_224.openai), OpenCLIP 3.3.0; tested snapshot/files in inventory | Public upstream model card identifies MIT; obtain separately. Full-cohort evaluation is untested. |
| VGG/LPIPS | torchvision VGG16 `vgg16-397923af.pth`, LPIPS 0.1.4 VGG calibration; [LPIPS upstream](https://github.com/richzhang/PerceptualSimilarity) | Training/perceptual evaluation dependencies. LPIPS code/calibration is BSD-2-Clause upstream; pretrained backbone rights remain separate. No backbone rehosting is approved here. |
| Auxiliary timm backbone | `tf_efficientnet_b5_ap-9e82fae8.pth`, checksum inventory | Authenticated auxiliary cache used by the model runtime; acquire through the installed timm model provider. No independent redistribution clearance asserted. |
| Example geometry/RGB/camera/masks | User-owned GLB + aligned reference/camera metadata; explicit masks/manifests for applications | No private research fixture or sample GLB is bundled or cleared for redistribution. A redistributable example pack requires owner selection, attribution/license and upload; custom owned inputs are supported now. Training datasets/material pools likewise remain external under their source terms. |

Upstream availability was checked on 2026-12-12; access terms apply independently
of this repository's MIT source license. For each downloaded snapshot verify the
relative filenames and SHA256 values in the inventory. The pinned upstream
texturing configuration lacks the texture encoder registration used by the
validated local model bundle. In a **separate local copy** of that JSON, add
`args.models.tex_slat_encoder = "ckpts/tex_enc_next_dc_f16c32_fp16"` and retain
all other values unchanged. Supply the corresponding inventoried encoder files.
This is the sole parsed difference in the authenticated local configuration;
its serialized hash is also recorded. Do not mutate a shared Hugging Face cache.

Fill local paths into `weights.example.json` and verify each payload before use:

```bash
sha256sum /path/to/denoiser_step0016000.pt /path/to/decoder.safetensors /path/to/encoder.safetensors
```

Compare with the full expected hashes, not filename prefixes. Prepopulate model
caches while authenticated, then use `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`.
Do not publish credentials, gated weights or private regression fixtures.

## Native and preprocessing dependencies

| Component | Source/version and authentication | Availability / redistribution status |
| --- | --- | --- |
| Modified o-voxel | Included `o-voxel/`; 0.0.1; four-file kernel SHA256 `c6d8ed6789aaa6265083f452596c2ad21c7bf601c6f7e5cc2926302c7278434e` | Source included with inherited MIT notice. Build instructions in INSTALL.md; tested CPU and CUDA source builds. Upstream o-voxel is not interchangeable. |
| CuMesh | [Upstream](https://github.com/JeffreyXiang/CuMesh), commit `12289e1062f0603f2f0d0771b02e1395d247f26f`, 0.0.1 | Pinned recursive upstream source build validated. Top-level MIT; bundled cubvh includes NVIDIA noncommercial research/evaluation terms. Preserve all submodule notices; see NATIVE_LICENSES.md. |
| FlexGEMM | [Upstream](https://github.com/JeffreyXiang/FlexGEMM), commit `6dd94a859c26ee8246888502eada3dd8ad85532e`, 1.0.0 | MIT; pinned upstream source build validated. Fresh autotuning is not an exact-reference plan. |
| utils3d | [Upstream](https://github.com/EasternJournalist/utils3d), commit `9a4eb15e4021b67b12c460c7057d642626897ec8`, 0.0.2 | MIT; pinned upstream wheel build validated with identical runtime payloads. Use this commit, not an unrelated similarly named PyPI package. |
| FlashAttention | [Official v2.7.3 release](https://github.com/Dao-AILab/flash-attention/releases/tag/v2.7.3); cu12/torch2.6/C++ ABI FALSE/cp310/linux_x86_64 | Public BSD-3-Clause source/release. Original tested upstream wheel hash `64ba4ed4a8c4c9b79d8a0959ebe3ffd6f7ea707ae222dbebe6a864237ac0e475`; verify the matching release asset, not another ABI. |
| nvdiffrast | [Official v0.4.0 source](https://github.com/NVlabs/nvdiffrast/tree/v0.4.0) | Validated source build at `253ac4fcea7de5f396371124af597e6cc957bfae` replaces the incomplete-provenance supplied binary. NVIDIA Source Code License (1-Way Commercial), not MIT: noncommercial research/evaluation use; preserve full license/notices. See NATIVE_LICENSES.md. |
| Eigen | External 3.4.0 headers | MPL-2.0; not vendored. Supply `EIGEN_INCLUDE_DIR`; preserve upstream notices if distributing headers. |
| CUDA/Torch | CUDA 12.4 / Torch 2.6.0+cu124 / torchvision 0.21.0+cu124, GCC 11.4, C++17, sm86 | Obtain CUDA under NVIDIA terms and Torch from its official cu124 index; not included. The tested base image itself is not a published release artifact. |
| Pillow-SIMD | [PyPI source 9.5.0.post2](https://pypi.org/project/Pillow-SIMD/9.5.0.post2/), source SHA256 `39dfb027bdaa3e35597df9a1c42ea97091f32bc83f25ab9cab0845b3c4bad331` | Public HPND source. Build using `tools/packaging/build_pillow.py`; metadata name only becomes Pillow. Install only this PIL provider. Standard Pillow is not numerically equivalent for the validated preprocessing fixture. |
| Blender / OCIO | Blender 4.5.1 LTS, build `b0a72b245dcf`, bundled OCIO; [official previous versions](https://www.blender.org/download/previous-versions/) | Public Blender distribution under GPL terms; not bundled. Use matching bundled OCIO and explicit `BLENDER_PATH`. No alternative system configuration was validated. |
| MikkTSpace / Three.js | Included source/resources and upstream notices | Mikk zlib-style notice and Three.js MIT notice retained. Mikk wrapper compiles during package build. |

See [NATIVE_ACQUISITION.md](NATIVE_ACQUISITION.md) for exact executable commands and the validated source-build/official-wheel route. Modified o-voxel, Mikk and SIMD retain their existing source-build instructions. No native binary bundle publication is required.
