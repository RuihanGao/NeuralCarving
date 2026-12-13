# External native license and notice requirements

Scope: pinned external dependencies acquired directly from their official repositories/package release services. This route downloads and builds locally; it does not distribute a NeuralCarving binary bundle. Preserve the full notices and source headers in the recursive upstream checkouts and downloaded official wheels.

## Use restrictions that public documentation must state

- nvdiffrast v0.4.0 is under NVIDIA Source Code License (1-Way Commercial), not MIT. Section 3.3 limits use to noncommercial research/evaluation without direct or indirect monetary gain, except NVIDIA/affiliates. Sections 2.1 and 3.1 permit distribution under the license with its complete text and all original notices. A direct upstream build is available under these terms; it does not grant general commercial-use rights.
- CuMesh's top-level MIT license does not cover every bundled component. Its pinned cubvh tree includes `LICENSE_NVIDIA`, the NVIDIA instant neural graphics primitives license with a noncommercial research/evaluation limitation, alongside MIT. Preserve both and the file-level notices. Do not market the full runtime as unrestricted MIT/commercial software. The shortest route is users obtaining this exact recursive source tree themselves under its terms.
- NeuralCarving's code/model MIT status is separate. Existing RMBG/DINO model restrictions remain separate as well; this task does not change them.

## Component obligations

| Component | License / required preservation |
| --- | --- |
| CuMesh / FlexGEMM / utils3d | MIT copyright and permission notices, full original text. CuMesh requires the additional subcomponent obligations below. |
| CuMesh bundled xatlas | Jonathan Young MIT notice. |
| cubvh | kiui MIT and NVIDIA license above; retain source header notices. `gpu_memory.h` carries BSD-style 3-clause terms; `pcg32.h` carries Apache-2.0 terms and modification attribution. Preserve these header notices in a future binary distribution notice pack. |
| cubvh Eigen | Pinned `e63d9f6ccb7f6f29f31241b87c542f3f0ab3112b`, not the separate o-voxel Eigen 3.4.0 installation. Primarily MPL-2.0 with Apache/BSD/MINPACK components; preserve all COPYING files and source notices. A future executable distribution must satisfy MPL source availability for covered files; provide corresponding pinned source/access information and license notices. No Eigen modification made here. |
| FlashAttention 2.7.3 | BSD-3-Clause; retain copyright, conditions and disclaimer; no endorsement. Use the official wheel; preserve embedded notices, including bundled components. |
| standalone xatlas 0.0.11 | Markus Worchel MIT plus bundled xatlas notices in official wheel. |
| Triton 3.2.0 / Torch / torchvision and CUDA libraries | Existing supported official package pins; retain package notices if redistributing. CUDA toolkit/runtime remains subject to NVIDIA terms. No toolkit/image redistribution is proposed. |
| moderngl / glcontext / zstandard | Runtime dependencies resolved by official packages in the existing pinned stack; preserve their embedded notices if later mirrored. No substitution of these libraries in this workstream. |
| OpenEXR | Optional data preparation extra, not a required inference-native acquisition blocker. |
| Pillow-SIMD / Mikk / modified o-voxel | Prior validated source-build and notice receipts remain authoritative; not rebuilt here. |
| Blender / OCIO | External optional fresh-preparation/matched-rendering instrument; use official Blender 4.5.1 LTS with bundled OCIO. GPL and bundled third-party licenses apply if redistributed; no redistribution proposed. |

Official pinned license sources:

- https://github.com/NVlabs/nvdiffrast/blob/253ac4fcea7de5f396371124af597e6cc957bfae/LICENSE.txt
- https://github.com/JeffreyXiang/CuMesh/blob/12289e1062f0603f2f0d0771b02e1395d247f26f/LICENSE
- https://github.com/JeffreyXiang/cubvh/blob/ce92267a24ef6ad7d2c8ccbc2ae2c021a6597e70/LICENSE_NVIDIA (use the submodule remote recorded in the acquisition log if upstream redirects)
- https://github.com/JeffreyXiang/FlexGEMM/blob/6dd94a859c26ee8246888502eada3dd8ad85532e/LICENSE
- https://github.com/EasternJournalist/utils3d/blob/9a4eb15e4021b67b12c460c7057d642626897ec8/LICENSE
- https://github.com/Dao-AILab/flash-attention/blob/v2.7.3/LICENSE
- https://pypi.org/project/xatlas/0.0.11/

A future binary bundle requires a separate publication authorization and a completed notice/source-offer pack. Locally built wheels alone are not that pack. Preserve all inherited copyrights; do not replace upstream license text with NeuralCarving MIT.
