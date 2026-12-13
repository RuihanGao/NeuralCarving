# External native dependency acquisition — supported Linux/CUDA platform

The pinned upstream builds and official downloads below were acquired and tested on the supported platform. Installation checks and one prepared-input inference/export replay passed, with exact latent and exported GLB equality to the validated runtime. This is focused native substitution validation, not independent OS provisioning or a new full scientific regression campaign.

## Exact platform and identities

Ubuntu 22.04 x86_64, CPython 3.10.20, CUDA toolkit 12.4 (`nvcc V12.4.131`), GCC 11.4/C++17, Torch 2.6.0+cu124, torchvision 0.21.0+cu124, Triton 3.2.0, C++11 ABI **FALSE**, RTX A6000 sm86. Existing validated OS image reused read-only; no OS reprovisioning or wider platform claim.

| Dependency | Exact source identity | Acquisition route | Scope |
| --- | --- | --- | --- |
| CuMesh 0.0.1 | JeffreyXiang/CuMesh `12289e1062f0603f2f0d0771b02e1395d247f26f` | Recursive pinned source build | Essential inference/export |
| FlexGEMM 1.0.0 | JeffreyXiang/FlexGEMM `6dd94a859c26ee8246888502eada3dd8ad85532e` | Pinned source build | Essential inference/sparse operators |
| utils3d 0.0.2 | EasternJournalist/utils3d `9a4eb15e4021b67b12c460c7057d642626897ec8` | Pinned pure-Python wheel build; no similarly named PyPI substitution | Essential runtime |
| FlashAttention 2.7.3 | Official Dao-AILab v2.7.3 cu12/torch2.6/ABI FALSE/cp310 Linux wheel | Official release download + SHA256 | Essential selected attention backend |
| nvdiffrast 0.4.0 | NVlabs/nvdiffrast `253ac4fcea7de5f396371124af597e6cc957bfae` (v0.4.0) | Pinned source build, replacing incomplete original binary provenance | Essential rasterization/export/refinement |
| xatlas 0.0.11 | Official PyPI cp310 manylinux2014 x86_64 wheel | Official package + SHA256 | Essential runtime/editing/refinement |
| Triton / moderngl / glcontext / zstandard | 3.2.0 / 5.12.0 / 3.2.0 / 0.25.0 | Existing official pinned package route | Runtime/JIT/IO dependencies, not training-only |

CuMesh recursive submodules: cubvh `ce92267a24ef6ad7d2c8ccbc2ae2c021a6597e70`, Eigen `e63d9f6ccb7f6f29f31241b87c542f3f0ab3112b`. The latter is distinct from o-voxel's external Eigen 3.4.0. Official download hashes and measured local-build hashes are listed in ARTIFACT_HASHES.md. Local-build hashes are receipts, not public binary download identities.

The official FlashAttention wheel SHA256 is `64ba4ed4a8c4c9b79d8a0959ebe3ffd6f7ea707ae222dbebe6a864237ac0e475`. The earlier repackaged wheel hash `2c92c94795199c2de235be435db3b7028e7616018c5f961a1160df83888fe15e` identifies a different archive; distinguish archive identity from unchanged runtime payloads.

The official xatlas wheel SHA256 is `dc1eefc14b69bf9ae4a529809cf9ceca50c45b87f2fff5220a80291b3ff2e3f0`. The old receipt's `0d32949fcbfdc34da0fe5d21a1e4696a73f223ecb7fe2b1ba901d16a7b999fe1` identifies the **extension binary inside it**, verified identical to the installed reference. It is not the wheel hash.

## Terms

Read [NATIVE_LICENSES.md](NATIVE_LICENSES.md). nvdiffrast and the NVIDIA-licensed portion of CuMesh/cubvh impose noncommercial research/evaluation limits. These are valid direct upstream acquisition routes for that use; they are not unrestricted commercial-use dependencies. Keep complete recursive source licenses. No binary upload, mirroring or redistribution is needed for this route or authorized by this workstream.

## Copy-paste procedure

Run within the supported Python 3.10 environment after the existing INSTALL.md Torch/build-tool and Pillow-SIMD steps. Install the existing pinned core Python prerequisites before this block (NumPy/SciPy, einops, filelock and tqdm included). CUDA 12.4 and GCC11 must be on PATH; CUDA driver must support the supported runtime. Build in a **new empty directory** with sufficient disk space. No private wheel path or private Git source is used below.

```bash
set -euo pipefail
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
export CC=gcc
export CXX=g++
export TORCH_CUDA_ARCH_LIST=8.6
export MAX_JOBS=2
python -m pip install --index-url https://pypi.org/simple ninja==1.13.0 triton==3.2.0 moderngl==5.12.0 glcontext==3.2.0 zstandard==0.25.0 numpy==2.2.6 scipy==1.15.3 plyfile==1.1.4 einops==0.8.2 filelock==4.1.0 tqdm==4.67.1
python - <<'PY'
import sys, torch
assert sys.version_info[:2] == (3, 10)
assert torch.__version__ == '2.6.0+cu124'
assert torch.version.cuda == '12.4'
assert not torch._C._GLIBCXX_USE_CXX11_ABI
PY
mkdir native-acquisition
cd native-acquisition
mkdir sources wheels

git clone --no-checkout https://github.com/JeffreyXiang/CuMesh.git sources/CuMesh
git -C sources/CuMesh checkout --detach 12289e1062f0603f2f0d0771b02e1395d247f26f
git -C sources/CuMesh submodule update --init --recursive
git clone --no-checkout https://github.com/JeffreyXiang/FlexGEMM.git sources/FlexGEMM
git -C sources/FlexGEMM checkout --detach 6dd94a859c26ee8246888502eada3dd8ad85532e
git clone --no-checkout https://github.com/EasternJournalist/utils3d.git sources/utils3d
git -C sources/utils3d checkout --detach 9a4eb15e4021b67b12c460c7057d642626897ec8
git clone --no-checkout https://github.com/NVlabs/nvdiffrast.git sources/nvdiffrast
git -C sources/nvdiffrast checkout --detach 253ac4fcea7de5f396371124af597e6cc957bfae

curl --fail --location --output wheels/flash_attn-2.7.3+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl \
 'https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.3/flash_attn-2.7.3+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl'
printf '%s\n' '64ba4ed4a8c4c9b79d8a0959ebe3ffd6f7ea707ae222dbebe6a864237ac0e475  wheels/flash_attn-2.7.3+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl' | sha256sum -c -
python -m pip download --index-url https://pypi.org/simple --only-binary=:all: --no-deps --dest wheels xatlas==0.0.11
printf '%s\n' 'dc1eefc14b69bf9ae4a529809cf9ceca50c45b87f2fff5220a80291b3ff2e3f0  wheels/xatlas-0.0.11-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl' | sha256sum -c -

for dep in nvdiffrast utils3d FlexGEMM CuMesh; do
  python -m pip wheel --no-index --no-deps --no-build-isolation "sources/$dep" -w wheels
done
python -m pip install --no-index --no-deps wheels/*.whl
sha256sum wheels/*.whl > BUILT_SHA256SUMS
```

`--no-index --no-deps --no-build-isolation` prevents dependency replacement during native builds. Do not remove it to work around a missing build prerequisite. The recorded build wheel hashes authenticate our build outputs, not a promise of byte-reproducible wheel archives across directories/timestamps/compilers. Verify pinned source and toolchain first; record your generated wheel hashes.

FlexGEMM's setup script installs its upstream autotuning cache into the build user's home. Keep that behavior and use the same account for installation/runtime, or explicitly set `FLEX_GEMM_AUTOTUNE_CACHE_PATH` to a preserved copy of upstream `autotune_cache.json`. A wheel-only transfer does not run this setup-time action. Fresh autotuning is supported acquisition behavior but is not proof of bitwise scientific replay; do not distribute private reference plans or claim the private exact-replay cache is public.

Return to the NeuralCarving checkout. Continue the already validated INSTALL.md commands: build the **included modified** o-voxel with external Eigen 3.4.0, build/install NeuralCarving including Mikk, then run `python -m pip check`, `python -m neuralcarving.installation --check`, and CLI help. Pillow-SIMD, Mikk and o-voxel build commands/evidence are deliberately reused, not revalidated here. Obtain and configure models separately using MODEL_ACQUISITION.md; native availability does not resolve any remaining model-publication gate.

## Optional components

`.[data]` adds OpenEXR for preparation; `.[training]` adds TensorBoard/LPIPS; `.[evaluation]` adds LPIPS/OpenCLIP. W&B remains opt-in. Blender 4.5.1 LTS with its matching OCIO is needed for fresh preparation/matched rendering, not for the fixed prepared-input native compatibility check. Full training/DDP/resume, new conditioning, VAE studies and wider GPU platforms are outside this task.

## Validation limits

The measured replay used authenticated reference autotuning plans. Fresh tuning does not inherit a bitwise guarantee. A small nvdiffrast fixture showed low-order gradient and filtered-output variation within both the prior and rebuilt binaries; strict gradient equivalence is not claimed. No new scientific tolerance or conditioning/VAE decision is introduced.
