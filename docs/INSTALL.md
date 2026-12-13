# Linux/CUDA installation

This packaging pass targets Ubuntu 22.04.4 Linux x86_64, CPython 3.10, Torch 2.6.0+cu124,
Torchvision 0.21.0+cu124 and an NVIDIA RTX A6000 (48 GB, sm86). Other platforms
and GPU architectures are unverified. The fresh Python environment uses an
existing authenticated CUDA 12.4 toolchain image; it does not inherit its Python
site-packages. This is not yet an independently rebuilt operating-system/native
stack. See [INSTALL_VALIDATION.md](INSTALL_VALIDATION.md) for executed checks and limitations.

## Installation contract

| Workflow | Required components |
| --- | --- |
| Core inference | pinned Torch/Torchvision, NumPy/SciPy/pandas, Pillow-SIMD, transformers/Hugging Face/safetensors, timm/kornia, mesh/export dependencies and acquired native dependencies |
| Editing and refinement | same runtime (including xatlas 0.0.11) plus matching normal encoder, explicit prepared application inputs and manifests |
| Fresh preparation and matched rendering | Blender 4.5.1 LTS, bundled OCIO, CUDA device and saved camera metadata |
| Offline visualization | packaged Three.js assets and a WebGL-capable browser; no CDN required |
| Package build | Python build tools, C compiler/libm for Mikk; JPEG/zlib headers for Pillow-SIMD |
| Native source build | CUDA 12.4, compatible C++ compiler, Ninja, authenticated patched sources; Eigen headers for integrated o-voxel |
| Dataset/training/evaluation | installed core plus `.[data,training,evaluation]`; see DATA_AND_TRAINING.md and EVALUATION.md |

## Native prerequisites

Use a CUDA-capable NVIDIA driver, CUDA 12.4 development toolkit (including nvcc),
a C/C++ compiler compatible with CUDA 12.4, Python development headers, Ninja,
and enough temporary disk space. This pass uses GCC 11.4.0. Build Mikk from the
included unchanged sources during wheel construction; a C compiler and libm are
required. Wheels are platform-specific. Do not install a wheel built for another
Python/CUDA/Torch/C++ ABI or GPU target.

The core also requires CuMesh, FlexGEMM, modified o-voxel, nvdiffrast,
FlashAttention and utils3d. Version numbers alone do not authenticate them:

| Component | Authenticated provenance |
| --- | --- |
| CuMesh | JeffreyXiang/CuMesh commit `12289e1062f0603f2f0d0771b02e1395d247f26f` |
| FlexGEMM | JeffreyXiang/FlexGEMM commit `6dd94a859c26ee8246888502eada3dd8ad85532e` |
| utils3d | EasternJournalist/utils3d commit `9a4eb15e4021b67b12c460c7057d642626897ec8` |
| FlashAttention | 2.7.3, CPython 3.10, CUDA 12, Torch 2.6, C++ ABI FALSE |
| nvdiffrast | NVlabs v0.4.0 commit `253ac4fcea7de5f396371124af597e6cc957bfae`, validated upstream build |
| o-voxel | modified 0.0.1, build the included source; upstream is not a substitute |

Follow [NATIVE_ACQUISITION.md](NATIVE_ACQUISITION.md) for the verified direct-upstream route: official checksummed FlashAttention/xatlas wheels and pinned source builds of CuMesh, FlexGEMM, utils3d and nvdiffrast. Those dependencies passed focused GPU/installation checks and an exact prepared-input inference/export replay. No private supplied wheel bundle is required. Read [NATIVE_LICENSES.md](NATIVE_LICENSES.md): nvdiffrast and NVIDIA-licensed cubvh components restrict use to noncommercial research/evaluation. Source-build availability does not grant commercial rights or guarantee byte-identical gradients/fresh autotuning.

The included modified o-voxel CPU/CUDA, Mikk and Pillow-SIMD builds retain their existing validated instructions below. Never substitute upstream o-voxel.

### Build the modified extension

After installing Torch and the external dependencies via NATIVE_ACQUISITION.md, from the
checkout or unpacked source distribution:

```bash
export CUDA_HOME=/usr/local/cuda
export EIGEN_INCLUDE_DIR=/path/to/eigen-3.4.0
export TORCH_CUDA_ARCH_LIST=8.6
export MAX_JOBS=2
python -m pip wheel --no-deps --no-build-isolation ./o-voxel -w native-built
python -m pip install --no-deps --force-reinstall native-built/o_voxel-*.whl
(cd o-voxel/cpu && python setup.py build_ext --inplace)
```

Use GCC 11.4, C++17 and CUDA 12.4 with Torch 2.6.0+cu124. Eigen 3.4.0 headers
are external (MPL-2.0); record their checksum manifest. Source and build resources
are included in the sdist and wheel because runtime fingerprint checks read the
four authenticated source files. Do not remove those resources after installation.
The expected inherited-UV kernel fingerprint is
`c6d8ed6789aaa6265083f452596c2ad21c7bf601c6f7e5cc2926302c7278434e`.
Required bindings include `inherited_uv_kernel_fingerprint`,
`inherited_uv_surface_normals`, `mesh_to_flexible_dual_grid_cpu`, and
`textured_mesh_to_volumetric_attr_cpu`. Source builds preserve these bindings and
numerical algorithms. Native metadata pins CuMesh/FlexGEMM instead of fetching
unpinned Git heads. Build without isolation so pip cannot choose another Torch.

## Install from the source release

Start with Python 3.10 and the prerequisites above. The paths below are supplied
by the user; no model or private fixture is distributed in the Python package.

```bash
python3.10 -m venv /path/to/nc-env
source /path/to/nc-env/bin/activate
python -m pip install --index-url https://pypi.org/simple \
  pip==26.1.2 setuptools==83.0.0 wheel==0.47.0 build==1.5.0
# From a new directory, obtain the source release:
git clone --branch v1.0.0 --single-branch https://github.com/RuihanGao/NeuralCarving.git
cd NeuralCarving
# Run the remaining commands from this checkout.
# libjpeg and zlib development headers are required for Pillow-SIMD.
python -m pip download --index-url https://pypi.org/simple --no-deps \
  --no-binary=:all: --no-build-isolation --dest /path/to/sources Pillow-SIMD==9.5.0.post2
python tools/packaging/build_pillow.py /path/to/sources/Pillow-SIMD-9.5.0.post2.tar.gz \
  --workdir /path/to/new/pillow-build --output /path/to/pillow-wheels
python -m pip install --no-deps /path/to/pillow-wheels/pillow-9.5.0.post2-*.whl
python -m pip install --index-url https://pypi.org/simple \
  --extra-index-url https://download.pytorch.org/whl/cu124 \
  torch==2.6.0+cu124 torchvision==0.21.0+cu124
# Complete docs/NATIVE_ACQUISITION.md now to acquire/build/install external native dependencies.
# Return to this checkout before continuing below.
# Complete its pinned Python build prerequisites, then build/install modified
# o-voxel using the section above, with Eigen 3.4.0.
python -m pip install --index-url https://pypi.org/simple \
  -c requirements/integrated-linux-cu124.txt trimesh==4.12.2 easydict==1.13
python -m build --no-isolation
python -m pip install --index-url https://pypi.org/simple \
  -c requirements/validated-linux-cu124.txt \
  dist/neuralcarving-0.2.0.dev0-cp310-cp310-linux_x86_64.whl \
  pytest==7.4.4 ninja==1.13.0 zstandard==0.25.0 moderngl==5.12.0
# Optional research interfaces (from the checkout or unpacked sdist):
python -m pip install --no-build-isolation -c requirements/integrated-linux-cu124.txt '.[data,training,evaluation]'
python -m pip check
python -m neuralcarving.installation --check
neuralcarving --help
python -m neuralcarving.installation --copy-configs /path/to/new/configs
```

For a source checkout, build with `python -m build --no-isolation`, then install
the resulting wheel. The build produces both a source distribution and a wheel
rebuilt from that source distribution. Neither editable installation nor a source
checkout on PYTHONPATH is required at runtime. Keep the packaged top-level resource
directories (`configs`, `scripts`, `viewer`, `third_party`) in place within the
environment. Use a dedicated environment to avoid namespace collisions.

The public dependency pins describe the tested Python stack; `requirements/validated-linux-cu124.txt` captures transitive versions for this pass. Keep a full
`python -m pip freeze --all` receipt, artifact hashes and native build receipts for
each environment. Native dependencies and model artifacts are separate from pip's
core dependency resolution. Optional dependencies are grouped as data (OpenEXR), training (TensorBoard/LPIPS), and evaluation (LPIPS/OpenCLIP). W&B is optional and is not installed or activated by default. Full-scale training, distributed resume and production preparation remain untested; runnable interfaces and focused contracts are distinct from those campaigns.

## Blender, checkpoints and execution

Use Blender 4.5.1 LTS with its bundled OCIO data. Set `BLENDER_PATH` to that
installation's executable, not an arbitrary system Blender. A zero render exit
status does not prove a valid normal image: check that Raw normal passes are
finite and nonblack. Keep the saved camera, normalization, alpha and coordinate
conventions described in [QUICKSTART.md](QUICKSTART.md).

See [MODEL_ACQUISITION.md](MODEL_ACQUISITION.md) for D16_MS download and local loader setup, and [ARTIFACTS.md](ARTIFACTS.md) for exact acquisition requirements, checksums, availability and licenses. Acquire checkpoints separately under their licenses. Fill `weights.example.json`
with local paths and verify every SHA256 before execution. Its pinned DiT and VAE
hashes must match; similarly named checkpoints are not interchangeable. Editing
also requires the matching encoder (SHA256
`1727e15b04588c8358e003d54fcf103dffc9a086233ec53a1118e303d1067675`).
TRELLIS.2, DINOv3 and background-removal assets must be authenticated separately
and available in the local cache. Access to gated upstream models may require
accepting their license. No automatic checkpoint download is performed by this
installation procedure. Download the public D16_MS bundle using MODEL_ACQUISITION.md;
obtain the upstream dependencies separately under their terms.

For offline execution set `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`, and point
`HF_HOME` and `TORCH_HOME` to the populated caches. Set writable private locations
for `HOME`, `HF_MODULES_CACHE`, `TRITON_CACHE_DIR`, and `TORCH_EXTENSIONS_DIR`.
Run one application per process. Budget a 48 GB GPU for the tested workload,
substantial host RAM for loading checkpoints, and tens of GB of disk for Torch,
CUDA libraries, model weights and build caches. These are planning allowances,
not measured minimum hardware requirements.

## Validation and troubleshooting

Run the quickstart's portable and scientific contract tests, strict checkpoint
loading and an external fixture generation. Installation success is separate from
scientific equivalence. The final stack pins Pillow-SIMD 9.5.0.post2. Standard Pillow 12.2.0 and 9.5.0
both changed 2,942 conditioning tensor values for the measured saved-image fixture;
the rebuilt SIMD release reproduced that input tensor exactly. This observation
is fixture-specific, not a universal rendering guarantee. The compatibility build
changes only the distribution name from Pillow-SIMD to Pillow so Torchvision's
metadata requirement is satisfied without two distributions owning the same PIL
files. The helper verifies source SHA256
`39dfb027bdaa3e35597df9a1c42ea97091f32bc83f25ab9cab0845b3c4bad331`
and records the metadata-only patch and resulting wheel hash. No numerical source
changes are made. Preserve its provenance receipt; this is a locally built SIMD
wheel, not an upstream standard Pillow wheel. Do not add smoothing or
quantization, relax the fixed-input comparisons, or inherit the historical Plate
renderer exception for a new runtime.

- Missing native module or undefined CUDA symbol: verify the exact wheel,
  Torch/CUDA/C++ ABI, GPU architecture and dynamic-library paths. Do not replace
  the modified o-voxel with an unrelated PyPI package.
- Build tries to download Torch again: install authenticated native artifacts
  with `--no-deps`; for approved source builds use the documented build order and
  `--no-build-isolation` after installing Torch and compiler prerequisites.
- Missing Mikk/viewer/Blender resources: rebuild/install the complete wheel.
  Running from an editable checkout can hide missing package data.
- Hugging Face offline failure: populate and authenticate all required snapshots
  before disabling network; do not download replacement weights opportunistically.
- Different sampler output: record the mismatch and input tensor hashes. Keep
  private authenticated FlexGEMM plans for exact replay; fresh autotuning is a
  separate numerical runtime change, not an automatically accepted exception.
