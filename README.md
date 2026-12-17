# NeuralCarving

***Controllable Normal Texture Generation for 3D Assets***<br>
[Ruihan Gao](https://ruihangao.github.io/)<sup>1</sup>,
[Peiye Zhuang](https://payeah.net/)<sup>2</sup>,
[Jun-Yan Zhu](https://www.cs.cmu.edu/~junyanz/)<sup>1</sup>,
[Tinghui Zhou](https://tinghuiz.github.io/)<sup>2</sup>,
[Kangle Deng](https://dunbar12138.github.io/)<sup>2</sup><br>
<sup>1</sup> Carnegie Mellon University · <sup>2</sup> Roblox

![arXiv coming soon](https://img.shields.io/badge/arXiv-coming%20soon-b5212f?logo=arxiv)
[![Project page](https://img.shields.io/badge/Website-Project%20Page-0369a1?logo=googlechrome&logoColor=white)](https://ruihangao.github.io/NeuralCarving/)
[![Pretrained model](https://img.shields.io/badge/Model-D16__MS-8b5cf6?logo=huggingface)](https://huggingface.co/Ruihan28/NeuralCarving)
[![Dataset](https://img.shields.io/badge/Dataset-Carvingverse-15803d?logo=huggingface)](https://huggingface.co/datasets/Ruihan28/Carvingverse)

**NeuralCarving** adds fine surface detail to an existing 3D mesh without changing its geometry.
Control the pattern of scales on a fish, change just the weave of a lampshade, or give the same car three different finishes.

[![NeuralCarving generates fish scales from RGB and normal references, edits the shade and base of a lamp independently, and gives one car mesh three surface patterns.](assets/teaser.png)](https://ruihangao.github.io/NeuralCarving/#generation)

**What NeuralCarving adds.** Our normal VAE encodes fine surface detail as a residual relative to the mesh normals.
[Microsoft TRELLIS.2](https://github.com/microsoft/TRELLIS.2) encodes the mesh shape and generates base materials from RGB.
Our diffusion transformer uses both, together with a world-space normal image, to predict the residual.
We bake the result into a tangent-space normal map.

[Quickstart](#quickstart) · [Usage](#usage) · [Development](#development) · [Our code](#where-to-find-our-code) · [Credits](#credits-and-licensing)

## Quickstart

**In your browser**, [rotate the fish](https://ruihangao.github.io/NeuralCarving/#generation) and toggle **Normal map** to see how the scales catch the light.
Then [compare three finishes](https://ruihangao.github.io/NeuralCarving/#patches) on the same car.

### Generate a textured GLB locally

1. [Install NeuralCarving on Linux with CUDA](docs/INSTALL.md) and set `BLENDER_PATH` to Blender 4.5.1 LTS.
2. [Download D16_MS and prepare the model directory](docs/MODEL_ACQUISITION.md). Follow the [upstream setup](docs/ARTIFACTS.md#models-and-data) for TRELLIS.2-4B and the gated DINOv3 and RMBG-2.0 models.
3. Copy [generate.example.json](configs/generate.example.json) to `generate.json`. Set `workdir` to the model directory and fill in the model paths, [input directory and asset ID](#usage).
4. Run the command below for a new asset. Blender renders the normal reference from the saved camera.

```bash
neuralcarving generate --config generate.json --prepare
```

Open `<workdir>/assets/<uid>/public.glb` in a glTF viewer or compare it with the original mesh in the [offline inspector](docs/QUICKSTART.md#validation-and-offline-viewing).

## Usage

**The released CLI starts from reference images.** In the teaser, an external image generator turns the text prompt and sample patch into aligned RGB and normal images.

### Input files

For `uid` set to `fish`, use this [layout](docs/QUICKSTART.md#generation) under the directory specified by `inputs`.

```text
selection.json          # {"assets": [{"uid": "fish"}]}
inputs/fish/
├── gt.glb              # Your mesh
├── color.png           # Aligned 1024 × 1024 RGBA reference
└── transforms.json     # Saved scale, offset, and camera parameters
```

The [Blender script](scripts/prepare_geometry.py) reads `scale`, `offset`, and the first frame’s `transform_matrix` and `camera_angle_x` from `transforms.json`.

### Use an external normal reference

Place `generated_normal_reference.png` and `frontend_conversion.json` in a [prepared asset directory](docs/QUICKSTART.md#generation).
Use linear, world-space normals in Blender’s Z-up frame aligned to the RGB camera.
Choose a separate directory for each variant. Inference skips assets marked complete in `result.json`.

```bash
neuralcarving generate --config generate.json --reference generated
```

### Edit or refine a mesh

Fill in the [application inputs](docs/QUICKSTART.md#applications) and run each command in a separate process.

| Task | Command | Template and inputs |
| --- | --- | --- |
| Edit a part | `neuralcarving edit --config edit.json` | [Edit config](configs/edit.example.json), prepared atlas, mask, references, and VAE encoder |
| Refine a low-poly mesh | `neuralcarving refine --config refine.json` | [Refinement config](configs/refine.example.json) and a manifest pairing geometry, references, and model files |

## Development

**Tested environment** · Ubuntu 22.04 (x86_64), Python 3.10, PyTorch 2.6, CUDA 12.4, RTX A6000 (48 GB).

```bash
git clone https://github.com/RuihanGao/NeuralCarving.git
cd NeuralCarving
python3.10 -m venv ../nc-env
source ../nc-env/bin/activate
```

Follow the [source installation guide](docs/INSTALL.md#install-from-the-source-release), skipping the clone and environment creation steps you just completed.
Install the [native dependencies](docs/NATIVE_ACQUISITION.md) before building [our modified o-voxel](docs/INSTALL.md#build-the-modified-extension).
Then check your installation from the repository root.

```bash
python -m pip check
python -m pytest -q tests/test_cli.py
neuralcarving --help
```

For [data preparation and training](docs/DATA_AND_TRAINING.md) or [evaluation](docs/EVALUATION.md), install the corresponding extras in the guide.
Verify model files against the [published checksums](docs/ARTIFACT_HASHES.md).

### Where to find our code

| NeuralCarving component | Implementation |
| --- | --- |
| Residual normals and texture generation | [Residual representation](data_toolkit/ws_perturbation.py) · [Inference](neuralcarving/infer.py) · [Texture baking](data_toolkit/mesh_voxel_bake.py) |
| Normal model training | [Normal VAE](trellis2/trainers/vae/normal_vae_v2.py) · [Normal DiT](trellis2/trainers/flow_matching/normal_dit_v2.py) · [Training entry points](neuralcarving/training/) |
| Applications | [Part editing](neuralcarving/editing.py) · [Low-poly refinement](neuralcarving/refinement.py) |
| Carvingverse | [Dataset](https://huggingface.co/datasets/Ruihan28/Carvingverse) · [Data preparation](neuralcarving/data/) |

See the [method guide](docs/METHOD.md) for the full path from reference images to a textured mesh.

## Credits and licensing

We thank the following projects. We include their source directly, so no Git submodules are required.

| Upstream project | Included code and adaptations |
| --- | --- |
| [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) by Microsoft | [trellis2/](trellis2/) adapts the sparse modules, model architectures, samplers, and RGB-to-PBR pipeline. The normal VAE and DiT trainers in this directory are ours. |
| [o-voxel](https://github.com/microsoft/TRELLIS.2/tree/main/o-voxel) by Jianfeng Xiang (TRELLIS.2) | Our [modified extension](o-voxel/) samples surface normals using the original UVs and face-corner normals. Build the included version. |
| [MikkTSpace](https://github.com/mmikk/MikkTSpace) by Morten S. Mikkelsen | The [reference C implementation](third_party/mikktspace/) computes tangent frames through [our wrapper](third_party/mikktspace/mikk_wrapper.c). |
| [Three.js](https://github.com/mrdoob/three.js) | The [bundled runtime](viewer/vendor/three/) powers the offline mesh inspector. |

NeuralCarving code and D16_MS weights use the [MIT license](LICENSE). Upstream models, datasets, and dependencies have separate terms.
**The tested runtime includes noncommercial research and evaluation restrictions** from nvdiffrast and CuMesh’s bundled cubvh.
See [native licenses](docs/NATIVE_LICENSES.md) and [third-party notices](THIRD_PARTY_NOTICES.md).

<details>
<summary>v1.0.0 validation and known limitations</summary>

Fixed-input generation, editing, and refinement matched the reference outputs. One fresh render (Plate) failed exact comparison and was accepted as a case-specific renderer variation.
VAE forward validation covers the tested fixture only. Gradient equivalence remains provisional.
Full training, distributed training, resume, full dataset regeneration, and full-cohort evaluation remain untested in this release.

See [installation validation](docs/INSTALL_VALIDATION.md), [integration status](docs/INTEGRATION_STATUS.md), [regression criteria](docs/REGRESSION_GATES.md), and the [release checklist](docs/RELEASE_CHECKLIST.md).

</details>
