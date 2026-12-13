# NeuralCarving

**Controllable Normal Texture Generation for 3D Assets**

Ruihan Gao¹, Peiye Zhuang², Jun-Yan Zhu¹, Tinghui Zhou², Kangle Deng²

¹ Carnegie Mellon University · ² Roblox

NeuralCarving generates controllable normal textures that add fine surface detail to existing 3D assets while preserving their geometry.

[Project webpage](https://ruihangao.github.io/NeuralCarving/) · [Pretrained model](https://huggingface.co/Ruihan28/NeuralCarving)

## Start here

The integrated implementation contains core inference, preprocessing, dataset
preparation, normal VAE/DiT training and evaluation. The tested platform is Linux
x86_64, Python 3.10, Torch 2.6/CUDA 12.4 and RTX A6000. The pretrained [D16_MS model](https://huggingface.co/Ruihan28/NeuralCarving) is
available separately. Native dependencies use verified official downloads and
pinned source builds; no private wheel bundle is required.

| Task | Guide |
| --- | --- |
| Install and build native dependencies | [Linux/CUDA installation](docs/INSTALL.md) |
| Obtain checkpoints, normalizers and upstream models | [D16_MS download and loader setup](docs/MODEL_ACQUISITION.md) · [Artifact acquisition, availability and licenses](docs/ARTIFACTS.md) · [SHA256 inventory](docs/ARTIFACT_HASHES.md) |
| Generate on custom geometry | [Quickstart: generation](docs/QUICKSTART.md#generation) |
| Edit parts or refine a low-poly mesh | [Quickstart: applications](docs/QUICKSTART.md#applications) |
| Prepare datasets, preprocess and encode latents | [Data and training](docs/DATA_AND_TRAINING.md) |
| Train the normal VAE or normal DiT | [Training launch and input contracts](docs/DATA_AND_TRAINING.md) |
| Evaluate generated assets | [Evaluation interfaces](docs/EVALUATION.md) |
| Inspect GLBs offline | [Viewer](docs/QUICKSTART.md#validation-and-offline-viewing) |
| Understand supported scope and limitations | [Installation validation](docs/INSTALL_VALIDATION.md) · [Integration status](docs/INTEGRATION_STATUS.md) · [Release checklist](docs/RELEASE_CHECKLIST.md) |

`v1.0.0` includes the integrated implementation and pretrained D16_MS bundle. Exact
fixed-input core equivalence remains strict under the [two regression gates](docs/REGRESSION_GATES.md).
The owner approved fixture-scoped VAE forward equivalence and accepted provisional
backward equivalence as P1; strict gradient or long-run training equivalence is
not claimed. The named Plate fresh-render comparison remains FAIL with separate
ACCEPTED_RENDERER_VARIATION adjudication. Future cases do not inherit it.

NeuralCarving code and model weights are MIT-licensed, with Copyright (c) 2026
NeuralCarving Authors. Existing Microsoft and third-party notices are preserved.
The complete tested runtime has separate dependency licenses: nvdiffrast and
CuMesh's cubvh include noncommercial research/evaluation restrictions. This is
not an unrestricted commercial deployment configuration; see
[native license requirements](docs/NATIVE_LICENSES.md) and
[third-party notices](THIRD_PARTY_NOTICES.md).

Full training, distributed training, resume, production regeneration and
full-cohort evaluation remain untested for this release. See the linked validation
reports for the exact supported scope.
