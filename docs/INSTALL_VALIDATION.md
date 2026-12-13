# Combined installation validation — 2026-12-12

Tested platform: Ubuntu 22.04.4 x86_64, Python 3.10.20, GCC 11.4, CUDA 12.4,
Torch 2.6.0+cu124, torchvision 0.21.0+cu124, RTX A6000 (sm86), Blender 4.5.1 LTS.
A fresh venv without system site-packages used the authenticated CUDA development
image. Neither original implementation tree was mounted. Only selected read-only
data files/model caches were supplied. Runtime imports resolve to installed packages.

| Executed installed check | Outcome |
| --- | --- |
| Wheel built from sdist; package content audit | PASS; native build sources, configs, JSON policies, Blender/viewer resources and notices included |
| Modified o-voxel CUDA + CPU source builds | PASS; C++17/Eigen 3.4.0; inherited UV/surface-normal/fingerprint bindings preserved |
| CPU native contracts | 4 PASS |
| CUDA preprocessing against authenticated reference | All retained arrays exact |
| Dataset/assembly/latent/camera contracts | 52 PASS |
| Evaluation contracts including real CLIP and OHVR fixture | 96 PASS, no skips |
| Portable/integration tests (includes original 7) | 35 PASS |
| Core scientific contracts | 40 PASS |
| Strict DiT/VAE decoder/encoder loading | PASS |
| Fixed saved-input inference, editing, refinement | Exact latents and expected GLB hashes PASS |
| Installed training/data/evaluation interfaces | CLI and import checks PASS; no optimizer created |
| OPAQUE export and offline viewer | PASS; four pairs, all 15 display modes, no network requests |
| Dependency consistency | pip check PASS; one Pillow distribution owns PIL |
| Original sealed baseline | Checksums unchanged |

The first installed attempt exposed omitted native source resources, two
checkout-relative test paths and a missing OpenCLIP extra. Packaging/path lookup
was corrected without changing numerical algorithms or test assertions. A test
command incorrectly used `python -m neuralcarving`; the documented
`neuralcarving` entrypoint and `python -m neuralcarving.cli` both work.
All earlier failures remain preserved privately.

Pillow-SIMD 9.5.0.post2 remains mandatory for authenticated preprocessing.
Standard Pillow changed 2,942 saved-image tensor values in the earlier installation
pass. The SHA-verified SIMD build restored exact inputs. Its distribution name is
changed to Pillow only for metadata compatibility; there are no overlapping PIL
installations. Research imports can repeat site-packages in sys.path; duplicate
metadata enumeration is not a second distribution. A fresh-process metadata
check confirms a single installed dist-info directory.

The earlier fresh-install Plate exact comparison remains FAIL and its new-runtime
adjudication is owner-approved ACCEPTED_RENDERER_VARIATION for this named Plate/Pillow-SIMD fixture and runtime only. Its entire latent archive, mesh archive
and exported GLB are byte-identical to the separately investigated Plate failure.
The corresponding decoded-field and appearance measurements therefore apply to
these exact bytes. No universal tolerance, golden update or automatic historical
exception is introduced. Gate A remains exact.

The native/data workstream's unchanged DiT fixed-input backward evidence is reused.
The owner approved its fixture-scoped VAE forward criterion and accepted
provisional backward equivalence as a P1 limitation on 2026-12-12.
This installation does not establish full training-trajectory equivalence.

Mikk, Pillow-SIMD and the modified o-voxel were built from source. Unchanged
CuMesh/FlexGEMM/nvdiffrast/FlashAttention/utils3d were supplied with authenticated
receipts; their independent rebuild is not claimed. OpenEXR 3.3.3 is an installed
optional dependency, not an original-runtime equivalence claim. Full training,
optimizer updates, multi-GPU/resume, production preparation and paper-cohort
rescoring were not run. This original installation used supplied native artifacts;
the subsequent direct-acquisition validation below supersedes that limitation.
D16_MS acquisition is documented in MODEL_ACQUISITION.md. See INSTALL.md and the data/training/evaluation
guides for the executable interfaces and required external inputs.

## Subsequent external-native acquisition validation

The direct-upstream route in NATIVE_ACQUISITION.md supersedes the acquisition limitation above: pinned CuMesh/FlexGEMM/utils3d/nvdiffrast source builds and official FlashAttention/xatlas downloads passed focused checks on the same supported platform. One prepared-input inference/export replay reproduced sampler probes, all latent roles and GLB bytes exactly. Reference autotuning plans were used to isolate binary changes; fresh tuning and strict gradient equivalence are not guaranteed. Small rasterization controls measured low-order gradient/output variation within both binaries. Original broad regression evidence is retained; no new full scientific/OS/training campaign is claimed. The upstream native licenses remain separate, including noncommercial research/evaluation terms described in NATIVE_LICENSES.md.
