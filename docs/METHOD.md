# Implementation guide

`neuralcarving/prepare_pbr.py` encodes supplied geometry and generates base PBR latents from RGB. `neuralcarving/infer.py` then predicts residual normal latents from shape/PBR latents and a world-space normal reference. Rendered and generated references share this implementation; `generated_reference.py` preserves the explicit generated-reference API and provenance receipt.

The core sequence is:

1. Reconstruct the mesh from complete position/normal/UV corner records (`geometry.py`). Sorted deduplication preserves seams and the historical encoding order.
2. Normalize shape and texture latents using their own channel statistics (`latents.py`). Concatenate their features on identical sparse support.
3. Encode the linear Z-up normal image with the captured image preprocessing and DINOv3. Run the 32-channel normal DiT for 12 Euler steps, seed 42 and guidance 3.
4. Undo normal-latent normalization using the historical configuration key `pbr_slat_normalization`. Decode the normal VAE using the shape decoder's subdivision guidance.
5. Convert the decoded field to a residual using `data_toolkit/method_d_perturbation.py`. Compose it with the geometry normal through the established baker and residual codec; it is not an absolute-normal replacement.
6. Reconstruct textures and export the supplied mesh. Historical core and current application bakers are intentionally distinct implementations with separate regression evidence.

`editing.py` preserves posterior-mean source encoding, majority-membership masks (ties edit), two sampling stages and source restoration outside the edited region. Its statistics explicitly use FP32. `refinement.py` transfers reference appearance to a low mesh and restores its original face-corner positions and authored normals after model-space processing. It retains the established UV fallback and tangent checks.

`trellis2/` retains upstream-compatible model and sparse-module names for checkpoint loading. Native kernels, sampler operation order, dtypes and coordinate conventions are not rewritten for style. `scripts/` contains Blender entry points; reusable method code lives in `neuralcarving/`. `neuralcarving/regression/` contains portable comparisons; authenticated checkpoints and golden fixtures are external.

Run each application in a fresh process: the application dataset component variant is selected before importing its dataset module. This preserves the captured source variants without silently sharing incompatible module state.
