# Attribution and runtime obligations

The retained TRELLIS.2 implementation is derived from Microsoft TRELLIS.2. Its MIT notice is retained in LICENSE. Preserve that notice in redistributions.

The vendored MikkTSpace source retains its original copyright/license headers. The wrapper and build script preserve the source fingerprint contract. The vendored Three.js runtime retains its MIT license in viewer/vendor/three/LICENSE and its source notices.

DINOv3, upstream pretrained TRELLIS.2 weights, the selected NeuralCarving checkpoints, native runtime packages, and example meshes/images are not included. Their licenses and access conditions remain applicable independently of this repository's source license. The separately released NeuralCarving D16_MS weights use MIT with Copyright (c) 2026 NeuralCarving Authors. No upstream checkpoint redistribution or sample-asset rights clearance is implied. The modified o-voxel source is included under the inherited TRELLIS.2 license; its source build has passed the scoped preprocessing gate. Eigen headers, CUDA, PyTorch, CuMesh and FlexGEMM remain external dependencies with their own licenses. The modified extension has passed the combined fresh-environment source-build gate; pinned external upstream builds and official downloads are now validated as described in docs/NATIVE_ACQUISITION.md. Binary redistribution is separate. See docs/NATIVE_LICENSES.md for complete notice obligations and NVIDIA noncommercial research/evaluation limits affecting nvdiffrast and bundled cubvh; top-level MIT does not override them. See docs/ARTIFACTS.md for model and dependency licenses, including gated DINOv3 and noncommercial RMBG terms.

## Pillow-SIMD installation dependency

The installation helper builds Pillow-SIMD 9.5.0.post2 (Uploadcare's fork of
Pillow) from a SHA256-verified upstream source archive. Pillow/Pillow-SIMD uses
the HPND license carried in that archive and built wheel. The helper changes only
the distribution metadata name to Pillow for dependency compatibility; it does
not change PIL or native numerical sources. This locally built wheel is not an
upstream standard Pillow release. No Pillow source or binary is vendored here.
