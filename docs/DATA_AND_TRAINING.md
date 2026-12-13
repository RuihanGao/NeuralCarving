# Data preparation and training

The release contains the final triplanar assembly, inherited corner-normal preprocessing,
residual normal VAE, and shape/PBR-conditioned normal DiT implementations. Checkpoints,
frozen membership lists, material reviews, datasets and regression fixtures are external.
Use your licensed inputs and their authenticated manifests. No command downloads a dataset.

## Native build

The validated build uses Linux x86_64, Python 3.10, Torch 2.6.0+cu124, CUDA 12.4,
C++17 and an RTX A6000 (`sm_86`). Install the matching authenticated FlexGEMM,
CuMesh, nvdiffrast and FlashAttention dependencies first. Supply Eigen 3 headers:

```bash
EIGEN_INCLUDE_DIR=/path/to/eigen TORCH_CUDA_ARCH_LIST=8.6 MAX_JOBS=2 \
  python -m pip install --no-deps --no-build-isolation ./o-voxel
```

Do not substitute upstream o-voxel. The wrapper and core pipeline must be installed
together: strict conversion receives `neuralcarving.data.native_adapter` explicitly.
The native four-file fingerprint is
`c6d8ed6789aaa6265083f452596c2ad21c7bf601c6f7e5cc2926302c7278434e`.
`inherited_uv_kernel_fingerprint()` exposes it. Build products belong outside Git.
The full package imports CUDA-dependent postprocessing; expose a GPU at runtime.
For bounded CPU conversion fixtures, build `o-voxel/cpu/setup.py` with explicit
`--build-temp` and `--build-lib`, then set `INHERITED_UV_CPU_BUILD` to that library directory.

Use Blender 4.5.1 LTS with its bundled OCIO via `BLENDER_PATH`. Preserve linear normal
interpretation, authored corner normals, UV transforms and historical tangent conventions.
Do not apply a new frame conversion or reinterpret normals as sRGB color.

## Data stages

1. Geometry scoring: `python -m neuralcarving.data.geometry --pairs_csv pairs.csv
   --out_csv decisions.csv`. CSV input columns are `sha,src_glb,rec_glb`. Supply the
   frozen thresholds and explicit `--keep_shas` overrides for your cohort. This scores
   reconstruction fidelity and preserves rejection reasons even for a keep override;
   it never deletes source meshes. It does not create the authoritative final ID list.
2. Material curation: `data_toolkit.synthetic.material_nus_population` and
   `material_nus_selection` retain the numerical NUS rule, validity exclusions and
   manual review precedence. Their `--help` describes explicit score/table/review inputs.
   Keep the decision table, rule/config hashes and immutable final IDs together.
3. Assignments: `python -m neuralcarving.data.cli assign --input contract.json
   --output new_assignments`. The contract contains `assets` (UID plus `parts`, each
   with `part_file`) and a list of material IDs in `materials`. The original balanced
   cyclic assignment uses seed 20260929. Freeze assignments once; failures do not redraw.
4. Assembly: `python -m neuralcarving.data.cli assemble --input assignment.json
   --output new_asset`. `arguments` contains the exact `assemble_one` keyword inputs:
   UID, variant index, PartVerse root, assigned material records, expected source parts,
   source/material hashes, triplanar policy, reviewed render evidence and geometry
   rejection ledger. Only `xatlas_triplanar_baked` is exposed by this entrypoint.
   Candidate builds do not imply production admission. Missing review, stale evidence,
   invalid geometry or changed material identity fails closed with preserved receipts.
5. Sparse preparation from a trusted authenticated Blender corner dump:

```bash
python -m neuralcarving.data.preprocess --dump corner_dump.pickle \
  --sha256 EXPECTED_SHA256 --output new_sparse_sample
```

This writes sorted sparse coordinates, six-channel residual features, geometry and a
native/codec receipt. Resolution is 1024, AABB ±0.5, mip offset 0. Residual channels are
0:3, zero padding 3:5 and alpha 5. Preserve coordinate order and byte codec; do not
renormalize residual vectors. Hash checking does not make an untrusted pickle safe.

6. Prepare VAE caches from existing admitted VXZ/dump artifacts using
   `python -m neuralcarving.data.cache --contract adopted.json --output new_cache`.
   The contract supplies `curation_root` and `manifest`, `adoption`, `split` records
   with `path`/`sha256`; optional `max_active_voxels` freezes VAE resource eligibility.
   All six original admission stages and artifact hashes are checked before cache
   construction. The supplied split is retained; no scheduler receipt or new split draw
   is required. Combine prepared caches with `neuralcarving.data.cli combine`. The JSON contract
   has `canonical_split` and `parents`; each parent supplies `namespace`, `prepared`,
   `split`, `index` and `curation_root`. It retains the original geometry partition
   across material namespaces, original receipts and external cache paths. Existing
   eligibility manifests remain authoritative; no sample substitution is allowed.
7. Latents: `python -m tools.train.prepare_method_d_synthetic encode --root DATA
   --models LOCAL_MODELS --normal-vae-selection selected_normal_vae.json`. Supply the
   frozen input/assignment manifests and encoder execution plans. Normal, shape and
   PBR encoders remain distinct and use posterior means. The selected ordinary 3K
   normal encoder must match its decoder. The same module exposes `verify`, `render`
   and `initialization`; run each explicitly. Rendering requires Blender and local weights.
8. Normalization: `python -m neuralcarving.data.cli statistics --input DATA` verifies
   frozen membership, encoder identities, all latent receipts and sparse support before
   writing new normalization/split artifacts. Statistics use training tokens only.
   `pbr_slat_normalization` names the normal target in the inherited trainer;
   `tex_slat_normalization` is the actual PBR latent. Preserve this checkpoint contract.

These stages are explicit operations, not a background controller. They do not discover
or regenerate the production cohort. A complete release reproduction needs its frozen
membership, reviews and provenance bundle, supplied separately.

## Training

Final architecture, objective, precision and normalization settings are in
`configs/normal_vae.json` and `configs/normal_dit.json`. Paths are supplied separately:

```bash
python -m neuralcarving.training.launch vae --config configs/normal_vae.json \
  --inputs vae_inputs.json --output new_vae_run
python -m neuralcarving.training.launch dit --config configs/normal_dit.json \
  --inputs dit_inputs.json --output new_dit_run
torchrun --standalone --nproc_per_node=8 -m neuralcarving.training.launch dit \
  --config configs/normal_dit.json --inputs dit_inputs.json --output new_dit_run
```

Both input JSON files require `authenticated_inputs`: nonempty records with `path` and
`sha256`. Include the frozen manifests/splits, initialization files and model metadata.
VAE additionally requires `dataset` and `initialization: {encoder: path, decoder: path}`;
optional `resume` identifies the complete trainer bundle with camera/RNG sidecars.
DiT requires `dataset_roots`, `initialization: {denoiser: path}`, `selected_normal_vae`,
`shape_decoder`, `normal_decoder`, `dino`, `train_split`, `val_split` and
`fixed_evaluation_manifest`; optional `resume_dir`/`resume_step` use the inherited trainer.
`dataset_roots` maps population names to dictionaries of role roots, as consumed by
`PerturbationDiffusionDataset` (including separate normal, shape, tex and render roots).

The paper runs use eight GPUs with effective batches 32 (VAE) and 64 (DiT). The launcher
preserves effective batch through one-sample microbatches; world size must divide it.
A single-GPU launch preserves the objective but does not claim bitwise reproduction of
multi-GPU reduction order or sample ordering. Resume requires the same rank count and
input identity. Tracking is disabled unless `--wandb-project` is supplied.

VAE loss remains voxel L1 + 1e-6 KL + render L1 + 0.2 SSIM loss + 0.2 VGG LPIPS,
with the original stochastic posterior and camera stream. DiT retains the original
flow-matching target, timestep distribution, noise, CFG dropout and precision.
The VAE launcher saves the inherited complete state; endpoint evaluation is an explicit
separate operation. Full optimizer runs, distributed operation and resume have not been
executed during release validation. The fixed-input diagnostics below do not train.

## Scientific replay

```bash
python -m neuralcarving.regression.vae --contract vae_reference_contract.json \
  --mode backward --output new_vae_replay
python -m neuralcarving.regression.dit --contract dit_batch_contract.json \
  --weights training_inputs.json --dino LOCAL_DINO --dino-manifest dino_files.json \
  --data-root RESTORED_BATCH --backward --output new_dit_replay
```

Contracts authenticate inputs, configurations and ordinary model weights. Replays use
fixed RNG, original saved conditioning and the original objective, without optimizers,
checkpoint writes or dataset generation. They record arrays, individual terms, finite
gradient summaries and source imports. `PASS` in an execution receipt means execution
completed; equivalence requires a separate comparison against authenticated references.
Use the frozen runtime and execution plans for exact comparisons.

Validated: source-built CPU native contracts, exact P01 arrays, representative dataset
contracts, exact DiT outputs/losses/gradient summaries, and core fixed-input tests.
VAE sparse outputs are exact; tiny rendered/LPIPS and gradient-summary variation remains
reported separately, with no new universal tolerance. See [integration status](INTEGRATION_STATUS.md) for the acceptance limit; private
receipts retain every attempt. Fixtures, logs and checkpoints stay external.

Use `python -m neuralcarving.regression.data --case native --cpu-build CPU_LIBRARY
--output NEW_RESULT` for the four CPU native contracts. The same runner exposes
`--case dataset` and `--case evaluation`; these require `--fixture` and
`--fixture-sha256` for the external sliver NPZ and OHVR GLB respectively. It fails on
skips or implementation imports outside the candidate. Ordinary geometry/codec/metric
assertions are included in source; private fixtures are not bundled.
