# Installation and quickstart

Follow [INSTALL.md](INSTALL.md) to build/install the package and its authenticated native dependencies in a dedicated Linux/CUDA environment. The modified native source build is validated; [public artifact acquisition](ARTIFACTS.md) still requires the listed external models and native dependencies.

Copy the packaged configuration templates into a new external directory:

```bash
python -m neuralcarving.installation --copy-configs /path/to/new/configs
python -m neuralcarving.installation --check
neuralcarving --help
```

Obtain model artifacts separately using [the D16_MS acquisition and loader setup](MODEL_ACQUISITION.md). `configs/` contains the selected architectures and normalization statistics; copy these and a completed `weights.example.json` into an external model working directory. Checkpoint hashes identify the ordinary combined normal DiT at step 16000 and its paired ordinary V2 normal VAE at step 3000. Do not substitute similarly named models. Checkpoints and private reference assets do not belong in this checkout.

## Generation

Copy `configs/generate.example.json` outside the checkout and fill in its paths. Required inputs:

- `inputs/selection.json`: `{"assets": [{"uid": "asset-id"}]}`.
- `inputs/inputs/<uid>/gt.glb`: supplied mesh (the filename is retained for input compatibility), `color.png`: aligned RGBA reference, and `transforms.json`: saved conditioning camera and normalization.
- `workdir/training_config.json`, `selected_normal_vae.json`, `weights.json`: model configuration and authenticated checkpoint locations.

For fresh geometry preparation and RGB-to-PBR generation:

```bash
neuralcarving generate --config /path/to/generate.json --prepare
```

Preparation requires the saved camera and normalization metadata; this is not an arbitrary-camera mesh viewer. Use a new asset output directory. It creates `mesh.npz`, a Z-up conditioning image and `rgb_latents.npz` under `workdir/assets/<uid>`, then runs normal inference. The public output is `public.glb`, with its export receipt `public.json`. Numerical intermediates and the original backend GLB are preserved alongside it.

For an already prepared input, omit `--prepare`. For an externally generated normal reference, put `generated_normal_reference.png` and `frontend_conversion.json` in the prepared asset directory and select `--reference generated`. The image must be aligned with RGB and carry absolute world-space normals in **linear Blender Z-up**. No image-generation service is called by this package.

## Alpha policy

All three public commands default to **OPAQUE**. Use `--alpha-mode BLEND` for the explicit historical BLEND rendering protocol. Export changes only material alpha metadata; geometry, embedded textures (including stored alpha) and binary chunks remain byte-identical. The backend artifact is preserved separately. If it already has the requested policy, the public export is an exact file copy. This is metadata-policy validation, not two independent baker executions. The three sealed inference fixtures and editing's captured backend already use OPAQUE; refinement's captured backend uses BLEND. Exact replay retains those per-fixture identities.

## Applications

Use the same command/config interface:

```bash
neuralcarving edit --config /path/to/edit.json
neuralcarving refine --config /path/to/refine.json
```

`configs/edit.example.json` lists editing arguments. Editing consumes a prepared atlas, voxel membership/mask metadata, RGB reference and authenticated normal reference. Its `case_definition` must match `prepared.json`; masked editing is the default control. Other controls are reconstruction, unmasked and endpoints. Preparation of these application inputs remains explicit; the command does not infer part masks.

`configs/refine.example.json` lists refinement arguments. Its manifest supplies paired low geometry, prepared corner geometry, approved RGB/normal images, model bundle and input hashes. Output geometry is checked against the supplied low mesh. Native preprocessing interfaces and their input contracts are documented in [data and training](DATA_AND_TRAINING.md).

Run one application per process. See [method implementation](METHOD.md) for sparse, residual-normal and coordinate contracts.

## Validation and offline viewing

```bash
neuralcarving-regression --case runner-tests --output /path/to/new/runner-check
neuralcarving-regression --case contracts --output /path/to/new/contracts
neuralcarving-regression --case exact-replay --config /path/to/replay.json --output /path/to/new/replay
```

The 40 scientific contracts require the native runtime and CUDA initialization. Other cases are `strict-load`, `fresh-generation`, `generated-reference`, `editing`, `refinement` and `alpha-render`. Regression configurations specify authenticated inputs and expected outputs externally. Exact saved-reference replay and fresh preparation use distinct golden identities. Comparisons check sparse support, dtypes, finite values, exact latents, GLB bytes and candidate import isolation. The [matched-render criterion](RENDER_REPEATABILITY.md) is a narrowly scoped exception for rendered image repeatability.

The [two regression gates](REGRESSION_GATES.md) distinguish exact fixed-input implementation equivalence from fresh preparation and downstream validation. The investigated Plate fresh exact comparison remains FAIL, with a separately recorded owner adjudication of ACCEPTED_RENDERER_VARIATION. The runner does not automatically accept future conditioning differences.

For exact replay, copy the authenticated FlexGEMM execution-plan cache into a **private per-run** `$HOME/.flex_gemm/autotune_cache.json`. Record its hash and the native runtime identity. Fresh autotuning can change numerical outputs; it is not covered by exact-equivalence claims. Do not overwrite a shared user cache.

Build a self-contained offline viewer using a JSON list of `[label, left_glb, right_glb]`:

```bash
python -m neuralcarving.viewer --pairs /path/to/pairs.json --out /path/to/new/viewer
```

Open `inspector.html` locally. It bundles scripts and meshes and supports normal on/off, neutral material and texture views. No server is required. Mikk, Blender scripts, configuration templates and viewer assets are included in the platform wheel.
