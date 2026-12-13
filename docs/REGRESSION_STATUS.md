# Scoped core regression status

The minimally extracted core is tagged `core-extraction-v0.1`. The `core-refactored-v0.2` milestone validates the refactored core under the two [regression gates](REGRESSION_GATES.md) approved on 2026-12-12. It is a core refactoring milestone, not complete public-release readiness. The refactored core preserves the numerical implementations and upstream modules, shares normal inference across reference types, and exposes consistent generation/edit/refinement commands. Public exports default to OPAQUE; the BLEND rendering protocol remains explicit.

| Workflow | Post-refactor evidence |
| --- | --- |
| Runtime and imports | PASS: authenticated runtime hashes, CUDA and candidate import isolation |
| Portable runner/interface/export tests | PASS: 7 tests |
| Scientific contracts | PASS: all 40, no skips |
| Checkpoint loading | PASS: strict state-dict loading |
| Exact saved-reference replay | PASS: sampler intermediates, latents and GLB bytes |
| Generated-reference conditioning | PASS: exact latents and GLB bytes |
| Multipart editing | PASS: exact latents/GLB and source-restoration formula |
| Low-poly refinement | PASS: exact latents/GLB and geometry preservation |
| Matched BLEND / OPAQUE rendering | PASS under the fixture-scoped repeatability criterion |
| Fresh end-to-end generation, investigated Plate | Exact comparison remains FAIL; adjudication: ACCEPTED_RENDERER_VARIATION under Gate B |
| Offline viewer | PASS: five pairs, all 15 modes, no browser errors or network requests |

The owner accepted the investigated Plate renderer-repeatability exception on 2026-12-12. Twenty-four preparation trials and twelve floating-buffer traces on two authenticated hosts reproduced variation with original, extracted and refactored preparation code. The earliest observed difference is in floating Cycles output, before PNG serialization; re-saving the same buffer produced identical PNG pixels in all twelve traces. Geometry and authored normal arrays remain exact. This is a separate adjudication from the [matched-render exception](RENDER_REPEATABILITY.md).

The preserved one-byte conditioning difference produces three changed model-input values in the authenticated inference runtime. The earlier two-value diagnostic used a different preprocessing runtime; both counts were reproduced. DINO then differs for changed inputs, but identical tensors produce exact DINO output within and across the tested hosts. For the preserved Plate output pair, normal latent maximum difference is 0.926134, mean rendered world-normal differences are 0.178–0.189 degrees, and RGB PSNR is 58.55–66.95 dB. Geometry and non-normal atlases are exact; localized normal-map differences remain. These are fixture-specific observations, not numerical acceptance thresholds.

All previous exact fresh-generation failures and measured differences remain preserved. Their exact result is FAIL; the named Plate case's final adjudication is ACCEPTED_RENDERER_VARIATION. No golden reference, latent tolerance, renderer, conditioning representation or preprocessing algorithm was changed. Future discrepancies require their own investigation and cannot inherit this exception. The regression runner continues to report exact mismatches as failures; the owner adjudication is recorded separately and is not an automatic runner bypass.

Exact numerical reproduction requires the authenticated native runtime and frozen FlexGEMM plans. Fresh autotuning is a separate condition and previously changed editing outputs. The isolated regression runtime contains the candidate and selected inputs, without the original research or paper implementation trees; import guards and resolved source hashes provide additional checks.

The three sealed inference GLBs and editing backend use OPAQUE. Refinement's captured backend uses BLEND. Public alpha conversion preserves geometry, embedded textures and binary chunks; already-matching policies are copied byte for byte. The matched-render test validates metadata conversion and rendering, not two independent baker executions.

Fresh-environment installation, native build-source packaging, preprocessing and trainer integration remain separate release tasks. No release publication is implied by these scoped tests.
