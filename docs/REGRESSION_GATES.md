# Core regression gates

Approved by the owner on 2026-12-12 for the core-refactored-v0.2 milestone. Record exact comparison results separately from scientific adjudications. Preserve every failed attempt, original reference identity, runtime and downstream measurement. No universal latent, rendering or normal-angle tolerance is introduced.

## Gate A — exact fixed-input implementation equivalence

Compare implementations using identical conditioning inputs, initial noise, checkpoints, normalizers, native execution plans and authenticated runtime. Retain the existing strict equivalence criteria for sparse coordinates and support, conditioning features, sampler states, model predictions and final latents, decoded representations and exported GLB outputs. Preserve dtype, finite-value, frame, codec and geometry contracts. Align sparse rows under the existing protocol; alignment does not permit changed support or features.

Fresh-render variation never relaxes Gate A. A different final conditioning tensor is a different model input, not evidence of implementation inequivalence. Isolate it with identical-input comparisons before attributing a downstream discrepancy to the model. Reuse authenticated existing evidence when relevant code, inputs and runtime have not changed; distinguish measured coverage from untested operations.

Existing exact saved-reference, generated-reference, editing and refinement regressions remain PASS. Native execution plans remain frozen; fresh autotuning and new hardware/runtime configurations need separate validation. No blanket cross-runtime bitwise guarantee follows from these results.

## Gate B — fresh preparation and end-to-end validation

Verify geometry and authored-normal preservation; camera, rendering and preprocessing configuration; alpha and coordinate conventions; valid finite nonblack conditioning; absence of implementation-specific systematic differences; and valid downstream generation and export. Record raw-image and final-input identities before comparing model outputs.

If fresh conditioning differs, retain the exact mismatch and investigate through fixed-input comparisons and downstream impact measurements. Compare controlled original-original, refactored-refactored and cross-implementation repetitions. Assess decoded fields, baked tangent normals, rendered world normals and RGB appearance alongside geometry preservation. Latent maximum error alone is not a scientific-impact criterion. Future uninvestigated discrepancies remain unresolved; no existing exception applies automatically.

### Named Plate adjudication

- Fixture: Plate, asset `1ca4e736a7184b628544f07f7d614971`, sealed G01 fresh preparation and its preserved refactor failures.
- Exact fresh-generation result: **FAIL**, retained unchanged.
- Final owner adjudication: **ACCEPTED_RENDERER_VARIATION**, approved 2026-12-12 based on the completed conditioning reproducibility investigation.
- Evidence: 24 unmodified preparation trials and 12 floating-buffer traces across Baymax and Otter; original Cycles exhibits the same variation before serialization. Identical-input DINO comparisons are exact; existing exact full-model replay evidence remains applicable. Downstream Plate measurements and localized differences are retained.
- Scope: the named investigated case and preserved evidence only. The private decision record binds the approval to artifact/report hashes. Neither another asset, another discrepancy nor a future run is accepted merely because its error is small or its asset ID matches.

This exception is separate from `matched-alpha-repeatability-v1`, whose existing narrowly scoped rules remain unchanged. It creates no threshold for conditioning pixels, latent values, decoded fields or normal angles. No renderer, representation, quantization, preprocessing algorithm, model or checkpoint change is required or authorized by this adjudication.

The exact runner remains unchanged and continues to return FAIL on these mismatches. Milestone reporting records the approved adjudication alongside FAIL; it must not rewrite it as an exact PASS.

## Milestone boundary

The core milestone includes 40 applicable scientific contracts, 7 portable tests, strict checkpoint loading, exact saved-reference/generated-reference/editing/refinement results, matched rendering, public OPAQUE export checks, offline viewer checks, authenticated candidate-only imports and the approved Gate B adjudication. The original sealed baseline and prior failures remain unchanged.

Immutable PNG and final-tensor replay is an optional follow-up, not a v0.2 prerequisite. Native preprocessing, dataset and VAE/DiT training integration, fresh-environment installation, native build packaging and distribution readiness remain separate integration tasks. This tag does not authorize publication, dataset regeneration or training.
