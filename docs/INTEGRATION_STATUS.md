# Native, data and training integration status

Validated on the authenticated Linux / Python 3.10 scientific runtime. This is source
integration evidence; independent installation and packaging validation is separate.

| Contract | Result |
| --- | --- |
| Source-built CPU native operators | 4 passed; no skips |
| Source-built full CUDA extension / P01 | Every retained array exact |
| Representative assembly, split, latent and camera contracts | 52 passed; no skips |
| Geometry, interface, tracking and cache-membership portable tests | 35 passed; no skips |
| Applicable metric contracts | 96 passed; no skips |
| Existing core contracts | 40 passed; no skips |
| Saved-input generation, editing, refinement | Exact latents and expected GLB hashes |
| DiT fixed-input forward/backward | Exact probes, individual terms and gradient summaries |
| VAE fixed-input forward/backward | Exact sparse outputs/camera RNG/masks; forward accepted; backward equivalence provisional |

The final VAE replay has exact voxel L1, KL, render L1 and SSIM terms. Compared with the
matched original reference, LPIPS differs by -1.18336e-7 and total loss by -2.42144e-8.
Rendered source/prediction maximum absolute differences are 5.96046e-8; gradient summary
statistics also vary. All 284 encoder and 284 decoder gradient tensors are finite.
Earlier candidate replays show different small floating deviations. The supplemental
reference's observed envelopes are provisional, so these earlier results alone did not establish a
calibrated full VAE training-equivalence tolerance. No tolerance was widened.

Validation performed no optimizer updates, checkpoint writes, production data generation,
or full paper-cohort rescoring. Distributed training, optimizer-state resume, new-runtime
numerical calibration and full-population preparation are unexecuted integration limits.
The training launchers are implemented, but fixed-input diagnostics do not validate a
complete multi-GPU training trajectory. Private reference fixtures remain external.

The paired analytic mesh inspector was checked offline in all available modes, including
normal-on/off and neutral material. No artifacts were pushed, uploaded or published.

### VAE numerical calibration (2026-12-12)

Three original and three extracted fixed-fixture forward/backward repetitions preserve exact model state, RNG/cameras, sparse representations and voxel L1/KL/render L1/SSIM terms. Encoded render differences are at most one FP32 epsilon; maximum cross total-loss difference is 2.52e-8. No production source changes were required.

Backward remains numerically provisional: maximum cross encoder relative L2 gradient difference is 7.85% (minimum cosine .99704), versus 6.85% within candidate repetitions. Decoder aggregate relative L2 error is at most .0579%, but small individual parameter tensors have larger relative errors. A candidate encoder gradient exactly matches an original repetition. These measurements support floating execution variation but do not establish strict elementwise or long-run training equivalence. The owner approved fixture-scoped forward acceptance on 2026-12-12. Backward equivalence remains provisional; this approval does not establish gradient or long-run training equivalence. Original-only gradient bounds were not enlarged to force a pass. No optimizer updates or model checkpoints were written.
