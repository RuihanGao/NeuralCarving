# Evaluation

Metrics consume explicit frozen cohorts. Do not infer membership from files present in
a directory or silently drop failures. Keep the final paper BLEND protocol separate from
the public OPAQUE export protocol. Existing render metadata and camera selection are
part of the input contract.

`python -m neuralcarving.evaluation.cli --manifest renders.json --output scores.json`
computes per-view CLIP-I/LPIPS, normal angular statistics, equal-view then equal-asset
averages, and pooled CLIP-KID/CMMD with the extracted estimators. Model dependencies
and their weights must be available locally for offline execution.

The manifest contains `protocol` (`release_opaque` or `paper_table1_blend_v02`), an explicit
`cohort` of unique UIDs, four unique non-conditioning `views`, and `records`. Every record
has `uid`, `view`, `modality`, and `prediction`/`reference` objects with PNG `path` and
`sha256`. Normal records also require `normal_colorspace` on each side (`linear` or
`srgb`) from renderer provenance. Supply aligned 512×512 RGBA renders. The scorer
validates dimensions/hashes/membership; it cannot establish camera or alpha provenance
from image pixels. Preserve the authenticated render metadata alongside the manifest.

`python -m neuralcarving.evaluation.ohvr --manifest meshes.json --output ohvr.json`
uses canonical glTF material normal scale, referenced UV sets/transforms and sampler
wrapping. `assets` contains unique `uid`, GLB `path`, and `sha256` records. Outputs retain
per-asset vertex and area-weighted surface OHVR, invalid counts, and equal-asset means;
the surface sampler uses the original 200,000-cell budget. It does not substitute a
viewer normal-strength setting or infer inwardness from display colors.

`python -m neuralcarving.evaluation.vae --target target.npz --reconstruction decoded.npz
--encoding ws-perturbation-v1 --output compression.json` scores corresponding sparse
normal channels with the original residual scaling. The module also exposes original
angular and native-float rendered-image metrics. Match sparse support; padding and alpha
are excluded from compression scores. Do not compare display-transformed PNGs using
the native-float VAE image protocol.

The release includes focused metric tests; the full paper cohort has not been rescored
as part of this integration. Bootstrap/table production, third-party model execution,
and historical campaign scheduling are not implicit in these entrypoints.
