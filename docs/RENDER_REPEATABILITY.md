# Matched-render repeatability

The `matched-alpha-repeatability-v1` regression policy applies only to the existing matched BLEND/OPAQUE fixture. It is explicitly selected in that fixture's external configuration; comparisons otherwise remain exact.

For each 512×512 RGBA image, allow a maximum absolute channel difference of **1 byte**, with at most **14 changed channels**. Across the eight images in each alpha-policy run, allow at most **46 changed channels**. Alpha channels must match exactly. Dimensions, camera matrices, view transforms, normal frame, sampling metadata, alpha policy and nonblack foreground checks remain mandatory.

The original renderer's controlled repetitions changed at most 7 channels in one image and 23 across an eight-image run. The count limits conservatively double those measured maxima while bounding changes to a tiny fraction of the image. This does not establish a universal renderer tolerance. The owner approved one-byte sparse repeatability on 2026-12-11; exact-pixel failures and control measurements are retained privately, and sealed references are unchanged.

This exception does **not** apply to latent tensors, model predictions, geometry, texture fields or any other fixture. Native execution plans remain frozen for numerical equivalence. The alpha fixture tests metadata conversion and matched rendering, not two separate baker invocations.
