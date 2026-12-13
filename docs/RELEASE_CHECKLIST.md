# Release convergence checklist

## Publication requirements

- Completed: owner accepted the named fresh-install Plate/Pillow-SIMD case as ACCEPTED_RENDERER_VARIATION. Exact fresh comparison remains FAIL; no universal tolerance or exception for future cases.
- Completed: owner approved the fixture-scoped VAE forward criterion and accepted provisional backward equivalence as P1. Strict gradient and long-run training equivalence are not asserted.
- Owner approved MIT code/model licensing and redistribution. The approved attribution is Copyright (c) 2026 NeuralCarving Authors; D16_MS acquisition and verification are documented. See MODEL_ACQUISITION.md. Gated upstream access and external native acquisition obligations remain separate; no private fixture or upstream weight is bundled.
- No known unresolved installation/execution defect on the tested Linux/CUDA platform. Modified native source build and installed scoped workflows pass.

## P1 follow-up, not required campaigns for this milestone

- The external native acquisition route is validated on the supported platform; follow NATIVE_ACQUISITION.md and NATIVE_LICENSES.md. No private wheel bundle is needed. Independent OS provisioning, broader platforms and strict gradient/fresh-autotuning equivalence remain outside the validated scope.
- Full training/DDP, optimizer-state resume, complete dataset/cache generation and paper-cohort evaluation are untested. Interfaces and scoped tests do not substitute for those campaigns.
- New GPU/CUDA/OS combinations need their own installation and numerical validation.
- Public, independently provisioned OS/container recipe and artifact distribution can follow the tested existing CUDA development base.

## P2

Optional immutable conditioning replay convenience and broader platform polish.
Neither is required for v1.0.0. No PyPI package, external native wheel bundle or upstream pretrained weight is part of this release.
