# D16_MS model acquisition

Download the pretrained D16_MS bundle from
[Ruihan28/NeuralCarving](https://huggingface.co/Ruihan28/NeuralCarving), public and
ungated. NeuralCarving code and weights use the MIT license with
Copyright (c) 2026 NeuralCarving Authors. Existing Microsoft and third-party
notices remain intact; upstream models and native dependencies retain separate terms.

The code destination is [RuihanGao/NeuralCarving](https://github.com/RuihanGao/NeuralCarving).
The [project page](https://ruihangao.github.io/NeuralCarving/) is live. No arXiv URL
is claimed. See [ARTIFACTS.md](ARTIFACTS.md) for separate native and upstream
model acquisition requirements.

## Download

Use the immutable model repository commit for this release:

```bash
hf download Ruihan28/NeuralCarving --repo-type model \
  --revision fbe2417a0f956bfa06dacea52b38bbc1ce801064 --local-dir /path/to/new/D16_MS
cd /path/to/new/D16_MS
sha256sum -c SHA256SUMS
```

Do not substitute a moving revision for a published immutable identity. The
bundle contains only ordinary normal DiT step16000, ordinary V2 encoder/decoder
step3000, two loading configs, manifest, model card, checksums and the approved
license. Check the three checkpoint hashes against
[ARTIFACT_HASHES.md](ARTIFACT_HASHES.md), independently of the downloaded manifest.
Neither upstream pretrained models nor private training assets are included.

## Prepare the existing loader's working directory

The loader expects `training_config.json`, `selected_normal_vae.json` and
`weights.json` at the application workdir root. The downloadable bundle keeps
configs and checkpoints in separate folders. After checksum verification, use
this local adaptation (it copies configs and writes paths, never changes weights):

```python
import json
import pathlib
import shutil

bundle = pathlib.Path('/path/to/new/D16_MS').resolve()
work = pathlib.Path('/path/to/new/model-work').resolve()
work.mkdir(parents=True, exist_ok=False)
manifest = json.loads((bundle / 'artifact_manifest.json').read_text())
for name in ('training_config.json', 'selected_normal_vae.json'):
    shutil.copyfile(bundle / 'configs' / name, work / name)
weights = {}
for entry in manifest['artifacts']:
    if entry['path'].startswith('checkpoints/'):
        checkpoint = bundle / entry['path']
        weights[checkpoint.name] = {
            'path': str(checkpoint), 'sha256': entry['sha256']
        }
(work / 'weights.json').write_text(json.dumps(weights, indent=2) + '\n')
```

Set generation's workdir/model-bundle path to this directory as specified in
[QUICKSTART.md](QUICKSTART.md). Editing/data encoding also takes the matching
encoder path explicitly. The encoder hash is retained in `weights.json` for
verification; adding that entry does not change the model loading algorithm.
`pbr_slat_normalization` is the historical **normal-target** key;
`tex_slat_normalization` is PBR/texture, and `shape_slat_normalization` is shape.
Do not recompute or exchange these arrays.

Strict checkpoint loading of these exact weights passed in the validated
installation. The release also verifies an immutable remote download and strict
loading of all three downloaded checkpoints; see the v1.0.0 release evidence.
Fresh preparation remains a separate regression gate; new runtimes do not inherit
the named Plate exception.
