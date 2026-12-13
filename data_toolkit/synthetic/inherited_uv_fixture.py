"""Deterministic analytic and asymmetric directional fixture assets."""

from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw

from data_toolkit.synthetic.inherited_uv_glb import export


def directional(size=256):
    image = Image.new("RGB", (size, size), (215, 215, 200))
    d = ImageDraw.Draw(image)
    d.line([(32, size - 32), (size - 24, size - 32)], fill=(220, 25, 25), width=8)
    d.polygon(
        [(size - 24, size - 32), (size - 48, size - 48), (size - 48, size - 16)],
        fill=(220, 25, 25),
    )
    d.line([(32, size - 32), (32, 24)], fill=(20, 180, 40), width=8)
    d.polygon([(32, 24), (16, 48), (48, 48)], fill=(20, 180, 40))
    d.text((70, 75), "UV  +U -->", fill=(15, 15, 15), stroke_width=1)
    d.text((45, 30), "+V", fill=(10, 100, 20), stroke_width=1)
    y, x = np.mgrid[:size, :size] / size
    slope = 0.35 * np.cos(2 * np.pi * (3 * x - 2 * y))
    n = np.stack([slope, slope * 2 / 3, np.ones_like(slope)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    normal = Image.fromarray(np.round((n * 0.5 + 0.5) * 255).astype("uint8"))
    # Four repetitions expose direction even on inherited atlas slices occupying
    # less than one source tile. Both diagnostic channels have identical repeat.
    tiled = []
    for channel in (image, normal):
        tile = channel.resize((size // 4, size // 4), Image.Resampling.LANCZOS)
        result = Image.new("RGB", (size, size))
        for x in range(4):
            for y in range(4):
                result.paste(tile, (x * (size // 4), y * (size // 4)))
        tiled.append(result)
    return tuple(tiled)


def analytic(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cases = []
    for mirror in (False, True):
        for name, ts in [
            ("flat", [0, 0, 1]),
            ("plus_u", [0.5, 0, np.sqrt(0.75)]),
            ("minus_u", [-0.5, 0, np.sqrt(0.75)]),
            ("plus_v", [0, 0.5, np.sqrt(0.75)]),
        ]:
            m = trimesh.Trimesh(
                [[-0.4, -0.4, 0], [0.4, -0.4, 0], [0.4, 0.4, 0], [-0.4, 0.4, 0]],
                [[0, 1, 2], [0, 2, 3]],
                process=False,
            )
            m.vertex_normals = np.tile([0.0, 0.0, 1.0], (4, 1))
            uv = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
            if mirror:
                uv[:, 0] = 1 - uv[:, 0]
            encoded = np.round((np.array(ts) * 0.5 + 0.5) * 255).astype("uint8")
            mat = trimesh.visual.material.PBRMaterial(
                baseColorTexture=Image.new("RGB", (16, 16), (180, 130, 90)),
                normalTexture=Image.new("RGB", (16, 16), tuple(encoded)),
                metallicFactor=0.0,
                roughnessFactor=0.5,
            )
            m.visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)
            ident = name + ("_mirrored" if mirror else "")
            part = dict(source_part_id=ident, components=[dict(id="fixture")])
            blob, _ = export([m], [part])
            path = out / (ident + ".glb")
            path.write_bytes(blob)
            expected = encoded.astype(float) / 255 * 2 - 1
            if mirror:
                expected[0] *= -1
            expected /= np.linalg.norm(expected)
            # glTF Y-up -> Blender Z-up importer rotation.
            expected = [expected[0], -expected[2], expected[1]]
            cases.append(
                dict(
                    name=ident,
                    source=str(path.resolve()),
                    expected_world=expected,
                    mode="normal",
                    negative=False,
                )
            )
    # The same +V source, deliberately wrong input color space: a functioning
    # instrument must reject it, not merely finish its render successfully.
    neg = dict(cases[3])
    neg.update(name="wrong_normal_colorspace", negative=True, wrong_colorspace=True)
    cases.append(neg)
    return cases
