"""Convert an authenticated strict corner dump to sparse residual VAE input."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle

import numpy as np


def convert(dump):
    import torch
    from neuralcarving.data import native_adapter
    from data_toolkit.ws_perturbation import ENCODING, BYTE_CODEC, KEY, coordinate_order, encode_byte
    from data_toolkit.method_d_perturbation import encoder_features
    if os.environ.get("INHERITED_UV_CPU_BUILD"):
        from tools.validation.inherited_uv_cpu_backend import load_backend
        converter, kernel = load_backend()
    else:
        import o_voxel
        converter, kernel = o_voxel.convert, o_voxel._C
    native_adapter.validate_dump(dump)
    fingerprint = native_adapter.verify_kernel(kernel)
    torch.set_num_threads(1)
    coords, attrs = converter.blender_dump_to_volumetric_attr(
        dump, grid_size=1024, aabb=[[-.5] * 3, [.5] * 3], mip_level_offset=0,
        normal_encoding=ENCODING, adapter=native_adapter)
    coords = coords.numpy()
    attrs = {key: value.numpy() for key, value in attrs.items()}
    order = coordinate_order(coords)
    residual = attrs[KEY].copy()
    attrs[KEY], codec = encode_byte(residual)
    features = encoder_features(attrs, dict(schema=ENCODING, codec=BYTE_CODEC,
                                           identity=dict(normal_encoding=ENCODING)))
    arrays = dict(coords=coords[order].astype(np.int32), features=features[order],
                  residual=residual[order], residual_bytes=attrs[KEY][order], alpha=attrs["alpha"][order])
    geometry = {key: [] for key in ["vertices", "normals", "tangents", "uvs"]}
    for obj in dump["objects"]:
        geometry["vertices"].append(np.asarray(obj["vertices"])[obj["faces"]].reshape(-1, 3))
        geometry["normals"].append(np.asarray(obj["normals"]).reshape(-1, 3))
        geometry["tangents"].append(np.asarray(obj["tangents"]).reshape(-1, 4))
        uv = np.asarray(obj["uvs"]).reshape(-1, 2).copy()
        uv[:, 1] = 1 - uv[:, 1]
        geometry["uvs"].append(uv)
    arrays.update({key: np.concatenate(value).astype(np.float32) for key, value in geometry.items()})
    arrays["faces"] = np.arange(len(arrays["vertices"]), dtype=np.int32).reshape(-1, 3)
    return arrays, dict(kernel_fingerprint=fingerprint, codec=codec, resolution=1024)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump", type=Path, required=True)
    parser.add_argument("--sha256", required=True, help="Expected hash of the trusted pickle input")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="Optional private P01 NPZ; every array must match exactly")
    args = parser.parse_args()
    data = args.dump.read_bytes()
    if hashlib.sha256(data).hexdigest() != args.sha256:
        raise ValueError("Dump checksum mismatch")
    if args.output.exists():
        raise FileExistsError(args.output)
    arrays, receipt = convert(pickle.loads(data))
    if args.reference:
        with np.load(args.reference, allow_pickle=False) as ref:
            if set(ref.files) != set(arrays):
                raise ValueError("Reference array schema differs")
            for key, value in arrays.items():
                if not np.array_equal(ref[key], value):
                    raise ValueError("Preprocessing regression differs: " + key)
        receipt["reference_exact"] = True
    args.output.mkdir(parents=True)
    np.savez_compressed(args.output / "reference.npz", **arrays)
    receipt.update(input_sha256=args.sha256, arrays={key: dict(shape=list(value.shape), dtype=str(value.dtype),
        sha256=hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()) for key, value in arrays.items()})
    (args.output / "result.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
