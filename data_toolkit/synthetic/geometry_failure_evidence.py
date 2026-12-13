"""Preserve failing geometry/UV/frame arrays without rerunning or repairing them."""
from pathlib import Path

import numpy as np

from data_toolkit.synthetic.assembly_audit import atomic_json, sha_file


def capture(error, output):
    output = Path(output) / "failure_evidence"
    output.mkdir(parents=True, exist_ok=True)
    frames, tb = [], error.__traceback__
    while tb:
        frames.append(tb.tb_frame)
        tb = tb.tb_next
    records = []
    for index, frame in enumerate(reversed(frames)):
        if "data_toolkit/synthetic" not in frame.f_code.co_filename:
            continue
        arrays = {}
        for name, value in frame.f_locals.items():
            if isinstance(value, np.ndarray) and value.dtype.kind in "biuf" and value.size:
                arrays[name] = value
            if hasattr(value, "vertices") and hasattr(value, "faces"):
                arrays[name + "_positions"] = np.asarray(value.vertices)
                arrays[name + "_faces"] = np.asarray(value.faces)
                arrays[name + "_normals"] = np.asarray(value.vertex_normals)
                uv = getattr(getattr(value, "visual", None), "uv", None)
                if uv is not None:
                    arrays[name + "_uv"] = np.asarray(uv)
        if not arrays:
            continue
        path = output / f"frame_{index:02d}.npz"
        np.savez_compressed(path, **arrays)
        records.append(dict(function=frame.f_code.co_name, source=frame.f_code.co_filename,
                            arrays={k: list(v.shape) for k, v in arrays.items()}, path=str(path), sha256=sha_file(path)))
    atomic_json(output / "frames.json", records)
    # Plot the deepest available mesh/UV/frame, with exact guard errors in the title.
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.collections import LineCollection
    figure = plt.figure(figsize=(15, 5))
    ax3 = figure.add_subplot(131, projection="3d")
    axuv = figure.add_subplot(132)
    axframe = figure.add_subplot(133)
    found = False
    for r in records:
        with np.load(r["path"]) as data:
            names = [n[:-10] for n in data if n.endswith("_positions") and n[:-10] + "_faces" in data]
            if not names:
                continue
            prefix = names[0]
            pos, faces = data[prefix + "_positions"], data[prefix + "_faces"]
            face_ids = np.linspace(0, len(faces)-1, min(2500, len(faces)), dtype=int)
            tri = pos[faces[face_ids]]
            for dim, label in zip((0, 1, 2), ("X", "Y", "Z")):
                getattr(ax3, "set_" + label.lower() + "label")(label)
            from mpl_toolkits.mplot3d.art3d import Line3DCollection
            ax3.add_collection3d(Line3DCollection(tri[:, [0, 1, 2, 0]], colors="#3577a5", linewidths=.35))
            ax3.auto_scale_xyz(pos[:, 0], pos[:, 1], pos[:, 2])
            ax3.set_title(f"Geometry ({len(faces)} faces; sampled edges)")
            uvname = prefix + "_uv"
            if uvname in data:
                uv = data[uvname][faces]
                d = np.cross(uv[:, 1]-uv[:, 0], uv[:, 2]-uv[:, 0])
                bad = np.flatnonzero(np.abs(d) <= 1e-15)
                axuv.add_collection(LineCollection(uv[face_ids][:, [0, 1, 2, 0]], colors="#3577a5", linewidths=.3))
                if len(bad):
                    axuv.scatter(*uv[bad].mean(1).T, c="red", s=12)
                axuv.autoscale()
                axuv.set_title(f"UVs; {len(bad)} collapsed faces in red")
            if "t" in data and data["t"].ndim >= 2 and data["t"].shape[-1] == 3:
                lengths = np.linalg.norm(data["t"], axis=-1).ravel()
                axframe.hist(lengths, bins=40)
                axframe.set_title(f"Mikk tangent lengths; zero={int((lengths < 1e-12).sum())}")
            else:
                axframe.text(.05, .8, "See frames.json and NPZ arrays\nfor exact failing-frame values.", transform=axframe.transAxes)
            found = True
            break
    if not found:
        ax3.set_title("No mesh local at guard; see source NPZ/export")
    figure.suptitle(str(error))
    figure.tight_layout()
    figure.savefig(output / "diagnosis.png", dpi=130)
    plt.close(figure)
    return dict(directory=str(output.resolve()), frames=len(records), plot_sha256=sha_file(output / "diagnosis.png"))
