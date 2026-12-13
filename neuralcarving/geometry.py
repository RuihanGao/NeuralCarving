"""Reconstruct a supplied mesh from prepared face-corner attributes."""
import numpy as np
import trimesh


def mesh_for(out):
    """Deduplicate complete corner records, preserving normal and UV seams.

    NumPy's sorted unique order is part of the historical sparse-encoding contract.
    """
    with np.load(out / "mesh.npz") as z:
        records = np.concatenate(
            [z["positions"], z["normals"]] + ([z["uvs"]] if bool(z["have_uv"]) else []),
            axis=1,
        )
        unique, inverse = np.unique(records, axis=0, return_inverse=True)
        mesh = trimesh.Trimesh(
            vertices=unique[:, :3],
            vertex_normals=unique[:, 3:6],
            faces=inverse.reshape(-1, 3),
            process=False,
        )
        if bool(z["have_uv"]):
            mesh.visual = trimesh.visual.TextureVisuals(uv=unique[:, 6:8])
    return mesh
