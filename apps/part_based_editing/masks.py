"""Coordinate-keyed selection; mixed sparse cells and surface boundary distances."""
import numpy as np
from scipy.spatial import cKDTree


def align_rows(reference, coords, values):
    reference, coords = np.asarray(reference), np.asarray(coords)
    if reference.ndim != 2 or reference.shape != coords.shape:
        raise ValueError('sparse support shape differs')
    def order(a):
        return np.lexsort(tuple(a[:, i] for i in reversed(range(a.shape[1]))))
    a, b = order(reference), order(coords)
    if len(np.unique(coords, axis=0)) != len(coords) or len(np.unique(reference, axis=0)) != len(reference):
        raise ValueError('duplicate sparse coordinates')
    if not np.array_equal(reference[a], coords[b]):
        raise ValueError('sparse coordinate sets differ')
    out = np.empty_like(values)
    out[a] = np.asarray(values)[b]
    return out


def latent_mask(latent_coords, target_voxels, keep_voxels, factor=16):
    """Majority occupied-voxel membership; ties edit. Shared voxels count both sides."""
    def count(a):
        a = np.unique(np.asarray(a, dtype=np.int32), axis=0) // factor
        return np.unique(a, axis=0, return_counts=True)
    tc, tn = count(target_voxels)
    kc, kn = count(keep_voxels)
    lookup = {}
    for coords, counts, slot in [(tc, tn, 0), (kc, kn, 1)]:
        for c, n in zip(coords, counts):
            lookup.setdefault(tuple(c), [0, 0])[slot] = n
    counts = np.array([lookup.get(tuple(c), [0, 0]) for c in latent_coords])
    if (counts.sum(1) == 0).any():
        raise ValueError('latent cells missing surface membership')
    fraction = counts[:, 0] / counts.sum(1)
    mask = fraction >= .5
    if not mask.any() or mask.all():
        raise ValueError('selection must contain edited and kept cells')
    return mask.astype(np.float32), fraction, counts


def face_regions(positions, target, width=.02):
    """Proximity band across parts, including disconnected but adjacent surfaces.

    Distances use vertices plus centroids as explicit surface samples, not pixel
    dilation. This is a sampled Euclidean proximity band, not geodesic distance.
    """
    triangles = np.asarray(positions).reshape(-1, 3, 3)
    target = np.asarray(target, bool)
    if not target.any() or target.all():
        raise ValueError('invalid face selection')
    samples = np.concatenate([triangles, triangles.mean(1)[:, None]], axis=1)
    distance = np.zeros(len(target))
    for side in [True, False]:
        tree = cKDTree(samples[target != side].reshape(-1, 3))
        d = tree.query(samples[target == side].reshape(-1, 3))[0].reshape(-1, 4)
        distance[target == side] = d.min(1)
    # 0 far unedited, 1 boundary (both sides), 2 target interior.
    region = np.where(target, 2, 0).astype(np.uint8)
    region[distance <= width] = 1
    return region, distance
