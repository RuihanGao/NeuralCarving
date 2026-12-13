"""Fixture-scoped image repeatability; model and geometry comparators stay exact."""
import numpy as np


def compare_image(actual, expected, policy=None):
    if actual.shape != (512, 512, 4) or expected.shape != actual.shape:
        raise AssertionError("Matched renders must be 512x512 RGBA")
    if actual.dtype != np.uint8 or expected.dtype != np.uint8:
        raise AssertionError("Matched renders must contain byte channels")
    delta = np.abs(actual.astype(np.int16) - expected.astype(np.int16))
    count = int(np.count_nonzero(delta))
    maximum = int(delta.max())
    alpha_exact = bool(np.array_equal(actual[..., 3], expected[..., 3]))
    if policy is None:
        accepted = count == 0
    else:
        if policy != "matched-alpha-repeatability-v1":
            raise ValueError("Unknown rendering repeatability policy")
        accepted = maximum <= 1 and count <= 14 and alpha_exact
    return dict(exact=count == 0, accepted=accepted, max_abs=maximum,
                different_values=count, alpha_exact=alpha_exact)


def policy_accepts(images, policy=None):
    """Require all eight views/modalities and bound changes across each policy."""
    return (len(images) == 8 and all(row['accepted'] for row in images.values())
            and (policy is None or sum(row['different_values'] for row in images.values()) <= 46))
