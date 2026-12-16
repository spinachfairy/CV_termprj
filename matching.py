import numpy as np


def match_descriptors(desc_a, desc_b, ratio=0.75):
    """Match descriptors from A to B and return index pairs.

    Use ratio=None to keep the nearest neighbor for each descriptor.
    """
    a = np.asarray(desc_a, dtype=np.float64)
    b = np.asarray(desc_b, dtype=np.float64)

    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError("Descriptor arrays must be two-dimensional and have the same descriptor length.")

    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Descriptors must contain only finite values.")

    if ratio is not None and not 0 < ratio < 1:
        raise ValueError("ratio must be None or strictly between 0 and 1.")

    if len(a) == 0 or len(b) == 0 or (ratio is not None and len(b) < 2):
        return np.empty((0, 2), dtype=np.intp)

    # Compute squared L2 distances between descriptors.
    a_squared = np.sum(a * a, axis=1)
    b_squared = np.sum(b * b, axis=1)
    distances_squared = (
        a_squared[:, None] + b_squared[None, :] - 2.0 * (a @ b.T)
    )
    np.maximum(distances_squared, 0.0, out=distances_squared)

    # Find the two nearest neighbors in B.
    rows = np.arange(len(a))
    nearest = np.argmin(distances_squared, axis=1)

    if ratio is None:
        return np.column_stack((rows, nearest))

    nearest_squared = distances_squared[rows, nearest]
    distances_squared[rows, nearest] = np.inf
    second_nearest = np.argmin(distances_squared, axis=1)
    second_squared = distances_squared[rows, second_nearest]

    # Apply the ratio test to squared distances.
    keep = nearest_squared < ratio**2 * second_squared
    return np.column_stack((rows[keep], nearest[keep]))