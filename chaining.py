import numpy as np

def chain_homographies(pairwise_H, reference_index):
    """Compose adjacent homographies to map each frame into the reference frame."""
    count = len(pairwise_H) + 1
    if not 0 <= reference_index < count:
        raise ValueError("Invalid reference frame")

    pairwise_H = [np.asarray(H, dtype=np.float64) for H in pairwise_H]
    for i, H in enumerate(pairwise_H):
        if H.shape != (3, 3) or not np.isfinite(H).all():
            raise ValueError(f"The transform for frames {i} to {i + 1} must be a finite 3 by 3 matrix.")
        if np.linalg.matrix_rank(H) < 3:
            raise ValueError(f"The homography for frames {i} to {i + 1} is not invertible.")

    transforms = [np.eye(3) for _ in range(count)]
    for i in range(reference_index - 1, -1, -1):
        transforms[i] = transforms[i + 1] @ pairwise_H[i]
    for i in range(reference_index + 1, count):
        transforms[i] = transforms[i - 1] @ np.linalg.inv(pairwise_H[i - 1])
    return transforms