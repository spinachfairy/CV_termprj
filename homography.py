import numpy as np

def project_points(H, xy):
    """Project points with H and mark non-finite projections as NaN."""
    H = np.asarray(H, dtype=np.float64)
    xy = np.asarray(xy, dtype=np.float64)

    if H.shape != (3, 3) or xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError("H must have shape (3, 3) and xy must have shape (N, 2).")

    homogeneous = np.column_stack((xy, np.ones(len(xy))))
    transformed = homogeneous @ H.T
    w = transformed[:, 2:3]

    projected = np.full(xy.shape, np.nan)
    valid = (w != 0) & np.isfinite(transformed).all(axis=1, keepdims=True)
    np.divide(transformed[:, :2], w, out=projected, where=valid)
    return projected

def reprojection_errors(H, src_xy, dst_xy):
    """Return the reprojection error in destination pixels."""
    projected = project_points(H, src_xy)
    dst = np.asarray(dst_xy, dtype=np.float64)

    if dst.shape != projected.shape:
        raise ValueError("src_xy and dst_xy must have the same (N, 2) shape.")

    errors = np.linalg.norm(projected - dst, axis=1)
    return np.where(np.isfinite(errors), errors, np.inf)

def _normalize_points(xy):
    """Center the points and scale their mean distance from the origin to sqrt(2)."""
    centroid = xy.mean(axis=0)
    centered = xy - centroid
    mean_distance = np.linalg.norm(centered, axis=1).mean()

    if mean_distance == 0:
        raise ValueError("Coordinate normalization requires points at more than one location.")

    scale = np.sqrt(2.0) / mean_distance
    T = np.array([
        [scale, 0.0, -scale * centroid[0]],
        [0.0, scale, -scale * centroid[1]],
        [0.0, 0.0, 1.0],
    ])
    return centered * scale, T

def fit_homography_dlt(src_xy, dst_xy, *, normalize=False):
    """Estimate the source-to-destination homography with DLT."""
    src = np.asarray(src_xy, dtype=np.float64)
    dst = np.asarray(dst_xy, dtype=np.float64)

    if src.ndim != 2 or src.shape[1] != 2 or src.shape != dst.shape:
        raise ValueError("src_xy and dst_xy must have the same (N, 2) shape.")
    if len(src) < 4:
        raise ValueError("Homography estimation requires at least four correspondences.")
    if not np.isfinite(src).all() or not np.isfinite(dst).all():
        raise ValueError("Correspondence coordinates must be finite.")

    if normalize:
        src, T_src = _normalize_points(src)
        dst, T_dst = _normalize_points(dst)

    x, y = src.T
    u, v = dst.T
    ones = np.ones(len(src))
    zeros = np.zeros(len(src))

    A = np.empty((2 * len(src), 9))
    A[0::2] = np.column_stack(
        (x, y, ones, zeros, zeros, zeros, -u * x, -u * y, -u)
    )
    A[1::2] = np.column_stack(
        (zeros, zeros, zeros, x, y, ones, -v * x, -v * y, -v)
    )

    _, singular_values, vh = np.linalg.svd(
        A, full_matrices=A.shape[0] < A.shape[1]
    )
    rank_tol = np.finfo(A.dtype).eps * max(A.shape) * singular_values[0]
    if np.count_nonzero(singular_values > rank_tol) < 8:
        raise ValueError("These correspondences do not determine a homography.")

    H = vh[-1].reshape(3, 3)

    if np.linalg.matrix_rank(H) < 3:
        raise ValueError("The estimated homography is not invertible.")

    if normalize:
        H = np.linalg.solve(T_dst, H @ T_src)

    return H

def ransac_homography(
    src_xy,
    dst_xy,
    *,
    iterations=500,
    threshold=3.0,
    normalize=True,
    seed=None,
):
    """Estimate a homography using four-point RANSAC and return its inlier mask."""
    src = np.asarray(src_xy, dtype=np.float64)
    dst = np.asarray(dst_xy, dtype=np.float64)

    if src.ndim != 2 or src.shape[1] != 2 or src.shape != dst.shape:
        raise ValueError("src_xy and dst_xy must have the same (N, 2) shape.")
    if len(src) < 4:
        raise ValueError("RANSAC requires at least four correspondences.")
    if not np.isfinite(src).all() or not np.isfinite(dst).all():
        raise ValueError("Correspondence coordinates must be finite.")
    if iterations < 1 or not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("The iteration count must be positive and the error threshold must be finite and positive.")

    rng = np.random.default_rng(seed)
    best_H = None
    best_inliers = np.zeros(len(src), dtype=bool)
    best_count = 0
    best_mean_error = np.inf

    for _ in range(iterations):
        sample = rng.choice(len(src), size=4, replace=False)

        try:
            H = fit_homography_dlt(
                src[sample], dst[sample], normalize=normalize
            )
        except (ValueError, np.linalg.LinAlgError):
            continue

        errors = reprojection_errors(H, src, dst)
        inliers = errors < threshold
        count = np.count_nonzero(inliers)

        if count < 4:
            continue

        mean_error = errors[inliers].mean()
        if count > best_count or (
            count == best_count and mean_error < best_mean_error
        ):
            best_H = H
            best_inliers = inliers
            best_count = count
            best_mean_error = mean_error

    if best_H is None:
        raise ValueError("RANSAC found no homography with at least four inliers.")

    return best_H, best_inliers

def fit_homography_with_refit(
    src_xy,
    dst_xy,
    *,
    iterations=500,
    threshold=3.0,
    normalize=True,
    seed=None,
):
    """Return the best four-point model and the model refitted to all its inliers."""
    src = np.asarray(src_xy, dtype=np.float64)
    dst = np.asarray(dst_xy, dtype=np.float64)

    H_sample, inliers = ransac_homography(
        src,
        dst,
        iterations=iterations,
        threshold=threshold,
        normalize=normalize,
        seed=seed,
    )

    H_refit = fit_homography_dlt(
        src[inliers],
        dst[inliers],
        normalize=normalize,
    )

    return H_sample, H_refit, inliers