import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def weighted_window_sum(image, weights):
    """Apply an odd-sized filter and keep the input image size."""
    rows, cols = weights.shape
    ry, rx = rows // 2, cols // 2
    padded = np.pad(image, ((ry, ry), (rx, rx)), mode="reflect")
    windows = sliding_window_view(padded, weights.shape)
    return np.einsum("yxij,ij->yx", windows, weights)


def sobel_gradients(gray):
    """Compute the horizontal and vertical gradients with Sobel filters."""
    image = np.asarray(gray, dtype=np.float64)
    sobel_x = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1],
    ]) / 8.0

    ix = weighted_window_sum(image, sobel_x)
    iy = weighted_window_sum(image, sobel_x.T)
    return ix, iy


def second_moment_matrix(ix, iy, sigma=1.5, radius=4):
    """Compute the three entries of the Gaussian-weighted second-moment matrix."""
    offsets = np.arange(-radius, radius + 1)
    gaussian_1d = np.exp(-0.5 * (offsets / sigma) ** 2)
    weights = np.outer(gaussian_1d, gaussian_1d)
    weights /= weights.sum()

    mxx = weighted_window_sum(ix * ix, weights)
    mxy = weighted_window_sum(ix * iy, weights)
    myy = weighted_window_sum(iy * iy, weights)
    return mxx, mxy, myy


def harris_response(mxx, mxy, myy, alpha=0.04):
    """Compute the Harris response at each pixel."""
    determinant = mxx * myy - mxy**2
    trace = mxx + myy
    response = determinant - alpha * trace**2
    return response


def threshold_response(response, threshold_rel=0.01):
    """Threshold the Harris response relative to its positive maximum."""
    peak = response.max()
    if peak <= 0:
        return np.zeros_like(response, dtype=bool)

    threshold = threshold_rel * peak
    return response >= threshold


def non_maximum_suppression(response, candidate_mask, radius=1):
    """Keep local maxima of the Harris response and return their (x, y) coordinates."""
    if radius < 1:
        raise ValueError("radius must be at least 1")

    size = 2 * radius + 1
    padded = np.pad(
        response.astype(np.float64, copy=False),
        radius,
        mode="constant",
        constant_values=-np.inf,
    )
    windows = sliding_window_view(padded, (size, size))
    neighborhood_max = windows.max(axis=(-2, -1))

    keep = candidate_mask & (response == neighborhood_max)
    y, x = np.nonzero(keep)
    return np.column_stack((x, y))


def detect_harris(gray):
    """Detect corners using the Harris response and non-maximum suppression."""
    ix, iy = sobel_gradients(gray)
    mxx, mxy, myy = second_moment_matrix(ix, iy)
    response = harris_response(mxx, mxy, myy)
    candidates = threshold_response(response)
    return non_maximum_suppression(response, candidates)


def build_gaussian_scale_space(gray, *, octaves=2, intervals=3, sigma=1.6):
    """Build a Gaussian scale space from a grayscale image."""
    if octaves < 2 or intervals < 1 or not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Use at least two octaves, a positive interval count, and a finite positive sigma.")

    image = np.asarray(gray)
    base = image.astype(np.float64)
    if image.dtype == np.uint8:
        base /= 255.0
    if (
        base.ndim != 2 or not base.size or not np.isfinite(base).all()
        or base.min() < 0 or base.max() > 1
    ):
        raise ValueError("gray must be a two-dimensional grayscale image in uint8 or in the range [0, 1].")

    # Double sigma every octave and add two levels to check DoG extrema.
    sigmas = sigma * 2.0 ** (np.arange(intervals + 3) / intervals)
    increments = np.sqrt(np.diff(sigmas**2, prepend=0))
    pyramid = []
    for octave in range(octaves):
        levels = [base]
        start = 1 if octave else 0
        for level in range(start, len(sigmas)):
            blur = increments[level]
            radius = int(np.ceil(3 * blur))
            offsets = np.arange(-radius, radius + 1)
            kernel = np.exp(-0.5 * (offsets / blur) ** 2)
            kernel /= kernel.sum()

            horizontal = weighted_window_sum(levels[-1], kernel[None, :])
            blurred = weighted_window_sum(horizontal, kernel[:, None])
            if level == 0:
                levels[0] = blurred
            else:
                levels.append(blurred)

        pyramid.append(levels)
        # Downsample the image at twice the starting sigma for the next octave.
        base = levels[intervals][::2, ::2]
    return pyramid


def build_dog_pyramid(gaussian_pyramid):
    """Subtract adjacent Gaussian images within each octave."""
    return [
        np.diff(np.stack(levels), axis=0)
        for levels in gaussian_pyramid
    ]


def detect_sift(dog_pyramid, contrast_threshold=0.015):
    """Find strict 26-neighbor DoG extrema and return their octave, level, x, and y."""
    if not np.isfinite(contrast_threshold) or contrast_threshold < 0:
        raise ValueError("contrast_threshold must be finite and nonnegative.")

    groups = []
    for octave, dogs in enumerate(dog_pyramid):
        depth, height, width = dogs.shape
        if min(depth, height, width) < 3:
            continue

        center = dogs[1:-1, 1:-1, 1:-1]
        maxima = center > contrast_threshold
        minima = center < -contrast_threshold
        for dz, dy, dx in np.ndindex(3, 3, 3):
            if (dz, dy, dx) == (1, 1, 1):
                continue
            neighbor = dogs[dz:dz + depth - 2, dy:dy + height - 2, dx:dx + width - 2]
            maxima &= center > neighbor
            minima &= center < neighbor

        level, y, x = np.nonzero(maxima | minima)
        # DoG[level] = Gaussian[level+1] - Gaussian[level].
        # Compute the descriptor from the lower Gaussian level.
        groups.append(np.column_stack((np.full_like(x, octave), level + 1, x + 1, y + 1)))

    return np.concatenate(groups) if groups else np.empty((0, 4), dtype=np.intp)