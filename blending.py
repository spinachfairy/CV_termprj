"""Linear blending on a shared panorama canvas."""

import numpy as np


def blend_linear(image_left, mask_left, image_right, mask_right, *, band_width=None):
    """Return (blended, valid_mask) for left and right images on one canvas.

    band_width=None uses each row's full overlap. Zero uses a hard seam.
    A positive width is measured in pixels and centered in each overlap row.
    """
    if image_left.ndim not in (2, 3) or image_left.shape != image_right.shape:
        raise ValueError("Both images must have the same shape and be grayscale or color.")

    height, width = image_left.shape[:2]
    left = np.asarray(mask_left, dtype=bool)
    right = np.asarray(mask_right, dtype=bool)
    if left.shape != (height, width) or right.shape != (height, width):
        raise ValueError("The validity masks must match the image height and width.")
    if band_width is not None and (not np.isfinite(band_width) or band_width < 0):
        raise ValueError("band_width must be None or a finite nonnegative value.")

    overlap = left & right
    valid = left | right
    blended = np.zeros(image_left.shape, dtype=np.float64)
    # Copy pixels covered by one image.
    blended[right] = image_right[right]
    blended[left] = image_left[left]

    y, x = np.nonzero(overlap)
    if not len(x):
        return blended, valid

    first_x = np.full(height, width)
    last_x = np.full(height, -1)
    np.minimum.at(first_x, y, x)
    np.maximum.at(last_x, y, x)
    center = 0.5 * (first_x[y] + last_x[y])

    if band_width == 0:
        # At the seam itself use the right image.
        take_right = x >= center
        blended[y[take_right], x[take_right]] = image_right[y[take_right], x[take_right]]
        return blended, valid

    if band_width is None:
        span = last_x[y] - first_x[y]
        alpha = np.full(len(x), 0.5)
        np.divide(last_x[y] - x, span, out=alpha, where=span > 0)
    else:
        # Keep the requested width even if a row's overlap is narrower.
        alpha = np.clip(0.5 + (center - x) / band_width, 0.0, 1.0)

    if image_left.ndim == 3:
        alpha = alpha[:, None]
    blended[y, x] = alpha * image_left[y, x] + (1 - alpha) * image_right[y, x]
    return blended, valid
