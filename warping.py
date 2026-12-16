"""NumPy image warping and canvas construction."""

import numpy as np

from homography import project_points


def sample_bilinear(image, x, y):
    """Sample grayscale or color data at in-bounds pixel-center coordinates."""
    x, y = np.broadcast_arrays(x, y)
    x0, y0 = np.floor(x).astype(np.intp), np.floor(y).astype(np.intp)
    x1 = np.minimum(x0 + 1, image.shape[1] - 1)
    y1 = np.minimum(y0 + 1, image.shape[0] - 1)
    dx, dy = x - x0, y - y0
    if image.ndim == 3:
        dx, dy = dx[..., None], dy[..., None]

    top = (1 - dx) * image[y0, x0] + dx * image[y0, x1]
    bottom = (1 - dx) * image[y1, x0] + dx * image[y1, x1]
    return (1 - dy) * top + dy * bottom


def _snap_near_integer(coordinates):
    """Round coordinates very close to an integer pixel center."""
    nearest = np.rint(coordinates)
    tolerance = 32 * np.finfo(np.float64).eps * np.maximum(1.0, np.abs(coordinates))
    return np.where(np.abs(coordinates - nearest) <= tolerance, nearest, coordinates)


def compute_canvas(images, transforms):
    """Return (height, width) and source-to-canvas transforms in image order."""
    if len(images) == 0 or len(images) != len(transforms):
        raise ValueError("Provide at least one image and one transform per image.")

    bounds = []
    for index, (image, H) in enumerate(zip(images, transforms)):
        height, width = image.shape[:2]
        if min(height, width) < 1:
            raise ValueError(f"Frame {index} is empty.")
        H = np.asarray(H, dtype=np.float64)
        if H.shape != (3, 3) or not np.isfinite(H).all():
            raise ValueError(f"The transform for frame {index} must be a finite 3 by 3 matrix.")

        corners = np.array([[0, 0], [width - 1, 0],
                            [width - 1, height - 1], [0, height - 1]])
        w = corners @ H[2, :2] + H[2, 2]
        if not (np.all(w > 0) or np.all(w < 0)):
            raise ValueError(f"The projection of frame {index} crosses infinity. A finite canvas cannot contain it.")
        projected = project_points(H, corners)
        if not np.isfinite(projected).all():
            raise ValueError(f"Frame {index} has non-finite projected bounds.")
        bounds.append(projected)

    corners = _snap_near_integer(np.concatenate(bounds))
    left, top = map(int, np.floor(corners.min(axis=0)))
    right, bottom = map(int, np.ceil(corners.max(axis=0)))
    translation = np.array([[1., 0., -left], [0., 1., -top], [0., 0., 1.]])
    return (bottom - top + 1, right - left + 1), [translation @ H for H in transforms]


def warp_inverse(image, H_src_to_dst, output_shape, *, interpolation="bilinear"):
    """Map canvas pixels back to the source and return the warped image and mask."""
    if interpolation not in ("nearest", "bilinear"):
        raise ValueError("interpolation must be 'nearest' or 'bilinear'.")

    out_height, out_width = output_shape
    height, width = image.shape[:2]
    dst_y, dst_x = np.indices(output_shape)
    dst_xy = np.column_stack((dst_x.ravel(), dst_y.ravel()))
    x, y = project_points(np.linalg.inv(H_src_to_dst), dst_xy).T

    # Allow roundoff at the outermost source pixel centers.
    eps = 32 * np.finfo(np.float64).eps * max(height, width)
    valid = (
        (x >= -eps) & (x <= width - 1 + eps)
        & (y >= -eps) & (y <= height - 1 + eps)
    )
    x = np.clip(x[valid], 0, width - 1)
    y = np.clip(y[valid], 0, height - 1)

    mask = valid.reshape(out_height, out_width)
    warped = np.zeros(output_shape + image.shape[2:], dtype=np.float64)
    if interpolation == "bilinear":
        warped[mask] = sample_bilinear(image, x, y)
    else:
        warped[mask] = image[np.floor(y + 0.5).astype(np.intp),
                             np.floor(x + 0.5).astype(np.intp)]
    return warped, mask


def warp_forward(image, H_src_to_dst, output_shape, *, interpolation="nearest"):
    """Project source pixels onto the canvas and return the warped image and mask."""
    if interpolation not in ("nearest", "bilinear"):
        raise ValueError("interpolation must be 'nearest' or 'bilinear'.")

    height, width = output_shape
    src_y, src_x = np.indices(image.shape[:2])
    src_xy = np.column_stack((src_x.ravel(), src_y.ravel()))
    x, y = project_points(H_src_to_dst, src_xy).T

    # Allow a one-pixel margin for bilinear weights.
    nearby = (x > -1) & (x < width) & (y > -1) & (y < height)
    x, y = x[nearby], y[nearby]
    if interpolation == "bilinear":
        x, y = _snap_near_integer(x), _snap_near_integer(y)
    values = image.reshape((-1,) + image.shape[2:])[nearby]
    accum = np.zeros((height * width,) + image.shape[2:], dtype=np.float64)
    weights = np.zeros(height * width)

    if interpolation == "nearest":
        neighbors = [(np.floor(x + 0.5), np.floor(y + 0.5), np.ones(len(x)))]
    else:
        x0, y0 = np.floor(x), np.floor(y)
        dx, dy = x - x0, y - y0
        neighbors = [
            (x0, y0, (1 - dx) * (1 - dy)),
            (x0 + 1, y0, dx * (1 - dy)),
            (x0, y0 + 1, (1 - dx) * dy),
            (x0 + 1, y0 + 1, dx * dy),
        ]

    for nx, ny, weight in neighbors:
        inside = (nx >= 0) & (nx < width) & (ny >= 0) & (ny < height) & (weight > 0)
        indices = ny[inside].astype(np.intp) * width + nx[inside].astype(np.intp)
        contribution = weight[inside]
        np.add.at(weights, indices, contribution)
        if image.ndim == 3:
            contribution = contribution[:, None]
        np.add.at(accum, indices, values[inside] * contribution)

    valid = weights > 0
    divisor = weights[valid]
    if image.ndim == 3:
        divisor = divisor[:, None]
    accum[valid] /= divisor
    return accum.reshape(output_shape + image.shape[2:]), valid.reshape(output_shape)
