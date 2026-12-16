import numpy as np

from detection import sobel_gradients
from warping import sample_bilinear

def extract_gradient_patch(ix, iy, x, y):
    """Extract a 16 × 16 gradient window around the keypoint."""
    height, width = ix.shape
    left, right = x - 8, x + 8
    top, bottom = y - 8, y + 8

    if left < 0 or top < 0 or right > width or bottom > height:
        return None

    patch_ix = ix[top:bottom, left:right]
    patch_iy = iy[top:bottom, left:right]
    return patch_ix, patch_iy

def dominant_orientation(patch_ix, patch_iy, *, parabolic=False):
    """Estimate the dominant orientation from a 36-bin gradient histogram."""
    magnitude = np.hypot(patch_ix, patch_iy)
    if not np.any(magnitude > 0):
        return None

    num_bins = 36
    bin_width = 360.0 / num_bins
    direction = np.degrees(np.arctan2(patch_iy, patch_ix)) % 360.0

    # Center the bins at 0°, 10°, 20°, and so on.
    bins = np.floor((direction + bin_width / 2) / bin_width).astype(np.intp)
    bins %= num_bins

    histogram = np.bincount(
        bins.ravel(),
        weights=magnitude.ravel(),
        minlength=num_bins,
    )
    peak = int(np.argmax(histogram))
    offset = 0.0
    if parabolic:
        left = histogram[peak - 1]
        right = histogram[(peak + 1) % num_bins]
        center = histogram[peak]
        if center > max(left, right):
            offset = 0.5 * (left - right) / (left - 2 * center + right)
    return float((peak + offset) * bin_width % 360.0)

def oriented_patch(ix, iy, x, y, theta_deg):
    """Sample gradients in the rotated window and express angles relative to its orientation."""
    offsets = np.arange(-8, 8)
    u, v = np.meshgrid(offsets, offsets)

    theta = np.radians(theta_deg)
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)

    sample_x = x + cos_theta * u - sin_theta * v
    sample_y = y + sin_theta * u + cos_theta * v

    height, width = ix.shape
    if (
        np.any(sample_x < 0) or np.any(sample_x > width - 1)
        or np.any(sample_y < 0) or np.any(sample_y > height - 1)
    ):
        return None

    gx = sample_bilinear(ix, sample_x, sample_y)
    gy = sample_bilinear(iy, sample_x, sample_y)

    magnitude = np.hypot(gx, gy)
    direction_deg = np.degrees(np.arctan2(gy, gx))
    relative_angle = (direction_deg - theta_deg) % 360.0
    return magnitude, relative_angle

def trilinear_histograms(magnitude, relative_angle):
    """Use trilinear interpolation to distribute votes across cells and orientation bins (Lowe, Section 6.1)."""
    rows, cols = np.indices(magnitude.shape)
    # Baseline cells span four pixels and direction bins span 45 degrees.
    y = (rows + 0.5) / 4 - 0.5
    x = (cols + 0.5) / 4 - 0.5
    angle = (relative_angle % 360.0) / 45.0 - 0.5
    y0 = np.floor(y).astype(np.intp)
    x0 = np.floor(x).astype(np.intp)
    a0 = np.floor(angle).astype(np.intp)
    dy, dx, da = y - y0, x - x0, angle - a0

    histogram = np.zeros((4, 4, 8))
    for row, wy in ((y0, 1 - dy), (y0 + 1, dy)):
        for col, wx in ((x0, 1 - dx), (x0 + 1, dx)):
            inside = (row >= 0) & (row < 4) & (col >= 0) & (col < 4)
            for direction, wa in ((a0, 1 - da), (a0 + 1, da)):
                indices = (row[inside], col[inside], direction[inside] % 8)
                np.add.at(histogram, indices, (magnitude * wy * wx * wa)[inside])
    return histogram


def cell_histograms(magnitude, relative_angle, *, trilinear=False):
    """Build an eight-bin orientation histogram for each cell."""
    if magnitude.shape != (16, 16) or relative_angle.shape != (16, 16):
        raise ValueError("magnitude and relative_angle must have shape (16, 16)")

    if trilinear:
        return trilinear_histograms(magnitude, relative_angle)

    cell_size = 4
    num_bins = 8
    bin_width = 360.0 / num_bins

    angle = relative_angle % 360.0
    direction_bins = np.floor(angle / bin_width).astype(np.intp) % num_bins

    rows, cols = np.indices(magnitude.shape)
    cell_rows = rows // cell_size
    cell_cols = cols // cell_size
    cell_ids = cell_rows * 4 + cell_cols

    histogram_ids = cell_ids * num_bins + direction_bins
    counts = np.bincount(
        histogram_ids.ravel(),
        weights=magnitude.ravel(),
        minlength=4 * 4 * num_bins,
    )
    return counts.reshape(4, 4, num_bins)

def normalize_descriptor(histograms):
    """Combine the cell histograms into a unit-length 128-dimensional descriptor."""
    if histograms.shape != (4, 4, 8):
        raise ValueError("histograms must have shape (4, 4, 8)")

    descriptor = histograms.reshape(128)
    norm = np.linalg.norm(descriptor)

    if norm == 0:
        return None

    return descriptor / norm

def describe_sift(gray, keypoints, *, trilinear=False, parabolic=False):
    """Return valid keypoints and their 128-dimensional SIFT descriptors.
    """
    ix, iy = sobel_gradients(gray)
    kept_points = []
    descriptors = []

    for x, y in keypoints:
        # Extract the gradient window.
        patch = extract_gradient_patch(ix, iy, x, y)
        if patch is None:
            continue

        # Find the dominant orientation.
        theta_deg = dominant_orientation(*patch, parabolic=parabolic)
        if theta_deg is None:
            continue

        # Align the window with the dominant orientation.
        aligned = oriented_patch(ix, iy, x, y, theta_deg)
        if aligned is None:
            continue

        # Build the cell orientation histograms.
        histograms = cell_histograms(*aligned, trilinear=trilinear)

        # Normalize the descriptor to unit length.
        descriptor = normalize_descriptor(histograms)
        if descriptor is None:
            continue

        kept_points.append((x, y))
        descriptors.append(descriptor)

    xy = np.asarray(kept_points, dtype=np.intp).reshape(-1, 2)
    desc = np.asarray(descriptors, dtype=np.float64).reshape(-1, 128)
    return xy, desc
