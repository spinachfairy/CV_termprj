"""Draw detected keypoints and feature matches."""

import cv2
import numpy as np

from test_pairs import correct_matches


def draw_keypoints(image, xy):
    """Draw red points at the keypoint coordinates on a copy of the image."""
    if image.ndim == 2:
        canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 3:
        canvas = image.copy()
    else:
        raise ValueError("image must be grayscale or three-channel BGR.")

    points = np.asarray(xy, dtype=np.float64)
    if points.shape == (0,):
        points = points.reshape(0, 2)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("xy must have shape (N, 2) and contain finite coordinates.")

    for x, y in np.rint(points).astype(np.intp):
        cv2.circle(canvas, (int(x), int(y)), 2, (0, 0, 255), -1, cv2.LINE_AA)

    return canvas


def draw_matches(image_a, image_b, xy_a, xy_b, matches, *, gap=80, correct=None):
    """Return a BGR canvas with a line for each (A index, B index) match.

    With a correctness mask, green marks correct matches and pink marks errors.
    Otherwise, all lines are cyan. Input images may be grayscale or BGR.
    """
    if gap < 0:
        raise ValueError("gap must be nonnegative")
    if image_a.ndim == 2:
        image_a = cv2.cvtColor(image_a, cv2.COLOR_GRAY2BGR)
    if image_b.ndim == 2:
        image_b = cv2.cvtColor(image_b, cv2.COLOR_GRAY2BGR)

    offset = image_a.shape[1] + gap
    canvas = np.full(
        (max(image_a.shape[0], image_b.shape[0]), offset + image_b.shape[1], 3),
        28,
        dtype=np.uint8,
    )
    canvas[:image_a.shape[0], :image_a.shape[1]] = image_a
    canvas[:image_b.shape[0], offset:] = image_b

    matches = np.asarray(matches, dtype=np.intp).reshape(-1, 2)
    points_a = np.rint(np.asarray(xy_a)[matches[:, 0]]).astype(np.intp)
    points_b = np.rint(np.asarray(xy_b)[matches[:, 1]]).astype(np.intp)
    points_b[:, 0] += offset

    colors = [(255, 255, 0)] * len(matches)
    if correct is not None:
        correct = np.asarray(correct, dtype=bool)
        if correct.shape != (len(matches),):
            raise ValueError("correct must contain one value per match")
        colors = [(50, 255, 95) if ok else (170, 65, 255) for ok in correct]

    segments = [(tuple(a), tuple(b), color)
                for a, b, color in zip(points_a, points_b, colors)]
    outline = (0, 0, 0)
    for start, end, _ in segments:
        cv2.line(canvas, start, end, outline, 4, cv2.LINE_AA)
    for start, end, color in segments:
        cv2.line(canvas, start, end, color, 2, cv2.LINE_AA)
    for start, end, color in segments:
        for point in (start, end):
            cv2.circle(canvas, point, 5, outline, -1, cv2.LINE_AA)
            cv2.circle(canvas, point, 3, color, -1, cv2.LINE_AA)
    return canvas


def draw_scored_matches(image_a, image_b, xy_a, xy_b, matches, T, tol=2.0, *, gap=80):
    """Draw matches colored by agreement with the known transform."""
    ok = correct_matches(xy_a, xy_b, matches, T, tol)
    pair = draw_matches(image_a, image_b, xy_a, xy_b, matches, gap=gap, correct=ok)
    canvas = np.pad(pair, ((42, 0), (0, 0), (0, 0)), constant_values=28)
    precision = f"{ok.mean():.1%}" if len(ok) else "n/a"
    label = f"Correct: {ok.sum()} / {len(ok)}   Precision: {precision}   Tol: < {tol:g} px"
    cv2.putText(canvas, label, (12, 27), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (245, 245, 245), 1, cv2.LINE_AA)
    return canvas
