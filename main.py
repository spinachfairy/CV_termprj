"""Build a panorama from a directory of extracted frames."""

import argparse
import csv
import json
import math
import re
from tempfile import TemporaryDirectory
from pathlib import Path

import cv2
import numpy as np

from blending import blend_linear
from chaining import chain_homographies
from description import describe_sift
from detection import build_dog_pyramid, build_gaussian_scale_space, detect_harris, detect_sift
from extract_frames import downsample
from homography import fit_homography_with_refit, project_points, ransac_homography, reprojection_errors
from homography import fit_homography_dlt
from matching import match_descriptors
from test_pairs import ANGLES, FACTORS, correct_matches, downscaled_copy, rotated_copy
from visualization import draw_keypoints, draw_matches
from warping import compute_canvas, warp_forward, warp_inverse


def load_frames(folder):
    """Read extracted color frames in numerical order."""
    paths = sorted(
        (path for path in Path(folder).glob("frame_*.jpg") if path.stem[6:].isdigit()),
        key=lambda path: int(path.stem[6:]),
    )
    if not paths:
        raise ValueError(f"No extracted frames found in {folder}.")

    images = []
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise OSError(f"Could not read frame at {path}.")
        images.append(image)
    return images


def extract_features(gray, detector="dog", *, trilinear=False, parabolic=False):
    """Return keypoints in frame coordinates and their SIFT descriptors."""
    options = dict(trilinear=trilinear, parabolic=parabolic)
    if detector == "harris":
        return describe_sift(gray, detect_harris(gray), **options)
    if detector != "dog":
        raise ValueError("detector must be 'dog' or 'harris'.")

    pyramid = build_gaussian_scale_space(gray)
    keypoints = detect_sift(build_dog_pyramid(pyramid))
    if len(keypoints) == 0:
        return np.empty((0, 2), dtype=np.intp), np.empty((0, 128))

    points = []
    descriptors = []
    for octave, level in np.unique(keypoints[:, :2], axis=0):
        selected = (keypoints[:, 0] == octave) & (keypoints[:, 1] == level)
        xy, desc = describe_sift(pyramid[octave][level], keypoints[selected, 2:], **options)
        points.append(xy * (2 ** int(octave)))
        descriptors.append(desc)

    return np.concatenate(points), np.concatenate(descriptors)


def match_adjacent_pairs(features, ratio=0.75):
    """Return one array of match indices per adjacent frame pair."""
    return [
        match_descriptors(desc_a, desc_b, ratio=ratio)
        for (_, desc_a), (_, desc_b) in zip(features, features[1:])
    ]


def estimate_pairwise_homographies(
    features, matches, *, iterations=2000, threshold=3.0, normalize=True, seed=42
):
    """Return adjacent 4-point RANSAC models (i → i+1) and their inlier masks."""
    if len(matches) != len(features) - 1:
        raise ValueError("Provide one match array per adjacent frame pair.")

    transforms = []
    inliers = []
    for i, pair in enumerate(matches):
        if len(pair) < 4:
            raise ValueError(f"Frames {i} to {i + 1} have only {len(pair)} matches. At least four are required.")
        src = features[i][0][pair[:, 0]]
        dst = features[i + 1][0][pair[:, 1]]
        try:
            H, mask = ransac_homography(
                src, dst, iterations=iterations, threshold=threshold,
                normalize=normalize, seed=seed,
            )
        except ValueError as error:
            raise ValueError(f"Homography estimation failed for frames {i} to {i + 1}. {error}") from error
        transforms.append(H)
        inliers.append(mask)

    return transforms, inliers


def save_image(path, image):
    """Save a color image, rounding floating-point samples only at output."""
    if image.dtype != np.uint8:
        image = np.clip(np.rint(image), 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not save image to {path}.")


def save_feature_previews(folder, images, features, matches, inliers):
    """Save keypoint and match images for the experiment."""
    for i, (image, (xy, _)) in enumerate(zip(images, features)):
        save_image(folder / f"frame_{i:03}_features.png", draw_keypoints(image, xy))

    for i, (pair, mask) in enumerate(zip(matches, inliers)):
        xy_a, xy_b = features[i][0], features[i + 1][0]
        stem = f"{i:03}_{i + 1:03}"
        for label, selected in (("before_ransac", pair), ("inliers", pair[mask])):
            preview = draw_matches(images[i], images[i + 1], xy_a, xy_b, selected)
            save_image(folder / f"{stem}_{label}.png", preview)


def build_panorama(images, pairwise_H, reference_index=None, *, stage_dir=None):
    """Chain the homographies, warp the frames, and blend the overlaps."""
    if len(images) == 0 or len(pairwise_H) != len(images) - 1:
        raise ValueError("Provide N images and N-1 adjacent transforms.")
    if reference_index is None:
        reference_index = len(images) // 2

    transforms = chain_homographies(pairwise_H, reference_index)
    shape, canvas_transforms = compute_canvas(images, transforms)

    panorama, covered = warp_inverse(images[0], canvas_transforms[0], shape)
    if stage_dir is not None:
        save_image(stage_dir / "frame_000_warped.png", panorama)
    for i, (image, H) in enumerate(zip(images[1:], canvas_transforms[1:]), 1):
        warped, valid = warp_inverse(image, H, shape)
        if stage_dir is not None:
            save_image(stage_dir / f"frame_{i:03}_warped.png", warped)
        if not np.any(covered & valid):
            raise ValueError(f"Frame {i} has no valid overlap with the current panorama.")

        # Blend from left to right on the canvas.
        if np.nonzero(covered)[1].mean() <= np.nonzero(valid)[1].mean():
            panorama, covered = blend_linear(panorama, covered, warped, valid)
        else:
            panorama, covered = blend_linear(warped, valid, panorama, covered)

    return panorama, covered


def run_e1a(images, checkpoint_path, output):
    """Compare fixed-scale Harris and DoG using identical descriptors and matching."""
    if len(images) < 2:
        raise ValueError("E1a requires at least two adjacent frames.")
    grays = [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in images]
    checkpoints = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    cases = []
    for i in range(len(images) - 1):
        key = f"{i}-{i + 1}"
        points = np.asarray(checkpoints.get(key), dtype=np.float64)
        if points.shape != (5, 4) or not np.isfinite(points).all():
            raise ValueError(f"E1a pair {key} requires five finite manual correspondences.")
        src, dst = points[:, :2], points[:, 2:]
        for xy, image in ((src, images[i]), (dst, images[i + 1])):
            if np.any(xy < 0) or np.any(xy >= image.shape[:2][::-1]):
                raise ValueError(f"E1a pair {key} has a checkpoint outside the image bounds.")
        # Fit one reference homography from the manual points for both detectors.
        H = fit_homography_dlt(src, dst, normalize=True)
        cases.append((i, i + 1, key, "manual_H", H, 3.0))

    middle = len(images) // 2
    for factor in FACTORS:
        small, transform = downscaled_copy(grays[middle], factor)
        name = f"{middle}_scale_{factor:g}x"
        cases.append((middle, len(grays), name, "known_scale", transform, 2.0))
        grays.append(small)

    rows = []
    for detector in ("harris", "dog"):
        features = [extract_features(gray, detector) for gray in grays]
        for a, b, name, reference, transform, tolerance in cases:
            xy_a, desc_a = features[a]
            xy_b, desc_b = features[b]
            matches = match_descriptors(desc_a, desc_b, ratio=0.75)
            ok = correct_matches(xy_a, xy_b, matches, transform, tol=tolerance)
            count = int(ok.sum())
            precision = float(ok.mean()) if len(ok) else ""
            rows.append([name, detector, reference, tolerance, len(xy_a), len(xy_b),
                         len(matches), count, precision])
            image = draw_matches(grays[a], grays[b], xy_a, xy_b, matches, correct=ok)
            panel = cv2.copyMakeBorder(image, 54, 0, 0, 0, cv2.BORDER_CONSTANT)
            title = f"{name} | {detector} | {reference} < {tolerance:g} px | {count}/{len(ok)}"
            cv2.putText(panel, title, (12, 22), cv2.FONT_HERSHEY_SIMPLEX,
                        0.62, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(panel, "Green: within tolerance | Pink: outside tolerance",
                        (12, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 220), 1, cv2.LINE_AA)
            save_image(output / f"{name}_{detector}.png", panel)
            print(title)

    with (output / "detector_comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["pair", "detector", "reference", "tolerance_px", "source_features",
                         "target_features", "matches", "correct_matches", "precision"])
        writer.writerows(rows)


def run_e1b(images, output):
    """Compare the baseline descriptor and its three variants on the same test pairs."""
    index = len(images) // 2
    gray = cv2.cvtColor(images[index], cv2.COLOR_BGR2GRAY)
    cases = [(f"scale_{factor:g}x", *downscaled_copy(gray, factor)) for factor in FACTORS]
    cases.extend((f"rotate_{angle}", *rotated_copy(gray, angle)) for angle in ANGLES)
    variants = {
        "baseline": {},
        "A": {"trilinear": True},
        "AB": {"trilinear": True, "parabolic": True},
        "B": {"parabolic": True},
    }
    scores = {}
    rows = []
    for variant, options in variants.items():
        xy, descriptors = extract_features(gray, **options)
        for name, copy, transform in cases:
            target, other = extract_features(copy, **options)
            matches = match_descriptors(descriptors, other, ratio=0.75)
            ok = correct_matches(xy, target, matches, transform, tol=2.0)
            count = int(ok.sum())
            precision = float(ok.mean()) if len(matches) else None
            scores[name, variant] = count, precision
            rows.append([index, name, variant, len(xy), len(target), len(matches), count, precision])
            image = draw_matches(gray, copy, xy, target, matches, correct=ok)
            panel = cv2.copyMakeBorder(image, 55, 0, 0, 0, cv2.BORDER_CONSTANT)
            rate = f"{precision:.1%}" if precision is not None else "n/a"
            title = f"{name} | {variant} | correct {count}/{len(matches)} | precision {rate}"
            cv2.putText(panel, title, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                        (255, 255, 255), 1, cv2.LINE_AA)
            legend = "A: trilinear   B: parabolic peak   |   green: error < 2 px   pink: rejected"
            cv2.putText(panel, legend, (12, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                        (220, 220, 220), 1, cv2.LINE_AA)
            save_image(output / f"{name}_{variant}.png", panel)

    with (output / "descriptor_comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame", "case", "variant", "source_features", "target_features",
                         "matches", "correct_matches", "precision"])
        writer.writerows(rows)

    with (output / "descriptor_changes.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case", "before", "after", "delta_correct", "delta_precision_pp"])
        for name, _, _ in cases:
            for before, after in (("baseline", "A"), ("A", "AB"), ("AB", "B"), ("AB", "A")):
                n0, p0 = scores[name, before]
                n1, p1 = scores[name, after]
                delta = None if p0 is None or p1 is None else 100 * (p1 - p0)
                writer.writerow([name, before, after, n1 - n0, delta])
    print(f"E1b tables and figures saved to {output}")


def required_ransac_iterations(inlier_ratio, confidence):
    """Estimate the number of RANSAC draws from the inlier ratio."""
    if inlier_ratio == 0:
        return math.inf
    if inlier_ratio == 1:
        return 1
    return math.ceil(math.log1p(-confidence) / math.log1p(-(inlier_ratio ** 4)))


def run_e2(images, features, output):
    """Compare ratio thresholds with fixed 4-point RANSAC settings."""
    if len(images) < 2:
        raise ValueError("E2 requires at least two adjacent frames.")

    confidence = 0.99
    rows = []
    for ratio in (None, 0.6, 0.75, 0.9):
        label = "off" if ratio is None else f"{ratio:g}"
        for i, pair in enumerate(match_adjacent_pairs(features, ratio=ratio)):
            key = f"{i:03}_{i + 1:03}"
            xy_a, xy_b = features[i][0], features[i + 1][0]
            mask = None
            status = "ok"
            if len(pair) < 4:
                status = "fewer than four matches"
            else:
                try:
                    _, mask = ransac_homography(
                        xy_a[pair[:, 0]], xy_b[pair[:, 1]],
                        iterations=2000, threshold=3.0, normalize=True, seed=42,
                    )
                except ValueError as error:
                    status = str(error)

            if mask is None:
                rows.append([key, label, len(pair), "", "", confidence, "", status])
                summary = f"{len(pair)} matches | no model"
            else:
                count = int(mask.sum())
                fraction = count / len(pair)
                needed = required_ransac_iterations(fraction, confidence)
                rows.append([key, label, len(pair), count, fraction, confidence, needed, status])
                summary = f"{count}/{len(pair)} inliers ({fraction:.1%}) | N99 = {needed}"

            preview = draw_matches(images[i], images[i + 1], xy_a, xy_b, pair, correct=mask)
            panel = cv2.copyMakeBorder(preview, 56, 0, 0, 0, cv2.BORDER_CONSTANT)
            cv2.putText(panel, f"{key} | ratio {label} | {summary}", (12, 23),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
            legend = "Green: RANSAC inliers | Pink: rejected" if mask is not None else status
            cv2.putText(panel, legend, (12, 45), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (220, 220, 220), 1, cv2.LINE_AA)
            save_image(output / f"{key}_ratio_{label}.png", panel)
            print(f"{key} | ratio {label} | {summary}")

    with (output / "ratio_test.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "pair", "ratio", "matches", "ransac_inliers", "inlier_ratio",
            "confidence", "estimated_iterations", "status",
        ])
        writer.writerows(rows)
    print(f"E2 tables and figures saved to {output}")


def draw_e3_panel(image, observed, projected, title):
    """Show checkpoint residuals in the destination image at actual scale."""
    panel = cv2.copyMakeBorder(image, 55, 0, 0, 0, cv2.BORDER_CONSTANT)
    cv2.putText(panel, title, (12, 23), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(panel, "Green circle: manual point | Magenta mark: projected point",
                (12, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA)
    height, width = image.shape[:2]
    for i, (target, predicted) in enumerate(zip(observed, projected), 1):
        x, y = map(int, np.rint(target))
        point = (x, y + 55)
        # Limit coordinates to a safe range before drawing the error line.
        if np.isfinite(predicted).all():
            px, py = map(int, np.rint(np.clip(predicted, [-width, -height], [2*width, 2*height])))
            tip = (px, py + 55)
            visible, start, end = cv2.clipLine((0, 55, width, height), point, tip)
            if visible:
                cv2.line(panel, start, end, (255, 70, 255), 2, cv2.LINE_AA)
            if 0 <= px < width and 0 <= py < height:
                cv2.drawMarker(panel, tip, (255, 70, 255), cv2.MARKER_CROSS, 9, 1)
        cv2.circle(panel, point, 5, (70, 255, 60), 1, cv2.LINE_AA)
        cv2.putText(panel, str(i), (max(0, min(x + 8, width - 16)), min(y + 68, height + 50)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (70, 255, 60), 2, cv2.LINE_AA)
    return panel


def run_e3(images, features, matches, checkpoint_path, output):
    """Compare four homography variants on independent manual checkpoints."""
    checkpoints = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    keys = [f"{i}-{i + 1}" for i in range(len(matches))]
    if not keys or not isinstance(checkpoints, dict) or set(checkpoints) != set(keys):
        raise ValueError("The checkpoint JSON must contain one entry per adjacent frame pair.")

    rows = []
    for i, (key, pair) in enumerate(zip(keys, matches)):
        points = np.asarray(checkpoints[key], dtype=np.float64)
        if points.shape != (5, 4) or not np.isfinite(points).all():
            raise ValueError(f"Pair {key} requires five finite [x, y, x', y'] entries.")

        check_src, check_dst = points[:, :2], points[:, 2:]
        for coords, image in ((check_src, images[i]), (check_dst, images[i + 1])):
            if np.any(coords < 0) or np.any(coords >= image.shape[:2][::-1]):
                raise ValueError(f"Pair {key} has a checkpoint outside the image bounds.")

        src = features[i][0][pair[:, 0]]
        dst = features[i + 1][0][pair[:, 1]]
        panels = []
        for normalize in (False, True):
            try:
                sample, refit, inliers = fit_homography_with_refit(
                    src, dst, iterations=2000, threshold=3.0, normalize=normalize, seed=42
                )
            except (ValueError, np.linalg.LinAlgError) as error:
                raise ValueError(f"E3 {key}, normalize={normalize}: {error}") from error

            label = "on" if normalize else "off"
            condition_panels = []
            for model, H in (("4-point", sample), ("refit", refit)):
                errors = reprojection_errors(H, check_src, check_dst)
                mean = errors.mean()
                rows.append([key, label, model, len(pair), int(inliers.sum()), *errors, mean])
                title = f"Normalize {label} | {model} | Mean error {mean:.2f} px"
                condition_panels.append(draw_e3_panel(
                    images[i + 1], check_dst, project_points(H, check_src), title
                ))
                print(f"{key}: {title}")
            panels.append(np.hstack(condition_panels))

        save_image(output / f"{key}_reprojection.png", np.vstack(panels))

    table = output / "reprojection_errors.csv"
    with table.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "pair", "normalization", "model", "matches", "ransac_inliers",
            *(f"point_{i}_px" for i in range(1, 6)), "mean_error_px",
        ])
        writer.writerows(rows)
    print(f"E3 tables and figures saved to {output}")


def run_e4(features, matches, output):
    """Compare inlier counts across iteration limits, thresholds, and random seeds."""
    if not matches:
        raise ValueError("E4 requires at least two adjacent frames.")

    budgets = (20, 100, 500)
    thresholds = (1.0, 3.0, 10.0)
    seeds = range(10)
    runs = []
    summary = []
    for i, pair in enumerate(matches):
        key = f"{i:03}_{i + 1:03}"
        src = features[i][0][pair[:, 0]]
        dst = features[i + 1][0][pair[:, 1]]
        panel = np.full((254, 840, 3), 28, dtype=np.uint8)
        cv2.putText(panel, f"{key} | {len(pair)} matches | ratio 0.75",
                    (14, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(panel, "Mean / sample variance of inlier count (10 seeds)",
                    (14, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)
        for col, threshold in enumerate(thresholds):
            cv2.putText(panel, f"Threshold {threshold:g} px", (165 + col * 220, 87),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)

        for row, budget in enumerate(budgets):
            y = 102 + row * 48
            cv2.putText(panel, f"{budget} draws", (14, y + 29),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.57, (255, 255, 255), 1, cv2.LINE_AA)
            for col, threshold in enumerate(thresholds):
                counts = []
                for seed in seeds:
                    count = ""
                    status = "ok"
                    try:
                        _, mask = ransac_homography(
                            src, dst, iterations=budget, threshold=threshold,
                            normalize=True, seed=seed,
                        )
                    except ValueError as error:
                        status = str(error)
                    else:
                        count = int(mask.sum())
                        counts.append(count)
                    runs.append([key, len(pair), budget, threshold, seed, count, status])

                mean = float(np.mean(counts)) if counts else ""
                variance = float(np.var(counts, ddof=1)) if len(counts) > 1 else ""
                summary.append([key, len(pair), budget, threshold, len(counts), mean, variance])
                mean_text = f"{mean:.2f}" if mean != "" else "n/a"
                var_text = f"{variance:.2f}" if variance != "" else "n/a"
                x = 165 + col * 220
                fraction = mean / len(pair) if counts else 0.0
                color = (45, 64 + int(150 * fraction), 55)
                cv2.rectangle(panel, (x, y), (x + 209, y + 42), color, -1)
                cv2.putText(panel, f"{mean_text} / {var_text} ({len(counts)}/10)",
                            (x + 8, y + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                            (255, 255, 255), 1, cv2.LINE_AA)
        save_image(output / f"{key}_ransac_grid.png", panel)

    tables = (
        ("ransac_runs.csv", ["pair", "matches", "iterations", "threshold_px", "seed",
                             "inliers", "status"], runs),
        ("ransac_summary.csv", ["pair", "matches", "iterations", "threshold_px",
                                "successful_runs", "mean_inliers", "sample_variance_inliers"],
         summary),
    )
    for filename, header, rows in tables:
        with (output / filename).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)
    print(f"E4 tables and figures saved to {output}")


def run_e5(images, pairwise_H, output):
    """Count holes in the same projected region for all warping methods."""
    if not pairwise_H:
        raise ValueError("E5 requires at least two adjacent frames.")

    rows = []
    for i, H in enumerate(pairwise_H):
        key = f"{i:03}_{i + 1:03}"
        source = images[i]
        shape, (canvas_H,) = compute_canvas([source], [H])
        nearest, footprint = warp_inverse(
            source, canvas_H, shape, interpolation="nearest",
        )
        total = np.count_nonzero(footprint)
        if total == 0:
            raise ValueError(f"The projected source region has no destination pixels for E5 pair {key}.")

        # This mask depends only on which pixel centers map inside the source.
        for direction, warp in (("forward", warp_forward), ("inverse", warp_inverse)):
            for interpolation in ("nearest", "bilinear"):
                if direction == "inverse" and interpolation == "nearest":
                    warped, valid = nearest, footprint
                else:
                    warped, valid = warp(source, canvas_H, shape, interpolation=interpolation)
                holes = footprint & ~valid
                count = np.count_nonzero(holes)
                outside = np.count_nonzero(valid & ~footprint)
                rows.append([key, direction, interpolation, shape[1], shape[0],
                             total, count, count / total, outside])

                # Display only the evaluated footprint, with holes in magenta.
                panel = np.zeros((shape[0] + 52, shape[1], 3), dtype=np.uint8)
                body = panel[52:]
                covered = footprint & valid
                body[covered] = np.clip(np.rint(warped[covered]), 0, 255).astype(np.uint8)
                body[holes] = (255, 0, 255)
                label = f"{key} | {direction} / {interpolation} | {count:,}/{total:,} holes"
                cv2.putText(panel, label, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                            (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(panel, "Magenta: holes inside projected source footprint",
                            (12, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220),
                            1, cv2.LINE_AA)
                save_image(output / f"{key}_{direction}_{interpolation}.png", panel)
                print(label)

    with (output / "warp_holes.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["pair", "direction", "interpolation", "canvas_width", "canvas_height",
                         "footprint_pixels", "holes", "hole_fraction", "filled_outside_pixels"])
        writer.writerows(rows)
    print(f"E5 tables and figures saved to {output}")


def run_e6(images, pairwise_H, output):
    """Compare seams and ghosting using the same warped frames."""
    if not pairwise_H:
        raise ValueError("E6 requires at least two adjacent frames.")

    rows = []
    for i, H in enumerate(pairwise_H):
        key = f"{i:03}_{i + 1:03}"
        pair = images[i:i + 2]
        shape, transforms = compute_canvas(pair, [H, np.eye(3)])
        warped = [warp_inverse(image, transform, shape) for image, transform in zip(pair, transforms)]
        if any(not mask.any() for _, mask in warped):
            raise ValueError(f"E6 pair {key} has a warped frame with no valid pixels.")
        (left, mask_left), (right, mask_right) = sorted(
            warped, key=lambda item: np.nonzero(item[1])[1].mean(),
        )
        overlap = mask_left & mask_right
        y, x = np.nonzero(overlap)
        if not len(x):
            raise ValueError(f"The warped frames in E6 pair {key} have no valid overlap.")

        # Use the same crop around the seam for every blend width.
        center_y = int(np.median(y))
        columns = np.flatnonzero(overlap[center_y])
        if not len(columns):
            center_y = int(y[np.argmin(np.abs(y - center_y))])
            columns = np.flatnonzero(overlap[center_y])
        center_x = (columns[0] + columns[-1]) // 2
        crop_h, crop_w = min(420, shape[0]), min(640, shape[1])
        top = int(np.clip(center_y - crop_h // 2, 0, shape[0] - crop_h))
        start = int(np.clip(center_x - crop_w // 2, 0, shape[1] - crop_w))
        crop = np.s_[top:top + crop_h, start:start + crop_w]
        panels = []
        zeros = np.zeros(shape, dtype=bool)
        for width in (0, 10, 50, 200, None):
            label = "full" if width is None else str(width)
            result, _ = blend_linear(left, mask_left, right, mask_right, band_width=width)
            save_image(output / f"{key}_band_{label}.png", result)

            # Blend one and zero to recover the left image weight.
            alpha, _ = blend_linear(mask_left, mask_left, zeros, mask_right, band_width=width)
            mixed = int(np.count_nonzero(overlap & (alpha > 0) & (alpha < 1)))
            rows.append([key, label, shape[1], shape[0], len(x), mixed, mixed / len(x),
                         start, top, crop_w, crop_h])
            preview = np.clip(np.rint(result[crop]), 0, 255).astype(np.uint8)
            panel = cv2.copyMakeBorder(preview, 34, 0, 0, 0, cv2.BORDER_CONSTANT)
            title = "Full overlap" if width is None else f"{width} px"
            cv2.putText(panel, f"{title} | {mixed:,} mixed pixels (whole canvas)", (12, 23),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            panels.append(panel)

        blank = np.zeros_like(panels[0])
        comparison = np.vstack([np.hstack([a, b]) for a, b in
                                zip(panels[::2], (panels[1], panels[3], blank))])
        save_image(output / f"{key}_seam_comparison.png", comparison)

    with (output / "blend_widths.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["pair", "band_width_px", "canvas_width", "canvas_height",
                         "overlap_pixels", "mixed_pixels", "mixed_fraction",
                         "crop_x", "crop_y", "crop_width", "crop_height"])
        writer.writerows(rows)
    print(f"E6 tables and figures saved to {output}")


def run_e7(video, checkpoint_path, output):
    """Compare reprojection error at the last frame across sampling intervals."""
    checkpoints = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    start, end = checkpoints.get("start_frame"), checkpoints.get("end_frame")
    long_side = checkpoints.get("long_side")
    intervals = (5, 15, 30, 60)
    if (type(start) is not int or type(end) is not int or start < 0 or end <= start
            or (end - start) % math.lcm(*intervals)):
        raise ValueError("The E7 endpoints must be separated by a positive multiple of 60 frames.")
    if type(long_side) is not int or long_side <= 0:
        raise ValueError("E7 requires a positive integer for long_side.")
    points = np.asarray(checkpoints.get("points"), dtype=np.float64)
    if points.shape != (5, 4) or not np.isfinite(points).all():
        raise ValueError("E7 requires five finite endpoint correspondences.")

    capture = cv2.VideoCapture(str(video))
    features = {}
    endpoint_images = {}
    try:
        for index in range(end + 1):
            ok, frame = capture.read()
            if not ok:
                raise OSError(f"Could not read E7 source frame {index} from {video}.")
            if index < start or (index - start) % min(intervals):
                continue
            frame = downsample(frame, long_side)
            if index in (start, end):
                endpoint_images[index] = frame
            features[index] = extract_features(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    finally:
        capture.release()

    source, observed = points[:, :2], points[:, 2:]
    for xy, index in ((source, start), (observed, end)):
        if np.any(xy < 0) or np.any(xy >= endpoint_images[index].shape[:2][::-1]):
            raise ValueError(f"E7 frame {index} has a checkpoint outside the image bounds.")

    pair_rows, summary, panels = [], [], []
    for step in intervals:
        indices = range(start, end + 1, step)
        adjacent_features = [features[i] for i in indices]
        matches = match_adjacent_pairs(adjacent_features)
        transforms, counts = [], []
        for j, (first, second, pair) in enumerate(zip(indices, indices[1:], matches)):
            try:
                fitted, masks = estimate_pairwise_homographies(
                    adjacent_features[j:j + 2], [pair],
                )
            except ValueError as error:
                pair_rows.append([step, first, second, len(pair), "", "", str(error)])
                continue
            transforms.append(fitted[0])
            count = int(masks[0].sum())
            counts.append(count)
            pair_rows.append([step, first, second, len(pair), count, count / len(pair), "ok"])

        complete = len(transforms) == len(matches)
        mean_inliers = float(np.mean(counts)) if counts else ""
        errors = [""] * len(points)
        mean_error = ""
        if complete:
            H = chain_homographies(transforms, len(transforms))[0]
            projected = project_points(H, source)
            errors = reprojection_errors(H, source, observed)
            mean_error = float(errors.mean())
            title = f"Interval {step} | {len(matches)} links | endpoint error {mean_error:.2f} px"
        else:
            projected = np.full_like(observed, np.nan)
            title = f"Interval {step} | chain failed ({len(transforms)}/{len(matches)} links)"
        summary.append([step, start, end, len(matches), len(transforms), mean_inliers,
                        *errors, mean_error])
        panels.append(draw_e3_panel(endpoint_images[end], observed, projected, title))
        print(title)

    save_image(output / "endpoint_reprojection.png",
               np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])]))
    save_image(output / "endpoint_source.png", draw_e3_panel(
        endpoint_images[start], source, np.full_like(source, np.nan),
        f"Source frame {start} | numbered reference points",
    ))
    tables = (
        ("inliers_per_pair.csv", ["interval", "source_frame", "destination_frame",
                                  "matches", "inliers", "inlier_ratio", "status"], pair_rows),
        ("accumulated_error.csv", ["interval", "start_frame", "end_frame", "pair_count",
                                   "successful_pairs", "mean_pair_inliers",
                                   *(f"point_{i}_px" for i in range(1, 6)), "mean_error_px"], summary),
    )
    for filename, header, rows in tables:
        with (output / filename).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)
    print(f"E7 tables and figures saved to {output}")


def projected_frame_area(image, H):
    """Return the area of the quadrilateral of transformed corner pixel centers."""
    height, width = image.shape[:2]
    corners = np.array([
        [0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1],
    ])
    projected = project_points(H, corners)
    x, y = (projected - projected[0]).T
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def run_e8(images, pairwise_H, output):
    """Use the same pairwise models to compare the first and middle references."""
    if len(images) < 2:
        raise ValueError("E8 requires at least two frames.")

    rows = []
    for label, reference in (("first", 0), ("middle", len(images) // 2)):
        panorama, _ = build_panorama(images, pairwise_H, reference)
        shape = panorama.shape[:2]
        # Canvas translation does not affect polygon area.
        transforms = chain_homographies(pairwise_H, reference)
        save_image(output / f"reference_{label}.png", panorama)
        for index in (0, len(images) - 1):
            height, width = images[index].shape[:2]
            source_area = (width - 1) * (height - 1)
            if source_area <= 0:
                raise ValueError(f"The source quadrilateral for E8 frame {index} has zero area.")
            area = projected_frame_area(images[index], transforms[index])
            rows.append([label, reference, index, source_area, area, area / source_area,
                         shape[1], shape[0], shape[0] * shape[1]])

    with (output / "reference_comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["reference", "reference_frame", "end_frame", "source_area_px2",
                         "projected_area_px2", "area_ratio", "canvas_width",
                         "canvas_height", "canvas_pixels"])
        writer.writerows(rows)
    print(f"E8 tables and figures saved to {output}")


def run_e9(images, features, matches, checkpoint_path, output):
    """Save the current E9 results and clear outdated E9 figures."""
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".e9-", dir=output) as temporary:
        staging = Path(temporary)
        write_e9_diagnostics(images, features, matches, checkpoint_path, staging)
        generated = {path.name for path in staging.iterdir()}
        if (output / "pipeline_status.csv").is_file():
            optional_outputs = {"panorama.png", "checkpoint_errors.csv"}
            frame_figures = re.compile(
                r"(?:frame_\d{3,}_features|\d{3,}_\d{3,}_matches|\d+-\d+_checkpoints)\.png"
            )
            for path in output.iterdir():
                if (path.is_file() and path.name not in generated
                        and (path.name in optional_outputs or frame_figures.fullmatch(path.name))):
                    path.unlink()
        for path in staging.iterdir():
            path.replace(output / path.name)
    print(f"E9 tables and figures saved to {output}")


def write_e9_diagnostics(images, features, matches, checkpoint_path, output):
    """Run the baseline on Set 2 and record any failure."""
    if not matches:
        raise ValueError("E9 requires at least two adjacent frames.")

    for i, (image, (xy, _)) in enumerate(zip(images, features)):
        save_image(output / f"frame_{i:03}_features.png", draw_keypoints(image, xy))

    stage = "homography"
    pairwise_H, inliers = [], []
    fit_error = ""
    try:
        pairwise_H, inliers = estimate_pairwise_homographies(features, matches)
    except (ValueError, np.linalg.LinAlgError) as error:
        fit_error = str(error)

    pair_rows = []
    for i, pair in enumerate(matches):
        key = f"{i:03}_{i + 1:03}"
        xy_a, xy_b = features[i][0], features[i + 1][0]
        mask = inliers[i] if inliers else None
        preview = draw_matches(images[i], images[i + 1], xy_a, xy_b, pair, correct=mask)
        panel = cv2.copyMakeBorder(preview, 42, 0, 0, 0, cv2.BORDER_CONSTANT)
        label = (f"{int(mask.sum())}/{len(pair)} inliers | green: inlier, pink: rejected"
                 if mask is not None else f"{len(pair)} matches | no fitted homography")
        cv2.putText(panel, f"{key} | {label}", (12, 26), cv2.FONT_HERSHEY_SIMPLEX,
                    0.62, (255, 255, 255), 1, cv2.LINE_AA)
        save_image(output / f"{key}_matches.png", panel)
        count = int(mask.sum()) if mask is not None else ""
        unique = len(np.unique(pair[mask, 1])) if mask is not None else ""
        pair_rows.append([key, len(xy_a), len(xy_b), len(pair), count,
                          count / len(pair) if mask is not None else "", unique])
    with (output / "pair_diagnostics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["pair", "source_features", "destination_features", "matches",
                         "inliers", "inlier_ratio", "unique_inlier_destinations"])
        writer.writerows(pair_rows)

    reference = len(images) // 2
    canvas_shape = None
    failure = fit_error
    if not failure:
        try:
            stage = "chaining"
            transforms = chain_homographies(pairwise_H, reference)
            stage = "canvas"
            canvas_shape, _ = compute_canvas(images, transforms)
            stage = "warp_and_blend"
            panorama, _ = build_panorama(images, pairwise_H, reference)
        except (ValueError, np.linalg.LinAlgError, cv2.error) as error:
            failure = str(error)
        else:
            save_image(output / "panorama.png", panorama)
            stage = "complete"

    with (output / "pipeline_status.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["reference_frame", "status", "stage", "detail", "canvas_width", "canvas_height"])
        height, width = canvas_shape if canvas_shape is not None else ("", "")
        writer.writerow([reference, "failed" if failure else "ok", stage, failure, width, height])

    if checkpoint_path.is_file() and pairwise_H:
        checkpoints = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        rows = []
        for i, H in enumerate(pairwise_H):
            key = f"{i}-{i + 1}"
            points = np.asarray(checkpoints[key], dtype=np.float64)
            if points.shape != (5, 4) or not np.isfinite(points).all():
                raise ValueError(f"E9 pair {key} requires five finite [x, y, x′, y′] entries.")
            source, target = points[:, :2], points[:, 2:]
            for xy, image in ((source, images[i]), (target, images[i + 1])):
                if np.any(xy < 0) or np.any(xy >= image.shape[:2][::-1]):
                    raise ValueError(f"E9 pair {key} has a checkpoint outside the image bounds.")
            projected = project_points(H, source)
            errors = reprojection_errors(H, source, target)
            for k, (delta, error) in enumerate(zip(target - source, errors), 1):
                rows.append([key, k, *delta, error])
            panel = draw_e3_panel(images[i + 1], target, projected,
                                  f"{key} | baseline H | manual mean error {errors.mean():.2f} px")
            save_image(output / f"{key}_checkpoints.png", panel)
        with (output / "checkpoint_errors.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["pair", "checkpoint", "dx_px", "dy_px", "reprojection_error_px"])
            writer.writerows(rows)

    if failure:
        print(f"The E9 baseline failed at the {stage} stage. {failure}")


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, help="extracted-frame directory")
    parser.add_argument("--out", type=Path, help="panorama image path or experiment folder")
    parser.add_argument("--experiment", choices=("E1a", "E1b", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9"), type=str.capitalize)
    parser.add_argument("--checkpoints", type=Path, help="E1a, E3, E7 or E9 checkpoint JSON")
    parser.add_argument("--video", type=Path, help="original input video for E7")
    parser.add_argument(
        "--save-stages", action="store_true",
        help="save keypoint, match and warped-frame previews beside the panorama",
    )
    args = parser.parse_args()
    frames = args.frames or root / "data/final" / ("set2" if args.experiment == "E9" else "set1")
    if args.experiment:
        output = args.out or root / "results" / args.experiment
    else:
        output = args.out or root / "results/final_set1_panorama.jpg"
    stage_dir = output.with_name(f"{output.stem}_stages") if args.save_stages else None

    try:
        if args.experiment == "E7":
            run_e7(args.video or root / "set1.MOV",
                   args.checkpoints or frames / "e7_checkpoints_verified.json", output)
            return

        images = load_frames(frames)
        if args.experiment == "E1b":
            run_e1b(images, output)
            return

        if args.experiment == "E1a":
            run_e1a(images, args.checkpoints or frames / "checkpoints_e3_verified.json", output)
            return

        features = [extract_features(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)) for image in images]
        if args.experiment == "E2":
            run_e2(images, features, output)
            return

        matches = match_adjacent_pairs(features)
        if args.experiment == "E9":
            run_e9(images, features, matches, args.checkpoints or frames / "checkpoints.json", output)
            return

        if args.experiment == "E4":
            run_e4(features, matches, output)
            return

        if args.experiment == "E3":
            checkpoint_path = args.checkpoints or frames / "checkpoints_e3_verified.json"
            run_e3(images, features, matches, checkpoint_path, output)
            return

        pairwise_H, inliers = estimate_pairwise_homographies(features, matches)
        if args.experiment == "E5":
            run_e5(images, pairwise_H, output)
            return
        if args.experiment == "E6":
            run_e6(images, pairwise_H, output)
            return
        if args.experiment == "E8":
            run_e8(images, pairwise_H, output)
            return

        for i, (pair, mask) in enumerate(zip(matches, inliers)):
            print(f"{i:03} → {i + 1:03} | {len(pair)} matches, {np.count_nonzero(mask)} inliers")

        if stage_dir is not None:
            save_feature_previews(stage_dir, images, features, matches, inliers)

        reference = len(images) // 2
        panorama, _ = build_panorama(images, pairwise_H, reference, stage_dir=stage_dir)
        save_image(output, panorama)
    except (OSError, ValueError, np.linalg.LinAlgError, cv2.error) as error:
        parser.exit(1, f"{args.experiment or 'Panorama stitching'} failed. {error}\n")

    height, width = panorama.shape[:2]
    print(f"{len(images)} frames | Reference {reference:03} | Canvas {width} × {height} px")
    print(f"Saved to {output}")
    if stage_dir is not None:
        print(f"Stage images saved to {stage_dir}")


if __name__ == "__main__":
    main()
