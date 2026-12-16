# NumPy panorama experiments

Run commands from the project root. The reference run used Python 3.13.9 on macOS arm64. NumPy and OpenCV versions are pinned in requirements.txt. Other video decoders or numerical backends may produce small differences.

## Setup and baseline

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

The baseline reads data/final/set1/frame_*.jpg, uses DoG, the lecture SIFT descriptor, ratio 0.75, normalized 4-point RANSAC (2000 draws, 3 px, seed 42), middle reference, inverse bilinear warping and full-overlap blending. The output is results/final_set1_panorama.jpg. Add --save-stages for intermediate images.

## Reproduce each experiment

```sh
python main.py --experiment E1a
python main.py --experiment E1b
python main.py --experiment E2
python main.py --experiment E3
python main.py --experiment E4
python main.py --experiment E5
python main.py --experiment E6
python main.py --experiment E7
python main.py --experiment E8
python main.py --experiment E9
```

Each command writes CSV and PNG files under results/<experiment>. Use --out with a separate directory to keep a second run. The baseline accepts a file path for --out.

| Experiment | Inputs and interpretation |
|---|---|
| E1a | Set 1, Harris vs DoG. Adjacent matches use a shared approximate homography from the five manual points per pair (error <3 px). Scaled copies of frame 001 use the known transform (<2 px). |
| E1b | Frame 001 and six transforms from test_pairs.py. A = trilinear voting, B = parabolic peak interpolation, AB = both. Changes are after minus before, precision in percentage points. |
| E2 | Observed inlier fraction w, estimated draws for 99% confidence using the w^4 approximation. |
| E3 | Same manually verified points as E1a, used here only to evaluate four models per pair. |
| E4 | Sample variance of inlier counts across seeds 0 through 9. |
| E5 | Holes within the projected source footprint. |
| E6 | Inspect the same crop for seams and ghosting. Mixed pixel counts measure blend coverage. |
| E7 | Reads set1.MOV from the root. Original indices 0 through 600, long side 1280, directly decoded and downsampled with the supplied helper. Errors measure five doorway points on frame 600. |
| E8 | Projected quadrilateral area divided by original area using corner pixel centers. |
| E9 | Set 2. The reference run ends at the canvas check. See pipeline_status.csv and diagnostics. A successful diagnostic run can record a failed stitch. |

## Inputs

Keep set1.MOV and set2.MOV in the root. Include the JPEGs, summary.json and manifest.csv under data/final/set1 and data/final/set2. Keep these manual annotations alongside the frames:

- data/final/set1/checkpoints_e3_verified.json for E1a and E3
- data/final/set1/e7_checkpoints_verified.json for E7
- data/final/set2/checkpoints.json for E9

To check extraction in separate directories using the course script:

```sh
python extract_frames.py set1.MOV --set 1 -o reproduced/set1
python extract_frames.py set2.MOV --set 2 -o reproduced/set2
```

The course supplied extract_frames.py and test_pairs.py. E1b uses the orientation peak and histogram interpolation ideas in D. Lowe, Distinctive Image Features from Scale-Invariant Keypoints (2004), sections 5 and 6.1. Normalized DLT follows Hartley and Zisserman, Multiple View Geometry in Computer Vision, Algorithm 4.2.
