#!/usr/bin/env python3
"""
Diagnose the quality of the camera intrinsic calibration.

Loads:
    config/camera_intrinsic_calibration.yaml

If any chessboard images exist in data/ they are re-detected and the
reprojection error on those corners is reported as a quality check.

Also writes an undistortion comparison image (data/undistort_check.png)
so you can visually inspect whether the distortion model is correct —
straight edges in the scene should appear straight in the undistorted
half of the image.

Usage:
    python3 check_intrinsics.py
"""

import os
import glob
import math

import yaml
import numpy as np
import cv2

# ── paths & scene parameters ────────────────────────────────────────────────
BASE       = os.path.dirname(os.path.abspath(__file__))
INTRINSIC  = os.path.join(BASE, "config", "camera_intrinsic_calibration.yaml")
DATA_DIR   = os.path.join(BASE, "data")
CONFIG     = os.path.join(BASE, "config", "general_configuration.yaml")


def section(title):
    print(f"\n{'='*60}\n  {title}\n{'='*60}")


def load_intrinsics(path):
    with open(path) as f:
        d = yaml.safe_load(f)
    K    = np.array(d['camera_matrix']['data'],           dtype=np.float64).reshape(3, 3)
    dist = np.array(d['distortion_coefficients']['data'], dtype=np.float64).ravel()
    w    = int(d.get('image_width', 640))
    h    = int(d.get('image_height', 480))
    return K, dist, w, h


def load_chessboard_params(path):
    """Read the 7x9, 0.02m defaults from general_configuration.yaml if present."""
    if not os.path.isfile(path):
        return (7, 9), 0.02
    with open(path) as f:
        d = yaml.safe_load(f)
    try:
        cb = d['chessboard']
        rows = int(cb.get('pattern_size_rows', 7))
        cols = int(cb.get('pattern_size_cols', 9))
        sq   = float(cb.get('square_size', 0.02))
        return (rows, cols), sq
    except Exception:
        return (7, 9), 0.02


# ── load intrinsics ─────────────────────────────────────────────────────────
K, dist, W, H = load_intrinsics(INTRINSIC)

section("1. Camera matrix")
fx, fy     = K[0, 0], K[1, 1]
cx, cy     = K[0, 2], K[1, 2]
img_cx     = W / 2.0
img_cy     = H / 2.0
print(f"  Image size         : {W} x {H}")
print(f"  fx, fy             : {fx:.2f}, {fy:.2f}")
print(f"  cx, cy             : {cx:.2f}, {cy:.2f}")
print(f"  image centre       : {img_cx:.1f}, {img_cy:.1f}")
print(f"  cx/cy offset from centre : "
      f"({cx - img_cx:+.1f}, {cy - img_cy:+.1f}) px")

# principal-point sanity check
off_x = abs(cx - img_cx) / W
off_y = abs(cy - img_cy) / H
if off_x > 0.10 or off_y > 0.10:
    print("  WARNING: principal point is more than 10% off image centre.")
    print("           Usually a sign of poor chessboard coverage during intrinsic calibration.")
else:
    print("  Principal point location OK.")

# aspect ratio sanity check
ar = fx / fy
if abs(ar - 1.0) > 0.05:
    print(f"  WARNING: fx/fy = {ar:.3f}  (expected ~1.0 for square pixels).")
else:
    print(f"  fx/fy = {ar:.3f}  (OK).")

# field-of-view estimates (post-undistortion)
fov_h = 2.0 * math.degrees(math.atan(W / (2.0 * fx)))
fov_v = 2.0 * math.degrees(math.atan(H / (2.0 * fy)))
print(f"  Horizontal FoV     : {fov_h:.1f} deg")
print(f"  Vertical   FoV     : {fov_v:.1f} deg")


# ── distortion ──────────────────────────────────────────────────────────────
section("2. Distortion coefficients (plumb_bob)")
# pad to length 5 with zeros
coeffs = np.zeros(5)
coeffs[:len(dist)] = dist[:5]
k1, k2, p1, p2, k3 = coeffs
print(f"  k1 = {k1:+.4f}   k2 = {k2:+.4f}   k3 = {k3:+.4f}")
print(f"  p1 = {p1:+.4f}   p2 = {p2:+.4f}  (tangential)")

if abs(k1) > 0.5:
    print("  WARNING: |k1| > 0.5 is unusually strong — verify calibration.")
else:
    print("  Radial k1 magnitude OK.")
if abs(p1) > 0.01 or abs(p2) > 0.01:
    print("  WARNING: tangential distortion is surprisingly large.")
else:
    print("  Tangential distortion OK.")


# ── reprojection test on chessboard images (if any) ─────────────────────────
section("3. Reprojection error on saved images with chessboards")
pattern_size, square = load_chessboard_params(CONFIG)
print(f"  Looking for {pattern_size[0]}x{pattern_size[1]} board, "
      f"{square*1000:.0f} mm squares")

objp = np.zeros((pattern_size[0] * pattern_size[1], 3), dtype=np.float32)
objp[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2) * square

img_paths = sorted(glob.glob(os.path.join(DATA_DIR, "*.png")) +
                   glob.glob(os.path.join(DATA_DIR, "*.jpg")))
found = 0
per_image_errs = []
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)

for p in img_paths:
    img = cv2.imread(p)
    if img is None:
        continue
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ok, corners = cv2.findChessboardCorners(gray, pattern_size, None)
    if not ok:
        continue
    found += 1
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

    ok2, rvec, tvec = cv2.solvePnP(objp, corners, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok2:
        continue
    proj, _ = cv2.projectPoints(objp, rvec, tvec, K, dist)
    proj = proj.reshape(-1, 2)
    err = np.linalg.norm(corners.reshape(-1, 2) - proj, axis=1)
    per_image_errs.append((os.path.basename(p), err.mean(), err.max()))

if not per_image_errs:
    print("  No chessboard detected in any data/ image — skipping reprojection test.")
    print("  Capture a few chessboard photos into data/ to enable this check.")
else:
    all_means = np.array([e[1] for e in per_image_errs])
    print(f"  Chessboard detected in {found} image(s):")
    for name, m, mx in per_image_errs:
        print(f"    {name:35s}  mean {m:5.2f} px   max {mx:5.2f} px")
    print(f"  Overall mean error : {all_means.mean():.2f} px")
    if all_means.mean() > 1.0:
        print("  WARNING: >1 px mean error. Redo intrinsic calibration with 20+ images")
        print("           covering all corners and edges of the frame.")
    else:
        print("  Intrinsic calibration quality looks good.")


# ── undistortion visualisation ──────────────────────────────────────────────
section("4. Undistortion visualisation")
if img_paths:
    img = cv2.imread(img_paths[0])
    if img is not None:
        h, w = img.shape[:2]
        newK, roi = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), alpha=0.0)
        undist = cv2.undistort(img, K, dist, None, newK)
        # side-by-side with label banner
        banner_h = 22
        canvas = np.zeros((h + banner_h, 2 * w, 3), dtype=np.uint8)
        canvas[banner_h:, :w]     = img
        canvas[banner_h:, w:2*w]  = undist
        cv2.putText(canvas, "ORIGINAL",      (10, 15),  cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, "UNDISTORTED",   (w + 10, 15), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2, cv2.LINE_AA)
        out_path = os.path.join(DATA_DIR, "undistort_check.png")
        cv2.imwrite(out_path, canvas)
        print(f"  Wrote side-by-side comparison: {out_path}")
        print("  Check that straight scene edges (door frames, pole lines) are")
        print("  actually straight in the right half. If they curve, the distortion")
        print("  model is wrong and needs recalibration.")
else:
    print("  No images in data/ to visualise.")


# ── summary ─────────────────────────────────────────────────────────────────
section("5. Summary")
warnings = []
if off_x > 0.10 or off_y > 0.10:
    warnings.append("principal point off-centre")
if abs(ar - 1.0) > 0.05:
    warnings.append(f"non-square pixels (fx/fy={ar:.3f})")
if abs(k1) > 0.5:
    warnings.append(f"very strong radial distortion (k1={k1:+.3f})")
if per_image_errs and np.mean([e[1] for e in per_image_errs]) > 1.0:
    warnings.append("mean chessboard reprojection > 1 px")

if not warnings:
    print("  Intrinsic calibration looks reasonable.")
    print("  If projection is still drifting, the extrinsic (or time sync) is the cause.")
else:
    print("  ISSUES FOUND — redo intrinsic calibration if any of these apply:")
    for w_ in warnings:
        print(f"    - {w_}")
    print("\n  How to redo intrinsics:")
    print("    1. ros2 run ros2_camera_lidar_fusion get_intrinsic_camera_calibration")
    print("    2. Show the chessboard at varying angles AND positions:")
    print("       tilted left/right/up/down, near the corners of the frame,")
    print("       close to the camera AND far away. Collect 20+ images.")
