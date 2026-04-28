#!/usr/bin/env python3
"""
Diagnose the quality of LiDAR-camera correspondences and reprojection error.

Usage:
    python3 check_correspondences.py

Reads:
    data/ros2_camera_lidar_fusion_correspondences.txt
    config/camera_intrinsic_calibration.yaml
    config/camera_extrinsic_calibration.yaml  (optional, for error on existing matrix)
"""

import os
import yaml
import numpy as np
import cv2

# ── paths (edit if running from a different directory) ────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
CORR_FILE   = os.path.join(BASE, "data",   "ros2_camera_lidar_fusion_correspondences_clean.txt")
INTRINSIC   = os.path.join(BASE, "config", "camera_intrinsic_calibration.yaml")
EXTRINSIC   = os.path.join(BASE, "config", "camera_extrinsic_calibration.yaml")
IMAGE_W, IMAGE_H = 640, 480
# ──────────────────────────────────────────────────────────────────────────────


def load_correspondences(path):
    pts_2d, pts_3d = [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split(',')
            if len(parts) != 5:
                continue
            u, v, x, y, z = map(float, parts)
            pts_2d.append([u, v])
            pts_3d.append([x, y, z])
    return np.array(pts_2d, dtype=np.float64), np.array(pts_3d, dtype=np.float64)


def load_intrinsics(path):
    with open(path) as f:
        d = yaml.safe_load(f)
    K = np.array(d['camera_matrix']['data'], dtype=np.float64).reshape(3, 3)
    dist = np.array(d['distortion_coefficients']['data'], dtype=np.float64).reshape(1, -1)
    return K, dist


def load_extrinsic(path):
    with open(path) as f:
        d = yaml.safe_load(f)
    return np.array(d['extrinsic_matrix'], dtype=np.float64)


def reprojection_errors(pts_3d, pts_2d, rvec, tvec, K, dist):
    proj, _ = cv2.projectPoints(pts_3d, rvec, tvec, K, dist)
    proj = proj.reshape(-1, 2)
    return np.linalg.norm(pts_2d - proj, axis=1)


def section(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print('='*60)


# ── load data ─────────────────────────────────────────────────────────────────
pts_2d, pts_3d = load_correspondences(CORR_FILE)
K, dist = load_intrinsics(INTRINSIC)
n = len(pts_2d)

# ── 1. Basic counts ───────────────────────────────────────────────────────────
section("1. Correspondence count")
print(f"  Total rows : {n}")
print(f"  Minimum needed for PnP : 4   (10+ recommended for accuracy)")
if n < 4:
    print("  ERROR: not enough correspondences — cannot run PnP")
    raise SystemExit(1)

# ── 2. 2D image coverage ──────────────────────────────────────────────────────
section("2. 2D image coverage  (image is 640 x 480)")
u_min, u_max = pts_2d[:, 0].min(), pts_2d[:, 0].max()
v_min, v_max = pts_2d[:, 1].min(), pts_2d[:, 1].max()
u_spread = (u_max - u_min) / IMAGE_W * 100
v_spread = (v_max - v_min) / IMAGE_H * 100
print(f"  u range : {u_min:.0f} – {u_max:.0f}  ({u_spread:.0f}% of width)")
print(f"  v range : {v_min:.0f} – {v_max:.0f}  ({v_spread:.0f}% of height)")
if u_spread < 50 or v_spread < 50:
    print("  WARNING: poor coverage — points cluster in a small region.")
    print("           PnP needs points spread across all four quadrants.")
else:
    print("  Coverage looks reasonable.")

# ── 3. 3D point spread ────────────────────────────────────────────────────────
section("3. 3D LiDAR point spread")
for ax, label in enumerate(['x', 'y', 'z (height)']):
    lo, hi = pts_3d[:, ax].min(), pts_3d[:, ax].max()
    print(f"  {label:12s}: {lo:+.2f} to {hi:+.2f}  (range {hi-lo:.2f} m)")
if (pts_3d[:, 2].max() - pts_3d[:, 2].min()) < 0.3:
    print("  WARNING: all points at nearly the same height.")
    print("           Add features at different heights for better calibration.")

# ── 4. Duplicate / near-duplicate 3D points ───────────────────────────────────
section("4. Duplicate 3D points  (same landmark clicked multiple times)")
rounded = np.round(pts_3d, 2)          # round to 2 cm
_, inv, counts = np.unique(rounded, axis=0, return_inverse=True, return_counts=True)
duplicated_rows = np.where(counts[inv] > 1)[0]
n_unique = (counts == 1).sum() + (counts > 1).sum()
print(f"  Unique landmarks (2 cm tolerance) : {n_unique}")
print(f"  Rows that share a 3D point        : {len(duplicated_rows)}")
if len(duplicated_rows):
    print("  Duplicate rows (0-indexed):", duplicated_rows.tolist())
    print("  WARNING: clicking the same 3D point with different 2D pixels is")
    print("           contradictory and degrades PnP accuracy.")
    print("           Remove duplicates and re-click distinct features.")
else:
    print("  No duplicates found.")

# ── 5. Solve PnP (progressive solvers) and report reprojection error ──────────
section("5. PnP solve & reprojection error")

# 5a. Plain solvePnP — try multiple solvers in order of robustness
rvec, tvec = None, None
method_used = None
candidate_solvers = [
    (cv2.SOLVEPNP_SQPNP,     "SQPNP"),
    (cv2.SOLVEPNP_EPNP,      "EPNP"),
    (cv2.SOLVEPNP_ITERATIVE, "ITERATIVE"),
]
for flag, name in candidate_solvers:
    try:
        ok, rv, tv = cv2.solvePnP(pts_3d, pts_2d, K, dist, flags=flag)
        if ok:
            rvec, tvec, method_used = rv, tv, name
            break
    except cv2.error:
        continue

if rvec is None:
    print("  ERROR: every PnP solver failed. Correspondences are likely wrong order")
    print("         or the 3D points are degenerate (all collinear/coplanar).")
    raise SystemExit(1)

print(f"  Plain solvePnP succeeded with: {method_used}")

# 5b. Error distribution on the plain solution (includes every row)
all_err = reprojection_errors(pts_3d, pts_2d, rvec, tvec, K, dist)
print(f"  Error distribution over all {n} rows (no outlier rejection):")
print(f"    mean   : {all_err.mean():7.2f} px")
print(f"    median : {np.median(all_err):7.2f} px")
print(f"    p90    : {np.percentile(all_err, 90):7.2f} px")
print(f"    max    : {all_err.max():7.2f} px")

if all_err.max() > 200:
    print("  WARNING: maximum error > 200 px — at least one correspondence is")
    print("           almost certainly mis-ordered (2D point N matched to the")
    print("           wrong 3D point N). Check per-row table below.")

# 5c. RANSAC at progressively larger thresholds until one succeeds
print("\n  Trying RANSAC with progressively larger thresholds...")
best_inliers = None
best_rvec, best_tvec = None, None
best_threshold = None
for threshold in [5.0, 10.0, 20.0, 40.0, 80.0]:
    try:
        success, rv_r, tv_r, inliers = cv2.solvePnPRansac(
            pts_3d, pts_2d, K, dist,
            reprojectionError=threshold, confidence=0.999,
            flags=cv2.SOLVEPNP_EPNP
        )
    except cv2.error:
        success = False
        inliers = None
    n_in = len(inliers) if (success and inliers is not None) else 0
    print(f"    threshold {threshold:5.1f} px  ->  {n_in}/{n} inliers")
    if success and n_in >= 6:
        best_inliers = inliers.ravel()
        best_rvec, best_tvec = rv_r, tv_r
        best_threshold = threshold
        break

if best_inliers is None:
    print("\n  RANSAC could not find ≥6 mutually-consistent correspondences.")
    print("  This means most of your clicks don't agree with each other.")
    print("  Most likely causes:")
    print("    1. 2D and 3D points were picked in different orders in some pairs")
    print("    2. Clicks on the cloud landed on background/foreground instead of the feature")
    print("    3. The feature was occluded in one sensor but visible in the other")
    print("  The per-row table below ranks rows by error — the biggest outliers are")
    print("  the ones to re-pick or remove.\n")
    inlier_idx = np.arange(n)       # treat all as 'inliers' for the table only
    errors = all_err
    mean_err, max_err = all_err.mean(), all_err.max()
else:
    print(f"\n  RANSAC converged at {best_threshold:.0f} px threshold.")
    # Refine on inliers
    rvec, tvec = cv2.solvePnPRefineLM(
        pts_3d[best_inliers], pts_2d[best_inliers], K, dist, best_rvec, best_tvec
    )
    inlier_idx = best_inliers
    outlier_idx = np.setdiff1d(np.arange(n), inlier_idx)
    errors = reprojection_errors(pts_3d[inlier_idx], pts_2d[inlier_idx], rvec, tvec, K, dist)
    mean_err = errors.mean()
    max_err  = errors.max()
    print(f"  RANSAC inliers : {len(inlier_idx)} / {n}")
    if outlier_idx.size:
        print(f"  Outlier rows (0-indexed): {outlier_idx.tolist()}")
    print(f"\n  Reprojection error (inliers after refinement):")
    print(f"    mean : {mean_err:.2f} px   (target < 3 px)")
    print(f"    max  : {max_err:.2f} px")
    if mean_err < 2.0:
        print("  RESULT: Excellent calibration quality.")
    elif mean_err < 3.0:
        print("  RESULT: Good calibration quality.")
    elif mean_err < 5.0:
        print("  RESULT: Marginal — projection will be slightly off.")
    else:
        print("  RESULT: Poor — significant misalignment likely.")

# ── 6. Compare with saved extrinsic matrix (if it exists) ────────────────────
if os.path.isfile(EXTRINSIC):
    section("6. Reprojection error using saved extrinsic_matrix")
    T = load_extrinsic(EXTRINSIC)
    R_saved = T[:3, :3]
    t_saved = T[:3, 3].reshape(3, 1)
    rvec_saved, _ = cv2.Rodrigues(R_saved)
    errors_saved = reprojection_errors(pts_3d, pts_2d, rvec_saved, t_saved, K, dist)
    print(f"  mean : {errors_saved.mean():.2f} px   max : {errors_saved.max():.2f} px")
    if errors_saved.mean() > mean_err + 2.0:
        print("  WARNING: saved matrix is noticeably worse than the freshly solved one.")
        print("           Run get_extrinsic_camera_calibration to regenerate it.")
    else:
        print("  Saved matrix matches the freshly solved result — looks consistent.")

# ── 7. Per-point breakdown (sorted by error, worst first) ────────────────────
section("7. Per-correspondence error  (sorted, worst first)")
# recompute errors on all rows using the best estimate we have
final_err = reprojection_errors(pts_3d, pts_2d, rvec, tvec, K, dist)
order = np.argsort(-final_err)   # descending by error
print(f"  {'Row':>4}  {'u':>6}  {'v':>6}  {'x':>8}  {'y':>8}  {'z':>7}  {'err (px)':>10}  flag")
for idx in order:
    u, v    = pts_2d[idx]
    x, y, z = pts_3d[idx]
    e       = final_err[idx]
    if e > 50:
        flag = "<-- BAD: likely wrong-order or wrong feature"
    elif e > 10:
        flag = "<-- suspicious"
    elif e > 5:
        flag = "<-- high"
    else:
        flag = ""
    print(f"  {idx:>4}  {u:>6.1f}  {v:>6.1f}  {x:>+8.3f}  {y:>+8.3f}  {z:>+7.3f}  {e:>10.2f}  {flag}")

print("\n  To fix: delete rows flagged BAD from the correspondence file,")
print("  then re-run this script. Iterate until RANSAC inliers ≥ 80% of rows.")
