#!/usr/bin/env python3
"""
Filters the correspondence file to only RANSAC inliers, then re-solves the
extrinsic matrix and saves it to camera_extrinsic_calibration.yaml.

Usage:
    python3 clean_correspondences.py
"""

import os
import yaml
import numpy as np
import cv2

BASE      = os.path.dirname(os.path.abspath(__file__))
CORR_FILE = os.path.join(BASE, "data",   "ros2_camera_lidar_fusion_correspondences.txt")
INTRINSIC = os.path.join(BASE, "config", "camera_intrinsic_calibration.yaml")
EXTRINSIC = os.path.join(BASE, "config", "camera_extrinsic_calibration.yaml")


def load_correspondences(path):
    rows, pts_2d, pts_3d = [], [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split(',')
            if len(parts) != 5:
                continue
            u, v, x, y, z = map(float, parts)
            rows.append(line)
            pts_2d.append([u, v])
            pts_3d.append([x, y, z])
    return rows, np.array(pts_2d, dtype=np.float64), np.array(pts_3d, dtype=np.float64)


def load_intrinsics(path):
    with open(path) as f:
        d = yaml.safe_load(f)
    K    = np.array(d['camera_matrix']['data'],          dtype=np.float64).reshape(3, 3)
    dist = np.array(d['distortion_coefficients']['data'], dtype=np.float64).reshape(1, -1)
    return K, dist


rows, pts_2d, pts_3d = load_correspondences(CORR_FILE)
K, dist = load_intrinsics(INTRINSIC)
n = len(pts_2d)
print(f"Loaded {n} correspondences.")

# RANSAC to find inliers
success, rvec, tvec, inliers = cv2.solvePnPRansac(
    pts_3d, pts_2d, K, dist,
    reprojectionError=5.0, confidence=0.999,
    flags=cv2.SOLVEPNP_ITERATIVE
)
if not success or inliers is None:
    print("ERROR: solvePnPRansac failed.")
    raise SystemExit(1)

inlier_idx = inliers.ravel()
print(f"RANSAC inliers: {len(inlier_idx)} / {n}")
print(f"Inlier row indices: {inlier_idx.tolist()}")

# Refine
rvec, tvec = cv2.solvePnPRefineLM(
    pts_3d[inlier_idx], pts_2d[inlier_idx], K, dist, rvec, tvec
)

# Reprojection error on inliers
proj, _ = cv2.projectPoints(pts_3d[inlier_idx], rvec, tvec, K, dist)
proj = proj.reshape(-1, 2)
errors = np.linalg.norm(pts_2d[inlier_idx] - proj, axis=1)
print(f"Reprojection error — mean: {errors.mean():.2f} px, max: {errors.max():.2f} px")

# Save cleaned correspondence file
clean_path = CORR_FILE.replace(".txt", "_clean_new.txt")
with open(clean_path, 'w') as f:
    f.write("# u, v, x, y, z  (RANSAC inliers only)\n")
    for i in inlier_idx:
        f.write(rows[i] + "\n")
print(f"Cleaned correspondences saved to: {clean_path}")

# Save extrinsic matrix
R, _ = cv2.Rodrigues(rvec)
T = np.eye(4, dtype=np.float64)
T[:3, :3] = R
T[:3, 3]  = tvec.ravel()

with open(EXTRINSIC, 'w') as f:
    yaml.dump({"extrinsic_matrix": T.tolist()}, f, sort_keys=False)
print(f"Extrinsic matrix saved to: {EXTRINSIC}")
print(f"\nMatrix:\n{np.round(T, 4)}")
