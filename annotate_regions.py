#!/usr/bin/env python3
"""
Draws recommended correspondence regions on each saved image and marks
where existing correspondences already land.

Output: data/<name>_annotated.png  for each image pair.

Usage:
    python3 annotate_regions.py
"""

import os
import cv2
import numpy as np

BASE      = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = os.path.join(BASE, "data")
CORR_FILE = os.path.join(DATA_DIR, "ros2_camera_lidar_fusion_correspondences_clean.txt")

# ── recommended regions (label, x1, y1, x2, y2, BGR colour) ──────────────────
# Image is 640x480.  Current correspondences only cover v=161-280 (middle band).
# Regions are chosen around clearly identifiable features in this scene.
REGIONS = [
    # ── top band  (currently uncovered) ──────────────────────────────────────
    ("TOP-LEFT\nceiling corner",      0,   0, 180, 160, (0, 200, 255)),   # orange
    ("TOP-CENTER\nceiling panels",  180,   0, 460, 140, (0, 200, 255)),
    ("TOP-RIGHT\nceiling corner",   460,   0, 640, 160, (0, 200, 255)),
    # ── middle band  (partially covered already) ─────────────────────────────
    ("LEFT\nwall edge",               0, 160, 130, 320, (0, 255, 100)),   # green
    ("RIGHT\nwall edge",            510, 160, 640, 320, (0, 255, 100)),
    ("WINDOWS\ncorners",            170, 170, 480, 290, (255, 200,   0)),  # cyan
    # ── bottom band  (currently uncovered) ───────────────────────────────────
    ("BOTTOM-LEFT\nfloor/wall",       0, 320, 200, 480, (200,   0, 255)),  # magenta
    ("BOTTOM-CENTER\nfloor",        200, 320, 440, 480, (200,   0, 255)),
    ("BOTTOM-RIGHT\nfloor/wall",    440, 320, 640, 480, (200,   0, 255)),
]

# ── load existing correspondences ────────────────────────────────────────────
existing_2d = []
if os.path.isfile(CORR_FILE):
    with open(CORR_FILE) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split(',')
            if len(parts) == 5:
                existing_2d.append((float(parts[0]), float(parts[1])))

# ── annotate each image ───────────────────────────────────────────────────────
images = sorted([f for f in os.listdir(DATA_DIR) if f.endswith('.png')
                 and '_annotated' not in f])

for img_name in images:
    img_path = os.path.join(DATA_DIR, img_name)
    img = cv2.imread(img_path)
    if img is None:
        continue

    overlay = img.copy()

    # draw translucent region fills
    for label, x1, y1, x2, y2, color in REGIONS:
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)

    cv2.addWeighted(overlay, 0.25, img, 0.75, 0, img)

    # draw region borders and labels
    for label, x1, y1, x2, y2, color in REGIONS:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        for i, part in enumerate(label.split('\n')):
            cv2.putText(img, part,
                        (x1 + 4, y1 + 16 + i * 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)

    # mark existing correspondences as red circles
    for (u, v) in existing_2d:
        cv2.circle(img, (int(u), int(v)), 6, (0, 0, 255), -1)
        cv2.circle(img, (int(u), int(v)), 7, (255, 255, 255), 1)

    # legend
    cv2.putText(img, "RED = existing correspondences",
                (8, img.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1, cv2.LINE_AA)

    out_path = os.path.join(DATA_DIR, img_name.replace('.png', '_annotated.png'))
    cv2.imwrite(out_path, img)
    print(f"Saved: {out_path}")

print(f"\n{len(existing_2d)} existing correspondences marked in red.")
print("Pick NEW correspondences from the coloured regions,")
print("especially the ORANGE (top) and MAGENTA (bottom) bands which are uncovered.")
