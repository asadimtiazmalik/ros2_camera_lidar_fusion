# LiDAR-Camera Fusion Pipeline — Technical Documentation

**Stack:** ROS 2 Humble, Python 3.10, Ultralytics YOLO, Open3D, OpenCV 4.5, Hesai JT128 LiDAR

This package fuses a Hesai JT128 LiDAR with a single monocular camera to:

1. Project LiDAR points onto camera images for visualisation and validation
2. Detect persons, suspended (hanging) loads, and cranes simultaneously
3. Recover each detection's accurate 3-D position using the LiDAR cloud
4. Compute pairwise distances between persons, hanging loads, and cranes
5. Trigger danger alerts when worker–load or worker–crane distance falls below 3 m

---

## 1. Sensor Configuration

### 1.1 Camera Intrinsics

Calibrated via `get_intrinsic_camera_calibration.py` using a 7×9 chessboard with 20 mm squares (OpenCV `plumb_bob` distortion model). Stored in `config/camera_intrinsic_calibration.yaml`.

| Parameter | Value | Notes |
|---|---|---|
| Image resolution | 640 × 480 | |
| **fx** | 415.212 | focal length (px), x-axis |
| **fy** | 418.308 | focal length (px), y-axis |
| **cx** | 291.271 | principal point u |
| **cy** | 258.746 | principal point v |
| **k1** (radial) | −0.2949 | barrel distortion |
| **k2** (radial) | +0.0561 | |
| **k3** (radial) | 0.0 | |
| **p1** (tangential) | +0.0003 | |
| **p2** (tangential) | +0.0140 | mild lens decentering |
| **fx / fy ratio** | 0.993 | ≈ square pixels (good) |
| Principal-point offset | (−28.7, +18.7) px | within 5–6% of image centre (good) |

### 1.2 Field of View

Computed from the intrinsics:

| Direction | Value |
|---|---|
| **Horizontal FoV** | 75.2° |
| **Vertical FoV**   | 59.7° |
| Diagonal FoV       | ≈ 87° |

### 1.3 LiDAR (Hesai JT128)

| Parameter | Value |
|---|---|
| Topic | `/lidar_points` (`sensor_msgs/PointCloud2`) |
| Frame ID | `hesai_lidar` |
| Frame rate | 10 Hz |
| Point fields | x, y, z, intensity, ring, timestamp |
| Channels | 128 |
| Returns | strongest / last (configurable in `HesaiLidar_ROS_2.0/config/config.yaml`) |

### 1.4 Extrinsic LiDAR → Camera

Stored in `config/camera_extrinsic_calibration.yaml` as a 4×4 homogeneous matrix `T_lidar_to_cam`. Computed via `cv2.solvePnPRansac` + `solvePnPRefineLM` from manually-clicked 2D–3D correspondences.

The transform takes a point expressed in the LiDAR frame and produces the same point in the camera frame:

```
X_cam = T_lidar_to_cam · X_lidar
```

Current calibration quality (most recent run): mean reprojection error ≈ 2.6 px on RANSAC inliers.

---

## 2. Calibration Workflow

### 2.1 Capture synchronised pairs

```
ros2 run ros2_camera_lidar_fusion save_data
```

Saves time-matched pairs (`<timestamp>.png` + `<timestamp>.pcd`) into `data/`.

### 2.2 Manually pick 2D–3D correspondences

```
ros2 run ros2_camera_lidar_fusion extract_points
```

For each pair: click image features, then click the same physical features in the cloud (Open3D shift-click) **in the same order**. Correspondences are appended to `data/ros2_camera_lidar_fusion_correspondences.txt`. Already-processed pairs are auto-skipped on re-run.

### 2.3 Solve for the extrinsic

```
ros2 run ros2_camera_lidar_fusion get_extrinsic_camera_calibration
```

Runs `cv2.solvePnPRansac` (5 px reprojection threshold, 99.9% confidence) followed by Levenberg-Marquardt refinement on the inliers. Reports mean and max reprojection error and writes `config/camera_extrinsic_calibration.yaml`.

### 2.4 Verify quality

```
python3 check_correspondences.py    # full diagnostic with per-row error breakdown
python3 check_intrinsics.py         # camera matrix + distortion sanity checks
python3 clean_correspondences.py    # filters out RANSAC outliers, re-solves
```

**Targets:**

| Metric | Target |
|---|---|
| Mean reprojection error | < 3 px |
| Max reprojection error | < 10 px |
| RANSAC inliers | ≥ 80% of correspondences |
| 2D image coverage | All four quadrants |
| 3D depth spread | Multiple ranges, not a single plane |

---

## 3. LiDAR–Camera Projection (`lidar_camera_projection.py`)

Live ROS 2 node that overlays projected LiDAR points onto the camera feed.

### 3.1 Topics

| | Topic | Type |
|---|---|---|
| **Subscribes** | `/image_raw` | `sensor_msgs/Image` |
| | `/lidar_points` | `sensor_msgs/PointCloud2` |
| **Publishes** | `/camera/projected_image` | `sensor_msgs/Image` |

### 3.2 Pipeline

1. **Time-synchronised callback** via `message_filters.ApproximateTimeSynchronizer` (queue 10, slop 0.1 s)
2. **Decode point cloud** — read x, y, z directly from the PointCloud2 byte buffer using a numpy struct dtype
3. **Filter** — remove all-zero points
4. **Transform to camera frame**

   ```
   X_cam = T_lidar_to_cam · X_lidar  (homogeneous coordinates)
   ```

5. **Depth filter** — keep only points with `0.3 m < z_cam < 100 m`
6. **Projection with distortion correction**

   ```
   img_pts, _ = cv2.projectPoints(X_cam, rvec=0, tvec=0, K, dist_coeffs)
   ```

   `cv2.projectPoints` correctly applies the plumb_bob distortion model — direct `K · X` multiplication would skip distortion and produce ~10 px errors near the image edges.

7. **Render** — draw each in-bounds pixel as a 3 px green dot
8. **Publish** annotated image

### 3.3 What "good" looks like

- Scan-line rows on the floor follow the actual floor edge in the image
- Vertical objects (poles, door frames) have dot columns aligned with their image silhouette
- No systematic shift left/right/up/down across the whole image

If projection drifts on far objects but is fine up close, the rotational part of the extrinsic is slightly off — usually because the calibration correspondences didn't cover varied depths. Re-collect correspondences across multiple ranges and re-solve.

---

## 4. Suspended Load Monitor (`suspended_load_monitor.py`)

Multi-model detection node that fits 3-D oriented bounding boxes (KITTI-style) to detected persons, hanging loads, and cranes, then computes pairwise distances and danger flags.

### 4.1 Topics

| | Topic | Type |
|---|---|---|
| **Subscribes** | `/image_raw` | `sensor_msgs/Image` |
| | `/lidar_points` | `sensor_msgs/PointCloud2` |
| **Publishes** | `/hazard/image` | `sensor_msgs/Image` (annotated) |
| | `/hazard/markers` | `visualization_msgs/MarkerArray` (3-D boxes + distance lines, in `hesai_lidar` frame) |

### 4.2 YOLO Models

| Variable | Model file | Classes used |
|---|---|---|
| `PERSON_MODEL` | `yolov8n.pt` | COCO id 0 (person) |
| `HANGING_MODEL` | `/ros2_ws/src/suspended_load_v2.pt` | id 0 "Hanging Object", id 2 "Hanging Object with rope" |
| `CRANE_MODEL` | `/ros2_ws/src/crane_upd.pt` | every class whose name contains "crane" |

Confidence threshold 0.4 across all three. Crane filtering is done by **name substring** at startup, not by hard-coded ID, to remain robust to model class re-ordering.

### 4.3 Detection → 3-D pipeline (per frame)

```
PointCloud2 ─┐
             ├─► Project LiDAR to image plane (T_lidar_to_cam + cv2.projectPoints)
Camera Image ┘
                    │
                    ├─► YOLO ×3   ─►  Detection list (label, conf, bbox, category)
                    │
                    └─► For each detection:
                          1. Frustum-expansion association (find LiDAR points)
                          2. Foreground extraction (nearest-30% percentile + MAD filter)
                          3. Open3D OBB fit  ─►  8 KITTI corners
                          4. Project corners back to image  ─►  3-D wireframe overlay
```

### 4.4 Frustum-Expansion Association

Standard bbox-only point selection breaks under calibration drift. The monitor uses a progressive frustum-expansion approach (Premebida et al. 2014 / Frustum-PointNets-style):

1. Try strict bbox first (fast path)
2. If too few LiDAR points fall inside, grow the bbox in steps: `[10, 25, 50, 80, max_per_category]` px
3. At each expanded margin, run **DBSCAN** in 3-D (`eps = 0.6 m`, `min_points = 5`)
4. Score each cluster by `pixel_distance_to_bbox_centre + 3.0 · mean_depth`
5. Pick the cluster with the lowest score (closest to bbox centre **and** in foreground)

**Per-category max expansion**:

| Category | Max margin (px) | Rationale |
|---|---|---|
| `hanging` | 120 | Most affected by drift, isolated in open sky |
| `crane` | 80 | Large, distinctive |
| `person` | 25 | Tight — avoid bleeding onto neighbours |
| `other` | 40 | |

When expansion is used, the original solid bbox is augmented with a **dashed outline** showing the expanded search region, and the label gets a `[+XXpx]` tag.

### 4.5 Foreground Extraction

Once associated points are found, raw points still include background bleed-through. Two-stage filter:

1. **Nearest 30% percentile** on depth (foreground bias) — `FG_PERCENTILE = 0.30`
2. **MAD-based outlier rejection** — drop points further than `2.5 × MAD` from the foreground median

This consistently isolates the actual object even when the bbox includes wall/floor behind it.

### 4.6 Fallback Cascade

Each detection passes through up to four layers, in order:

| Layer | Source tag | When used |
|---|---|---|
| 1 | `lidar` | Points strictly inside bbox (normal case) |
| 2 | `lidar_expanded` `[+XXpx]` | Frustum expansion + DBSCAN succeeded |
| 3 | `cross_class` `[cross-cls]` | Hanging detection failed; inherits from a sibling hanging class (other label, IoU > 0.3) |
| 4 | `temporal` `[cached]` | All above failed; uses last-known-good 3-D estimate from the same category if cached within 2 s and IoU > 0.3 |
| Fail | `(no lidar)` | All four layers failed |

The cache (`self.last_known`) is updated only from real LiDAR hits (`lidar` / `lidar_expanded`), not from inherited entries — preventing drift from accumulating across frames.

### 4.7 KITTI-Style 3-D Bounding Box

For each detection the monitor:

1. Fits an Open3D `OrientedBoundingBox` to the foreground points (in LiDAR frame)
2. Extracts the 8 corner points
3. Reorders them as bottom-4 (sorted by angle around centroid) then top-4
4. Projects each corner back to the image via `T_lidar_to_cam` + `cv2.projectPoints`
5. Draws 12 wireframe edges + a diagonal X on the front face for orientation cue
6. Publishes the same corners as `Marker.LINE_LIST` for RViz

### 4.8 Pairwise Distances

For each frame, three pair sets are computed in 3-D Euclidean distance (LiDAR frame):

| Pair | Danger-checked | Visual |
|---|---|---|
| person ↔ hanging | yes (< 3 m) | red line if danger, yellow if safe |
| person ↔ crane | yes (< 3 m) | red line if danger, yellow if safe |
| hanging ↔ crane | informational | cyan line |

Distance labels are rendered **inside each detection's bounding box** as small stacked rows (`->hanging 3.42m`, `->crane 5.21m`) so they never get clipped at the image edge.

A `DANGER: worker near suspended load / crane` banner is drawn at the top of the frame whenever any danger pair fires.

### 4.9 Tunable Constants

| Constant | Default | Purpose |
|---|---|---|
| `CONF_THRESHOLD` | 0.4 | YOLO detection confidence floor |
| `BBOX_MARGIN_PX` | 3 | Inward shrink on strict-bbox fast path |
| `FG_PERCENTILE` | 0.30 | Foreground depth quantile |
| `MAD_TOLERANCE` | 2.5 | Outlier rejection on foreground depths |
| `MIN_POINTS_FOR_BOX` | 8 | Min foreground points needed for OBB fit |
| `DBSCAN_EPS` | 0.6 m | DBSCAN neighbourhood radius |
| `DBSCAN_MIN_POINTS` | 5 | DBSCAN min cluster size |
| `CLUSTER_DEPTH_BIAS` | 3.0 | Weight on depth in cluster score |
| `IOU_FALLBACK_THRESHOLD` | 0.3 | Min IoU for cross-class / temporal inheritance |
| `TEMPORAL_CACHE_SEC` | 2.0 | Age limit for temporal cache entries |
| `DANGER_DISTANCE_M` | 3.0 | Threshold for worker–load / worker–crane alert |

---

## 5. Diagnostic Tools

| Script | Purpose |
|---|---|
| `check_correspondences.py` | Validates the 2D–3D correspondence file: counts, image coverage, 3-D spread, duplicate detection, progressive RANSAC, per-row error breakdown |
| `check_intrinsics.py` | Validates `camera_intrinsic_calibration.yaml`: principal point, fx/fy, FoV, distortion magnitude, optional chessboard reprojection test, undistortion side-by-side image |
| `clean_correspondences.py` | Filters the correspondence file to RANSAC inliers only, re-solves, and writes a fresh extrinsic |
| `annotate_regions.py` | Highlights recommended correspondence regions on saved images for the next calibration round |

---

## 6. Performance Notes

- LiDAR projection runs comfortably at 10 Hz on Jetson Orin
- The monitor's per-frame cost is dominated by the three YOLO inferences (~75 ms FP32 .pt → ~25 ms with FP16 TensorRT engines)
- Open3D OBB fitting is sub-millisecond per detection
- DBSCAN dominates frustum-expansion cost; called only when the strict bbox fails

### 6.1 TensorRT Acceleration

`export_engines.py` converts each `.pt` model to a TensorRT `.engine` (FP16 by default). Once exported, the monitor automatically loads the engine when the path's extension is `.engine`. Engines are device + JetPack + TensorRT version specific — re-export after any of those change.

---

## 7. Frame Conventions

| Frame | Origin | Axes |
|---|---|---|
| `hesai_lidar` | LiDAR optical centre | x forward, y left, z up (right-handed) |
| `camera` (implicit) | Camera optical centre | x right, y down, z forward (OpenCV convention) |

The extrinsic `T_lidar_to_cam` encodes the rotation **and** translation between these two frames — including the axis re-mapping. All 3-D positions reported to RViz markers are in `hesai_lidar` for ease of integration with downstream LiDAR-frame consumers.

---

## 8. Known Limitations

1. **Single camera**: depth ambiguity from camera alone is resolved only where LiDAR returns are available.
2. **JT128 vertical FoV** does not cover the full top of the camera image at close range — expect sparse projection above the horizon line.
3. **Calibration drift**: the dual-fallback (frustum + cross-class + temporal) tolerates small drift but cannot compensate for a fundamentally wrong extrinsic. Periodic re-calibration is recommended.
4. **YOLO false positives** propagate through. Confidence threshold can be raised, but better to retrain with site-specific data.
5. **Occluded hanging loads**: when a load is fully occluded in LiDAR (e.g. behind crane structure), the temporal cache provides 2 s of grace, after which the detection becomes `(no lidar)`.

---

## 9. Quick Reference

```bash
# Build the package
cd /ros2_ws && colcon build --packages-select ros2_camera_lidar_fusion && source install/setup.bash

# Verify projection alignment
ros2 run ros2_camera_lidar_fusion lidar_camera_projection
rqt_image_view /camera/projected_image

# Run the full hazard monitor
ros2 run ros2_camera_lidar_fusion suspended_load_monitor
rqt_image_view /hazard/image
# In RViz: add MarkerArray on /hazard/markers, fixed frame = hesai_lidar

# Re-validate calibration any time
python3 check_correspondences.py
python3 check_intrinsics.py
```
