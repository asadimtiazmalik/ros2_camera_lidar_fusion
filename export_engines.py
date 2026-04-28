#!/usr/bin/env python3
"""
Convert the YOLO .pt models used by suspended_load_monitor into TensorRT
.engine files for faster inference on Jetson.

Run once on the device you'll deploy on — engines are tied to the specific
GPU + JetPack + TensorRT versions, so re-run after any of those change.

Usage:
    python3 export_engines.py
    python3 export_engines.py --imgsz 640 --no-half       # FP32 instead of FP16
    python3 export_engines.py --models yolov8n.pt /ros2_ws/src/crane_upd.pt
"""

import argparse
import os
import sys
import time

from ultralytics import YOLO


DEFAULT_MODELS = [
    "yolov8n.pt",                              # COCO person detector
    "/ros2_ws/src/suspended_load_v2.pt",       # Hanging Object / with rope
    "/ros2_ws/src/crane_upd.pt",               # crane detector
]


def export_one(pt_path: str, imgsz: int, half: bool, device: int, workspace: int):
    if not os.path.isfile(pt_path):
        print(f"  [skip] file not found: {pt_path}")
        return None

    engine_path = os.path.splitext(pt_path)[0] + ".engine"
    if os.path.isfile(engine_path):
        pt_mtime  = os.path.getmtime(pt_path)
        eng_mtime = os.path.getmtime(engine_path)
        if eng_mtime >= pt_mtime:
            print(f"  [skip] engine already up-to-date: {engine_path}")
            return engine_path

    print(f"  exporting {pt_path}  (imgsz={imgsz}, half={half})")
    t0 = time.time()
    model = YOLO(pt_path)
    out = model.export(
        format="engine",
        imgsz=imgsz,
        half=half,
        device=device,
        workspace=workspace,    # GiB of GPU workspace for builder
        verbose=False,
    )
    dt = time.time() - t0
    print(f"  done in {dt:.1f}s  ->  {out}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=DEFAULT_MODELS,
                    help="paths to .pt files to convert")
    ap.add_argument("--imgsz", type=int, default=640,
                    help="inference resolution baked into the engine")
    ap.add_argument("--no-half", action="store_true",
                    help="export FP32 instead of FP16 (slower, larger)")
    ap.add_argument("--device", type=int, default=0,
                    help="GPU device id")
    ap.add_argument("--workspace", type=int, default=4,
                    help="builder workspace in GiB")
    args = ap.parse_args()

    print("Exporting YOLO -> TensorRT engines")
    print(f"  imgsz     : {args.imgsz}")
    print(f"  precision : {'FP32' if args.no_half else 'FP16'}")
    print(f"  device    : cuda:{args.device}")
    print(f"  workspace : {args.workspace} GiB")
    print()

    failures = []
    for pt in args.models:
        try:
            export_one(pt, args.imgsz, not args.no_half, args.device, args.workspace)
        except Exception as e:
            print(f"  [FAIL] {pt}: {e}")
            failures.append(pt)

    print()
    if failures:
        print(f"Done with {len(failures)} failure(s):")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    print("All exports complete.")


if __name__ == "__main__":
    main()
