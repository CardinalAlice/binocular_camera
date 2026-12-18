#!/usr/bin/env python3
"""Compare C++ FP16 engine disparity against PyTorch FP32 on the dumped ROI pair.

Usage:
  .venv-igev/bin/python tools/check_fp16_accuracy.py --prefix /tmp/igev_roi_20260319 --iters 12
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))

from export_igev import IGEV_REPO, build_model  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--iters", type=int, default=12)
    args = parser.parse_args()

    left_bgr = cv2.imread(args.prefix + "_left.png", cv2.IMREAD_COLOR)
    right_bgr = cv2.imread(args.prefix + "_right.png", cv2.IMREAD_COLOR)
    if left_bgr is None or right_bgr is None:
        print("failed to read dumped ROI pair")
        return 1
    left = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    right = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

    meta = {}
    for line in Path(args.prefix + "_meta.txt").read_text().splitlines():
        key, *values = line.split()
        meta[key] = [float(v) for v in values]
    x, y, w, h = (int(v) for v in meta["bbox"])
    origin_delta = meta["origin_delta"][0]
    cpp_disp = meta["igev_disp"][0]
    if cpp_disp <= 0:
        print("C++ engine reported invalid disparity; rerun the C++ test")
        return 1

    model = build_model(IGEV_REPO / "pretrained_models/igev_plusplus/sceneflow.pth")
    lt = torch.from_numpy(left).permute(2, 0, 1)[None]
    rt = torch.from_numpy(right).permute(2, 0, 1)[None]
    with torch.no_grad():
        disp = model(lt, rt, iters=args.iters, test_mode=True).squeeze().cpu().numpy()

    region = disp[y:y + h, x:x + w]
    valid = region[np.isfinite(region) & (region > 0) & (region <= 2000)]
    if valid.size < max(9, 0.2 * w * h):
        print("PyTorch FP32: not enough valid pixels in bbox")
        return 1
    pytorch_disp = origin_delta + float(np.median(valid))
    diff = abs(pytorch_disp - cpp_disp)
    print(f"FP32(pytorch)={pytorch_disp:.3f}px FP16(engine)={cpp_disp:.3f}px diff={diff:.3f}px")
    if diff > 0.5:
        print("FAIL: |diff| > 0.5px")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
