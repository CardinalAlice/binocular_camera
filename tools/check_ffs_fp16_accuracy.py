#!/usr/bin/env python3
"""Compare the C++ FFS FP16 engine disparity against PyTorch FP32 on a dumped 400x400 ROI pair.

Usage:
  .venv-ffs/bin/python tools/check_ffs_fp16_accuracy.py \
      --prefix /tmp/ffs_roi_20261220
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))

from export_ffs import (  # noqa: E402
    FFS_REPO,
    build_model,
    patch_model_for_export,
)


def sample_disparity(disp: np.ndarray, bbox, origin_delta: float) -> float:
    x, y, width, height = (int(v) for v in bbox)
    region = disp[y:y + height, x:x + width]
    valid = region[np.isfinite(region) & (region > 0) & (region <= 2000)]
    min_valid = max(9, 0.2 * width * height)
    if valid.size < min_valid:
        raise RuntimeError("PyTorch FP32: not enough valid pixels in bbox")
    return origin_delta + float(np.median(valid))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", required=True)
    parser.add_argument(
        "--ckpt",
        default=str(FFS_REPO / "weights/20-30-48/model_best_bp2_serialize.pth"),
    )
    parser.add_argument("--iters", type=int, default=1)
    parser.add_argument("--max_disp", type=int, default=320)
    parser.add_argument("--model_size", type=int, default=416)
    args = parser.parse_args()

    left_bgr = cv2.imread(args.prefix + "_left.png", cv2.IMREAD_COLOR)
    right_bgr = cv2.imread(args.prefix + "_right.png", cv2.IMREAD_COLOR)
    if left_bgr is None or right_bgr is None:
        print("failed to read dumped ROI pair")
        return 1
    if left_bgr.shape != right_bgr.shape:
        print("dumped left/right ROI sizes do not match")
        return 1
    side = left_bgr.shape[0]
    if left_bgr.shape[1] != side or args.model_size < side or (args.model_size - side) % 2:
        print("expected square ROIs and an even-padded model size")
        return 1
    pad = (args.model_size - side) // 2

    left_pad = cv2.copyMakeBorder(left_bgr, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    right_pad = cv2.copyMakeBorder(right_bgr, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    left_rgb = cv2.cvtColor(left_pad, cv2.COLOR_BGR2RGB).astype(np.float32)
    right_rgb = cv2.cvtColor(right_pad, cv2.COLOR_BGR2RGB).astype(np.float32)
    left_raw = torch.from_numpy(left_rgb).permute(2, 0, 1)[None]
    right_raw = torch.from_numpy(right_rgb).permute(2, 0, 1)[None]

    meta = {}
    for line in Path(args.prefix + "_meta.txt").read_text().splitlines():
        key, *values = line.split()
        meta[key] = [float(v) for v in values]
    origin_delta = meta["origin_delta"][0]
    bbox = meta["bbox"]
    cpp_disp = meta["ffs_disp"][0]
    if cpp_disp <= 0:
        print("C++ engine reported invalid disparity; rerun the C++ test")
        return 1

    model = build_model(Path(args.ckpt), args.max_disp, args.iters)
    with torch.no_grad():
        orig = model.forward(
            left_raw,
            right_raw,
            iters=args.iters,
            test_mode=True,
            optimize_build_volume="pytorch1",
        ).squeeze().cpu().numpy()[pad:pad + side, pad:pad + side]

    patch_model_for_export()
    with torch.no_grad():
        patched = model.forward(
            left_raw,
            right_raw,
            iters=args.iters,
            test_mode=True,
            optimize_build_volume="pytorch1",
        ).squeeze().cpu().numpy()[pad:pad + side, pad:pad + side]

    orig_disp = sample_disparity(orig, bbox, origin_delta)
    patched_disp = sample_disparity(patched, bbox, origin_delta)
    print(
        f"FP32(pt-original)={orig_disp:.3f}px "
        f"FP32(pt-patched)={patched_disp:.3f}px "
        f"FP16(engine)={cpp_disp:.3f}px "
        f"diff_orig={abs(orig_disp - cpp_disp):.3f}px "
        f"diff_patched={abs(patched_disp - cpp_disp):.3f}px"
    )
    if abs(orig_disp - cpp_disp) > 0.5:
        print("FAIL: |engine - original PyTorch| > 0.5px")
        return 1
    if abs(patched_disp - cpp_disp) > 0.5:
        print("FAIL: |engine - exported-graph PyTorch| > 0.5px")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
