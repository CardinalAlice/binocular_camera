#!/usr/bin/env python3
"""Export Fast-FoundationStereo to a fixed-shape ONNX model for TensorRT FP16.

Inputs: left_image/right_image, (1, 3, H, W) float32 in RGB order, raw [0, 255].
ImageNet normalization is kept inside the exported graph.
Output: disparity, (1, 1, H, W) float32, in input-pixel units.

Run with the Fast-FoundationStereo export venv:
  .venv-ffs/bin/python tools/export_ffs.py \
      --output modejson/ffs_416_d320_i1.onnx \
      --height 416 --width 416 --iters 1 --max_disp 320

Then build the TensorRT engine:
  LD_LIBRARY_PATH=/home/pswaction/TensorRT-10.10.0.31/lib \
  /home/pswaction/TensorRT-10.10.0.31/bin/trtexec \
    --onnx=modejson/ffs_416_d320_i1.onnx \
    --saveEngine=modejson/ffs_416_d320_i1_raw_rgb_fp16.engine \
    --fp16 --builderOptimizationLevel=2 --memPoolSize=workspace:3072
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

TOOLS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TOOLS_DIR.parent
FFS_REPO = PROJECT_ROOT.parent / "Fast-FoundationStereo"
sys.path.insert(0, str(FFS_REPO))

import core.foundation_stereo as fs_module  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

def _build_gwc_volume_onnx(refimg_fea, targetimg_fea, maxdisp,
                           num_groups, normalize=True):
    dtype = refimg_fea.dtype
    batch, channels, height, width = refimg_fea.shape
    channels_per_group = channels // num_groups

    ref_volume = refimg_fea.unsqueeze(2).expand(batch, channels, maxdisp, height, width)
    shifted = [
        F.pad(targetimg_fea, (disp, 0, 0, 0), "constant", 0.0)[:, :, :, :width]
        for disp in range(maxdisp)
    ]
    target_volume = torch.stack(shifted, dim=2)

    ref_volume = ref_volume.view(batch, num_groups, channels_per_group,
                                 maxdisp, height, width)
    target_volume = target_volume.view(batch, num_groups, channels_per_group,
                                       maxdisp, height, width)
    if normalize:
        ref_volume = F.normalize(ref_volume.float(), dim=2).to(dtype)
        target_volume = F.normalize(target_volume.float(), dim=2).to(dtype)

    return (ref_volume * target_volume).sum(dim=2).contiguous()


def _build_concat_volume_onnx(refimg_fea, targetimg_fea, maxdisp):
    batch, channels, height, width = refimg_fea.shape
    ref_volume = refimg_fea.unsqueeze(2).expand(batch, channels, maxdisp, height, width)
    shifted = [
        F.pad(targetimg_fea, (disp, 0, 0, 0), "constant", 0.0)[:, :, :, :width]
        for disp in range(maxdisp)
    ]
    target_volume = torch.stack(shifted, dim=2)
    return torch.cat((ref_volume, target_volume), dim=1).contiguous()


class ExportWrapper(nn.Module):
    """Call the full Fast-FoundationStereo model and return only disparity."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    @torch.no_grad()
    def forward(self, left_image: torch.Tensor, right_image: torch.Tensor) -> torch.Tensor:
        return self.model.forward(
            left_image,
            right_image,
            iters=self.model.args.valid_iters,
            test_mode=True,
            optimize_build_volume="pytorch1",
        )


def build_model(ckpt: Path, max_disp: int, iters: int) -> nn.Module:
    model = torch.load(ckpt, map_location="cpu", weights_only=False)
    original_max_disp = int(model.args.max_disp)
    if max_disp > original_max_disp:
        raise SystemExit(
            f"ERROR: --max_disp {max_disp} exceeds checkpoint max_disp {original_max_disp}"
        )
    model.args.max_disp = max_disp
    model.args.valid_iters = iters
    model.args.mixed_precision = False
    model.eval()
    return model


def patch_model_for_export() -> None:
    fs_module.build_gwc_volume_optimized_pytorch1 = _build_gwc_volume_onnx
    fs_module.build_concat_volume_optimized_pytorch1 = _build_concat_volume_onnx


def _make_check_pair(height: int, width: int):
    gen = torch.Generator().manual_seed(20)
    coarse = torch.rand(1, 3, height // 8, width // 8, generator=gen)
    base = F.interpolate(
        coarse, size=(height, width), mode="bilinear", align_corners=True
    ) * 255.0
    left_bgr = base.contiguous()
    right_bgr = torch.roll(base, shifts=-4, dims=3).contiguous()
    return left_bgr, right_bgr


def main() -> int:
    if not FFS_REPO.is_dir():
        raise SystemExit(f"ERROR: Fast-FoundationStereo repository not found: {FFS_REPO}")

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpt",
        default=str(FFS_REPO / "weights/20-30-48/model_best_bp2_serialize.pth"),
    )
    parser.add_argument("--output", required=True, help="ONNX output path")
    parser.add_argument("--height", type=int, default=416)
    parser.add_argument("--width", type=int, default=416)
    parser.add_argument("--iters", type=int, default=1)
    parser.add_argument("--max_disp", type=int, default=320)
    args = parser.parse_args()

    ckpt = Path(args.ckpt)
    if not ckpt.is_file():
        raise SystemExit(f"ERROR: checkpoint not found: {ckpt}")
    if args.height <= 0 or args.width <= 0:
        raise SystemExit("ERROR: height and width must be positive")
    if args.height % 32 != 0 or args.width % 32 != 0:
        raise SystemExit("ERROR: height and width must be divisible by 32")
    if args.iters < 1:
        raise SystemExit("ERROR: --iters must be >= 1")
    if args.max_disp < 32 or args.max_disp % 16 != 0:
        raise SystemExit("ERROR: --max_disp must be >= 32 and divisible by 16")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    model = build_model(ckpt, args.max_disp, args.iters)

    patch_model_for_export()

    wrapper = ExportWrapper(model).eval()

    left, right = _make_check_pair(args.height, args.width)
    with torch.no_grad():
        reference = wrapper(left, right)

    torch.onnx.export(
        wrapper,
        (left, right),
        str(output),
        input_names=["left_image", "right_image"],
        output_names=["disparity"],
        opset_version=18,
        dynamo=True,
        external_data=False,
    )

    cfg = OmegaConf.to_container(model.args, resolve=True)
    cfg["image_size"] = [args.height, args.width]
    cfg["checkpoint"] = str(ckpt)
    config_path = output.with_suffix(".yaml")
    with open(config_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(cfg, handle, sort_keys=True)

    print(
        f"ONNX written: {output} (output shape {tuple(reference.shape)}, "
        f"iters={args.iters}, max_disp={args.max_disp})"
    )
    print(f"Config written: {config_path}")

    import onnxruntime as ort

    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    got = session.run(
        None,
        {
            "left_image": left.numpy(),
            "right_image": right.numpy(),
        },
    )[0]
    ref = reference.numpy()
    for name, arr in (("ONNX", got), ("PyTorch", ref)):
        if not np.isfinite(arr).all():
            print(f"FAIL: {name} output contains non-finite values (NaN/Inf)")
            return 1
    diff = np.abs(got - ref)
    median_diff = float(np.median(diff))
    median_shift = abs(float(np.median(got)) - float(np.median(ref)))
    print(
        f"ONNX vs PyTorch: mean={diff.mean():.4f}px p50={median_diff:.4f}px "
        f"p99={np.percentile(diff, 99):.4f}px max={diff.max():.4f}px "
        f"median_shift={median_shift:.4f}px"
    )
    if median_diff > 0.5:
        print("FAIL: median per-pixel diff > 0.5px")
        return 1
    if median_shift > 0.1:
        print("FAIL: median shift > 0.1px")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
