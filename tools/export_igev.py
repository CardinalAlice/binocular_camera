#!/usr/bin/env python3
"""Export IGEV++ (sceneflow.pth) to a fixed-shape ONNX model for TensorRT FP16.

Run with the project venv:
  .venv-igev/bin/python tools/export_igev.py --output modejson/igevpp_384x512.onnx --iters 12
"""
import argparse
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

IGEV_REPO = Path("/media/pswaction/Action/CameraCode/IGEV-plusplus")
sys.path.insert(0, str(IGEV_REPO))

from core.igev_stereo import IGEVStereo  # noqa: E402


class ExportWrapper(nn.Module):
    """Return only the final upsampled disparity map (test_mode path)."""

    def __init__(self, model: nn.Module, iters: int):
        super().__init__()
        self.model = model
        self.iters = iters

    def forward(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        return self.model(left, right, iters=self.iters, test_mode=True)


def build_model(ckpt: Path) -> IGEVStereo:
    args = types.SimpleNamespace(
        hidden_dims=[128, 128, 128],
        corr_levels=2,
        corr_radius=4,
        n_downsample=2,
        n_gru_layers=3,
        max_disp=768,
        s_disp_range=48,
        m_disp_range=96,
        l_disp_range=192,
        s_disp_interval=1,
        m_disp_interval=2,
        l_disp_interval=4,
        mixed_precision=False,
        precision_dtype="float32",
    )
    model = IGEVStereo(args)
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    state = {
        key[len("module."):] if key.startswith("module.") else key: value
        for key, value in state.items()
    }
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpt",
        default=str(IGEV_REPO / "pretrained_models/igev_plusplus/sceneflow.pth"),
    )
    parser.add_argument("--output", required=True, help="ONNX output path")
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--iters", type=int, default=12)
    args = parser.parse_args()

    if args.height % 32 != 0 or args.width % 32 != 0:
        raise SystemExit("height and width must be divisible by 32")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    model = build_model(Path(args.ckpt))
    wrapper = ExportWrapper(model, args.iters).eval()

    left = torch.rand(1, 3, args.height, args.width) * 255.0
    right = torch.rand(1, 3, args.height, args.width) * 255.0
    with torch.no_grad():
        reference = wrapper(left, right)

    torch.onnx.export(
        wrapper,
        (left, right),
        str(output),
        input_names=["left", "right"],
        output_names=["disparity"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"ONNX written: {output} (output shape {tuple(reference.shape)}, iters={args.iters})")

    try:
        import onnx
        from onnxsim import simplify

        simplified, ok = simplify(onnx.load(str(output)))
        if ok:
            onnx.save(simplified, str(output))
            print("onnxsim: simplified")
        else:
            print("onnxsim: skipped (simplify returned False)")
    except Exception as exc:  # noqa: BLE001
        print(f"onnxsim: skipped ({exc})")

    import onnxruntime as ort

    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    got = session.run(None, {"left": left.numpy(), "right": right.numpy()})[0]
    diff = np.abs(got - reference.numpy())
    print(f"ONNX vs PyTorch: mean={diff.mean():.4f}px max={diff.max():.4f}px")
    if diff.mean() > 0.1:
        print("FAIL: mean diff > 0.1px")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
