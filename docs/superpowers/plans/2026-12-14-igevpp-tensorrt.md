# IGEV++ TensorRT FP16 视差集成实现计划

> 注（2026-12-19）：实测 512×384 固定开销 ~13.3ms + ~2.1ms/iter，无法满足后续确认的“全链路 ≥60fps”目标；最终实现改为 ROI 256×256、iters=4（见 spec 第 14 节变更记录）。

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 YOLO 检测之后接入 IGEV++（TensorRT FP16，ROI 512×384），用其输出视差图采样球处视差替代检测框中心差视差，IGEV 段 ≤20ms。

**Architecture:** 在 `bi_recognize` 线程内串行：YOLO 左右检测 → 以粗略视差平移的左右 ROI → IGEV++ FP16 engine 输出 384×512 视差图 → 球框内有效像素中位数 → `d = (L0.x−R0.x) + d_roi` → `Z = f·B/d`。IGEV 无效时回退中心差视差。

**Tech Stack:** C++17 / OpenCV CUDA 4.10 / CUDA 11.8 / TensorRT 10.10.0.31 / Python 3.10 venv (torch CPU, onnx, onnxsim, onnxruntime, timm) / IGEV++ (sceneflow.pth)。

**Spec:** `docs/superpowers/specs/2026-12-14-igevpp-tensorrt-design.md`

---

## Pre-flight（执行前必读）

- `src/main.cpp` 有一处用户未提交改动（`keyboard_gpu` 第二个参数 `false→true`，启用 corr 窗口）。Task 6 会提交该文件，届时该改动会一并进入提交；如不希望包含，请先自行处理（提交/暂存）。
- `/data/`、`/modejson/` 在 `.gitignore` 中，**engine/ONNX 不提交**；YOLO engine 已在本地 `modejson/v11s_2617_fp16.engine`。
- 基线构建检查：

```bash
cd /media/pswaction/Action/CameraCode/binocular_camera
cmake --build build -j"$(nproc)"
```

Expected: 编译成功，产物 `build/binocular_camera`（若构建目录未配置，先执行 `cmake -S . -B build`）。

---

### Task 1: Python venv 与导出依赖

**Files:**
- Modify: `.gitignore`

- [ ] **Step 1: 创建 venv 并安装依赖**

```bash
cd /media/pswaction/Action/CameraCode/binocular_camera
python3 -m venv .venv-igev
.venv-igev/bin/pip install --upgrade pip
.venv-igev/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv-igev/bin/pip install onnx onnxsim onnxruntime timm numpy opencv-python-headless
```

Expected: 全部安装成功（需要联网，torch CPU wheel 约 200MB）。

- [ ] **Step 2: 验证依赖可导入**

```bash
.venv-igev/bin/python -c "import torch, timm, onnx, onnxsim, onnxruntime, cv2; print(torch.__version__)"
```

Expected: 打印 torch 版本号，无 ImportError。

- [ ] **Step 3: 忽略 venv**

在 `.gitignore` 末尾追加一行：

```gitignore
/.venv-igev/
```

- [ ] **Step 4: Commit**

```bash
git add .gitignore
git commit -m "Ignore IGEV++ export virtualenv"
```

---

### Task 2: 编写 ONNX 导出脚本

**Files:**
- Create: `tools/export_igev.py`

- [ ] **Step 1: 写入导出脚本（完整内容）**

```python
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
```

- [ ] **Step 2: Commit 脚本**

```bash
git add tools/export_igev.py
git commit -m "Add IGEV++ ONNX export script (fixed 384x512, final disparity)"
```

---

### Task 3: 导出 ONNX 并构建 FP16 engine

**Files:**
- Create: `modejson/igevpp_384x512.onnx`（gitignored）
- Create: `modejson/igevpp_fp16_384x512.engine`（gitignored）

- [ ] **Step 1: 导出 ONNX（iters=12）**

```bash
cd /media/pswaction/Action/CameraCode/binocular_camera
.venv-igev/bin/python tools/export_igev.py \
  --output modejson/igevpp_384x512.onnx --iters 12
```

Expected: 打印 `ONNX written: ... (output shape (1, 1, 384, 512), iters=12)`、`ONNX vs PyTorch: mean=...`、`PASS`（mean diff < 0.1px）。

- [ ] **Step 2: 构建 FP16 engine**

```bash
/home/pswaction/TensorRT-10.10.0.31/bin/trtexec \
  --onnx=modejson/igevpp_384x512.onnx \
  --fp16 \
  --saveEngine=modejson/igevpp_fp16_384x512.engine
```

Expected: 出现 `Engine saved` / `Passed`，并打印 `GPU Compute Time: min = ..., mean = ...`。记录 mean 值。

若构建失败并提示 workspace 不足，重试时在命令中追加 `--memPoolSize=workspace:2048MiB`。

- [ ] **Step 3: 延迟判断（≤20ms）**

- 若 mean GPU Compute Time ≤ 20ms：继续。
- 若 > 20ms：依次把 `--iters` 降为 10、8，重跑 Step 1（覆盖同一 ONNX）和 Step 2，直到 ≤20ms；记录最终 iters，后续所有步骤（含 Task 7 的 `--iters`）保持一致。

- [ ] **Step 4: 确认文件存在**

```bash
ls -la modejson/igevpp_384x512.onnx modejson/igevpp_fp16_384x512.engine
```

Expected: 两个文件存在（engine 约数十 MB）。不提交（`/modejson/` 已忽略）。

---

### Task 4: DataInThreads 字段与深度计算改造

**Files:**
- Modify: `include/frecord.hpp:157-159`（`x/y/z` 之后）
- Modify: `include/depth_calculating.hpp:75`（`Rect validROIL, validROIR;` 附近）
- Modify: `src/depth_calculating.cpp:28-33`（`calculate_remapping_matrix`）
- Modify: `src/depth_calculating.cpp:108-157`（`dispart_calculate` 全函数替换）

- [ ] **Step 1: `DataInThreads` 增加 IGEV 字段**

在 `include/frecord.hpp` 中 `float z = 0.0f;` 之后追加：

```cpp
  float igev_disparity = 0.0f;   // IGEV++ 球处视差（像素，矫正图全分辨率单位）
  bool  igev_valid     = false;  // IGEV++ 是否给出可信视差
  bool  igev_fallback  = false;  // 本帧是否回退到中心差视差
```

- [ ] **Step 2: `DepthCal` 增加矫正后投影参数成员**

在 `include/depth_calculating.hpp` 的 `Rect validROIL, validROIR;` 一行后追加：

```cpp
    double rect_fx = 0.0, rect_fy = 0.0, rect_cx = 0.0, rect_cy = 0.0; // 矫正后投影参数（来自 Pl）
```

- [ ] **Step 3: `calculate_remapping_matrix` 读取 Pl 参数**

在 `src/depth_calculating.cpp` 的 `stereoRectify(...)` 调用之后、两个 `initUndistortRectifyMap` 之前插入：

```cpp
    rect_fx = Pl.at<double>(0, 0);
    rect_fy = Pl.at<double>(1, 1);
    rect_cx = Pl.at<double>(0, 2);
    rect_cy = Pl.at<double>(1, 2);
```

- [ ] **Step 4: 重写 `dispart_calculate`（完整替换函数体）**

```cpp
void DepthCal::dispart_calculate(DataInThreads& data, const cv::Rect2f left_rect, const cv::Rect2f right_rect)
{
    if (left_rect.empty() || right_rect.empty()) {
        data.left_obj_x = 0.0f;
        data.left_obj_y = 0.0f;
        data.right_obj_x = 0.0f;
        data.right_obj_y = 0.0f;
        data.x = 0.0f;
        data.y = 0.0f;
        data.z = 0.0f;
        return;
    }

    data.left_obj_x = left_rect.x + left_rect.width / 2;
    data.left_obj_y = left_rect.y + left_rect.height / 2;
    data.right_obj_x = right_rect.x + right_rect.width / 2;
    data.right_obj_y = right_rect.y + right_rect.height / 2;

    const float disp = data.igev_valid ? data.igev_disparity
                                       : data.left_obj_x - data.right_obj_x;
    data.igev_fallback = !data.igev_valid;

    if (disp < 1e-6f) {
        std::cout << "[Warning] 视差无效，左右相机反了或出现误识别" << std::endl;
        data.x = 0.0f;
        data.y = 0.0f;
        data.z = 0.0f;
        return;
    }

    const float z = static_cast<float>(rect_fx * baseline / disp);
    const float x = (data.left_obj_x - static_cast<float>(rect_cx)) * z / static_cast<float>(rect_fx);
    const float y = (static_cast<float>(rect_cy) - data.left_obj_y) * z / static_cast<float>(rect_fy);
    data.x = x;
    data.y = 0.913545f * y + 0.406737f * z;
    data.z = -0.406737f * y + 0.913545f * z;
}
```

要点：删除 5 阶多项式；视差优先 IGEV；`f/cx/cy` 改用矫正后 `Pl` 参数；保留 24° y/z 旋转。

- [ ] **Step 5: 编译验证**

```bash
cd /media/pswaction/Action/CameraCode/binocular_camera
cmake --build build -j"$(nproc)"
```

Expected: 编译通过（此时 IGEV 字段尚未被写入，行为等价旧中心差视差）。

- [ ] **Step 6: Commit**

```bash
git add include/frecord.hpp include/depth_calculating.hpp src/depth_calculating.cpp
git commit -m "Use rectified intrinsics and pluggable disparity in depth calculation"
```

---

### Task 5: 重写 IGEV TensorRT 封装

**Files:**
- Modify（整体替换）: `include/igevpp_engine.hpp`
- Modify（整体替换）: `src/igevpp_engine.cpp`

- [ ] **Step 1: 替换头文件**

```cpp
#ifndef IGEVPP_ENGINE_HPP
#define IGEVPP_ENGINE_HPP

#include <opencv2/opencv.hpp>
#include <opencv2/core/cuda.hpp>
#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include <string>
#include <vector>

#include "common.hpp"

class IGEV {
public:
    static constexpr int kRoiWidth = 512;
    static constexpr int kRoiHeight = 384;
    static constexpr float kMaxValidDisparity = 2000.0f;

    explicit IGEV(const std::string& engine_file_path);
    ~IGEV();

    IGEV(const IGEV&) = delete;
    IGEV& operator=(const IGEV&) = delete;

    void warmup(int times = 10);

    // left_corr/right_corr 为矫正后的 BGR GPU 图；left_rect/right_rect 为 YOLO 检测框。
    // 成功时写 disparity_out（像素，矫正图全分辨率单位）并返回 true。
    bool computeDisparityAtBall(const cv::cuda::GpuMat& left_corr,
                                const cv::cuda::GpuMat& right_corr,
                                const cv::Rect& left_rect,
                                const cv::Rect& right_rect,
                                float& disparity_out);

private:
    void copyRoiToInput(const cv::cuda::GpuMat& image, const cv::Rect& roi,
                        std::vector<cv::cuda::GpuMat>& chw);
    bool infer();
    float sampleMedian(const cv::Rect& rect_in_roi) const;

    nvinfer1::ICudaEngine*       engine_ = nullptr;
    nvinfer1::IRuntime*          runtime_ = nullptr;
    nvinfer1::IExecutionContext* context_ = nullptr;
    cudaStream_t                 stream_ = nullptr;
    cv::cuda::Stream             cv_stream_;
    Logger                       logger_{nvinfer1::ILogger::Severity::kERROR};

    std::string left_name_;
    std::string right_name_;
    std::string output_name_;

    void*  left_dev_ = nullptr;
    void*  right_dev_ = nullptr;
    void*  output_dev_ = nullptr;
    float* output_host_ = nullptr;

    cv::cuda::GpuMat rgb_tmp_;
    cv::cuda::GpuMat float_tmp_;
    std::vector<cv::cuda::GpuMat> left_chw_;
    std::vector<cv::cuda::GpuMat> right_chw_;
};

#endif // IGEVPP_ENGINE_HPP
```

- [ ] **Step 2: 替换实现文件**

```cpp
#include "igevpp_engine.hpp"

#include <NvInferPlugin.h>
#include <opencv2/core/cuda_stream_accessor.hpp>
#include <opencv2/cudaarithm.hpp>
#include <opencv2/cudaimgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

IGEV::IGEV(const std::string& engine_file_path) {
    std::ifstream file(engine_file_path, std::ios::binary);
    if (!file.good()) {
        throw std::runtime_error("IGEV: engine file not found: " + engine_file_path);
    }
    file.seekg(0, std::ios::end);
    const std::streamsize size = file.tellg();
    file.seekg(0, std::ios::beg);
    std::vector<char> buffer(static_cast<size_t>(size));
    if (!file.read(buffer.data(), size)) {
        throw std::runtime_error("IGEV: failed to read engine file: " + engine_file_path);
    }

    initLibNvInferPlugins(&logger_, "");
    runtime_ = nvinfer1::createInferRuntime(logger_);
    if (runtime_ == nullptr) {
        throw std::runtime_error("IGEV: failed to create TensorRT runtime");
    }
    engine_ = runtime_->deserializeCudaEngine(buffer.data(), buffer.size());
    if (engine_ == nullptr) {
        throw std::runtime_error(
            "IGEV: failed to deserialize engine (TensorRT version mismatch?): " + engine_file_path);
    }
    context_ = engine_->createExecutionContext();
    if (context_ == nullptr) {
        throw std::runtime_error("IGEV: failed to create execution context");
    }

    CHECK(cudaStreamCreate(&stream_));
    cv_stream_ = cv::cuda::StreamAccessor::wrapStream(stream_);

    const int tensor_count = engine_->getNbIOTensors();
    for (int i = 0; i < tensor_count; ++i) {
        const char* name = engine_->getIOTensorName(i);
        const nvinfer1::TensorIOMode mode = engine_->getTensorIOMode(name);
        if (mode == nvinfer1::TensorIOMode::kINPUT) {
            const nvinfer1::Dims dims = engine_->getTensorShape(name);
            if (dims.nbDims != 4 || dims.d[1] != 3 ||
                dims.d[2] != kRoiHeight || dims.d[3] != kRoiWidth) {
                throw std::runtime_error(
                    "IGEV: engine inputs must be 1x3x384x512; rebuild with tools/export_igev.py");
            }
            if (engine_->getTensorDataType(name) != nvinfer1::DataType::kFLOAT) {
                throw std::runtime_error("IGEV: engine inputs must be float32");
            }
            context_->setInputShape(name, dims);
            if (std::strcmp(name, "left") == 0) {
                left_name_ = name;
                CHECK(cudaMalloc(&left_dev_, 3 * kRoiHeight * kRoiWidth * sizeof(float)));
            } else if (std::strcmp(name, "right") == 0) {
                right_name_ = name;
                CHECK(cudaMalloc(&right_dev_, 3 * kRoiHeight * kRoiWidth * sizeof(float)));
            } else {
                throw std::runtime_error(
                    "IGEV: unexpected input tensor name: " + std::string(name));
            }
        } else {
            const nvinfer1::Dims dims = context_->getTensorShape(name);
            if (dims.nbDims != 4 || dims.d[1] != 1 ||
                dims.d[2] != kRoiHeight || dims.d[3] != kRoiWidth) {
                throw std::runtime_error("IGEV: engine output must be 1x1x384x512");
            }
            output_name_ = name;
            CHECK(cudaMalloc(&output_dev_, kRoiHeight * kRoiWidth * sizeof(float)));
            void* pinned = nullptr;
            CHECK(cudaHostAlloc(&pinned, kRoiHeight * kRoiWidth * sizeof(float),
                                cudaHostAllocDefault));
            output_host_ = static_cast<float*>(pinned);
        }
    }
    if (left_dev_ == nullptr || right_dev_ == nullptr || output_host_ == nullptr) {
        throw std::runtime_error("IGEV: engine must have two inputs and one output");
    }

    rgb_tmp_.create(kRoiHeight, kRoiWidth, CV_8UC3);
    float_tmp_.create(kRoiHeight, kRoiWidth, CV_32FC3);
    left_chw_.reserve(3);
    right_chw_.reserve(3);
    for (int c = 0; c < 3; ++c) {
        left_chw_.emplace_back(kRoiHeight, kRoiWidth, CV_32FC1,
                               static_cast<float*>(left_dev_) + c * kRoiHeight * kRoiWidth);
        right_chw_.emplace_back(kRoiHeight, kRoiWidth, CV_32FC1,
                                static_cast<float*>(right_dev_) + c * kRoiHeight * kRoiWidth);
    }
}

IGEV::~IGEV() {
    if (context_) { delete context_; context_ = nullptr; }
    if (engine_) { delete engine_; engine_ = nullptr; }
    if (runtime_) { delete runtime_; runtime_ = nullptr; }
    if (stream_) { CHECK(cudaStreamDestroy(stream_)); stream_ = nullptr; }
    if (left_dev_) { CHECK(cudaFree(left_dev_)); left_dev_ = nullptr; }
    if (right_dev_) { CHECK(cudaFree(right_dev_)); right_dev_ = nullptr; }
    if (output_dev_) { CHECK(cudaFree(output_dev_)); output_dev_ = nullptr; }
    if (output_host_) { CHECK(cudaFreeHost(output_host_)); output_host_ = nullptr; }
}

void IGEV::copyRoiToInput(const cv::cuda::GpuMat& image, const cv::Rect& roi,
                          std::vector<cv::cuda::GpuMat>& chw) {
    const cv::cuda::GpuMat view = image(roi);
    cv::cuda::cvtColor(view, rgb_tmp_, cv::COLOR_BGR2RGB, 0, cv_stream_);
    rgb_tmp_.convertTo(float_tmp_, CV_32FC3, 1.0, 0.0, cv_stream_);
    cv::cuda::split(float_tmp_, chw, cv_stream_);
}

bool IGEV::infer() {
    context_->setInputTensorAddress(left_name_.c_str(), left_dev_);
    context_->setInputTensorAddress(right_name_.c_str(), right_dev_);
    context_->setTensorAddress(output_name_.c_str(), output_dev_);
    if (!context_->enqueueV3(stream_)) {
        std::cerr << "IGEV: enqueueV3 failed" << std::endl;
        return false;
    }
    CHECK(cudaMemcpyAsync(output_host_, output_dev_,
                          kRoiHeight * kRoiWidth * sizeof(float),
                          cudaMemcpyDeviceToHost, stream_));
    CHECK(cudaStreamSynchronize(stream_));
    return true;
}

float IGEV::sampleMedian(const cv::Rect& rect_in_roi) const {
    const cv::Mat disp(kRoiHeight, kRoiWidth, CV_32F, output_host_);
    const cv::Mat region = disp(rect_in_roi);
    std::vector<float> values;
    values.reserve(static_cast<size_t>(region.total()));
    for (int y = 0; y < region.rows; ++y) {
        const float* row = region.ptr<float>(y);
        for (int x = 0; x < region.cols; ++x) {
            const float v = row[x];
            if (std::isfinite(v) && v > 0.0f && v <= kMaxValidDisparity) {
                values.push_back(v);
            }
        }
    }
    const size_t min_valid = std::max<size_t>(
        9, static_cast<size_t>(rect_in_roi.area() * 0.2));
    if (values.size() < min_valid) {
        return -1.0f;
    }
    std::nth_element(values.begin(), values.begin() + values.size() / 2, values.end());
    return values[values.size() / 2];
}

bool IGEV::computeDisparityAtBall(const cv::cuda::GpuMat& left_corr,
                                  const cv::cuda::GpuMat& right_corr,
                                  const cv::Rect& left_rect,
                                  const cv::Rect& right_rect,
                                  float& disparity_out) {
    if (left_corr.empty() || right_corr.empty() ||
        left_rect.empty() || right_rect.empty()) {
        return false;
    }
    if (left_corr.size() != right_corr.size() ||
        left_corr.cols < kRoiWidth || left_corr.rows < kRoiHeight) {
        return false;
    }

    const float cx_left = left_rect.x + left_rect.width * 0.5f;
    const float cy_left = left_rect.y + left_rect.height * 0.5f;
    const float cx_right = right_rect.x + right_rect.width * 0.5f;
    const int rough_disp = static_cast<int>(std::lround(cx_left - cx_right));

    const int lx = std::clamp(static_cast<int>(std::lround(cx_left)) - kRoiWidth / 2,
                              0, left_corr.cols - kRoiWidth);
    const int ly = std::clamp(static_cast<int>(std::lround(cy_left)) - kRoiHeight / 2,
                              0, left_corr.rows - kRoiHeight);
    const int rx = std::clamp(lx - rough_disp, 0, right_corr.cols - kRoiWidth);

    const cv::Rect left_roi(lx, ly, kRoiWidth, kRoiHeight);
    const cv::Rect right_roi(rx, ly, kRoiWidth, kRoiHeight);

    copyRoiToInput(left_corr, left_roi, left_chw_);
    copyRoiToInput(right_corr, right_roi, right_chw_);
    if (!infer()) {
        return false;
    }

    cv::Rect ball_in_roi(left_rect.x - lx, left_rect.y - ly,
                         left_rect.width, left_rect.height);
    ball_in_roi &= cv::Rect(0, 0, kRoiWidth, kRoiHeight);
    if (ball_in_roi.empty()) {
        return false;
    }

    const float d_roi = sampleMedian(ball_in_roi);
    if (!(d_roi > 0.0f)) {
        return false;
    }
    disparity_out = static_cast<float>(lx - rx) + d_roi;
    return disparity_out > 0.0f;
}

void IGEV::warmup(int times) {
    cv::cuda::GpuMat dummy_left(kRoiHeight, kRoiWidth, CV_8UC3);
    cv::cuda::GpuMat dummy_right(kRoiHeight, kRoiWidth, CV_8UC3);
    dummy_left.setTo(cv::Scalar(0, 0, 0));
    dummy_right.setTo(cv::Scalar(0, 0, 0));
    const cv::Rect full(0, 0, kRoiWidth, kRoiHeight);
    for (int i = 0; i < times; ++i) {
        copyRoiToInput(dummy_left, full, left_chw_);
        copyRoiToInput(dummy_right, full, right_chw_);
        infer();
    }
    std::cout << "IGEV: warmup " << times << " times" << std::endl;
}
```

- [ ] **Step 3: 编译验证**

```bash
cd /media/pswaction/Action/CameraCode/binocular_camera
cmake --build build -j"$(nproc)"
```

Expected: 编译通过（旧 `IGEV` 接口无其他调用方，`main.cpp` 尚未引用）。

- [ ] **Step 4: Commit**

```bash
git add include/igevpp_engine.hpp src/igevpp_engine.cpp
git commit -m "Rewrite IGEV++ TensorRT wrapper for ROI disparity sampling"
```

---

### Task 6: 主流水线接线、计时与清理

**Files:**
- Modify: `src/main.cpp`（全局指针、main 初始化、`bi_recognize`、清理）

- [ ] **Step 1: 增加全局实例**

在 `src/main.cpp` 的 `gpuBuffer gpu_buffer;` 后追加：

```cpp
IGEV *igevpp = nullptr;
```

- [ ] **Step 2: main 中创建并 warmup**

在 `cudaSetDevice(0);` 之后追加：

```cpp
    const std::string igev_engine_path{
        "/media/pswaction/Action/CameraCode/binocular_camera/modejson/igevpp_fp16_384x512.engine"};
    igevpp = new IGEV(igev_engine_path);
    igevpp->warmup(10);
```

- [ ] **Step 3: `bi_recognize` 中调用 IGEV 并计时**

在 `bi_recognize` 函数体开头 FPS 统计代码块（以 `static int frame_count = 0; ...` 开始的嵌套 `{ ... }` 块，其右花括号）之后、`cv::Rect left_rect, ...` 声明之前，以函数作用域追加：

```cpp
    static double igev_ms_total = 0.0;
    static size_t igev_calls = 0;
    static size_t igev_fallbacks = 0;
```

（后面的 FPS 打印块虽然位于嵌套作用域内，仍可访问这些函数作用域 static 变量。）

在 `depth_cal.dispart_calculate(data, left_rect, right_rect);` 之前插入：

```cpp
    if (igevpp != nullptr && !left_rect.empty() && !right_rect.empty()) {
        const auto igev_t0 = std::chrono::steady_clock::now();
        float igev_disp = 0.0f;
        data.igev_valid = igevpp->computeDisparityAtBall(
            *data.left_corr_gpu, *data.right_corr_gpu, left_rect, right_rect, igev_disp);
        data.igev_disparity = igev_disp;
        const auto igev_t1 = std::chrono::steady_clock::now();
        igev_ms_total += std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                             igev_t1 - igev_t0).count();
        ++igev_calls;
        if (!data.igev_valid) {
            ++igev_fallbacks;
        }
    }
```

- [ ] **Step 4: FPS 行追加 IGEV 统计**

把 `bi_recognize` 中每秒打印块里：

```cpp
        std::cout << "[FPS] bi_recognize: " << frame_count << " fps" << std::endl;
        last_time = now;
        frame_count = 0;
```

替换为：

```cpp
        std::cout << "[FPS] bi_recognize: " << frame_count << " fps";
        if (igev_calls > 0) {
            std::cout << " | IGEV: " << (igev_ms_total / igev_calls)
                      << " ms/帧, 回退率 "
                      << (100.0 * static_cast<double>(igev_fallbacks) /
                          static_cast<double>(igev_calls)) << "%";
        }
        std::cout << std::endl;
        last_time = now;
        frame_count = 0;
        igev_ms_total = 0.0;
        igev_calls = 0;
        igev_fallbacks = 0;
```

- [ ] **Step 5: 退出时释放**

在 `main` 末尾的 `delete gpu_right;` 之后追加：

```cpp
    delete igevpp;
```

- [ ] **Step 6: 编译验证**

```bash
cd /media/pswaction/Action/CameraCode/binocular_camera
cmake --build build -j"$(nproc)"
```

Expected: 编译通过，无未定义符号。

- [ ] **Step 7: Commit（注意：会包含 main.cpp 原有的未提交改动）**

```bash
git add src/main.cpp
git commit -m "Run IGEV++ disparity after YOLO in recognize stage"
```

---

### Task 7: 离线验证工具（C++ 端到端 + FP16 精度核对）

**Files:**
- Modify: `modeTest/IGEV++/CMakeLists.txt`（新目标 `igev_roi_test`）
- Create: `modeTest/IGEV++/src/igev_roi_test.cpp`
- Create: `tools/check_fp16_accuracy.py`

- [ ] **Step 1: 更新 modeTest CMake**

把 `modeTest/IGEV++/CMakeLists.txt` 中：

```cmake
include_directories(
  ...
  ${CMAKE_SOURCE_DIR}/inc
  ...
)

add_executable(IGEV++
        src/main.cpp
        src/igevpp_engine.cpp
)

...

target_link_libraries(IGEV++
  ...
)
```

替换为（其余不变，保留 MVSDK/PCL/realsense 链接与 TensorRT include）：

```cmake
include_directories(
  ${CUDA_INCLUDE_DIRS}
  ${realsense2_INCLUDE_DIR}
  ${OpenCV_INCLUDE_DIRS}
  ${PCL_INCLUDE_DIRS}
  ${Eigen3_INCLUDE_DIRS}
  ${TENSORRT_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)

link_directories(${TENSORRT_DIR}/lib)

add_executable(igev_roi_test
        src/igev_roi_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../../src/igevpp_engine.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../../src/yolo.cpp
)

target_link_libraries(igev_roi_test
  nvinfer
  nvinfer_plugin
  cudart
  ${OpenCV_LIBS}
  ${PCL_LIBRARIES}
  ${realsense2_LIBRARY}
)
```

- [ ] **Step 2: 写入离线测试程序**

`modeTest/IGEV++/src/igev_roi_test.cpp`：

```cpp
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>

#include <opencv2/opencv.hpp>
#include <opencv2/core/cuda.hpp>

#include "igevpp_engine.hpp"
#include "yolo.hpp"

int main(int argc, char** argv) {
    const std::string left_path =
        argc > 1 ? argv[1]
                 : "/media/pswaction/Action/CameraCode/binocular_camera/data/left_corr/"
                   "2026-3-19-18-56-29-290482.png";
    const std::string right_path =
        argc > 2 ? argv[2]
                 : "/media/pswaction/Action/CameraCode/binocular_camera/data/right_corr/"
                   "2026-3-19-18-56-29-290482.png";
    const std::string dump_prefix = argc > 3 ? argv[3] : "/tmp/igev_roi_20260319";

    const std::string yolo_engine =
        "/media/pswaction/Action/CameraCode/binocular_camera/modejson/v11s_2617_fp16.engine";
    const std::string igev_engine =
        "/media/pswaction/Action/CameraCode/binocular_camera/modejson/igevpp_fp16_384x512.engine";

    cv::Mat left = cv::imread(left_path, cv::IMREAD_COLOR);
    cv::Mat right = cv::imread(right_path, cv::IMREAD_COLOR);
    if (left.empty() || right.empty()) {
        std::cerr << "failed to read image pair\n";
        return 1;
    }
    cv::cuda::GpuMat gl;
    cv::cuda::GpuMat gr;
    gl.upload(left);
    gr.upload(right);

    YOLO yolo(yolo_engine);
    cv::Rect left_rect;
    cv::Rect right_rect;
    yolo.test(gl, left_rect);
    yolo.test(gr, right_rect);
    std::cout << "left_rect=(" << left_rect.x << "," << left_rect.y << ","
              << left_rect.width << "," << left_rect.height << ") "
              << "right_rect=(" << right_rect.x << "," << right_rect.y << ","
              << right_rect.width << "," << right_rect.height << ")" << std::endl;

    if (left_rect.empty() || right_rect.empty()) {
        const int w = 120;
        const int h = 120;
        const int cx = left.cols / 2;
        const int cy = left.rows / 2;
        left_rect = cv::Rect(cx - w / 2, cy - h / 2, w, h);
        right_rect = cv::Rect(left_rect.x - 300, left_rect.y, w, h);
        std::cout << "[info] no detection, synthetic bbox used\n";
    }

    IGEV igev(igev_engine);
    igev.warmup(3);

    float disp = 0.0f;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = igev.computeDisparityAtBall(gl, gr, left_rect, right_rect, disp);
    const auto t1 = std::chrono::steady_clock::now();
    const double ms =
        std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(t1 - t0).count();
    const float rough =
        (left_rect.x + left_rect.width * 0.5f) - (right_rect.x + right_rect.width * 0.5f);
    std::cout << "rough_disp=" << rough << " igev_disp=" << (ok ? disp : -1.0f)
              << " ok=" << ok << " time=" << ms << " ms" << std::endl;

    const int lx = std::clamp(
        static_cast<int>(std::lround(left_rect.x + left_rect.width * 0.5f)) - IGEV::kRoiWidth / 2,
        0, gl.cols - IGEV::kRoiWidth);
    const int ly = std::clamp(
        static_cast<int>(std::lround(left_rect.y + left_rect.height * 0.5f)) - IGEV::kRoiHeight / 2,
        0, gl.rows - IGEV::kRoiHeight);
    const int rx = std::clamp(lx - static_cast<int>(std::lround(rough)), 0,
                              gr.cols - IGEV::kRoiWidth);

    cv::imwrite(dump_prefix + "_left.png",
                left(cv::Rect(lx, ly, IGEV::kRoiWidth, IGEV::kRoiHeight)).clone());
    cv::imwrite(dump_prefix + "_right.png",
                right(cv::Rect(rx, ly, IGEV::kRoiWidth, IGEV::kRoiHeight)).clone());

    cv::Rect ball_in_roi(left_rect.x - lx, left_rect.y - ly,
                         left_rect.width, left_rect.height);
    ball_in_roi &= cv::Rect(0, 0, IGEV::kRoiWidth, IGEV::kRoiHeight);

    std::ofstream meta(dump_prefix + "_meta.txt");
    meta << "origin_delta " << (lx - rx) << "\n";
    meta << "bbox " << ball_in_roi.x << " " << ball_in_roi.y << " "
         << ball_in_roi.width << " " << ball_in_roi.height << "\n";
    meta << "igev_disp " << (ok ? disp : -1.0f) << "\n";
    std::cout << "dumped ROIs to " << dump_prefix << "_{left,right}.png, meta="
              << dump_prefix << "_meta.txt" << std::endl;
    return ok ? 0 : 2;
}
```

- [ ] **Step 3: 写入 FP16 精度核对脚本**

`tools/check_fp16_accuracy.py`：

```python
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
```

- [ ] **Step 4: 构建并运行离线测试**

```bash
cd /media/pswaction/Action/CameraCode/binocular_camera
cmake -S modeTest/IGEV++ -B modeTest/IGEV++/build
cmake --build modeTest/IGEV++/build -j"$(nproc)"
./modeTest/IGEV++/build/igev_roi_test
```

Expected: 打印 `left_rect=(...) right_rect=(...)`、`rough_disp≈400`、`igev_disp≈400±50`、`ok=1`、`time≈<25ms`（含首次调用开销），返回码 0。

- [ ] **Step 5: FP16 精度核对**

```bash
.venv-igev/bin/python tools/check_fp16_accuracy.py \
  --prefix /tmp/igev_roi_20260319 --iters 12
```

若 Task 3 为满足延迟把迭代数降到了 10 或 8，这里的 `--iters` 必须改成降后的值。

Expected: `diff=...px` ≤ 0.5，`PASS`。

- [ ] **Step 6: Commit**

```bash
git add modeTest/IGEV++/CMakeLists.txt modeTest/IGEV++/src/igev_roi_test.cpp tools/check_fp16_accuracy.py
git commit -m "Add offline IGEV++ ROI test and FP16 accuracy check"
```

---

### Task 8: 全量构建与最终验收

**Files:** 无新文件（验证与收尾）

- [ ] **Step 1: 全量构建**

```bash
cd /media/pswaction/Action/CameraCode/binocular_camera
cmake --build build -j"$(nproc)"
```

Expected: 编译通过，`build/binocular_camera` 更新。

- [ ] **Step 2: 实机验证（相机可用时）**

```bash
./build/binocular_camera
```

Expected（终端日志，约 1 秒一行）：

- `[FPS] bi_recognize: N fps | IGEV: X ms/帧, 回退率 Y%`，其中 X ≤ 20ms（预热后）。
- 无球时行为与改造前一致（无 IGEV 调用统计或回退率为 0、不崩溃）。
- 有球时输出深度延续，无 NaN。

若本机未连接相机：跳过本步并在交付说明中注明"实机验证未执行"，以 Task 7 的离线结果作为验收依据。

- [ ] **Step 3: 确认工作区干净（除已知 gitignored 产物）**

```bash
git status --short
```

Expected: 无未提交改动（`modejson/`、`.venv-igev/`、`modeTest/IGEV++/build/` 均被忽略）。

---

## 验收对照（Spec → Task）

| Spec 要求 | 对应 Task |
| --- | --- |
| Python 环境 + ONNX 导出 + trtexec FP16 | Task 1–3 |
| ROI 512×384 原分辨率、粗略视差平移 | Task 5 |
| IGEV 输出视差图采样球处中位数 | Task 5 |
| 回退中心差 + 回退率统计 | Task 4（计算）、Task 6（统计/打印） |
| 去掉多项式补偿、矫正后内参 | Task 4 |
| IGEV 串行于 bi_recognize、无新窗口 | Task 6 |
| 启动 warmup、≤20ms | Task 3（构建时调参）、Task 5（warmup）、Task 6（计时） |
| FP16 vs FP32 ≤0.5px、ONNX vs PyTorch <0.1px | Task 2（自检）、Task 7 |
| 离线端到端验证 | Task 7 |
| 实机回归 | Task 8 |
