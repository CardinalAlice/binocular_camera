# binocular_camera

当前深度检测链路使用 **Fast-FoundationStereo**（TensorRT FP16 + CUDA Graph）：

```
采图 -> GPU 立体校正 -> YOLO 左右检测
     -> 左右 400x400 ROI（残余视差偏置 128px）
     -> 四周复制补齐 8px 到 416x416 -> FFS engine
     -> 球框内视差中位数 d_roi
     -> d = (L0.x - R0.x) + d_roi
     -> Z = f * B / d
```

FFS 无有效视差时回退到检测框中心差 `d = cx_L - cx_R`，并在 `[FPS] bi_recognize` 中统计回退率。

## 编译

```bash
cmake -S . -B build
cmake --build build -j"$(nproc)"
```

## Fast-FoundationStereo 导出与引擎构建

权重位于上级目录 `../Fast-FoundationStereo/weights/`：

- `20-30-48`：最快，当前默认（416x416 模型输入、`max_disp=320`、1 iter、
  FP16 + CUDA Graph；RTX 3070 实测完整推理约 13.8ms、约 72 FPS，满足 60 FPS）
- `23-36-37`：精度最高，延迟约高 30%
- `20-26-39`：折中

创建导出环境（仅导出 ONNX 需要，使用 CPU torch）：

```bash
uv venv --python /usr/bin/python3.10 .venv-ffs
uv pip install --python .venv-ffs/bin/python \
  torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv-ffs/bin/python \
  timm==1.0.32 omegaconf imageio pyyaml opencv-python-headless \
  onnx onnxruntime onnxscript
```

导出固定形状 ONNX（输入原始 RGB `[0,255]`、ImageNet 归一化在图内，
`1x3x416x416` -> `1x1x416x416`）：

```bash
.venv-ffs/bin/python tools/export_ffs.py \
  --output modejson/ffs_416_d320_i1.onnx \
  --height 416 --width 416 --iters 1 --max_disp 320
```

转换为 TensorRT FP16 引擎（`modejson/` 在 `.gitignore` 中，不提交）：

```bash
LD_LIBRARY_PATH=/home/pswaction/TensorRT-10.10.0.31/lib \
/home/pswaction/TensorRT-10.10.0.31/bin/trtexec \
  --onnx=modejson/ffs_416_d320_i1.onnx \
  --saveEngine=modejson/ffs_416_d320_i1_raw_rgb_fp16.engine \
  --fp16 --builderOptimizationLevel=2 --memPoolSize=workspace:3072
```

主程序加载的默认引擎为 `modejson/ffs_416_d320_i1_raw_rgb_fp16.engine`。

## 离线验证

使用 `data/left_corr` / `data/right_corr` 已存矫正图跑 YOLO -> FFS：

```bash
cmake -S modeTest/FFS -B modeTest/FFS/build
cmake --build modeTest/FFS/build -j
modeTest/FFS/build/ffs_roi_test
```

对比 C++ FP16 engine 与 PyTorch FP32（同一 ROI 对）：

```bash
.venv-ffs/bin/python tools/check_ffs_fp16_accuracy.py \
  --prefix /tmp/ffs_roi_20261220
```

## 说明

- FFS 输入为矫正后的原始 RGB 图 `[0,255]`，ImageNet 归一化已包含在引擎内，
  C++ 预处理不再重复归一化。
- 左右 ROI 均为 400x400 原分辨率裁剪；左球放在 ROI 的 x=264，右球放在 x=136，
  使球处残余视差约 128px，落在 `max_disp=320` 量程中部，且背景残余视差保持非负。
- FFS 要求输入宽高能被 32 整除，400 不满足；因此 ROI 四周各复制补齐 8px 到
  416x416，推理后再从输出中裁回 400x400 取样。
- `FFSStereo` 在首次推理后捕获并复用 CUDA Graph；捕获失败时自动退回普通
  `enqueueV3`，不影响功能。
