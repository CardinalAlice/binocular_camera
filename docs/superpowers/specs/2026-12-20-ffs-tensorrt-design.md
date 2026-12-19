# Fast-FoundationStereo TensorRT 视差集成设计

日期：2026-12-20
状态：已实现并离线验证（400x400 高分辨率配置）

## 1. 目标

将深度检测的立体匹配模型由 IGEV++ 替换为上级目录中的 Fast-FoundationStereo
（`../Fast-FoundationStereo`），保持原有流水线接线不变：

```
bi_update 采图 -> bi_preprocess 矫正 -> bi_recognize:
  YOLO 左右检测 -> FFS 400x400 ROI -> 补齐 416x416 -> 球框内视差中位数
  -> d = (L0.x - R0.x) + d_roi -> Z = f * B / d
```

FFS 无效时回退到检测框中心差视差，并统计回退率。

## 2. 模型与导出

- 权重：`../Fast-FoundationStereo/weights/20-30-48/model_best_bp2_serialize.pth`。
  该权重在 README 三个 checkpoint 中延迟最低；`23-36-37` 精度最高但延迟约高 30%。
- 导出脚本：`tools/export_ffs.py`（Python venv `.venv-ffs`）。
- 固定输入：`1x3x416x416` float32，原始 RGB `[0,255]`；
  ImageNet 归一化保留在导出图内部。
- 输出：`1x1x416x416` float32，ROI 输入像素单位。
- 参数：`valid_iters=1`、`max_disp=320`、opset 18、dynamo export。
- ONNX 自检：同一合成双目对 ONNX Runtime CPU vs PyTorch CPU 中位数/top 差异为 0。
- 预构建引擎：`modejson/ffs_416_d320_i1_raw_rgb_fp16.engine`（TensorRT 10.10，
  FP16，`--builderOptimizationLevel=2 --memPoolSize=workspace:3072`）。

## 3. ROI、补齐与残余视差偏置

直接沿用 IGEV 的 `R0.x = L0.x - d_rough` 会让球处残余视差接近 0，而场景背景
残余视差为负（超出 FFS 的 `[0, max_disp]` 搜索范围）。实测该输入下 FFS 输出
饱和到接近 `max_disp`，球处视差错误（约 361px）。

因此将左右球放到 ROI 的对称位置：

- 左球中心：`u_L = 264`（`200 + kResidualBias/2`）
- 右球中心：`u_R = 136`（`200 - kResidualBias/2`）
- `kResidualBias = 128`，球处残余视差落在 `max_disp=320` 量程中部，
  背景残余视差保持非负；实测输出 `<=0` 和 `>320` 的比例均为 0%。
- 仍按 `d = (L0.x - R0.x) + d_roi` 还原全分辨率视差，边界 clamp 后公式不变。

FFS 要求输入宽高能被 32 整除，而目标 ROI 为 400x400，因此：

- 对 400x400 ROI 四周各做 8px `BORDER_REPLICATE` 复制补齐，得到 416x416；
- 推理完成后从输出中心裁回 400x400，再按球框位置取中位数。

## 4. C++ 封装

`include/ffs_engine.hpp` / `src/ffs_engine.cpp`，类 `FFSStereo`：

- 加载固定形状 TensorRT engine，校验 `1x3x416x416` 输入与 `1x1x416x416` 输出。
- 通过名称匹配 `left`/`right` 输入与单输出，兼容预构建引擎的
  `left`/`right`/`disp` 和 `tools/export_ffs.py` 的
  `left_image`/`right_image`/`disparity`。
- GPU 预处理：`BGR -> RGB`，按通道补齐到 416x416 后转 float32 `[0,255]`
  写入 engine 输入 buffer；引擎内部完成 ImageNet 归一化。
- 首次推理后捕获 CUDA Graph，后续使用 `cudaGraphLaunch`；捕获失败时自动
  退回 `enqueueV3`。
- 推理结果异步 D2H 到 pinned 内存并同步，再从 8px 偏移处按 400x400 坐标取样。
- 兼容输出 float32/float16；球框区域有效像素（有限、`0 < d <= 2000`）中位数，
  有效像素数不少于 `max(9, 面积 * 20%)`。
- 任何无效情况返回 `false`，主流程回退中心差视差。

## 5. 验证结果（RTX 3070）

- `trtexec` 纯 GPU 计算：均值 `13.24 ms`，吞吐 `75.25 qps`。
- C++ wrapper 离线测试 30 次：均值 `13.77 ms`，中位数 `13.58 ms`，最大
  `15.11 ms`，等效约 `72.6 FPS`，全部低于 `16.67 ms`。
- 300 帧连续测试（400x400 输入 + 补齐 + 完整 wrapper）：均值 `13.94 ms`，
  P95/P99 `15.20/15.46 ms`，重复帧率 `71.75 FPS`，`0/300` 帧超过 `16.67 ms`。
- 真实球图：C++ FP16 1 iter 球处视差 `169.500 px`；
  PyTorch FP32 1 iter 为 `169.434 px`（差 `0.066 px`），4 iter 为 `169.355 px`
  （差 `0.145 px`），均通过 `0.5 px` 阈值。
- 合成视差：150px -> 150.00px，300px -> 300.00px；接近 `max_disp=320` 的
  315px 输出会偏离，使用时需注意量程边界。

## 6. 涉及文件

- 新增：`include/ffs_engine.hpp`、`src/ffs_engine.cpp`、`tools/export_ffs.py`、
  `tools/check_ffs_fp16_accuracy.py`、`modeTest/FFS/`。
- 修改：`src/main.cpp`、`include/frecord.hpp`、`src/frecord.cpp`、
  `src/depth_calculating.cpp`、`CMakeLists.txt`、`Readme.md`、`.gitignore`。
- 移除：`include/igevpp_engine.hpp`、`src/igevpp_engine.cpp`、
  `modeTest/IGEV++/`、`tools/export_igev.py`、`tools/check_fp16_accuracy.py`。
- 引擎产物：`modejson/ffs_416_d320_i1_raw_rgb_fp16.engine`（`modejson/` 不入库）。
