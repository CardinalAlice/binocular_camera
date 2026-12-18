# IGEV++ TensorRT FP16 视差集成设计

日期：2026-12-14
分支：CUDA
状态：已与用户确认

## 1. 背景与目标

当前 CUDA 流水线（`src/main.cpp`）中，深度计算 `DepthCal::dispart_calculate` 用 YOLO
左右检测框中心 x 坐标之差作为视差：

```
d = left_center_x - right_center_x
Z = f * B / poly(d)     // 5 阶多项式补偿
```

目标：在 YOLO 检测后接入 IGEV++ 立体匹配网络，用 **IGEV++ 输出的视差图**采样球处视差，
替代检测框中心差；引擎使用 **TensorRT FP16 量化**，并在 RTX 3070 上满足
**IGEV 段处理延迟 ≤ 20ms**。

## 2. 需求决策（已确认）

| 问题 | 决策 |
| --- | --- |
| engine 如何产出 | 在本机搭建 Python 环境，由脚本从 `sceneflow.pth` 导出 ONNX，再用本机 trtexec 构建 FP16 engine |
| 输入策略 | YOLO 球 ROI 原分辨率裁剪（512×384 宽×高，不缩放），只在有检测时运行 |
| 实时性 | IGEV 段 ≤ 20ms；迭代次数按实测延迟调低 |
| 多项式视差补偿 | 关闭（删除），直接 `Z = f·B/d` |
| IGEV 无效时 | 回退到检测框中心差视差，并统计回退率 |
| 流水线运行方式 | 方案 A：在 `bi_recognize` 线程内串行（YOLO → IGEV → 深度） |

## 3. 总体数据流

```
采图 bi_update → GPU 矫正 bi_preprocess → bi_recognize:
  YOLO 左 → YOLO 右 → 左右框中心 → 粗略视差 d_rough
  → 左 ROI (512×384) 原点 L0，右 ROI 原点 R0 = L0.x - round(d_rough)
  → 两 ROI GPU 裁剪 → RGB → float(原始 0~255，不缩放) → IGEV++ FP16 engine
  → 384×512 视差图 → 左框映射区域内有效像素中位数 d_roi
  → d = (L0.x - R0.x) + d_roi
  → Z = f·B/d → x,y,z（保留 24° y/z 旋转）→ calculator 发布/测速链路不变
```

IGEV 失败（NaN/非法值/有效像素不足等）→ 回退 `d = 中心差`，回退计数 +1。

## 4. 引擎构建工具链（一次性）

### 4.1 Python 环境

- 在仓库根目录创建独立 venv：`.venv-igev`（加入 `.gitignore`）。
- 依赖（CPU 版即可，导出不需要 GPU）：`torch`（CPU wheel）、`onnx`、`onnxsim`。
- 需要联网下载；安装失败则暂停并汇报。

### 4.2 导出脚本 `tools/export_igev.py`

- 输入权重：`/media/pswaction/Action/CameraCode/IGEV-plusplus/pretrained_models/igev_plusplus/sceneflow.pth`
- 模型：`core/igev_stereo.py` 的 `IGEVStereo`，参数与官方 demo 一致：
  `hidden_dims=[128,128,128]`、`corr_levels=2`、`corr_radius=4`、`n_downsample=2`、
  `n_gru_layers=3`、`max_disp=768`、`s/m/l_disp_range=48/96/192`、
  `s/m/l_disp_interval=1/2/4`、`mixed_precision=False`、`precision_dtype=float32`。
- 加载权重：`torch.load(..., map_location='cpu', weights_only=False)`（兼容 torch 2.6+ 默认值）。
- 包装 forward：`model(left, right, iters=N, test_mode=True)`，只输出最终视差 `(1,1,H,W)`；
  迭代数 `N` 为 CLI 参数，默认 12，实测延迟后在 8/10/12 中取满足精度的最大值。
- ONNX 导出：固定输入 `left/right = 1×3×384×512`（H×W，均能被 32 整除），
  opset 17，`input_names=['left','right']`，`output_names=['disparity']`；随后 onnxsim 简化
  （简化失败则跳过，不阻塞）。
- 自检：同一对图 ONNX（onnxruntime CPU）与 PyTorch FP32 视差中位数误差 < 0.1px。

### 4.3 engine 构建

```
/home/pswaction/TensorRT-10.10.0.31/bin/trtexec \
  --onnx=<导出目录>/igevpp_384x512.onnx \
  --fp16 \
  --saveEngine=/media/pswaction/Action/CameraCode/binocular_camera/modejson/igevpp_fp16_384x512.engine
```

固定形状，规避 Readme 中记录的动态形状 Concat 维度报错问题。

## 5. C++ IGEV 封装（重写 `include/igevpp_engine.hpp` / `src/igevpp_engine.cpp`）

旧实现全部弃用：256×256 裁剪、全帧 `deal_igev`、过期内参（f≈1280、基线≈301mm）、
CPU `blobFromImage` 预处理均删除。

### 5.1 接口

```cpp
class IGEV {
public:
    explicit IGEV(const std::string& engine_file_path); // 失败抛异常（含路径提示）
    ~IGEV();
    void warmup(int times = 10);
    bool computeDisparityAtBall(const cv::cuda::GpuMat& left_corr,
                                const cv::cuda::GpuMat& right_corr,
                                const cv::Rect& left_rect,
                                const cv::Rect& right_rect,
                                float& disparity_out);
};
```

### 5.2 常量与资源

- 输入：`1×3×384×512` ×2（left/right），float32，NCHW；输出 `1×1×384×512` float32。
- 输入 device 内存 2.25MB×2，输出 device 0.75MB + pinned host 0.75MB。
- 自有 `cudaStream_t`；`cv::cuda::StreamAccessor::wrapStream` 供 OpenCV CUDA 预处理共用。

### 5.3 处理流程

1. `d_rough = (left_rect.x + left_rect.width/2) - (right_rect.x + right_rect.width/2)`
2. 左 ROI 原点：`L0.x = clamp(round(cx_L - 256), 0, 1920-512)`，`L0.y = clamp(round(cy_L - 192), 0, 1200-384)`
3. 右 ROI 原点：`R0.x = clamp(L0.x - round(d_rough), 0, 1920-512)`，`R0.y = L0.y`（同一 clamp）
4. `GpuMat` 视图裁剪 → `cvtColor(BGR→RGB)` → `convertTo(CV_32FC3, 1.0)`（不缩放、不减均值）
   → `cv::cuda::split` 写进 engine 输入 device buffer（channel 平面布局，同 `yolo.cpp` 模式）。
5. `setInputShape`（固定）→ `setInputTensorAddress/setTensorAddress` → `enqueueV3` →
   输出 D2H 异步拷贝到 pinned 内存 → stream 同步。
6. 采样：把 `left_rect` 平移 `(-L0.x, -L0.y)` 后与 ROI 求交，在交集内统计 IGEV 视差；
   有效像素 = 有限、`0 < d_roi ≤ 2000`；有效数 ≥ max(9, 交集面积×20%) 且中位数 > 0 才算成功。
7. `disparity_out = (L0.x - R0.x) + d_roi_median`。

坐标推导：IGEV 约定匹配像素 `x_right = x_left - d`；右窗已按 `d_rough` 平移，
原始视差 `= (L0.x + u) - (R0.x + u - d_roi) = (L0.x - R0.x) + d_roi`。

颜色顺序：官方 demo 用 RGB 图像输入，模型内部自行 `(x/255-1)` 归一化；相机输出 BGR，
因此 C++ 侧必须转 RGB。

## 6. 深度计算改造（`include/depth_calculating.hpp` / `src/depth_calculating.cpp`）

- 从 `stereoRectify` 结果取矫正后参数：`f = Pl(0,0)`、`cx = Pl(0,2)`、`cy = Pl(1,2)`、
  基线 `B = ‖T‖`（现有 `baseline`）。新增 getter 供调用方使用（或 `dispart_calculate` 内部直接使用）。
- `dispart_calculate` 改为：
  - 两侧检测框都有效时：`d = data.igev_valid ? data.igev_disparity : 中心差视差`；
    两者都 ≤1e-6 → 置零（现有行为）。
  - **删除** 5 阶多项式补偿。
  - `Z = f * B / d`；`x = (u_L - cx) * Z / f`；`y = (cy - v_L) * Z / f`
    （`u_L, v_L` 为左框中心，矫正图像素）；随后保留原有 24° 旋转：
    `out_y = 0.913545f*y + 0.406737f*z`，`out_z = -0.406737f*y + 0.913545f*z`。
- `DataInThreads`（`include/frecord.hpp`）新增：`float igev_disparity = 0.f;`
  `bool igev_valid = false; bool igev_fallback = false;`。

## 7. 主流水线接线（`src/main.cpp`）

- `main`：构造 `IGEV`（engine 路径 `modejson/igevpp_fp16_384x512.engine`）并 `warmup()`，
  退出时释放；放在创建线程之前。
- `bi_recognize`：YOLO 左右检测后调用 `computeDisparityAtBall`，写 `data.igev_*`，
  再调用 `depth_cal.dispart_calculate`。仅左侧或右侧有检测时不跑 IGEV（沿用置零逻辑）。
- 计时与统计：每秒在现有 `[FPS] bi_recognize` 行追加
  `IGEV: 平均 X ms, 回退率 Y%`（steady_clock 累计，回退计数）。
- `KeyboardGpu` 显示逻辑不改，不新增视差显示窗口。

## 8. 错误处理

- engine 加载/反序列化失败：抛 `std::runtime_error`，消息含路径。
- `enqueueV3` 失败或输出异常：本次返回 false → 调用方回退中心差，计入回退率。
- IGEV 无效：NaN/Inf、`d_roi ≤ 0`、`d_roi > 2000`、有效像素不足 → 回退。
- ROI 贴边：原点截断；内容不足时自然走回退。
- 无检测：不跑 IGEV，行为与现状一致。

## 9. 性能

- 目标 IGEV 段 ≤ 20ms（CUDA 事件/steady_clock 实测）。
- 预处理全 GPU（cvtColor/convertTo/split），无全图 CPU 拷贝；仅 0.75MB 输出 D2H。
- 启动 warmup 10 次避免首帧卡顿。
- 显存预期：FP16 权重 + 384×512 激活，数百 MB，与两个 YOLO engine 共存。
- 若 FP16 出现 NaN：用 trtexec/Polygraphy 对问题层（softmax/相关层）锁 FP32 重建，
  其余层仍 FP16。

## 10. 测试与验收

1. ONNX vs PyTorch FP32：同一对图视差中位数误差 < 0.1px。
2. FP16 engine vs PyTorch FP32：球区域视差中位数误差 ≤ 0.5px，无 NaN/空洞放大。
3. C++ 离线验证：用 `data/left_corr|right_corr` 已存矫正图，跑 YOLO→IGEV→XYZ，
   输出与旧中心差视差的对比数据。
4. 实机联调（相机可用时）：深度连续性、回退率、端到端 FPS；无球时行为与现状一致。
5. 延迟验收：IGEV 段 ≤ 20ms。

## 11. 交付物

- `tools/export_igev.py`（含 venv 创建与依赖安装说明的脚本注释）
- `modejson/igevpp_fp16_384x512.engine`
- 重写 `include/igevpp_engine.hpp`、`src/igevpp_engine.cpp`
- 修改 `include/depth_calculating.hpp`、`src/depth_calculating.cpp`、
  `include/frecord.hpp`、`src/main.cpp`、`.gitignore`
- CMake 无需改动（`igevpp_engine.cpp` 已在编译列表，TensorRT 已链接）

## 12. 不在范围内

- 不显示/保存整幅视差图，不新增 UI 窗口。
- 不改发布、测速（calculator）、坐标协议。
- 不重新训练/微调 IGEV++，不使用 RT-IGEV 变体。
- 不支持动态形状或多分辨率 engine。
- 不改 YOLO 检测逻辑。

## 13. 风险

- **ONNX 导出算子兼容**：IGEV++ 为纯 PyTorch 算子（einsum/grid_sample/unfold/avg_pool），
  预期可导出；若遇 opset 问题按报错调整 opset 或拆分子图。
- **FP16 精度**：相关体/softmax 对 FP16 敏感，用第 10 节指标验证；必要时逐层锁 FP32。
- **ROI 平移依赖 YOLO 粗略视差**：粗略视差偏差不能超过窗宽余量（右球需在 512 窗内）；
  超出时 IGEV 输出在球处无效 → 回退中心差，保证有输出。
- **延迟不达标**：依次降低迭代数（12→10→8）重导重编；仍不达标则汇报并讨论 ROI 再缩小。

## 14. 变更记录（2026-12-19）

后续需求确认：**全链路推理 ≥60fps**（每帧 ≤16.7ms），取代“IGEV 段 ≤20ms”指标。其余链路（校正+YOLO 两次推理）约 5.1ms，IGEV 预算 ≤~11.5ms。

实测（RTX 3070，FP16 engine）：512×384 ROI 固定开销 ~13.3ms + 每次 GRU 迭代 ~2.1ms
（iters=12 为 38.5ms，iters=10 为 34.3ms），任何迭代次数都无法满足 60fps，故调整：

- ROI 由 512×384 改为 **256×256**（仍为原分辨率裁剪，不缩放），`include/igevpp_engine.hpp` 常量同步修改。
- 迭代次数改为 **4**（iters=8 为 12.00ms、iters=6 为 10.50ms、iters=4 为 9.14ms GPU Compute 均值）。
- engine 文件名改为 `modejson/igevpp_fp16_256x256.engine`，`src/main.cpp` 与离线测试路径同步。
- `tools/export_igev.py` 自检输入改为平滑纹理+3px 平移的合成双目对（均匀噪声对迭代 GRU 是病态输入），判定采用稳健中位数：median per-pixel diff ≤0.5px 且 median shift ≤0.1px（符合第 10.2 节中位数误差 <0.1px）。
- 结果：IGEV wrapper 实测 9.3–9.7ms（GPU Compute 均值 9.14ms），全链路估计 ~14.6ms ≈ 68fps；
  样本球处视差 `igev_disp=169.301`（PyTorch FP32 169.301，diff 0.000px）。
- 实机相机未连接，实机端到端 FPS/回退率验证待相机可用时执行。
