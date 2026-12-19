#ifndef FFS_ENGINE_HPP
#define FFS_ENGINE_HPP

#include <opencv2/opencv.hpp>
#include <opencv2/core/cuda.hpp>
#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include <string>
#include <vector>

#include "common.hpp"

class FFSStereo {
public:
    static constexpr int kRoiWidth = 400;
    static constexpr int kRoiHeight = 400;
    // FFS 输入宽高必须能被 32 整除；400x400 ROI 四周各复制补齐 8px 到 416x416。
    static constexpr int kModelWidth = 416;
    static constexpr int kModelHeight = 416;
    static constexpr int kModelPadX = (kModelWidth - kRoiWidth) / 2;
    static constexpr int kModelPadY = (kModelHeight - kRoiHeight) / 2;
    // 模型 max_disp=320；把球处残余视差偏置到 128px，避免背景落入负视差区，
    // 同时为球框上下留出余量。
    static constexpr int kResidualBias = 128;
    static constexpr float kMaxValidDisparity = 2000.0f;

    static_assert(kModelWidth >= kRoiWidth && kModelHeight >= kRoiHeight,
                  "FFS model input must be at least as large as the ROI");
    static_assert((kModelWidth - kRoiWidth) % 2 == 0 &&
                      (kModelHeight - kRoiHeight) % 2 == 0,
                  "FFS padding must be symmetric");

    explicit FFSStereo(const std::string& engine_file_path);
    ~FFSStereo();

    FFSStereo(const FFSStereo&) = delete;
    FFSStereo& operator=(const FFSStereo&) = delete;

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
    void captureGraph();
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
    void*  output_host_ = nullptr;
    size_t output_elem_size_ = sizeof(float);
    bool   output_is_fp16_ = false;
    cudaGraphExec_t graph_exec_ = nullptr;
    bool   graph_capture_attempted_ = false;

    cv::cuda::GpuMat rgb_roi_;
    std::vector<cv::cuda::GpuMat> rgb_planes_;
    std::vector<cv::cuda::GpuMat> padded_planes_;
    std::vector<cv::cuda::GpuMat> left_chw_;
    std::vector<cv::cuda::GpuMat> right_chw_;
};

#endif // FFS_ENGINE_HPP
