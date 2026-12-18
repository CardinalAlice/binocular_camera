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
