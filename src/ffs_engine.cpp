#include "ffs_engine.hpp"

#include <NvInferPlugin.h>
#include <cuda_fp16.h>
#include <opencv2/core/cuda_stream_accessor.hpp>
#include <opencv2/cudaarithm.hpp>
#include <opencv2/cudaimgproc.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

std::string toLower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return value;
}

}  // namespace

FFSStereo::FFSStereo(const std::string& engine_file_path) {
    std::ifstream file(engine_file_path, std::ios::binary);
    if (!file.good()) {
        throw std::runtime_error("FFS: engine file not found: " + engine_file_path);
    }
    file.seekg(0, std::ios::end);
    const std::streamsize size = file.tellg();
    file.seekg(0, std::ios::beg);
    std::vector<char> buffer(static_cast<size_t>(size));
    if (!file.read(buffer.data(), size)) {
        throw std::runtime_error("FFS: failed to read engine file: " + engine_file_path);
    }

    initLibNvInferPlugins(&logger_, "");
    runtime_ = nvinfer1::createInferRuntime(logger_);
    if (runtime_ == nullptr) {
        throw std::runtime_error("FFS: failed to create TensorRT runtime");
    }
    engine_ = runtime_->deserializeCudaEngine(buffer.data(), buffer.size());
    if (engine_ == nullptr) {
        throw std::runtime_error(
            "FFS: failed to deserialize engine (TensorRT version mismatch?): " + engine_file_path);
    }
    context_ = engine_->createExecutionContext();
    if (context_ == nullptr) {
        throw std::runtime_error("FFS: failed to create execution context");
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
                dims.d[2] != kModelHeight || dims.d[3] != kModelWidth) {
                throw std::runtime_error(
                    "FFS: engine inputs must be 1x3x416x416; rebuild with tools/export_ffs.py");
            }
            if (engine_->getTensorDataType(name) != nvinfer1::DataType::kFLOAT) {
                throw std::runtime_error("FFS: engine inputs must be float32");
            }
            context_->setInputShape(name, dims);
            const std::string lower_name = toLower(name);
            if (lower_name.find("left") != std::string::npos && left_name_.empty()) {
                left_name_ = name;
                CHECK(cudaMalloc(&left_dev_, 3 * kModelHeight * kModelWidth * sizeof(float)));
            } else if (lower_name.find("right") != std::string::npos && right_name_.empty()) {
                right_name_ = name;
                CHECK(cudaMalloc(&right_dev_, 3 * kModelHeight * kModelWidth * sizeof(float)));
            } else {
                throw std::runtime_error(
                    "FFS: unexpected input tensor name: " + std::string(name));
            }
        } else {
            if (!output_name_.empty()) {
                throw std::runtime_error("FFS: engine must have a single output tensor");
            }
            const nvinfer1::Dims dims = context_->getTensorShape(name);
            if (dims.nbDims != 4 || dims.d[1] != 1 ||
                dims.d[2] != kModelHeight || dims.d[3] != kModelWidth) {
                throw std::runtime_error("FFS: engine output must be 1x1x416x416");
            }
            const nvinfer1::DataType dtype = engine_->getTensorDataType(name);
            if (dtype == nvinfer1::DataType::kHALF) {
                output_is_fp16_ = true;
                output_elem_size_ = sizeof(uint16_t);
            } else if (dtype == nvinfer1::DataType::kFLOAT) {
                output_is_fp16_ = false;
                output_elem_size_ = sizeof(float);
            } else {
                throw std::runtime_error("FFS: engine output must be float32 or float16");
            }
            output_name_ = name;
            CHECK(cudaMalloc(&output_dev_, kModelHeight * kModelWidth * output_elem_size_));
            void* pinned = nullptr;
            CHECK(cudaHostAlloc(&pinned, kModelHeight * kModelWidth * output_elem_size_,
                                cudaHostAllocDefault));
            output_host_ = pinned;
        }
    }
    if (left_dev_ == nullptr || right_dev_ == nullptr || output_host_ == nullptr) {
        throw std::runtime_error("FFS: engine must have left/right inputs and one output");
    }

    rgb_roi_.create(kRoiHeight, kRoiWidth, CV_8UC3);
    rgb_planes_.resize(3);
    padded_planes_.resize(3);
    for (int c = 0; c < 3; ++c) {
        rgb_planes_[c].create(kRoiHeight, kRoiWidth, CV_8UC1);
        padded_planes_[c].create(kModelHeight, kModelWidth, CV_8UC1);
    }
    left_chw_.reserve(3);
    right_chw_.reserve(3);
    for (int c = 0; c < 3; ++c) {
        left_chw_.emplace_back(kModelHeight, kModelWidth, CV_32FC1,
                               static_cast<float*>(left_dev_) + c * kModelHeight * kModelWidth);
        right_chw_.emplace_back(kModelHeight, kModelWidth, CV_32FC1,
                                static_cast<float*>(right_dev_) + c * kModelHeight * kModelWidth);
    }
}

FFSStereo::~FFSStereo() {
    if (graph_exec_) { CHECK(cudaGraphExecDestroy(graph_exec_)); graph_exec_ = nullptr; }
    if (context_) { delete context_; context_ = nullptr; }
    if (engine_) { delete engine_; engine_ = nullptr; }
    if (runtime_) { delete runtime_; runtime_ = nullptr; }
    if (stream_) { CHECK(cudaStreamDestroy(stream_)); stream_ = nullptr; }
    if (left_dev_) { CHECK(cudaFree(left_dev_)); left_dev_ = nullptr; }
    if (right_dev_) { CHECK(cudaFree(right_dev_)); right_dev_ = nullptr; }
    if (output_dev_) { CHECK(cudaFree(output_dev_)); output_dev_ = nullptr; }
    if (output_host_) { CHECK(cudaFreeHost(output_host_)); output_host_ = nullptr; }
}

void FFSStereo::copyRoiToInput(const cv::cuda::GpuMat& image, const cv::Rect& roi,
                               std::vector<cv::cuda::GpuMat>& chw) {
    const cv::cuda::GpuMat view = image(roi);
    cv::cuda::cvtColor(view, rgb_roi_, cv::COLOR_BGR2RGB, 0, cv_stream_);
    cv::cuda::split(rgb_roi_, rgb_planes_, cv_stream_);
    for (int c = 0; c < 3; ++c) {
        cv::cuda::copyMakeBorder(rgb_planes_[c], padded_planes_[c],
                                 kModelPadY, kModelPadY, kModelPadX, kModelPadX,
                                 cv::BORDER_REPLICATE, cv::Scalar(), cv_stream_);
        // 416 engine 内部已包含 ImageNet 归一化，输入保持 RGB [0, 255]。
        padded_planes_[c].convertTo(chw[c], CV_32FC1, 1.0, 0.0, cv_stream_);
    }
}

bool FFSStereo::infer() {
    context_->setInputTensorAddress(left_name_.c_str(), left_dev_);
    context_->setInputTensorAddress(right_name_.c_str(), right_dev_);
    context_->setTensorAddress(output_name_.c_str(), output_dev_);
    if (graph_exec_ != nullptr) {
        CHECK(cudaGraphLaunch(graph_exec_, stream_));
    } else {
        if (!context_->enqueueV3(stream_)) {
            std::cerr << "FFS: enqueueV3 failed" << std::endl;
            return false;
        }
    }
    CHECK(cudaMemcpyAsync(output_host_, output_dev_,
                          kModelHeight * kModelWidth * output_elem_size_,
                          cudaMemcpyDeviceToHost, stream_));
    CHECK(cudaStreamSynchronize(stream_));
    if (graph_exec_ == nullptr && !graph_capture_attempted_) {
        captureGraph();
    }
    return true;
}

void FFSStereo::captureGraph() {
    graph_capture_attempted_ = true;
    cudaGraph_t graph = nullptr;
    cudaError_t status =
        cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal);
    if (status != cudaSuccess) {
        std::cerr << "FFS: cudaStreamBeginCapture failed (" << cudaGetErrorString(status)
                  << "); continuing without CUDA graph" << std::endl;
        cudaGetLastError();
        return;
    }

    const bool enqueued = context_->enqueueV3(stream_);
    status = cudaStreamEndCapture(stream_, &graph);
    if (status != cudaSuccess || !enqueued) {
        if (status != cudaSuccess) {
            std::cerr << "FFS: cudaStreamEndCapture failed (" << cudaGetErrorString(status)
                      << "); continuing without CUDA graph" << std::endl;
            cudaGetLastError();
        } else {
            std::cerr << "FFS: enqueueV3 failed during CUDA graph capture; "
                         "continuing without CUDA graph"
                      << std::endl;
        }
        if (graph != nullptr) {
            cudaGraphDestroy(graph);
        }
        return;
    }

    cudaGraphExec_t exec = nullptr;
    status = cudaGraphInstantiateWithFlags(&exec, graph, 0);
    cudaGraphDestroy(graph);
    if (status != cudaSuccess) {
        std::cerr << "FFS: cudaGraphInstantiate failed (" << cudaGetErrorString(status)
                  << "); continuing without CUDA graph" << std::endl;
        cudaGetLastError();
        if (exec != nullptr) {
            cudaGraphExecDestroy(exec);
        }
        return;
    }
    graph_exec_ = exec;
    std::cout << "FFS: CUDA graph enabled" << std::endl;
}

float FFSStereo::sampleMedian(const cv::Rect& rect_in_roi) const {
    std::vector<float> values;
    values.reserve(static_cast<size_t>(rect_in_roi.width) *
                   static_cast<size_t>(rect_in_roi.height));
    const float* fp32 = static_cast<const float*>(output_host_);
    const __half* fp16 = static_cast<const __half*>(output_host_);
    for (int y = 0; y < rect_in_roi.height; ++y) {
        const size_t row_offset =
            static_cast<size_t>(rect_in_roi.y + kModelPadY + y) *
                static_cast<size_t>(kModelWidth) +
            static_cast<size_t>(rect_in_roi.x + kModelPadX);
        for (int x = 0; x < rect_in_roi.width; ++x) {
            const size_t idx = row_offset + static_cast<size_t>(x);
            const float v = output_is_fp16_ ? __half2float(fp16[idx]) : fp32[idx];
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

bool FFSStereo::computeDisparityAtBall(const cv::cuda::GpuMat& left_corr,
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
    const int left_u = kRoiWidth / 2 + kResidualBias / 2;
    const int right_u = kRoiWidth / 2 - kResidualBias / 2;

    const int lx = std::clamp(static_cast<int>(std::lround(cx_left)) - left_u,
                              0, left_corr.cols - kRoiWidth);
    const int ly = std::clamp(static_cast<int>(std::lround(cy_left)) - kRoiHeight / 2,
                              0, left_corr.rows - kRoiHeight);
    const int rx = std::clamp(static_cast<int>(std::lround(cx_right)) - right_u,
                              0, right_corr.cols - kRoiWidth);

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

void FFSStereo::warmup(int times) {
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
    std::cout << "FFS: warmup " << times << " times" << std::endl;
}
