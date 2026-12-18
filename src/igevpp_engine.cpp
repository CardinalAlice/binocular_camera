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
