/*
Created by hzq on 2025.5.2.
*/

#pragma once

#include <opencv2/opencv.hpp>
#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <fstream>
#include <string>
#include <vector>
#include "NvInferPlugin.h"
#include "common.hpp"
// #include "frecord.hpp"
#include "fstream"

using namespace det;
using namespace std;

class IGEV {
public:
    explicit IGEV(const std::string& engine_file_path);
    ~IGEV();

    // void deal_igev(DataInThreads& data);
    void make_pipe(bool warmup = true);
    void get_disparity(const cv::Mat& left_image,const cv::Mat& right_image);

private:
    void copy_from_Mat(const cv::Mat& left_image,const cv::Mat& right_image,cv::Size& size);
    void letterbox(const cv::Mat& left_image, cv::Mat& left_out, const cv::Mat& right_image, cv::Mat& right_out);
    void infer();
    cv::Mat parse_output();
    // void get_disparity(const cv::Mat& left_image,const cv::Mat& right_image, int centerx, int centery, float& avg_disparity);
    float get_averagedisp(const cv::Mat& disparity,int x,int y);

    // 工具函数
    int type_to_size(nvinfer1::DataType dt);
    int get_size_by_dims(const nvinfer1::Dims& dims);
    float clamp(float val, float min_val, float max_val);

    int num_bindings;
    int num_inputs  = 0;
    int num_outputs = 0;
    cv::Mat T;
    double norm_T;
    double f_left_x;
    double f_left_y;
    double f_right_x;
    double f_right_y;
    double left_cx;
    double left_cy;
    double f_avg;
    // Recorder recorder1;

    std::vector<Binding> input_bindings;
    std::vector<Binding> output_bindings;
    std::vector<void*> host_ptrs;
    std::vector<void*> device_ptrs;
    PreParam left_pparam;
    PreParam right_pparam;
    cv::Size target_size = cv::Size{1920, 1200};

private:
    nvinfer1::ICudaEngine*       engine  = nullptr;
    nvinfer1::IRuntime*          runtime = nullptr;
    nvinfer1::IExecutionContext* context = nullptr;
    cudaStream_t                 stream  = nullptr;
    Logger                       gLogger{nvinfer1::ILogger::Severity::kERROR};
};