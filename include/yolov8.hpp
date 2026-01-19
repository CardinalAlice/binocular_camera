//
// Created by ubuntu on 1/20/23.
//
#ifndef DETECT_NORMAL_YOLOV8_HPP
#define DETECT_NORMAL_YOLOV8_HPP

#include <opencv2/opencv.hpp>
#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <fstream>
#include <string>
#include <vector>
#include "NvInferPlugin.h"
#include "common.hpp"
#include "frecord.hpp"
#include "fstream"

using namespace det;
using namespace std;

#define LEFT 0
#define RIGHT 1

struct HAJIMI
{
    int dw;
    int dh;
};

class YOLOv8
{
public:
    explicit YOLOv8(const std::string& engine_file_path);
    ~YOLOv8();

    void detect_ball(const cv::Mat& image,std::vector<Object>& detected_balls);
    void deal_stereo_roi(DataInThreads& data, bool is_right);
    void dispart_calculate(DataInThreads &data, bool is_right);
    void make_pipe(bool warmup = true);
    cv::Mat  res;

private:
    void infer();
    void copy_from_Mat(const cv::Mat& image, cv::Size& size);
    void letterbox(const cv::Mat& image, cv::Mat& out, cv::Size& size);
    void preprocess(vector<cv::Rect>& bboxes, vector<float>& scores, vector<int>& labels, vector<int>& indices, float score_thres, float iou_thres, int topk, int num_labels); //预处理
    void postprocess_ball(float score_thres = 0.70f, float iou_thres = 0.65f, int topk = 100, int num_labels = 1); //识别处理
    void draw_ball(const cv::Mat& image, std::vector<Object>& ball); //画框
    HAJIMI crop_and_roi(const cv::Mat& image, cv::Mat& out, bool is_right);//裁剪

    // 工具函数
    int type_to_size(nvinfer1::DataType dt);
    int get_size_by_dims(const nvinfer1::Dims& dims);
    float clamp(float val, float min_val, float max_val);
    cv::Mat crop_and_resize_roi(const cv::Mat& image, const cv::Rect& target_box, cv::Point& top_left, int target_size, int& crop_size_out, float& scale_out);
    
    // 球存储容器
    std::vector<Object> ball;

    int num_bindings;
    int num_inputs  = 0;
    int num_outputs = 0;
    std::vector<Binding> input_bindings;
    std::vector<Binding> output_bindings;
    std::vector<void*>   host_ptrs;
    std::vector<void*>   device_ptrs;

    cv::Size size        = cv::Size{640, 640};
    int      num_labels  = 1;
    int      topk        = 100;
    float    score_thres = 0.25f;
    float    iou_thres   = 0.65f;
    std::vector<Object> objs;
    bool     resultFlag  = false;

    PreParam pparam;

    //上一帧左右球对象坐标
    int oldleftx = 0,
    oldlefty = 0,
    oldrightx = 0,
    oldrighty = 0;

    //是否不需要裁剪
    bool not_need_crop;

    //空帧忽略计数器
    int left_empty_count = 0,
    right_empty_count = 0;
    //空帧忽略阈值
    int count_limit;

private:
    nvinfer1::ICudaEngine*       engine  = nullptr;
    nvinfer1::IRuntime*          runtime = nullptr;
    nvinfer1::IExecutionContext* context = nullptr;
    cudaStream_t                 stream  = nullptr;
    Logger                       gLogger{nvinfer1::ILogger::Severity::kERROR};
    // Recorder recorder2;
};

// extern FILE* pipe666;
//信号处理函数
#endif  // DETECT_NORMAL_YOLOV8_HPP
