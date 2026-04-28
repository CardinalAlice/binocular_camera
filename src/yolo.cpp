#include "yolo.hpp"

#include <NvInfer.h>
#include <cassert>
#include <fstream>
#include <algorithm>
#include <stdexcept>
#include <NvInferPlugin.h>
#include <opencv2/cudawarping.hpp>
#include <opencv2/cudaarithm.hpp>
#include <opencv2/cudaimgproc.hpp>

#include "frecord.hpp"


YOLO::YOLO(const std::string &engine_file_path) {
    // 1) 读取模型文件到内存
    std::ifstream file(engine_file_path, std::ios::binary); //读取engine
    assert(file.good()); //检查engine文件是否能用
    file.seekg(0, std::ios::end); //将文件指针移动到文件末尾
    auto size = file.tellg();  //获取当前文件指针位置，即文件大小
    file.seekg(0, std::ios::beg); //将文件指针移回文件开头
    char* trtModelStream = new char[size];
    assert(trtModelStream); //判断这个区域是否被正确分配内存
    file.read(trtModelStream, size); //从文件中读取size字节的数据，并将其存储到trtModelStream指向的内存区域
    file.close();

    // 2) 初始化 TensorRT
    initLibNvInferPlugins(&this->gLogger, "");
    this->runtime = nvinfer1::createInferRuntime(this->gLogger);
    assert(this->runtime != nullptr);

    // 3) 反序列化得到 engine
    this->engine = this->runtime->deserializeCudaEngine(trtModelStream, size);
    assert(this->engine != nullptr);
    delete[] trtModelStream; // 不再需要模型buffer了

    // 4) 创建 context
    this->context = this->engine->createExecutionContext();
    assert(this->context != nullptr);

    // 5) 创建 CUDA Stream (只在构造函数创建一次)
    CHECK(cudaStreamCreate(&this->stream_));
    cv_stream_ = cv::cuda::StreamAccessor::wrapStream(stream_);

    // 6) 获取binding数量, 初始化 input/output binding
    this->num_bindings = this->engine->getNbIOTensors(); //输入输出数量

    // 遍历 bindings （输入输出）
    for (int i = 0; i < this->num_bindings; ++i) {
        det::Binding            binding; //binding结构体
        const char* name = engine->getIOTensorName(i); //获取绑定名称

        nvinfer1::DataType dtype = this->engine->getTensorDataType(name); //获取数据类型

        binding.name             = name;                //存储到binding中
        binding.dsize            = type_to_size(dtype); //把数据类型转换成对应的字节大小存储到binding中

        //处理每个绑定
        nvinfer1::TensorIOMode ioMode = engine->getTensorIOMode(name);
        if (ioMode == nvinfer1::TensorIOMode::kINPUT) {   //处理输入绑定
            this->num_inputs += 1; //输入绑定计数
            nvinfer1::Dims dims = this->engine->getTensorShape(name); //获取当前输入绑定的维度信息
            binding.size = get_size_by_dims(dims); //计算并设置输入绑定的内存大小
            binding.dims = dims; //存储输入绑定的维度信息
            this->input_bindings.push_back(binding); //存输入binding
            //设置维度
            this->context->setInputShape(name, dims);
        } else {    //处理输出绑定
            nvinfer1::Dims dims = this->context->getTensorShape(name); //获取当前输出绑定的维度
            binding.size = get_size_by_dims(dims); //计算并设置输出绑定的内存大小
            binding.dims = dims; //存储输入绑定的维度信息
            this->output_bindings.push_back(binding); //存输出binding
            this->num_outputs += 1; //输出绑定计数
        }
    }

    for (auto& binding : this->input_bindings) {
        void* d_ptr = nullptr;
        CHECK(cudaMalloc(&d_ptr, binding.size * binding.dsize));
        this->device_ptrs.push_back(d_ptr);
    }

    for (auto& binding : this->output_bindings) {
        void* d_ptr = nullptr;
        void* h_ptr = nullptr;
        size_t bytes = binding.size * binding.dsize;
        CHECK(cudaMalloc(&d_ptr, bytes));
        CHECK(cudaHostAlloc(&h_ptr, bytes, cudaHostAllocDefault));
        this->device_ptrs.push_back(d_ptr);
        this->host_ptrs.push_back(h_ptr);
    }

    if (!this->input_bindings.empty()) {
        const auto& input_binding = this->input_bindings.front();
        if (input_binding.dsize != sizeof(float)) {
            throw std::runtime_error("YOLO preprocessing only supports float input tensors.");
        }
    }

    inferMat_.create(inferSize_, CV_32FC3);
    letteredMat_.create(inferSize_, CV_8UC3);
    resizedMat_.create(inferSize_, CV_8UC3);
    preprocessTempMat_.create(inferSize_, CV_8UC3);
    cropSrcView_ = letteredMat_;
    resizedRoiView_ = resizedMat_;
    letterboxRoiView_ = letteredMat_;

    float* d_input_ptr = static_cast<float*>(this->device_ptrs[0]);
    int area = inferSize_.height * inferSize_.width;
    chw_rgb_.reserve(3);
    chw_rgb_.emplace_back(inferSize_, CV_32FC1, d_input_ptr + 0 * area);
    chw_rgb_.emplace_back(inferSize_, CV_32FC1, d_input_ptr + 1 * area);
    chw_rgb_.emplace_back(inferSize_, CV_32FC1, d_input_ptr + 2 * area);
}

YOLO::~YOLO() {
    // 1) 释放 context, engine, runtime
    if (this->context) {
        delete this->context;
        this->context = nullptr;
    }
    if (this->engine) {
        delete this->engine;
        this->engine = nullptr;
    }
    if (this->runtime) {
        delete this->runtime;
        this->runtime = nullptr;
    }

    // 2) 释放 stream
    if (this->stream_) {
        CHECK(cudaStreamDestroy(this->stream_));
        this->stream_ = nullptr;
    }

    for (auto& ptr : this->device_ptrs) {
        if (ptr) {
            CHECK(cudaFree(ptr));
        }
    }
    for (auto& ptr : this->host_ptrs) {
        if (ptr) {
            CHECK(cudaFreeHost(ptr));
        }
    }
}

void YOLO::detectBall(const cv::cuda::GpuMat &image, cv::Rect &result) {
    result = cv::Rect();
    preprocess(image);
    infer();
    postprocessBall(result);
}

void YOLO::preprocess(const cv::cuda::GpuMat &srcImg) {
    if (srcImg.empty()) {
        throw std::invalid_argument("YOLO::preprocess received an empty image.");
    }
    if (srcImg.type() != CV_8UC3) {
        throw std::invalid_argument("YOLO::preprocess expects a CV_8UC3 image.");
    }
    if (this->device_ptrs.empty()) {
        throw std::runtime_error("YOLO input bindings are not allocated.");
    }

    if (!this->input_bindings.empty()) {
        const std::string& name = this->input_bindings.front().name;
        this->context->setInputShape(
            name.c_str(),
            nvinfer1::Dims4(1, 3, inferSize_.height, inferSize_.width));
    }

    if (!cropAndRoi(srcImg)) {
        letterbox(srcImg);
    }
    blobInGpu(letteredMat_);
}

bool YOLO::cropAndRoi(const cv::cuda::GpuMat &srcImg) {
    if (!roi_state_.has_detection || roi_state_.bbox.width <= 0 || roi_state_.bbox.height <= 0) {
        roi_state_.crop_rect = cv::Rect();
        return false;
    }
    if (srcImg.cols < inferSize_.width || srcImg.rows < inferSize_.height) {
        roi_state_.crop_rect = cv::Rect();
        return false;
    }

    const int half_w = inferSize_.width / 2;
    const int half_h = inferSize_.height / 2;
    const int center_x = roi_state_.bbox.x + roi_state_.bbox.width / 2;
    const int center_y = roi_state_.bbox.y + roi_state_.bbox.height / 2;
    const int clamped_x = std::clamp(center_x, half_w, srcImg.cols - half_w);
    const int clamped_y = std::clamp(center_y, half_h, srcImg.rows - half_h);

    const cv::Rect crop_rect(
        clamped_x - half_w,
        clamped_y - half_h,
        inferSize_.width,
        inferSize_.height);
    roi_state_.crop_rect = crop_rect;
    pparam_.ratio = 1.0f;
    pparam_.dw = 0.0f;
    pparam_.dh = 0.0f;
    pparam_.width = static_cast<float>(crop_rect.width);
    pparam_.height = static_cast<float>(crop_rect.height);

    cropSrcView_ = cv::cuda::GpuMat(srcImg, crop_rect);
    cropSrcView_.copyTo(letteredMat_, cv_stream_);
    return true;
}

void YOLO::letterbox(const cv::cuda::GpuMat &srcImg) {
    roi_state_.crop_rect = cv::Rect();
    float scale = std::min(
        static_cast<float>(inferSize_.width) / static_cast<float>(srcImg.cols),
        static_cast<float>(inferSize_.height) / static_cast<float>(srcImg.rows));
    int resizeWidth = std::round(srcImg.cols * scale);
    int resizeHeight = std::round(srcImg.rows * scale);

    float dw = (inferSize_.width - resizeWidth) / 2.0f;
    float dh = (inferSize_.height - resizeHeight) / 2.0f;
    int top = std::round(dh - 0.1f);
    int bottom = std::round(dh + 0.1f);
    int left = std::round(dw - 0.1f);
    int right = std::round(dw + 0.1f);

    resizedRoiView_ = resizedMat_(cv::Rect(0, 0, resizeWidth, resizeHeight));
    cv::cuda::resize(
        srcImg,
        resizedRoiView_,
        cv::Size(resizeWidth, resizeHeight),
        0.0,
        0.0,
        cv::INTER_LINEAR,
        cv_stream_);

    letteredMat_.setTo(cv::Scalar(114, 114, 114), cv_stream_);
    letterboxRoiView_ = letteredMat_(cv::Rect(left, top, resizeWidth, resizeHeight));
    resizedRoiView_.copyTo(letterboxRoiView_, cv_stream_);

    pparam_.ratio = 1.0f / scale;
    pparam_.dw = dw;
    pparam_.dh = dh;
    pparam_.width = static_cast<float>(srcImg.cols);
    pparam_.height = static_cast<float>(srcImg.rows);
}

void YOLO::blobInGpu(const cv::cuda::GpuMat &srcImg) {
    cv::cuda::cvtColor(srcImg, preprocessTempMat_, cv::COLOR_BGR2RGB, 0, cv_stream_);
    preprocessTempMat_.convertTo(inferMat_, CV_32FC3, 1.f / 255.f, 0.0, cv_stream_);
    cv::cuda::split(inferMat_, chw_rgb_, cv_stream_);
}

void YOLO::infer() {
    //设置输入张量地址
    for (int i = 0; i < this->num_inputs; ++i) {
        const std::string& name = this->input_bindings[i].name;
        void* ptr = this->device_ptrs[i];  //输入的 GPU 地址
        this->context->setInputTensorAddress(name.c_str(), ptr);
    }

    //设置输出张量地址
    for (int i = 0; i < this->num_outputs; ++i) {
        const std::string& name = this->output_bindings[i].name;
        void* ptr = this->device_ptrs[this->num_inputs + i];  //输出的 GPU 地址
        this->context->setTensorAddress(name.c_str(), ptr);
    }

    //推理
    if (!this->context->enqueueV3(this->stream_)) {
        std::cerr << "Failed to enqueue inference with enqueueV3" << std::endl;
        return;
    }

    //异步拷贝输出数据到 CPU
    for (int i = 0; i < this->num_outputs; ++i) {
        size_t osize = this->output_bindings[i].size * this->output_bindings[i].dsize;
        void* dst_host = this->host_ptrs[i];
        void* src_dev  = this->device_ptrs[this->num_inputs + i];
        CHECK(cudaMemcpyAsync(dst_host, src_dev, osize, cudaMemcpyDeviceToHost, this->stream_));
    }

    CHECK(cudaStreamSynchronize(this->stream_));
}

void YOLO::postprocessBall(cv::Rect& result) {
    result = cv::Rect();
    if (this->host_ptrs.empty() || this->output_bindings.empty()) {
        roi_state_.has_detection = false;
        roi_state_.bbox = cv::Rect();
        roi_state_.crop_rect = cv::Rect();
        return;
    }

    std::vector<cv::Rect> bboxes;
    std::vector<cv::Rect> lettered_bboxes;
    std::vector<float> scores;

    const auto num_channels = this->output_bindings[0].dims.d[1];
    const auto num_anchors = this->output_bindings[0].dims.d[2];

    float* ptr = static_cast<float*>(this->host_ptrs[0]);
    cv::Mat output(num_channels, num_anchors, CV_32F, ptr);
    output = output.t();

    const float dw = this->pparam_.dw;
    const float dh = this->pparam_.dh;
    const float w = this->pparam_.width;
    const float h = this->pparam_.height;
    const float r = this->pparam_.ratio;
    const int crop_x = static_cast<int>(roi_state_.crop_rect.x);
    const int crop_y = static_cast<int>(roi_state_.crop_rect.y);

    for (int i = 0; i < num_anchors; ++i) {
        float* row_ptr = output.ptr<float>(i);
        float x_center = row_ptr[0] - dw;
        float y_center = row_ptr[1] - dh;
        float box_w = row_ptr[2];
        float box_h = row_ptr[3];

        float* scores_ptr = row_ptr + 4;
        float* max_s_ptr = std::max_element(scores_ptr, scores_ptr + num_labels_);
        float score = *max_s_ptr;
        if (score < score_thres_) {
            continue;
        }

        float x0 = std::clamp((x_center - 0.5f * box_w) * r, 0.f, w);
        float y0 = std::clamp((y_center - 0.5f * box_h) * r, 0.f, h);
        float x1 = std::clamp((x_center + 0.5f * box_w) * r, 0.f, w);
        float y1 = std::clamp((y_center + 0.5f * box_h) * r, 0.f, h);
        cv::Rect lettered_bbox(
            std::max(0, static_cast<int>(std::floor(x_center - 0.5f * box_w))),
            std::max(0, static_cast<int>(std::floor(y_center - 0.5f * box_h))),
            std::max(0, static_cast<int>(std::ceil(box_w))),
            std::max(0, static_cast<int>(std::ceil(box_h))));
        lettered_bbox &= cv::Rect(0, 0, inferSize_.width, inferSize_.height);

        cv::Rect bbox(
            static_cast<int>(x0) + crop_x,
            static_cast<int>(y0) + crop_y,
            static_cast<int>(x1 - x0),
            static_cast<int>(y1 - y0));
        if (bbox.width <= 0 || bbox.height <= 0 ||
            lettered_bbox.width <= 0 || lettered_bbox.height <= 0) {
            continue;
        }

        bboxes.push_back(bbox);
        lettered_bboxes.push_back(lettered_bbox);
        scores.push_back(score);
    }

    if (bboxes.empty()) {
        roi_state_.has_detection = false;
        roi_state_.bbox = cv::Rect();
        roi_state_.crop_rect = cv::Rect();
        drawDetectionsOnLetteredMat({}, -1);
        return;
    }

    auto best_it = std::max_element(scores.begin(), scores.end());
    int best_idx = static_cast<int>(std::distance(scores.begin(), best_it));
    drawDetectionsOnLetteredMat(lettered_bboxes, best_idx);
    result = bboxes[best_idx];
    roi_state_.has_detection = true;
    roi_state_.bbox = result;
}

void YOLO::test(const cv::cuda::GpuMat &srcImg, cv::Rect &result) {
    detectBall(srcImg, result);
}

cv::Rect YOLO::getCropRect() const {
    return roi_state_.crop_rect;
}

void YOLO::downloadLetteredMat(cv::Mat& output) {
    if (letteredMat_.empty()) {
        output.release();
        return;
    }
    letteredMat_.download(output, cv_stream_);
    cv_stream_.waitForCompletion();
}

void YOLO::drawDetectionsOnLetteredMat(const std::vector<cv::Rect>& lettered_bboxes,
                                       int best_idx) {
    cv::Mat debug_image;
    downloadLetteredMat(debug_image);
    if (debug_image.empty()) {
        return;
    }

    for (size_t i = 0; i < lettered_bboxes.size(); ++i) {
        const cv::Scalar color =
            static_cast<int>(i) == best_idx ? cv::Scalar(0, 0, 255) : cv::Scalar(0, 255, 255);
        cv::rectangle(debug_image, lettered_bboxes[i], color, 2);
    }

    letteredMat_.upload(debug_image, cv_stream_);
    cv_stream_.waitForCompletion();
}
