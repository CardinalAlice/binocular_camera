#include "yolo.hpp"

#include <NvInfer.h>
#include <cassert>
#include <fstream>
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

    letteredMat_.create(640, 640, CV_8UC3);
    resizedMat_.create(400, 640, CV_8UC3);
    preprocessTempMat_.create(1200, 1920, CV_8UC3);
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
}

void YOLO::detectBall(const cv::cuda::GpuMat &image, cv::Rect2f &result) {

}

void YOLO::preprocess(const cv::cuda::GpuMat &srcImg, cv::cuda::GpuMat &dstImg) {

}

void YOLO::letterbox(const cv::cuda::GpuMat &srcImg) {
    float scale = std::min((float)inferSize_.width / (float)srcSize_.width, (float)inferSize_.height / (float)srcSize_.height);
    int resizeWidth = std::round(srcImg.size().width * scale);
    int resizeHeight = std::round(srcImg.size().height * scale);

    cv::cuda::resize(srcImg, resizedMat_, cv::Size(resizeWidth, resizeHeight), scale, scale, 1, cv_stream_);

    int right = inferSize_.width - resizeWidth;
    int bottom = inferSize_.height - resizeHeight;
    cv::cuda::copyMakeBorder(resizedMat_, letteredMat_, 0, bottom, 0, right, cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114), cv_stream_);
    blobInGpu(letteredMat_);
}

void YOLO::blobInGpu(cv::cuda::GpuMat &srcImg) {
    // BGR -> RGB
    cv::cuda::cvtColor(srcImg, srcImg, cv::COLOR_BGR2RGB, 0, cv_stream_);
    // Normal
    srcImg.convertTo(srcImg, CV_32FC3, 1.f / 255.f, cv_stream_);

    float* d_input_ptr = (float*)this->device_ptrs[0];
    int area = inferSize_.height * inferSize_.width;

    std::vector<cv::cuda::GpuMat> chw_rgb;
    chw_rgb.emplace_back(inferSize_, CV_32FC1, d_input_ptr + 2 * area);
    chw_rgb.emplace_back(inferSize_, CV_32FC1, d_input_ptr + 1 * area);
    chw_rgb.emplace_back(inferSize_, CV_32FC1, d_input_ptr + 0 * area);

    cv::cuda::split(srcImg, chw_rgb, cv_stream_);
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

void YOLO::test(const cv::cuda::GpuMat &srcImg, cv::Mat &dstImg) {
    letterbox(srcImg);
    inferMat_.download(dstImg);
}
