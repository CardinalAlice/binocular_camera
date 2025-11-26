/*
Created by hzq on 2025.5.2.
TensorRT 10.10.0.31.
*/
#include "igevpp_engine.hpp"
#include <opencv2/opencv.hpp>
#include <cassert>
#include <iostream>
#include <cstring>
#include <fstream>

// TensorRT Plugin
#include "NvInferPlugin.h"

using namespace std;

// IGEV::IGEV(const std::string& engine_file_path) : recorder1("ball")
IGEV::IGEV(const std::string& engine_file_path)
{
    // 定义参数
    // T = (cv::Mat_<double>(1, 3) << -3.01815824e+02, 2.72103676e-01, -2.42816146e+00);
    // norm_T = cv::norm(T, cv::NORM_L2);
    // f_left_x = 1.28047549e+03;
    // f_left_y = 1.28000807e+03;
    // f_right_x = 1.27726049e+03;
    // f_right_y = 1.27697193e+03;
    // left_cx = 9.74553934e+02;
    // left_cy = 6.28167690e+02;
    // f_avg = (f_left_x + f_right_x)/2;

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
    CHECK(cudaStreamCreate(&this->stream));

    // 6) 获取binding数量, 初始化 input/output binding
    this->num_bindings = this->engine->getNbIOTensors(); //输入输出数量

    // 遍历 bindings （输入输出）
    for (int i = 0; i < this->num_bindings; ++i) {
        Binding            binding; //binding结构体
        const char* name = engine->getIOTensorName(i); //获取绑定名称

        nvinfer1::DataType dtype = this->engine->getTensorDataType(name); //获取数据类型

        binding.name             = name;                //存储到binding中
        binding.dsize            = type_to_size(dtype); //把数据类型转换成对应的字节大小存储到binding中

        //处理每个绑定
        nvinfer1::TensorIOMode ioMode = engine->getTensorIOMode(name);
        bool isInput = (ioMode == nvinfer1::TensorIOMode::kINPUT); //判断绑定是输入还是输出
        if (isInput) {   //处理输入绑定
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
}

IGEV::~IGEV()
{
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
    if (this->stream) {
        CHECK(cudaStreamDestroy(this->stream));
        this->stream = nullptr;
    }

    // 3) 释放显存
    for (auto& ptr : this->device_ptrs) {
        if (ptr) {
            CHECK(cudaFree(ptr));
        }
    }
    // 4) 释放CPU内存
    for (auto& ptr : this->host_ptrs) {
        if (ptr) {
            CHECK(cudaFreeHost(ptr));
        }
    }
}

//把数据类型转换成对应字节大小
int IGEV::type_to_size(nvinfer1::DataType dt) {
    switch (dt) {
    case nvinfer1::DataType::kFLOAT: return 4;
    case nvinfer1::DataType::kHALF:  return 2;
    case nvinfer1::DataType::kINT8:  return 1;
    case nvinfer1::DataType::kINT32: return 4;
    default: return 4; // 默认float
    }
}

//根据dims计算总元素个数 = c*h*w (batch=1时)，用于分配内存
int IGEV::get_size_by_dims(const nvinfer1::Dims& dims) {
    int size = 1;
    for (int i = 0; i < dims.nbDims; i++) {
        size *= dims.d[i];
    }
    return size;
}

//clamp函数用于限制数值在指定范围内
float IGEV::clamp(float val, float min_val, float max_val) {
    if (val < min_val) return min_val;
    if (val > max_val) return max_val;
    return val;
}

//分配显存及模型热身
void IGEV::make_pipe(bool warmup)
{
    //为输入分配显存
    for (auto& bindings : this->input_bindings) {
        void* d_ptr = nullptr;
        CHECK(cudaMalloc(&d_ptr, bindings.size * bindings.dsize)); //为每个输入分配GPU内存
        this->device_ptrs.push_back(d_ptr);
    }

    //为输出分配显存 & host内存
    for (auto& bindings : this->output_bindings) {
        void * d_ptr = nullptr, *h_ptr = nullptr;
        size_t size = bindings.size * bindings.dsize;
        CHECK(cudaMalloc(&d_ptr, size)); //为每个输出分配GPU内存
        CHECK(cudaHostAlloc(&h_ptr, size, cudaHostAllocDefault)); //为每个输出分配主机内存。用于分配页锁定内存，允许通过异步操作直接将数据从GPU拷贝到主机，或从主机拷贝到GPU
        this->device_ptrs.push_back(d_ptr);
        this->host_ptrs.push_back(h_ptr);
    }

    //Warmup
    if (warmup) {
        for (int i = 0; i < 10; i++) {
            //这里简单地把输入buffer清零
            for (int in_idx = 0; in_idx < this->num_inputs; in_idx++) {
                auto& in_binding = this->input_bindings[in_idx];
                size_t bytes = in_binding.size * in_binding.dsize;
                CHECK(cudaMemsetAsync(this->device_ptrs[in_idx], 0, bytes, this->stream));
            }
            //做一次推理
            this->infer();
        }
        std::cout << "model warmup 10 times" << std::endl;
    }
}

void IGEV::letterbox(const cv::Mat& left_image, cv::Mat& left_out,
                     const cv::Mat& right_image, cv::Mat& right_out)
{
    cv::dnn::blobFromImage(left_image, left_out, 1.0, cv::Size(), cv::Scalar(0,0,0), false, false, CV_32F);
    cv::dnn::blobFromImage(right_image, right_out, 1.0, cv::Size(), cv::Scalar(0,0,0), false, false, CV_32F);
}

//将图像预处理后拷贝到GPU，固定输入图像的size
void IGEV::copy_from_Mat(const cv::Mat& left_image,const cv::Mat& right_image,cv::Size& size)
{
    cv::Mat left_nchw,right_nchw;
    this->letterbox(left_image, left_nchw, right_image, right_nchw);

    //获取输入绑定的名称
    const char* left_input_name = this->engine->getIOTensorName(0);
    const char* right_input_name = this->engine->getIOTensorName(1);
    //设置Binding维度
    this->context->setInputShape(left_input_name, nvinfer1::Dims4(1, 3, size.height, size.width));
    this->context->setInputShape(right_input_name, nvinfer1::Dims4(1, 3, size.height, size.width));

    //计算左图像的字节数并拷贝到GPU
    size_t left_bytes = left_nchw.total() * left_nchw.elemSize();
    CHECK(cudaMemcpyAsync(
        this->device_ptrs[0],  //左图像的 GPU 内存地址
        left_nchw.ptr<float>(), 
        left_bytes, 
        cudaMemcpyHostToDevice, 
        this->stream
    ));

    //计算右图像的字节数并拷贝到GPU
    size_t right_bytes = right_nchw.total() * right_nchw.elemSize();
    CHECK(cudaMemcpyAsync(
        this->device_ptrs[1],  //右图像的GPU内存地址
        right_nchw.ptr<float>(), 
        right_bytes, 
        cudaMemcpyHostToDevice, 
        this->stream
    ));
}

//推理
void IGEV::infer()
{
    //推理的核心：将输入数据传递给模型进行推理
    //设置输入张量地址
    for (int i = 0; i < this->num_inputs; ++i) {
        const std::string& name = this->input_bindings[i].name;
        void* ptr = this->device_ptrs[i];  // 输入的 GPU 地址
        this->context->setInputTensorAddress(name.c_str(), ptr);
    }

    //设置输出张量地址
    for (int i = 0; i < this->num_outputs; ++i) {
        const std::string& name = this->output_bindings[i].name;
        void* ptr = this->device_ptrs[this->num_inputs + i];  // 输出的 GPU 地址
        this->context->setTensorAddress(name.c_str(), ptr);
    }

    //推理
    if (!this->context->enqueueV3(this->stream)) {
        std::cerr << "Failed to enqueue inference with enqueueV3" << std::endl;
        return;
    }

    //异步拷贝输出数据到CPU
    for (int i = 0; i < this->num_outputs; ++i) {
        size_t osize = this->output_bindings[i].size * this->output_bindings[i].dsize;
        void* dst_host = this->host_ptrs[i];
        void* src_dev  = this->device_ptrs[this->num_inputs + i];
        CHECK(cudaMemcpyAsync(dst_host, src_dev, osize, cudaMemcpyDeviceToHost, this->stream));
    }

    //等待完成
    CHECK(cudaStreamSynchronize(this->stream));
}

cv::Mat IGEV::parse_output(){
    auto output_1 = this->output_bindings[0].dims.d[0];
    auto output_2 = this->output_bindings[0].dims.d[1];
    auto H = this->output_bindings[0].dims.d[2];
    auto W = this->output_bindings[0].dims.d[3];

    float* ptr = static_cast<float*>(this->host_ptrs[0]);
    cv::Mat output(H, W, CV_32F, ptr);

    cv::Mat disp_normalized;
    cv::normalize(output, disp_normalized, 0, 255, cv::NORM_MINMAX, CV_8U);  // 归一化到 0-255
    cv::resize(disp_normalized, disp_normalized, target_size);
    cv::applyColorMap(disp_normalized, disp_normalized, cv::COLORMAP_JET);  // 使用 Jet 伪彩色映射
    cv::imshow("Disparity Map", disp_normalized);
    cv::imwrite("/home/pswaction/Action/CameraCode/binocular_camera/modeTest/IGEV++/pic/disparity_map_test1.jpg", disp_normalized);
    cv::waitKey(1);
    return output;
}

void IGEV::get_disparity(const cv::Mat& left_image,const cv::Mat& right_image) {
    this->copy_from_Mat(left_image,right_image,target_size);
    std::cout << "拷贝成功" << std::endl;
    this->infer();
    std::cout << "推理成功" << std::endl;
    cv::Mat disp = this->parse_output();
    std::cout << "输出误差图成功" << std::endl;
    // avg_disparity = this->get_averagedisp(disp,centerx,centery);
}

float IGEV::get_averagedisp(const cv::Mat& disparity,int x,int y){
    CV_Assert(disparity.type() == CV_32F);

    int rows = disparity.rows;
    int cols = disparity.cols;
    float sum = 0.0f;
    int count = 0;

    for (int dy = -1;dy <= 1;++dy){
        for (int dx = -1; dx <= 1; ++dx){
            int nx = x + dx;
            int ny = y + dy;
            if(nx >= 0 && nx < cols && ny >= 0 && ny < rows){
                float val = disparity.at<float>(ny,nx);
                if (!std::isnan(val) && val > 0){
                    sum += val;
                    count++;
                }
            }
        }
    }

    return (count > 0) ? (sum / count) : -1.0f;
}


// void IGEV::deal_igev(DataInThreads& data)
// {
//     try
//     {
//         extern int fps_get;
//         cv::Mat newdisparity;
//         float disp = 0.f;
//         int query_x = data.left_resized.cols / 2;
//         int query_y = data.left_resized.rows / 2;
//         if(data.left_obj_x > 0 && data.left_obj_y > 0)
//         {
//             float qx = (static_cast<float>(data.left_obj_x) - static_cast<float>(data.top_left.x)) / data.scale_l;
//             float qy = (static_cast<float>(data.left_obj_y) - static_cast<float>(data.top_left.y)) / data.scale_l;
//             qx = std::clamp(qx,0.0f,255.0f);
//             qy = std::clamp(qy,0.0f,255.0f);
//             query_x = static_cast<int>(std::round(qx));
//             query_y = static_cast<int>(std::round(qy));
//         }
//         if(data.left_resized.empty())
//         {
//             cout << "空图传入视差计算" << endl;
//         }
//         else
//         {
//             this->get_disparity(data.left_resized,data.right_resized,query_x,query_y,disp);
//         }
//         float real_disp = disp * data.scale_l;
//         std::cout << "原始视差(ROI-256尺度)@YOLO: (" << query_x << "," << query_y << ") -> " << disp << " 像素" << std::endl;
//         std::cout << "真实视差(原图尺度): " << real_disp << " 像素" << std::endl;
//         std::cout << "scale_l=" << data.scale_l << ", scale_r=" << data.scale_r << ", disp256=" << disp << std::endl;
//         // TODO：是否计算丢帧数
//         if(real_disp > 0)
//         {
//             float u = static_cast<float>(data.top_left.x) + static_cast<float>(query_x) * data.scale_l;
//             float v = static_cast<float>(data.top_left.y) + static_cast<float>(query_y) * data.scale_l;
//
//             data.z = static_cast<float>(f_avg * norm_T / real_disp);
//             data.x = (u - static_cast<float>(left_cx)) * data.z / static_cast<float>(f_left_x);
//             data.y = (v - static_cast<float>(left_cy)) * data.z / static_cast<float>(f_left_y);
//             std::cout << "左相机坐标系下坐标: (" << data.x << ", " << data.y << ", " << data.z << ")" << std::endl;
            // recorder1.PushToRecord(disp,"disp_raw_256");
            // recorder1.PushToRecord(data.scale_l,"scale_left");
            // recorder1.PushToRecord(data.scale_r,"scale_right");
            // recorder1.PushToRecord(real_disp,"real_disp_px");
            // recorder1.PushToRecord(data.x,"x");
            // recorder1.PushToRecord(data.y,"y");
            // recorder1.PushToRecord(data.z,"z");
            // recorder1.PushToRecord(fps_get,"fps");
            // recorder1.PrintToFile();
        // }
    // }
    // catch(const std::exception& e)
    // {
    //     std::cerr << "[Depth] 异常: " << e.what() << std::endl;
    // }
// }