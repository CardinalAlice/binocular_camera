/*
Created by hzq on 2025.5.2.
TensorRT 10.10.0.31.
*/
#include "yolov8.hpp"
#include <cassert>
#include <iostream>
#include <cstring>
#include <cmath>

// TensorRT Plugin
#include "NvInferPlugin.h"
using namespace std;
// FILE* pipe666 = popen("../addpoint.py", "w");

YOLOv8::YOLOv8(const std::string& engine_file_path) :not_need_crop(false),count_limit(1)
//,recorder2("yolo_ball"),
{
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

YOLOv8::~YOLOv8()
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

// 根据数据类型返回size
int YOLOv8::type_to_size(nvinfer1::DataType dt) {
    switch (dt) {
    case nvinfer1::DataType::kFLOAT: return 4;
    case nvinfer1::DataType::kHALF:  return 2;
    case nvinfer1::DataType::kINT8:  return 1;
    case nvinfer1::DataType::kINT32: return 4;
    default: return 4; // 默认float
    }
}

// 根据dims计算总元素个数 = c*h*w (batch=1时)
int YOLOv8::get_size_by_dims(const nvinfer1::Dims& dims) {
    int size = 1;
    for (int i = 0; i < dims.nbDims; i++) {
        size *= dims.d[i];
    }
    return size;
}

// 分配显存及模型热身
void YOLOv8::make_pipe(bool warmup)
{
    // 1) 为输入分配显存
    for (auto& bindings : this->input_bindings) {
        void* d_ptr = nullptr;
        CHECK(cudaMalloc(&d_ptr, bindings.size * bindings.dsize));
        this->device_ptrs.push_back(d_ptr);
    }

    // 2) 为输出分配显存 & host内存
    for (auto& bindings : this->output_bindings) {
        void * d_ptr = nullptr, *h_ptr = nullptr;
        size_t size = bindings.size * bindings.dsize;
        CHECK(cudaMalloc(&d_ptr, size));
        CHECK(cudaHostAlloc(&h_ptr, size, cudaHostAllocDefault));
        this->device_ptrs.push_back(d_ptr);
        this->host_ptrs.push_back(h_ptr);
    }

    // 3) Warmup
    if (warmup) {
        for (int i = 0; i < 10; i++) {
            // 这里简单地把输入buffer清零
            for (int in_idx = 0; in_idx < this->num_inputs; in_idx++) {
                auto& in_binding = this->input_bindings[in_idx];
                size_t bytes = in_binding.size * in_binding.dsize;
                CHECK(cudaMemsetAsync(this->device_ptrs[in_idx], 0, bytes, this->stream));
            }
            // 做一次推理
            this->infer();
        }
        std::cout << "model warmup 10 times" << std::endl;
    }
}

//crop_and_roi: 以上一帧裁剪
HAJIMI YOLOv8::crop_and_roi(const cv::Mat& image, cv::Mat& out, bool is_right)
{
    if (is_right)
    {
        int rightx = std::clamp(oldrightx, size.width/2, image.cols - size.width/2);
        int righty = std::clamp(oldrighty, size.width/2, image.rows - size.height/2);
        cv::Rect roi(rightx - size.width/2, righty - size.height/2, size.width, size.height);
        image(roi).copyTo(out);
        HAJIMI hajimi;
        hajimi.dw = rightx - size.width/2;
        hajimi.dh = righty - size.height/2;
        return hajimi;
    }
    else
        {
        int leftx = std::clamp(oldleftx, size.width/2, image.cols - size.width/2);
        int lefty = std::clamp(oldlefty, size.width/2, image.rows - size.height/2);
        cv::Rect roi(leftx - size.width/2, lefty - size.height/2, size.width, size.height);
        image(roi).copyTo(out);
        HAJIMI hajimi;
        hajimi.dw = leftx - size.width/2;
        hajimi.dh = lefty - size.height/2;
        return hajimi;
    }

}

// Letterbox: 缩放 + Padding
void YOLOv8::letterbox(const cv::Mat& image, cv::Mat& out, cv::Size& size)
{
    float inp_h = (float)size.height;
    float inp_w = (float)size.width;
    float h     = (float)image.rows;
    float w     = (float)image.cols;

    float r = std::min(inp_h / h, inp_w / w);
    int   padw = (int)std::round(w * r);
    int   padh = (int)std::round(h * r);

    cv::Mat tmp;
    if (padw != (int)w || padh != (int)h) {
        cv::resize(image, tmp, cv::Size(padw, padh));
    } else {
        tmp = image.clone();
    }

    float dw = inp_w - padw;
    float dh = inp_h - padh;

    dw /= 2.0f;
    dh /= 2.0f;

    int top    = (int)std::round(dh - 0.1f);
    int bottom = (int)std::round(dh + 0.1f);
    int left   = (int)std::round(dw - 0.1f);
    int right  = (int)std::round(dw + 0.1f);

    cv::copyMakeBorder(tmp, tmp, top, bottom, left, right, cv::BORDER_CONSTANT, cv::Scalar(114,114,114));

    cv::dnn::blobFromImage(tmp, out, 1/255.f, cv::Size(), cv::Scalar(0,0,0), true, false, CV_32F);

    // 记录参数, 后处理还要用
    this->pparam.ratio  = 1.f / r;
    this->pparam.dw     = dw;
    this->pparam.dh     = dh;
    this->pparam.width  = w;
    this->pparam.height = h;
}

void YOLOv8::copy_from_Mat(const cv::Mat& image, cv::Size& size)
{
    cv::Mat nchw;
    this->letterbox(image, nchw, size);

    //获取输入绑定的名称
    const char* input_name = this->engine->getIOTensorName(0);

    //设置输入维度
    this->context->setInputShape(input_name, nvinfer1::Dims4(1, 3, size.height, size.width));

    size_t bytes = nchw.total() * nchw.elemSize();
    CHECK(cudaMemcpyAsync(
        this->device_ptrs[0],
        nchw.ptr<float>(),
        bytes,
        cudaMemcpyHostToDevice,
        this->stream
    ));
}

//推理核心
void YOLOv8::infer()
{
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
    if (!this->context->enqueueV3(this->stream)) {
        std::cerr << "Failed to enqueue inference with enqueueV3" << std::endl;
        return;
    }

    //异步拷贝输出数据到 CPU
    for (int i = 0; i < this->num_outputs; ++i) {
        size_t osize = this->output_bindings[i].size * this->output_bindings[i].dsize;
        void* dst_host = this->host_ptrs[i];
        void* src_dev  = this->device_ptrs[this->num_inputs + i];
        CHECK(cudaMemcpyAsync(dst_host, src_dev, osize, cudaMemcpyDeviceToHost, this->stream));
    }

    CHECK(cudaStreamSynchronize(this->stream));
}

// 将推理输出进行解析 + NMS (preprocess)
void YOLOv8::preprocess(std::vector<cv::Rect>& bboxes, 
                        std::vector<float>& scores, 
                        std::vector<int>& labels, 
                        std::vector<int>& indices,
                        float score_thres, 
                        float iou_thres, 
                        int topk, 
                        int num_labels)
{
    // 这里假设输出只有一个, 维度 [1, c, n] => c=nx(4+num_classes), n=? 
    // 也有的模型 c=n, n=(4+ num_classes), 就要自己调试看

    // (1) 获取输出的维度
    auto num_channels = this->output_bindings[0].dims.d[1]; 
    auto num_anchors  = this->output_bindings[0].dims.d[2];

    // (2) 取 letterbox 的参数
    float dw = this->pparam.dw;
    float dh = this->pparam.dh;
    float w  = this->pparam.width;
    float h  = this->pparam.height;
    float r  = this->pparam.ratio; // 1/r

    // (3) 将host_ptrs[0]转为 cv::Mat
    float* ptr = static_cast<float*>(this->host_ptrs[0]);
    cv::Mat output(num_channels, num_anchors, CV_32F, ptr);
    output = output.t(); // => shape [num_anchors, num_channels]

    // (4) 遍历 anchors
    for (int i = 0; i < num_anchors; i++) {
        auto row_ptr    = output.ptr<float>(i);
        float x_center  = row_ptr[0] - dw;
        float y_center  = row_ptr[1] - dh;
        float box_w     = row_ptr[2];
        float box_h     = row_ptr[3];

        // scores
        float* scores_ptr = row_ptr + 4;
        float* max_s_ptr  = std::max_element(scores_ptr, scores_ptr + num_labels);
        float score       = *max_s_ptr;
        if (score < score_thres) continue;

        int label = (int)(max_s_ptr - scores_ptr);

        // 计算映射到原图坐标
        float x0 = std::clamp((x_center - 0.5f * box_w) * r, 0.f, w);
        float y0 = std::clamp((y_center - 0.5f * box_h) * r, 0.f, h);
        float x1 = std::clamp((x_center + 0.5f * box_w) * r, 0.f, w);
        float y1 = std::clamp((y_center + 0.5f * box_h) * r, 0.f, h);

        cv::Rect bbox;
        bbox.x = (int)x0;
        bbox.y = (int)y0;
        bbox.width  = (int)(x1 - x0);
        bbox.height = (int)(y1 - y0);

        bboxes.push_back(bbox);
        labels.push_back(label);
        scores.push_back(score);
    }

    // (5) NMS
    cv::dnn::NMSBoxes(bboxes, scores, score_thres, iou_thres, indices);
}

void YOLOv8::detect_ball(const cv::Mat& image,std::vector<Object>& detected_balls)
{
   this->ball.clear();
   this->copy_from_Mat(image, this->size);
   this->infer();
   this->postprocess_ball();
   detected_balls = this->ball;
   this->draw_ball(image, this->ball);
}

void YOLOv8::postprocess_ball(float score_thres, float iou_thres, int topk, int num_labels)
{
   std::vector<cv::Rect> bboxes;
   std::vector<float> scores;
   std::vector<int> labels;
   std::vector<int> indices;
   this->preprocess(bboxes, scores, labels, indices, score_thres, iou_thres, topk, num_labels);
   int cnt = 0;
   for (auto& i : indices)
   {
        if(cnt >= topk) break;
        
        Object obj;
        obj.rect  = bboxes[i];
        obj.prob  = scores[i];
        obj.label = labels[i];
        objs.push_back(obj);
        this->ball.push_back(obj);
        cnt += 1;
   }
}

void YOLOv8::draw_ball(const cv::Mat& image, std::vector<Object>& ball)
{
   this->res = image.clone();
   if (ball.size() == 0)
   {
     return;
   }
   cv::Scalar red_color = cv::Scalar(0, 0, 255);
   for (auto i : ball)
   {
     cv::rectangle(this->res, i.rect, red_color, 2);
   }
}

void YOLOv8::dispart_calculate(DataInThreads& data, bool is_right) {

    HAJIMI manbo = {0, 0};
    cv::Mat img_CroppedL, img_CroppedR;
    if (is_right) {
        data.right_ball_objects.clear();
        data.right_obj_x = 0;
        data.right_obj_y = 0;
        if ((oldrightx==0 && oldrighty==0)|| not_need_crop)
        {
            this->detect_ball(data.right_corr, data.right_ball_objects);
        }
        else
        {
            manbo = this->crop_and_roi(data.right_corr, img_CroppedR, RIGHT);
            this->detect_ball(img_CroppedR, data.right_ball_objects);
        }
        if(!data.right_ball_objects.empty() && !data.right_ball_objects[0].rect.empty())
        {
            cv::Rect2f rrf = data.right_ball_objects[0].rect;
            data.right_obj_x = rrf.x + rrf.width / 2 + manbo.dw;
            data.right_obj_y =  rrf.y + rrf.height / 2 + manbo.dh;
            oldrightx = static_cast<int>(data.right_obj_x);
            oldrighty = static_cast<int>(data.right_obj_y);
            right_empty_count =0;
        }
        else if (right_empty_count != count_limit) {
            data.right_obj_x = oldrightx;
            data.right_obj_y = oldrighty;
            right_empty_count += 1;
        }
        else {
            oldrightx = 0;
            oldrighty = 0;
            // std::cout << "右图识别为空" << std::endl;
            // recorder2.PushToRecord(666,"右图丢失");
            // recorder2.PrintToFile();
            return;
        }
    }
    else
    {
        data.left_ball_objects.clear();
        data.left_obj_x = 0;
        data.left_obj_y = 0;
        if ((oldleftx==0 && oldlefty==0)|| not_need_crop)
        {
            this->detect_ball(data.left_corr, data.left_ball_objects);
        }
        else
        {
            manbo = this->crop_and_roi(data.left_corr, img_CroppedL, LEFT);
            this->detect_ball(img_CroppedL, data.left_ball_objects);
        }

        if(!data.left_ball_objects.empty() && !data.left_ball_objects[0].rect.empty())
        {
            cv::Rect2f rlf = data.left_ball_objects[0].rect;
            data.left_obj_x = rlf.x + rlf.width / 2 + manbo.dw;
            data.left_obj_y =  rlf.y + rlf.height / 2 + manbo.dh;
            oldleftx = static_cast<int>(data.left_obj_x);
            oldlefty = static_cast<int>(data.left_obj_y);
            left_empty_count =0;
        }
        else if (left_empty_count != count_limit) {
            data.left_obj_x = oldleftx;
            data.left_obj_y = oldlefty;
            left_empty_count += 1;
        }
        else {
            oldleftx = 0;
            oldlefty = 0;
            // std::cout << "左图识别为空" << std::endl;
            // recorder2.PushToRecord(666,"左图丢失：");
            // recorder2.PrintToFile();
            return;
        }
    }
    if (data.right_obj_x && data.left_obj_x) {

        float disp = abs (data.left_obj_x - data.right_obj_x);
        //5阶多项式拟合，补偿视差
        float disp_corr = 4.30154357e-12 * pow(disp, 5) - 9.10137786e-09 * pow(disp,4) + 6.87786261e-06 * pow(disp, 3) - 2.19596762e-03 * pow(disp, 2) + 1.32122789e+00 * pow(disp, 1) - 1.52493279e+01 * pow(disp, 0);
        float norm_T = 941.6239;
        float f_left_x = 1266.77728024814;
        float f_left_y = 1267.1275897665;
        float f_right_x = 1272.2500989371;
        float left_cx = 977.369103272954;
        float left_cy = 628.631508232399;

        float f_avg = (f_left_x + f_right_x)/2;

        // float z = f_avg * norm_T / disp;
        float z = f_avg * norm_T / disp_corr;
        float x =(data.left_obj_x - left_cx) * z / f_left_x;
        float y =(left_cy - data.left_obj_y ) * z / f_left_y;
        data.x = x;
        data.y = 0.913545 * y + 0.406737 * z;
        data.z = -0.406737 * y + 0.913545 * z;
        float DisToOrigin = std::sqrt(x * x + y * y + z * z);

        //实时图像显示
        // fprintf(pipe666, "%.3f %.3f %.3f\n", x, y, z);
        // fflush(pipe666);  // 立即发送

        std::cout << "坐标(x，y，z)为：（" << data.x << "，" << data.y << "，" << data.z <<"）。离相机左镜头距离为："<< DisToOrigin << std::endl;
        // std::cout << "原始(x)为：" << x << "原始(y)为：" << y << "原始(z)为：" << z << std::endl;
        // recorder2.PushToRecord(data.left_timestamp,"timestamp");
        // // recorder2.PushToRecord(data.left_obj_x,"left_obj_x");
        // // recorder2.PushToRecord(data.right_obj_x,"right_obj_x");
        // // recorder2.PushToRecord(disp,"原始disp");
        // // recorder2.PushToRecord(disp_corr,"补偿disp_corr");
        // recorder2.PushToRecord(data.x,"x");
        // recorder2.PushToRecord(data.y,"y");
        // recorder2.PushToRecord(data.z,"z");
        // // recorder2.PushToRecord(DisToOrigin,"离相机左镜头距离");
        // recorder2.PrintToFile();

    }
}

cv::Mat YOLOv8::crop_and_resize_roi(const cv::Mat& image,
                            const cv::Rect& target_box,
                            cv::Point& top_left,
                            int target_size,
                            int& crop_size_out,
                            float& scale_out)
{
    // 线程内成对状态：上一对使用的统一 ROI + 本对的待合并框
    struct PairState {
        bool have_last = false;             // 是否已有上一对 ROI
        cv::Point last_top_left{0, 0};      // 上一对 ROI 左上角
        int last_crop = 256;                // 上一对 ROI 边长
        cv::Size last_img_size{0, 0};       // 上一对图像尺寸

        bool pending = false;               // 是否已缓存本对的第一侧框
        cv::Rect first_box;                 // 第一侧的目标框
        cv::Size first_img_size{0, 0};      // 第一侧图像尺寸
        int first_target_size = 512;        // 第一侧传入的 target_size
    };
    static thread_local PairState state;

    const int img_w = image.cols;
    const int img_h = image.rows;

    // 如果外部强制指定 ROI，则直接使用并更新 last ROI，保证后续两侧一致
    const bool use_forced_roi = (top_left.x >= 0 && top_left.y >= 0 && crop_size_out > 0);
    if (use_forced_roi) {
        int left = top_left.x;
        int top = top_left.y;
        int crop = crop_size_out;
        // 越界保护
        if (left < 0) left = 0;
        if (top < 0) top = 0;
        if (left + crop > img_w) crop = img_w - left;
        if (top + crop > img_h) crop = img_h - top;
        crop = std::max(1, crop);

        // 更新上一对 ROI（两侧将共享）
        state.have_last = true;
        state.last_top_left = {left, top};
        state.last_crop = crop;
        state.last_img_size = {img_w, img_h};
        state.pending = false; // 清掉本对待合并状态

        // 返回裁剪
        cv::Rect roi(left, top, crop, crop);
        cv::Mat roi_img = image(roi).clone();
        cv::Mat resized;
        cv::resize(roi_img, resized, cv::Size(256, 256));
        scale_out = static_cast<float>(crop) / 256.0f;
        return resized;
    }

    // 首次或分辨率变化：用图像中心初始化上一对 ROI，避免“从左中心向外扩”
    if (!state.have_last || state.last_img_size.width != img_w || state.last_img_size.height != img_h) {
        const int max_side = std::min({target_size, img_w, img_h});
        const int half = max_side / 2;
        const int cx = img_w / 2;
        const int cy = img_h / 2;
        int left = std::clamp(cx - half, 0, std::max(0, img_w - max_side));
        int top  = std::clamp(cy - half, 0, std::max(0, img_h - max_side));
        state.have_last = true;
        state.last_top_left = {left, top};
        state.last_crop = max_side;
        state.last_img_size = {img_w, img_h};
        state.pending = false; // 新尺寸下重新开始配对
    }

    // 返回上一对统一 ROI，确保本对两侧使用相同坐标裁剪（不以左中心扩张）
    {
        top_left = state.last_top_left;
        crop_size_out = state.last_crop;
        const cv::Rect roi(top_left.x, top_left.y, crop_size_out, crop_size_out);
        cv::Mat roi_img = image(roi).clone();
        cv::Mat resized;
        cv::resize(roi_img, resized, cv::Size(256, 256));
        scale_out = static_cast<float>(crop_size_out) / 256.0f;

        // 并行准备：收集本对的两侧框，计算“共同区域”（下一对使用）
        if (!state.pending) {
            state.pending = true;
            state.first_box = target_box;
            state.first_img_size = {img_w, img_h};
            state.first_target_size = target_size;
        } else if (state.first_img_size.width == img_w && state.first_img_size.height == img_h) {
            // 已拿到两侧目标框，基于两中心的中点生成新 ROI
            auto center_of = [](const cv::Rect& r) -> cv::Point2f {
                return {r.x + r.width * 0.5f, r.y + r.height * 0.5f};
            };
            const cv::Point2f c1 = center_of(state.first_box);
            const cv::Point2f c2 = center_of(target_box);
            const cv::Point2f c  = (c1 + c2) * 0.5f; // 共同区域的中心（两侧中心的中点）

            const int max_side = std::min({state.first_target_size, img_w, img_h});
            const int half = max_side / 2;
            int left = static_cast<int>(std::round(c.x)) - half;
            int top  = static_cast<int>(std::round(c.y)) - half;
            // 边界约束，保证两侧都可用
            left = std::clamp(left, 0, std::max(0, img_w - max_side));
            top  = std::clamp(top,  0, std::max(0, img_h - max_side));

            state.last_top_left = {left, top};
            state.last_crop = max_side;
            state.last_img_size = {img_w, img_h};
            state.pending = false; // 完成本对的共同区域计算
        } else {
            // 尺寸不匹配，丢弃本对缓存
            state.pending = false;
        }

        return resized;
    }
}

void YOLOv8::deal_stereo_roi(DataInThreads& data, bool is_right)
{
    if(is_right)
    {
        data.right_ball_objects.clear();
        data.right_cropped_frame = cv::Mat();
        data.right_obj_x = 0;
        data.right_obj_y = 0;
        data.crop_r = 0;
        data.scale_r = 1.0f;
        
        this->detect_ball(data.right_corr, data.right_ball_objects);
        
        if(!data.right_ball_objects.empty() && !data.right_ball_objects[0].rect.empty())
        {
            cv::Rect2f rrf = data.right_ball_objects[0].rect;
            cv::Rect2f imgR(0.f, 0.f, (float)data.right_corr.cols, (float)data.right_corr.rows);
            rrf = rrf & imgR;
            
            if (rrf.width > 1.f && rrf.height > 1.f)
            {
                cv::Rect right_rect(cvRound(rrf.x), cvRound(rrf.y), cvRound(rrf.width), cvRound(rrf.height));
                right_rect &= cv::Rect(0, 0, data.right_corr.cols, data.right_corr.rows);
                
                data.right_resized = crop_and_resize_roi(data.right_corr, right_rect, data.top_right, 512, data.crop_r, data.scale_r);
                data.right_cropped_frame = data.right_corr(right_rect);
                
                data.right_obj_x = right_rect.x + right_rect.width / 2;
                data.right_obj_y = right_rect.y + right_rect.height / 2;
            }
        }
    }
    else
    {
        data.left_ball_objects.clear();
        data.left_cropped_frame = cv::Mat();
        data.left_obj_x = 0;
        data.left_obj_y = 0;
        data.crop_l = 0;
        data.scale_l = 1.0f;
        
        this->detect_ball(data.left_corr, data.left_ball_objects);
        
        if(!data.left_ball_objects.empty() && !data.left_ball_objects[0].rect.empty())
        {
            cv::Rect2f rlf = data.left_ball_objects[0].rect;
            cv::Rect2f imgL(0.f, 0.f, (float)data.left_corr.cols, (float)data.left_corr.rows);
            rlf = rlf & imgL;
            
            if(rlf.width > 1.f && rlf.height > 1.f)
            {
                cv::Rect left_rect(cvRound(rlf.x), cvRound(rlf.y), cvRound(rlf.width), cvRound(rlf.height));
                left_rect &= cv::Rect(0, 0, data.left_corr.cols, data.left_corr.rows);
                
                data.left_resized = crop_and_resize_roi(data.left_corr, left_rect, data.top_left, 512, data.crop_l, data.scale_l);
                data.left_cropped_frame = data.left_corr(left_rect);
                
                data.left_obj_x = left_rect.x + left_rect.width / 2;
                data.left_obj_y = left_rect.y + left_rect.height / 2;
            }
        }
    }
}