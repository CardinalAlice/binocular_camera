#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <deque>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <thread>
#include <string>
#include <cstdio>
#include <cstdlib>
#include <termios.h>
#include <unistd.h>
#include <cuda_runtime_api.h>
// #include "rclcpp/rclcpp.hpp"
#include <opencv4/opencv2/opencv.hpp>
#include "yolov8.hpp"
#include "actCamera.hpp"
#include "depth_calculating.hpp"
#include "igevpp_engine.hpp"
#include "keyboard.hpp"
// #include "node.hpp"
#include "frecord.hpp"
#include "autoThread.hpp"
#include "speed_calculating.hpp"
#include "coordinate_transformation.hpp"
#include "serial.hpp"
#include "yolo.hpp"
#include "gpuBuffer.hpp"

#define GET_TIME

using namespace std;
        
atomic<bool> should_exit(false);

MindVision mvcamera;
DepthCal depth_cal;
YOLO *gpu_left;
YOLO *gpu_right;
YOLOv8 *yolo_left;
YOLOv8 *yolo_right;
gpuBuffer gpu_buffer;
KeyboardHandler keyboard;
RateCalculator calculator;
// std::string device = "/dev/ttyUSB0";
// SerialPort serial(device, B115200);

ThreadChannel<DataInThreads> update_preprocess;
ThreadChannel<DataInThreads> preprocess_recognize;
ThreadChannel<DataInThreads> recognize_depth;
ThreadChannel<DataInThreads> publishwithROS;
// std::shared_ptr<BinocularCameraNode> node;

void sigint_handler(int signum)
{
    std::cout << "Received SIGINT signal (" << signum << ")" << std::endl;
    should_exit = true;

    update_preprocess.cond.notify_all();
    preprocess_recognize.cond.notify_all();
    recognize_depth.cond.notify_all();
    publishwithROS.cond.notify_all();
    mvcamera.disableCapture();
    // serial.stopSerial();
}

void showYOLORect(cv::cuda::GpuMat leftImg_d, cv::cuda::GpuMat rightImg_d, cv::Rect2f leftRect, cv::Rect2f rightRect, cv::Rect2f leftCropRect, cv::Rect2f rightCropRect, string name) {
    cv::Mat leftImg_h, rightImg_h;
    leftImg_d.download(leftImg_h);
    rightImg_d.download(rightImg_h);
    if (!leftImg_h.empty())
    {
        cv::rectangle(leftImg_h, leftRect, cv::Scalar(0, 0, 255), 2);
        cv::rectangle(leftImg_h, leftCropRect, cv::Scalar(0, 255, 255), 2);
    }
    if (!rightImg_h.empty())
    {
        cv::rectangle(rightImg_h, rightRect, cv::Scalar(0, 0, 255), 2);
        cv::rectangle(rightImg_h, rightCropRect, cv::Scalar(0, 255, 255), 2);
    }
    cv::namedWindow("left_" + name, cv::WINDOW_NORMAL);
    cv::namedWindow("right_" + name, cv::WINDOW_NORMAL);
    cv::imshow("left_" + name, leftImg_h);
    cv::imshow("right_" + name, rightImg_h);
    cv::waitKey(1);
}

void bi_update(DataInThreads& data) {
    std::call_once(MindVision::captureStartFlag, [](){ mvcamera.startSoftTrigger(); });
    {
        std::unique_lock<std::mutex> lock(mvcamera.triggerDoneMtx);
        mvcamera.triggerDoneCv.wait(lock, []{
            return mvcamera.triggerSignal || should_exit.load();
        });
        mvcamera.triggerSignal = false;
        mvcamera.triggerDoneCv.notify_all();
    }
//     std::call_once(SerialPort::captureStartFlag_, []{serial.startTriggerThread(); });
//     {
//         std::unique_lock<std::mutex> lock(serial.mtx_);
//         serial.cv_.wait(lock,[]{return serial.triggerSignal_ || should_exit.load();});
//         data.triggerTimestamp = serial.triggerTimestamps_;
//         serial.triggerSignal_ = false;
//         // std::cout << data.triggerTimestamp << std::endl;
//     }
    mvcamera.frame_update();
    data.gpu_slot = gpu_buffer.acquireSlot();
    if (data.gpu_slot < 0) {
        std::cout << "[Warning] GPU image buffer pool exhausted." << std::endl;
        should_exit = true;
        return;
    }
    auto& group = gpu_buffer.getGroup(data.gpu_slot);
    data.gpu_buffer_owner = &gpu_buffer;
    mvcamera.frameGpu_L.copyTo(group.left_src);
    mvcamera.frameGpu_R.copyTo(group.right_src);
    data.left_src_gpu = &group.left_src;
    data.right_src_gpu = &group.right_src;
    data.left_corr_gpu = &group.left_corr;
    data.right_corr_gpu = &group.right_corr;

    data.left_timestamp = mvcamera.frameTimestamps[0] + mvcamera.timestampTrans[0] - 40;
    data.right_timestamp = mvcamera.frameTimestamps[1] + mvcamera.timestampTrans[1] - 40;
    if (data.left_src_gpu == nullptr || data.right_src_gpu == nullptr ||
        data.left_src_gpu->empty() || data.right_src_gpu->empty()) {
        std::cout << "[Warning] 2个摄像机未成功连接!!!" << std::endl;
        data.releaseGpuSlot();
        should_exit = true;
    }

    // if (!data.left_src.empty() && !data.right_src.empty()) {
    //     keyboard.add_image(data.left_src, "left");
    //     keyboard.add_image(data.right_src, "right");
    // }
}

void bi_preprocess(DataInThreads& data)
{
    if (data.left_src_gpu == nullptr || data.right_src_gpu == nullptr ||
        data.left_corr_gpu == nullptr || data.right_corr_gpu == nullptr) {
        std::cout << "[Warning] GPU image pointers are not initialized in preprocess." << std::endl;
        gpu_buffer.releaseSlot(data.gpu_slot);
        data.releaseGpuSlot();
        return;
    }
    depth_cal.stereo_correction(
        *data.left_src_gpu,
        *data.right_src_gpu,
        *data.left_corr_gpu,
        *data.right_corr_gpu);
    // std::cout << "Preprocess:" << "(" << data.left_timestamp << "," << data.right_timestamp << ")" << std::endl;
    // if (!data.left_corr.empty() && !data.right_corr.empty()) {
    //     cv::namedWindow("left_corr", cv::WINDOW_NORMAL);
    //     cv::namedWindow("right_corr", cv::WINDOW_NORMAL);
    //     cv::imshow("left_corr", data.left_corr);
    //     cv::imshow("right_corr", data.right_corr);
    //     cv::waitKey(1);
    // }
    // if (!data.left_corr.empty() && !data.right_corr.empty()) {
    //     keyboard.add_image(data.left_corr, "left_corr");
    //     keyboard.add_image(data.right_corr, "right_corr");
    // }
}

void bi_recognize(DataInThreads& data)
{
    cv::Rect left_rect, right_rect, left_crop_rect, right_crop_rect;
    if (data.left_corr_gpu == nullptr || data.right_corr_gpu == nullptr) {
        std::cout << "[Warning] Rectified GPU image pointers are not initialized." << std::endl;
        should_exit = true;
        return;
    }
    
    data.left_corr_gpu->download(data.left_corr);
    data.right_corr_gpu->download(data.right_corr);
    yolo_left->dispart_calculate(data, LEFT);
    yolo_right->dispart_calculate(data, RIGHT);
    
    cv::namedWindow("left_yolo", cv::WINDOW_NORMAL);
    cv::namedWindow("right_yolo", cv::WINDOW_NORMAL);
    cv::imshow("left_yolo", yolo_left->res);
    cv::imshow("right_yolo", yolo_right->res);
    cv::waitKey(1);

    gpu_left->test(*data.left_corr_gpu, left_rect);
    gpu_right->test(*data.right_corr_gpu, right_rect);
    left_crop_rect = gpu_left->getCropRect();
    right_crop_rect = gpu_right->getCropRect();

    // cv::Mat left, right;
    // gpu_left->downloadLetteredMat(left);
    // gpu_right->downloadLetteredMat(right);
    // cv::namedWindow("left_corr", cv::WINDOW_NORMAL);
    // cv::namedWindow("right_corr", cv::WINDOW_NORMAL);
    // cv::imshow("left_corr", left);
    // cv::imshow("right_corr", right);
    // cv::waitKey(1);

    // showYOLORect(*data.left_corr_gpu, *data.right_corr_gpu, left_rect, right_rect, left_crop_rect, right_crop_rect, "Yolo");

    depth_cal.dispart_calculate(data, left_rect, right_rect);

    std::cout << "(" << data.x << "," << data.y << "," << data.z << ")" << std::endl;

    // if (!left_rect.empty() || !right_rect.empty()) {
    //     std::cout << "left_rect=(" << left_rect.x << "," << left_rect.y << ","
    //               << left_rect.width << "," << left_rect.height << ") "
    //               << "right_rect=(" << right_rect.x << "," << right_rect.y << ","
    //               << right_rect.width << "," << right_rect.height << ")" << std::endl;
    // }

    data.releaseGpuSlot();
}

void bi_publish(DataInThreads& data) {
    float v_x, v_y, v_z;
    int fake_fps;
    calculator.calculateLatestFPS(fake_fps, data.left_timestamp);
    calculator.calculateLatestRate(v_x, v_y, v_z, data.x, data.y, data.z, data.left_timestamp);
    if (data.z > 0) {
        calculator.empty_count = 0;
        calculator.addData(data.x, data.y, data.z, data.left_timestamp);
        calculator.printRecorder(data.left_timestamp, data.x, data.y, data.z, v_x, v_y, v_z, fake_fps);
        // std::cout << "Publish_XYZ:" << "(" << data.x << "," << data.y << "," << data.z << ")" << std::endl;
        // std::cout << "Publish_VxVyVz:" << "(" << v_x << "," << v_y << "," << v_z << ")" << std::endl;
        if (300<data.y&&data.y<1500)
            calculator.Compensation_flag = true;
        else
            calculator.Compensation_flag = false;
    }
    else if (calculator.Compensation_flag && calculator.empty_count < calculator.empty_limit) {
        calculator.calculateEmptydata(data.x, data.y, data.z, data.left_timestamp, v_x, v_y, v_z);
        fake_fps = -1;
        calculator.addData(data.x, data.y, data.z, data.left_timestamp);
        calculator.printRecorder(data.left_timestamp, data.x, data.y, data.z, v_x, v_y, v_z, fake_fps);
    }
    // else {
        // fake_fps = 0;
        // calculator.printRecorder(data.left_timestamp, data.x, data.y, data.z, -1, -1, -1, fake_fps);
    // }

    // node->publish_ball_info((data.left_timestamp + data.right_timestamp) / 2, data.x, data.y, data.z, v_x, v_y, v_z);
}

int main(int argc, char* argv[])
{
    // rclcpp::init(argc,argv);
    // node = std::make_shared<BinocularCameraNode>();
    signal(SIGINT, sigint_handler);
    cudaSetDevice(0);

    const std::string engine_file_path{"/home/pswaction/Action/CameraCode/binocular_camera/modejson/v11s_2617_fp16.engine"};

    gpu_left = new YOLO(engine_file_path);
    gpu_right = new YOLO(engine_file_path);
    yolo_left = new YOLOv8(engine_file_path);
    yolo_left->make_pipe(true);
    yolo_right = new YOLOv8(engine_file_path);
    yolo_right->make_pipe(true);

    {
        AutoThread<DataInThreads> update_thread(nullptr, &update_preprocess, bi_update, should_exit);
        AutoThread<DataInThreads> preprocess_thread(&update_preprocess, &preprocess_recognize, bi_preprocess, should_exit);
        AutoThread<DataInThreads> recognize_thread(&preprocess_recognize, nullptr, bi_recognize, should_exit);
        // AutoThread<DataInThreads> publish_thread(&publishwithROS, nullptr, bi_publish, should_exit);

        while(!should_exit.load())
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    //释放资源
    delete gpu_left;
    delete gpu_right;
    delete yolo_left;
    delete yolo_right;
    // delete calculator;
    // delete yolov8_l515;
    // delete igevpp;
    cv::destroyAllWindows();
    // 发送退出命令
    // fprintf(pipe666, "STOP\n");
    // fflush(pipe666);
    // 关闭管道
    // pclose(pipe666);

    //关闭ROS2
    // rclcpp::shutdown();
    return 0;
}
