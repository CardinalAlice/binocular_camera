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
#include <memory>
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
#include "ffs_engine.hpp"
#include "keyboardGpu.hpp"
// #include "node.hpp"
#include "frecord.hpp"
#include "autoThread.hpp"
#include "speed_calculating.hpp"
#include "coordinate_transformation.hpp"
// #include "serial.hpp"
#include "yolo.hpp"
#include "gpuBuffer.hpp"

#define GET_TIME

using namespace std;
        
atomic<bool> should_exit(false);

MindVision mvcamera;
DepthCal depth_cal;
YOLO *gpu_left;
YOLO *gpu_right;
gpuBuffer gpu_buffer;
FFSStereo *ffs_stereo = nullptr;
std::unique_ptr<KeyboardGpu> keyboard_gpu;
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

void bi_update(DataInThreads& data) {
    // {
    //     static auto last_time = std::chrono::steady_clock::now();
    //     static int frame_count = 0;
    //     frame_count++;
    //     const auto now = std::chrono::steady_clock::now();
    //     const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_time).count();
    //     if (elapsed >= 1000) {
    //         std::cout << "[FPS] bi_update: " << frame_count << " fps" << std::endl;
    //         last_time = now;
    //         frame_count = 0;
    //     }
    // }
    std::call_once(MindVision::captureStartFlag, [](){ mvcamera.startSoftTrigger(); });
    {
        std::unique_lock<std::mutex> lock(mvcamera.triggerDoneMtx);
        mvcamera.triggerDoneCv.wait(lock, []{
            return mvcamera.triggerSignal || should_exit.load();
        });
        mvcamera.triggerSignal = false;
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

    if (keyboard_gpu) {
        keyboard_gpu->submitSrc(*data.left_src_gpu, *data.right_src_gpu);
    }

    // if (!data.left_src.empty() && !data.right_src.empty()) {
    //     keyboard.add_image(data.left_src, "left");
    //     keyboard.add_image(data.right_src, "right");
    // }
}

void bi_preprocess(DataInThreads& data)
{
    // {
    //     static auto last_time = std::chrono::steady_clock::now();
    //     static int frame_count = 0;
    //     frame_count++;
    //     const auto now = std::chrono::steady_clock::now();
    //     const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_time).count();
    //     if (elapsed >= 1000) {
    //         std::cout << "[FPS] bi_preprocess: " << frame_count << " fps" << std::endl;
    //         last_time = now;
    //         frame_count = 0;
    //     }
    // }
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

    if (keyboard_gpu) {
        keyboard_gpu->submitCorr(*data.left_corr_gpu, *data.right_corr_gpu);
    }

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
    static double ffs_ms_total = 0.0;
    static size_t ffs_calls = 0;
    static size_t ffs_fallbacks = 0;
    {
        static auto last_time = std::chrono::steady_clock::now();
        static int frame_count = 0;
        frame_count++;
        const auto now = std::chrono::steady_clock::now();
        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_time).count();
        if (elapsed >= 1000) {
            std::cout << "[FPS] bi_recognize: " << frame_count << " fps";
            if (ffs_calls > 0) {
                std::cout << " | FFS: " << (ffs_ms_total / ffs_calls)
                          << " ms/帧, 回退率 "
                          << (100.0 * static_cast<double>(ffs_fallbacks) /
                              static_cast<double>(ffs_calls)) << "%";
            }
            std::cout << std::endl;
            last_time = now;
            frame_count = 0;
            ffs_ms_total = 0.0;
            ffs_calls = 0;
            ffs_fallbacks = 0;
        }
    }
    cv::Rect left_rect, right_rect, left_crop_rect, right_crop_rect;
    if (data.left_corr_gpu == nullptr || data.right_corr_gpu == nullptr) {
        std::cout << "[Warning] Rectified GPU image pointers are not initialized." << std::endl;
        should_exit = true;
        return;
    }

    gpu_left->test(*data.left_corr_gpu, left_rect);
    gpu_right->test(*data.right_corr_gpu, right_rect);
    left_crop_rect = gpu_left->getCropRect();
    right_crop_rect = gpu_right->getCropRect();

    if (keyboard_gpu) {
        keyboard_gpu->submitYolo(
            *data.left_corr_gpu,
            *data.right_corr_gpu,
            left_rect,
            right_rect,
            left_crop_rect,
            right_crop_rect);
    }

    if (ffs_stereo != nullptr && !left_rect.empty() && !right_rect.empty()) {
        const auto ffs_t0 = std::chrono::steady_clock::now();
        float ffs_disp = 0.0f;
        data.ffs_valid = ffs_stereo->computeDisparityAtBall(
            *data.left_corr_gpu, *data.right_corr_gpu, left_rect, right_rect, ffs_disp);
        data.ffs_disparity = ffs_disp;
        const auto ffs_t1 = std::chrono::steady_clock::now();
        ffs_ms_total += std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                             ffs_t1 - ffs_t0).count();
        ++ffs_calls;
        if (!data.ffs_valid) {
            ++ffs_fallbacks;
        }
    }

    depth_cal.dispart_calculate(data, left_rect, right_rect);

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
    const std::string ffs_engine_path{
        "/media/pswaction/Action/CameraCode/binocular_camera/modejson/"
        "ffs_416_d320_i1_raw_rgb_fp16.engine"};
    ffs_stereo = new FFSStereo(ffs_engine_path);
    ffs_stereo->warmup(10);

    const std::string engine_file_path{"/home/pswaction/Action/CameraCode/binocular_camera/modejson/v11s_2617_fp16.engine"};

    gpu_left = new YOLO(engine_file_path);
    gpu_right = new YOLO(engine_file_path);
    const std::filesystem::path repo_root =
        std::filesystem::path(engine_file_path).parent_path().parent_path();
    keyboard_gpu = std::make_unique<KeyboardGpu>(
        false,
        true,
        false,
        repo_root / "data_gpu");

    {
        AutoThread<DataInThreads> update_thread(nullptr, &update_preprocess, bi_update, should_exit);
        AutoThread<DataInThreads> preprocess_thread(&update_preprocess, &preprocess_recognize, bi_preprocess, should_exit);
        AutoThread<DataInThreads> recognize_thread(&preprocess_recognize, nullptr, bi_recognize, should_exit);
        // AutoThread<DataInThreads> publish_thread(&publishwithROS, nullptr, bi_publish, should_exit);

        while(!should_exit.load())
        {
            if (keyboard_gpu) {
                keyboard_gpu->pollUi();
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    //释放资源
    keyboard_gpu.reset();
    delete gpu_left;
    delete gpu_right;
    delete ffs_stereo;
    // delete calculator;
    // delete yolov8_l515;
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
