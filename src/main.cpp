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

#define GET_TIME

using namespace std;
        
atomic<bool> should_exit(false);
int fps_get=0;
std::mutex fpsmtx;

MindVision mvcamera;
// ActL515 l515_camera;
DepthCal depth_cal;
YOLOv8 *yolov8_left;
YOLOv8 *yolov8_right;
// YOLOv8 *yolov8_l515;
IGEV *igevpp;
KeyboardHandler keyboard;
cv::TickMeter tk;

ThreadChannel<DataInThreads> update_preprocess;
ThreadChannel<DataInThreads> preprocess_recognize;
ThreadChannel<DataInThreads> recognize_depth;
// std::shared_ptr<BinocularCameraNode> node;

void sigint_handler(int signum)
{
    std::cout << "Received SIGINT signal (" << signum << ")" << std::endl;
    should_exit = true;
    
    update_preprocess.cond.notify_all();
    preprocess_recognize.cond.notify_all();
    recognize_depth.cond.notify_all();
}

void get_time(DataInThreads& data)
{
    #ifdef GET_TIME
        auto now = std::chrono::high_resolution_clock::now();
        auto duration = now.time_since_epoch();
        uint64_t time = std::chrono::duration_cast<std::chrono::microseconds>(duration).count();
        data.timestamps.push_back(time);
    #endif
}

void bi_update(DataInThreads& data)
{
    mvcamera.frame_update();
    data.left_src = mvcamera.get_frame_l();
    data.right_src = mvcamera.get_frame_r();
    get_time(data);
    if (data.left_src.empty() || data.right_src.empty()) {
        std::cout << "[Warning] 2个摄像机未成功连接!!!" << std::endl;
        should_exit = true;
    }
    // if (!data.left_src.empty() && !data.right_src.empty()) {
    //     keyboard.add_image(data.left_src, "left");
    //     keyboard.add_image(data.right_src, "right");
    // }
}

void bi_preprocess(DataInThreads& data)
{
    depth_cal.stereo_correction(data.left_src,data.right_src);
    data.left_corr = depth_cal.get_rectifyImageL();
    data.right_corr = depth_cal.get_rectifyImageR();
    // if (!data.left_corr.empty() && !data.right_corr.empty()) {
    //     cv::namedWindow("left_corr", cv::WINDOW_NORMAL);
    //     cv::namedWindow("right_corr", cv::WINDOW_NORMAL);
    //     cv::imshow("left_corr", data.left_corr);
    //     cv::imshow("right_corr", data.right_corr);
    // }
    // if (!data.left_corr.empty() && !data.right_corr.empty()) {
    //     keyboard.add_image(data.left_corr, "left_corr");
    //     keyboard.add_image(data.right_corr, "right_corr");
    // }
    get_time(data);
}

void bi_recognize(DataInThreads& data)
{
    yolov8_left->dispart_calculate(data, LEFT);
    yolov8_right->dispart_calculate(data, RIGHT);
    // yolov8_left->deal_stereo_roi(data, LEFT);
    // yolov8_right->deal_stereo_roi(data, RIGHT);
    get_time(data);
    //  cv::namedWindow("left_yolo", cv::WINDOW_NORMAL);
    //  cv::namedWindow("right_yolo", cv::WINDOW_NORMAL);
    //  cv::imshow("left_yolo", yolov8_left->res);
    //  cv::imshow("right_yolo", yolov8_right->res);
    // cv::waitKey(1);
}

void bi_depth(DataInThreads& data)
{
    static uint64_t last_time = 0;
    igevpp->deal_igev(data);
    // get_time(data);

    // if(node && data.z > 100)
    // {
    //     uint64_t current_time = data.timestamps.back();
    //     if(last_time > 0)
    //     {
    //         double time_diff = (current_time - last_time) / 1e3;
    //         double one_deal_time = (data.timestamps.back() - data.timestamps.front()) / 1e3;
    //         // cout << "time_diff: " << time_diff << endl;
    //         // cout << "单帧处理时间： " << one_deal_time << endl;
    //     }
    //     last_time = current_time;
    //     node->publish_ball_info(data.x, data.y, data.z);
    // }
}

int main(int argc, char* argv[])
{
    // rclcpp::init(argc,argv);
    // node = std::make_shared<BinocularCameraNode>();
    signal(SIGINT, sigint_handler);
    cudaSetDevice(0);

    const std::string modelPathDepth = "/home/pswaction/Action/CameraCode/binocular_camera/modejson/rt_model_simplified.engine";
    const std::string engine_file_path{"/home/pswaction/Action/CameraCode/binocular_camera/modejson/real_ball.engine"};
    // igevpp = new IGEV(modelPathDepth);
    // igevpp->make_pipe(true);
    yolov8_left = new YOLOv8(engine_file_path);
    yolov8_left->make_pipe(true);
    yolov8_right = new YOLOv8(engine_file_path);
    yolov8_right->make_pipe(true);
    // yolov8_l515 = new YOLOv8(engine_file_path);
    // yolov8_l515->make_pipe(true);

    if (!pipe666) {
        std::cerr << "Failed to open pipe to Python script" << std::endl;
    }
    {
        // Timer timer(std::chrono::milliseconds(1000), get_fps);
        // timer.start();
        AutoThread<DataInThreads> update_thread(nullptr, &update_preprocess, bi_update, should_exit);
        AutoThread<DataInThreads> preprocess_thread(&update_preprocess, &preprocess_recognize, bi_preprocess, should_exit);
        AutoThread<DataInThreads> recognize_thread(&preprocess_recognize, nullptr, bi_recognize, should_exit);


        // AutoThread<DataInThreads> update_thread(nullptr, &update_preprocess, bi_update, should_exit);
        // AutoThread<DataInThreads> preprocess_thread(&update_preprocess, &preprocess_recognize, bi_preprocess, should_exit);
        // AutoThread<DataInThreads> recognize_thread(&preprocess_recognize, &recognize_depth, bi_recognize, should_exit);
        // AutoThread<DataInThreads> depth_thread(&recognize_depth, nullptr, bi_depth, should_exit);
        while(!should_exit.load())
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    //释放资源
    delete yolov8_left;
    delete yolov8_right;
    // delete yolov8_l515;
    // delete igevpp;
    cv::destroyAllWindows();
    // 发送退出命令
    fprintf(pipe666, "STOP\n");
    fflush(pipe666);
    // 关闭管道
    pclose(pipe666);

    //关闭ROS2
    // rclcpp::shutdown();
    return 0;
}
