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
#include <termios.h>
#include <unistd.h>
#include <cuda_runtime_api.h>
// #include "rclcpp/rclcpp.hpp"
#include <opencv4/opencv2/opencv.hpp>

// #include "actCamera.hpp"
// #include "depth_calculating.hpp"
#include "igevpp_engine.hpp"
// #include "keyboard.hpp"
// #include "node.hpp"
// #include "yolov8.hpp"
// #include "frecord.hpp"
// #include "autoThread.hpp"

#define GET_TIME

using namespace std;

// atomic<bool> should_exit(false);
// int fps_get=0;
// std::mutex fpsmtx;

// MindVision mvcamera;
// ActL515 l515_camera;
// DepthCal depth_cal;
// YOLOv8 *yolov8_left;
// YOLOv8 *yolov8_right;
// YOLOv8 *yolov8_l515;
IGEV *igevpp;
// KeyboardHandler keyboard;
// cv::TickMeter tk;

// ThreadChannel<DataInThreads> update_preprocess;
// ThreadChannel<DataInThreads> preprocess_recognize;
// ThreadChannel<DataInThreads> recognize_depth;
// std::shared_ptr<BinocularCameraNode> node;

//信号处理函数
// void sigint_handler(int signum)
// {
//     std::cout << "Received SIGINT signal (" << signum << ")" << std::endl;
//     should_exit = true;
//
//     update_preprocess.cond.notify_all();
//     preprocess_recognize.cond.notify_all();
//     recognize_depth.cond.notify_all();
// }
//
// void get_time(DataInThreads& data)
// {
//     #ifdef GET_TIME
//         auto now = std::chrono::high_resolution_clock::now();
//         auto duration = now.time_since_epoch();
//         uint64_t time = std::chrono::duration_cast<std::chrono::microseconds>(duration).count();
//         data.timestamps.push_back(time);
//     #endif
// }
//
// void bi_update(DataInThreads& data)
// {
//     mvcamera.frame_update();
//     data.left_src = mvcamera.get_frame_l();
//     data.right_src = mvcamera.get_frame_r();
//     get_time(data);
//     if (data.left_src.empty() || data.right_src.empty()) {
//         std::cout << "[Warning] 2个摄像机未成功连接!!!" << std::endl;
//         should_exit = true;
//     }
//     if (!data.left_src.empty() && !data.right_src.empty()) {
//         keyboard.add_image(data.left_src, "left");
//         keyboard.add_image(data.right_src, "right");
//     }
// }
//
// void bi_preprocess(DataInThreads& data)
// {
//     depth_cal.stereo_correction(data.left_src,data.right_src);
//     data.left_corr = depth_cal.get_rectifyImageL();
//     data.right_corr = depth_cal.get_rectifyImageR();
//     get_time(data);
// }
//
// void bi_recognize(DataInThreads& data)
// {
//     yolov8_left->deal_stereo_roi(data, LEFT);
//     yolov8_right->deal_stereo_roi(data, RIGHT);
//     get_time(data);
//     cv::namedWindow("left_yolo", cv::WINDOW_NORMAL);
//     cv::namedWindow("right_yolo", cv::WINDOW_NORMAL);
//     cv::imshow("left_yolo", yolov8_left->res);
//     cv::imshow("right_yolo", yolov8_right->res);
//     cv::waitKey(1);
// }
//
// void bi_depth(DataInThreads& data)
// {
//     static uint64_t last_time = 0;
//     igevpp->deal_igev(data);
//     get_time(data);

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
// }

const std::string leftPicPath = "/home/pswaction/Action/CameraCode/binocular_camera/data/left_corr/2025-11-24-16-29-34-669597.png";
const std::string rightPicPath = "/home/pswaction/Action/CameraCode/binocular_camera/data/right_corr/2025-11-24-16-29-34-669597.png";
// std::string disparityMapPath = "/home/pswaction/Action/CameraCode/binocular_camera/modeTest/IGEV++/pic/disparity_map.jpg";
const std::string modelPathDepth = "/home/pswaction/Action/CameraCode/binocular_camera/modejson/rt_model_simplified_1184_1920.engine";

int main(int argc, char* argv[])
{
    // rclcpp::init(argc,argv);
    // node = std::make_shared<BinocularCameraNode>();
    // signal(SIGINT, sigint_handler);
    cudaSetDevice(0);
    // const std::string engine_file_path{"/home/pswaction/Action/CameraCode/binocular_camera/modejson/real_ball.engine"};
    // yolov8_left = new YOLOv8(engine_file_path);
    // yolov8_left->make_pipe(true);
    // yolov8_right = new YOLOv8(engine_file_path);
    // yolov8_right->make_pipe(true);
    // yolov8_l515 = new YOLOv8(engine_file_path);
    // yolov8_l515->make_pipe(true);

    cv::Mat left_image = cv::imread(leftPicPath, cv::IMREAD_COLOR);
    cv::Mat right_image = cv::imread(rightPicPath, cv::IMREAD_COLOR);

    if (left_image.empty() || right_image.empty()) {
        std::cout << "有图像为空！" << std::endl;
    }

    cv::Mat left_cropped = left_image(cv::Range(0,1184),cv::Range(0,1920));
    cv::Mat right_cropped = right_image(cv::Range(0,1184),cv::Range(0,1920));

    // cv::Mat left_image_border;
    // cv::copyMakeBorder(left_image,left_image_border ,240, 0, 0, 0, 0, (255, 255, 255));
    // cv::Mat right_image_border;
    // cv::copyMakeBorder(right_image,right_image_border ,240, 0, 0, 0, 0, (255, 255, 255));
    // cv::namedWindow("leftImage", cv::WINDOW_NORMAL);
    // cv::namedWindow("rightImage", cv::WINDOW_NORMAL);

    // cv::imshow("leftImage", left_image_border);
    // cv::imshow("rightImage", right_image_border);

    cv::imwrite("/home/pswaction/Action/CameraCode/binocular_camera/modeTest/IGEV++/pic/left_cropped1.jpg", left_cropped);
    cv::imwrite("/home/pswaction/Action/CameraCode/binocular_camera/modeTest/IGEV++/pic/right_cropped1.jpg", right_cropped);

    igevpp = new IGEV(modelPathDepth);
    igevpp->make_pipe(true);
    cv::waitKey(1);
    igevpp->get_disparity(left_cropped, right_cropped);
    // {
        // Timer timer(std::chrono::milliseconds(1000), get_fps);
        // timer.start();
        // AutoThread<DataInThreads> update_thread(nullptr, &update_preprocess, bi_update, should_exit);
        // AutoThread<DataInThreads> preprocess_thread(&update_preprocess, &preprocess_recognize, bi_preprocess, should_exit);
        // AutoThread<DataInThreads> recognize_thread(&preprocess_recognize, nullptr, bi_recognize, should_exit);


        // AutoThread<DataInThreads> update_thread(nullptr, &update_preprocess, bi_update, should_exit);
        // AutoThread<DataInThreads> preprocess_thread(&update_preprocess, &preprocess_recognize, bi_preprocess, should_exit);
        // AutoThread<DataInThreads> recognize_thread(&preprocess_recognize, &recognize_depth, bi_recognize, should_exit);
        // AutoThread<DataInThreads> depth_thread(&recognize_depth, nullptr, bi_depth, should_exit);
        // while(!should_exit.load())
        // {
            // std::this_thread::sleep_for(std::chrono::milliseconds(1));
        // }
    // }

    //释放资源
    // delete yolov8_left;
    // delete yolov8_right;
    // delete yolov8_l515;
    delete igevpp;
    cv::destroyAllWindows();

    //关闭ROS2
    // rclcpp::shutdown();
    return 0;
}