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

#include "actCamera.hpp"
#include "depth_calculating.hpp"
#include "igevpp_engine.hpp"
#include "keyboard.hpp"
// #include "node.hpp"
#include "yolov8.hpp"
#include "frecord.hpp"
#include "autoThread.hpp"

#define GET_TIME

using namespace std;
        
atomic<bool> should_exit(false);
int fps_get=0;
std::mutex fpsmtx;

MindVision mvcamera;
ActL515 l515_camera;
DepthCal depth_cal;
YOLOv8 *yolov8_left;
YOLOv8 *yolov8_right;
// YOLOv8 *yolov8_l515;
IGEV *igevpp;
std::unique_ptr<KeyboardHandler> keyboard = std::make_unique<KeyboardHandler>();
cv::TickMeter tk;

ThreadChannel<DataInThreads> update_preprocess;
ThreadChannel<DataInThreads> preprocess_recognize;
ThreadChannel<DataInThreads> recognize_depth;
// std::shared_ptr<BinocularCameraNode> node;

//信号处理函数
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
    data.left_timestamp = mvcamera.timestamps[0];
    data.right_timestamp = mvcamera.timestamps[1];
    if (data.left_src.empty() || data.right_src.empty()) {
        std::cout << "[Warning] 2个摄像机未成功连接!!!" << std::endl;
        should_exit = true;
    }
    if (!data.left_src.empty() && !data.right_src.empty()) {
        keyboard->monitor_img(data.left_src, data.left_timestamp, "left");
        keyboard->monitor_img(data.right_src, data.right_timestamp, "right");
    }
}

void bi_preprocess(DataInThreads& data)
{
    depth_cal.stereo_correction(data.left_src,data.right_src);
    data.left_corr = depth_cal.get_rectifyImageL();
    data.right_corr = depth_cal.get_rectifyImageR();
    get_time(data);
}

void bi_recognize(DataInThreads& data)
{
    yolov8_left->deal_stereo_roi(data, LEFT);
    yolov8_right->deal_stereo_roi(data, RIGHT);
    get_time(data);
}

void bi_depth(DataInThreads& data)
{
    static uint64_t last_time = 0;
    igevpp->deal_igev(data);
    get_time(data);

    // if(node && data.z > 100)
    // {
    //     uint64_t current_time = data.timestamps.back();
    //     if(last_time > 0)
    //     {
    //         double time_diff = (current_time - last_time) / 1e6;
    //         cout << "time_diff: " << time_diff << endl;
    //     }
    //     last_time = current_time;
    //     node->publish_ball_info(data.x, data.y, data.z);
    // }
}

// // TODO：深度判断是否可以击球，这里先不做修改
// void l515ThreadFunc(std::shared_ptr<BinocularCameraNode> node)
// {
//     std::cout << "L515 相机线程启动" << std::endl;
//     int ball_index = 0;
//     while (!should_exit) {
//         try {
//             l515_camera.Update();  // 获取图像帧（彩色 + 深度）
//             cv::Mat srcimage = l515_camera.GetSrcImage();
//             cv::Mat depth = l515_camera.GetDepthImage();

//             std::vector<Object> ball_objects;
//             yolov8_l515->detect_left_ball(srcimage, ball_objects);

//             bool should_set_flag = false;

//             if (!ball_objects.empty()) {
//                 Object obj = ball_objects[0];
//                 int x_center = obj.rect.x + obj.rect.width / 2;
//                 int y_center = obj.rect.y + obj.rect.height / 2;

//                 if (x_center >= 0 && x_center < depth.cols &&
//                     y_center >= 0 && y_center < depth.rows) 
//                 {

//                     float sum = 0.0f;
//                     int count = 0;
//                     for (int dy = -1; dy <= 1; ++dy) 
//                     {
//                         for (int dx = -1; dx <= 1; ++dx) 
//                         {
//                             int x = x_center + dx;
//                             int y = y_center + dy;
//                             if (x >= 0 && x < depth.cols && y >= 0 && y < depth.rows) 
//                             {
//                                 uint16_t d = depth.at<uint16_t>(y, x);
//                                 if (d > 0) 
//                                 {
//                                     sum += d / 4.0f;
//                                     count++;
//                                 }
//                             }
//                         }
//                     }

//                     float depth_in_mm = (count > 0) ? (sum / count) : 0.0f;

//                     // std::cout << "Ball center depth: " << depth_in_mm << "mm" << std::endl;

//                     if (depth_in_mm > 350 && depth_in_mm < 1700) 
//                     {ThreadChannel<DataInThreads> update_preprocess;
//                         ball_index++;
//                     } 
//                     else 
//                     {
//                         ball_index = 0;
//                     }

//                     int lost = g_lost_index.load();
//                     if (ball_index > 0 && lost > 1) 
//                     {
//                         should_set_flag = true;
//                         // cout << "515相机判断可以击球!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!" << endl;
//                     }
//                 } 
//                 else 
//                 {
//                     // std::cerr << "[L515] 中心点越界，忽略该帧\n";
//                     ball_index = 0;
//                 }
//             } 
//             else 
//             {
//                 // std::cout << "L515 没有看到球\n";
//                 ball_index = 0;
//             }

//             // 每帧都发布
//             base_interfaces::msg::Hitball flag_msg;
//             flag_msg.hit_flag = should_set_flag;
//             if (node) {
//                 node->publish_flag_info(flag_msg);
//             }
//         } catch (const std::exception& e) {
//             // std::cerr << "[L515 ERROR] " << e.what() << std::endl;
//         }
//     }
// }

void get_fps(){
    std::lock_guard<std::mutex> lock(fpsmtx);
    fps_get=mvcamera.fps_count;
    mvcamera.fps_count=0;
}

int main(int argc, char* argv[])
{
    // rclcpp::init(argc,argv);
    // node = std::make_shared<BinocularCameraNode>();
    signal(SIGINT, sigint_handler);
    cudaSetDevice(0);

    // const std::string modelPathDepth = "/home/pswaction/Action/CameraCode/binocular_camera/modejson/rt_model_simplified.engine";
    // const std::string engine_file_path{"/home/pswaction/Action/CameraCode/binocular_camera/modejson/volleyball-newnew.engine"};
    // igevpp = new IGEV(modelPathDepth);
    // igevpp->make_pipe(true);
    // yolov8_left = new YOLOv8(engine_file_path);
    // yolov8_left->make_pipe(true);
    // yolov8_right = new YOLOv8(engine_file_path);
    // yolov8_right->make_pipe(true);
    // yolov8_l515 = new YOLOv8(engine_file_path);
    // yolov8_l515->make_pipe(true);

    {
        // Timer timer(std::chrono::milliseconds(1000), get_fps);
        // timer.start();
        AutoThread<DataInThreads> update_thread(nullptr, &update_preprocess, bi_update, should_exit);
        AutoThread<DataInThreads> preprocess_thread(&update_preprocess, nullptr, bi_preprocess, should_exit);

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
    // delete yolov8_left;
    // delete yolov8_right;
    // delete yolov8_l515;
    // delete igevpp;
    cv::destroyAllWindows();

    //关闭ROS2
    // rclcpp::shutdown();
    return 0;
}
