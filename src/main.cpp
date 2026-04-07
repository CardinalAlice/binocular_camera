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
#include <SFML/Graphics.hpp>
#include <chrono>
#include <ctime>
#include <iostream>
#include <string>

#define GET_TIME

using namespace std;
        
atomic<bool> should_exit(false);

MindVision mvcamera;
DepthCal depth_cal;
YOLOv8 *yolov8_left;
YOLOv8 *yolov8_right;
KeyboardHandler keyboard;
RateCalculator calculator;
std::string device = "/dev/ttyUSB0";
SerialPort serial(device, B115200);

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
    serial.stopSerial();
}

int show_timestamps() {
    std::string FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf";
    int FONT_SIZE = 128; // 字体大小

    // 创建窗口 (宽度800，高度200)，并命名标题
    sf::RenderWindow window(sf::VideoMode(1600, 400), "当前时间戳 (毫秒)");

    // 限制帧率为 60 帧/秒，防止 CPU 占用过高
    window.setFramerateLimit(1000);

    // 加载字体
    sf::Font font;
    if (!font.loadFromFile(FONT_PATH)) {
        std::cerr << "错误：无法加载字体！请检查 FONT_PATH 路径是否正确。" << std::endl;
        return -1;
    }

    // 设置文本属性
    sf::Text text;
    text.setFont(font);
    text.setCharacterSize(FONT_SIZE);
    text.setFillColor(sf::Color::White); // 白字

    // 主循环
    while (window.isOpen() && !should_exit) {
        // 处理窗口事件 (比如点击右上角的关闭按钮)
        sf::Event event;
        while (window.pollEvent(event)) {
            if (event.type == sf::Event::Closed)
                window.close();
        }

        // 获取当前毫秒级时间戳 (Unix Timestamp)
        auto now = std::chrono::system_clock::now();
        auto ms_epoch = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();

        // 将时间戳转换为字符串
        text.setString(std::to_string(ms_epoch));

        // 将文本在窗口中居中对齐
        sf::FloatRect textRect = text.getLocalBounds();
        text.setOrigin(textRect.left + textRect.width / 2.0f, textRect.top + textRect.height / 2.0f);
        text.setPosition(window.getSize().x / 2.0f, window.getSize().y / 2.0f);

        // 渲染流程：清空为黑底 -> 绘制文字 -> 显示到屏幕
        window.clear(sf::Color::Black); // 黑底
        window.draw(text);
        window.display();
    }

    return 0;
}

void bi_update(DataInThreads& data) {
    // std::call_once(MindVision::captureStartFlag, [](){ mvcamera.startSoftTrigger(); });
    std::call_once(SerialPort::captureStartFlag_, []{serial.startTriggerThread();}
);
    {
        std::unique_lock<std::mutex> lock(serial.mtx_);
        serial.cv_.wait(lock,[]{return serial.triggerSignal_ || should_exit.load();});
        data.triggerTimestamp = serial.triggerTimestamps_;
        serial.triggerSignal_ = false;
        // std::cout << data.triggerTimestamp << std::endl;
    }
    mvcamera.frame_update();
    data.left_src = mvcamera.get_frame_l();
    data.right_src = mvcamera.get_frame_r();
    data.left_timestamp = mvcamera.frameTimestamps[0] + mvcamera.timestampTrans[0] - 40;
    data.right_timestamp = mvcamera.frameTimestamps[1] + mvcamera.timestampTrans[1] - 40;
    if (data.left_src.empty() || data.right_src.empty()) {
        std::cout << "[Warning] 2个摄像机未成功连接!!!" << std::endl;
        should_exit = true;
    }
    int fontFace = cv::FONT_HERSHEY_SIMPLEX; // 字体类型
    double fontScale = 1.0;                  // 字体缩放比例
    int thickness = 2;                       // 线条粗细
    cv::Point textOrg(20, 50);               // 文字左下角的起始坐标 (x, y)
    cv::Scalar color(0, 0, 255);
    std::string triggerT = std::to_string(data.triggerTimestamp);
    cv::putText(data.left_src, triggerT, textOrg, fontFace, fontScale, color, thickness);
    cv::putText(data.right_src, triggerT, textOrg, fontFace, fontScale, color, thickness);
    if (!data.left_src.empty() && !data.right_src.empty()) {
        keyboard.add_image(data.left_src, "left");
        keyboard.add_image(data.right_src, "right");
    }
}

void bi_preprocess(DataInThreads& data)
{
    depth_cal.stereo_correction(data.left_src,data.right_src);
    data.left_corr = depth_cal.get_rectifyImageL();
    data.right_corr = depth_cal.get_rectifyImageR();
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
    yolov8_left->dispart_calculate(data, LEFT);
    yolov8_right->dispart_calculate(data, RIGHT);
    // std::cout << "Recognize:" << "(" << data.left_timestamp << "," << data.right_timestamp << ")" << std::endl;
    // yolov8_left->deal_stereo_roi(data, LEFT);
    // yolov8_right->deal_stereo_roi(data, RIGHT);
    // get_time(data);
    //  cv::namedWindow("left_yolo", cv::WINDOW_NORMAL);
    //  cv::namedWindow("right_yolo", cv::WINDOW_NORMAL);
    //  cv::imshow("left_yolo", yolov8_left->res);
    //  cv::imshow("right_yolo", yolov8_right->res);
    // cv::waitKey(1);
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
    else if ( calculator.Compensation_flag && calculator.empty_count < calculator.empty_limit) {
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
    yolov8_left = new YOLOv8(engine_file_path);
    yolov8_left->make_pipe(true);
    yolov8_right = new YOLOv8(engine_file_path);
    yolov8_right->make_pipe(true);

    std::thread showTimestamp(&show_timestamps);

    {
        AutoThread<DataInThreads> update_thread(nullptr, nullptr, bi_update, should_exit);
        // AutoThread<DataInThreads> preprocess_thread(&update_preprocess, nullptr, bi_preprocess, should_exit);
        // AutoThread<DataInThreads> recognize_thread(&preprocess_recognize, &publishwithROS, bi_recognize, should_exit);
        // AutoThread<DataInThreads> publish_thread(&publishwithROS, nullptr, bi_publish, should_exit);

        while(!should_exit.load())
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    //释放资源
    delete yolov8_left;
    delete yolov8_right;

    if (showTimestamp.joinable()) {
        showTimestamp.join();
    }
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
