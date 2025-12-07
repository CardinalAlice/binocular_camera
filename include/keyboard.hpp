#ifndef KEYBOARD_HPP
#define KEYBOARD_HPP

#include <atomic>
#include <chrono>
#include <fcntl.h>
#include <iostream>
#include <map>
#include <mutex>
#include <opencv4/opencv2/opencv.hpp>
#include <string>
#include <sys/stat.h>
#include <sys/time.h>
#include <termios.h>
#include <thread>
#include <unistd.h>
#include <vector>

class KeyboardHandler
{
public:
    KeyboardHandler();
    ~KeyboardHandler();
    
    void add_image(const cv::Mat& img, const std::string& window_name);

private:
    void keyboard_thread_func();
    void run_loop();
    void setup_terminal();
    void restore_terminal();
    void process_images();

    std::atomic<bool> pause_{false};
    std::atomic<bool> manual_capture_{false};
    std::atomic<bool> is_bino_capture_auto_{false};
    std::atomic<bool> is_bino_capture_manual_{false};
    std::atomic<bool> step_{false};
    std::atomic<bool> auto_capture_{false};
    
    std::atomic<bool> running_{false};

    std::thread keyboard_thread_;
    std::thread run_loop_thread_;

    // 图像数据管理
    std::mutex data_mutex_;
    std::map<std::string, cv::Mat> images_;  // 窗口名 -> 图像
    std::vector<std::string> window_names_;  // 保持窗口顺序

    const std::string CAPTURE_DIR = "/home/jiange/桌面/Action/明真哥的实验品/binocular_camera/binocular_camera/data";
    std::atomic<int> image_counter_{0};
    struct timeval time_;
    struct tm* standard_time_;
};

#endif