#ifndef KEYBOARD_HANDLER_HPP
#define KEYBOARD_HANDLER_HPP

#include <atomic>
#include <chrono>
#include <thread>
#include <string>
#include <sys/time.h>
#include <opencv4/opencv2/opencv.hpp>

class KeyboardHandler
{
public:
    KeyboardHandler();
    ~KeyboardHandler();
    
    void monitor_img(const cv::Mat& img, u_int64_t& times, const std::string& window_name);

private:
    void keyboard_thread_func();
    void setup_terminal();
    void restore_terminal();
    
    std::atomic<bool> pause_{false};
    std::atomic<bool> manual_capture_{false};
    std::atomic<bool> is_bino_capture_auto_{false};
    std::atomic<bool> is_bino_capture_manual_{false};
    std::atomic<bool> step_{false};
    std::atomic<bool> auto_capture_{false};
    
    std::atomic<bool> running_{false};
    std::thread keyboard_thread_;
    
    // TODO: 采集目录
    const std::string CAPTURE_DIR = "/home/pswaction/Action/CameraCode/binocular_camera/data";
    std::atomic<int> image_counter_{0};
    struct tim  eval time;
    struct tm* standard_time;
};

#endif