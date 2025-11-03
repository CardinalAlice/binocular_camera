#include "keyboard.hpp"
#include "frecord.hpp"
#include <iostream>
#include <termios.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>

KeyboardHandler::KeyboardHandler()
{
    running_ = true;
    keyboard_thread_ = std::thread(&KeyboardHandler::keyboard_thread_func, this);
    
    std::cout << "键盘控制已启动:\n" << "空格:暂停/继续  D/→:步进  P:手动采集  M:自动采集  N:停止自动\n";
}

KeyboardHandler::~KeyboardHandler()
{
    running_ = false;
    if(keyboard_thread_.joinable())
    {
        keyboard_thread_.join();
    }
    restore_terminal();
}

void KeyboardHandler::monitor_img(const cv::Mat& img, u_int64_t& times, const std::string& window_name)
{
    cv::namedWindow(window_name, cv::WINDOW_NORMAL);
    cv::imshow(window_name, img);
    if(pause_)
    {
        cv::waitKey(0);
        if(step_)
        {
            cv::destroyWindow(window_name);
            step_ = false;
        }
    }
    else
    {
        cv::waitKey(1);
    }
    // gettimeofday(&time, nullptr);
    std::time_t secondtimes = static_cast<std::time_t>(times / 1000000);
    standard_time = std::localtime(&secondtimes);

    std::string dir_name = CAPTURE_DIR + "/" + window_name;
    if(access(dir_name.c_str(), F_OK) != 0)
    {
        mkdir(dir_name.c_str(), 0777);
    }
    std::string filename = dir_name + "/" + std::to_string(standard_time->tm_year + 1900) + "-" + std::to_string(standard_time->tm_mon + 1) + "-"
                            + std::to_string(standard_time->tm_mday) + "-" + std::to_string(standard_time->tm_hour) + "-" + std::to_string(standard_time->tm_min) + "-"
                            + std::to_string(standard_time->tm_sec) + + "-" + std::to_string(times%1000000) + ".jpg";
    if(auto_capture_ || is_bino_capture_auto_)
    {
        if (window_name == "left") {
            std::cout << "Left:" << cv::imwrite(filename, img) << "  ";
            is_bino_capture_auto_ = true;
        }
        if (window_name == "right" && is_bino_capture_auto_) {
            std::cout << "Right:" << cv::imwrite(filename, img) << std::endl;
            is_bino_capture_auto_ = false;
        }
    }
    if(manual_capture_ || is_bino_capture_manual_)
    {
        manual_capture_ = false;
        if (window_name == "left") {
            std::cout << "Left:" << cv::imwrite(filename, img) << "  ";
            is_bino_capture_manual_ = true;
        }
        if (window_name == "right" && is_bino_capture_manual_) {
            std::cout << "Right:" << cv::imwrite(filename, img) << std::endl;
            is_bino_capture_manual_ = false;
        }
        // std::cout << cv::imwrite(filename, img) << std::endl;
        // manual_capture_ = false;
    }
}

void KeyboardHandler::keyboard_thread_func()
{
    setup_terminal();
    while (running_)
    {
        char c = 0;
        if (read(STDIN_FILENO, &c, 1) > 0)
        {
            switch (c)
            {
                case ' ':
                    pause_ = !pause_;
                    std::cout << (pause_ ? "已暂停" : "已继续") << std::endl;
                    break;
                case 'p': case 'P':
                    manual_capture_ = true;
                    std::cout << "手动采集指令" << std::endl;
                    break;
                case 'd': case 'D': case '\x7f':
                    step_ = true;
                    std::cout << "步进指令" << std::endl;
                    break;
                case 'm': case 'M':
                    auto_capture_ = true;
                    std::cout << "自动采集已开启" << std::endl;
                    break;
                case 'n': case 'N':
                    auto_capture_ = false;
                    std::cout << "自动采集已关闭" << std::endl;
                    break;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    restore_terminal();
}

void KeyboardHandler::setup_terminal()
{
    struct termios newt;
    tcgetattr(STDIN_FILENO, &newt);
    newt.c_lflag &= ~(ICANON | ECHO);
    tcsetattr(STDIN_FILENO, TCSANOW, &newt);
    
    int oldf = fcntl(STDIN_FILENO, F_GETFL, 0);
    fcntl(STDIN_FILENO, F_SETFL, oldf | O_NONBLOCK);
}

void KeyboardHandler::restore_terminal()
{
    struct termios newt;
    tcgetattr(STDIN_FILENO, &newt);
    newt.c_lflag |= (ICANON | ECHO);
    tcsetattr(STDIN_FILENO, TCSANOW, &newt);
}