#include "keyboard.hpp"


KeyboardHandler::KeyboardHandler() : running_(true)
{
    keyboard_thread_ = std::thread(&KeyboardHandler::keyboard_thread_func, this);
    run_loop_thread_ = std::thread(&KeyboardHandler::run_loop, this);
    std::cout << "键盘控制已启动:\n"
              << "空格:暂停/继续  D/→:步进  P:手动采集  M:自动采集  N:停止自动  Q:退出\n";
}

KeyboardHandler::~KeyboardHandler()
{
    running_ = false;

    if(keyboard_thread_.joinable())
    {
        keyboard_thread_.join();
    }

    if(run_loop_thread_.joinable())
    {
        run_loop_thread_.join();
    }

    restore_terminal();
}

void KeyboardHandler::add_image(const cv::Mat& img, const std::string& window_name)
{
    std::lock_guard<std::mutex> lock(data_mutex_);

    // 如果窗口名不存在，添加到窗口列表
    if(images_.find(window_name) == images_.end())
    {
        window_names_.push_back(window_name);
        std::cout << "已添加窗口: " << window_name << std::endl;
    }

    // 更新图像
    images_[window_name] = img.clone();
}

void KeyboardHandler::run_loop()
{
    while (running_)
    {
        process_images();

        if (pause_)
        {
            while(pause_ && !step_)
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                if (!running_) return;
            }
            if(step_)
            {
                step_ = false;
            }
        }
        else
        {
            // 非暂停状态下适当睡眠，避免过高CPU占用
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
}

void KeyboardHandler::process_images() {
    std::lock_guard<std::mutex> lock(data_mutex_);

    if(images_.empty())
    {
        return;
    }

    gettimeofday(&time_, nullptr);
    standard_time_ = std::localtime(&time_.tv_sec);

    for (const auto& window_name : window_names_)
    {
        if(images_.find(window_name) == images_.end())
        {
            continue;
        }

        const cv::Mat& img = images_[window_name];

        if(img.empty())
        {
            continue;
        }
        cv::namedWindow(window_name, cv::WINDOW_NORMAL);
        cv::imshow(window_name, img);
        std::string dir_name = CAPTURE_DIR + "/" + window_name;
        if(access(dir_name.c_str(), F_OK) != 0)
        {
            mkdir(dir_name.c_str(), 0777);
        }
        std::string filename = dir_name + "/" + std::to_string(standard_time_->tm_year + 1900) + "-" + std::to_string(standard_time_->tm_mon + 1) + "-"
                            + std::to_string(standard_time_->tm_mday) + "-" + std::to_string(standard_time_->tm_hour) + "-" + std::to_string(standard_time_->tm_min) + "-"
                            + std::to_string(standard_time_->tm_sec) + + "-" + std::to_string(time_.tv_usec) + ".png";
        if(auto_capture_ || is_bino_capture_auto_)
        {
            if (window_name == "left_corr") {
                std::cout << "left_corr:" << cv::imwrite(filename, img) << "  ";
                is_bino_capture_auto_ = true;
            }
            if (window_name == "right_corr" && is_bino_capture_auto_) {
                std::cout << "right_corr:" << cv::imwrite(filename, img) << std::endl;
                is_bino_capture_auto_ = false;
            }
        }
        if(manual_capture_ || is_bino_capture_manual_)
        {
            manual_capture_ = false;
            if (window_name == "left_corr") {
                std::cout << "Left_corr:" << cv::imwrite(filename, img) << "  ";
                is_bino_capture_manual_ = true;
            }
            if (window_name == "right_corr" && is_bino_capture_manual_) {
                std::cout << "Right_corr:" << cv::imwrite(filename, img) << std::endl;
                is_bino_capture_manual_ = false;
            }
            // std::cout << cv::imwrite(filename, img) << std::endl;
            // manual_capture_ = false;
        }

        cv::waitKey(1);
    }
}

void KeyboardHandler::keyboard_thread_func()
{
    setup_terminal();
    while (running_)
    {
        char c = 0;
        if(read(STDIN_FILENO, &c, 1) > 0)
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
                    if (pause_)
                    {
                        step_ = true;
                        std::cout << "步进指令" << std::endl;
                    }
                    break;
                case 'm': case 'M':
                    auto_capture_ = true;
                    std::cout << "自动采集已开启" << std::endl;
                    break;
                case 'n': case 'N':
                    auto_capture_ = false;
                    std::cout << "自动采集已关闭" << std::endl;
                    break;
                case 'q': case 'Q':  // 退出功能
                    running_ = false;
                    std::cout << "退出程序" << std::endl;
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