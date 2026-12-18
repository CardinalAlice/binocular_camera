#ifndef BINOCULAR_CAMERA_SERIAL_HPP
#define BINOCULAR_CAMERA_SERIAL_HPP

#include <atomic>
#include <iostream>
#include <iomanip>
#include <cstdio>
#include <string>
#include <cstring>
#include <chrono>
#include <condition_variable>
#include <thread>
#include <fcntl.h>
#include <termios.h>
#include <unistd.h>
#include <errno.h>
#include <vector>
#include <cstdint>
#include <mutex>

class SerialPort {
public:
    SerialPort(const std::string& device, speed_t baudrate) : fd_(-1) {
        fd_ = open(device.c_str(), O_RDWR | O_NOCTTY | O_NDELAY);
        if (fd_ < 0) {
            throw std::runtime_error("Failed to open " + device + ": " + strerror(errno));
        }

        // 配置串口属性
        struct termios options;
        tcgetattr(fd_, &options);
        cfsetispeed(&options, baudrate);
        cfsetospeed(&options, baudrate);
        options.c_cflag |= (CLOCAL | CREAD);
        options.c_cflag &= ~PARENB;   // 无校验
        options.c_cflag &= ~CSTOPB;   // 1位停止位
        options.c_cflag &= ~CSIZE;
        options.c_cflag |= CS8;       // 8位数据
        options.c_lflag &= ~(ICANON | ECHO | ECHOE | ISIG); // 原始输入
        options.c_iflag &= ~(IXON | IXOFF | IXANY); // 禁用软件流控
        options.c_oflag &= ~OPOST;    // 原始输出
        options.c_cc[VMIN] = 0;       // 非阻塞读取，有数据即返回
        options.c_cc[VTIME] = 10;     // 1秒超时（单位0.1秒）
        tcsetattr(fd_, TCSANOW, &options);

        // 清空缓冲区
        tcflush(fd_, TCIOFLUSH);

        syncTimestamps(device);
        device_ = device;
    }

    ~SerialPort() {
        stopSerial();
        if (serialThread_.joinable()) {
            serialThread_.join();
        }
        if (fd_ >= 0) close(fd_);
    }

    std::mutex mtx_;
    bool triggerSignal_ = false;
    uint64_t triggerTimestamps_ = 0;
    inline static  std::once_flag	captureStartFlag_;
    std::condition_variable	cv_;

    void startTriggerThread() {
        if (!serialThread_.joinable()) {
            serialThread_ = std::thread(&SerialPort::startSerial, this);
        }
    }
    void startSerial();
    void stopSerial();

private:
    int fd_;
    std::string device_;
    std::thread serialThread_;
    std::atomic<bool>	triggerRunning_ = true;

    ssize_t write(const void* buf, size_t len) {
        return ::write(fd_, buf, len);
    }

    ssize_t read(void* buf, size_t len) {
        return ::read(fd_, buf, len);
    }

    // 清空输入缓冲区
    void flushInput() {
        tcflush(fd_, TCIFLUSH);
    }

    bool isOpen() const { return fd_ >= 0; }

    uint64_t get_current_ms();
    void uint64_to_le(uint64_t value, uint8_t* out);
    uint64_t le_to_uint64(const uint8_t* data);
    void syncTimestamps(const std::string& device);
};

#endif //BINOCULAR_CAMERA_SERIAL_HPP