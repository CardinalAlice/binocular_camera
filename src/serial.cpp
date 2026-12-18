#include "serial.hpp"

// 将uint64_t转换为小端序字节数组
void SerialPort::uint64_to_le(uint64_t value, uint8_t* out) {
    for (int i = 0; i < 8; ++i) {
        out[i] = (value >> (i * 8)) & 0xFF;
    }
}

// 从小端序字节数组转换回uint64_t
uint64_t SerialPort::le_to_uint64(const uint8_t* data) {
    uint64_t value = 0;
    for (int i = 0; i < 8; ++i) {
        value |= ((uint64_t)data[i]) << (i * 8);
    }
    return value;
}

// 获取当前系统毫秒时间戳
uint64_t SerialPort::get_current_ms() {
    auto now = std::chrono::system_clock::now();
    auto duration = now.time_since_epoch();
    return std::chrono::duration_cast<std::chrono::milliseconds>(duration).count();
}

void SerialPort::startSerial() {
    try {
        // 2. 接收上升沿时间戳
        std::cout << "Listening for timestamps... (Press Ctrl+C to exit)" << std::endl;
        uint8_t buffer[1024];
        std::vector<uint8_t> leftover;  // 缓存不完整的数据
        uint64_t last_ts = 0;
        uint64_t ts = 0;

        while (triggerRunning_) {
            ssize_t n = this->read(buffer, sizeof(buffer));
            if (n > 0) {
                // 将新数据追加到 leftover
                leftover.insert(leftover.end(), buffer, buffer + n);

                // 处理完整的数据包（8字节时间戳 + 可选的\r\n）
                size_t pos = 0;
                while (leftover.size() - pos >= 8) {
                    // 检查是否可能跳过 \r\n
                    // 如果剩余字节>=10 且 第8、9字节是0x0D 0x0A，则作为分隔符处理
                    if (leftover.size() - pos >= 10 && leftover[pos+8] == 0x0D && leftover[pos+9] == 0x0A) {
                        // 提取8字节时间戳
                        ts = le_to_uint64(&leftover[pos]);
                        // 打印时间戳和时间差
                        std::cout << "Timestamp: " << ts << " ms";
                        if (last_ts != 0) {
                            std::cout << "  Delta: " << (ts - last_ts) << " ms";
                        }
                        std::cout << std::endl;
                        last_ts = ts;
                        pos += 10;  // 跳过时间戳+换行符
                    } else {
                        // 没有换行符，仅当作8字节时间戳
                        ts = le_to_uint64(&leftover[pos]);
                        std::cout << "Timestamp: " << ts << " ms";
                        if (last_ts != 0) {
                            std::cout << "  Delta: " << (ts - last_ts) << " ms";
                        }
                        std::cout << std::endl;
                        last_ts = ts;
                        pos += 8;
                    }
                    {
                        std::lock_guard<std::mutex> lock(mtx_);
                        triggerSignal_ = true;
                        triggerTimestamps_ = ts;
                        ts = 0;
                        cv_.notify_one();
                    }
                }
                // 保留未处理的不完整数据
                if (pos > 0) {
                    leftover.erase(leftover.begin(), leftover.begin() + pos);
                }
            } else {
                // 无数据，短暂休眠避免CPU占用过高
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
    }
}

void SerialPort::syncTimestamps(const std::string& device) {
    std::cout << "Serial port " << device << " opened successfully." << std::endl;

    // 1. 发送同步时间戳
    uint64_t sync_ms = get_current_ms();
    uint8_t sync_buf[8];
    uint64_to_le(sync_ms, sync_buf);
    std::cout << "Synchronizing with timestamp: " << sync_ms << " ms" << std::endl;
    if (this->write(sync_buf, 8) != 8) {
        throw std::runtime_error("Failed to send sync timestamp");
    }

    // 等待单片机回复 "Sync OK"（可选择性接收，非必须）
    std::cout << "Waiting for sync confirmation..." << std::endl;
    std::string ack;
    char ch;
    auto start = std::chrono::steady_clock::now();
    while (std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - start).count() < 3) {
        if (this->read(&ch, 1) == 1) {
            ack += ch;
            if (ack.find("Sync OK") != std::string::npos) {
                std::cout << "Sync OK received." << std::endl;
                break;
            }
        }
    }
    this->flushInput();
}

void SerialPort::stopSerial() {
    triggerRunning_ = false;
    {
        std::lock_guard<std::mutex> lock(mtx_);
        triggerSignal_ = true;
    }
    cv_.notify_all();
}