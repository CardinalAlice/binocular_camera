//
// Created by jiange on 2026/1/26.
//

#include "speed_calculating.hpp"

RateCalculator:: RateCalculator():recorder6("ball_speed"){;}
RateCalculator:: ~RateCalculator()
{
    this->clear();
}

void RateCalculator:: addData(float x, float y, float z, uint64_t t) {

    this->dataBuffer.push_back(DataPoint(x, y, z, t));

    // 保持最多5个数据点
    if (this->dataBuffer.size() > maxSize) {
        this->dataBuffer.pop_front();
    }
}

// 计算变化率（使用最新1个点）
bool RateCalculator:: calculateLatestRate(float& dx_dt, float& dy_dt, float& dz_dt, float x, float y, float z, uint64_t t) {
    if (this->dataBuffer.empty()) {
        return false;
    }
    // 取最后两个点
    auto it = this->dataBuffer.end();
    it--;
    uint64_t dt = t - it->t;

    if (dt <= 0) {
        return false;
    }

    dx_dt = (x - it->x) / dt;
    dy_dt = (y - it->y) / dt;
    dz_dt = (z - it->z) / dt;

    return true;
}

bool RateCalculator:: calculateLatestFPS(int& fps, uint64_t t) {
    if (this->dataBuffer.empty()) {
        return false;
    }
    // 取最后两个点
    auto it = this->dataBuffer.end();
    it--;

    uint64_t dt = t - it->t;

    if (dt <= 0) {
        return false;
    }

    fps = static_cast<int>(1000000 / dt);

    return true;
}

// 计算变化率（使用最新两个点）
bool RateCalculator:: calculateTwopointval(float& dx_dt, float& dy_dt, float& dz_dt) {
    if (this->dataBuffer.size() < 2) {
        return false;
    }
    // 取最后两个点
    auto it = this->dataBuffer.end();
    const DataPoint& p2 = *(--it);
    const DataPoint& p1 = *(--it);

    uint64_t dt = p2.t - p1.t;

    if (dt <= 0) {
        return false;
    }

    dx_dt = (p2.x - p1.x) / dt;
    dy_dt = (p2.y - p1.y) / dt;
    dz_dt = (p2.z - p1.z) / dt;

    return true;
}

void RateCalculator:: calculateEmptydata(float& x, float& y, float& z, uint64_t t, float& dx_dt, float& dy_dt, float& dz_dt)
{
        auto it = this->dataBuffer.end();
        it--;
        uint64_t dt = t - it->t;
        this->empty_count++;
        this->calculateTwopointval(dx_dt, dy_dt, dz_dt);
        x = it->x + dx_dt * dt;
        y = it->y + dy_dt * dt;
        z = it->z + dz_dt * dt;  
}

void RateCalculator:: printRecorder(uint64_t timestamp, float x, float y, float z, float vx, float vy, float vz, int fps)
{
    this->recorder6.PushToRecord(timestamp,"timestamp");
    this->recorder6.PushToRecord(x,"x");
    this->recorder6.PushToRecord(y,"y");
    this->recorder6.PushToRecord(z,"z");
    this->recorder6.PushToRecord(vx,"vx");
    this->recorder6.PushToRecord(vy,"vy");
    this->recorder6.PushToRecord(vz,"vz");
    this->recorder6.PushToRecord(fps,"帧率");
    this->recorder6.PrintToFile();
}

void RateCalculator:: clear() {
    this->dataBuffer.clear();
}