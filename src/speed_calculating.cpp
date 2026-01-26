//
// Created by jiange on 2026/1/26.
//

#include "speed_calculating.hpp"

#include "depth_calculating.hpp"

RateCalculator:: RateCalculator():recorder6("ball_speed"){;}
RateCalculator:: ~RateCalculator()
{
    this->dataBuffer.clear();
    this->clear();
}

void RateCalculator:: addData(float x, float y, float z, uint64_t t) {

    this->dataBuffer.push_back(DataPoint(x, y, z, t));

    // 保持最多5个数据点
    if (this->dataBuffer.size() > maxSize) {
        this->dataBuffer.pop_front();
    }
}

// 计算所有点的一阶导数（返回每个点的变化率）
bool RateCalculator:: calculateAllRates() {
    if (this->dataBuffer.size() < 2) {
        return false;
    }
    this->clear();
    // 对第一个点使用前向差分
    auto it = this->dataBuffer.begin();
    auto next = it; next++;

    uint64_t dt = next->t - it->t;
    if (dt <= 0) return false;

    this->velocityBuffer.push_back(VelocityPoint((next->x - it->x) / dt, (next->y - it->y) / dt, (next->z - it->z) / dt));

    // 中间点使用中心差分
    for (size_t i = 1; i < this->dataBuffer.size() - 1; i++) {
        auto prev = it;
        it++; next++;

        uint64_t dt_prev = it->t - prev->t;
        uint64_t dt_next = next->t - it->t;

        if (dt_prev <= 0 || dt_next <= 0) return false;

        this->velocityBuffer.push_back(VelocityPoint(((it->x - prev->x) / dt_prev +(next->x - it->x) / dt_next) / 2.0,
                                                 ((it->y - prev->y) / dt_prev +(next->y - it->y) / dt_next) / 2.0,
                                                 ((it->z - prev->z) / dt_prev +(next->z - it->z) / dt_next) / 2.0));

    }

    // 最后一个点使用后向差分
    it = this->dataBuffer.end(); it--;
    auto prev = it; prev--;

    dt = it->t - prev->t;
    if (dt <= 0) return false;

    this->velocityBuffer.push_back(VelocityPoint((it->x - prev->x) / dt, (it->y - prev->y) / dt, (it->z - prev->z) / dt));

    return true;
}

// 计算变化率（使用最新两个点）
bool RateCalculator:: calculateLatestRate(float& dx_dt, float& dy_dt, float& dz_dt) {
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

bool RateCalculator:: calculateLatestFPS(int& fps, uint64_t t) {
    if (this->dataBuffer.size() < 2) {
        return false;
    }
    // 取最后两个点
    auto it = this->dataBuffer.end();
    it--;

    uint64_t dt = t - it->t;

    if (dt <= 0) {
        return false;
    }

    fps = 1000 / dt;

    return true;
}

bool RateCalculator:: calculatevel(float& vel_x, float& vel_y, float& vel_z)
{
    float sum_vx, sum_vy, sum_vz;
    if (this->velocityBuffer.empty())
    {
        return false;
    }
    for (const auto& vel : this->velocityBuffer) {
        sum_vx += vel.ave_vx;
        sum_vy += vel.ave_vy;
        sum_vz += vel.ave_vz;
    }
    vel_x = sum_vx / this->velocityBuffer.size();
    vel_y = sum_vy / this->velocityBuffer.size();
    vel_z = sum_vz / this->velocityBuffer.size();
    return true;
}

bool RateCalculator:: calculateEmptydata(float& x, float& y, float& z, uint64_t t)
{
    float rate_x, rate_y, rate_z;
    auto it = this->dataBuffer.end();
    it--;
    uint64_t dt = it->t - t;
    this->empty_count++;
    calculateAllRates();
    calculatevel(rate_x, rate_y, rate_z);
    x = it->x + rate_x * dt;
    y = it->y + rate_y * dt;
    z = it->z + rate_z * dt;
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
    this->velocityBuffer.clear();
}