//
// Created by jiange on 2026/1/26.
//

#ifndef BINOCULAR_CAMERA_SPEED_CALCULATING_HPP_
#define BINOCULAR_CAMERA_SPEED_CALCULATING_HPP_

#include <string>
#include <iostream>
#include <vector>
#include <deque>
#include <cmath>
#include <stdexcept>
#include "frecord.hpp"

class RateCalculator {

public:
    explicit RateCalculator();
    ~RateCalculator();
    // 添加新的数据点
    void addData(float x, float y, float z, uint64_t t);
    // 计算所有点的一阶导数（返回每个点的变化率）
    bool calculateAllRates();
    //计算最新两点的速度
    bool calculateLatestRate(float& dx_dt, float& dy_dt, float& dz_dt);
    //计算最近帧率
    bool calculateLatestFPS(int& fps, uint64_t t);

    void printRecorder(uint64_t timestamp, float x, float y, float z, float vx, float vy, float vz, int fps);
    bool calculatevel(float& vel_x, float& vel_y, float& vel_z);
    bool calculateEmptydata(float& x, float& y, float& z, uint64_t t);

    // 清除所有数据
    void clear();

    Recorder recorder6;
    int empty_count = 0;
    const int empty_limit = 5;
    bool Compensation_flag = false;

private:
    struct DataPoint {
        float x, y, z;
        uint64_t t;
        DataPoint(float x, float y, float z, uint64_t t) : x(x), y(y), z(z), t(t) {}
    };

    struct VelocityPoint
    {
        float ave_vx, ave_vy, ave_vz;
        VelocityPoint(float vx, float vy, float vz) : ave_vx(vx), ave_vy(vy), ave_vz(vz) {}
    };

    std::deque<DataPoint> dataBuffer;
    std::deque<VelocityPoint> velocityBuffer;
    const size_t maxSize = 5;
};







#endif //BINOCULAR_CAMERA_SPEED_CALCULATING_H