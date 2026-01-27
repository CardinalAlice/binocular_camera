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
    //计算最新1点的速度
    bool calculateLatestRate(float& dx_dt, float& dy_dt, float& dz_dt, float x, float y, float z, uint64_t t);
    //计算最近帧率
    bool calculateLatestFPS(int& fps, uint64_t t);

    bool calculateTwopointval(float& dx_dt, float& dy_dt, float& dz_dt);

    void printRecorder(uint64_t timestamp, float x, float y, float z, float vx, float vy, float vz, int fps);

    void calculateEmptydata(float& x, float& y, float& z, uint64_t t, float& dx_dt, float& dy_dt, float& dz_d);
    // 清除所有数据
    void clear();

    Recorder recorder6;
    int empty_count = 0;
    const int empty_limit = 3;
    bool Compensation_flag = false;

private:
    struct DataPoint {
        float x, y, z;
        uint64_t t;
        DataPoint(float x, float y, float z, uint64_t t) : x(x), y(y), z(z), t(t) {}
    };

    std::deque<DataPoint> dataBuffer;
    const size_t maxSize = 2;
};







#endif //BINOCULAR_CAMERA_SPEED_CALCULATING_H