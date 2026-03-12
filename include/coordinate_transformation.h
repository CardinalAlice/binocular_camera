//
//相机坐标系变换到世界坐标系
// Created by jiange on 2026/3/12.
//

#ifndef BINOCULAR_CAMERA_COORDINATE_TRANSFORMATION_H
#define BINOCULAR_CAMERA_COORDINATE_TRANSFORMATION_H

#include <string>
#include <iostream>
#include <vector>
#include <deque>
#include <cmath>
#include <stdexcept>
#include "frecord.hpp"

#define volleyballData  true
#define coordinateData  false

class TransformationCalculator {

public:
    explicit TransformationCalculator();
    ~TransformationCalculator();
    // 添加新的数据点
    void addData(float x, float y, float z, uint64_t t, bool is_volleyballData);
    //线形插值计算最新点
    bool calculateLatestData(float x, float y, float z, uint64_t t);
    // 清除所有数据
    void clear();


private:
    struct DataPoint {
        float x, y, z;
        uint64_t t;
        DataPoint(float x, float y, float z, uint64_t t) : x(x), y(y), z(z), t(t) {}
    };

    std::deque<DataPoint> VolleyballdataBuffer;
    DataPoint CoordinateData;
    DataPoint TransformedData;
};







#endif //BINOCULAR_CAMERA_COORDINATE_TRANSFORMATION_H