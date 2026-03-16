//
//相机坐标系变换到世界坐标系
// Created by jiange on 2026/3/12.
//

#ifndef BINOCULAR_CAMERA_COORDINATE_TRANSFORMATION_H
#define BINOCULAR_CAMERA_COORDINATE_TRANSFORMATION_H

#define _USE_MATH_DEFINES
#include <string>
#include <iostream>
#include <vector>
#include <deque>
#include <cmath>
#include <stdexcept>
#include "frecord.hpp"
#include <mutex>

class TransformationCalculator {
public:
    explicit TransformationCalculator();
    ~TransformationCalculator();

    void addData(float x, float y, float z, uint64_t t);
    bool calculateTransform();
    void clear();

    void assignXYZAndTimestampToExternalData(DataInThreads& externalData);

    struct CoordinateData {
        float x;
        float y;
        float yaw;
        uint64_t timestamp;
        CoordinateData(float x_ = 0.0f, float y_ = 0.0f, float yaw_ = 0.0f, uint64_t ts_ = 0ULL)
            : x(x_), y(y_), yaw(yaw_), timestamp(ts_) {}
    };

    CoordinateData getCoordinateData() const;

private:
    static float degreesToRadians(float degrees);

    struct CameraDataPoint {
        float x, y, z;
        uint64_t timestamp;
        CameraDataPoint(float x_, float y_, float z_, uint64_t ts_)
            : x(x_), y(y_), z(z_), timestamp(ts_) {}
    };

    std::deque<CameraDataPoint> volleyballDataBuffer;
    CoordinateData coordinateData;
    CameraDataPoint transformedData;

    mutable std::mutex mtx;

};



#endif //BINOCULAR_CAMERA_COORDINATE_TRANSFORMATION_H