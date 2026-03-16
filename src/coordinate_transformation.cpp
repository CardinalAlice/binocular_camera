//
// Created by jiange on 2026/3/12.
//

#include "coordinate_transformation.h"

#include "coordinate_transformation.h"
#include <chrono>

TransformationCalculator::TransformationCalculator()
    : coordinateData(0.0f, 0.0f, 0.0f, 0ULL)
    , transformedData(0.0f, 0.0f, 0.0f, 0ULL)
{
}

TransformationCalculator::~TransformationCalculator() {
    clear();
}

float TransformationCalculator::degreesToRadians(float degrees) {
    return degrees * static_cast<float>(M_PI) / 180.0f;
}

void TransformationCalculator::addData(float x, float y, float z, uint64_t t) {
    // std::lock_guard<std::mutex> lock(mtx);
    volleyballDataBuffer.emplace_back(x, y, z, t);
    if (volleyballDataBuffer.size() > 2) {
        volleyballDataBuffer.pop_front();
    }
}

bool TransformationCalculator::calculateTransform() {
    std::lock_guard<std::mutex> lock(mtx);

    if (volleyballDataBuffer.size() < 2) {
        std::cerr << "缓冲区数据不足（至少需要2个点），无法计算" << std::endl;
        return false;
    }

    const CameraDataPoint& point1 = volleyballDataBuffer.front();
    const CameraDataPoint& point2 = volleyballDataBuffer.back();
    const CoordinateData& target = coordinateData;
    const uint64_t t_target = target.timestamp;
    const float target_yaw_deg = target.yaw;

    const float t_delta = static_cast<float>(point2.timestamp - point1.timestamp);
    if (t_delta < 0.0001f) {
        std::cerr << "两个数据点时间戳相同，无法计算" << std::endl;
        return false;
    }

    float ratio = static_cast<float>(t_target - point1.timestamp) / t_delta;
    const float target_yaw = degreesToRadians(target_yaw_deg);

    float interp_x = point1.x + (point2.x - point1.x) * ratio;
    float interp_y = point1.y + (point2.y - point1.y) * ratio;
    float interp_z = point1.z + (point2.z - point1.z) * ratio;

    float world_x = target.x + interp_x * cos(target_yaw) - interp_z * sin(target_yaw);
    float world_z = target.y + interp_x * sin(target_yaw) + interp_z * cos(target_yaw);
    float world_y = interp_y;

    transformedData = CameraDataPoint(world_x, world_y, world_z, t_target);


    return true;
}

TransformationCalculator::CoordinateData TransformationCalculator::getCoordinateData() const {
    std::lock_guard<std::mutex> lock(mtx);
    return coordinateData;
}

// 核心修改：仅赋值xyz和timestamp，不触碰其他参数
void TransformationCalculator::assignXYZAndTimestampToExternalData(DataInThreads& externalData) {
    externalData.x = transformedData.x;
    externalData.y = transformedData.y;
    externalData.z = transformedData.z;
    externalData.left_timestamp = transformedData.timestamp;
}

void TransformationCalculator::clear() {
    volleyballDataBuffer.clear();
    coordinateData = CoordinateData(0.0f, 0.0f, 0.0f, 0ULL);
    transformedData = CameraDataPoint(0.0f, 0.0f, 0.0f, 0ULL);
}