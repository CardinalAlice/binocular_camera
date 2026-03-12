//
// Created by jiange on 2026/3/12.
//

#include "coordinate_transformation.h"

TransformationCalculator:: TransformationCalculator():TransformedData(0,0,0,0),CoordinateData(0,0,0,0)
{;}

TransformationCalculator:: ~TransformationCalculator()
{
    this->clear();
}

void TransformationCalculator::addData(float x, float y, float z, uint64_t t){

        this->VolleyballdataBuffer.push_back(DataPoint(x, y, z, t));
        if (this->VolleyballdataBuffer.size() > 2) {
            this->VolleyballdataBuffer.pop_front();
        }
}

//
bool TransformationCalculator::calculateLatestData(float x, float y, float z, float yaw, uint64_t t) {
    if (this->VolleyballdataBuffer.empty()|| (this->CoordinateData.t == 0) ) {
        addData(x, y, z, t);
        return false;
    }
    // 取最后1个点
    auto it = this->VolleyballdataBuffer.end();
    if (it->t > CoordinateData.t)
    {
        addData(x, y, z, t);
        return false;
    }
    float proportion = ( CoordinateData.t - it->t ) / t - it->t;

    this->TransformedData = DataPoint(CoordinateData.x + (it->x + (x - it->x)*proportion)*cos(yaw) - (it->y + (y - it->y)*proportion)*sin(yaw),
                                      CoordinateData.y + (it->x + (x - it->x)*proportion)*sin(yaw) + (it->y + (y - it->y)*proportion)*cos(yaw),
                                      it->z + (z - it->z)*proportion,
                                        CoordinateData.t);
    addData(x, y, z, t);
    return true;
}

void TransformationCalculator:: clear() {
    this->VolleyballdataBuffer.clear();
    this->CoordinateData = DataPoint(0,0,0,0);
    this->TransformedData = DataPoint(0,0,0,0);
}