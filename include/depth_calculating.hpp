#ifndef DEPTH_CALCULATING_HPP
#define DEPTH_CALCULATING_HPP

#include <iostream>
#include <math.h>
#include <opencv2/opencv.hpp>
#include <opencv4/opencv2/ximgproc.hpp>
#include <pcl-1.13/pcl/pcl_base.h>
#include <pcl-1.13/pcl/point_types.h>


using namespace std;
using namespace cv;
using namespace pcl;

class DepthCal
{
public:
    DepthCal();
    ~DepthCal();
    bool stereo_correction(const Mat& input_img_l, const Mat& input_img_r);

    bool stereo_match(const Mat& input_img_l, const Mat& input_img_r, Mat& disparity_matrix, cv::Size& cropped_size);

    inline Mat get_disparity()const{return disparity_matrix;}
    inline Mat get_rectifyImageL()const{return rectifyImageL;}
    inline Mat get_rectifyImageR()const{return rectifyImageR;}
    inline pcl::PointCloud<pcl::PointXYZ>::Ptr get_point_cloud()const{return point_cloud;}
private:
    // Mat cameraMatrixL = (Mat_<double>(3, 3) <<
    //     1.28047549e+03, 0.00000000e+00, 9.74553934e+02,
    //     0.00000000e+00, 1.28000807e+03, 6.28167690e+02,
    //     0.00000000e+00, 0.00000000e+00, 1.00000000e+00);
    // Mat distCoeffL = (Mat_<double>(1, 5) <<
    //     -1.32236257e-01,  1.65187569e-01,  1.92964412e-04,  1.09900995e-04,  -4.94856026e-02);
    // Mat cameraMatrixR = (Mat_<double>(3, 3) <<
    //     1.27726049e+03, 0.00000000e+00, 9.83666944e+02,
    //     0.00000000e+00, 1.27697193e+03, 6.04971968e+02,
    //     0.00000000e+00, 0.00000000e+00, 1.00000000e+00);
    // Mat distCoeffR = (Mat_<double>(1, 5) <<
    //     -0.12925279,  0.15341732, -0.00061301,  0.00025231, -0.03443668);
    // Mat T = (Mat_<double>(3, 1) <<
    //     -3.01815824e+02,  2.72103676e-01,  -2.42816146e+00);
    // Mat R = (Mat_<double>(3, 3) <<
    //     0.99990196,  0.00556512, -0.01284878,
    //     -0.00552044,  0.9999786,   0.0035102,
    //     0.01286804, -0.00343892,  0.99991129);
    // // 长基线相机的内参和畸变系数
    Mat cameraMatrixL = (Mat_<double>(3, 3) <<
    1269.3152883875, 0.00000000e+00, 974.879800741516,
        0.00000000e+00, 1269.77669855145, 627.837610426493,
        0.00000000e+00, 0.00000000e+00, 1.00000000e+00);
    Mat distCoeffL = (Mat_<double>(1, 5) <<
    -0.127221142949707,  0.130596711954935,  -0.000954420973091944,  0.000630226418998142,  -0.0175934356204552);
    Mat cameraMatrixR = (Mat_<double>(3, 3) <<
    1273.28316364991, 0.00000000e+00, 971.79859717942,
        0.00000000e+00, 1272.87746660464, 622.366101269872,
        0.00000000e+00, 0.00000000e+00, 1.00000000e+00);
    Mat distCoeffR = (Mat_<double>(1, 5) <<
    -0.12387058957262, 0.130733653182241, -0.000132525671639947, -0.0000781417286071875,  -0.0158472424917072);
    Mat T = (Mat_<double>(3, 1) <<
    -941.488818162011,  1.11211656605527, -2.73097364445969);
    Mat R = (Mat_<double>(3, 3) <<
    0.999977376952005, 0.00545600348514461, -0.00393415939646309,
    -0.00551161579859934, 0.99988304107755, -0.0142662628883148,
    0.00385586248138068, 0.0142876237170485, 0.999890492070529);

    const double ball_diameter = 210; // 球的直径，单位mm
    const int imageWidth = 1920; // 原始图像的宽
    const int imageHeight = 1200; // 原始图像的高
    const int blockSize = 9, mindisparity = 0, ndisparities = 64, img_channels = 3; // SGBM中的参数
    Size imageSize = Size(imageWidth, imageHeight);
    Mat Rl, Rr, Pl, Pr, Q;                  // 校正旋转矩阵R，投影矩阵P 重投影矩阵Q
    Rect validROIL, validROIR;              // 图像校正之后，会对图像进行裁剪，这里的validROI就是指裁剪之后的区域
    Mat mapLx, mapLy, mapRx, mapRy;         // 映射表
    Mat rectifyImageL, rectifyImageR;       // 矫正后的图像
    Mat disparity_matrix;                   // 计算出的视差矩阵
    pcl::PointCloud<pcl::PointXYZ>::Ptr point_cloud; // 计算出的点云

    void calculate_remapping_matrix(Size imageSize);
};

#endif
