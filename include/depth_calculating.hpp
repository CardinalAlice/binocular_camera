#ifndef DEPTH_CALCULATING_HPP
#define DEPTH_CALCULATING_HPP

#include <iostream>
#include <math.h>
#include <opencv2/opencv.hpp>
#include <opencv4/opencv2/ximgproc.hpp>
#include <pcl-1.13/pcl/pcl_base.h>
#include <pcl-1.13/pcl/point_types.h>
#include <frecord.hpp>
// #include <opencv2/cudawarping.hpp>


using namespace std;
using namespace cv;
using namespace pcl;

class DepthCal
{
public:
    DepthCal();
    ~DepthCal();

    // 长基线相机的内参和畸变系数
    // Mat cameraMatrixL = (Mat_<double>(3, 3) <<
    // 1266.77728024814, 0.00000000e+00, 977.369103272954,
    //     0.00000000e+00, 1267.1275897665, 628.631508232399,
    //     0.00000000e+00, 0.00000000e+00, 1.00000000e+00);
    // Mat distCoeffL = (Mat_<double>(1, 5) <<
    // -0.129786964948051,  0.152534372979356,  -0.000439334778755839,  0.000466604064847213,  -0.027613674604125);
    // Mat cameraMatrixR = (Mat_<double>(3, 3) <<
    // 1272.2500989371, 0.00000000e+00, 968.324227693891,
    //     0.00000000e+00, 1272.74548001995, 619.126659932596,
    //     0.00000000e+00, 0.00000000e+00, 1.00000000e+00);
    // Mat distCoeffR = (Mat_<double>(1, 5) <<
    // -0.131884469994143, 0.156711567001725, -0.000551459446385017, -0.00102062912373258,  -0.0356791755578604);
    // Mat T = (Mat_<double>(3, 1) <<
    // -941.603920313266,  5.39626731087022, 2.51278621016964);
    // Mat R = (Mat_<double>(3, 3) <<
    // 0.999901577352423, 0.0125593228976769, -0.00625292063660327,
    // -0.0125976161830705, 0.99990190081153, -0.0061228114451902,
    // 0.0061754088641815, 0.0062009807160803, 0.999961705348519);

    Mat cameraMatrixL = (Mat_<double>(3, 3) <<
    1685.3560912649, -0.402010665214048, 976.545710156335,
    0.00000000e+00, 1684.85421784685, 635.379082223709,
    0.00000000e+00, 0.00000000e+00, 1.00000000e+00);
    Mat distCoeffL = (Mat_<double>(1, 5) <<
        -0.058867906,   0.107558934,    -0.000369686,   -0.000108368,   0.104339558881572);
    Mat cameraMatrixR = (Mat_<double>(3, 3) <<
    1685.64411633987, -0.622073696978725, 972.35557005891,
        0.00000000e+00, 1685.21677578811, 614.389512935544,
        0.00000000e+00, 0.00000000e+00, 1.00000000e+00);
    Mat distCoeffR = (Mat_<double>(1, 5) <<
        -0.057449651,   0.09634474,     -0.0010961,     0.000188056,    0.125512215);
    Mat T = (Mat_<double>(3, 1) <<
        -941.774037,    7.422456095,    2.036760431);
    Mat R = (Mat_<double>(3, 3) <<
        0.999885704,    0.014078307,    -0.00551177,
        -0.014096944,   0.999894997,    -0.003357185,
        0.005463928,    0.003434501,    0.999979175);



    bool stereo_correction(const Mat& input_img_l, const Mat& input_img_r);

    bool stereo_match(const Mat& input_img_l, const Mat& input_img_r, Mat& disparity_matrix, cv::Size& cropped_size);

    inline Mat get_disparity()const{return disparity_matrix;}
    inline Mat get_rectifyImageL()const{return rectifyImageL;}
    inline Mat get_rectifyImageR()const{return rectifyImageR;}

private:
    // Recorder recorder3;
    const int imageWidth = 1920; // 原始图像的宽
    const int imageHeight = 1200; // 原始图像的高
    double baseline = cv::norm(T);

    Size imageSize = Size(imageWidth, imageHeight);
    Mat Rl, Rr, Pl, Pr, Q;                  // 校正旋转矩阵R，投影矩阵P 重投影矩阵Q
    Rect validROIL, validROIR;              // 图像校正之后，会对图像进行裁剪，这里的validROI就是指裁剪之后的区域
    Mat mapLx, mapLy, mapRx, mapRy;         // 映射表
    Mat rectifyImageL, rectifyImageR;       // 矫正后的图像
    Mat disparity_matrix;                   // 计算出的视差矩阵

    cv::cuda::GpuMat cu_mapRx, cu_mapRy, cu_mapLx, cu_mapLy;         //cuda加速的映射表

    void calculate_remapping_matrix(Size imageSize);

};

#endif
