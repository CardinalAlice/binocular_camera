#ifndef DEPTH_CALCULATING_HPP
#define DEPTH_CALCULATING_HPP

#include <iostream>
#include <math.h>
#include <opencv2/opencv.hpp>
#include <opencv4/opencv2/ximgproc.hpp>
#include <pcl-1.13/pcl/pcl_base.h>
#include <pcl-1.13/pcl/point_types.h>
#include <frecord.hpp>
#include <cuda_runtime.h>
#include <opencv2/cudawarping.hpp>
// #include <opencv2/cudawarping.hpp>


using namespace std;
using namespace cv;
using namespace pcl;

class DepthCal
{
public:
    DepthCal();
    ~DepthCal();
    bool stereo_correction(const Mat& input_img_l, const Mat& input_img_r);
    bool stereo_correction(const cv::cuda::GpuMat& input_img_l,
                           const cv::cuda::GpuMat& input_img_r,
                           cv::cuda::GpuMat& output_img_l,
                           cv::cuda::GpuMat& output_img_r);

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
    1266.77728024814, 0.00000000e+00, 977.369103272954,
        0.00000000e+00, 1267.1275897665, 628.631508232399,
        0.00000000e+00, 0.00000000e+00, 1.00000000e+00);
    Mat distCoeffL = (Mat_<double>(1, 5) <<
    -0.129786964948051,  0.152534372979356,  -0.000439334778755839,  0.000466604064847213,  -0.027613674604125);
    Mat cameraMatrixR = (Mat_<double>(3, 3) <<
    1272.2500989371, 0.00000000e+00, 968.324227693891,
        0.00000000e+00, 1272.74548001995, 619.126659932596,
        0.00000000e+00, 0.00000000e+00, 1.00000000e+00);
    Mat distCoeffR = (Mat_<double>(1, 5) <<
    -0.131884469994143, 0.156711567001725, -0.000551459446385017, -0.00102062912373258,  -0.0356791755578604);
    Mat T = (Mat_<double>(3, 1) <<
    -941.603920313266,  5.39626731087022, 2.51278621016964);
    Mat R = (Mat_<double>(3, 3) <<
    0.999901577352423, 0.0125593228976769, -0.00625292063660327,
    -0.0125976161830705, 0.99990190081153, -0.0061228114451902,
    0.0061754088641815, 0.0062009807160803, 0.999961705348519);

    // Recorder recorder3;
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

    cv::cuda::GpuMat cu_mapRx, cu_mapRy, cu_mapLx, cu_mapLy;         //cuda加速的映射表
    cv::cuda::Stream stream_left_ , stream_right_;
    cv::cuda::GpuMat srcGpuMatL_, srcGpuMatR_;
    cv::cuda::GpuMat dstGpuMatL_, dstGpuMatR_;

    void calculate_remapping_matrix(Size imageSize);
};

#endif
