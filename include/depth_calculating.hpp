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

    struct CameraIntrinsics {
        double fx, fy, cx, cy;
    };

    bool stereo_correction(const Mat& input_img_l, const Mat& input_img_r);
    bool stereo_correction(const cv::cuda::GpuMat& input_img_l,
                           const cv::cuda::GpuMat& input_img_r,
                           cv::cuda::GpuMat& output_img_l,
                           cv::cuda::GpuMat& output_img_r);
    void dispart_calculate(DataInThreads& data, const cv::Rect2f left_rect, const cv::Rect2f right_rect);
    

    bool stereo_match(const Mat& input_img_l, const Mat& input_img_r, Mat& disparity_matrix, cv::Size& cropped_size);

    inline Mat get_disparity()const{return disparity_matrix;}
    inline Mat get_rectifyImageL()const{return rectifyImageL;}
    inline Mat get_rectifyImageR()const{return rectifyImageR;}
    inline pcl::PointCloud<pcl::PointXYZ>::Ptr get_point_cloud()const{return point_cloud;}
private:
    // 长基线相机的内参和畸变系数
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
    double baseline = cv::norm(T);
    CameraIntrinsics intrinsics_L = getIntrinsics(cameraMatrixL);
    CameraIntrinsics intrinsics_R = getIntrinsics(cameraMatrixR);

    const double ball_diameter = 210; // 球的直径，单位mm
    const int imageWidth = 1920; // 原始图像的宽
    const int imageHeight = 1200; // 原始图像的高
    const int blockSize = 9, mindisparity = 0, ndisparities = 64, img_channels = 3; // SGBM中的参数
    Size imageSize = Size(imageWidth, imageHeight);
    Mat Rl, Rr, Pl, Pr, Q;                  // 校正旋转矩阵R，投影矩阵P 重投影矩阵Q
    Rect validROIL, validROIR;              // 图像校正之后，会对图像进行裁剪，这里的validROI就是指裁剪之后的区域
    double rect_fx = 0.0, rect_fy = 0.0, rect_cx = 0.0, rect_cy = 0.0; // 矫正后投影参数（来自 Pl）
    Mat mapLx, mapLy, mapRx, mapRy;         // 映射表
    Mat rectifyImageL, rectifyImageR;       // 矫正后的图像
    Mat disparity_matrix;                   // 计算出的视差矩阵
    pcl::PointCloud<pcl::PointXYZ>::Ptr point_cloud; // 计算出的点云

    cv::cuda::GpuMat cu_mapRx, cu_mapRy, cu_mapLx, cu_mapLy;         //cuda加速的映射表
    cv::cuda::Stream stream_left_ , stream_right_;
    cv::cuda::GpuMat srcGpuMatL_, srcGpuMatR_;
    cv::cuda::GpuMat dstGpuMatL_, dstGpuMatR_;

    void calculate_remapping_matrix(Size imageSize);
    CameraIntrinsics getIntrinsics(const cv::Mat& K) {
    return {
        K.at<double>(0, 0),
        K.at<double>(1, 1),
        K.at<double>(0, 2),
        K.at<double>(1, 2)};
    }

};

#endif
