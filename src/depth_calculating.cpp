#include "depth_calculating.hpp"
#include <opencv2/imgproc.hpp>
#include <opencv2/ximgproc.hpp>

DepthCal::DepthCal()
// ,recorder3("校正帧率")
{
    calculate_remapping_matrix(imageSize);
    // cu_mapLx = ::cv::cuda::GpuMat(mapLx);
    // cu_mapLy = ::cv::cuda::GpuMat(mapLy);
    // cu_mapRx = ::cv::cuda::GpuMat(mapRx);
    // cu_mapRy = ::cv::cuda::GpuMat(mapRy);
}

DepthCal::~DepthCal(){

}

/**
 * @brief 计算立体矫正的映射表
 * @param 
 * @return 
 * @details 
*/
void DepthCal::calculate_remapping_matrix(cv::Size imageSize){
    stereoRectify(cameraMatrixL, distCoeffL, cameraMatrixR, distCoeffR, imageSize, R, T, 
        Rl, Rr, Pl, Pr, Q, CALIB_ZERO_DISPARITY, 0, imageSize, &validROIL, &validROIR);
    initUndistortRectifyMap(cameraMatrixL, distCoeffL, Rl, Pr, imageSize, CV_16SC2, mapLx, mapLy);
	initUndistortRectifyMap(cameraMatrixR, distCoeffR, Rr, Pr, imageSize, CV_16SC2, mapRx, mapRy);
}

/**
 * @brief 对图像进行畸变矫正和立体矫正
 * @param input_img 输入左右相机图像
 * @return 
 * @details 使用get_rectifyImageL()和get_rectifyImageR()来获得矫正后的图像
*/
bool DepthCal::stereo_correction(const Mat& input_img_l, const Mat& input_img_r){
    if(input_img_l.empty() || input_img_r.empty()) {
    return 1;
    }
    if(!input_img_l.empty() && !input_img_r.empty()){

        // cv::cuda::GpuMat gpuMatl(input_img_l);
        // cv::cuda::GpuMat gpuMatr(input_img_r);
        // cv::cuda::GpuMat getgpuMatr, getgpuMatl;
        // cv::cuda::remap(gpuMatl, getgpuMatl, cu_mapLx, cu_mapLy, INTER_LINEAR);
        // cv::cuda::remap(gpuMatr, getgpuMatr, cu_mapRx, cu_mapRy, INTER_LINEAR);
        // getgpuMatl.download(rectifyImageL);
        // getgpuMatr.download(rectifyImageR);
    // Size imageSize = input_img_l.size();
    // calculate_remapping_matrix(imageSize);
	// 畸变矫正及立体矫正
    remap(input_img_l, rectifyImageL, mapLx, mapLy, INTER_LINEAR);
	remap(input_img_r, rectifyImageR, mapRx, mapRy, INTER_LINEAR);

        // std::cout << "计算帧数喽" << std::endl;
        // recorder3.PushToRecord(666,"校正帧率");
        // recorder3.PrintToFile();

    // // 显示矫正后的图像并画线
    // Mat concat_img;
    // hconcat(rectifyImageL, rectifyImageR, concat_img);
    // for (int i = 0; i < concat_img.rows; i += 50){
    //     line(concat_img, Point(0, i), Point(concat_img.cols, i), Scalar(0, 255, 0), 1, 8);
    // }
    //
    // namedWindow("concat_img", WINDOW_NORMAL);
    // imshow("concat_img", concat_img);
    // cv::waitKey(1);
    return 1;
    }
}
