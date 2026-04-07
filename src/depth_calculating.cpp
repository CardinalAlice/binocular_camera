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
    return 1;
    }
}

DepthCal::Results DepthCal::calcDisp(cv::Rect2f &RectL, cv::Rect2f &RectR, CameraIntrinsics &intrinsics_L, CameraIntrinsics &intrinsics_R) {
    float objLX = calcBallCenterX(RectL, intrinsics_L);
    float objRX = calcBallCenterX(RectR, intrinsics_R);
    float objLY = calcBallCenterY(RectL, intrinsics_L);
    float objRY = calcBallCenterY(RectR, intrinsics_R);
    return {objLX - objRX, objLX, objLY, objRX, objRY};
}

float DepthCal::calcBallCenterX(cv::Rect2f &Rect, CameraIntrinsics &Intrinsics) {
    double leftSide = solveTri_SAS(sqrt(pow(Intrinsics.cx, 2) + pow(Intrinsics.fx, 2)), atan2(Intrinsics.fx, Intrinsics.cx), Rect.x);
    double ballAngle =
        solveTri_SSS(
            leftSide,
            solveTri_SAS(sqrt(pow(imageWidth - Intrinsics.cx, 2) + pow(Intrinsics.fx, 2)), atan2(Intrinsics.fx, imageWidth - Intrinsics.cx), imageWidth - Rect.x - Rect.width),
            Rect.width
            );
    double leftAngle = asin(Rect.x * sin(atan2(Intrinsics.fx, Intrinsics.cx)) / leftSide);
    double centerAngle = leftAngle + ballAngle / 2;
    double ballCenter = (sqrt(pow(Intrinsics.cx, 2) + pow(Intrinsics.fx, 2)) * sin(centerAngle) / sin(M_PI - centerAngle - atan2(Intrinsics.fx, Intrinsics.cx)));

    return static_cast<float>(ballCenter);
}

float DepthCal::calcBallCenterY(cv::Rect2f &Rect, CameraIntrinsics &Intrinsics) {
    double topSide = solveTri_SAS(sqrt(pow(Intrinsics.cy, 2) + pow(Intrinsics.fy, 2)), atan2(Intrinsics.fy, Intrinsics.cy), Rect.y);
    double ballAngle =
        solveTri_SSS(
            topSide,
            solveTri_SAS(sqrt(pow(imageHeight - Intrinsics.cy, 2) + pow(Intrinsics.fy, 2)), atan2(Intrinsics.fy, imageHeight - Intrinsics.cy), imageHeight - Rect.y - Rect.height),
            Rect.height
            );
    double topAngle = asin(Rect.y * sin(atan2(Intrinsics.fy, Intrinsics.cy)) / topSide);
    double centerAngle = topAngle + ballAngle / 2;
    double ballCenter = (sqrt(pow(Intrinsics.cy, 2) + pow(Intrinsics.fy, 2)) * sin(centerAngle) / sin(M_PI - centerAngle - atan2(Intrinsics.fy, Intrinsics.cy)));

    return static_cast<float>(ballCenter);
}

DepthCal::Coordinates DepthCal::calcCoor(Results &results) {
    float z = (intrinsics_L.fx + intrinsics_R.fx) / 2 * baseline / results.disp;
    float x = (results.objLX - intrinsics_L.cx) * z / intrinsics_L.fx;
    float y = (intrinsics_L.cy - results.objLY) * z / intrinsics_L.fy;
    float transformX = x;
    float transformY = 0.913545 * y + 0.406737 * z;
    float transformZ = -0.406737 * y + 0.913545 * z;
    float o = sqrt(pow(transformX, 2) + pow(transformY, 2) + pow(transformZ, 2));
    return {transformX, transformY, transformZ, o};
}


double DepthCal::solveTri_SAS(double side_a, double angle_A, double side_b) {
    return sqrt(pow(side_a, 2) + pow(side_b, 2) - 2 * side_a * side_b * cos(angle_A));
}

double DepthCal::solveTri_SSS(double side_a, double side_b, double side_c) {
    return acos((pow(side_a, 2) + pow(side_b, 2) - pow(side_c, 2)) / (2 * side_a * side_b));
}