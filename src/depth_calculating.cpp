#include "depth_calculating.hpp"
#include <opencv2/imgproc.hpp>

DepthCal::DepthCal()
// ,recorder3("校正帧率")
{
    calculate_remapping_matrix(imageSize);
    cu_mapLx = ::cv::cuda::GpuMat(mapLx);
    cu_mapLy = ::cv::cuda::GpuMat(mapLy);
    cu_mapRx = ::cv::cuda::GpuMat(mapRx);
    cu_mapRy = ::cv::cuda::GpuMat(mapRy);
    srcGpuMatL_.create(1200, 1920, CV_8UC3);
    srcGpuMatR_.create(1200, 1920, CV_8UC3);
    dstGpuMatL_.create(1200, 1920, CV_8UC3);
    dstGpuMatR_.create(1200, 1920, CV_8UC3);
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
    initUndistortRectifyMap(cameraMatrixL, distCoeffL, Rl, Pl, imageSize, CV_32FC1, mapLx, mapLy);
	initUndistortRectifyMap(cameraMatrixR, distCoeffR, Rr, Pr, imageSize, CV_32FC1, mapRx, mapRy);
}

/**
 * @brief 对图像进行畸变矫正和立体矫正
 * @param input_img 输入左右相机图像
 * @return 
 * @details 使用get_rectifyImageL()和get_rectifyImageR()来获得矫正后的图像
*/
bool DepthCal::stereo_correction(const Mat& input_img_l, const Mat& input_img_r){
    if(!input_img_l.empty() && !input_img_r.empty()) {
        srcGpuMatL_.upload(input_img_l, stream_left_);
        srcGpuMatR_.upload(input_img_r,stream_right_);
        cv::cuda::remap(srcGpuMatL_, dstGpuMatL_, cu_mapLx, cu_mapLy, INTER_LINEAR, BORDER_CONSTANT, Scalar(), stream_left_);
        cv::cuda::remap(srcGpuMatR_, dstGpuMatR_, cu_mapRx, cu_mapRy, INTER_LINEAR, BORDER_CONSTANT, Scalar(), stream_right_);
        dstGpuMatL_.download(rectifyImageL, stream_left_);
        dstGpuMatR_.download(rectifyImageR, stream_right_);
        stream_left_.waitForCompletion();
        stream_right_.waitForCompletion();
    // Size imageSize = input_img_l.size();
    // calculate_remapping_matrix(imageSize);
	// 畸变矫正及立体矫正
    // remap(input_img_l, rectifyImageL, mapLx, mapLy, INTER_LINEAR);
	// remap(input_img_r, rectifyImageR, mapRx, mapRy, INTER_LINEAR);

        // std::cout << "计算帧数喽" << std::endl;
        // recorder3.PushToRecord(666,"校正帧率");
        // recorder3.PrintToFile();

    // // 显示矫正后的图像并画线
    // {
    //     Mat concat_img;
    //     hconcat(rectifyImageL, rectifyImageR, concat_img);
    //     for (int i = 0; i < concat_img.rows; i += 50){
    //         line(concat_img, Point(0, i), Point(concat_img.cols, i), Scalar(0, 255, 0), 1, 8);
    //     }
    //
    //     namedWindow("concat_img", WINDOW_NORMAL);
    //     imshow("concat_img", concat_img);
    // }
    return true;
    }
    return false;
}

bool DepthCal::stereo_correction(const cv::cuda::GpuMat& input_img_l,
                                 const cv::cuda::GpuMat& input_img_r,
                                 cv::cuda::GpuMat& output_img_l,
                                 cv::cuda::GpuMat& output_img_r) {
    if (input_img_l.empty() || input_img_r.empty()) {
        return false;
    }

    cv::cuda::remap(
        input_img_l,
        output_img_l,
        cu_mapLx,
        cu_mapLy,
        INTER_LINEAR,
        BORDER_CONSTANT,
        Scalar(),
        stream_left_);
    cv::cuda::remap(
        input_img_r,
        output_img_r,
        cu_mapRx,
        cu_mapRy,
        INTER_LINEAR,
        BORDER_CONSTANT,
        Scalar(),
        stream_right_);
    stream_left_.waitForCompletion();
    stream_right_.waitForCompletion();
    return true;
}

void DepthCal::dispart_calculate(DataInThreads& data, const cv::Rect2f left_rect, const cv::Rect2f right_rect)
{
    if (left_rect.empty() || right_rect.empty()) {
        data.left_obj_x = 0.0f;
        data.left_obj_y = 0.0f;
        data.right_obj_x = 0.0f;
        data.right_obj_y = 0.0f;
        data.x = 0.0f;
        data.y = 0.0f;
        data.z = 0.0f;
        return;
    }

    // std::cout << left_rect.x << "," << left_rect.y << "," << left_rect.width << "," << left_rect.height << std::endl;
    // std::cout << right_rect.x << "," << right_rect.y << "," << right_rect.width << "," << right_rect.height << std::endl;

    data.left_obj_x = left_rect.x + left_rect.width / 2;
    data.left_obj_y = left_rect.y + left_rect.height / 2;
    data.right_obj_x = right_rect.x + right_rect.width / 2;
    data.right_obj_y = right_rect.y + right_rect.height / 2;

    const float disp = data.left_obj_x - data.right_obj_x;
    if (disp < 1e-6f)
    {
        std::cout << "[Warning] 视差为负，左右相机反了或出现误识别" << std::endl;
        data.x = 0.0f;
        data.y = 0.0f;
        data.z = 0.0f;
        return;
    }
    
    // std::cout << disp <<std::endl;
    // 5阶多项式拟合，补偿视差
    const float disp_corr =
        4.30154357e-12f * std::pow(disp, 5) - 9.10137786e-09f * std::pow(disp, 4) +
        6.87786261e-06f * std::pow(disp, 3) - 2.19596762e-03f * std::pow(disp, 2) +
        1.32122789e+00f * disp - 1.52493279e+01f;

    const float f_avg = static_cast<float>((intrinsics_L.fx + intrinsics_R.fx) / 2.0);
    const float z = f_avg * static_cast<float>(baseline) / disp_corr;
    const float x = (data.left_obj_x - static_cast<float>(intrinsics_L.cx)) * z /
                    static_cast<float>(intrinsics_L.fx);
    const float y = (static_cast<float>(intrinsics_L.cy) - data.left_obj_y) * z /
                    static_cast<float>(intrinsics_L.fy);
    data.x = x;
    data.y = 0.913545f * y + 0.406737f * z;
    data.z = -0.406737f * y + 0.913545f * z;
    float DisToOrigin = std::sqrt(x * x + y * y + z * z);
    // std::cout << DisToOrigin << std::endl;
}

/**
 * @brief 对图像进行立体匹配
 * @param input_img 输入左右相机图像
 * @param output_img 输出处理后的图像
 * @return 
 * @details 
*/
bool DepthCal::stereo_match(const Mat& input_img_l, const Mat& input_img_r,Mat& disparity_matrix,cv::Size& cropped_size){
    if(input_img_l.empty() || input_img_r.empty()) return 1;
    // 计算裁剪区域（左右各10%，上下各10%）
    const double crop_ratio = 0.2;
    const int original_width = input_img_l.cols;
    const int original_height = input_img_l.rows;
    const int new_width = static_cast<int>(original_width * (1 - crop_ratio));
    const int new_height = static_cast<int>(original_height * (1 - crop_ratio));
    const int x_start_l = (original_width - new_width) / 2;
    const int y_start_l = (original_height - new_height) / 2;
    const Rect roi_l(x_start_l, y_start_l, new_width, new_height);

    Mat cropped_left = input_img_l(roi_l).clone();

    // 处理右图的填充和裁剪
    Mat right_padded;
    int required_width = new_width;
    int required_height = new_height;

    if (input_img_r.cols < required_width || input_img_r.rows < required_height) {
        int top = 0, bottom = 0, left = 0, right_pad = 0;
        if (input_img_r.rows < required_height) {
            int pad = required_height - input_img_r.rows;
            top = pad / 2;
            bottom = pad - top;
        }
        if (input_img_r.cols < required_width) {
            int pad = required_width - input_img_r.cols;
            left = pad / 2;
            right_pad = pad - left;
        }
        cv::copyMakeBorder(input_img_r, right_padded, top, bottom, left, right_pad, cv::BORDER_CONSTANT, cv::Scalar(0));
    } else {
        right_padded = input_img_r;
    }

    int x_start_r = (right_padded.cols - required_width) / 2;
    int y_start_r = (right_padded.rows - required_height) / 2;
    Rect roi_r(x_start_r, y_start_r, required_width, required_height);
    Mat cropped_right = right_padded(roi_r).clone();

    cropped_size = cv::Size(new_width, new_height);

    Ptr<cv::StereoSGBM> sgbm = cv::StereoSGBM::create(mindisparity, ndisparities, blockSize);
    // disparity_matrix = Mat(imageWidth, imageHeight, CV_16SC1);
    // 设置相关参数，核心参数调节在.hpp中
    int P1 = 8 * img_channels * blockSize * blockSize;
	int P2 = 32 * img_channels * blockSize * blockSize;
	sgbm->setP1(P1);
	sgbm->setP2(P2);
	sgbm->setPreFilterCap(1);
	sgbm->setUniquenessRatio(10);
	sgbm->setSpeckleRange(0);
	sgbm->setSpeckleWindowSize(100);
	sgbm->setDisp12MaxDiff(-1);
	sgbm->setMode(cv::StereoSGBM::MODE_SGBM_3WAY);
    // 匹配计算视差，然后归一化进行显示
	sgbm->compute(cropped_left, cropped_right, disparity_matrix);
    // 使用WLS滤波器对视差图进行后处理
    // cv::Ptr<cv::ximgproc::DisparityWLSFilter> wls_filter = cv::ximgproc::createDisparityWLSFilter(sgbm);

    // 使用SGBM计算的右视差图
    cv::Mat disparity_right;
    sgbm->compute(cropped_right, cropped_left, disparity_right); // 计算右视差图

    // WLS滤波，过滤左视差图（disparity_matrix）并得到平滑结果
    cv::Mat filtered_disparity;
    // wls_filter->setLambda(8000);      // 设置lambda来控制平滑强度
    // wls_filter->setSigmaColor(1.5);   // 设置sigma来控制边缘保持
    // wls_filter->filter(disparity_matrix, cropped_left, filtered_disparity, disparity_right);

    // 归一化视差图
    cv::Mat disp8(filtered_disparity.rows, filtered_disparity.cols, CV_8UC1);
    cv::normalize(filtered_disparity, disp8, 0, 255, cv::NORM_MINMAX, CV_8UC1);

    // // 应用伪彩色映射
    // cv::applyColorMap(disp8, disp8, cv::COLORMAP_JET);

    // // 显示结果
    // cv::imshow("Filtered Disparity", disp8);

    return 1;
}
