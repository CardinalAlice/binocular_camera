#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>

#include <opencv2/opencv.hpp>
#include <opencv2/core/cuda.hpp>

#include "ffs_engine.hpp"
#include "yolo.hpp"

int main(int argc, char** argv) {
    const std::string left_path =
        argc > 1 ? argv[1]
                 : "/media/pswaction/Action/CameraCode/binocular_camera/data/left_corr/"
                   "2026-3-19-18-56-29-290482.png";
    const std::string right_path =
        argc > 2 ? argv[2]
                 : "/media/pswaction/Action/CameraCode/binocular_camera/data/right_corr/"
                   "2026-3-19-18-56-29-290482.png";
    const std::string dump_prefix = argc > 3 ? argv[3] : "/tmp/ffs_roi_20261220";

    const std::string yolo_engine =
        "/media/pswaction/Action/CameraCode/binocular_camera/modejson/v11s_2617_fp16.engine";
    const std::string ffs_engine =
        "/media/pswaction/Action/CameraCode/binocular_camera/modejson/"
        "ffs_416_d320_i1_raw_rgb_fp16.engine";

    cv::Mat left = cv::imread(left_path, cv::IMREAD_COLOR);
    cv::Mat right = cv::imread(right_path, cv::IMREAD_COLOR);
    if (left.empty() || right.empty()) {
        std::cerr << "failed to read image pair\n";
        return 1;
    }
    cv::cuda::GpuMat gl;
    cv::cuda::GpuMat gr;
    gl.upload(left);
    gr.upload(right);

    YOLO yolo(yolo_engine);
    cv::Rect left_rect;
    cv::Rect right_rect;
    yolo.test(gl, left_rect);
    yolo.test(gr, right_rect);
    std::cout << "left_rect=(" << left_rect.x << "," << left_rect.y << ","
              << left_rect.width << "," << left_rect.height << ") "
              << "right_rect=(" << right_rect.x << "," << right_rect.y << ","
              << right_rect.width << "," << right_rect.height << ")" << std::endl;

    if (left_rect.empty() || right_rect.empty()) {
        const int w = 120;
        const int h = 120;
        const int cx = left.cols / 2;
        const int cy = left.rows / 2;
        left_rect = cv::Rect(cx - w / 2, cy - h / 2, w, h);
        right_rect = cv::Rect(left_rect.x - 300, left_rect.y, w, h);
        std::cout << "[info] no detection, synthetic bbox used\n";
    }

    FFSStereo ffs(ffs_engine);
    ffs.warmup(20);

    float disp = 0.0f;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = ffs.computeDisparityAtBall(gl, gr, left_rect, right_rect, disp);
    const auto t1 = std::chrono::steady_clock::now();
    const double ms =
        std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(t1 - t0).count();
    const float cx_left = left_rect.x + left_rect.width * 0.5f;
    const float cy_left = left_rect.y + left_rect.height * 0.5f;
    const float cx_right = right_rect.x + right_rect.width * 0.5f;
    const float rough = cx_left - cx_right;
    std::cout << "rough_disp=" << rough << " ffs_disp=" << (ok ? disp : -1.0f)
              << " ok=" << ok << " time=" << ms << " ms" << std::endl;

    const int left_u = FFSStereo::kRoiWidth / 2 + FFSStereo::kResidualBias / 2;
    const int right_u = FFSStereo::kRoiWidth / 2 - FFSStereo::kResidualBias / 2;
    const int lx = std::clamp(static_cast<int>(std::lround(cx_left)) - left_u,
                              0, gl.cols - FFSStereo::kRoiWidth);
    const int ly = std::clamp(static_cast<int>(std::lround(cy_left)) - FFSStereo::kRoiHeight / 2,
                              0, gl.rows - FFSStereo::kRoiHeight);
    const int rx = std::clamp(static_cast<int>(std::lround(cx_right)) - right_u,
                              0, gr.cols - FFSStereo::kRoiWidth);

    cv::imwrite(dump_prefix + "_left.png",
                left(cv::Rect(lx, ly, FFSStereo::kRoiWidth, FFSStereo::kRoiHeight)).clone());
    cv::imwrite(dump_prefix + "_right.png",
                right(cv::Rect(rx, ly, FFSStereo::kRoiWidth, FFSStereo::kRoiHeight)).clone());

    cv::Rect ball_in_roi(left_rect.x - lx, left_rect.y - ly,
                         left_rect.width, left_rect.height);
    ball_in_roi &= cv::Rect(0, 0, FFSStereo::kRoiWidth, FFSStereo::kRoiHeight);

    std::ofstream meta(dump_prefix + "_meta.txt");
    meta << "origin_delta " << (lx - rx) << "\n";
    meta << "bbox " << ball_in_roi.x << " " << ball_in_roi.y << " "
         << ball_in_roi.width << " " << ball_in_roi.height << "\n";
    meta << "ffs_disp " << (ok ? disp : -1.0f) << "\n";
    std::cout << "dumped ROIs to " << dump_prefix << "_{left,right}.png, meta="
              << dump_prefix << "_meta.txt" << std::endl;
    return ok ? 0 : 2;
}
