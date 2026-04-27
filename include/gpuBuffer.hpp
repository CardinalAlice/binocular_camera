#ifndef BINOCULAR_CAMERA_GPUBUFFER_HPP
#define BINOCULAR_CAMERA_GPUBUFFER_HPP

#include <array>
#include <mutex>
#include <opencv2/core/cuda.hpp>

class gpuBuffer {
public:
    struct ImageGroup {
        cv::cuda::GpuMat left_src;
        cv::cuda::GpuMat right_src;
        cv::cuda::GpuMat left_corr;
        cv::cuda::GpuMat right_corr;
    };

    gpuBuffer();
    ~gpuBuffer();

    int acquireSlot();
    void releaseSlot(int slot_index);
    ImageGroup& getGroup(int slot_index);

    static constexpr int kGroupCount = 15;
    static constexpr int kImageWidth = 1920;
    static constexpr int kImageHeight = 1200;
    static constexpr int kImageType = CV_8UC3;

private:
    std::array<ImageGroup, kGroupCount> groups_;
    std::array<bool, kGroupCount> in_use_{};
    std::mutex mutex_;
};

#endif //BINOCULAR_CAMERA_GPUBUFFER_HPP
