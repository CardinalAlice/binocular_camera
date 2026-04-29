#ifndef BINOCULAR_CAMERA_KEYBOARDGPU_HPP
#define BINOCULAR_CAMERA_KEYBOARDGPU_HPP

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <ctime>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>

#include <fcntl.h>
#include <opencv2/core/cuda.hpp>
#include <opencv2/opencv.hpp>
#include <termios.h>
#include <unistd.h>

class KeyboardGpu
{
public:
    KeyboardGpu(bool enable_src_window,
                bool enable_corr_window,
                bool enable_yolo_window,
                std::filesystem::path capture_root);
    ~KeyboardGpu();

    void submitSrc(const cv::cuda::GpuMat& left_src,
                   const cv::cuda::GpuMat& right_src);
    void submitCorr(const cv::cuda::GpuMat& left_corr,
                    const cv::cuda::GpuMat& right_corr);
    void submitYolo(const cv::cuda::GpuMat& left_corr,
                    const cv::cuda::GpuMat& right_corr,
                    const cv::Rect& left_rect,
                    const cv::Rect& right_rect,
                    const cv::Rect& left_crop_rect,
                    const cv::Rect& right_crop_rect);
    void pollUi();

private:
    enum StageKind {
        kSrcStage = 0,
        kCorrStage = 1,
        kYoloStage = 2,
        kStageCount = 3
    };

    struct SrcGpuFrame {
        cv::cuda::GpuMat left;
        cv::cuda::GpuMat right;
        uint64_t sequence = 0;
        uint64_t manual_generation = 0;
        bool auto_capture = false;
    };

    struct CorrGpuFrame {
        cv::cuda::GpuMat left;
        cv::cuda::GpuMat right;
        uint64_t sequence = 0;
        uint64_t manual_generation = 0;
        bool auto_capture = false;
    };

    struct YoloGpuFrame {
        cv::cuda::GpuMat left;
        cv::cuda::GpuMat right;
        cv::Rect left_rect;
        cv::Rect right_rect;
        cv::Rect left_crop_rect;
        cv::Rect right_crop_rect;
        uint64_t sequence = 0;
        uint64_t manual_generation = 0;
        bool auto_capture = false;
    };

    struct SrcCpuFrame {
        cv::Mat left;
        cv::Mat right;
        uint64_t sequence = 0;
    };

    struct CorrCpuFrame {
        cv::Mat left;
        cv::Mat right;
        cv::Mat concat;
        uint64_t sequence = 0;
    };

    struct YoloCpuFrame {
        cv::Mat left;
        cv::Mat right;
        uint64_t sequence = 0;
    };

    void keyboardLoop();
    void workerLoop();
    void setupTerminal();
    void restoreTerminal();
    void ensureCaptureDirs();
    void destroyWindows();

    bool shouldSubmit(StageKind stage, bool& force_capture, uint64_t& manual_generation);
    int selectTargetIndex(StageKind stage) const;
    bool hasPendingWorkLocked() const;
    bool claimPendingStageLocked(StageKind& stage, int& index);

    void processSrcFrame(int index);
    void processCorrFrame(int index);
    void processYoloFrame(int index);

    void saveSrcFrame(const SrcCpuFrame& frame);
    void saveCorrFrame(const CorrCpuFrame& frame);
    void saveYoloFrame(const YoloCpuFrame& frame);

    void drawYoloOverlay(const cv::Mat& src,
                         const cv::Rect& detect_rect,
                         const cv::Rect& crop_rect,
                         cv::Mat& dst) const;
    void buildCorrConcat(const cv::Mat& left,
                         const cv::Mat& right,
                         cv::Mat& concat) const;
    std::string buildCaptureStem(uint64_t sequence) const;
    bool isStageEnabled(StageKind stage) const;

    static constexpr int kImageWidth = 1920;
    static constexpr int kImageHeight = 1200;
    static constexpr int kImageType = CV_8UC3;

    bool enable_src_window_ = false;
    bool enable_corr_window_ = false;
    bool enable_yolo_window_ = false;
    std::atomic<bool> running_{false};
    std::atomic<bool> display_enabled_{true};
    std::atomic<bool> auto_capture_{false};
    std::atomic<uint64_t> manual_capture_generation_{0};

    std::thread keyboard_thread_;
    std::thread worker_thread_;

    mutable std::mutex pending_mutex_;
    std::condition_variable pending_cv_;
    std::array<int, kStageCount> pending_indices_{{-1, -1, -1}};
    std::array<int, kStageCount> active_indices_{{-1, -1, -1}};
    std::array<uint64_t, kStageCount> next_sequences_{{0, 0, 0}};
    std::array<uint64_t, kStageCount> last_manual_enqueued_{{0, 0, 0}};
    std::array<std::chrono::steady_clock::time_point, kStageCount> last_submit_times_{};
    const std::chrono::milliseconds min_submit_interval_{100};

    SrcGpuFrame src_gpu_frames_[2];
    CorrGpuFrame corr_gpu_frames_[2];
    YoloGpuFrame yolo_gpu_frames_[2];

    std::mutex display_mutex_;
    SrcCpuFrame src_display_frame_;
    CorrCpuFrame corr_display_frame_;
    YoloCpuFrame yolo_display_frame_;
    bool src_display_ready_ = false;
    bool corr_display_ready_ = false;
    bool yolo_display_ready_ = false;
    bool windows_created_ = false;

    std::filesystem::path capture_root_;
    bool capture_dirs_ready_ = false;

    bool terminal_configured_ = false;
    struct termios original_termios_{};
    int original_stdin_flags_ = -1;
};

#endif
