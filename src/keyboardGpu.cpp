#include "keyboardGpu.hpp"

#include <iomanip>
#include <iostream>
#include <sstream>

namespace {

constexpr const char* kWindowLeftSrc = "left_src_gpu";
constexpr const char* kWindowRightSrc = "right_src_gpu";
constexpr const char* kWindowLeftCorr = "left_corr_gpu";
constexpr const char* kWindowRightCorr = "right_corr_gpu";
constexpr const char* kWindowCorrConcat = "corr_concat_gpu";
constexpr const char* kWindowLeftYolo = "left_yolo_gpu";
constexpr const char* kWindowRightYolo = "right_yolo_gpu";

}  // namespace

KeyboardGpu::KeyboardGpu(bool enable_src_window,
                         bool enable_corr_window,
                         bool enable_yolo_window,
                         std::filesystem::path capture_root)
    : enable_src_window_(enable_src_window),
      enable_corr_window_(enable_corr_window),
      enable_yolo_window_(enable_yolo_window),
      capture_root_(std::move(capture_root))
{
    if (!enable_src_window_ && !enable_corr_window_ && !enable_yolo_window_) {
        std::cout << "KeyboardGpu: 所有窗口已禁用，跳过初始化" << std::endl;
        return;
    }

    running_ = true;

    for (auto& frame : src_gpu_frames_) {
        frame.left.create(kImageHeight, kImageWidth, kImageType);
        frame.right.create(kImageHeight, kImageWidth, kImageType);
    }
    for (auto& frame : corr_gpu_frames_) {
        frame.left.create(kImageHeight, kImageWidth, kImageType);
        frame.right.create(kImageHeight, kImageWidth, kImageType);
    }
    for (auto& frame : yolo_gpu_frames_) {
        frame.left.create(kImageHeight, kImageWidth, kImageType);
        frame.right.create(kImageHeight, kImageWidth, kImageType);
    }

    ensureCaptureDirs();
    worker_thread_ = std::thread(&KeyboardGpu::workerLoop, this);
    keyboard_thread_ = std::thread(&KeyboardGpu::keyboardLoop, this);

    std::cout << "KeyboardGpu已启动:\n"
              << "  save_root: " << capture_root_ << "\n"
              << "  windows: src=" << enable_src_window_
              << " corr=" << enable_corr_window_
              << " yolo=" << enable_yolo_window_ << "\n"
              << "V:显示开关  P:保存下一帧  M:连续保存  N:停止连续保存\n";
}

KeyboardGpu::~KeyboardGpu()
{
    running_ = false;
    pending_cv_.notify_all();

    if (keyboard_thread_.joinable()) {
        keyboard_thread_.join();
    }
    if (worker_thread_.joinable()) {
        worker_thread_.join();
    }

    restoreTerminal();
    destroyWindows();
}

void KeyboardGpu::submitSrc(const cv::cuda::GpuMat& left_src,
                            const cv::cuda::GpuMat& right_src)
{
    if (!isStageEnabled(kSrcStage) ||
        !running_.load() || left_src.empty() || right_src.empty()) {
        return;
    }

    bool force_capture = false;
    uint64_t manual_generation = 0;
    if (!shouldSubmit(kSrcStage, force_capture, manual_generation)) {
        return;
    }

    {
        std::lock_guard<std::mutex> lock(pending_mutex_);
        const int target_index = selectTargetIndex(kSrcStage);
        SrcGpuFrame& target = src_gpu_frames_[target_index];
        left_src.copyTo(target.left);
        right_src.copyTo(target.right);
        target.sequence = ++next_sequences_[kSrcStage];
        target.manual_generation = manual_generation;
        target.auto_capture = auto_capture_.load(std::memory_order_relaxed);
        pending_indices_[kSrcStage] = target_index;
        last_submit_times_[kSrcStage] = std::chrono::steady_clock::now();
    }

    pending_cv_.notify_one();
}

void KeyboardGpu::submitCorr(const cv::cuda::GpuMat& left_corr,
                             const cv::cuda::GpuMat& right_corr)
{
    if (!isStageEnabled(kCorrStage) ||
        !running_.load() || left_corr.empty() || right_corr.empty()) {
        return;
    }

    bool force_capture = false;
    uint64_t manual_generation = 0;
    if (!shouldSubmit(kCorrStage, force_capture, manual_generation)) {
        return;
    }

    {
        std::lock_guard<std::mutex> lock(pending_mutex_);
        const int target_index = selectTargetIndex(kCorrStage);
        CorrGpuFrame& target = corr_gpu_frames_[target_index];
        left_corr.copyTo(target.left);
        right_corr.copyTo(target.right);
        target.sequence = ++next_sequences_[kCorrStage];
        target.manual_generation = manual_generation;
        target.auto_capture = auto_capture_.load(std::memory_order_relaxed);
        pending_indices_[kCorrStage] = target_index;
        last_submit_times_[kCorrStage] = std::chrono::steady_clock::now();
    }

    pending_cv_.notify_one();
}

void KeyboardGpu::submitYolo(const cv::cuda::GpuMat& left_corr,
                             const cv::cuda::GpuMat& right_corr,
                             const cv::Rect& left_rect,
                             const cv::Rect& right_rect,
                             const cv::Rect& left_crop_rect,
                             const cv::Rect& right_crop_rect)
{
    if (!isStageEnabled(kYoloStage) ||
        !running_.load() || left_corr.empty() || right_corr.empty()) {
        return;
    }

    bool force_capture = false;
    uint64_t manual_generation = 0;
    if (!shouldSubmit(kYoloStage, force_capture, manual_generation)) {
        return;
    }

    {
        std::lock_guard<std::mutex> lock(pending_mutex_);
        const int target_index = selectTargetIndex(kYoloStage);
        YoloGpuFrame& target = yolo_gpu_frames_[target_index];
        left_corr.copyTo(target.left);
        right_corr.copyTo(target.right);
        target.left_rect = left_rect;
        target.right_rect = right_rect;
        target.left_crop_rect = left_crop_rect;
        target.right_crop_rect = right_crop_rect;
        target.sequence = ++next_sequences_[kYoloStage];
        target.manual_generation = manual_generation;
        target.auto_capture = auto_capture_.load(std::memory_order_relaxed);
        pending_indices_[kYoloStage] = target_index;
        last_submit_times_[kYoloStage] = std::chrono::steady_clock::now();
    }

    pending_cv_.notify_one();
}

void KeyboardGpu::pollUi()
{
    if (!running_.load(std::memory_order_relaxed)) {
        return;
    }

    if (!display_enabled_.load(std::memory_order_relaxed)) {
        if (windows_created_) {
            destroyWindows();
        }
        return;
    }

    SrcCpuFrame src_frame;
    CorrCpuFrame corr_frame;
    YoloCpuFrame yolo_frame;
    bool src_ready = false;
    bool corr_ready = false;
    bool yolo_ready = false;
    {
        std::lock_guard<std::mutex> lock(display_mutex_);
        src_ready = src_display_ready_;
        corr_ready = corr_display_ready_;
        yolo_ready = yolo_display_ready_;
        if (src_ready) {
            src_frame = src_display_frame_;
        }
        if (corr_ready) {
            corr_frame = corr_display_frame_;
        }
        if (yolo_ready) {
            yolo_frame = yolo_display_frame_;
        }
    }

    if (!src_ready && !corr_ready && !yolo_ready) {
        return;
    }

    if (!windows_created_) {
        if (enable_src_window_) {
            cv::namedWindow(kWindowLeftSrc, cv::WINDOW_NORMAL);
            cv::namedWindow(kWindowRightSrc, cv::WINDOW_NORMAL);
        }
        if (enable_corr_window_) {
            cv::namedWindow(kWindowLeftCorr, cv::WINDOW_NORMAL);
            cv::namedWindow(kWindowRightCorr, cv::WINDOW_NORMAL);
            cv::namedWindow(kWindowCorrConcat, cv::WINDOW_NORMAL);
        }
        if (enable_yolo_window_) {
            cv::namedWindow(kWindowLeftYolo, cv::WINDOW_NORMAL);
            cv::namedWindow(kWindowRightYolo, cv::WINDOW_NORMAL);
        }
        windows_created_ = true;
    }

    if (enable_src_window_ && src_ready && !src_frame.left.empty() && !src_frame.right.empty()) {
        cv::imshow(kWindowLeftSrc, src_frame.left);
        cv::imshow(kWindowRightSrc, src_frame.right);
    }

    if (enable_corr_window_ && corr_ready && !corr_frame.left.empty() && !corr_frame.right.empty()) {
        cv::imshow(kWindowLeftCorr, corr_frame.left);
        cv::imshow(kWindowRightCorr, corr_frame.right);
        if (!corr_frame.concat.empty()) {
            cv::imshow(kWindowCorrConcat, corr_frame.concat);
        }
    }

    if (enable_yolo_window_ && yolo_ready && !yolo_frame.left.empty() && !yolo_frame.right.empty()) {
        cv::imshow(kWindowLeftYolo, yolo_frame.left);
        cv::imshow(kWindowRightYolo, yolo_frame.right);
    }

    cv::waitKey(1);
}

void KeyboardGpu::keyboardLoop()
{
    setupTerminal();

    while (running_.load()) {
        char c = 0;
        if (read(STDIN_FILENO, &c, 1) > 0) {
            switch (c) {
                case 'v':
                case 'V':
                    display_enabled_.store(!display_enabled_.load());
                    std::cout << (display_enabled_.load() ? "显示已开启" : "显示已关闭")
                              << std::endl;
                    break;
                case 'p':
                case 'P':
                    manual_capture_generation_.fetch_add(1, std::memory_order_relaxed);
                    std::cout << "将在三个阶段各保存下一帧" << std::endl;
                    break;
                case 'm':
                case 'M':
                    auto_capture_.store(true, std::memory_order_relaxed);
                    std::cout << "连续保存已开启" << std::endl;
                    break;
                case 'n':
                case 'N':
                    auto_capture_.store(false, std::memory_order_relaxed);
                    std::cout << "连续保存已关闭" << std::endl;
                    break;
                default:
                    break;
            }
        }

        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
}

void KeyboardGpu::workerLoop()
{
    while (running_.load()) {
        StageKind stage = kSrcStage;
        int index = -1;
        {
            std::unique_lock<std::mutex> lock(pending_mutex_);
            pending_cv_.wait(lock, [this] {
                return !running_.load() || hasPendingWorkLocked();
            });
            if (!running_.load()) {
                return;
            }
            if (!claimPendingStageLocked(stage, index)) {
                continue;
            }
        }

        if (stage == kSrcStage) {
            processSrcFrame(index);
        } else if (stage == kCorrStage) {
            processCorrFrame(index);
        } else {
            processYoloFrame(index);
        }

        {
            std::lock_guard<std::mutex> lock(pending_mutex_);
            active_indices_[stage] = -1;
        }
    }
}

void KeyboardGpu::setupTerminal()
{
    if (terminal_configured_) {
        return;
    }

    if (tcgetattr(STDIN_FILENO, &original_termios_) != 0) {
        return;
    }

    const int current_flags = fcntl(STDIN_FILENO, F_GETFL, 0);
    if (current_flags < 0) {
        return;
    }

    struct termios raw_termios = original_termios_;
    raw_termios.c_lflag &= ~(ICANON | ECHO);
    if (tcsetattr(STDIN_FILENO, TCSANOW, &raw_termios) != 0) {
        return;
    }

    if (fcntl(STDIN_FILENO, F_SETFL, current_flags | O_NONBLOCK) != 0) {
        tcsetattr(STDIN_FILENO, TCSANOW, &original_termios_);
        return;
    }

    original_stdin_flags_ = current_flags;
    terminal_configured_ = true;
}

void KeyboardGpu::restoreTerminal()
{
    if (!terminal_configured_) {
        return;
    }

    tcsetattr(STDIN_FILENO, TCSANOW, &original_termios_);
    fcntl(STDIN_FILENO, F_SETFL, original_stdin_flags_);
    terminal_configured_ = false;
}

void KeyboardGpu::ensureCaptureDirs()
{
    if (capture_dirs_ready_) {
        return;
    }

    if (enable_src_window_) {
        std::filesystem::create_directories(capture_root_ / "left_src");
        std::filesystem::create_directories(capture_root_ / "right_src");
    }
    if (enable_corr_window_) {
        std::filesystem::create_directories(capture_root_ / "left_corr");
        std::filesystem::create_directories(capture_root_ / "right_corr");
    }
    if (enable_yolo_window_) {
        std::filesystem::create_directories(capture_root_ / "left_yolo");
        std::filesystem::create_directories(capture_root_ / "right_yolo");
    }
    capture_dirs_ready_ = true;
}

void KeyboardGpu::destroyWindows()
{
    if (!windows_created_) {
        return;
    }

    if (enable_src_window_) {
        cv::destroyWindow(kWindowLeftSrc);
        cv::destroyWindow(kWindowRightSrc);
    }
    if (enable_corr_window_) {
        cv::destroyWindow(kWindowLeftCorr);
        cv::destroyWindow(kWindowRightCorr);
        cv::destroyWindow(kWindowCorrConcat);
    }
    if (enable_yolo_window_) {
        cv::destroyWindow(kWindowLeftYolo);
        cv::destroyWindow(kWindowRightYolo);
    }
    windows_created_ = false;
}

bool KeyboardGpu::shouldSubmit(StageKind stage, bool& force_capture, uint64_t& manual_generation)
{
    manual_generation = 0;
    force_capture = false;

    const bool display_enabled = display_enabled_.load(std::memory_order_relaxed);
    const bool auto_capture = auto_capture_.load(std::memory_order_relaxed);
    const uint64_t current_manual_generation =
        manual_capture_generation_.load(std::memory_order_relaxed);
    const auto now = std::chrono::steady_clock::now();

    std::lock_guard<std::mutex> lock(pending_mutex_);
    const bool manual_pending = current_manual_generation > last_manual_enqueued_[stage];
    force_capture = auto_capture || manual_pending;
    const bool stage_window_enabled = isStageEnabled(stage);
    if (!(display_enabled && stage_window_enabled) && !force_capture) {
        return false;
    }

    if (!force_capture &&
        last_submit_times_[stage].time_since_epoch().count() != 0 &&
        now - last_submit_times_[stage] < min_submit_interval_) {
        return false;
    }

    if (manual_pending) {
        manual_generation = current_manual_generation;
        last_manual_enqueued_[stage] = current_manual_generation;
    }
    return true;
}

int KeyboardGpu::selectTargetIndex(StageKind stage) const
{
    if (active_indices_[stage] == 0) {
        return 1;
    }
    if (active_indices_[stage] == 1) {
        return 0;
    }
    if (pending_indices_[stage] == 0) {
        return 1;
    }
    return 0;
}

bool KeyboardGpu::hasPendingWorkLocked() const
{
    for (int index : pending_indices_) {
        if (index != -1) {
            return true;
        }
    }
    return false;
}

bool KeyboardGpu::claimPendingStageLocked(StageKind& stage, int& index)
{
    for (int stage_idx = 0; stage_idx < kStageCount; ++stage_idx) {
        if (pending_indices_[stage_idx] == -1) {
            continue;
        }

        stage = static_cast<StageKind>(stage_idx);
        index = pending_indices_[stage_idx];
        active_indices_[stage_idx] = index;
        pending_indices_[stage_idx] = -1;
        return true;
    }
    return false;
}

void KeyboardGpu::processSrcFrame(int index)
{
    SrcGpuFrame& src = src_gpu_frames_[index];
    SrcCpuFrame frame;
    src.left.download(frame.left);
    src.right.download(frame.right);
    frame.sequence = src.sequence;

    if (src.auto_capture || src.manual_generation != 0) {
        saveSrcFrame(frame);
    }

    {
        std::lock_guard<std::mutex> lock(display_mutex_);
        src_display_frame_ = frame;
        src_display_ready_ = true;
    }
}

void KeyboardGpu::processCorrFrame(int index)
{
    CorrGpuFrame& src = corr_gpu_frames_[index];
    CorrCpuFrame frame;
    src.left.download(frame.left);
    src.right.download(frame.right);
    buildCorrConcat(frame.left, frame.right, frame.concat);
    frame.sequence = src.sequence;

    if (src.auto_capture || src.manual_generation != 0) {
        saveCorrFrame(frame);
    }

    {
        std::lock_guard<std::mutex> lock(display_mutex_);
        corr_display_frame_ = frame;
        corr_display_ready_ = true;
    }
}

void KeyboardGpu::processYoloFrame(int index)
{
    YoloGpuFrame& src = yolo_gpu_frames_[index];
    cv::Mat left_corr;
    cv::Mat right_corr;
    YoloCpuFrame frame;
    src.left.download(left_corr);
    src.right.download(right_corr);
    drawYoloOverlay(left_corr, src.left_rect, src.left_crop_rect, frame.left);
    drawYoloOverlay(right_corr, src.right_rect, src.right_crop_rect, frame.right);
    frame.sequence = src.sequence;

    if (src.auto_capture || src.manual_generation != 0) {
        saveYoloFrame(frame);
    }

    {
        std::lock_guard<std::mutex> lock(display_mutex_);
        yolo_display_frame_ = frame;
        yolo_display_ready_ = true;
    }
}

void KeyboardGpu::saveSrcFrame(const SrcCpuFrame& frame)
{
    ensureCaptureDirs();
    const std::string stem = buildCaptureStem(frame.sequence);
    const auto left_path = capture_root_ / "left_src" / (stem + ".png");
    const auto right_path = capture_root_ / "right_src" / (stem + ".png");
    const bool left_ok = cv::imwrite(left_path.string(), frame.left);
    const bool right_ok = cv::imwrite(right_path.string(), frame.right);
    std::cout << "已保存原图: left=" << left_ok << " " << left_path
              << " right=" << right_ok << " " << right_path << std::endl;
}

void KeyboardGpu::saveCorrFrame(const CorrCpuFrame& frame)
{
    ensureCaptureDirs();
    const std::string stem = buildCaptureStem(frame.sequence);
    const auto left_path = capture_root_ / "left_corr" / (stem + ".png");
    const auto right_path = capture_root_ / "right_corr" / (stem + ".png");
    const bool left_ok = cv::imwrite(left_path.string(), frame.left);
    const bool right_ok = cv::imwrite(right_path.string(), frame.right);
    std::cout << "已保存校正图: left=" << left_ok << " " << left_path
              << " right=" << right_ok << " " << right_path << std::endl;
}

void KeyboardGpu::saveYoloFrame(const YoloCpuFrame& frame)
{
    ensureCaptureDirs();
    const std::string stem = buildCaptureStem(frame.sequence);
    const auto left_path = capture_root_ / "left_yolo" / (stem + ".png");
    const auto right_path = capture_root_ / "right_yolo" / (stem + ".png");
    const bool left_ok = cv::imwrite(left_path.string(), frame.left);
    const bool right_ok = cv::imwrite(right_path.string(), frame.right);
    std::cout << "已保存YOLO绘制图: left=" << left_ok << " " << left_path
              << " right=" << right_ok << " " << right_path << std::endl;
}

void KeyboardGpu::drawYoloOverlay(const cv::Mat& src,
                                  const cv::Rect& detect_rect,
                                  const cv::Rect& crop_rect,
                                  cv::Mat& dst) const
{
    if (src.empty()) {
        dst.release();
        return;
    }

    src.copyTo(dst);
    if (!detect_rect.empty()) {
        cv::rectangle(dst, detect_rect, cv::Scalar(0, 0, 255), 2);
    }
    if (!crop_rect.empty()) {
        cv::rectangle(dst, crop_rect, cv::Scalar(0, 255, 255), 2);
    }
}

void KeyboardGpu::buildCorrConcat(const cv::Mat& left,
                                  const cv::Mat& right,
                                  cv::Mat& concat) const
{
    if (left.empty() || right.empty()) {
        concat.release();
        return;
    }

    cv::hconcat(left, right, concat);
    for (int i = 0; i < concat.rows; i += 50) {
        cv::line(
            concat,
            cv::Point(0, i),
            cv::Point(concat.cols, i),
            cv::Scalar(0, 255, 0),
            1,
            8);
    }
}

std::string KeyboardGpu::buildCaptureStem(uint64_t sequence) const
{
    const auto now = std::chrono::system_clock::now();
    const auto tt = std::chrono::system_clock::to_time_t(now);
    const auto micros = std::chrono::duration_cast<std::chrono::microseconds>(
                            now.time_since_epoch())
                            .count() %
                        1000000;

    std::tm local_tm{};
    localtime_r(&tt, &local_tm);

    std::ostringstream oss;
    oss << std::put_time(&local_tm, "%Y%m%d_%H%M%S") << "_"
        << std::setw(6) << std::setfill('0') << micros
        << "_seq" << sequence;
    return oss.str();
}

bool KeyboardGpu::isStageEnabled(StageKind stage) const
{
    return (stage == kSrcStage && enable_src_window_) ||
           (stage == kCorrStage && enable_corr_window_) ||
           (stage == kYoloStage && enable_yolo_window_);
}
