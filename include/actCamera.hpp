#ifndef ACT_CAMERA_HPP
#define ACT_CAMERA_HPP

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <fstream>
#include <iostream>
#include "CameraApi.h"
#include <librealsense2/rs.hpp>
#include <opencv4/opencv2/opencv.hpp>
#include <thread>
#include <tuple>
#include <vector>
#include <functional>
#include <frecord.hpp>
#include <cmath>
#include <algorithm>


#define CAMERA_NUM  2    // 摄像头数量
#define CAMERA_RECORD   // 摄像头录像

#define IMAGE_WIDTH 	640
#define IMAGE_HEIGHT 	480
#define DEPTH_WIDTH 	640
#define DEPTH_HEIGHT 	480

#define LOAD "home/pswaction"

using namespace std;
using namespace cv;

class MindVision
{
public:
    MindVision();
    ~MindVision();
    void camera_init();
    void frame_update();
	void get_time(int camera_number);
    inline Mat get_frame_l()const{return rgb_frame[1].clone();}
    inline Mat get_frame_r()const{return rgb_frame[0].clone();}
    inline CameraHandle get_hcamera()const{return hCamera[0];}
    void print_fps_callback(CameraHandle* hCamera);
    int set_gain(int cam_id, int r, int g, int b) {
        cout << "相机" << cam_id << "设置成功！" << endl;
        return CameraSetGain(hCamera[cam_id], r, g, b);
    }
	void disableCapture();
	void startSoftTrigger();

	void cameraSetAnalogGain(int camera_idx, float gain);
	bool autoAdjustCameraGain(float target_brightness = 128.0f,
							float gain_min = 1.0f,
							float gain_max = 8.0f);

	uint64_t                timestamps[CAMERA_NUM];         // 左右相机时间戳
	uint64_t				triggerTimestamps[CAMERA_NUM];
	uint64_t                frameTimestamps[CAMERA_NUM];
	uint64_t				timestampTrans[CAMERA_NUM];
	int                     fps_count=0;
	inline static  std::once_flag	captureStartFlag;
    std::mutex              triggerDoneMtx;
    std::condition_variable triggerDoneCv;
    bool                    triggerSignal = false;

	cv::cuda::GpuMat frameGpu_L, frameGpu_R;

private:
    unsigned char*          g_pRgbBuffer[CAMERA_NUM];       // 处理后数据缓存区
    int                     iCameraCounts = CAMERA_NUM;	    // 设备个数
    int                     iStatus;			            // 函数执行返回状态值
    tSdkCameraDevInfo       tCameraEnumList[CAMERA_NUM];	// 设备列表数组
    CameraHandle            hCamera[CAMERA_NUM];	        // 相机的句柄指针
    tSdkCameraCapbility     tCapability[CAMERA_NUM];      	// 设备描述信息
    tSdkFrameHead           sFrameInfo[CAMERA_NUM];			// 图像的帧头信息，包括长宽、曝光时间等
    BYTE*			        pbyBuffer[CAMERA_NUM];			// 指向原始图像的指针
    Mat                     rgb_frame[CAMERA_NUM];          // 转换到Mat格式的图像
	float                   GainMin = 1.0f;                  //相机最小增益
	float                   GainMax = 8.0f;                //相机最大增益
	float                   TargetBrightness = 36.0f;      //期望亮度

	std::mutex				mtx;
	std::condition_variable	cv;
	std::condition_variable	cv_init;
	bool					syncSignal = false;
	int						arrivedThread = 0;
	uint32_t				cycleBatch = 0;
	std::chrono::steady_clock::time_point cycleStartTime;
	int						syncTimeReadyCnt = 0;
    int                     triggeredCameraCount_ = 0;

	// Recorder recorder4;
    cv::TickMeter tk;
    vector<int> total_frame, capture_frame, lost_frame;

    void print_info(tSdkCameraCapbility* tCapability);
	void syncInitTimestamps();
	void resetCamTimestamp(int camIndex);
	void camTriggerFunc(int camIndex);
	std::vector<std::thread> captureThread;

	std::atomic<bool> isCapturing{false};
};

#endif
