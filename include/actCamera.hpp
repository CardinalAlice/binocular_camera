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
	uint64_t                frameTimestamps[CAMERA_NUM];
	uint64_t				timestampTrans[CAMERA_NUM];
	int                     fps_count=0;
	inline  static  std::once_flag	captureStartFlag;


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
	int						syncTimeReadyCnt = 0;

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

typedef struct
{
	double xMin;
	double xMax;

	double yMin;
	double yMax;

	double zMin;
	double zMax;

} ObjectROI;

/// @brief 
class ActL515
{
public:
	ActL515();
	ActL515(const ActL515&) = delete;
	ActL515 operator=(const ActL515&) = delete;
	~ActL515();

	void Init(void);												//初始化
	void Update(void);												//更新图像
	inline cv::Mat GetSrcImage(void)const{return srcImage;}				//获得彩色源图像												
	inline cv::Mat GetDepthImage(void)const{return depthImage;}			//获得深度图像
	inline uint16_t* GetData(void)const{return data;}
	void GetCameraParam(rs2_intrinsics& _color_intrin, rs2_intrinsics& _depth_intrin, rs2_extrinsics& _depth2color_extrin, 
						rs2_extrinsics& _color2depth_extrin, uint16_t* _data);
	void release(void);

	std::tuple<uint8_t, uint8_t, uint8_t> GetColorTexture(rs2::video_frame texture, rs2::texture_coordinate Texture_XY);
	
	char cameraFlag = false;
	//深度误差补偿参数，error = A*dis**2 + B*dis + C
	float corrcetA_1 = 0.00955916;
	float corrcetB_1 = -0.00675201;  
	float corrcetC_1 = 0.00731094;
	float corrcetA_2 = 0.02038193;
	float corrcetB_2 = -0.02376775;
	float corrcetC_2 = 0.01914176;
    
	// 添加获取去畸变映射表的方法
	void GetUndistortMaps(cv::Mat& map1, cv::Mat& map2, cv::Size size = cv::Size(640, 480)) {
		// 使用实际的相机内参
		cv::Mat K = (cv::Mat_<double>(3, 3) << 
			color_intrin.fx, 0, color_intrin.ppx,
			0, color_intrin.fy, color_intrin.ppy,
			0, 0, 1);
		
		// 使用实际的畸变系数
		cv::Mat D = (cv::Mat_<double>(5, 1) << 
			color_intrin.coeffs[0], 
			color_intrin.coeffs[1], 
			color_intrin.coeffs[2], 
			color_intrin.coeffs[3], 
			color_intrin.coeffs[4]);
			
		cv::initUndistortRectifyMap(K, D, cv::Mat(), K, size, CV_16SC2, map1, map2);
	}

	//截图
	int picNum = 45;			//截图的起始数
	string picName;				//设置截图名字
	uint16_t* data;

private:
	rs2::context ctx;
	size_t device_count;	
	rs2_intrinsics color_intrin;			//颜色相机内参
	rs2_intrinsics depth_intrin;			//深度相机内参
	rs2_extrinsics depth2color_extrin;		//深度向颜色外参
	rs2_extrinsics color2depth_extrin;
	// rs2::pointcloud  rs2Cloud;				//深度图计算得到的点云 RS2指realsense2系列相机
	// rs2::points      rs2Points;				//点云格式的点
	rs2::align       	align;					//对齐图像
	rs2::pipeline    pipe;					//数据传输管道
	rs2::config      cfg;					//初始化
	rs2::frameset    frameSet;				//帧设置
	cv::Mat 		srcImage;				//源图片，彩色图片source image
	cv::Mat         depthImage;				//深度图


	rs2::temporal_filter tem_filter;		//时间过滤器
	rs2::spatial_filter spat_filter;		//
};



// 定时器类
class Timer {
private:
    std::thread thread_;
    bool is_running_ = false;
    std::chrono::milliseconds interval_; // 定时间隔（毫秒）
    std::function<void()> callback_;     // 定时回调函数

    // 线程执行函数
    void run() {
        while (is_running_) {
            // 等待指定间隔
            std::this_thread::sleep_for(interval_);
            // 执行回调
            if (is_running_) { // 防止线程退出时触发
                callback_();
            }
        }
    }

public:
    // 构造函数：传入间隔（毫秒）和回调函数
    Timer(std::chrono::milliseconds interval, std::function<void()> callback)
        : interval_(interval), callback_(std::move(callback)) {}

    // 启动定时器
    void start() {
        if (!is_running_) {
            is_running_ = true;
            thread_ = std::thread(&Timer::run, this);
        }
    }

    // 停止定时器
    void stop() {
        if (is_running_) {
            is_running_ = false;
            if (thread_.joinable()) {
                thread_.join(); // 等待线程结束
            }
        }
    }

    // 析构函数：确保停止定时器
    ~Timer() {
        stop();
    }
};


#endif