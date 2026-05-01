#include "actCamera.hpp"
#include "ticktock.h"

MindVision::MindVision():iStatus(-1)
// ,recorder4("采集帧率")
{
    total_frame = vector(CAMERA_NUM, 0);
    capture_frame = vector(CAMERA_NUM, 0);
    lost_frame = vector(CAMERA_NUM, 0);
    camera_init();
	autoAdjustCameraGain(TargetBrightness, GainMin, GainMax);
}

MindVision::~MindVision(){
    for(int i = 0; i < CAMERA_NUM; i++){
		for (auto& t : captureThread) {
			if (t.joinable()) {
				t.join();
			}
		}
    	// 关闭相机
        CameraUnInit(hCamera[i]);
        // 注意，现反初始化后再free
        free(g_pRgbBuffer[i]);
    }
}

/**
 * @brief 初始化相机以及参数调整
 * @param 
 * @return 
 * @details 
*/
void MindVision::camera_init(){
    // 初始化SDK并检查返回状态
    int sdk_status = CameraSdkInit(1);
    if (sdk_status != CAMERA_STATUS_SUCCESS) {
        cout << "SDK 初始化失败，状态码：" << sdk_status << endl;
        return;
    }
    
    // 枚举设备，并建立设备列表
    iStatus = CameraEnumerateDevice(tCameraEnumList, &iCameraCounts);
	if (std::string(tCameraEnumList[0].acSn) != "044152120172") {
        tCameraEnumList[2] = tCameraEnumList[0];
		tCameraEnumList[0] = tCameraEnumList[1];
		tCameraEnumList[1] = tCameraEnumList[2];
	}
    std::cout << tCameraEnumList[0].acSn << std::endl;
    std::cout << tCameraEnumList[1].acSn << std::endl;
    cout << "摄像头连接数量: " << iCameraCounts << endl;
    
    // 没有连接设备
    if (iCameraCounts == 0) {
        cout << "摄像头未连接" << endl;
        return;
    }
    
    // 初始化每个相机
    for (int i = 0; i < iCameraCounts; i++) {
        iStatus = CameraInit(&tCameraEnumList[i], -1, -1, &hCamera[i]);
        if (iStatus != CAMERA_STATUS_SUCCESS) {
            cout << "摄像头初始化失败，状态码：" << iStatus << endl;
            return;
        }

        // 获取相机的特性
        CameraGetCapability(hCamera[i], &tCapability[i]);

        // 手动分配图像内存
        g_pRgbBuffer[i] = (unsigned char*)malloc(tCapability[i].sResolutionRange.iHeightMax * tCapability[i].sResolutionRange.iWidthMax * 3);
        if (g_pRgbBuffer[i] == nullptr) {
            cout << "内存分配失败" << endl;
            return;
        }

        // 让SDK进入工作模式
        CameraPlay(hCamera[i]);
        cout<<"SDK工作"<<endl;

        // 设置相机图像格式
        if (tCapability[i].sIspCapacity.bMonoSensor) {
            CameraSetIspOutFormat(hCamera[i], CAMERA_MEDIA_TYPE_MONO8);
        } else {
            CameraSetIspOutFormat(hCamera[i], CAMERA_MEDIA_TYPE_BGR8);
        }

        // 设置自动曝光模式
        int mode = false;
        CameraSetAeState(hCamera[i], false);
        CameraGetAeState(hCamera[i], &mode);
        cout << "自动曝光模式: " << mode << endl;

    	//设置自动白平衡
    	// CameraSetWbMode(hCamera[i],true);

        // 设置帧速率
        int speed = 2;
        CameraSetFrameSpeed(hCamera[i], 1);
        CameraGetFrameSpeed(hCamera[i], &speed);
        cout << "帧速率: " << speed << endl;
    	cout << "帧速率个数: " << tCapability[i].iFrameSpeedDesc
			<< "当前帧速率编号: " << tCapability[i].pFrameSpeedDesc[speed].iIndex
			<< "描述: " << tCapability[i].pFrameSpeedDesc[speed].acDescription << endl;
        
        // 设置帧率
        int rate = 0;
        CameraSetFrameRate(hCamera[i], -1);
        CameraGetFrameRate(hCamera[i], &rate);
        cout << "帧率: " << rate << endl;
        
        // 设置自动曝光目标值
        // int ae_target = 40;
        // CameraSetAeTarget(hCamera[i], 180);
        // CameraGetAeTarget(hCamera[i], &ae_target);
        // cout << "自动曝光目标值: " << ae_target << endl;
        
        // 设置曝光时间
        double extime = 0.0;
        CameraSetExposureTime(hCamera[i], 8000);
        CameraGetExposureTime(hCamera[i], &extime);
        cout << "曝光时间: " << extime << " (单位: 微秒)" << endl;


        // 设置增益X
        // float gainx = 0;
        CameraSetAnalogGainX(hCamera[i], 1);
        // CameraGetAnalogGainX(hCamera[i], &gainx);
        // cout << "增益X: " << gainx << endl;

        int rGain = 105; // 红色通道增益（降低一点调冷）
        int gGain = 128; // 绿色通道增益（基准值）
        int bGain = 145; // 蓝色通道增益（提高一点调冷）
        CameraSetWbMode(hCamera[i],0);
        CameraSetGain(hCamera[i],rGain,gGain,bGain);
        
        // // 获取并打印增益范围
        // int min_gain, max_gain = 0;
        // CameraGetAeAnalogGainRange(hCamera[i], &min_gain, &max_gain);
        // cout << "增益范围: min_gain = " << min_gain << ", max_gain = " << max_gain << endl;
        
        // 获取并打印增益X范围
        float min_gainx, max_gainx, step_gainx = 0;
        CameraGetAnalogGainXRange(hCamera[i], &min_gainx, &max_gainx, &step_gainx);
        cout << "增益X范围: min_gainx = " << min_gainx << ", max_gainx = " << max_gainx << ", step_gainx = " << step_gainx << endl;

        // 设置触发模式
        // int trigger_mode = 0;
        CameraSetTriggerMode(hCamera[i], 0);
        // CameraGetTriggerMode(hCamera[i], &trigger_mode);

    	// CameraSetExtTrigSignalType(hCamera[i], EXT_TRIG_LEADING_EDGE);
        // cout<<"相机触发模式: " << trigger_mode << endl;

    	// CameraRstTimeStamp(hCamera[i]);
        // print_info(&tCapability[i]);
    }
	// syncInitTimestamps();
    // for (int i = 0; i < iCameraCounts; i++) {
	   //  // CameraRstTimeStamp(hCamera[i]);
    // 	CameraSetTriggerMode(hCamera[i], 0);
    // }
}


/**
 * @brief 获取图像并转化成Mat格式
 * @param 
 * @return 
 * @details 
*/
void MindVision::frame_update(){
    // TickMeter tk;
	// vector<UINT> TimestampH(2, 0), TimestampL(2, 0);
    // TICK(capture);
    for(int i = 0; i < CAMERA_NUM; i++){
    	int getFailCode = CameraGetImageBufferPriority(hCamera[i], &sFrameInfo[i], &pbyBuffer[i],1000, 1);
    	// if (i == 0) {
    	// 	std::cout << "右时间戳：" << sFrameInfo[i].uiTimeStamp << "  ";
    	// }
    	// else {
    	// 	std::cout << "左时间戳：" << sFrameInfo[i].uiTimeStamp << std::endl;
    	// }
    	if(getFailCode == CAMERA_STATUS_SUCCESS){
		    // 将获得的相机原始输出图像数据进行处理，叠加饱和度、颜色增益和校正、降噪等处理效果
            get_time(i);
    		frameTimestamps[i] = static_cast<uint64_t>(sFrameInfo[i].uiTimeStamp * 0.1);
            fps_count += 0.5;
            // tk.reset();
		    // tk.start();
        	// std::cout << "读取" << i << "缓存区成功" << endl;
			CameraImageProcess(hCamera[i], pbyBuffer[i], g_pRgbBuffer[i],&sFrameInfo[i]);
            // tk.stop();
		    // cout << "------------------------时间:" << tk.getTimeMilli() << endl;
		    // 将图像转换成Mat格式
		    rgb_frame[i] = Mat(
					Size(sFrameInfo[i].iWidth,sFrameInfo[i].iHeight),
					sFrameInfo[i].uiMediaType == CAMERA_MEDIA_TYPE_MONO8 ? CV_8UC1 : CV_8UC3,
					g_pRgbBuffer[i]
					);

            //在成功调用CameraGetImageBuffer后，必须调用CameraReleaseImageBuffer来释放获得的buffer。
			//否则再次调用CameraGetImageBuffer时，程序将被挂起一直阻塞，直到其他线程中调用CameraReleaseImageBuffer来释放了buffer
        	CameraReleaseImageBuffer(hCamera[i],pbyBuffer[i]);


        	// std::cout << "计算帧数喽" << std::endl;
        	// recorder4.PushToRecord(666,"健哥");
        	// recorder4.PrintToFile();

		//     if (releaseFailCode == CAMERA_STATUS_SUCCESS) {
		// 	    std::cout << "清空" << i << "缓存区成功" << endl;
		//     }
  //       	else {
  //       		std::cout << "清空" << i << "缓存区失败" << "，" << "失败代码为" << releaseFailCode << endl;
  //       	}
  //       	// CameraReleaseImageBuffer(hCamera[i],pbyBuffer[i]);
		// }
  //   	else {
  //   		std::cout << "读取" << i << "缓存区失败" << "，" << "失败代码为" << getFailCode << endl;
    	}
    }
    // TOCK(capture);
	frameGpu_L.upload(rgb_frame[0]);
	frameGpu_R.upload(rgb_frame[1]);
}

/**
 * @brief 打印相机基本参数
 * @param tCapability 初始化中获取的设备信息结构体
 * @return 
 * @details 
*/
void MindVision::print_info(tSdkCameraCapbility* tCapability){
    cout << "帧速率个数: " << tCapability->iFrameSpeedDesc
    << "当前帧速率编号: " << (++(tCapability->pFrameSpeedDesc))->iIndex
    << "描述: " << tCapability->pFrameSpeedDesc->acDescription << endl;
    cout << "skip模式: " << tCapability->sResolutionRange.uSkipModeMask 
    << "求和模式: " << tCapability->sResolutionRange.uBinSumModeMask
    << "求均值模式: " << tCapability->sResolutionRange.uBinAverageModeMask << endl;
}
//获取当前时间
void MindVision::get_time(int camera_number)
{
    auto now = std::chrono::high_resolution_clock::now();
    auto duration = now.time_since_epoch();
    timestamps[camera_number] = std::chrono::duration_cast<std::chrono::microseconds>(duration).count();
}

/**
 * @brief 相机采集的fps显示回调函数
 * @param hCamera 相机句柄
 * @return 
 * @details 
*/
void MindVision::print_fps_callback(CameraHandle* hCamera){
    while(1){
        this_thread::sleep_for(chrono::milliseconds(1000));
        // 显示帧率
        cout << "实时帧率: " << fps_count << endl;
        fps_count = 0;
        // 显示相机信息
        // tSdkFrameStatistic framesta;
        // for(int i = 0; i < CAMERA_NUM; i++){
        //     CameraGetFrameStatistic(*hCamera + i, &framesta);
        //     cout << "每秒总帧数: " << framesta.iTotal - total_frame[i] 
        //         << " 有效帧数: " << framesta.iCapture - capture_frame[i] 
        //         << " 丢帧数: " << framesta.iLost - lost_frame[i] << endl;
        //     total_frame[i] = framesta.iTotal;
        //     capture_frame[i] = framesta.iCapture;
        //     lost_frame[i] = framesta.iLost;
        //     // 曝光时间，增益
        //     double extime = 0.0;
        //     CameraGetExposureTime(*hCamera + i, &extime);
        //     cout << "ExposureTime: " << extime << endl;
        //     int gain = 0;
        //     CameraGetAnalogGain(*hCamera + i, &gain);
        //     cout << "gain: " << gain << endl;
        //     float gainx = 0.0;
        //     CameraGetAnalogGainX(*hCamera + i, &gainx);
        //     cout << "gainx: " << gainx << endl;
        // }
    }
}

void MindVision::resetCamTimestamp(int camIndex) {
	std::unique_lock<std::mutex> lock(mtx);

	syncTimeReadyCnt++;
	if (syncTimeReadyCnt == CAMERA_NUM) {
		cv_init.notify_all();
	}
	cv.wait(lock, [this]{return syncSignal;});

	if (CameraRstTimeStamp(hCamera[camIndex]) == 0) {
	get_time(camIndex);
	std::cout << "相机" << camIndex << "初始化完成" << timestamps[camIndex] << std::endl;
	}
}

void MindVision::syncInitTimestamps() {
	{
		std::lock_guard<std::mutex> lock(mtx);
		syncSignal = false;
		syncTimeReadyCnt = 0;
	}

	std::vector<std::thread> workers;
	for (int i = 0; i < CAMERA_NUM; i++) {
		workers.emplace_back([this](int index){this->resetCamTimestamp(index);}, i);
	}

	{
		std::unique_lock<std::mutex> lock(mtx);
		cv_init.wait(lock, [this]{return syncTimeReadyCnt == CAMERA_NUM;});
		syncSignal = true;
	}
	cv.notify_all();

	for (auto& t : workers) {
		if (t.joinable()) {
			t.join();
		}
	}
	std::cout << "时钟同步完成！" << std::endl;
}

void MindVision::camTriggerFunc(int camIndex) {
	while (isCapturing) {
		{
			std::unique_lock<std::mutex> lock(mtx);
			arrivedThread++;
			int currentBatch = cycleBatch;
			if (arrivedThread == CAMERA_NUM) {
				arrivedThread = 0;
				cycleBatch++;
				cycleStartTime = std::chrono::steady_clock::now();
				cv.notify_all();
			} else {
				cv.wait(lock, [currentBatch, this]{ return cycleBatch != currentBatch || !isCapturing; });
			}
		}
		if (!isCapturing) {
			break;
		}
        // {
        //     std::unique_lock<std::mutex> lock(triggerDoneMtx);
        //     triggerDoneCv.wait(lock, [this] {
        //         return !triggerSignal || !isCapturing.load();
        //     });
        // }
        // if (!isCapturing) {
        //     break;
        // }
		const auto status = CameraSoftTrigger(hCamera[camIndex]);
        if (status == CAMERA_STATUS_SUCCESS) {
            get_time(camIndex);
            triggerTimestamps[camIndex] = timestamps[camIndex];
        } else {
            // std::cerr << "相机" << camIndex << "软触发失败，状态码：" << status << std::endl;
        }
        {
            std::lock_guard<std::mutex> lock(triggerDoneMtx);
            triggeredCameraCount_++;
            if (triggeredCameraCount_ == CAMERA_NUM) {
                triggeredCameraCount_ = 0;
                triggerSignal = true;
                triggerDoneCv.notify_one();
            }
        }
        auto elapsed = std::chrono::steady_clock::now() - cycleStartTime;
        constexpr auto interval = std::chrono::microseconds(8000);
        if (elapsed < interval) {
            std::this_thread::sleep_for(interval - elapsed);
        }
	}
}

void MindVision::startSoftTrigger() {
	isCapturing = true;
	arrivedThread = 0;
	cycleBatch = 0;
    {
        std::lock_guard<std::mutex> lock(triggerDoneMtx);
        triggeredCameraCount_ = 0;
        triggerSignal = false;
    }

	for (int i = 0; i < CAMERA_NUM; i++) {
		captureThread.emplace_back([this](int index){camTriggerFunc(index);} , i);
	}
}

void MindVision::disableCapture() {
	isCapturing = false;
	cv.notify_all();
    triggerDoneCv.notify_all();
}

// void MindVision::setCallbackFunc() {
// 	CameraSetCallbackFunction(hCamera[0], camGrabCallback, 0, NULL);
// }
//
// void MindVision::camGrabCallback() {
//
// }

/***
 *            .,,       .,:;;iiiiiiiii;;:,,.     .,,
 *          rGB##HS,.;iirrrrriiiiiiiiiirrrrri;,s&##MAS,
 *         r5s;:r3AH5iiiii;;;;;;;;;;;;;;;;iiirXHGSsiih1,
 *            .;i;;s91;;;;;;::::::::::::;;;;iS5;;;ii:
 *          :rsriii;;r::::::::::::::::::::::;;,;;iiirsi,
 *       .,iri;;::::;;;;;;::,,,,,,,,,,,,,..,,;;;;;;;;iiri,,.
 *    ,9BM&,            .,:;;:,,,,,,,,,,,hXA8:            ..,,,.
 *   ,;&@@#r:;;;;;::::,,.   ,r,,,,,,,,,,iA@@@s,,:::;;;::,,.   .;.
 *    :ih1iii;;;;;::::;;;;;;;:,,,,,,,,,,;i55r;;;;;;;;;iiirrrr,..
 *   .ir;;iiiiiiiiii;;;;::::::,,,,,,,:::::,,:;;;iiiiiiiiiiiiri
 *   iriiiiiiiiiiiiiiii;;;::::::::::::::::;;;iiiiiiiiiiiiiiiir;
 *  ,riii;;;;;;;;;;;;;:::::::::::::::::::::::;;;;;;;;;;;;;;iiir.
 *  iri;;;::::,,,,,,,,,,:::::::::::::::::::::::::,::,,::::;;iir:
 * .rii;;::::,,,,,,,,,,,,:::::::::::::::::,,,,,,,,,,,,,::::;;iri
 * ,rii;;;::,,,,,,,,,,,,,:::::::::::,:::::,,,,,,,,,,,,,:::;;;iir.
 * ,rii;;i::,,,,,,,,,,,,,:::::::::::::::::,,,,,,,,,,,,,,::i;;iir.
 * ,rii;;r::,,,,,,,,,,,,,:,:::::,:,:::::::,,,,,,,,,,,,,::;r;;iir.
 * .rii;;rr,:,,,,,,,,,,,,,,:::::::::::::::,,,,,,,,,,,,,:,si;;iri
 *  ;rii;:1i,,,,,,,,,,,,,,,,,,:::::::::,,,,,,,,,,,,,,,:,ss:;iir:
 *  .rii;;;5r,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,sh:;;iri
 *   ;rii;:;51,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,.:hh:;;iir,
 *    irii;::hSr,.,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,.,sSs:;;iir:
 *     irii;;:iSSs:.,,,,,,,,,,,,,,,,,,,,,,,,,,,..:135;:;;iir:
 *      ;rii;;:,r535r:...,,,,,,,,,,,,,,,,,,..,;sS35i,;;iirr:
 *       :rrii;;:,;1S3Shs;:,............,:is533Ss:,;;;iiri,
 *        .;rrii;;;:,;rhS393S55hh11hh5S3393Shr:,:;;;iirr:
 *          .;rriii;;;::,:;is1h555555h1si;:,::;;;iirri:.
 *            .:irrrii;;;;;:::,,,,,,,,:::;;;;iiirrr;,
 *               .:irrrriiiiii;;;;;;;;iiiiiirrrr;,.
 *                  .,:;iirrrrrrrrrrrrrrrrri;:.
 *                        ..,:::;;;;:::,,.
 */

// 1. 设置指定相机的模拟增益,然后重置采集触发模式
// 参数：camera_idx - 相机编号（对应hCamera的索引），gain - 增益值
void MindVision::cameraSetAnalogGain(const int camera_idx, float gain)
{
    CameraSetAnalogGainX(hCamera[camera_idx], gain);
	float Xgain;
	CameraGetAnalogGainX(hCamera[camera_idx], &Xgain);
    std::cout << "[相机" << camera_idx << "] 已设置增益值：" << Xgain << std::endl;
	CameraSetTriggerMode(hCamera[camera_idx], 1);
	int Xmodel;
	CameraGetTriggerMode(hCamera[camera_idx], &Xmodel);
	std::cout << "[相机" << camera_idx << "] 已设置触发模式：" << Xmodel << std::endl;
}

// ----------------------------------------------------------------

// 计算图像的平均亮度（灰度均值）
float calculateImageMeanBrightness(const cv::Mat& img) {
    if (img.empty()) {
        std::cerr << "错误：输入图像为空，无法计算亮度！" << std::endl;
        return -1.0f;
    }

    // 彩色图转灰度图
    cv::Mat gray_img;
    if (img.channels() == 3) {
        cv::cvtColor(img, gray_img, cv::COLOR_BGR2GRAY);
    } else if (img.channels() == 1) {
        gray_img = img;
    } else {
        std::cerr << "错误：不支持的图像通道数！" << std::endl;
        return -1.0f;
    }

    // 计算灰度均值
    cv::Scalar mean_val = cv::mean(gray_img);
    return mean_val[0];
}

// 自动计算最优增益值
float calculateAutoGain(float current_brightness,
                        float target_brightness = 128.0f,
                        float gain_min = 1.0f,
                        float gain_max = 8.0f) {
    if (current_brightness <= 0) {
        std::cerr << "错误：当前亮度无效，返回默认增益1.0！" << std::endl;
        return 1.0f;
    }

    // 核心公式：增益 = 目标亮度 / 当前亮度
    float ideal_gain = target_brightness / current_brightness;

    // 限制增益在硬件允许范围（需根据你的相机SDK手册修改min/max）
    float final_gain = std::clamp(ideal_gain, gain_min, gain_max);

    return final_gain;
}

// 单相机自动增益调整主函数
// 参数：camera_idx - 相机编号，其他为亮度/增益配置
bool MindVision::autoAdjustCameraGain(float target_brightness, float gain_min, float gain_max) {

	frame_update();
	cv::Mat frame0 = get_frame_l();
	cv::Mat frame1 = get_frame_r();
    if (frame0.empty() || frame1.empty()) {
        std::cerr << "错误：相机采集图像失败！" << std::endl;
        return false;
    }

    float current_bright0 = calculateImageMeanBrightness(frame0);
	float current_bright1 = calculateImageMeanBrightness(frame1);
    if (current_bright0 < 0 || current_bright1 < 0) {
        return false;
    }
    std::cout << "相机当前平均亮度：" << (current_bright0 + current_bright1) / 2 << std::endl;

    float auto_gain0 = calculateAutoGain(current_bright0, target_brightness, gain_min, gain_max);
	float auto_gain1 = calculateAutoGain(current_bright1, target_brightness, gain_min, gain_max);
    std::cout << "左相机计算出的最优增益：" << auto_gain0 << "右相机计算出的最优增益：" << auto_gain1 << std::endl;

    cameraSetAnalogGain(0, auto_gain0);
	cameraSetAnalogGain(1, auto_gain1);

	frame_update();
	auto now = std::chrono::high_resolution_clock::now();
	auto duration = now.time_since_epoch();
	auto us = std::chrono::duration_cast<std::chrono::microseconds>(duration).count();
	this->timestampTrans[0] = us - this->frameTimestamps[0];
	this->timestampTrans[1] = us - this->frameTimestamps[1];

    return true;
}
