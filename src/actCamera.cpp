#include "actCamera.hpp"

MindVision::MindVision():iStatus(-1)
// ,recorder4("采集帧率")
{
    total_frame = vector(CAMERA_NUM, 0);
    capture_frame = vector(CAMERA_NUM, 0);
    lost_frame = vector(CAMERA_NUM, 0);
    camera_init();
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
	std::cout << tCameraEnumList[0].acSn << std::endl;
	std::cout << tCameraEnumList[1].acSn << std::endl;
	if (std::string(tCameraEnumList[0].acSn) != "044152120169") {
		tCameraEnumList[2] = tCameraEnumList[0];
		tCameraEnumList[0] = tCameraEnumList[1];
		tCameraEnumList[1] = tCameraEnumList[2];
	}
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
        CameraSetExposureTime(hCamera[i], 10000);
        CameraGetExposureTime(hCamera[i], &extime);
        cout << "曝光时间: " << extime << " (单位: 微秒)" << endl;


        // 设置增益X
        float gainx = 0;
        CameraSetAnalogGainX(hCamera[i], 2.666);
        CameraGetAnalogGainX(hCamera[i], &gainx);
        cout << "增益X: " << gainx << endl;

        int rGain = 105; // 红色通道增益（降低一点调冷）
        int gGain = 128; // 绿色通道增益（基准值）
        int bGain = 145; // 蓝色通道增益（提高一点调冷）
        CameraSetWbMode(hCamera[i],0);
        CameraSetGain(hCamera[i],rGain,gGain,bGain);
        
        // 获取并打印增益范围
        int min_gain, max_gain = 0;
        CameraGetAeAnalogGainRange(hCamera[i], &min_gain, &max_gain);
        cout << "增益范围: min_gain = " << min_gain << ", max_gain = " << max_gain << endl;
        
        // 获取并打印增益X范围
        float min_gainx, max_gainx, step_gainx = 0;
        CameraGetAnalogGainXRange(hCamera[i], &min_gainx, &max_gainx, &step_gainx);
        cout << "增益X范围: min_gainx = " << min_gainx << ", max_gainx = " << max_gainx << ", step_gainx = " << step_gainx << endl;

        // 设置触发模式
        int trigger_mode = 0;
        CameraSetTriggerMode(hCamera[i], 1);
        CameraGetTriggerMode(hCamera[i], &trigger_mode);
        // cout<<"相机触发模式: " << trigger_mode << endl;

    	// CameraRstTimeStamp(hCamera[i]);
        // print_info(&tCapability[i]);
    }
	syncInitTimestamps();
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
	vector<UINT> TimestampH(2, 0), TimestampL(2, 0);
	// for(int i = 0; i < CAMERA_NUM; i++)
	// {
	// 	CameraSoftTrigger(hCamera[i]);
	// }

    for(int i = 0; i < CAMERA_NUM; i++){
    	int getFailCode = CameraGetImageBuffer(hCamera[i],&sFrameInfo[i],&pbyBuffer[i],1000);
    	// if (i == 0) {
    	// 	std::cout << "右时间戳：" << sFrameInfo[i].uiTimeStamp << "  ";
    	// }
    	// else {
    	// 	std::cout << "左时间戳：" << sFrameInfo[i].uiTimeStamp << std::endl;
    	// }
    	if(getFailCode == CAMERA_STATUS_SUCCESS){
		    // 将获得的相机原始输出图像数据进行处理，叠加饱和度、颜色增益和校正、降噪等处理效果
            get_time(i);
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
				cv.notify_all();
			} else {
				cv.wait(lock, [currentBatch, this]{ return cycleBatch != currentBatch || !isCapturing; });
			}
		}
		if (!isCapturing) {
			break;
		}
		CameraSoftTrigger(hCamera[camIndex]);
	}
}

void MindVision::startSoftTrigger() {
	isCapturing = true;
	arrivedThread = 0;
	cycleBatch = 0;

	for (int i = 0; i < CAMERA_NUM; i++) {
		captureThread.emplace_back([this](int index){camTriggerFunc(index);} , i);
	}
}

void MindVision::disableCapture() {
	isCapturing = false;
	cv.notify_all();
}
/************************************** 相机初始化 **************************************/

ActL515::ActL515():
align(RS2_STREAM_COLOR)
{    
	data = new unsigned short[640 * 480];
}

void ActL515::Init(void)
{
	#ifdef RECORD_VIDEO
	cfg.enable_record_to_file("a.bag");
	#endif
	
	#ifndef IFCAMERA
	// cfg.enable_device_from_file("../src/cv/lib/d455/k2.bag");
	cfg.enable_device_from_file(LOAD);

	#else
	//pipe.stop();
	auto devices = ctx.query_devices();//获取设备列表
	device_count = devices.size();					//获取传感器连接数量
	cout << "device_count  " << device_count << endl;
	while (!device_count)							//持续访问，直到有设备连接为止
	{
		devices = ctx.query_devices();
		device_count = devices.size();
		cout<<"device_count:" << device_count << endl;
		cout <<"No device detected. Is it plugged in?\n";
		// return;
	}
	// Get the first connected device
	auto dev = devices[0];

	// 打开指定序列号的相机
	// const std::string L515_SERIAL_NUMBER_1 = "819612070740"; // d435
	// const std::string L515_SERIAL_NUMBER_1 = "309622301037"; // d455
	// cfg.enable_device(L515_SERIAL_NUMBER_1);

	std::ifstream file("../src/camera_dk/modejson/l515.json");  //加载相机参数设置文件，保存相对路径
	if (file.good())
	{
		std::string str((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());

		auto prof = cfg.resolve(pipe);
		if (auto advanced_mode_dev = prof.get_device().as<rs2::serializable_device>())
		{
			advanced_mode_dev.load_json(str);
		}
		else
		{
			cout << "Current device doesn't support advanced-mode!\n";
			return;
		}
	}
	cout << "reading setting mode is OK" << endl; 

	//-- Add desired streams to configuration
	cfg.enable_stream(RS2_STREAM_DEPTH, DEPTH_WIDTH, DEPTH_HEIGHT, RS2_FORMAT_Z16, 30);         //使能深度相机输入流
	//配置彩色图像流：分辨率640*480，图像格式：BGR， 帧率：30帧/秒
	cfg.enable_stream(RS2_STREAM_COLOR, IMAGE_WIDTH, IMAGE_HEIGHT, RS2_FORMAT_BGR8, 30);		//使能彩色相机输入流
	#endif

    cout << "enable stream Ok ..\n";
    rs2::pipeline_profile selection = pipe.start(cfg);
    cout << "start cfg Ok ..\n"; 
	
	#ifdef IFCAMERA
	auto colorSensors = selection.get_device().query_sensors()[1];
	// colorSensors.set_option(RS2_OPTION_ENABLE_AUTO_EXPOSURE, 0); //zero is turn off
	// colorSensors.set_option(RS2_OPTION_EXPOSURE, 650);
	// colorSensors.set_option(RS2_OPTION_GAIN, 300);    										//设置曝光时间
	// colorSensors.set_option(RS2_OPTION_WHITE_BALANCE, 4500);									//设置白平衡
	cout << "set exposure OK ..\n";
	#endif

    //-- Wait for frames from the camera to settle
	for (int i = 0; i < 5; i++)
	{
		//Drop several frames for auto-exposure
		frameSet = pipe.wait_for_frames();
	}

    rs2::video_frame colorFrame = frameSet.get_color_frame();									//获取颜色帧
	rs2::depth_frame alignedDepthFrame = frameSet.get_depth_frame();							//获取深度帧

    rs2::stream_profile dprofile = alignedDepthFrame.get_profile();								//读取对齐深度帧参数
    rs2::stream_profile cprofile = colorFrame.get_profile();									//读取对齐颜色帧参数
    
    rs2::video_stream_profile cvsprofile(cprofile);
    color_intrin = cvsprofile.get_intrinsics();													//获取彩色相机内参

    rs2::video_stream_profile dvsprofile(dprofile);
    depth_intrin = dvsprofile.get_intrinsics();													//获取深度相机内参

    depth2color_extrin = dprofile.get_extrinsics_to(cprofile);									//获取深度向彩色相机外参
    color2depth_extrin = cprofile.get_extrinsics_to(dprofile);									//获取彩色向深度相机外参
    cout << "Get intrinics ..\n";

    cout << "Camera D455 init done ..\n";
	cameraFlag = true;
}


void ActL515::Update()
{
	TickMeter tk;
    tk.start();	
    frameSet = pipe.wait_for_frames();//等待相机数据				
	frameSet = align.process(frameSet);
	
    rs2::video_frame colorFrame = frameSet.get_color_frame();					//获取彩色帧

    rs2::depth_frame alignedDepthFrame = frameSet.get_depth_frame();			//获取深度帧

    srcImage = cv::Mat(cv::Size(IMAGE_WIDTH, IMAGE_HEIGHT), CV_8UC3, (void*)colorFrame.get_data(), cv::Mat::AUTO_STEP);	//将彩色图像数据存储在Mat矩阵中
	
    depthImage = cv::Mat(cv::Size(DEPTH_WIDTH, DEPTH_HEIGHT), CV_16UC1, (void*)alignedDepthFrame.get_data(), cv::Mat::AUTO_STEP);	//将深度图像数据存储在Mat矩阵中
				
	memcpy(data, alignedDepthFrame.get_data(), DEPTH_WIDTH * DEPTH_HEIGHT * 2);
	tk.stop();			
	cout << "update time:" << tk.getTimeMilli() << endl;	
}

//======================================================
// getColorTexture
// - Function is utilized to extract the RGB data from
// a single point return R, G, and B values.
// Normals are stored as RGB components and
// correspond to the specific depth (XYZ) coordinate.
// By taking these normals and converting them to
// texture coordinates, the RGB components can be
// "mapped" to each individual point (XYZ).
//======================================================
std::tuple<uint8_t, uint8_t, uint8_t> ActL515::GetColorTexture(rs2::video_frame texture, rs2::texture_coordinate Texture_XY)
{
	//-- Get Width and Height coordinates of texture
	int width = texture.get_width();  // Frame width in pixels
	int height = texture.get_height(); // Frame height in pixels

	//-- Normals to Texture Coordinates conversion
	int xValue = min(max(int(Texture_XY.u * width + .5f), 0), width - 1);
	int yValue = min(max(int(Texture_XY.v * height + .5f), 0), height - 1);

	int bytes = xValue * texture.get_bytes_per_pixel();   // Get # of bytes per pixel
	int strides = yValue * texture.get_stride_in_bytes(); // Get line width in bytes
	int textIndex = (bytes + strides);

	const auto newTexture = reinterpret_cast<const uint8_t*>(texture.get_data());

	//-- RGB components to save in tuple
	int newText1 = newTexture[textIndex];
	int newText2 = newTexture[textIndex + 1];
	int newText3 = newTexture[textIndex + 2];

	return std::tuple<uint8_t, uint8_t, uint8_t>(newText1, newText2, newText3);
}

// Mat ActD455::GetSrcImage()
// {
// 	return srcImage;
// }

void ActL515::release(void)
{
	
}

void ActL515::GetCameraParam(rs2_intrinsics& _color_intrin, rs2_intrinsics& _depth_intrin, rs2_extrinsics& _depth2color_extrin, rs2_extrinsics& _color2depth_extrin, uint16_t* _data)
{
    _color_intrin = color_intrin;
    _depth_intrin = depth_intrin;
    _depth2color_extrin = depth2color_extrin;
    _color2depth_extrin = color2depth_extrin;
}

ActL515::~ActL515()
{    
	delete[] data;
	pipe.stop(); 
}