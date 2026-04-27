/**
******************************************************************************
* @file           : frecord.cpp
* @version        : v1.0
* @brief          : 简化数值打印
******************************************************************************
* @attention
*
* Copyright (c) 2024 ACTION
* All rights reserved.
******************************************************************************
*/
#include "frecord.hpp"
#include "gpuBuffer.hpp"

/// @brief 创建输出文件
/// @param foldername 子文件夹名
frecord::frecord(std::string foldername)
{
  std::string stime = this->GetTimeString();


  //生成record文件夹
  if (opendir(FILE_PATH) == NULL) 
  {
    if (mkdir(FILE_PATH, 0777) != 0)
    {
      std::cout << "cannot mkdir " << FILE_PATH << std::endl;
    }
    }

  //生成子文件夹++
  filename = FILE_PATH + foldername + "/";

  if (opendir(filename.c_str()) == NULL) 
  {
    //0777 是权限标志，表示该目录对所有用户（文件所有者、组用户和其他用户）都有读、写、执行权限。
    if (mkdir(filename.c_str(), 0777) != 0)
    {
      std::cout << "cannot mkdir " << filename << std::endl;
    }
    }

  //获取debug文件名
  filename = filename + stime + " ball_" + foldername + ".txt";
  
  //以只写模式打开，没有文件就创建
  recordfile.open(filename,std::fstream::out);
}

//关闭文件
frecord::~frecord()
{
  recordfile.close();
}


/// @brief 将int类型转化为string类型 并补0
/// @param num int类型数据
/// @param std::stringstream 是 C++ 标准库中的一个类，用于在内存中构建字符串。
/// @param iss 是一个 std::stringstream 类型的对象，用于将整数转换为字符串
/// @return string类型数据
std::string frecord::Convert(int num)
{
  std::stringstream iss;
  if (num < 10)
  {
    //如果 num 小于 10，将数字 0 插入到字符串流 iss 中。这样做的目的是在单个位数的数字前添加一个前导零。
    //因而在文件名称中才会对称
    iss << 0;
  }
  iss << num;
  return iss.str();
}

/// @brief 獲取y-m-d h-min 的時間字符串
/// @return 時間字符串
std::string frecord::GetTimeString()
{
  std::string stime;
  //time_t 通常被定义为一个长整型数，用于存储时间值。
  time_t timeReal;
  tm* t;

  //获取系统时间戳
  //time() 函数接受一个指向 time_t 类型的指针，并将当前时间存储在该指针指向的变量中。
  time(&timeReal);
  timeReal = timeReal + 8 * 3600;//格林尼治标准时间+8个小时
  //通常，time_t 类型的时间值需要转换为人类可读的格式，
  //可以使用 gmtime() 或 localtime() 函数将 time_t 转换为 tm 结构体,化为人类可读的时间字符串。
  t = gmtime(&timeReal);

  stime = Convert(t->tm_year+1900) + "-" + Convert(t->tm_mon+1) + "-" + Convert(t->tm_mday) + " " 
    + Convert(t->tm_hour) + "-" + Convert(t->tm_min);

  return(stime);
}

Recorder::Recorder(std::string dataName)
{
    recordFile = std::make_shared<frecord>(dataName);
    dataOrderVector = std::make_shared<std::vector<std::string>>();
}

Recorder::~Recorder()
{
    this->recordFile->recordfile.close();
}
 
void Recorder::PrintToFile()
{

    for (auto it = dataOrderVector->begin(); it != dataOrderVector->end(); it++) 
    {
      const std::string &key = *it;
      const std::variant<float, bool, int, uint32_t, uint64_t> &record = dataRecordMap[key];

      //访问dataValue，并根据类型输出
      this->recordFile->recordfile << "\t|" << key << "|\t";

      std::visit(
        [this](auto&& arg) 
        {
          this->recordFile->recordfile << std::setw(12) << arg;
        },
        record);
    }

    this->recordFile->recordfile << std::endl;
}

void DataInThreads::releaseGpuSlot()
{
  if (gpu_buffer_owner != nullptr && gpu_slot >= 0)
  {
    gpu_buffer_owner->releaseSlot(gpu_slot);
  }
  gpu_buffer_owner = nullptr;
  gpu_slot = -1;
  left_src_gpu = nullptr;
  right_src_gpu = nullptr;
  left_corr_gpu = nullptr;
  right_corr_gpu = nullptr;
}

DataInThreads::DataInThreads(DataInThreads&& other) noexcept 
    : left_src(std::move(other.left_src)),
      right_src(std::move(other.right_src)),
      left_corr(std::move(other.left_corr)),
      right_corr(std::move(other.right_corr)),
      gpu_buffer_owner(other.gpu_buffer_owner),
      left_src_gpu(other.left_src_gpu),
      right_src_gpu(other.right_src_gpu),
      left_corr_gpu(other.left_corr_gpu),
      right_corr_gpu(other.right_corr_gpu),
      left_resized(std::move(other.left_resized)),
      right_resized(std::move(other.right_resized)),
      top_left(std::move(other.top_left)),
      top_right(std::move(other.top_right)),
      gpu_slot(other.gpu_slot),
      timestamps(std::move(other.timestamps)),
      left_timestamp(std::move(other.left_timestamp)),
      right_timestamp(std::move(other.right_timestamp)),
      left_ball_objects(std::move(other.left_ball_objects)),
      right_ball_objects(std::move(other.right_ball_objects)),
      left_cropped_frame(std::move(other.left_cropped_frame)),
      right_cropped_frame(std::move(other.right_cropped_frame)),
      left_obj_x(other.left_obj_x),
      left_obj_y(other.left_obj_y),
      right_obj_x(other.right_obj_x),
      crop_l(other.crop_l),
      crop_r(other.crop_r),
      scale_l(other.scale_l),
      scale_r(other.scale_r),
      x(other.x),
      y(other.y),
      z(other.z)
{
    other.gpu_buffer_owner = nullptr;
    other.left_src_gpu = nullptr;
    other.right_src_gpu = nullptr;
    other.left_corr_gpu = nullptr;
    other.right_corr_gpu = nullptr;
    other.gpu_slot = -1;
    other.left_obj_x = 0;
    other.left_obj_y = 0;
    other.right_obj_x = 0;
    other.crop_l = 0;
    other.crop_r = 0;
    other.scale_l = 1.0f;
    other.scale_r = 1.0f;
    other.x = 0.0f;
    other.y = 0.0f;
    other.z = 0.0f;
}

DataInThreads::~DataInThreads()
{
  releaseGpuSlot();
}

DataInThreads& DataInThreads::operator=(DataInThreads&& other) noexcept
{
    if (this != &other) {
        releaseGpuSlot();
        left_src = std::move(other.left_src);
        right_src = std::move(other.right_src);
        left_corr = std::move(other.left_corr);
        right_corr = std::move(other.right_corr);
        gpu_buffer_owner = other.gpu_buffer_owner;
        left_src_gpu = other.left_src_gpu;
        right_src_gpu = other.right_src_gpu;
        left_corr_gpu = other.left_corr_gpu;
        right_corr_gpu = other.right_corr_gpu;
        left_resized = std::move(other.left_resized);
        right_resized = std::move(other.right_resized);
        top_left = std::move(other.top_left);
        top_right = std::move(other.top_right);
        gpu_slot = other.gpu_slot;
        timestamps = std::move(other.timestamps);
        left_timestamp = std::move(other.left_timestamp);
        right_timestamp = std::move(other.right_timestamp);
        left_ball_objects = std::move(other.left_ball_objects);
        right_ball_objects = std::move(other.right_ball_objects);
        left_cropped_frame = std::move(other.left_cropped_frame);
        right_cropped_frame = std::move(other.right_cropped_frame);
        
        left_obj_x = other.left_obj_x;
        left_obj_y = other.left_obj_y;
        right_obj_x = other.right_obj_x;
        crop_l = other.crop_l;
        crop_r = other.crop_r;
        scale_l = other.scale_l;
        scale_r = other.scale_r;
        x = other.x;
        y = other.y;
        z = other.z;
        
        other.gpu_buffer_owner = nullptr;
        other.left_src_gpu = nullptr;
        other.right_src_gpu = nullptr;
        other.left_corr_gpu = nullptr;
        other.right_corr_gpu = nullptr;
        other.gpu_slot = -1;
        other.left_obj_x = 0;
        other.left_obj_y = 0;
        other.right_obj_x = 0;
        other.crop_l = 0;
        other.crop_r = 0;
        other.scale_l = 1.0f;
        other.scale_r = 1.0f;
        other.x = 0.0f;
        other.y = 0.0f;
        other.z = 0.0f;
    }
    return *this;
}

DataInThreads::DataInThreads(const DataInThreads& other)
    : left_src(other.left_src.clone()),
      right_src(other.right_src.clone()),
      left_corr(other.left_corr.clone()),
      right_corr(other.right_corr.clone()),
      gpu_buffer_owner(other.gpu_buffer_owner),
      left_src_gpu(other.left_src_gpu),
      right_src_gpu(other.right_src_gpu),
      left_corr_gpu(other.left_corr_gpu),
      right_corr_gpu(other.right_corr_gpu),
      left_resized(other.left_resized.clone()),
      right_resized(other.right_resized.clone()),
      top_left(other.top_left),
      top_right(other.top_right),
      gpu_slot(other.gpu_slot),
      timestamps(other.timestamps),
      left_timestamp(std::move(other.left_timestamp)),
      right_timestamp(std::move(other.right_timestamp)),
      left_ball_objects(other.left_ball_objects),
      right_ball_objects(other.right_ball_objects),
      left_cropped_frame(other.left_cropped_frame.clone()),
      right_cropped_frame(other.right_cropped_frame.clone()),
      left_obj_x(other.left_obj_x),
      left_obj_y(other.left_obj_y),
      right_obj_x(other.right_obj_x),
      crop_l(other.crop_l),
      crop_r(other.crop_r),
      scale_l(other.scale_l),
      scale_r(other.scale_r),
      x(other.x),
      y(other.y),
      z(other.z)
{}

DataInThreads& DataInThreads::operator=(const DataInThreads& other)
{
    if(this != &other)
    {
        releaseGpuSlot();
        left_src = other.left_src.clone();
        right_src = other.right_src.clone();
        left_corr = other.left_corr.clone();
        right_corr = other.right_corr.clone();
        gpu_buffer_owner = other.gpu_buffer_owner;
        left_src_gpu = other.left_src_gpu;
        right_src_gpu = other.right_src_gpu;
        left_corr_gpu = other.left_corr_gpu;
        right_corr_gpu = other.right_corr_gpu;
        left_resized = other.left_resized.clone();
        right_resized = other.right_resized.clone();
        top_left = other.top_left;
        top_right = other.top_right;
        gpu_slot = other.gpu_slot;
        timestamps = other.timestamps;
        left_timestamp = std::move(other.left_timestamp),
        right_timestamp = std::move(other.right_timestamp),
        left_ball_objects = other.left_ball_objects;
        right_ball_objects = other.right_ball_objects;
        left_cropped_frame = other.left_cropped_frame.clone();
        right_cropped_frame = other.right_cropped_frame.clone();
        
        left_obj_x = other.left_obj_x;
        left_obj_y = other.left_obj_y;
        right_obj_x = other.right_obj_x;
        crop_l = other.crop_l;
        crop_r = other.crop_r;
        scale_l = other.scale_l;
        scale_r = other.scale_r;
        x = other.x;
        y = other.y;
        z = other.z;
    }
    return *this;
}
