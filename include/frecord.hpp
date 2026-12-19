/**
******************************************************************************
* @file           : frecord.hpp
* @version        : v1.0
* @brief          : 简化数值打印
******************************************************************************
* @attention
*
* Copyright (c) 2024 ACTION
* All rights reserved.
******************************************************************************
*/
#ifndef _FRECORD_HPP_
#define _FRECORD_HPP_

// #include <common.hpp>
#include <cstring>
#include <dirent.h>
#include <iomanip>
#include <iostream>
#include <fstream>
#include <map>
#include <memory>
#include <opencv4/opencv2/opencv.hpp>
#include <sstream>
#include <stdint.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <type_traits>
#include <variant>
#include <vector>
# include "common.hpp"


//输出文件路径
#define FILE_PATH "./record/"

class gpuBuffer;

class frecord
{
public:
  explicit frecord(std::string foldername);
  ~frecord();
private:
  std::string Convert(int num);
  std::string GetTimeString();
public:
  std::fstream recordfile;
  std::string filename;
};

class Recorder
{
  private:
    std::shared_ptr<frecord> recordFile;                                    //指向输出文件类的指针
    std::map<std::string, std::variant<float, bool, int, uint32_t, uint64_t>> dataRecordMap;//存储数据的map,std::variant<float, bool, int, uint32_t>是高级联合体
    std::shared_ptr<std::vector<std::string>> dataOrderVector;              //存储数据的顺序
  public:
    Recorder(std::string dataName);
    ~Recorder();
    template <typename T> void PushToRecord(T data, std::string dataName);   //将数据存入map
    void PrintToFile();                                                      //将数据写入文件                        
};

template <typename T>
void Recorder::PushToRecord(T data, std::string dataName)
{
  //DebugRecordData tempData;
  std::variant<float, bool, int, uint32_t, uint64_t> tempData;
  //根据数据类型存入数据
  if(std::is_same<T, float>::value || std::is_same<T, double>::value)
  {
    tempData = (float)data;
  }
  else if(std::is_same<T, bool>::value)
  {
    tempData = (bool)data;
  }
  else if(std::is_same<T, int32_t>::value || std::is_same<T, int64_t>::value || std::is_same<T, int16_t>::value || std::is_same<T, int8_t>::value)
  {
    tempData = (int)data;
  }
  else if(std::is_same<T, uint32_t>::value || std::is_same<T, uint16_t>::value || std::is_same<T, uint8_t>::value)
  {
    tempData = (unsigned int)data;
  }
  else if( std::is_same<T, uint64_t>::value )
  {
    tempData = data;
  }

  std::map<std::string, std::variant<float, bool, int, uint32_t, uint64_t>>::iterator it = dataRecordMap.find(dataName);

  //检查是否已经有同名的数据
  if(it != dataRecordMap.end())
  {
    {
      //相同就更新
      dataRecordMap[dataName] = tempData;
      return;
    }
  }
  else
  {
    //如果没有同名数据，就新建并插入
    dataRecordMap[dataName] = tempData;
    dataOrderVector->push_back(dataName);
  }
}


struct DataInThreads
{
  DataInThreads() = default;
  ~DataInThreads();
  DataInThreads(DataInThreads&& other) noexcept;
  DataInThreads& operator=(DataInThreads&& other) noexcept;
  DataInThreads(const DataInThreads& other) = delete;
  DataInThreads& operator=(const DataInThreads& other) = delete;
  void releaseGpuSlot();
  cv::Mat left_src;
  cv::Mat right_src;
  cv::Mat left_corr;
  cv::Mat right_corr;
  gpuBuffer* gpu_buffer_owner = nullptr;
  cv::cuda::GpuMat* left_src_gpu = nullptr;
  cv::cuda::GpuMat* right_src_gpu = nullptr;
  cv::cuda::GpuMat* left_corr_gpu = nullptr;
  cv::cuda::GpuMat* right_corr_gpu = nullptr;
  cv::Mat left_resized;
  cv::Mat right_resized;
  cv::Point top_left;
  cv::Point top_right;
  int gpu_slot = -1;

  std::vector<uint64_t> timestamps;
  uint64_t left_timestamp;
  uint64_t right_timestamp;
  uint64_t triggerTimestamp;

  std::vector<det::Object> left_ball_objects;
  std::vector<det::Object> right_ball_objects;
  cv::Mat left_cropped_frame;
  cv::Mat right_cropped_frame;
  float left_obj_x = 0.0f;
  float left_obj_y = 0.0f;
  float right_obj_x = 0.0f;
  float right_obj_y = 0.0f;
  int crop_l = 0;
  int crop_r = 0;
  float scale_l = 1.0f;
  float scale_r = 1.0f;

  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
  float ffs_disparity = 0.0f;    // Fast-FoundationStereo 球处视差（像素，矫正图全分辨率单位）
  bool  ffs_valid     = false;   // Fast-FoundationStereo 是否给出可信视差
  bool  ffs_fallback  = false;   // 本帧是否回退到中心差视差

};


#endif
