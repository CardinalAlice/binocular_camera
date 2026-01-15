#ifndef AUTO_THREAD_HPP
#define AUTO_THREAD_HPP

#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <opencv4/opencv2/opencv.hpp>
#include <string>
#include <thread>

enum class ThreadPolicy
{
    JOIN,
    DETACH
};

template <typename T>
struct ThreadChannel
{
    std::deque<T> queue;
    std::mutex mutex;
    std::condition_variable cond;
};

template <typename Data>
class AutoThread
{
public:
    AutoThread() = default;
    AutoThread(ThreadChannel<Data>* input_channel,
               ThreadChannel<Data>* output_channel,
               std::function<void(Data&)> process_func,
               std::atomic<bool>& should_exit,
               ThreadPolicy policy = ThreadPolicy::JOIN)
        : input_channel_(input_channel),
          output_channel_(output_channel),
          process_func_(process_func),
          policy_(policy),
          should_exit_(should_exit)
    {
        thread_ = std::thread(&AutoThread::run, this);
        if(policy_ == ThreadPolicy::DETACH)
        {
            thread_.detach();
        }
    }
    ~AutoThread()
    {
        if(policy_ == ThreadPolicy::JOIN)
        {
            thread_.join();
        }
    }

    AutoThread(const AutoThread&) = delete;
    AutoThread& operator=(const AutoThread&) = delete;
private:
    void run()
    {
        while(!should_exit_.load())
        {
            Data data;
            if(input_channel_ != nullptr)
            {
                std::unique_lock<std::mutex> lock(input_channel_->mutex);
                input_channel_->cond.wait(lock, [this]
                {
                    return !input_channel_->queue.empty() || should_exit_.load();
                });
                if(should_exit_.load())
                {
                    break;
                }
                data = std::move(input_channel_->queue.front());
                input_channel_->queue.clear();
            }

            try
            {
                process_func_(data);
            }
            catch(const std::exception& e)
            {
                std::cerr << e.what() << '\n';
            }
            // if (input_channel_ != nullptr && output_channel_ == nullptr) {
            //     std::unique_lock<std::mutex> lock(input_channel_->mutex);
            //     if (input_channel_->queue.size() >= 2) {
            //         input_channel_->queue.resize(2);
            //         input_channel_->queue.pop_back();
            //     }
            //     input_channel_->queue.push_back(std::move(data));
            // }

            if(output_channel_ != nullptr)
            {
                std::unique_lock<std::mutex> lock(output_channel_->mutex);
                output_channel_->queue.push_back(std::move(data));
                output_channel_->cond.notify_one();
            }
            std::this_thread::yield();
        }
    }

    ThreadChannel<Data>* input_channel_;
    ThreadChannel<Data>* output_channel_;
    std::function<void(Data&)> process_func_;
    std::atomic<bool>& should_exit_;
    ThreadPolicy policy_;
    std::thread thread_;
};

#endif
