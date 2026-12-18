#include "gpuBuffer.hpp"

#include <stdexcept>

gpuBuffer::gpuBuffer() {
    for (auto& group : groups_) {
        group.left_src.create(kImageHeight, kImageWidth, kImageType);
        group.right_src.create(kImageHeight, kImageWidth, kImageType);
        group.left_corr.create(kImageHeight, kImageWidth, kImageType);
        group.right_corr.create(kImageHeight, kImageWidth, kImageType);
    }
}

gpuBuffer::~gpuBuffer() = default;

int gpuBuffer::acquireSlot() {
    std::lock_guard<std::mutex> lock(mutex_);
    for (int i = 0; i < kGroupCount; ++i) {
        if (!in_use_[i]) {
            in_use_[i] = true;
            return i;
        }
    }
    return -1;
}

void gpuBuffer::releaseSlot(int slot_index) {
    if (slot_index < 0 || slot_index >= kGroupCount) {
        return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    in_use_[slot_index] = false;
}

gpuBuffer::ImageGroup& gpuBuffer::getGroup(int slot_index) {
    if (slot_index < 0 || slot_index >= kGroupCount) {
        throw std::out_of_range("gpuBuffer slot index out of range");
    }
    return groups_[slot_index];
}


