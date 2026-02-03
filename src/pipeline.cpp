/**
 * @file pipeline.cpp
 * @brief 推理流水线实现
 */

#include "pipeline.h"
#include <opencv2/opencv.hpp>

namespace height_sdk {
namespace pipeline {

// ============================================================================
// FPSCounter 实现
// ============================================================================

FPSCounter::FPSCounter(int window_size) 
    : window_size_(window_size), index_(0), filled_(false) {
    timestamps_.resize(window_size);
}

void FPSCounter::tick() {
    std::lock_guard<std::mutex> lock(mutex_);
    timestamps_[index_] = std::chrono::steady_clock::now();
    index_ = (index_ + 1) % window_size_;
    if (index_ == 0) filled_ = true;
}

float FPSCounter::getFPS() const {
    std::lock_guard<std::mutex> lock(mutex_);
    
    int count = filled_ ? window_size_ : index_;
    if (count < 2) return 0;
    
    int oldest_idx = filled_ ? index_ : 0;
    int newest_idx = (index_ == 0) ? (window_size_ - 1) : (index_ - 1);
    
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(
        timestamps_[newest_idx] - timestamps_[oldest_idx]).count();
    
    if (duration <= 0) return 0;
    
    return (count - 1) * 1000.0f / duration;
}

void FPSCounter::reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    index_ = 0;
    filled_ = false;
}

} // namespace pipeline
} // namespace height_sdk
