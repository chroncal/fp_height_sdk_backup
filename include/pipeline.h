/**
 * @file pipeline.h
 * @brief 推理流水线（简化版）
 */

#ifndef FP_HEIGHT_SDK_PIPELINE_H
#define FP_HEIGHT_SDK_PIPELINE_H

#include "simple_api.h"
#include "onnx_inference.h"
#include "height_algorithm.h"

#include <thread>
#include <mutex>
#include <atomic>
#include <chrono>
#include <vector>

namespace height_sdk {
namespace pipeline {

/**
 * @brief FPS计算器
 */
class FPSCounter {
public:
    FPSCounter(int window_size = 30);
    
    void tick();
    float getFPS() const;
    void reset();
    
private:
    std::vector<std::chrono::steady_clock::time_point> timestamps_;
    int window_size_;
    int index_;
    bool filled_;
    mutable std::mutex mutex_;
};

} // namespace pipeline
} // namespace height_sdk

#endif // FP_HEIGHT_SDK_PIPELINE_H
