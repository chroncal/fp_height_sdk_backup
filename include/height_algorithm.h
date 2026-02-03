/**
 * @file height_algorithm.h
 * @brief 身高判定算法
 */

#ifndef FP_HEIGHT_SDK_HEIGHT_ALGORITHM_H
#define FP_HEIGHT_SDK_HEIGHT_ALGORITHM_H

#include <vector>

namespace height_sdk {
namespace algorithm {

/**
 * @brief 身高判定算法参数
 */
struct HeightAlgorithmParams {
    float keypoint_weight;      // 关键点权重 (默认0.7)
    float mask_weight;          // 掩码权重 (默认0.3)
    float min_keypoint_conf;    // 最小关键点置信度
    float min_mask_coverage;    // 最小掩码覆盖率
    float threshold_margin;     // 阈值判定容差(像素)
    
    HeightAlgorithmParams() :
        keypoint_weight(0.7f),
        mask_weight(0.3f),
        min_keypoint_conf(0.3f),
        min_mask_coverage(0.05f),
        threshold_margin(10.0f) {}
};

/**
 * @brief 身高判定算法核心类
 */
class HeightAlgorithm {
public:
    HeightAlgorithm();
    ~HeightAlgorithm();
    
    void setParams(const HeightAlgorithmParams& params);
    const HeightAlgorithmParams& getParams() const { return params_; }
    
private:
    HeightAlgorithmParams params_;
};

} // namespace algorithm
} // namespace height_sdk

#endif // FP_HEIGHT_SDK_HEIGHT_ALGORITHM_H
