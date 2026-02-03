/**
 * @file height_algorithm.cpp
 * @brief 身高判定算法实现
 */

#include "height_algorithm.h"

namespace height_sdk {
namespace algorithm {

HeightAlgorithm::HeightAlgorithm() {}

HeightAlgorithm::~HeightAlgorithm() {}

void HeightAlgorithm::setParams(const HeightAlgorithmParams& params) {
    params_ = params;
}

} // namespace algorithm
} // namespace height_sdk
