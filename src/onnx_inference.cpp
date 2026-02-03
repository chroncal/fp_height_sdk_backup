/**
 * @file onnx_inference.cpp
 * @brief ONNX Runtime 推理引擎实现
 */

#include "onnx_inference.h"
#include <opencv2/opencv.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <numeric>
#include <cmath>

namespace height_sdk {
namespace inference {

// ============================================================================
// OnnxModelBase 实现
// ============================================================================

OnnxModelBase::OnnxModelBase() : loaded_(false) {}

OnnxModelBase::~OnnxModelBase() {
    release();
}

bool OnnxModelBase::loadModel(const std::string& model_path,
                              bool use_gpu,
                              int gpu_device_id,
                              int num_threads) {
    try {
        // 创建环境
        env_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "HeightSDK");
        
        // 创建会话选项
        session_options_ = std::make_unique<Ort::SessionOptions>();
        session_options_->SetIntraOpNumThreads(num_threads);
        session_options_->SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        
        // GPU配置
        if (use_gpu) {
#ifdef USE_CUDA
            OrtCUDAProviderOptions cuda_options;
            cuda_options.device_id = gpu_device_id;
            cuda_options.arena_extend_strategy = 0;
            cuda_options.gpu_mem_limit = 2ULL * 1024 * 1024 * 1024;  // 2GB
            cuda_options.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchDefault;
            cuda_options.do_copy_in_default_stream = 1;
            session_options_->AppendExecutionProvider_CUDA(cuda_options);
#else
            // 如果没有CUDA支持，回退到CPU
            (void)gpu_device_id;  // 消除未使用警告
#endif
        }
        
        // 加载模型
        session_ = std::make_unique<Ort::Session>(*env_, model_path.c_str(), *session_options_);
        
        // 提取节点信息
        extractNodeInfo();
        
        loaded_ = true;
        return true;
        
    } catch (const Ort::Exception& e) {
        std::cerr << "ONNX Runtime Error: " << e.what() << std::endl;
        return false;
    } catch (const std::exception& e) {
        std::cerr << "Error loading model: " << e.what() << std::endl;
        return false;
    }
}

void OnnxModelBase::release() {
    session_.reset();
    session_options_.reset();
    env_.reset();
    
    input_names_.clear();
    output_names_.clear();
    input_names_ptr_.clear();
    output_names_ptr_.clear();
    input_shapes_.clear();
    output_shapes_.clear();
    
    loaded_ = false;
}

bool OnnxModelBase::isLoaded() const {
    return loaded_;
}

std::vector<int64_t> OnnxModelBase::getInputShape(int index) const {
    if (index >= 0 && index < static_cast<int>(input_shapes_.size())) {
        return input_shapes_[index];
    }
    return {};
}

void OnnxModelBase::extractNodeInfo() {
    Ort::AllocatorWithDefaultOptions allocator;
    
    // 获取输入信息
    size_t num_inputs = session_->GetInputCount();
    input_names_.reserve(num_inputs);
    input_shapes_.reserve(num_inputs);
    
    for (size_t i = 0; i < num_inputs; ++i) {
        auto name = session_->GetInputNameAllocated(i, allocator);
        input_names_.push_back(std::string(name.get()));
        
        auto type_info = session_->GetInputTypeInfo(i);
        auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
        input_shapes_.push_back(tensor_info.GetShape());
    }
    
    // 获取输出信息
    size_t num_outputs = session_->GetOutputCount();
    output_names_.reserve(num_outputs);
    output_shapes_.reserve(num_outputs);
    
    for (size_t i = 0; i < num_outputs; ++i) {
        auto name = session_->GetOutputNameAllocated(i, allocator);
        output_names_.push_back(std::string(name.get()));
        
        auto type_info = session_->GetOutputTypeInfo(i);
        auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
        output_shapes_.push_back(tensor_info.GetShape());
    }
    
    // 准备名称指针
    input_names_ptr_.clear();
    for (const auto& name : input_names_) {
        input_names_ptr_.push_back(name.c_str());
    }
    
    output_names_ptr_.clear();
    for (const auto& name : output_names_) {
        output_names_ptr_.push_back(name.c_str());
    }
}

// ============================================================================
// YoloDetector 实现
// ============================================================================

YoloDetector::YoloDetector()
    : input_width_(640), input_height_(640),
      conf_thresh_(0.5f), nms_thresh_(0.45f) {}

YoloDetector::~YoloDetector() = default;

void YoloDetector::setParams(int input_width, int input_height,
                             float conf_thresh, float nms_thresh) {
    input_width_ = input_width;
    input_height_ = input_height;
    conf_thresh_ = conf_thresh;
    nms_thresh_ = nms_thresh;
}

std::vector<float> YoloDetector::preprocessImage(const uint8_t* image_data,
                                                  int img_width, int img_height) {
    // 使用OpenCV进行图像预处理
    cv::Mat img(img_height, img_width, CV_8UC3, const_cast<uint8_t*>(image_data));
    cv::Mat resized;
    cv::resize(img, resized, cv::Size(input_width_, input_height_));
    
    // BGR -> RGB 并归一化
    cv::Mat rgb;
    cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(rgb, CV_32F, 1.0 / 255.0);
    
    // HWC -> CHW
    std::vector<float> input_tensor(3 * input_height_ * input_width_);
    std::vector<cv::Mat> channels(3);
    cv::split(rgb, channels);
    
    for (int c = 0; c < 3; ++c) {
        std::memcpy(input_tensor.data() + c * input_height_ * input_width_,
                    channels[c].data,
                    input_height_ * input_width_ * sizeof(float));
    }
    
    return input_tensor;
}

bool YoloDetector::detect(const uint8_t* image_data, int img_width, int img_height,
                          std::vector<DetectionBox>& detections) {
    if (!isLoaded()) return false;
    
    try {
        // 预处理
        auto input_tensor = preprocessImage(image_data, img_width, img_height);
        
        // 创建输入tensor
        std::vector<int64_t> input_shape = {1, 3, input_height_, input_width_};
        auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value input_ort = Ort::Value::CreateTensor<float>(
            memory_info, input_tensor.data(), input_tensor.size(),
            input_shape.data(), input_shape.size());
        
        // 推理
        auto outputs = session_->Run(
            Ort::RunOptions{nullptr},
            input_names_ptr_.data(), &input_ort, 1,
            output_names_ptr_.data(), output_names_.size());
        
        // 后处理
        const float* output_data = outputs[0].GetTensorData<float>();
        auto output_shape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
        
        // YOLO输出格式: [batch, num_detections, 5+num_classes] 或类似
        int num_detections = static_cast<int>(output_shape[1]);
        float scale_x = static_cast<float>(img_width) / input_width_;
        float scale_y = static_cast<float>(img_height) / input_height_;
        
        detections = postprocess(output_data, num_detections, scale_x, scale_y);
        nms(detections);
        
        return true;
        
    } catch (const Ort::Exception& e) {
        std::cerr << "YOLO Detection Error: " << e.what() << std::endl;
        return false;
    }
}

bool YoloDetector::detectPersons(const uint8_t* image_data, int img_width, int img_height,
                                 std::vector<DetectionBox>& detections) {
    if (!detect(image_data, img_width, img_height, detections)) {
        return false;
    }
    
    // 过滤只保留人体(class_id = 0 在COCO中)
    detections.erase(
        std::remove_if(detections.begin(), detections.end(),
                       [](const DetectionBox& box) { return box.class_id != 0; }),
        detections.end());
    
    return true;
}

std::vector<DetectionBox> YoloDetector::postprocess(const float* output_data,
                                                     int num_detections,
                                                     float scale_x, float scale_y,
                                                     int filter_class) {
    std::vector<DetectionBox> results;
    
    // YOLOv8 输出格式: [batch, 84, 8400] 需要转置
    // 这里假设已经转置后的格式: [batch, num_det, 4+1+80]
    // 或者根据实际模型调整
    
    for (int i = 0; i < num_detections; ++i) {
        // 假设输出格式: x_center, y_center, width, height, class_scores[80]
        const float* det = output_data + i * 84;  // 4 + 80 classes
        
        // 找到最大类别分数
        int max_class = 0;
        float max_score = det[4];
        for (int c = 1; c < 80; ++c) {
            if (det[4 + c] > max_score) {
                max_score = det[4 + c];
                max_class = c;
            }
        }
        
        if (max_score < conf_thresh_) continue;
        if (filter_class >= 0 && max_class != filter_class) continue;
        
        DetectionBox box;
        float cx = det[0] * scale_x;
        float cy = det[1] * scale_y;
        float w = det[2] * scale_x;
        float h = det[3] * scale_y;
        
        box.x1 = cx - w / 2;
        box.y1 = cy - h / 2;
        box.x2 = cx + w / 2;
        box.y2 = cy + h / 2;
        box.confidence = max_score;
        box.class_id = max_class;
        
        results.push_back(box);
    }
    
    return results;
}

void YoloDetector::nms(std::vector<DetectionBox>& boxes) {
    if (boxes.empty()) return;
    
    // 按置信度排序
    std::sort(boxes.begin(), boxes.end(),
              [](const DetectionBox& a, const DetectionBox& b) {
                  return a.confidence > b.confidence;
              });
    
    std::vector<bool> suppressed(boxes.size(), false);
    std::vector<DetectionBox> result;
    
    for (size_t i = 0; i < boxes.size(); ++i) {
        if (suppressed[i]) continue;
        
        result.push_back(boxes[i]);
        
        for (size_t j = i + 1; j < boxes.size(); ++j) {
            if (suppressed[j]) continue;
            
            // 计算IoU
            float x1 = std::max(boxes[i].x1, boxes[j].x1);
            float y1 = std::max(boxes[i].y1, boxes[j].y1);
            float x2 = std::min(boxes[i].x2, boxes[j].x2);
            float y2 = std::min(boxes[i].y2, boxes[j].y2);
            
            float inter_area = std::max(0.0f, x2 - x1) * std::max(0.0f, y2 - y1);
            float area_i = (boxes[i].x2 - boxes[i].x1) * (boxes[i].y2 - boxes[i].y1);
            float area_j = (boxes[j].x2 - boxes[j].x1) * (boxes[j].y2 - boxes[j].y1);
            float iou = inter_area / (area_i + area_j - inter_area + 1e-6f);
            
            if (iou > nms_thresh_) {
                suppressed[j] = true;
            }
        }
    }
    
    boxes = std::move(result);
}

// ============================================================================
// YoloSegmenter 实现
// ============================================================================

YoloSegmenter::YoloSegmenter()
    : input_width_(640), input_height_(640),
      conf_thresh_(0.5f), nms_thresh_(0.45f) {}

YoloSegmenter::~YoloSegmenter() = default;

void YoloSegmenter::setParams(int input_width, int input_height,
                              float conf_thresh, float nms_thresh) {
    input_width_ = input_width;
    input_height_ = input_height;
    conf_thresh_ = conf_thresh;
    nms_thresh_ = nms_thresh;
}

std::vector<float> YoloSegmenter::preprocessImage(const uint8_t* image_data,
                                                   int img_width, int img_height) {
    cv::Mat img(img_height, img_width, CV_8UC3, const_cast<uint8_t*>(image_data));
    cv::Mat resized;
    cv::resize(img, resized, cv::Size(input_width_, input_height_));
    
    cv::Mat rgb;
    cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(rgb, CV_32F, 1.0 / 255.0);
    
    std::vector<float> input_tensor(3 * input_height_ * input_width_);
    std::vector<cv::Mat> channels(3);
    cv::split(rgb, channels);
    
    for (int c = 0; c < 3; ++c) {
        std::memcpy(input_tensor.data() + c * input_height_ * input_width_,
                    channels[c].data,
                    input_height_ * input_width_ * sizeof(float));
    }
    
    return input_tensor;
}

bool YoloSegmenter::segment(const uint8_t* image_data, int img_width, int img_height,
                            std::vector<SegmentationResult>& results) {
    if (!isLoaded()) return false;
    
    try {
        auto input_tensor = preprocessImage(image_data, img_width, img_height);
        
        std::vector<int64_t> input_shape = {1, 3, input_height_, input_width_};
        auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value input_ort = Ort::Value::CreateTensor<float>(
            memory_info, input_tensor.data(), input_tensor.size(),
            input_shape.data(), input_shape.size());
        
        auto outputs = session_->Run(
            Ort::RunOptions{nullptr},
            input_names_ptr_.data(), &input_ort, 1,
            output_names_ptr_.data(), output_names_.size());
        
        results = postprocess(outputs, img_width, img_height);
        
        return true;
        
    } catch (const Ort::Exception& e) {
        std::cerr << "YOLO Segmentation Error: " << e.what() << std::endl;
        return false;
    }
}

bool YoloSegmenter::segmentPersons(const uint8_t* image_data, int img_width, int img_height,
                                   std::vector<SegmentationResult>& results) {
    if (!segment(image_data, img_width, img_height, results)) {
        return false;
    }
    
    results.erase(
        std::remove_if(results.begin(), results.end(),
                       [](const SegmentationResult& seg) { 
                           return seg.box.class_id != 0; 
                       }),
        results.end());
    
    return true;
}

std::vector<SegmentationResult> YoloSegmenter::postprocess(
    const std::vector<Ort::Value>& outputs,
    int orig_width, int orig_height,
    int filter_class) {
    
    std::vector<SegmentationResult> results;
    
    // YOLO26s-seg 输出 (已经过NMS):
    // output0: [batch, 300, 38] 检测输出 (4 bbox + 1 conf + 1 class + 32 mask coeffs)
    // output1: [batch, 32, 160, 160] 原型掩码
    
    if (outputs.size() < 2) return results;
    
    const float* det_data = outputs[0].GetTensorData<float>();
    const float* proto_data = outputs[1].GetTensorData<float>();
    
    auto det_shape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
    auto proto_shape = outputs[1].GetTensorTypeAndShapeInfo().GetShape();
    
    int num_dets = static_cast<int>(det_shape[1]);      // 300 (NMS后的检测数)
    int det_dim = static_cast<int>(det_shape[2]);       // 38 (每个检测的特征维度)
    int num_masks = static_cast<int>(proto_shape[1]);   // 32
    int mask_h = static_cast<int>(proto_shape[2]);      // 160
    int mask_w = static_cast<int>(proto_shape[3]);      // 160
    
    float scale_x = static_cast<float>(orig_width) / input_width_;
    float scale_y = static_cast<float>(orig_height) / input_height_;
    
    // 解析检测结果
    // YOLO26s 格式: [batch, num_dets, 38]
    // 38 = x1(0) + y1(1) + x2(2) + y2(3) + conf(4) + class(5) + mask_coeffs(6-37)
    for (int i = 0; i < num_dets; ++i) {
        const float* det = det_data + i * det_dim;
        
        float x1 = det[0];
        float y1 = det[1];
        float x2 = det[2];
        float y2 = det[3];
        float confidence = det[4];
        int class_id = static_cast<int>(det[5]);
        
        // 跳过低置信度和无效检测
        if (confidence < conf_thresh_) continue;
        if (x2 <= x1 || y2 <= y1) continue;  // 无效框
        if (filter_class >= 0 && class_id != filter_class) continue;
        
        SegmentationResult seg;
        seg.box.x1 = x1 * scale_x;
        seg.box.y1 = y1 * scale_y;
        seg.box.x2 = x2 * scale_x;
        seg.box.y2 = y2 * scale_y;
        seg.box.confidence = confidence;
        seg.box.class_id = class_id;
        
        // 提取mask系数 (从第6维开始，共32个)
        std::vector<float> mask_coeffs(num_masks);
        for (int m = 0; m < num_masks; ++m) {
            mask_coeffs[m] = det[6 + m];
        }
        
        // 计算实例掩码: mask = sigmoid(coeffs @ protos)
        std::vector<float> instance_mask(mask_h * mask_w, 0);
        for (int y = 0; y < mask_h; ++y) {
            for (int x = 0; x < mask_w; ++x) {
                float val = 0;
                for (int m = 0; m < num_masks; ++m) {
                    val += mask_coeffs[m] * proto_data[m * mask_h * mask_w + y * mask_w + x];
                }
                // Sigmoid
                instance_mask[y * mask_w + x] = 1.0f / (1.0f + std::exp(-val));
            }
        }
        
        // 将掩码resize到原图尺寸
        cv::Mat mask_mat(mask_h, mask_w, CV_32F, instance_mask.data());
        cv::Mat resized_mask;
        cv::resize(mask_mat, resized_mask, cv::Size(orig_width, orig_height));
        
        // 二值化
        seg.mask.resize(orig_width * orig_height);
        seg.mask_width = orig_width;
        seg.mask_height = orig_height;
        
        for (int y = 0; y < orig_height; ++y) {
            for (int x = 0; x < orig_width; ++x) {
                seg.mask[y * orig_width + x] = 
                    (resized_mask.at<float>(y, x) > 0.5f) ? 255 : 0;
            }
        }
        
        results.push_back(seg);
    }
    
    return results;
}

// ============================================================================
// RTPoseEstimator 实现
// ============================================================================

RTPoseEstimator::RTPoseEstimator()
    : input_width_(192), input_height_(256), conf_thresh_(0.3f) {}

RTPoseEstimator::~RTPoseEstimator() = default;

void RTPoseEstimator::setParams(int input_width, int input_height, float conf_thresh) {
    input_width_ = input_width;
    input_height_ = input_height;
    conf_thresh_ = conf_thresh;
}

std::vector<float> RTPoseEstimator::cropAndPreprocess(const uint8_t* image_data,
                                                       int img_width, int img_height,
                                                       const DetectionBox& box,
                                                       float& scale_x, float& scale_y,
                                                       float& offset_x, float& offset_y) {
    cv::Mat img(img_height, img_width, CV_8UC3, const_cast<uint8_t*>(image_data));
    
    // 扩展检测框（加padding）
    float box_w = box.x2 - box.x1;
    float box_h = box.y2 - box.y1;
    float cx = (box.x1 + box.x2) / 2;
    float cy = (box.y1 + box.y2) / 2;
    
    // 扩展20%
    float new_w = box_w * 1.2f;
    float new_h = box_h * 1.2f;
    
    int crop_x1 = std::max(0, static_cast<int>(cx - new_w / 2));
    int crop_y1 = std::max(0, static_cast<int>(cy - new_h / 2));
    int crop_x2 = std::min(img_width, static_cast<int>(cx + new_w / 2));
    int crop_y2 = std::min(img_height, static_cast<int>(cy + new_h / 2));
    
    cv::Rect roi(crop_x1, crop_y1, crop_x2 - crop_x1, crop_y2 - crop_y1);
    cv::Mat cropped = img(roi);
    
    offset_x = static_cast<float>(crop_x1);
    offset_y = static_cast<float>(crop_y1);
    scale_x = static_cast<float>(roi.width) / input_width_;
    scale_y = static_cast<float>(roi.height) / input_height_;
    
    // Resize
    cv::Mat resized;
    cv::resize(cropped, resized, cv::Size(input_width_, input_height_));
    
    // BGR -> RGB 并归一化
    cv::Mat rgb;
    cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(rgb, CV_32F, 1.0 / 255.0);
    
    // 标准化 (ImageNet mean/std)
    cv::Scalar mean(0.485, 0.456, 0.406);
    cv::Scalar std(0.229, 0.224, 0.225);
    rgb = (rgb - mean) / std;
    
    // HWC -> CHW
    std::vector<float> input_tensor(3 * input_height_ * input_width_);
    std::vector<cv::Mat> channels(3);
    cv::split(rgb, channels);
    
    for (int c = 0; c < 3; ++c) {
        std::memcpy(input_tensor.data() + c * input_height_ * input_width_,
                    channels[c].data,
                    input_height_ * input_width_ * sizeof(float));
    }
    
    return input_tensor;
}

bool RTPoseEstimator::estimate(const uint8_t* image_data, int img_width, int img_height,
                               const DetectionBox& person_box, KeypointResult& result) {
    if (!isLoaded()) return false;
    
    try {
        float scale_x, scale_y, offset_x, offset_y;
        auto input_tensor = cropAndPreprocess(image_data, img_width, img_height,
                                               person_box, scale_x, scale_y, 
                                               offset_x, offset_y);
        
        std::vector<int64_t> input_shape = {1, 3, input_height_, input_width_};
        auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value input_ort = Ort::Value::CreateTensor<float>(
            memory_info, input_tensor.data(), input_tensor.size(),
            input_shape.data(), input_shape.size());
        
        auto outputs = session_->Run(
            Ort::RunOptions{nullptr},
            input_names_ptr_.data(), &input_ort, 1,
            output_names_ptr_.data(), output_names_.size());
        
        // 输出格式: SimCC 格式
        // output[0]: simcc_x [batch, num_keypoints, x_bins]
        // output[1]: simcc_y [batch, num_keypoints, y_bins]
        const float* simcc_x = outputs[0].GetTensorData<float>();
        const float* simcc_y = outputs[1].GetTensorData<float>();
        
        auto shape_x = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
        auto shape_y = outputs[1].GetTensorTypeAndShapeInfo().GetShape();
        
        int num_keypoints = static_cast<int>(shape_x[1]);
        int x_bins = static_cast<int>(shape_x[2]);  // 384
        int y_bins = static_cast<int>(shape_y[2]);  // 512
        
        result = postprocessSimCC(simcc_x, simcc_y, num_keypoints, x_bins, y_bins,
                                  scale_x, scale_y, offset_x, offset_y);
        
        return true;
        
    } catch (const Ort::Exception& e) {
        std::cerr << "RTPose Error: " << e.what() << std::endl;
        return false;
    }
}

bool RTPoseEstimator::estimateBatch(const uint8_t* image_data, int img_width, int img_height,
                                    const std::vector<DetectionBox>& person_boxes,
                                    std::vector<KeypointResult>& results) {
    results.clear();
    results.reserve(person_boxes.size());
    
    for (const auto& box : person_boxes) {
        KeypointResult result;
        if (estimate(image_data, img_width, img_height, box, result)) {
            results.push_back(result);
        } else {
            results.emplace_back();  // 空结果
        }
    }
    
    return true;
}

KeypointResult RTPoseEstimator::postprocess(const float* heatmaps,
                                             int heatmap_width, int heatmap_height,
                                             int num_keypoints,
                                             float scale_x, float scale_y,
                                             float offset_x, float offset_y) {
    KeypointResult result;
    result.num_keypoints = num_keypoints;
    result.keypoints.resize(num_keypoints * 3);  // x, y, conf
    
    float total_conf = 0;
    int valid_count = 0;
    
    for (int k = 0; k < num_keypoints; ++k) {
        const float* hm = heatmaps + k * heatmap_height * heatmap_width;
        
        // 找最大值位置
        int max_idx = 0;
        float max_val = hm[0];
        for (int i = 1; i < heatmap_height * heatmap_width; ++i) {
            if (hm[i] > max_val) {
                max_val = hm[i];
                max_idx = i;
            }
        }
        
        int hm_x = max_idx % heatmap_width;
        int hm_y = max_idx / heatmap_width;
        
        // 转换回原图坐标
        float stride_x = static_cast<float>(input_width_) / heatmap_width;
        float stride_y = static_cast<float>(input_height_) / heatmap_height;
        
        float x = (hm_x * stride_x) * scale_x + offset_x;
        float y = (hm_y * stride_y) * scale_y + offset_y;
        float conf = max_val;
        
        result.keypoints[k * 3] = x;
        result.keypoints[k * 3 + 1] = y;
        result.keypoints[k * 3 + 2] = conf;
        
        if (conf > conf_thresh_) {
            total_conf += conf;
            valid_count++;
        }
    }
    
    result.overall_confidence = (valid_count > 0) ? (total_conf / valid_count) : 0;
    
    return result;
}

KeypointResult RTPoseEstimator::postprocessSimCC(const float* simcc_x, const float* simcc_y,
                                                  int num_keypoints, int x_bins, int y_bins,
                                                  float scale_x, float scale_y,
                                                  float offset_x, float offset_y) {
    KeypointResult result;
    result.num_keypoints = num_keypoints;
    result.keypoints.resize(num_keypoints * 3);  // x, y, conf
    
    float total_conf = 0;
    int valid_count = 0;
    
    for (int k = 0; k < num_keypoints; ++k) {
        // 找到 x 方向的最大值
        const float* x_probs = simcc_x + k * x_bins;
        int max_x_idx = 0;
        float max_x_val = x_probs[0];
        for (int i = 1; i < x_bins; ++i) {
            if (x_probs[i] > max_x_val) {
                max_x_val = x_probs[i];
                max_x_idx = i;
            }
        }
        
        // 找到 y 方向的最大值
        const float* y_probs = simcc_y + k * y_bins;
        int max_y_idx = 0;
        float max_y_val = y_probs[0];
        for (int i = 1; i < y_bins; ++i) {
            if (y_probs[i] > max_y_val) {
                max_y_val = y_probs[i];
                max_y_idx = i;
            }
        }
        
        // SimCC 坐标映射回图像坐标
        // x_bins 对应 input_width_, y_bins 对应 input_height_
        float x_normalized = static_cast<float>(max_x_idx) / (x_bins - 1);
        float y_normalized = static_cast<float>(max_y_idx) / (y_bins - 1);
        
        float x = x_normalized * input_width_ * scale_x + offset_x;
        float y = y_normalized * input_height_ * scale_y + offset_y;
        float conf = (max_x_val + max_y_val) / 2.0f;  // 综合置信度
        
        result.keypoints[k * 3] = x;
        result.keypoints[k * 3 + 1] = y;
        result.keypoints[k * 3 + 2] = conf;
        
        if (conf > conf_thresh_) {
            total_conf += conf;
            valid_count++;
        }
    }
    
    result.overall_confidence = (valid_count > 0) ? (total_conf / valid_count) : 0;
    
    return result;
}

} // namespace inference
} // namespace height_sdk
