/**
 * @file onnx_inference.h
 * @brief ONNX Runtime C++ 推理引擎封装
 */

#ifndef FP_HEIGHT_SDK_ONNX_INFERENCE_H
#define FP_HEIGHT_SDK_ONNX_INFERENCE_H

#include <string>
#include <vector>
#include <memory>
#include <onnxruntime_cxx_api.h>

namespace height_sdk {
namespace inference {

/**
 * @brief ONNX模型加载器基类
 */
class OnnxModelBase {
public:
    OnnxModelBase();
    virtual ~OnnxModelBase();
    
    bool loadModel(const std::string& model_path, 
                   bool use_gpu = false,
                   int gpu_device_id = 0,
                   int num_threads = 4);
    
    void release();
    bool isLoaded() const;
    
    const std::vector<std::string>& getInputNames() const { return input_names_; }
    const std::vector<std::string>& getOutputNames() const { return output_names_; }
    std::vector<int64_t> getInputShape(int index = 0) const;
    
protected:
    std::unique_ptr<Ort::Env> env_;
    std::unique_ptr<Ort::Session> session_;
    std::unique_ptr<Ort::SessionOptions> session_options_;
    
    std::vector<std::string> input_names_;
    std::vector<std::string> output_names_;
    std::vector<const char*> input_names_ptr_;
    std::vector<const char*> output_names_ptr_;
    
    std::vector<std::vector<int64_t>> input_shapes_;
    std::vector<std::vector<int64_t>> output_shapes_;
    
    bool loaded_;
    
    void extractNodeInfo();
};

/**
 * @brief 检测框
 */
struct DetectionBox {
    float x1, y1, x2, y2;
    float confidence;
    int class_id;
};

/**
 * @brief YOLO检测模型
 */
class YoloDetector : public OnnxModelBase {
public:
    YoloDetector();
    ~YoloDetector() override;
    
    void setParams(int input_width, int input_height, 
                   float conf_thresh, float nms_thresh);
    
    bool detect(const uint8_t* image_data, int img_width, int img_height,
                std::vector<DetectionBox>& detections);
    
    bool detectPersons(const uint8_t* image_data, int img_width, int img_height,
                       std::vector<DetectionBox>& detections);
    
private:
    int input_width_;
    int input_height_;
    float conf_thresh_;
    float nms_thresh_;
    
    std::vector<float> preprocessImage(const uint8_t* image_data, 
                                        int img_width, int img_height);
    std::vector<DetectionBox> postprocess(const float* output_data,
                                          int num_detections,
                                          float scale_x, float scale_y,
                                          int filter_class = -1);
    void nms(std::vector<DetectionBox>& boxes);
};

/**
 * @brief 分割结果
 */
struct SegmentationResult {
    DetectionBox box;
    std::vector<uint8_t> mask;
    int mask_width;
    int mask_height;
};

/**
 * @brief YOLO分割模型
 */
class YoloSegmenter : public OnnxModelBase {
public:
    YoloSegmenter();
    ~YoloSegmenter() override;
    
    void setParams(int input_width, int input_height,
                   float conf_thresh, float nms_thresh);
    
    bool segment(const uint8_t* image_data, int img_width, int img_height,
                 std::vector<SegmentationResult>& results);
    
    bool segmentPersons(const uint8_t* image_data, int img_width, int img_height,
                        std::vector<SegmentationResult>& results);
    
private:
    int input_width_;
    int input_height_;
    float conf_thresh_;
    float nms_thresh_;
    
    std::vector<float> preprocessImage(const uint8_t* image_data,
                                        int img_width, int img_height);
    std::vector<SegmentationResult> postprocess(
        const std::vector<Ort::Value>& outputs,
        int orig_width, int orig_height,
        int filter_class = -1);
};

/**
 * @brief 关键点结果
 */
struct KeypointResult {
    std::vector<float> keypoints;   // [x1,y1,conf1, x2,y2,conf2, ...]
    int num_keypoints;
    float overall_confidence;
};

/**
 * @brief RTPose/RTMW3D关键点检测模型
 */
class RTPoseEstimator : public OnnxModelBase {
public:
    RTPoseEstimator();
    ~RTPoseEstimator() override;
    
    void setParams(int input_width, int input_height, float conf_thresh);
    
    bool estimate(const uint8_t* image_data, int img_width, int img_height,
                  const DetectionBox& person_box, KeypointResult& result);
    
    bool estimateBatch(const uint8_t* image_data, int img_width, int img_height,
                       const std::vector<DetectionBox>& person_boxes,
                       std::vector<KeypointResult>& results);
    
private:
    int input_width_;
    int input_height_;
    float conf_thresh_;
    
    std::vector<float> cropAndPreprocess(const uint8_t* image_data,
                                          int img_width, int img_height,
                                          const DetectionBox& box,
                                          float& scale_x, float& scale_y,
                                          float& offset_x, float& offset_y);
    KeypointResult postprocess(const float* heatmaps, 
                               int heatmap_width, int heatmap_height,
                               int num_keypoints,
                               float scale_x, float scale_y,
                               float offset_x, float offset_y);
    KeypointResult postprocessSimCC(const float* simcc_x, const float* simcc_y,
                                    int num_keypoints, int x_bins, int y_bins,
                                    float scale_x, float scale_y,
                                    float offset_x, float offset_y);
};

} // namespace inference
} // namespace height_sdk

#endif // FP_HEIGHT_SDK_ONNX_INFERENCE_H
