/**
 * @file simple_api.cpp
 * @brief SDK核心API实现
 */

#include "simple_api.h"
#include "onnx_inference.h"
#include "height_algorithm.h"
#include "pipeline.h"

#include <opencv2/opencv.hpp>
#include <fstream>
#include <chrono>
#include <iostream>
#include <filesystem>
#include <limits.h>
#include <unistd.h>

namespace fp_height_sdk {

namespace {
namespace fs = std::filesystem;

std::string getExecutableDir() {
    char buf[PATH_MAX] = {0};
    ssize_t len = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (len <= 0) return "";
    buf[len] = '\0';
    return fs::path(buf).parent_path().string();
}

std::string resolvePathWithFallback(const std::string& input_path) {
    if (input_path.empty()) return input_path;

    fs::path p(input_path);
    if (fs::exists(p)) {
        return fs::absolute(p).string();
    }

    const std::string exe_dir = getExecutableDir();
    std::vector<fs::path> candidates;

    if (!exe_dir.empty()) {
        candidates.push_back(fs::path(exe_dir) / p);
        candidates.push_back(fs::path(exe_dir) / ".." / p);
        candidates.push_back(fs::path(exe_dir) / "models" / p.filename());
        candidates.push_back(fs::path(exe_dir) / ".." / "models" / p.filename());
    }

    candidates.push_back(fs::path("models") / p.filename());

    for (const auto& c : candidates) {
        if (fs::exists(c)) {
            return fs::absolute(c).string();
        }
    }

    return input_path;
}
}  // namespace

// ============================================================================
// HeightDetectorImpl - 内部实现类
// ============================================================================

class HeightDetectorImpl {
public:
    HeightDetectorImpl();
    ~HeightDetectorImpl();
    
    ErrorCode initialize(const SDKConfig& config);
    void release();
    bool isInitialized() const { return initialized_; }
    
    ErrorCode setROI(SeatPosition seat, const ROIConfig& roi);
    ErrorCode loadROIConfig(const std::string& json_path);
    
    FrameResult processImage(const std::string& image_path);
    FrameResult processImage(const uint8_t* data, int width, int height);
    
    ErrorCode processVideo(const std::string& video_path,
                          FrameCallback callback,
                          const std::string& output_path);
    
    ErrorCode processCamera(int camera_id, FrameCallback callback);
    
    void drawVisualization(const uint8_t* input, int width, int height,
                          const FrameResult& result, uint8_t* output);

    float getModelLoadTimeMs() const { return model_load_time_ms_; }

private:
    FrameResult processFrame(const cv::Mat& frame);
    PersonResult processROI(const cv::Mat& frame, SeatPosition seat, const ROIConfig& roi);
    void ensureDefaultROI(int frame_width, int frame_height);
    void tryLoadDefaultROI();
    
    SDKConfig config_;
    ROIConfig driver_roi_;
    ROIConfig passenger_roi_;
    
    std::unique_ptr<height_sdk::inference::YoloSegmenter> segmenter_;
    std::unique_ptr<height_sdk::inference::YoloDetector> detector_;
    std::unique_ptr<height_sdk::inference::RTPoseEstimator> pose_estimator_;
    std::unique_ptr<height_sdk::algorithm::HeightAlgorithm> height_algo_;
    
    // FPS计算
    std::chrono::steady_clock::time_point last_time_;
    float current_fps_;
    int frame_count_;

    float model_load_time_ms_;
    
    bool initialized_;
};

HeightDetectorImpl::HeightDetectorImpl()
    : current_fps_(0), frame_count_(0), model_load_time_ms_(0.0f), initialized_(false) {}

HeightDetectorImpl::~HeightDetectorImpl() {
    release();
}

ErrorCode HeightDetectorImpl::initialize(const SDKConfig& config) {
    config_ = config;

    auto load_start = std::chrono::steady_clock::now();
    
    // 初始化YOLO分割模型
    if (!config.yolo_seg_model.empty()) {
        segmenter_ = std::make_unique<height_sdk::inference::YoloSegmenter>();
        config_.yolo_seg_model = resolvePathWithFallback(config.yolo_seg_model);
        if (!segmenter_->loadModel(config_.yolo_seg_model, config.use_gpu, 0, config.num_threads)) {
            std::cerr << "Failed to load YOLO segmentation model: " << config_.yolo_seg_model << std::endl;
            return ErrorCode::MODEL_LOAD_FAILED;
        }
        segmenter_->setParams(config.input_width, config.input_height,
                              config.conf_threshold, config.nms_threshold);
    }
    
    // 初始化YOLO检测模型 (可选)
    if (!config.yolo_det_model.empty()) {
        detector_ = std::make_unique<height_sdk::inference::YoloDetector>();
        config_.yolo_det_model = resolvePathWithFallback(config.yolo_det_model);
        if (!detector_->loadModel(config_.yolo_det_model, config.use_gpu, 0, config.num_threads)) {
            std::cerr << "Failed to load YOLO detection model: " << config_.yolo_det_model << std::endl;
            return ErrorCode::MODEL_LOAD_FAILED;
        }
        detector_->setParams(config.input_width, config.input_height,
                            config.conf_threshold, config.nms_threshold);
    }
    
    // 初始化RTPose关键点模型
    if (!config.rtmw3d_model.empty()) {
        pose_estimator_ = std::make_unique<height_sdk::inference::RTPoseEstimator>();
        // RTPose 输入尺寸: 192x256
        config_.rtmw3d_model = resolvePathWithFallback(config.rtmw3d_model);
        if (!pose_estimator_->loadModel(config_.rtmw3d_model, config.use_gpu, 0, config.num_threads)) {
            std::cerr << "Failed to load RTPose model: " << config_.rtmw3d_model << std::endl;
            return ErrorCode::MODEL_LOAD_FAILED;
        }
        pose_estimator_->setParams(192, 256, 0.3f);
    }
    
    // 初始化身高算法
    height_algo_ = std::make_unique<height_sdk::algorithm::HeightAlgorithm>();
    
    // 保存ROI配置
    driver_roi_ = config.driver_roi;
    passenger_roi_ = config.passenger_roi;

    // 如果未提供ROI且存在默认配置文件，则自动加载
    if (!driver_roi_.isValid() && !passenger_roi_.isValid()) {
        tryLoadDefaultROI();
    }
    
    last_time_ = std::chrono::steady_clock::now();
    initialized_ = true;

    auto load_end = std::chrono::steady_clock::now();
    model_load_time_ms_ = std::chrono::duration_cast<std::chrono::milliseconds>(
        load_end - load_start).count();
    
    return ErrorCode::SUCCESS;
}

void HeightDetectorImpl::tryLoadDefaultROI() {
    const std::string default_path = resolvePathWithFallback("models/roi_config.json");
    std::ifstream file(default_path);
    if (!file.is_open()) {
        return;
    }
    file.close();
    loadROIConfig(default_path);
}

void HeightDetectorImpl::release() {
    segmenter_.reset();
    detector_.reset();
    pose_estimator_.reset();
    height_algo_.reset();
    initialized_ = false;
}

ErrorCode HeightDetectorImpl::setROI(SeatPosition seat, const ROIConfig& roi) {
    if (!roi.isValid()) {
        return ErrorCode::INVALID_INPUT;
    }
    if (seat == SeatPosition::DRIVER) {
        driver_roi_ = roi;
    } else {
        passenger_roi_ = roi;
    }
    return ErrorCode::SUCCESS;
}

ErrorCode HeightDetectorImpl::loadROIConfig(const std::string& json_path) {
    const std::string resolved_path = resolvePathWithFallback(json_path);
    std::ifstream file(resolved_path);
    if (!file.is_open()) {
        return ErrorCode::FILE_NOT_FOUND;
    }
    
    std::string line;
    std::string current_section;
    
    while (std::getline(file, line)) {
        line.erase(0, line.find_first_not_of(" \t"));
        line.erase(line.find_last_not_of(" \t,") + 1);
        
        if (line.find("\"driver\"") != std::string::npos) {
            current_section = "driver";
        } else if (line.find("\"passenger\"") != std::string::npos) {
            current_section = "passenger";
        }
        
        auto parseValue = [&](const std::string& key) -> int {
            size_t pos = line.find("\"" + key + "\"");
            if (pos != std::string::npos) {
                size_t colon = line.find(":", pos);
                if (colon != std::string::npos) {
                    std::string value_str = line.substr(colon + 1);
                    try { return std::stoi(value_str); } catch(...) { return 0; }
                }
            }
            return 0;
        };
        
        ROIConfig* current_roi = (current_section == "driver") ? &driver_roi_ : &passenger_roi_;
        
        if (line.find("\"x\"") != std::string::npos && 
            line.find("threshold") == std::string::npos) {
            current_roi->area.x = parseValue("x");
        } else if (line.find("\"y\"") != std::string::npos && 
                   line.find("threshold") == std::string::npos) {
            current_roi->area.y = parseValue("y");
        } else if (line.find("\"width\"") != std::string::npos) {
            current_roi->area.width = parseValue("width");
        } else if (line.find("\"height\"") != std::string::npos) {
            current_roi->area.height = parseValue("height");
        } else if (line.find("\"upper_threshold_y\"") != std::string::npos) {
            current_roi->upper_threshold_y = parseValue("upper_threshold_y");
        } else if (line.find("\"lower_threshold_y\"") != std::string::npos) {
            current_roi->lower_threshold_y = parseValue("lower_threshold_y");
        }
    }
    
    return ErrorCode::SUCCESS;
}

FrameResult HeightDetectorImpl::processImage(const std::string& image_path) {
    FrameResult result;
    
    if (!initialized_) {
        result.error = ErrorCode::NOT_INITIALIZED;
        return result;
    }
    
    cv::Mat frame = cv::imread(image_path);
    if (frame.empty()) {
        result.error = ErrorCode::FILE_NOT_FOUND;
        return result;
    }
    
    return processFrame(frame);
}

FrameResult HeightDetectorImpl::processImage(const uint8_t* data, int width, int height) {
    FrameResult result;
    
    if (!initialized_) {
        result.error = ErrorCode::NOT_INITIALIZED;
        return result;
    }
    
    if (!data || width <= 0 || height <= 0) {
        result.error = ErrorCode::INVALID_INPUT;
        return result;
    }
    
    cv::Mat frame(height, width, CV_8UC3, const_cast<uint8_t*>(data));
    return processFrame(frame);
}

FrameResult HeightDetectorImpl::processFrame(const cv::Mat& frame) {
    FrameResult result;
    auto start_time = std::chrono::steady_clock::now();

    ensureDefaultROI(frame.cols, frame.rows);
    
    // 处理主驾驶
    if (driver_roi_.isValid()) {
        result.driver = processROI(frame, SeatPosition::DRIVER, driver_roi_);
    }
    
    // 处理副驾驶
    if (passenger_roi_.isValid()) {
        result.passenger = processROI(frame, SeatPosition::PASSENGER, passenger_roi_);
    }
    
    // 计算耗时和FPS
    auto end_time = std::chrono::steady_clock::now();
    result.inference_time_ms = std::chrono::duration_cast<std::chrono::microseconds>(
        end_time - start_time).count() / 1000.0f;
    
    frame_count_++;
    auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        end_time - last_time_).count();
    if (elapsed >= 1000) {
        current_fps_ = frame_count_ * 1000.0f / elapsed;
        frame_count_ = 0;
        last_time_ = end_time;
    }
    result.fps = current_fps_;
    
    result.error = ErrorCode::SUCCESS;
    return result;
}

void HeightDetectorImpl::ensureDefaultROI(int frame_width, int frame_height) {
    if (frame_width <= 0 || frame_height <= 0) return;

    auto build_roi = [&](int x, int y, int w, int h) {
        ROIConfig roi;
        roi.area.x = x;
        roi.area.y = y;
        roi.area.width = w;
        roi.area.height = h;
        roi.upper_threshold_y = static_cast<int>(frame_height * 0.25f);
        roi.lower_threshold_y = static_cast<int>(frame_height * 0.75f);
        return roi;
    };

    if (!driver_roi_.isValid() && !passenger_roi_.isValid()) {
        driver_roi_ = build_roi(0, 0, frame_width, frame_height);
        passenger_roi_ = build_roi(0, 0, frame_width, frame_height);
        return;
    }

    if (!driver_roi_.isValid()) {
        driver_roi_ = build_roi(0, 0, frame_width, frame_height);
    }

    if (!passenger_roi_.isValid()) {
        passenger_roi_ = build_roi(0, 0, frame_width, frame_height);
    }
}

PersonResult HeightDetectorImpl::processROI(const cv::Mat& frame, 
                                            SeatPosition seat, 
                                            const ROIConfig& roi) {
    PersonResult result;
    result.seat = seat;
    result.detected = false;
    result.status = HeightStatus::UNKNOWN;
    
    // 裁剪ROI区域
    cv::Rect cv_roi(roi.area.x, roi.area.y, roi.area.width, roi.area.height);
    cv_roi &= cv::Rect(0, 0, frame.cols, frame.rows);  // 裁剪到图像边界
    
    if (cv_roi.width <= 0 || cv_roi.height <= 0) {
        return result;
    }
    
    cv::Mat roi_frame = frame(cv_roi).clone();
    
    // Step 1: 分割检测人体
    std::vector<height_sdk::inference::SegmentationResult> seg_results;
    if (segmenter_ && segmenter_->isLoaded()) {
        segmenter_->segmentPersons(roi_frame.data, roi_frame.cols, roi_frame.rows, seg_results);
    }
    
    // Step 2: 检测人体BBox (如果没有分割结果)
    std::vector<height_sdk::inference::DetectionBox> detections;
    if (seg_results.empty() && detector_ && detector_->isLoaded()) {
        detector_->detectPersons(roi_frame.data, roi_frame.cols, roi_frame.rows, detections);
    } else {
        // 从分割结果提取检测框
        for (const auto& seg : seg_results) {
            detections.push_back(seg.box);
        }
    }
    
    if (detections.empty()) {
        result.message = "No person detected";
        return result;
    }
    
    result.detected = true;
    
    // 取置信度最高的检测
    auto& best_det = *std::max_element(detections.begin(), detections.end(),
        [](const auto& a, const auto& b) { return a.confidence < b.confidence; });
    
    result.bbox.x = static_cast<int>(best_det.x1) + roi.area.x;
    result.bbox.y = static_cast<int>(best_det.y1) + roi.area.y;
    result.bbox.width = static_cast<int>(best_det.x2 - best_det.x1);
    result.bbox.height = static_cast<int>(best_det.y2 - best_det.y1);
    result.confidence = best_det.confidence;
    
    // Step 3: 3D关键点检测
    if (pose_estimator_ && pose_estimator_->isLoaded()) {
        height_sdk::inference::KeypointResult kp_result;
        if (pose_estimator_->estimate(roi_frame.data, roi_frame.cols, roi_frame.rows,
                                       best_det, kp_result)) {
            // 转换为3D关键点格式
            int num_kpts = kp_result.num_keypoints;
            result.keypoints_3d.resize(num_kpts);
            for (int i = 0; i < num_kpts; ++i) {
                result.keypoints_3d[i].x = kp_result.keypoints[i * 3] + roi.area.x;
                result.keypoints_3d[i].y = kp_result.keypoints[i * 3 + 1] + roi.area.y;
                result.keypoints_3d[i].z = 0;  // 2D模式下Z为0
                result.keypoints_3d[i].confidence = kp_result.keypoints[i * 3 + 2];
            }
        }
    }
    
    // Step 4: 身高判定
    // 使用头顶位置与阈值线比较
    float head_y = result.bbox.y;  // 默认使用bbox顶部
    
    // 如果有关键点，使用关键点估算头顶
    if (!result.keypoints_3d.empty() && result.keypoints_3d.size() > 2) {
        // 使用眼睛和鼻子估算头顶
        float eye_y = (result.keypoints_3d[1].y + result.keypoints_3d[2].y) / 2;
        float nose_y = result.keypoints_3d[0].y;
        float head_height = (nose_y - eye_y) * 2.5f;
        head_y = eye_y - head_height;
    }
    
    // 与掩膜融合（如果有分割结果）
    if (!seg_results.empty()) {
        // 找掩膜最高点
        const auto& mask = seg_results[0].mask;
        int mask_w = seg_results[0].mask_width;
        float min_mask_y = roi.area.height;
        for (int y = 0; y < seg_results[0].mask_height; ++y) {
            for (int x = 0; x < mask_w; ++x) {
                if (mask[y * mask_w + x] > 0) {
                    if (y < min_mask_y) {
                        min_mask_y = static_cast<float>(y);
                        break;
                    }
                }
            }
        }
        // 融合关键点和掩膜
        head_y = head_y * 0.7f + (min_mask_y + roi.area.y) * 0.3f;
    }
    
    // 判定身高状态
    if (head_y < roi.upper_threshold_y) {
        result.status = HeightStatus::TOO_TALL;
        result.message = "Height too tall, please adjust seat";
    } else if (head_y > roi.lower_threshold_y) {
        result.status = HeightStatus::TOO_SHORT;
        result.message = "Height too short, please adjust seat";
    } else {
        result.status = HeightStatus::NORMAL;
        result.message = "Height is normal";
    }
    
    return result;
}

ErrorCode HeightDetectorImpl::processVideo(const std::string& video_path,
                                           FrameCallback callback,
                                           const std::string& output_path) {
    if (!initialized_) {
        return ErrorCode::NOT_INITIALIZED;
    }
    
    cv::VideoCapture cap(video_path);
    if (!cap.isOpened()) {
        return ErrorCode::FILE_NOT_FOUND;
    }
    
    int frame_width = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    int frame_height = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    double fps = cap.get(cv::CAP_PROP_FPS);
    
    cv::VideoWriter writer;
    if (!output_path.empty()) {
        writer.open(output_path, cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
                   fps, cv::Size(frame_width, frame_height));
    }
    
    cv::Mat frame, vis_frame;
    while (true) {
        cap >> frame;
        if (frame.empty()) break;
        
        FrameResult result = processFrame(frame);
        
        // 绘制可视化
        vis_frame = frame.clone();
        drawVisualization(frame.data, frame.cols, frame.rows, result, vis_frame.data);
        
        if (writer.isOpened()) {
            writer.write(vis_frame);
        }
        
        if (callback && !callback(result, vis_frame.data, vis_frame.cols, vis_frame.rows)) {
            break;
        }
    }
    
    return ErrorCode::SUCCESS;
}

ErrorCode HeightDetectorImpl::processCamera(int camera_id, FrameCallback callback) {
    if (!initialized_) {
        return ErrorCode::NOT_INITIALIZED;
    }
    
    cv::VideoCapture cap(camera_id);
    if (!cap.isOpened()) {
        return ErrorCode::CAMERA_OPEN_FAILED;
    }
    
    cap.set(cv::CAP_PROP_FRAME_WIDTH, 1280);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, 720);
    
    cv::Mat frame, vis_frame;
    while (true) {
        cap >> frame;
        if (frame.empty()) continue;
        
        FrameResult result = processFrame(frame);
        
        vis_frame = frame.clone();
        drawVisualization(frame.data, frame.cols, frame.rows, result, vis_frame.data);
        
        if (callback && !callback(result, vis_frame.data, vis_frame.cols, vis_frame.rows)) {
            break;
        }
    }
    
    return ErrorCode::SUCCESS;
}

void HeightDetectorImpl::drawVisualization(const uint8_t* input, int width, int height,
                                           const FrameResult& result, uint8_t* output) {
    cv::Mat img(height, width, CV_8UC3, const_cast<uint8_t*>(input));
    cv::Mat out(height, width, CV_8UC3, output);
    img.copyTo(out);
    
    auto drawROI = [&](const ROIConfig& roi, cv::Scalar color, const std::string& label) {
        if (!roi.isValid()) return;
        
        cv::rectangle(out, 
                      cv::Point(roi.area.x, roi.area.y),
                      cv::Point(roi.area.x + roi.area.width, roi.area.y + roi.area.height),
                      color, 2);
        
        // 阈值线
        cv::line(out,
                 cv::Point(roi.area.x, roi.upper_threshold_y),
                 cv::Point(roi.area.x + roi.area.width, roi.upper_threshold_y),
                 cv::Scalar(0, 255, 0), 1);
        cv::line(out,
                 cv::Point(roi.area.x, roi.lower_threshold_y),
                 cv::Point(roi.area.x + roi.area.width, roi.lower_threshold_y),
                 cv::Scalar(0, 0, 255), 1);
        
        cv::putText(out, label,
                    cv::Point(roi.area.x, roi.area.y - 5),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, color, 1);
    };
    
    drawROI(driver_roi_, cv::Scalar(255, 0, 0), "Driver");
    drawROI(passenger_roi_, cv::Scalar(0, 255, 255), "Passenger");
    
    // 绘制检测结果
    auto drawPerson = [&](const PersonResult& person, cv::Scalar color) {
        if (!person.detected) return;
        
        cv::rectangle(out,
                      cv::Point(person.bbox.x, person.bbox.y),
                      cv::Point(person.bbox.x + person.bbox.width, 
                               person.bbox.y + person.bbox.height),
                      color, 2);
        
        // 绘制关键点
        for (const auto& kp : person.keypoints_3d) {
            if (kp.confidence > 0.3f) {
                cv::circle(out, cv::Point(static_cast<int>(kp.x), static_cast<int>(kp.y)),
                          3, cv::Scalar(0, 255, 0), -1);
            }
        }
    };
    
    drawPerson(result.driver, cv::Scalar(255, 0, 0));
    drawPerson(result.passenger, cv::Scalar(0, 255, 255));
    
    // 绘制状态文本
    auto drawStatus = [&](const PersonResult& person, int y_offset) {
        std::string status_str;
        cv::Scalar color;
        std::string seat_name = (person.seat == SeatPosition::DRIVER) ? "Driver" : "Passenger";
        
        switch (person.status) {
            case HeightStatus::NORMAL:
                status_str = seat_name + ": NORMAL";
                color = cv::Scalar(0, 255, 0);
                break;
            case HeightStatus::TOO_SHORT:
                status_str = seat_name + ": TOO SHORT";
                color = cv::Scalar(0, 165, 255);
                break;
            case HeightStatus::TOO_TALL:
                status_str = seat_name + ": TOO TALL";
                color = cv::Scalar(0, 0, 255);
                break;
            default:
                status_str = seat_name + ": NO PERSON";
                color = cv::Scalar(128, 128, 128);
        }
        
        cv::putText(out, status_str, cv::Point(10, y_offset),
                    cv::FONT_HERSHEY_SIMPLEX, 0.7, color, 2);
    };
    
    drawStatus(result.driver, 30);
    drawStatus(result.passenger, 60);
    
    // 绘制FPS (右下角)
    char fps_text[32];
    snprintf(fps_text, sizeof(fps_text), "FPS: %.1f", result.fps);
    cv::putText(out, fps_text, 
                cv::Point(width - 120, height - 20),
                cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 2);
}

// ============================================================================
// HeightDetector 公共接口实现
// ============================================================================

HeightDetector::HeightDetector() : impl_(std::make_unique<HeightDetectorImpl>()) {}
HeightDetector::~HeightDetector() = default;

ErrorCode HeightDetector::initialize(const SDKConfig& config) {
    return impl_->initialize(config);
}

void HeightDetector::release() {
    impl_->release();
}

bool HeightDetector::isInitialized() const {
    return impl_->isInitialized();
}

ErrorCode HeightDetector::setROI(SeatPosition seat, const ROIConfig& roi) {
    return impl_->setROI(seat, roi);
}

ErrorCode HeightDetector::loadROIConfig(const std::string& json_path) {
    return impl_->loadROIConfig(json_path);
}

FrameResult HeightDetector::processImage(const std::string& image_path) {
    return impl_->processImage(image_path);
}

FrameResult HeightDetector::processImage(const uint8_t* data, int width, int height) {
    return impl_->processImage(data, width, height);
}

ErrorCode HeightDetector::processVideo(const std::string& video_path,
                                       FrameCallback callback,
                                       const std::string& output_path) {
    return impl_->processVideo(video_path, callback, output_path);
}

ErrorCode HeightDetector::processCamera(int camera_id, FrameCallback callback) {
    return impl_->processCamera(camera_id, callback);
}

void HeightDetector::drawVisualization(const uint8_t* input_data, int width, int height,
                                       const FrameResult& result, uint8_t* output_data) {
    impl_->drawVisualization(input_data, width, height, result, output_data);
}

const char* HeightDetector::getVersion() {
    return "1.0.0";
}

const char* HeightDetector::errorToString(ErrorCode code) {
    switch (code) {
        case ErrorCode::SUCCESS: return "Success";
        case ErrorCode::MODEL_LOAD_FAILED: return "Model load failed";
        case ErrorCode::INVALID_INPUT: return "Invalid input";
        case ErrorCode::INFERENCE_FAILED: return "Inference failed";
        case ErrorCode::FILE_NOT_FOUND: return "File not found";
        case ErrorCode::CAMERA_OPEN_FAILED: return "Camera open failed";
        case ErrorCode::NOT_INITIALIZED: return "SDK not initialized";
        default: return "Unknown error";
    }
}

const char* HeightDetector::statusToString(HeightStatus status) {
    switch (status) {
        case HeightStatus::UNKNOWN: return "Unknown";
        case HeightStatus::TOO_SHORT: return "Too Short";
        case HeightStatus::NORMAL: return "Normal";
        case HeightStatus::TOO_TALL: return "Too Tall";
        default: return "Unknown";
    }
}

float HeightDetector::getModelLoadTimeMs() const {
    return impl_->getModelLoadTimeMs();
}

// ============================================================================
// C风格接口实现
// ============================================================================

extern "C" {

void* fp_create_detector() {
    return new HeightDetector();
}

void fp_destroy_detector(void* detector) {
    delete static_cast<HeightDetector*>(detector);
}

int fp_initialize(void* detector, 
                  const char* yolo_seg_model,
                  const char* rtmw3d_model,
                  const char* roi_config) {
    if (!detector) return -1;
    
    auto* det = static_cast<HeightDetector*>(detector);
    SDKConfig config;
    if (yolo_seg_model) config.yolo_seg_model = yolo_seg_model;
    if (rtmw3d_model) config.rtmw3d_model = rtmw3d_model;
    
    ErrorCode err = det->initialize(config);
    if (err != ErrorCode::SUCCESS) return static_cast<int>(err);
    
    if (roi_config) {
        det->loadROIConfig(roi_config);
    }
    
    return 0;
}

int fp_process_image(void* detector,
                     const char* image_path,
                     int* driver_status,
                     int* passenger_status) {
    if (!detector || !image_path) return -1;
    
    auto* det = static_cast<HeightDetector*>(detector);
    FrameResult result = det->processImage(image_path);
    
    if (driver_status) *driver_status = static_cast<int>(result.driver.status);
    if (passenger_status) *passenger_status = static_cast<int>(result.passenger.status);
    
    return static_cast<int>(result.error);
}

}  // extern "C"

}  // namespace fp_height_sdk
